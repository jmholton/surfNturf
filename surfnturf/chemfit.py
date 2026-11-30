"""surfnturf.chemfit: Differentiable crystallographic chemical feedback (zero R-free / work_val leakage).

Feeds observed X-ray diffraction amplitudes (`90% work_train` ONLY; `5% work_val` held out as a strict blind
acceptance gate; `5% R-free` locked behind hard assertions and never read) back into both:
  1. Mother-liquor & crystal chemical environment (`CrystalChemAdapter`: 6 physical knobs modulating anionic pH/salt
     screening, neutral H-bond acceptors, NH/OH donors, apolar cosolvent contrast, pocket water activity, and
     cryo/RT tetrahedral water-network cooperativity around the pretrained MD parameterization).
  2. Ambiguous macromolecular chemical states (`ChemicalSiteBasis`: sparse Boltzmann probabilities `p_{r,s}` for
     `ASN/GLN` 180-deg amide flips, `HIS` `HID/HIE/HIP+` tautomers/protonation, `ASP/GLU` `COO-/COOH` protonation,
     and rotatable `SER/THR/TYR` `-OH` + lone-pair orientations), combining stereochemical solute H-bond priors,
     direct `IT92` atomic structure-factor shifts `Delta F_calc`, and 10-electron first-shell hydration shifts `Delta F_part`.
"""
import json
import math
import os
import numpy as np
import gemmi
from scipy import fft as sp_fft
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp

from .field import (
    ACCEPTOR_TYPES,
    DR,
    DRH,
    D_LP,
    N_HKNOTS,
    N_KNOTS,
    RH_CUT,
    RH_MIN,
    RHO_BULK,
    R_CUT,
    R_MIN,
    _CTERM_AMIDE_CAPS,
    _canon_aa_resname,
    ASUGrid,
    WaterFieldSpec,
    _bspline_weights,
    _pullback_oz_and_pauli_to_Usol,
    _run_oz_and_pauli_forward,
    _unit_vec,
    fpart_grad_to_asu,
    softplus,
    solv_to_fpart,
)
from .accel import (
    get_backend,
    ensure_omp_lib,
    accel_calc_fcalc,
    accel_local_asu_fields,
)
from .bmob import MultiBRenderer, ReciprocalTarget, build_water_keep_mask_asu, load_ensemble_with_bfac
from .hydrogens import D_CH_AR, D_NH_SP2, D_OH, _sp2_bisector, _sp2_nh2, _unpack_atom_rec, complete_conformer_hydrogens


CHEM_KNOB_NAMES = (
    "anionic_well",      # 0: O_neg + LP_neg attractive well (pH / divalent & salt screening)
    "neutral_acc_well",  # 1: O_carb + O_hyd + LP_sp2 + LP_sp3 + w_hpol (cosolvent acceptor competition)
    "donor_well",        # 2: N_don + H_pol + H_pos attractive shell (halide/anion donor modulation)
    "apolar_contrast",   # 3: C_sp2 + C_sp3 + H_apol + S_sul 1st-shell solvation contrast (PEG/MPD wetting)
    "pocket_activity",   # 4: Langmuir chemical-potential offset logit_alpha (osmotic water activity)
    "network_coop",      # 5: OZ + TetOZ H-bond cooperativity scale (100 K cryo vs RT network stiffness)
)


class CrystalChemAdapter:
    """Smooth C-infinity 6-parameter chemical-environment adapter `theta(gamma)` around `theta_base` (`theta(0) == theta_base`)."""

    def __init__(self, spec: WaterFieldSpec, theta_base: np.ndarray):
        self.spec = spec
        self.theta_base = np.asarray(theta_base, dtype=np.float64).copy()
        self.n_knobs = 6

        w_pmf0, logit_alpha0, v_oz0, w_tet0, w_epol0, w_hpol0, w_cage0, _, _ = spec.unpack_ext(self.theta_base)
        W0 = w_pmf0.reshape(spec.n_types, N_KNOTS)
        W_neg = np.minimum(W0, 0.0)

        self.M_anion = np.zeros_like(W0)
        self.M_acc = np.zeros_like(W0)
        self.M_don = np.zeros_like(W0)
        self.M_apol = np.zeros_like(W0)

        if spec.n_types >= 10:
            self.M_anion[1] = W_neg[1]
            if spec.n_types >= 13:
                self.M_anion[11] = W_neg[11]

            for t in (0, 2) + ((10, 12) if spec.n_types >= 13 else ()):
                self.M_acc[t] = W_neg[t]

            for t in (3, 4, 5):
                self.M_don[t] = W_neg[t]

            knots = R_MIN + DR * np.arange(N_KNOTS, dtype=np.float64)
            apol_win = -0.80 * expit((knots - 3.10) / 0.25) * expit((4.80 - knots) / 0.35)
            for t in (6, 7, 8, 9):
                self.M_apol[t] = apol_win
        else:
            self.M_acc[0] = W_neg[0]
            knots = R_MIN + DR * np.arange(N_KNOTS, dtype=np.float64)
            self.M_apol[1] = -0.80 * expit((knots - 3.10) / 0.25) * expit((4.80 - knots) / 0.35)

        self.w_hpol0 = w_hpol0.copy() if (spec.use_hpol and w_hpol0 is not None) else None
        self.v_oz0 = v_oz0.copy() if (spec.use_oz and v_oz0 is not None) else None
        self.w_tet0 = w_tet0.copy() if (spec.use_tet_oz and w_tet0 is not None) else None
        self.w_cage0 = w_cage0.copy() if (spec.use_cage and w_cage0 is not None) else None
        self.has_alpha = bool(spec.use_langmuir and logit_alpha0 is not None)
        self.B5_pmf = np.column_stack([
            w_pmf0,
            self.M_anion.ravel(),
            self.M_acc.ravel(),
            self.M_don.ravel(),
            self.M_apol.ravel(),
        ]).astype(np.float64)
        self._ds_cache = {}

    def get_ds_basis(self, ds):
        """Return cached float64 `(U5, rh0_flat)` on `ds` (eliminates float32 step quantization & 95% of BLAS ops)."""
        key = id(ds)
        if key in self._ds_cache:
            return self._ds_cache[key][1], self._ds_cache[key][2]
        n_rows = ds.M * ds.grid.n_asu
        n_pmf = self.spec.n_pmf
        if getattr(ds, "Phi_O_flat", None) is not None:
            U5 = ds.Phi_O_flat[:, :n_pmf] @ self.B5_pmf
        else:
            Phi32 = ds.Phi_O_2d_f32[:, :n_pmf]
            U5 = np.empty((n_rows, 5), dtype=np.float64)
            step = 65536
            for i0 in range(0, n_rows, step):
                i1 = min(i0 + step, n_rows)
                U5[i0:i1] = Phi32[i0:i1].astype(np.float64) @ self.B5_pmf

        if self.w_cage0 is not None and getattr(ds, "Cage_feats_2d", None) is not None:
            U5[:, 0] = U5[:, 0] + (ds.Cage_feats_2d @ self.w_cage0)

        rh0 = None
        if self.w_hpol0 is not None:
            if getattr(ds, "Phi_H_flat", None) is not None:
                rh0 = ds.Phi_H_flat @ self.w_hpol0
            elif getattr(ds, "Phi_H_2d_f32", None) is not None:
                PhiH32 = ds.Phi_H_2d_f32
                rh0 = np.empty(n_rows, dtype=np.float64)
                step = 65536
                for i0 in range(0, n_rows, step):
                    i1 = min(i0 + step, n_rows)
                    rh0[i0:i1] = PhiH32[i0:i1].astype(np.float64) @ self.w_hpol0
        self._ds_cache[key] = (ds, U5, rh0)
        return U5, rh0

    def bounds(self):
        return [(-0.65, 0.65)] * self.n_knobs

    def theta_and_pullback(self, gamma):
        g = np.asarray(gamma, dtype=np.float64)
        spec = self.spec
        th = self.theta_base.copy()

        eg0 = math.exp(float(g[0]))
        eg1 = math.exp(float(g[1]))
        eg2 = math.exp(float(g[2]))
        g3 = float(g[3])
        g4 = float(g[4])
        eg5 = math.exp(float(g[5]))

        dW = (
            (eg0 - 1.0) * self.M_anion
            + (eg1 - 1.0) * self.M_acc
            + (eg2 - 1.0) * self.M_don
            + g3 * self.M_apol
        )
        th[:spec.n_pmf] += dW.ravel()

        idx = spec.n_pmf
        idx_alpha = idx if self.has_alpha else None
        if self.has_alpha:
            th[idx] = float(th[idx] + 1.25 * g4)
            idx += 1
        idx_oz = idx if self.v_oz0 is not None else None
        if self.v_oz0 is not None:
            th[idx:idx + spec.n_oz] = eg5 * self.v_oz0
            idx += spec.n_oz
        idx_tet = idx if self.w_tet0 is not None else None
        if self.w_tet0 is not None:
            th[idx:idx + 3] = eg5 * self.w_tet0[:3]
            idx += 4
        if spec.use_epol:
            idx += spec.n_epol
        idx_hpol = idx if self.w_hpol0 is not None else None
        if self.w_hpol0 is not None:
            th[idx:idx + spec.n_hpol] = eg1 * self.w_hpol0

        def pullback(dL_dtheta):
            gt = np.asarray(dL_dtheta, dtype=np.float64)
            gW = gt[:spec.n_pmf].reshape(spec.n_types, N_KNOTS)
            gg = np.zeros(6, dtype=np.float64)
            gg[0] = eg0 * float(np.sum(gW * self.M_anion))
            gg[1] = eg1 * float(np.sum(gW * self.M_acc))
            if idx_hpol is not None:
                gg[1] += eg1 * float(np.dot(gt[idx_hpol:idx_hpol + spec.n_hpol], self.w_hpol0))
            gg[2] = eg2 * float(np.sum(gW * self.M_don))
            gg[3] = float(np.sum(gW * self.M_apol))
            if self.has_alpha:
                gg[4] = 1.25 * float(gt[idx_alpha])
            if idx_oz is not None:
                gg[5] += eg5 * float(np.dot(gt[idx_oz:idx_oz + spec.n_oz], self.v_oz0))
            if idx_tet is not None:
                gg[5] += eg5 * float(np.dot(gt[idx_tet:idx_tet + 3], self.w_tet0[:3]))
            return gg

        return th, pullback


def _it92_form_factor(elem_symbol: str, stol2: np.ndarray) -> np.ndarray:
    it = gemmi.Element(elem_symbol).it92
    f = np.full_like(stol2, float(it.c), dtype=np.float64)
    for ai, bi in zip(it.a, it.b):
        f = f + float(ai) * np.exp(-float(bi) * stol2)
    return f


def _calc_atom_list_fcalc(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, hkl: np.ndarray,
                          stol2: np.ndarray, atom_specs, ff_cache: dict) -> np.ndarray:
    """Exact crystallographic IT92 structure factor sum for a small list of `(xyz_cart, elem, biso, occ)` atoms."""
    if not atom_specs or len(hkl) == 0:
        return np.zeros(len(hkl), dtype=np.complex128)
    F_mat = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    ops = [(np.array(op.rot, dtype=np.float64) / op.DEN, np.array(op.tran, dtype=np.float64) / op.DEN)
           for op in sg.operations()]
    H = np.asarray(hkl, dtype=np.float64)
    bk = get_backend()
    if bk != "python":
        n_atoms = len(atom_specs)
        n_ops = len(ops)
        elem_to_row = {}
        ff_rows = []
        atom_elem = np.empty(n_atoms, dtype=np.int32)
        atom_biso = np.empty(n_atoms, dtype=np.float64)
        atom_occ = np.empty(n_atoms, dtype=np.float64)
        xr_all = np.empty((n_atoms, n_ops, 3), dtype=np.float64)
        for a_i, (xyz_c, elem, biso, occ) in enumerate(atom_specs):
            el = "H" if elem.strip().upper() == "D" else elem.strip().upper()
            if el not in ff_cache:
                ff_cache[el] = _it92_form_factor(el, stol2)
            if el not in elem_to_row:
                elem_to_row[el] = len(ff_rows)
                ff_rows.append(ff_cache[el])
            atom_elem[a_i] = elem_to_row[el]
            atom_biso[a_i] = float(biso)
            atom_occ[a_i] = float(occ)
            xf = F_mat @ np.asarray(xyz_c, dtype=np.float64)
            for op_i, (R_op, t_op) in enumerate(ops):
                xr_all[a_i, op_i] = R_op @ xf + t_op
        ff_table = np.vstack(ff_rows)
        return accel_calc_fcalc(H, stol2, xr_all, ff_table, atom_elem, atom_biso, atom_occ, n_ops, bk)

    out = np.zeros(len(H), dtype=np.complex128)
    twopi_i = 2j * math.pi
    for xyz_c, elem, biso, occ in atom_specs:
        el = "H" if elem.strip().upper() == "D" else elem.strip().upper()
        if el not in ff_cache:
            ff_cache[el] = _it92_form_factor(el, stol2)
        amp = float(occ) * ff_cache[el] * np.exp(-float(biso) * stol2)
        xf = F_mat @ np.asarray(xyz_c, dtype=np.float64)
        ph_sum = np.zeros(len(H), dtype=np.complex128)
        for R_op, t_op in ops:
            xr = R_op @ xf + t_op
            ph_sum += np.exp(twopi_i * (H @ xr))
        out += amp * ph_sum
    return out


def _rotate_around_axis(pt, origin, axis_unit, angle_rad):
    v = np.asarray(pt, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    k = np.asarray(axis_unit, dtype=np.float64)
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    v_rot = v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)
    return np.asarray(origin, dtype=np.float64) + v_rot


def _sp2_oxygen_lps(o_pos, c_pos, plane_ref1, plane_ref2, lp_class: int):
    u = _unit_vec(o_pos - c_pos)
    if u is None:
        return []
    p_vec = plane_ref1 - plane_ref2
    v = _unit_vec(p_vec - float(np.dot(p_vec, u)) * u)
    if v is None:
        return [(o_pos + D_LP * u, lp_class)]
    c60, s60 = 0.5, 0.5 * math.sqrt(3.0)
    return [
        (o_pos + D_LP * (c60 * u + s60 * v), lp_class),
        (o_pos + D_LP * (c60 * u - s60 * v), lp_class),
    ]


def _amide_nh2_protons(n_pos, c_pos, o_pos, r_nh: float = D_NH_SP2):
    pair = _sp2_nh2(n_pos, c_pos, o_pos, d=float(r_nh))
    if pair is not None:
        return [pair[0], pair[1]]
    u_cn = _unit_vec(n_pos - c_pos)
    u_co = _unit_vec(o_pos - c_pos)
    if u_cn is None or u_co is None:
        return []
    v_in = _unit_vec(u_co - float(np.dot(u_co, u_cn)) * u_cn)
    if v_in is None:
        return []
    c60, s60 = 0.5, 0.5 * math.sqrt(3.0)
    return [
        n_pos + float(r_nh) * (c60 * u_cn + s60 * v_in),
        n_pos + float(r_nh) * (c60 * u_cn - s60 * v_in),
    ]


def _sp3_hydroxyl_lps(o_pos, c_pos, h_pos):
    a_u = _unit_vec(c_pos - o_pos)
    b_u = _unit_vec(h_pos - o_pos)
    if a_u is None or b_u is None:
        return []
    u = _unit_vec(-(a_u + b_u))
    w = _unit_vec(np.cross(a_u, b_u))
    if u is None or w is None:
        return []
    c_tet, s_tet = 1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0)
    return [
        (o_pos + D_LP * (c_tet * u + s_tet * w), 12),
        (o_pos + D_LP * (c_tet * u - s_tet * w), 12),
    ]


def _local_asu_fields(grid: ASUGrid, tree_pts: cKDTree, local_atoms, n_types: int, include_hpol: bool):
    """Evaluate exact local `(csr_O, csr_H, lster_vec)` on `ASUGrid` in vectorized C/CSR (< 1 ms per state)."""
    n_asu = grid.n_asu
    n_pmf = int(n_types) * N_KNOTS
    n_hpol = len(ACCEPTOR_TYPES) * N_HKNOTS
    empty_o = csr_matrix((n_asu, n_pmf), dtype=np.float64)
    empty_h = csr_matrix((n_asu, max(n_hpol, 1)), dtype=np.float64)
    empty_st = np.zeros(n_asu, dtype=np.float64)
    if not local_atoms:
        return empty_o, empty_h, empty_st

    xyz = np.array([p for p, _ in local_atoms], dtype=np.float64).reshape(-1, 3)
    typ = np.array([int(t) for _, t in local_atoms], dtype=np.int32)
    if int(n_types) == 10 and np.any(typ >= 10):
        keep = typ < 10
        xyz, typ = xyz[keep], typ[keep]
    if len(xyz) == 0:
        return empty_o, empty_h, empty_st

    SX, Si = grid.sym_expand(xyz, cutoff_A=R_CUT, dedup_self=True)
    if len(SX) == 0:
        return empty_o, empty_h, empty_st
    St = typ[Si]
    if get_backend() != "python":
        fast_res = accel_local_asu_fields(grid, SX, St, int(n_types), bool(include_hpol))
        if fast_res is not None:
            return fast_res
    if tree_pts is None:
        tree_pts = cKDTree(grid.asu_xyz)
    nb = tree_pts.query_ball_point(SX, R_CUT)
    lens = np.array([len(x) for x in nb], dtype=np.int32)
    if lens.sum() == 0:
        return empty_o, empty_h, empty_st

    pts = grid.asu_xyz
    ai = np.repeat(np.arange(len(SX), dtype=np.int32), lens)
    pi = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb if len(x)])
    d = np.linalg.norm(pts[pi] - SX[ai], axis=1)
    ti = St[ai]

    r_o, c_o, v_o = [], [], []
    for kk, bw in _bspline_weights(d, R_MIN, DR, N_KNOTS):
        valid = (kk < N_KNOTS) & (bw > 1e-12)
        if np.any(valid):
            r_o.append(pi[valid])
            c_o.append(ti[valid] * N_KNOTS + kk[valid])
            v_o.append(bw[valid])
    csr_o = (
        coo_matrix((np.concatenate(v_o), (np.concatenate(r_o), np.concatenate(c_o))),
                   shape=(n_asu, n_pmf), dtype=np.float64).tocsr()
        if r_o else empty_o
    )

    csr_h = empty_h
    lster = empty_st
    if include_hpol:
        real_m = (ti < 10) if int(n_types) > 2 else np.ones_like(ti, dtype=bool)
        if np.any(real_m):
            pr, dr, tr = pi[real_m], d[real_m], ti[real_m]
            is_h_atom = ((tr == 4) | (tr == 5) | (tr == 8)) if int(n_types) > 2 else np.zeros_like(tr, dtype=bool)
            r_clash = np.where(is_h_atom, 1.25, 1.55)
            close = dr < (r_clash + 0.80)
            if np.any(close):
                l_excl = -np.logaddexp(0.0, -(dr[close] - r_clash[close]) / 0.12)
                lster = np.bincount(pr[close], weights=l_excl, minlength=n_asu)

            acc_mask = (((tr == 0) | (tr == 1) | (tr == 2)) if int(n_types) > 2 else (tr == 0)) & (dr < RH_CUT)
            if np.any(acc_mask):
                pi_a, d_a, ti_a = pr[acc_mask], dr[acc_mask], tr[acc_mask]
                r_h, c_h, v_h = [], [], []
                for kk, bw in _bspline_weights(d_a, RH_MIN, DRH, N_HKNOTS):
                    valid = (kk < N_HKNOTS) & (bw > 1e-12)
                    if np.any(valid):
                        r_h.append(pi_a[valid])
                        c_h.append(ti_a[valid] * N_HKNOTS + kk[valid])
                        v_h.append(bw[valid])
                if r_h:
                    csr_h = coo_matrix(
                        (np.concatenate(v_h), (np.concatenate(r_h), np.concatenate(c_h))),
                        shape=(n_asu, max(n_hpol, 1)), dtype=np.float64,
                    ).tocsr()
    return csr_o, csr_h, lster


def _diff_sparse_matrix(csr_alt: csr_matrix, csr_ref: csr_matrix, n_cols: int):
    diff = (csr_alt - csr_ref).tocsr()
    if diff.nnz == 0:
        return np.zeros(0, dtype=np.int32), csr_matrix((0, n_cols), dtype=np.float64)
    diff.data[np.abs(diff.data) <= 1e-11] = 0.0
    diff.eliminate_zeros()
    if diff.nnz == 0:
        return np.zeros(0, dtype=np.int32), csr_matrix((0, n_cols), dtype=np.float64)
    u_asu = np.nonzero(np.diff(diff.indptr) > 0)[0].astype(np.int32)
    return u_asu, diff[u_asu]


def _diff_sparse_vec(v_alt: np.ndarray, v_ref: np.ndarray):
    dv = v_alt - v_ref
    u_idx = np.nonzero(np.abs(dv) > 1e-11)[0].astype(np.int32)
    if len(u_idx) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
    return u_idx, dv[u_idx].astype(np.float64)


class ChemicalSiteBasis:
    """Sparse precomputed ASU hydration & IT92 `Delta F_calc` basis over ambiguous macromolecular chemical sites."""

    def __init__(self, sites, alt_records, n_pmf: int, n_hpol: int):
        self.sites = sites                  # list of site metadata dicts
        self.alt_records = alt_records      # flat list of length n_zeta (one per non-reference state s >= 1)
        self.n_sites = len(sites)
        self.n_zeta = len(alt_records)
        self.n_pmf = int(n_pmf)
        self.n_hpol = int(n_hpol)

    def probs_and_kl(self, zeta):
        """Return `(p_alt_flat, site_probs_list, kl_sum, dkl_dzeta)` for unconstrained `zeta` (`zeta_{r,0} == 0`)."""
        z = np.asarray(zeta, dtype=np.float64)
        p_alt = np.zeros(self.n_zeta, dtype=np.float64)
        site_probs = []
        kl_tot = 0.0
        dkl_dz = np.zeros(self.n_zeta, dtype=np.float64)

        for st in self.sites:
            z0 = st["log_prior"]
            sl = st["zeta_slice"]
            u = z0.copy()
            u[1:] += z[sl]
            log_p = u - float(logsumexp(u))
            p = np.exp(log_p)
            log_p0 = st["log_p0"]
            diff_lp = log_p - log_p0
            kl_r = float(np.dot(p, diff_lp))
            kl_tot += kl_r
            # Exact gradient d D_KL(p || p0) / du_s = p_s * ((log p_s - log p0_s) - kl_r)
            dkl_dz[sl] = p[1:] * (diff_lp[1:] - kl_r)
            p_alt[sl] = p[1:]
            site_probs.append(p)
        return p_alt, site_probs, kl_tot, dkl_dz

    def pullback_probs_to_zeta(self, site_probs, dL_dp_alt):
        """Pull gradient `dL / dp_{r,s}` (`s >= 1`, `dL / dp_{r,0} == 0`) back through per-site softmax to `zeta`."""
        gp = np.asarray(dL_dp_alt, dtype=np.float64)
        gz = np.zeros(self.n_zeta, dtype=np.float64)
        for st, p in zip(self.sites, site_probs):
            sl = st["zeta_slice"]
            g_full = np.zeros(len(p), dtype=np.float64)
            g_full[1:] = gp[sl]
            mean_g = float(np.dot(p, g_full))
            gz[sl] = p[1:] * (g_full[1:] - mean_g)
        return gz


def _dihedral_deg_np(p0, p1, p2, p3) -> float:
    b0 = np.asarray(p0, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b1 = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b2 = np.asarray(p3, dtype=np.float64) - np.asarray(p2, dtype=np.float64)
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return 0.0
    b1u = b1 / n1
    v = b0 - float(np.dot(b0, b1u)) * b1u
    w = b2 - float(np.dot(b2, b1u)) * b1u
    return float(np.degrees(np.arctan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w)))))


def build_chemical_site_basis(
    pdb_path: str,
    grid: ASUGrid,
    spec: WaterFieldSpec,
    hkl: np.ndarray = None,
    d_hkl: np.ndarray = None,
    site_families=("asn_gln", "his", "asp_glu", "hydroxyl", "cterm"),
    max_sites: int = 160,
    completed_confs=None,
    member_weights: np.ndarray = None,
    nconf: int = 32,
    complete_h: bool = True,
) -> ChemicalSiteBasis:
    """Enumerate single- and multi-altloc `ASN/GLN`, `HIS` (tautomers + 180-deg ring flips), `ASP/GLU`,
    `SER/THR/TYR`, and C-terminal `COO- <-> -CONH2` sites and precompute exact per-conformer sparse deltas.

    Priors `log_prior` are computed strictly from macromolecular solute coordinates and crystal contacts (ZERO `f_obs`
    access), guaranteeing zero leakage into `work_val` or `R_free`.
    """
    n_pmf = spec.n_pmf
    n_hpol = spec.n_hpol
    if (completed_confs is None and not os.path.exists(str(pdb_path))) or spec.n_types < 10:
        return ChemicalSiteBasis([], [], n_pmf, n_hpol)

    from .io import _sample_structure_for_target
    st = _sample_structure_for_target(str(pdb_path)) if os.path.exists(str(pdb_path)) else None
    if st is not None and len(st) == 0:
        return ChemicalSiteBasis([], [], n_pmf, n_hpol)

    if completed_confs is None or member_weights is None:
        _, _, wts_loaded, completed_confs = load_ensemble_with_bfac(
            str(pdb_path), nconf=int(nconf), two_type_heavy_only=False,
            use_lp=spec.use_lp, complete_h=bool(complete_h), return_raw_conformers=True,
        )
        mw = np.asarray(wts_loaded, dtype=np.float64)
    else:
        mw = np.asarray(member_weights, dtype=np.float64)
    M = len(completed_confs)
    if M == 0:
        return ChemicalSiteBasis([], [], n_pmf, n_hpol)

    # Inspect input structure for explicit H presence (so IT92 Delta F_calc matches target.f_calc) and occupancy-weighted
    # polar O/N/S environment (preventing 16x overcounting on 16-altloc models like 1aho_best_so_far)
    pdb_has_explicit_h = False
    explicit_h_by_res = {}
    pol_xyz = []
    pol_occ = []
    pol_ruid = []
    res_uid_map = {}

    def _get_ruid(ch_s: str, seq_i: int, ic_s: str) -> int:
        rk = (ch_s, int(seq_i), ic_s)
        if rk not in res_uid_map:
            res_uid_map[rk] = len(res_uid_map) + 1
        return res_uid_map[rk]

    if st is not None and not os.path.isdir(str(pdb_path)):
        for ch_idx, ch in enumerate(st[0]):
            ch_id = ch.name.strip() or f"#{ch_idx}"
            for r in ch:
                rn_u = r.name.strip().upper()
                if rn_u in ("HOH", "WAT", "DOD"):
                    continue
                ic_id = r.seqid.icode.strip() if r.seqid.icode != "\0" else ""
                ruid = _get_ruid(ch_id, int(r.seqid.num), ic_id)
                for a in r:
                    if a.occ <= 0.0:
                        continue
                    el_u = a.element.name.strip().upper()
                    an_u = a.name.strip().upper()
                    if el_u in ("H", "D"):
                        pdb_has_explicit_h = True
                        explicit_h_by_res.setdefault((ch_id, int(r.seqid.num), ic_id), set()).add(an_u)
                    elif el_u in ("O", "N", "S"):
                        pol_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        pol_occ.append(min(float(a.occ), 1.0))
                        pol_ruid.append(ruid)
    else:
        for m_i, cf in enumerate(completed_confs):
            wm = float(mw[m_i])
            for rec in cf:
                rseq, rname_r, aname_r, elem_r, pos_r, _b_r, ch_id, ic_id = _unpack_atom_rec(rec)
                if rname_r.strip().upper() in ("HOH", "WAT", "DOD"):
                    continue
                el_u = elem_r.strip().upper()
                if el_u in ("O", "N", "S"):
                    pol_xyz.append(list(pos_r))
                    pol_occ.append(wm)
                    pol_ruid.append(_get_ruid(ch_id, int(rseq), ic_id))

    # Build space-group-expanded polar neighbor tree tracking identity-image vs crystal-symmetry-mate origin
    if pol_xyz:
        pol_arr = np.asarray(pol_xyz, dtype=np.float64).reshape(-1, 3)
        occ_arr = np.asarray(pol_occ, dtype=np.float64)
        ruid_arr = np.asarray(pol_ruid, dtype=np.int32)
        sym_pts, sym_occ, sym_ruid, sym_is_id = [], [], [], []
        f_pol = pol_arr @ grid.F.T
        m_vec = grid.f_row_norms * 4.25
        k_max = [int(math.ceil(float(m_vec[a]))) for a in range(3)]
        shifts = np.stack(
            np.meshgrid(
                np.arange(-k_max[0], k_max[0] + 1, dtype=np.float64),
                np.arange(-k_max[1], k_max[1] + 1, dtype=np.float64),
                np.arange(-k_max[2], k_max[2] + 1, dtype=np.float64),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        lo, hi = -m_vec[None, :], 1.0 + m_vec[None, :]
        for op in grid.ops:
            R = np.array(op.rot, dtype=np.float64) / op.DEN
            t = np.array(op.tran, dtype=np.float64) / op.DEN
            is_rot_id = bool(np.all(np.abs(R - np.eye(3)) < 1e-9))
            g0 = f_pol @ R.T
            g = g0 + t
            g_wrap = g - np.floor(g)
            wrap_shift = np.rint(g - g_wrap)
            for s in shifts:
                h = g_wrap + s
                m_in = np.all((h >= lo) & (h < hi), axis=1)
                if np.any(m_in):
                    idx_in = np.nonzero(m_in)[0]
                    # Exact check whether h[idx_in] equals unshifted identity image f_pol[idx_in]
                    is_self_copy = is_rot_id & (np.sum((h[idx_in] - f_pol[idx_in]) ** 2, axis=1) < 1e-10)
                    sym_pts.append(h[idx_in] @ grid.O.T)
                    sym_occ.append(occ_arr[idx_in])
                    sym_ruid.append(ruid_arr[idx_in])
                    sym_is_id.append(is_self_copy)
        if sym_pts:
            sym_pol = np.vstack(sym_pts)
            sym_pol_occ = np.concatenate(sym_occ)
            sym_pol_ruid = np.concatenate(sym_ruid)
            sym_pol_self_img = np.concatenate(sym_is_id)
            tree_pol = cKDTree(sym_pol)
        else:
            sym_pol = np.zeros((0, 3))
            sym_pol_occ = np.zeros(0)
            sym_pol_ruid = np.zeros(0, dtype=np.int32)
            sym_pol_self_img = np.zeros(0, dtype=bool)
            tree_pol = None
    else:
        sym_pol = np.zeros((0, 3))
        sym_pol_occ = np.zeros(0)
        sym_pol_ruid = np.zeros(0, dtype=np.int32)
        sym_pol_self_img = np.zeros(0, dtype=bool)
        tree_pol = None

    tree_pts = cKDTree(grid.asu_xyz) if (get_backend() == "python" or ensure_omp_lib() is None) else None
    stol2 = (0.25 / np.maximum(np.asarray(d_hkl, dtype=np.float64), 1e-6) ** 2) if d_hkl is not None else None
    ff_cache = {}
    use_lp = bool(spec.use_lp)
    fams = set(site_families)

    def _hbond_donor_bonus(d_pos, h_pos, excl_ruid: int = -1):
        """Occupancy-weighted, coordinate-only donor-to-solute-polar H-bond bonus (zero f_obs access)."""
        if tree_pol is None:
            return 0.0
        nbrs = tree_pol.query_ball_point(d_pos, 3.25)
        u_dh = _unit_vec(h_pos - d_pos)
        if u_dh is None:
            return 0.0
        bonus = 0.0
        for j in nbrs:
            if excl_ruid >= 0 and sym_pol_self_img[j] and sym_pol_ruid[j] == excl_ruid:
                continue
            vec = sym_pol[j] - d_pos
            dist = float(np.linalg.norm(vec))
            if dist < 2.38:
                continue
            cos_ang = float(np.dot(u_dh, vec / dist))
            if cos_ang > 0.55:
                bonus += float(sym_pol_occ[j]) * 1.4 * cos_ang * float(expit((3.10 - dist) / 0.18))
        return min(bonus, 2.8)

    def _acceptor_clash_penalty(o_pos, excl_ruid: int = -1):
        """Penalize placing an unprotonated acceptor O within <2.75 A of surrounding polar atoms."""
        if tree_pol is None:
            return 0.0
        nbrs = tree_pol.query_ball_point(o_pos, 2.75)
        pen = 0.0
        for j in nbrs:
            if excl_ruid >= 0 and sym_pol_self_img[j] and sym_pol_ruid[j] == excl_ruid:
                continue
            dist = float(np.linalg.norm(sym_pol[j] - o_pos))
            if 2.10 < dist < 2.75:
                pen += float(sym_pol_occ[j]) * 0.6 * float(expit((2.65 - dist) / 0.12))
        return min(pen, 1.8)

    def _ch_polar_clash_penalty(c_pos, h_pos, excl_ruid: int = -1):
        """Penalize aromatic C-H pointing directly into a close inter-residue polar atom (<3.05 A, MolProbity flip cue)."""
        if tree_pol is None or h_pos is None:
            return 0.0
        nbrs = tree_pol.query_ball_point(c_pos, 3.05)
        u_ch = _unit_vec(h_pos - c_pos)
        if u_ch is None:
            return 0.0
        pen = 0.0
        for j in nbrs:
            if excl_ruid >= 0 and sym_pol_self_img[j] and sym_pol_ruid[j] == excl_ruid:
                continue
            vec = sym_pol[j] - c_pos
            dist = float(np.linalg.norm(vec))
            if dist < 2.20:
                continue
            cos_ang = float(np.dot(u_ch, vec / dist))
            if cos_ang > 0.65:
                pen += float(sym_pol_occ[j]) * 0.9 * cos_ang * float(expit((2.92 - dist) / 0.14))
        return min(pen, 2.0)

    def _has_interres_polar_contact(pt_arr, excl_ruid: int, cutoff: float = 3.55) -> bool:
        if tree_pol is None:
            return False
        for j in tree_pol.query_ball_point(pt_arr, cutoff):
            if sym_pol_self_img[j] and sym_pol_ruid[j] == excl_ruid:
                continue
            if 2.15 <= float(np.linalg.norm(sym_pol[j] - pt_arr)) <= cutoff:
                return True
        return False

    # Index per-conformer residue maps: conf_res[m][(ch_id, rseq, ic_id)] = {"resname": rn_raw, "canon": rn_c, "atoms": {an: (pos, el, biso)}}
    # Also attach any standalone C-terminal amide cap (NHE/NH2/CT2) to the preceding C-terminal residue as NXT/HXT1/HXT2!
    ordered_res_keys = []
    seen_rkeys = set()
    conf_res = [{} for _ in range(M)]
    for m_i, cf in enumerate(completed_confs):
        blocks = []
        cur_k = None
        cur_rn = None
        cur_atoms = {}
        for rec in cf:
            rseq, rn_raw, an_raw, el_raw, pos_r, biso_r, ch_id, ic_id = _unpack_atom_rec(rec)
            rn_u = rn_raw.strip().upper()
            if rn_u in ("HOH", "WAT", "DOD"):
                continue
            an_u = an_raw.strip().upper()
            el_u = "H" if el_raw.strip().upper() == "D" else el_raw.strip().upper()
            rk = (ch_id, int(rseq), ic_id)
            if rk != cur_k or an_u in cur_atoms:
                if cur_k is not None:
                    blocks.append((cur_k, cur_rn, cur_atoms))
                cur_k = rk
                cur_rn = rn_u
                cur_atoms = {an_u: (np.asarray(pos_r, dtype=np.float64), el_u, float(biso_r))}
            else:
                cur_atoms[an_u] = (np.asarray(pos_r, dtype=np.float64), el_u, float(biso_r))
        if cur_k is not None:
            blocks.append((cur_k, cur_rn, cur_atoms))

        for b_i, (rk, rn_u, amap_m) in enumerate(blocks):
            if rn_u in _CTERM_AMIDE_CAPS:
                if b_i > 0 and blocks[b_i - 1][0][0] == rk[0] and "N" in amap_m:
                    prev_atoms = blocks[b_i - 1][2]
                    if "C" in prev_atoms and float(np.linalg.norm(prev_atoms["C"][0] - amap_m["N"][0])) <= 1.72:
                        prev_atoms["NXT"] = amap_m["N"]
                        hs_cap = [amap_m[hk] for hk in ("HN1", "HN2", "H1", "H2", "HT1", "HT2") if hk in amap_m]
                        if len(hs_cap) >= 2:
                            prev_atoms["HXT1"] = hs_cap[0]
                            prev_atoms["HXT2"] = hs_cap[1]
                continue
            conf_res[m_i][rk] = {
                "resname": rn_u,
                "canon": _canon_aa_resname(rn_u),
                "atoms": amap_m,
            }
            if rk not in seen_rkeys:
                seen_rkeys.add(rk)
                ordered_res_keys.append(rk)

    raw_candidates = []
    for rk in ordered_res_keys:
        if not all(rk in conf_res[m_i] for m_i in range(M)):
            continue
        ch_id, seq_num, ic_id = rk
        rn_raw = conf_res[0][rk]["resname"]
        rn = conf_res[0][rk]["canon"]
        res_tag = f"{ch_id}:{rn_raw}{seq_num}{ic_id}"
        ruid = _get_ruid(ch_id, seq_num, ic_id)
        exp_h_set = explicit_h_by_res.get(rk, set())

        # 1. ASN / GLN 180-deg amide flip (single- and multi-altloc)
        if rn in ("ASN", "GLN") and "asn_gln" in fams:
            c_nm, o_nm, n_nm, cb_nm, h1_nm, h2_nm = (
                ("CG", "OD1", "ND2", "CB", "HD21", "HD22") if rn == "ASN"
                else ("CD", "OE1", "NE2", "CG", "HE21", "HE22")
            )
            if all(all(k in conf_res[m_i][rk]["atoms"] for k in (c_nm, o_nm, n_nm, cb_nm)) for m_i in range(M)):
                per_m_locs, per_m_fcs = [], []
                z_acc = np.zeros(2, dtype=np.float64)
                valid_ag = True
                has_amide_h_pdb = (h1_nm in exp_h_set and h2_nm in exp_h_set)
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    wm = float(mw[m_i])
                    p_c = am[c_nm][0]
                    p_o, _, b_o = am[o_nm]
                    p_n, _, b_n = am[n_nm]
                    b_h = 1.2 * b_n
                    hs_0 = [am[h1_nm][0], am[h2_nm][0]] if (h1_nm in am and h2_nm in am) else _amide_nh2_protons(p_n, p_c, p_o)
                    hs_1 = _amide_nh2_protons(p_o, p_c, p_n)
                    if len(hs_0) < 2 or len(hs_1) < 2:
                        valid_ag = False
                        break
                    loc_0 = [(p_o, 0), (p_n, 3), (hs_0[0], 4), (hs_0[1], 4)]
                    loc_1 = [(p_n, 0), (p_o, 3), (hs_1[0], 4), (hs_1[1], 4)]
                    if use_lp:
                        loc_0.extend(_sp2_oxygen_lps(p_o, p_c, p_n, am[cb_nm][0], 10))
                        loc_1.extend(_sp2_oxygen_lps(p_n, p_c, p_o, am[cb_nm][0], 10))
                    fc_0 = [(p_o, "O", b_o, wm), (p_n, "N", b_n, wm)]
                    fc_1 = [(p_n, "O", b_n, wm), (p_o, "N", b_o, wm)]
                    if has_amide_h_pdb:
                        fc_0.extend([(hs_0[0], "H", b_h, wm), (hs_0[1], "H", b_h, wm)])
                        fc_1.extend([(hs_1[0], "H", 1.2 * b_o, wm), (hs_1[1], "H", 1.2 * b_o, wm)])
                    hb0 = _hbond_donor_bonus(p_n, hs_0[0], ruid) + _hbond_donor_bonus(p_n, hs_0[1], ruid) - _acceptor_clash_penalty(p_o, ruid)
                    hb1 = _hbond_donor_bonus(p_o, hs_1[0], ruid) + _hbond_donor_bonus(p_o, hs_1[1], ruid) - _acceptor_clash_penalty(p_n, ruid)
                    z_acc += wm * np.array([0.45 + hb0, hb1], dtype=np.float64)
                    per_m_locs.append([loc_0, loc_1])
                    per_m_fcs.append([fc_0, fc_1])
                if valid_ag:
                    raw_candidates.append((
                        10, res_tag, "asn_gln", ("as_built", "flip_180"), z_acc, per_m_locs, per_m_fcs,
                        {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw,
                         "c_name": c_nm, "o_name": o_nm, "n_name": n_nm, "h_names": (h1_nm, h2_nm)},
                    ))

        # 2. HIS tautomer (HID / HIE / HIP+) AND 180-deg ring orientation (M <-> P / flip)
        elif rn in ("HIS", "HID", "HIE", "HIP") and "his" in fams:
            req_his = ("CA", "CB", "CG", "ND1", "CE1", "NE2", "CD2")
            if all(all(k in conf_res[m_i][rk]["atoms"] for k in req_his) for m_i in range(M)):
                orients = []
                init_tauts = []
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    c2 = _dihedral_deg_np(am["CA"][0], am["CB"][0], am["CG"][0], am["ND1"][0])
                    orients.append("P" if c2 > 0.0 else "M")
                    hd1_in = ("HD1" in am) or (rn in ("HID", "HIP") and "HE2" not in am)
                    he2_in = ("HE2" in am) or (rn in ("HIE", "HIP") and "HD1" not in am)
                    if rn == "HIP" or ("HD1" in am and "HE2" in am):
                        init_tauts.append("HIP")
                    elif hd1_in and not he2_in:
                        init_tauts.append("HID")
                    else:
                        init_tauts.append("HIE")

                has_mixed_orient = (len(set(orients)) > 1)
                uniform_taut = (len(set(init_tauts)) == 1)
                if has_mixed_orient:
                    state_labels = ("as_built", "M_HID", "M_HIE", "M_HIP", "P_HID", "P_HIE", "P_HIP")
                elif uniform_taut:
                    t0 = init_tauts[0]
                    unflipped_rest = tuple(s for s in ("HIE", "HID", "HIP") if s != t0)
                    state_labels = (t0,) + unflipped_rest + ("flip_HID", "flip_HIE", "flip_HIP")
                else:
                    state_labels = ("as_built", "HID", "HIE", "HIP", "flip_HID", "flip_HIE", "flip_HIP")

                per_m_locs, per_m_fcs = [], []
                z_acc = np.zeros(len(state_labels), dtype=np.float64)
                valid_his = True
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    wm = float(mw[m_i])
                    p_cg = am["CG"][0]
                    p_nd1_0, _, b_nd1_0 = am["ND1"]
                    p_cd2_0, _, b_cd2_0 = am["CD2"]
                    p_ce1_0, _, b_ce1_0 = am["CE1"]
                    p_ne2_0, _, b_ne2_0 = am["NE2"]
                    ori_0 = orients[m_i]
                    taut_0 = init_tauts[m_i]

                    def _build_his_geom(do_swap: bool, taut: str, is_exact_state0: bool):
                        if not do_swap:
                            p_nd1, b_nd1 = p_nd1_0, b_nd1_0
                            p_cd2, b_cd2 = p_cd2_0, b_cd2_0
                            p_ce1, b_ce1 = p_ce1_0, b_ce1_0
                            p_ne2, b_ne2 = p_ne2_0, b_ne2_0
                        else:
                            p_nd1, b_nd1 = p_cd2_0, b_cd2_0
                            p_cd2, b_cd2 = p_nd1_0, b_nd1_0
                            p_ne2, b_ne2 = p_ce1_0, b_ce1_0
                            p_ce1, b_ce1 = p_ne2_0, b_ne2_0

                        u_d1 = _unit_vec(_unit_vec(p_nd1 - p_cg) + _unit_vec(p_nd1 - p_ce1))
                        u_e2 = _unit_vec(_unit_vec(p_ne2 - p_ce1) + _unit_vec(p_ne2 - p_cd2))
                        if u_d1 is None or u_e2 is None:
                            return None
                        hd2_bis = _sp2_bisector(p_cd2, p_cg, p_ne2, D_CH_AR)
                        he1_bis = _sp2_bisector(p_ce1, p_nd1, p_ne2, D_CH_AR)
                        hd1_bis = _sp2_bisector(p_nd1, p_cg, p_ce1, D_NH_SP2)
                        he2_bis = _sp2_bisector(p_ne2, p_ce1, p_cd2, D_NH_SP2)
                        hd2_p = am["HD2"][0] if (not do_swap and "HD2" in am) else hd2_bis
                        he1_p = am["HE1"][0] if (not do_swap and "HE1" in am) else he1_bis
                        hd1_p = am["HD1"][0] if (not do_swap and "HD1" in am) else (hd1_bis if hd1_bis is not None else p_nd1 + D_NH_SP2 * u_d1)
                        he2_p = am["HE2"][0] if (not do_swap and "HE2" in am) else (he2_bis if he2_bis is not None else p_ne2 + D_NH_SP2 * u_e2)
                        if hd2_p is None or he1_p is None:
                            return None
                        lp_d1 = p_nd1 + D_LP * u_d1
                        lp_e2 = p_ne2 + D_LP * u_e2

                        la = [(p_cd2, 6), (p_ce1, 6), (hd2_p, 8), (he1_p, 8)]
                        if taut == "HID":
                            la.extend([(p_nd1, 3), (hd1_p, 4), (p_ne2, 2)] + ([(lp_e2, 10)] if use_lp else []))
                        elif taut == "HIE":
                            la.extend([(p_nd1, 2), (p_ne2, 3), (he2_p, 4)] + ([(lp_d1, 10)] if use_lp else []))
                        else:
                            la.extend([(p_nd1, 3), (hd1_p, 5), (p_ne2, 3), (he2_p, 5)])

                        fc = [
                            (p_nd1, "N", b_nd1, wm), (p_cd2, "C", b_cd2, wm),
                            (p_ce1, "C", b_ce1, wm), (p_ne2, "N", b_ne2, wm),
                        ]
                        if pdb_has_explicit_h:
                            if not is_exact_state0 or "HD2" in exp_h_set:
                                fc.append((hd2_p, "H", 1.2 * b_cd2, wm))
                            if not is_exact_state0 or "HE1" in exp_h_set:
                                fc.append((he1_p, "H", 1.2 * b_ce1, wm))
                            if is_exact_state0:
                                if "HD1" in exp_h_set:
                                    fc.append((hd1_p, "H", 1.2 * b_nd1, wm))
                                if "HE2" in exp_h_set:
                                    fc.append((he2_p, "H", 1.2 * b_ne2, wm))
                            else:
                                if taut in ("HID", "HIP"):
                                    fc.append((hd1_p, "H", 1.2 * b_nd1, wm))
                                if taut in ("HIE", "HIP"):
                                    fc.append((he2_p, "H", 1.2 * b_ne2, wm))

                        ch_pen = _ch_polar_clash_penalty(p_cd2, hd2_p, ruid) + _ch_polar_clash_penalty(p_ce1, he1_p, ruid)
                        if taut == "HID":
                            zp = -0.20 + _hbond_donor_bonus(p_nd1, hd1_p, ruid) - _acceptor_clash_penalty(p_ne2, ruid) - ch_pen
                        elif taut == "HIE":
                            zp = 0.00 + _hbond_donor_bonus(p_ne2, he2_p, ruid) - _acceptor_clash_penalty(p_nd1, ruid) - ch_pen
                        else:
                            zp = -0.85 + 0.8 * (_hbond_donor_bonus(p_nd1, hd1_p, ruid) + _hbond_donor_bonus(p_ne2, he2_p, ruid)) - ch_pen
                        if do_swap and not has_mixed_orient:
                            zp -= 0.55
                        return la, fc, zp

                    m_locs, m_fcs, m_zps = [], [], []
                    for idx_s, lbl in enumerate(state_labels):
                        if idx_s == 0:
                            res_g = _build_his_geom(False, taut_0, True)
                        elif lbl.startswith("M_"):
                            res_g = _build_his_geom(ori_0 == "P", lbl[2:], False)
                        elif lbl.startswith("P_"):
                            res_g = _build_his_geom(ori_0 == "M", lbl[2:], False)
                        elif lbl.startswith("flip_"):
                            res_g = _build_his_geom(True, lbl[5:], False)
                        else:
                            res_g = _build_his_geom(False, lbl, False)
                        if res_g is None:
                            valid_his = False
                            break
                        m_locs.append(res_g[0])
                        m_fcs.append(res_g[1])
                        m_zps.append(res_g[2] + (0.35 if idx_s == 0 and not has_mixed_orient else (0.15 if idx_s == 0 else 0.0)))
                    if not valid_his:
                        break
                    per_m_locs.append(m_locs)
                    per_m_fcs.append(m_fcs)
                    z_acc += wm * np.asarray(m_zps, dtype=np.float64)

                if valid_his:
                    raw_candidates.append((
                        9, res_tag, "his", state_labels, z_acc, per_m_locs, per_m_fcs,
                        {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw,
                         "has_mixed_orient": has_mixed_orient},
                    ))

        # 3. ASP / GLU carboxylate vs neutral COOH (single- and multi-altloc)
        elif rn in ("ASP", "GLU") and "asp_glu" in fams:
            c_nm, o1_nm, o2_nm, cb_nm = (
                ("CG", "OD1", "OD2", "CB") if rn == "ASP" else ("CD", "OE1", "OE2", "CG")
            )
            if all(all(k in conf_res[m_i][rk]["atoms"] for k in (c_nm, o1_nm, o2_nm, cb_nm)) for m_i in range(M)):
                per_m_locs, per_m_fcs = [], []
                z_acc = np.zeros(3, dtype=np.float64)
                valid_de = True
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    wm = float(mw[m_i])
                    p_c = am[c_nm][0]
                    p_cb = am[cb_nm][0]
                    p_o1, _, b_o1 = am[o1_nm]
                    p_o2, _, b_o2 = am[o2_nm]

                    def _cooh_h(p_oh, p_other):
                        u_oc = _unit_vec(p_c - p_oh)
                        u_oo = _unit_vec(p_other - p_oh)
                        if u_oc is None or u_oo is None:
                            return None
                        v_p = _unit_vec(u_oo - float(np.dot(u_oo, u_oc)) * u_oc)
                        if v_p is None:
                            return None
                        ang = math.radians(112.0)
                        return p_oh + D_OH * (math.cos(ang) * u_oc + math.sin(ang) * v_p)

                    h_o1 = _cooh_h(p_o1, p_o2)
                    h_o2 = _cooh_h(p_o2, p_o1)
                    if h_o1 is None or h_o2 is None:
                        valid_de = False
                        break
                    loc_0 = [(p_o1, 1), (p_o2, 1)]
                    loc_1 = [(p_o1, 2), (h_o1, 4), (p_o2, 0)]
                    loc_2 = [(p_o1, 0), (p_o2, 2), (h_o2, 4)]
                    if use_lp:
                        loc_0.extend(_sp2_oxygen_lps(p_o1, p_c, p_o2, p_cb, 11))
                        loc_0.extend(_sp2_oxygen_lps(p_o2, p_c, p_o1, p_cb, 11))
                        loc_1.extend(_sp3_hydroxyl_lps(p_o1, p_c, h_o1))
                        loc_1.extend(_sp2_oxygen_lps(p_o2, p_c, p_o1, p_cb, 10))
                        loc_2.extend(_sp2_oxygen_lps(p_o1, p_c, p_o2, p_cb, 10))
                        loc_2.extend(_sp3_hydroxyl_lps(p_o2, p_c, h_o2))
                    fc_0 = []
                    fc_1 = [(h_o1, "H", 1.2 * b_o1, wm)] if pdb_has_explicit_h else []
                    fc_2 = [(h_o2, "H", 1.2 * b_o2, wm)] if pdb_has_explicit_h else []
                    z_acc += wm * np.array([
                        2.60,
                        _hbond_donor_bonus(p_o1, h_o1, ruid),
                        _hbond_donor_bonus(p_o2, h_o2, ruid),
                    ], dtype=np.float64)
                    per_m_locs.append([loc_0, loc_1, loc_2])
                    per_m_fcs.append([fc_0, fc_1, fc_2])
                if valid_de:
                    raw_candidates.append((
                        6, res_tag, "asp_glu", ("COO-", f"{o1_nm}_H", f"{o2_nm}_H"), z_acc,
                        per_m_locs, per_m_fcs,
                        {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw},
                    ))

        # 4. SER / THR / TYR rotatable -OH + LP_sp3 (single- and multi-altloc)
        elif rn in ("SER", "THR", "TYR") and "hydroxyl" in fams:
            c_nm, o_nm, ref_nm, h_nm = (
                ("CB", "OG", "CA", "HG") if rn == "SER"
                else (("CB", "OG1", "CA", "HG1") if rn == "THR" else ("CZ", "OH", "CE1", "HH"))
            )
            if all(all(k in conf_res[m_i][rk]["atoms"] for k in (c_nm, o_nm, ref_nm)) for m_i in range(M)):
                angles = (0.0, math.radians(120.0), math.radians(-120.0)) if rn != "TYR" else (0.0, math.pi)
                labels = ("rot_0", "rot_+120", "rot_-120") if rn != "TYR" else ("rot_0", "rot_180")
                per_m_locs, per_m_fcs = [], []
                z_acc = np.zeros(len(angles), dtype=np.float64)
                valid_oh = True
                has_explicit_oh = (h_nm in exp_h_set)
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    wm = float(mw[m_i])
                    p_c = am[c_nm][0]
                    p_o, _, b_o = am[o_nm]
                    p_ref = am[ref_nm][0]
                    axis_co = _unit_vec(p_o - p_c)
                    if axis_co is None:
                        valid_oh = False
                        break
                    if h_nm in am:
                        h0 = am[h_nm][0]
                    else:
                        u_oc = -axis_co
                        v_cr = p_ref - p_c
                        p_perp = _unit_vec(v_cr - float(np.dot(v_cr, u_oc)) * u_oc)
                        if p_perp is None:
                            valid_oh = False
                            break
                        ang_tet = math.radians(109.5)
                        h0 = p_o + D_OH * (math.cos(ang_tet) * u_oc - math.sin(ang_tet) * p_perp)
                    m_locs, m_fcs, m_zps = [], [], []
                    for idx_a, ang in enumerate(angles):
                        h_s = h0 if idx_a == 0 else _rotate_around_axis(h0, p_o, axis_co, ang)
                        la = [(h_s, 4)] + (_sp3_hydroxyl_lps(p_o, p_c, h_s) if use_lp else [])
                        m_locs.append(la)
                        m_fcs.append([(h_s, "H", 1.2 * b_o, wm)] if has_explicit_oh else [])
                        m_zps.append((0.35 if idx_a == 0 else 0.0) + _hbond_donor_bonus(p_o, h_s, ruid))
                    per_m_locs.append(m_locs)
                    per_m_fcs.append(m_fcs)
                    z_acc += wm * np.asarray(m_zps, dtype=np.float64)
                if valid_oh:
                    raw_candidates.append((
                        4, res_tag, "hydroxyl", labels, z_acc, per_m_locs, per_m_fcs,
                        {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw, "h_name": h_nm},
                    ))

        # 5. C-terminal carboxylate (COO-) <-> primary amide (-CONH2, 0 deg & 180 deg) on any residue with OXT or NXT
        if ("cterm" in fams or "cterm_all" in fams) and rn in ("ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU",
                                                               "GLY", "HIS", "HID", "HIE", "HIP", "ILE", "LEU", "LYS",
                                                               "MET", "MSE", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"):
            has_cooh_ct = all(all(k in conf_res[m_i][rk]["atoms"] for k in ("CA", "C", "O", "OXT")) and "NXT" not in conf_res[m_i][rk]["atoms"] for m_i in range(M))
            has_amide_ct = all(all(k in conf_res[m_i][rk]["atoms"] for k in ("CA", "C", "NXT")) and ("O" in conf_res[m_i][rk]["atoms"] or "OXT" in conf_res[m_i][rk]["atoms"]) for m_i in range(M))
            if has_cooh_ct:
                # Gate COO- -> CONH2 candidate enumeration on having at least one inter-residue polar crystal contact
                # within 3.55 A (unless 'cterm_all' requested), avoiding false amidation of bulk-dangling termini
                contact_ok = ("cterm_all" in fams) or any(
                    _has_interres_polar_contact(conf_res[m_i][rk]["atoms"]["O"][0], ruid, 3.55)
                    or _has_interres_polar_contact(conf_res[m_i][rk]["atoms"]["OXT"][0], ruid, 3.55)
                    for m_i in range(M)
                )
                if contact_ok:
                    ct_labels = ("COO-", "CONH2_O_is_N", "CONH2_OXT_is_N")
                    per_m_locs, per_m_fcs = [], []
                    z_acc = np.zeros(3, dtype=np.float64)
                    valid_ct = True
                    for m_i in range(M):
                        am = conf_res[m_i][rk]["atoms"]
                        wm = float(mw[m_i])
                        p_ca = am["CA"][0]
                        p_c = am["C"][0]
                        p_o, _, b_o = am["O"]
                        p_oxt, _, b_oxt = am["OXT"]
                        hs_o = _amide_nh2_protons(p_o, p_c, p_oxt, r_nh=D_NH_SP2)
                        hs_oxt = _amide_nh2_protons(p_oxt, p_c, p_o, r_nh=D_NH_SP2)
                        if len(hs_o) < 2 or len(hs_oxt) < 2:
                            valid_ct = False
                            break
                        # State 0: as-built COO- (matching field.py: O -> 0 + LP_sp2, OXT -> 1 + LP_neg)
                        loc_0 = [(p_o, 0), (p_oxt, 1)]
                        loc_1 = [(p_oxt, 0), (p_o, 3), (hs_o[0], 4), (hs_o[1], 4)]
                        loc_2 = [(p_o, 0), (p_oxt, 3), (hs_oxt[0], 4), (hs_oxt[1], 4)]
                        if use_lp:
                            loc_0.extend(_sp2_oxygen_lps(p_o, p_c, p_oxt, p_ca, 10))
                            loc_0.extend(_sp2_oxygen_lps(p_oxt, p_c, p_o, p_ca, 11))
                            loc_1.extend(_sp2_oxygen_lps(p_oxt, p_c, p_o, p_ca, 10))
                            loc_2.extend(_sp2_oxygen_lps(p_o, p_c, p_oxt, p_ca, 10))
                        fc_0 = [(p_o, "O", b_o, wm), (p_oxt, "O", b_oxt, wm)]
                        fc_1 = [(p_oxt, "O", b_oxt, wm), (p_o, "N", b_o, wm)]
                        fc_2 = [(p_o, "O", b_o, wm), (p_oxt, "N", b_oxt, wm)]
                        if pdb_has_explicit_h:
                            fc_1.extend([(hs_o[0], "H", 1.2 * b_o, wm), (hs_o[1], "H", 1.2 * b_o, wm)])
                            fc_2.extend([(hs_oxt[0], "H", 1.2 * b_oxt, wm), (hs_oxt[1], "H", 1.2 * b_oxt, wm)])
                        zp0 = 0.85 - _acceptor_clash_penalty(p_o, ruid) - _acceptor_clash_penalty(p_oxt, ruid)
                        zp1 = _hbond_donor_bonus(p_o, hs_o[0], ruid) + _hbond_donor_bonus(p_o, hs_o[1], ruid) - _acceptor_clash_penalty(p_oxt, ruid)
                        zp2 = _hbond_donor_bonus(p_oxt, hs_oxt[0], ruid) + _hbond_donor_bonus(p_oxt, hs_oxt[1], ruid) - _acceptor_clash_penalty(p_o, ruid)
                        z_acc += wm * np.array([zp0, zp1, zp2], dtype=np.float64)
                        per_m_locs.append([loc_0, loc_1, loc_2])
                        per_m_fcs.append([fc_0, fc_1, fc_2])
                    if valid_ct:
                        raw_candidates.append((
                            10, f"{res_tag}:cterm", "cterm", ct_labels, z_acc, per_m_locs, per_m_fcs,
                            {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw, "init_mode": "cooh"},
                        ))
            elif has_amide_ct:
                ct_labels = ("CONH2_as_built", "CONH2_flip_180", "COO-")
                per_m_locs, per_m_fcs = [], []
                z_acc = np.zeros(3, dtype=np.float64)
                valid_ct = True
                has_hxt_pdb = ("HXT1" in exp_h_set and "HXT2" in exp_h_set)
                for m_i in range(M):
                    am = conf_res[m_i][rk]["atoms"]
                    wm = float(mw[m_i])
                    p_ca = am["CA"][0]
                    p_c = am["C"][0]
                    o_key = "O" if "O" in am else "OXT"
                    p_o, _, b_o = am[o_key]
                    p_n, _, b_n = am["NXT"]
                    hs_0 = [am["HXT1"][0], am["HXT2"][0]] if ("HXT1" in am and "HXT2" in am) else _amide_nh2_protons(p_n, p_c, p_o, r_nh=D_NH_SP2)
                    hs_1 = _amide_nh2_protons(p_o, p_c, p_n, r_nh=D_NH_SP2)
                    if len(hs_0) < 2 or len(hs_1) < 2:
                        valid_ct = False
                        break
                    loc_0 = [(p_o, 0), (p_n, 3), (hs_0[0], 4), (hs_0[1], 4)]
                    loc_1 = [(p_n, 0), (p_o, 3), (hs_1[0], 4), (hs_1[1], 4)]
                    loc_2 = [(p_o, 0), (p_n, 1)]
                    if use_lp:
                        loc_0.extend(_sp2_oxygen_lps(p_o, p_c, p_n, p_ca, 10))
                        loc_1.extend(_sp2_oxygen_lps(p_n, p_c, p_o, p_ca, 10))
                        loc_2.extend(_sp2_oxygen_lps(p_o, p_c, p_n, p_ca, 10))
                        loc_2.extend(_sp2_oxygen_lps(p_n, p_c, p_o, p_ca, 11))
                    fc_0 = [(p_o, "O", b_o, wm), (p_n, "N", b_n, wm)]
                    fc_1 = [(p_n, "O", b_n, wm), (p_o, "N", b_o, wm)]
                    fc_2 = [(p_o, "O", b_o, wm), (p_n, "O", b_n, wm)]
                    if pdb_has_explicit_h:
                        if has_hxt_pdb:
                            fc_0.extend([(hs_0[0], "H", 1.2 * b_n, wm), (hs_0[1], "H", 1.2 * b_n, wm)])
                        fc_1.extend([(hs_1[0], "H", 1.2 * b_o, wm), (hs_1[1], "H", 1.2 * b_o, wm)])
                    zp0 = 0.45 + _hbond_donor_bonus(p_n, hs_0[0], ruid) + _hbond_donor_bonus(p_n, hs_0[1], ruid) - _acceptor_clash_penalty(p_o, ruid)
                    zp1 = _hbond_donor_bonus(p_o, hs_1[0], ruid) + _hbond_donor_bonus(p_o, hs_1[1], ruid) - _acceptor_clash_penalty(p_n, ruid)
                    zp2 = -0.25 - _acceptor_clash_penalty(p_o, ruid) - _acceptor_clash_penalty(p_n, ruid)
                    z_acc += wm * np.array([zp0, zp1, zp2], dtype=np.float64)
                    per_m_locs.append([loc_0, loc_1, loc_2])
                    per_m_fcs.append([fc_0, fc_1, fc_2])
                if valid_ct:
                    raw_candidates.append((
                        10, f"{res_tag}:cterm", "cterm", ct_labels, z_acc, per_m_locs, per_m_fcs,
                        {"chain": ch_id, "seqnum": seq_num, "icode": ic_id, "resname": rn_raw, "init_mode": "amide"},
                    ))

    # Prioritize highest-leverage chemical sites (ASN/GLN flips, C-term amides, & HIS flips/tautomers first)
    raw_candidates.sort(key=lambda x: -x[0])
    raw_candidates = raw_candidates[:int(max_sites)]

    sites = []
    alt_records = []
    z_cursor = 0
    for _prio, res_tag, fam, state_labels, z_prior, per_m_locs, per_m_fcs, meta in raw_candidates:
        n_states = len(state_labels)
        n_alt = n_states - 1

        # Group conformers sharing identical rounded local geometry (K_u == 1 for single-conformer residues -> fast path!)
        grp_map = {}
        grp_order = []
        for m_i in range(M):
            sig = tuple(
                (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4), int(tp))
                for st_l in per_m_locs[m_i] for pt, tp in st_l
            )
            if sig not in grp_map:
                grp_map[sig] = [m_i]
                grp_order.append(sig)
            else:
                grp_map[sig].append(m_i)

        is_single_geom = (len(grp_order) == 1)
        all_fc_0 = [spec_a for m_i in range(M) for spec_a in per_m_fcs[m_i][0]]
        fc_ref = (
            _calc_atom_list_fcalc(grid.cell, grid.sg, hkl, stol2, all_fc_0, ff_cache)
            if (hkl is not None and stol2 is not None) else None
        )

        # Precompute reference state-0 ASU fields for each unique conformer geometry group
        ref_fields_by_grp = []
        for sig in grp_order:
            m0 = grp_map[sig][0]
            ref_fields_by_grp.append(_local_asu_fields(grid, tree_pts, per_m_locs[m0][0], spec.n_types, spec.use_hpol))

        any_effect = False
        site_alts = []
        for s in range(1, n_states):
            all_fc_s = [spec_a for m_i in range(M) for spec_a in per_m_fcs[m_i][s]]
            dfc = (
                _calc_atom_list_fcalc(grid.cell, grid.sg, hkl, stol2, all_fc_s, ff_cache) - fc_ref
                if fc_ref is not None else None
            )
            if is_single_geom:
                o_ref, h_ref, st_ref = ref_fields_by_grp[0]
                o_s, h_s, st_s = _local_asu_fields(grid, tree_pts, per_m_locs[0][s], spec.n_types, spec.use_hpol)
                u_o, csr_o = _diff_sparse_matrix(o_s, o_ref, n_pmf)
                u_h, csr_h = _diff_sparse_matrix(h_s, h_ref, n_hpol) if spec.use_hpol else (
                    np.zeros(0, dtype=np.int32), csr_matrix((0, max(n_hpol, 1)), dtype=np.float64)
                )
                u_st, d_st = _diff_sparse_vec(st_s, st_ref) if spec.use_hpol else (
                    np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
                )
                if len(u_o) > 0 or len(u_h) > 0 or (dfc is not None and float(np.max(np.abs(dfc))) > 1e-6):
                    any_effect = True
                site_alts.append({
                    "groups": None,
                    "u_o": u_o, "csr_o": csr_o,
                    "u_h": u_h, "csr_h": csr_h,
                    "u_st": u_st, "d_st": d_st,
                    "dfc": dfc,
                    "state_label": state_labels[s],
                    "res_tag": res_tag,
                    "family": fam,
                })
            else:
                groups_s = []
                for g_i, sig in enumerate(grp_order):
                    m_list = grp_map[sig]
                    m0 = m_list[0]
                    o_ref, h_ref, st_ref = ref_fields_by_grp[g_i]
                    o_s, h_s, st_s = _local_asu_fields(grid, tree_pts, per_m_locs[m0][s], spec.n_types, spec.use_hpol)
                    u_o, csr_o = _diff_sparse_matrix(o_s, o_ref, n_pmf)
                    u_h, csr_h = _diff_sparse_matrix(h_s, h_ref, n_hpol) if spec.use_hpol else (
                        np.zeros(0, dtype=np.int32), csr_matrix((0, max(n_hpol, 1)), dtype=np.float64)
                    )
                    u_st, d_st = _diff_sparse_vec(st_s, st_ref) if spec.use_hpol else (
                        np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
                    )
                    if len(u_o) > 0 or len(u_h) > 0 or len(u_st) > 0:
                        any_effect = True
                        groups_s.append({
                            "m_idx": np.asarray(m_list, dtype=np.int32),
                            "u_o": u_o, "csr_o": csr_o,
                            "u_h": u_h, "csr_h": csr_h,
                            "u_st": u_st, "d_st": d_st,
                        })
                if dfc is not None and float(np.max(np.abs(dfc))) > 1e-6:
                    any_effect = True
                site_alts.append({
                    "groups": groups_s,
                    "u_o": np.zeros(0, dtype=np.int32), "csr_o": None,
                    "u_h": np.zeros(0, dtype=np.int32), "csr_h": None,
                    "u_st": np.zeros(0, dtype=np.int32), "d_st": np.zeros(0, dtype=np.float64),
                    "dfc": dfc,
                    "state_label": state_labels[s],
                    "res_tag": res_tag,
                    "family": fam,
                })
        if not any_effect:
            continue
        sl = slice(z_cursor, z_cursor + n_alt)
        z_cursor += n_alt
        log_p0 = z_prior - float(logsumexp(z_prior))
        sites.append({
            "res_tag": res_tag,
            "family": fam,
            "state_labels": state_labels,
            "log_prior": z_prior,
            "log_p0": log_p0,
            "p0": np.exp(log_p0),
            "zeta_slice": sl,
            "meta": meta,
        })
        alt_records.extend(site_alts)

    return ChemicalSiteBasis(sites, alt_records, n_pmf, n_hpol)


def _eval_target_with_dfc(target: ReciprocalTarget, f_part: np.ndarray, dfc: np.ndarray = None,
                          kmask_mode: str = "global_scalar", compute_grad: bool = True):
    """Evaluate reciprocal amplitude loss & exact complex gradients wrt BOTH `f_part` and `f_calc` on `target.work_mask`."""
    assert not np.any(target.work_mask & target.free_mask), "R-FREE LEAK BLOCKED IN CHEMFIT!"
    fc_eff = target.f_calc if dfc is None else (target.f_calc + dfc)
    w = target.work_mask
    fr = target.free_mask
    inv_norm = 1.0 / max(target.work_fo2_sum, 1e-12)

    if dfc is not None:
        t_eff = ReciprocalTarget(
            target.hkl, target.f_obs, target.work_mask, target.free_mask,
            fc_eff, target.k_tot, target.bin_idx, target.n_bins, target.d_hkl,
            train_mask=target.train_mask, val_mask=target.val_mask, spacegroup=target.spacegroup,
        )
    else:
        t_eff = target

    if kmask_mode == "fixed_one":
        u_tot = t_eff.k_tot * (fc_eff + f_part)
        au = np.abs(u_tot)
        k0 = float(np.sum(au[w] * t_eff.f_obs[w]) / max(float(np.sum(au[w] ** 2)), 1e-12))
        kb = 1.0
        fm = k0 * u_tot
        k_vec = np.full(t_eff.n_bins, 1.0, dtype=np.float64)
    elif kmask_mode == "global_scalar":
        k0, kb = t_eff._solve_global_scalar_k0_kb(f_part, w)
        fm = k0 * t_eff.k_tot * (fc_eff + kb * f_part)
        k_vec = np.full(t_eff.n_bins, kb, dtype=np.float64)
    else:
        from .field import fit_kmask_per_bin
        k_bins, k_hkl = fit_kmask_per_bin(
            fc_eff, f_part, t_eff.k_tot, t_eff.f_obs, w, t_eff.bin_idx, t_eff.n_bins, loss_type="l2"
        )
        k0 = 1.0
        kb = k_hkl
        fm = t_eff.k_tot * (fc_eff + k_hkl * f_part)
        k_vec = k_bins

    afm = np.maximum(np.abs(fm), 1e-12)
    res = afm - t_eff.f_obs
    loss = 0.5 * float(np.sum(res[w] ** 2)) * inv_norm
    r_work = float(np.sum(np.abs(res[w])) / max(t_eff.work_fo_sum, 1e-12))
    r_free = float(np.sum(np.abs(res[fr])) / t_eff.free_fo_sum) if np.any(fr) and t_eff.free_fo_sum > 0 else float("nan")

    if not compute_grad:
        return loss, None, None, r_work, r_free, k_vec

    phase_unit = fm[w] / afm[w]
    base_g = (res[w] * inv_norm) * (k0 * t_eff.k_tot[w]) * phase_unit
    dL_dFc = np.zeros_like(f_part, dtype=np.complex128)
    dL_dFc[w] = base_g
    dL_dFpart = np.zeros_like(f_part, dtype=np.complex128)
    if np.ndim(kb) == 0:
        dL_dFpart[w] = float(kb) * base_g
    else:
        dL_dFpart[w] = kb[w] * base_g
    return loss, dL_dFpart, dL_dFc, r_work, r_free, k_vec


def eval_blind_rval_chem(target_full: ReciprocalTarget, f_part: np.ndarray, dfc: np.ndarray = None,
                         kmask_mode: str = "global_scalar"):
    """Evaluate `(r_train, r_val, r_work, r_free)` fitting scale factors strictly on `train_mask` (`free_mask` untouched)."""
    fc_eff = target_full.f_calc if dfc is None else (target_full.f_calc + dfc)
    t_eval = ReciprocalTarget(
        target_full.hkl, target_full.f_obs, target_full.work_mask, target_full.free_mask,
        fc_eff, target_full.k_tot, target_full.bin_idx, target_full.n_bins, target_full.d_hkl,
        train_mask=target_full.train_mask, val_mask=target_full.val_mask, spacegroup=target_full.spacegroup,
    )
    return t_eval.eval_blind_rval(f_part, kmask_mode=kmask_mode)


def chem_loss_and_grad(
    spec: WaterFieldSpec,
    ds,
    renderer: MultiBRenderer,
    target: ReciprocalTarget,
    z_mob_m: np.ndarray,
    adapter: CrystalChemAdapter,
    gamma: np.ndarray,
    site_basis: ChemicalSiteBasis = None,
    p_alt_override: np.ndarray = None,
    zeta: np.ndarray = None,
    include_atomic_dfc: bool = True,
    displace_mode: str = "none",
    keep_asu: np.ndarray = None,
    kmask_mode: str = "global_scalar",
    lam_gamma: float = 2e-4,
    lam_kl: float = 1.5e-4,
    compute_grad: bool = True,
    strict_val_blind: bool = False,
):
    """Unified forward & exact analytical reverse-mode gradient for `(gamma, zeta)` on `target.work_mask`."""
    assert not np.any(target.work_mask & target.free_mask), "FREE SET LEAK IN CHEM_LOSS_AND_GRAD!"
    if strict_val_blind:
        assert not np.any(target.work_mask & target.val_mask), "VAL SET LEAK IN STRICT BLIND CHEM FIT!"

    grid = ds.grid
    M = ds.M
    n_asu = grid.n_asu
    mw = ds.mw
    w_fft = renderer.fft_workers

    theta, pb_gamma = adapter.theta_and_pullback(gamma)
    w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, _ = spec.unpack_all(theta)
    g_arr = np.asarray(gamma, dtype=np.float64)
    eg0, eg1, eg2, g3 = math.exp(float(g_arr[0])), math.exp(float(g_arr[1])), math.exp(float(g_arr[2])), float(g_arr[3])
    U5_base, rh0_base = adapter.get_ds_basis(ds)

    # 1. Baseline solute potential U_sol (exact float64 linear combination of 5 cached basis channels)
    c5 = np.array([1.0, eg0 - 1.0, eg1 - 1.0, eg2 - 1.0, g3], dtype=np.float64)
    U_sol = (U5_base @ c5).reshape(M, n_asu)

    E2d = getattr(ds, "E_feats_2d", None)
    if spec.use_epol and E2d is not None and w_epol is not None:
        U_sol = U_sol + (E2d @ w_epol).reshape(M, n_asu)

    has_sites = (site_basis is not None and site_basis.n_zeta > 0 and (zeta is not None or p_alt_override is not None))
    if has_sites:
        if p_alt_override is not None:
            p_alt = np.asarray(p_alt_override, dtype=np.float64)
            site_probs, kl_val, dkl_dzeta = None, 0.0, np.zeros(site_basis.n_zeta, dtype=np.float64)
        else:
            p_alt, site_probs, kl_val, dkl_dzeta = site_basis.probs_and_kl(zeta)
    else:
        p_alt, site_probs, kl_val, dkl_dzeta = None, None, 0.0, np.zeros(0, dtype=np.float64)

    du_list = []
    dfc_tot = None
    if has_sites:
        for k, rec in enumerate(site_basis.alt_records):
            pk = float(p_alt[k])
            if rec.get("groups") is not None:
                du_grps = []
                for grp in rec["groups"]:
                    u_o = grp["u_o"]
                    if len(u_o):
                        du_g = grp["csr_o"] @ w_pmf
                        du_grps.append(du_g)
                        if pk > 0.0:
                            U_sol[np.ix_(grp["m_idx"], u_o)] += pk * du_g[None, :]
                    else:
                        du_grps.append(None)
                du_list.append(du_grps)
            else:
                du_k = rec["csr_o"] @ w_pmf if len(rec["u_o"]) else None
                du_list.append(du_k)
                if du_k is not None and pk > 0.0:
                    U_sol[:, rec["u_o"]] += pk * du_k[None, :]
            if include_atomic_dfc and rec["dfc"] is not None and pk > 0.0:
                dfc_tot = (pk * rec["dfc"]) if dfc_tot is None else (dfc_tot + pk * rec["dfc"])

    gO_m_raw, _, tape = _run_oz_and_pauli_forward(
        spec, grid, U_sol, mw, logit_alpha, v_oz, w_tet, getattr(ds, "F_hbsol", None),
        need_grad=compute_grad, fft_workers=w_fft,
    )

    # 2. Water-H polarization field
    has_hpol = bool(spec.use_hpol and w_hpol is not None and rh0_base is not None)
    drh_list = []
    if has_hpol:
        raw_h = (eg1 * rh0_base).reshape(M, n_asu)
        lster = np.log(np.maximum(ds.steric_H_64, 1e-37))
        if has_sites:
            for k, rec in enumerate(site_basis.alt_records):
                pk = float(p_alt[k])
                if rec.get("groups") is not None:
                    drh_grps = []
                    for grp in rec["groups"]:
                        m_idx = grp["m_idx"]
                        u_h = grp["u_h"]
                        if len(u_h):
                            drh_g = grp["csr_h"] @ w_hpol
                            drh_grps.append(drh_g)
                            if pk > 0.0:
                                raw_h[np.ix_(m_idx, u_h)] += pk * drh_g[None, :]
                        else:
                            drh_grps.append(None)
                        u_st = grp["u_st"]
                        if len(u_st) and pk > 0.0:
                            lster[np.ix_(m_idx, u_st)] += pk * grp["d_st"][None, :]
                    drh_list.append(drh_grps)
                else:
                    drh_k = rec["csr_h"] @ w_hpol if len(rec["u_h"]) else None
                    drh_list.append(drh_k)
                    if drh_k is not None and pk > 0.0:
                        raw_h[:, rec["u_h"]] += pk * drh_k[None, :]
                    if len(rec["u_st"]) and pk > 0.0:
                        lster[:, rec["u_st"]] += pk * rec["d_st"][None, :]
        ster_m = np.exp(lster)
        th_h = np.tanh(raw_h)
        gH_m_raw = ster_m * th_h
    else:
        ster_m = th_h = gH_m_raw = None

    if displace_mode == "pre" and keep_asu is not None:
        gO_m = gO_m_raw * keep_asu[None, :]
        gH_m = (gH_m_raw * keep_asu[None, :]) if gH_m_raw is not None else None
    else:
        gO_m, gH_m = gO_m_raw, gH_m_raw

    g_hat, B_eff_asu, pb_render = renderer.render_and_pullback(
        gO_m, gH_m, mw, z_mob_m, scale_k=1.0, compute_grad=compute_grad,
        b_intr_asu=getattr(ds, "B_intr_asu", None),
    )
    g_eff_asu = (g_hat * keep_asu) if (displace_mode == "post" and keep_asu is not None) else g_hat
    rho_3d = grid.asu_to_full_3d(g_eff_asu) * RHO_BULK
    solv_3d = np.maximum(rho_3d, 0.0)
    f_part = solv_to_fpart(solv_3d, grid.cell.volume, target.hkl)

    data_loss, dL_dFpart, dL_dFc, r_work, r_free, k_vec = _eval_target_with_dfc(
        target, f_part, dfc=dfc_tot, kmask_mode=kmask_mode, compute_grad=compute_grad
    )
    pen_gamma = 0.5 * float(lam_gamma) * float(np.sum(np.asarray(gamma, dtype=np.float64) ** 2))
    pen_kl = float(lam_kl) * float(kl_val)
    tot_loss = data_loss + pen_gamma + pen_kl

    if not compute_grad:
        return {
            "loss": tot_loss, "data_loss": data_loss, "r_work": r_work, "r_free": r_free,
            "solv_3d": solv_3d, "f_part": f_part, "dfc": dfc_tot, "B_eff_asu": B_eff_asu,
            "k_bins": k_vec, "p_alt": p_alt, "site_probs": site_probs, "theta": theta,
        }

    # Reverse pass
    dL_dg_eff = fpart_grad_to_asu(grid, g_eff_asu, target.hkl, dL_dFpart, clamp_nonneg=True)
    dL_dghat = (dL_dg_eff * keep_asu) if (displace_mode == "post" and keep_asu is not None) else dL_dg_eff
    dL_dgO_m, dL_dgH_m, dL_dz_mob, _ = pb_render(dL_dghat)

    if displace_mode == "pre" and keep_asu is not None:
        dL_dgO_raw = dL_dgO_m * keep_asu[None, :]
        dL_dgH_raw = (dL_dgH_m * keep_asu[None, :]) if dL_dgH_m is not None else None
    else:
        dL_dgO_raw, dL_dgH_raw = dL_dgO_m, dL_dgH_m

    grad_theta = np.zeros_like(theta)
    dL_dp_alt = np.zeros(site_basis.n_zeta, dtype=np.float64) if has_sites else np.zeros(0, dtype=np.float64)

    if has_sites and include_atomic_dfc and dL_dFc is not None:
        for k, rec in enumerate(site_basis.alt_records):
            if rec["dfc"] is not None:
                dL_dp_alt[k] += float(np.real(np.vdot(dL_dFc, rec["dfc"])))

    grad_gamma_base = np.zeros(6, dtype=np.float64)
    if has_hpol and dL_dgH_raw is not None:
        dL_draw = dL_dgH_raw * ster_m * (1.0 - th_h ** 2)
        dL_dlster = dL_dgH_raw * gH_m_raw
        dL_draw_sum = np.sum(dL_draw, axis=0)
        dL_dlster_sum = np.sum(dL_dlster, axis=0)
        grad_gamma_base[1] += eg1 * float(np.dot(dL_draw.ravel(), rh0_base))

        i_hp = spec.n_pmf + spec.n_alpha + spec.n_oz + spec.n_tet + spec.n_epol
        gw_h_sparse = np.zeros(spec.n_hpol, dtype=np.float64)
        if has_sites:
            for k, rec in enumerate(site_basis.alt_records):
                pk = float(p_alt[k])
                if rec.get("groups") is not None:
                    for grp, drh_g in zip(rec["groups"], drh_list[k]):
                        m_idx = grp["m_idx"]
                        u_h = grp["u_h"]
                        if len(u_h) and drh_g is not None:
                            sub_r = np.sum(dL_draw[np.ix_(m_idx, u_h)], axis=0)
                            dL_dp_alt[k] += float(np.dot(sub_r, drh_g))
                            if pk > 0.0:
                                gw_h_sparse = gw_h_sparse + pk * (sub_r @ grp["csr_h"])
                        u_st = grp["u_st"]
                        if len(u_st):
                            sub_st = np.sum(dL_dlster[np.ix_(m_idx, u_st)], axis=0)
                            dL_dp_alt[k] += float(np.dot(sub_st, grp["d_st"]))
                else:
                    if len(rec["u_h"]):
                        sub_r = dL_draw_sum[rec["u_h"]]
                        dL_dp_alt[k] += float(np.dot(sub_r, drh_list[k]))
                        if pk > 0.0:
                            gw_h_sparse = gw_h_sparse + pk * (sub_r @ rec["csr_h"])
                    if len(rec["u_st"]):
                        dL_dp_alt[k] += float(np.dot(dL_dlster_sum[rec["u_st"]], rec["d_st"]))
        grad_theta[i_hp:i_hp + spec.n_hpol] = gw_h_sparse

    dL_dUsol, g_alpha, g_voz, g_wtet = _pullback_oz_and_pauli_to_Usol(
        spec, grid, mw, U_sol, v_oz, w_tet, tape, dL_dgO_raw, w_fft=w_fft
    )
    dots_u = dL_dUsol.ravel() @ U5_base[:, 1:5]
    grad_gamma_base[0] += eg0 * float(dots_u[0])
    grad_gamma_base[1] += eg1 * float(dots_u[1])
    grad_gamma_base[2] += eg2 * float(dots_u[2])
    grad_gamma_base[3] += float(dots_u[3])

    dL_dU_sum = np.sum(dL_dUsol, axis=0)
    gw_o_sparse = np.zeros(spec.n_pmf, dtype=np.float64)
    if has_sites:
        for k, rec in enumerate(site_basis.alt_records):
            pk = float(p_alt[k])
            if rec.get("groups") is not None:
                for grp, du_g in zip(rec["groups"], du_list[k]):
                    m_idx = grp["m_idx"]
                    u_o = grp["u_o"]
                    if len(u_o) and du_g is not None:
                        sub_u = np.sum(dL_dUsol[np.ix_(m_idx, u_o)], axis=0)
                        dL_dp_alt[k] += float(np.dot(sub_u, du_g))
                        if pk > 0.0:
                            gw_o_sparse = gw_o_sparse + pk * (sub_u @ grp["csr_o"])
            else:
                if len(rec["u_o"]):
                    sub_u = dL_dU_sum[rec["u_o"]]
                    dL_dp_alt[k] += float(np.dot(sub_u, du_list[k]))
                    if pk > 0.0:
                        gw_o_sparse = gw_o_sparse + pk * (sub_u @ rec["csr_o"])
    grad_theta[:spec.n_pmf] = gw_o_sparse

    idx = spec.n_pmf
    if spec.use_langmuir:
        grad_theta[idx] = g_alpha
        idx += 1
    if spec.use_oz:
        grad_theta[idx:idx + spec.n_oz] = g_voz
        idx += spec.n_oz
    if spec.use_tet_oz:
        grad_theta[idx:idx + 4] = g_wtet
        idx += 4
    if spec.use_epol and E2d is not None:
        grad_theta[idx:idx + 3] = dL_dUsol.ravel() @ E2d

    grad_gamma = grad_gamma_base + pb_gamma(grad_theta) + float(lam_gamma) * np.asarray(gamma, dtype=np.float64)
    if has_sites and site_probs is not None:
        grad_zeta = site_basis.pullback_probs_to_zeta(site_probs, dL_dp_alt) + float(lam_kl) * dkl_dzeta
    else:
        grad_zeta = np.zeros(0, dtype=np.float64)

    return {
        "loss": tot_loss,
        "data_loss": data_loss,
        "r_work": r_work,
        "r_free": r_free,
        "grad_gamma": grad_gamma,
        "grad_zeta": grad_zeta,
        "grad_z_mob": dL_dz_mob,
        "solv_3d": solv_3d,
        "f_part": f_part,
        "dfc": dfc_tot,
        "B_eff_asu": B_eff_asu,
        "k_bins": k_vec,
        "p_alt": p_alt,
        "site_probs": site_probs,
        "theta": theta,
    }


def apply_confident_chemistry_to_pdb(pdb_in_path: str, pdb_out_path: str, site_basis: ChemicalSiteBasis,
                                     site_probs, prob_thresh: float = 0.72, min_shift: float = 0.25):
    """Write `pdb_out_path` applying high-confidence `ASN/GLN` 180-deg flips, `HIS` ring flips & tautomers,
    C-terminal `COO- <-> -CONH2` conversions, and `REMARK 3` chemistry annotations (single- and multi-altloc).
    """
    from .io import _sample_structure_for_target
    st = _sample_structure_for_target(str(pdb_in_path))
    applied = []
    if site_basis is None or site_probs is None or len(st) == 0:
        out_dir = os.path.dirname(os.path.abspath(pdb_out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        st.write_pdb(str(pdb_out_path))
        return applied

    st_has_h = any(
        a.occ > 0.0 and a.element.name.strip().upper() in ("H", "D")
        for ch in st[0] for r in ch if r.name.strip().upper() not in ("HOH", "WAT", "DOD") for a in r
    )

    edits_by_res = {}
    for s_info, p_vec in zip(site_basis.sites, site_probs):
        labels = s_info["state_labels"]
        p0 = s_info["p0"]
        fam = s_info["family"]
        meta = s_info["meta"]
        best_s = int(np.argmax(p_vec))
        p_best = float(p_vec[best_s])
        p_init = float(p0[best_s])

        # For HIS, also check orientation-summed posterior (e.g. M_HID + M_HIP == QD mixture >= prob_thresh!)
        his_orient_action = None
        if fam == "his":
            m_idxs = [i for i, lb in enumerate(labels) if lb.startswith("M_")]
            p_idxs = [i for i, lb in enumerate(labels) if lb.startswith("P_")]
            fl_idxs = [i for i, lb in enumerate(labels) if lb.startswith("flip_")]
            p_m_sum = float(np.sum(p_vec[m_idxs])) if m_idxs else 0.0
            p_p_sum = float(np.sum(p_vec[p_idxs])) if p_idxs else 0.0
            mix_thr = min(float(prob_thresh), 0.68)
            if m_idxs and p_m_sum >= mix_thr and p_m_sum >= 2.0 * p_p_sum:
                p0_grp = float(np.sum(p0[m_idxs]))
                dom_i = m_idxs[int(np.argmax(p_vec[m_idxs]))]
                his_orient_action = ("unify_M", labels[dom_i], p_m_sum, p0_grp)
            elif p_idxs and p_p_sum >= mix_thr and p_p_sum >= 2.0 * p_m_sum:
                p0_grp = float(np.sum(p0[p_idxs]))
                dom_i = p_idxs[int(np.argmax(p_vec[p_idxs]))]
                his_orient_action = ("unify_P", labels[dom_i], p_p_sum, p0_grp)
            elif fl_idxs and float(np.sum(p_vec[fl_idxs])) >= float(prob_thresh) and (
                float(np.sum(p_vec[fl_idxs]) - np.sum(p0[fl_idxs])) >= float(min_shift)
            ):
                p_grp = float(np.sum(p_vec[fl_idxs]))
                p0_grp = float(np.sum(p0[fl_idxs]))
                dom_i = fl_idxs[int(np.argmax(p_vec[fl_idxs]))]
                his_orient_action = ("flip_all", labels[dom_i], p_grp, p0_grp)

        if his_orient_action is not None:
            act_mode, to_lbl, p_eff, p0_eff = his_orient_action
            rec = {
                "res_tag": s_info["res_tag"],
                "family": fam,
                "from_state": labels[0],
                "to_state": to_lbl,
                "posterior": round(p_eff, 4),
                "prior": round(p0_eff, 4),
                "state_probs": {lb: round(float(pv), 4) for lb, pv in zip(labels, p_vec) if float(pv) >= 0.03},
            }
            applied.append(rec)
            key = (meta["chain"], int(meta["seqnum"]), meta["icode"], meta["resname"])
            edits_by_res.setdefault(key, []).append(("his", act_mode, to_lbl, meta))
            continue

        if best_s == 0 or p_best < float(prob_thresh) or (p_best - p_init) < float(min_shift):
            continue
        to_lbl = labels[best_s]
        rec = {
            "res_tag": s_info["res_tag"],
            "family": fam,
            "from_state": labels[0],
            "to_state": to_lbl,
            "posterior": round(p_best, 4),
            "prior": round(p_init, 4),
        }
        applied.append(rec)
        key = (meta["chain"], int(meta["seqnum"]), meta["icode"], meta["resname"])
        if fam == "asn_gln" and best_s == 1:
            edits_by_res.setdefault(key, []).append(("asn_gln", "flip_180", to_lbl, meta))
        elif fam == "his":
            edits_by_res.setdefault(key, []).append(("his", "taut_only", to_lbl, meta))
        elif fam == "cterm":
            edits_by_res.setdefault(key, []).append(("cterm", to_lbl, to_lbl, meta))

    if edits_by_res:
        for ch_idx, ch in enumerate(st[0]):
            ch_id = ch.name.strip() or f"#{ch_idx}"
            for r in ch:
                ic_id = r.seqid.icode.strip() if r.seqid.icode != "\0" else ""
                key = (ch_id, int(r.seqid.num), ic_id, r.name.strip().upper())
                if key not in edits_by_res:
                    continue
                # Group atoms in residue r by altloc (supporting both blank and multi-altloc A..Z)
                alts_present = sorted({a.altloc for a in r if a.occ > 0.0})
                non_blank_alts = [al for al in alts_present if al not in ("\0", " ")]
                alt_keys = non_blank_alts if non_blank_alts else ["\0"]

                for ed_fam, act_mode, to_lbl, meta in edits_by_res[key]:
                    if ed_fam == "asn_gln":
                        c_nm, o_nm, n_nm = meta["c_name"], meta["o_name"], meta["n_name"]
                        h1_nm, h2_nm = meta["h_names"]
                        for al in alt_keys:
                            am_al = {a.name.strip().upper(): a for a in r if a.altloc in ("\0", " ", al)}
                            if c_nm in am_al and o_nm in am_al and n_nm in am_al:
                                oa, na, ca_c = am_al[o_nm], am_al[n_nm], am_al[c_nm]
                                old_o_pos = gemmi.Position(oa.pos.x, oa.pos.y, oa.pos.z)
                                old_o_b = float(oa.b_iso)
                                oa.pos = gemmi.Position(na.pos.x, na.pos.y, na.pos.z)
                                oa.b_iso = float(na.b_iso)
                                na.pos = old_o_pos
                                na.b_iso = old_o_b
                                hs_new = _amide_nh2_protons(
                                    np.array([na.pos.x, na.pos.y, na.pos.z]),
                                    np.array([ca_c.pos.x, ca_c.pos.y, ca_c.pos.z]),
                                    np.array([oa.pos.x, oa.pos.y, oa.pos.z]),
                                )
                                if len(hs_new) == 2:
                                    if h1_nm in am_al and am_al[h1_nm].altloc == al:
                                        am_al[h1_nm].pos = gemmi.Position(*hs_new[0])
                                    if h2_nm in am_al and am_al[h2_nm].altloc == al:
                                        am_al[h2_nm].pos = gemmi.Position(*hs_new[1])

                    elif ed_fam == "his":
                        taut_target = to_lbl.split("_")[-1] if "_" in to_lbl else to_lbl
                        for al in alt_keys:
                            am_al = {a.name.strip().upper(): a for a in r if a.altloc in ("\0", " ", al)}
                            if not all(k in am_al for k in ("CA", "CB", "CG", "ND1", "CD2", "CE1", "NE2")):
                                continue
                            c2 = _dihedral_deg_np(
                                [am_al["CA"].pos.x, am_al["CA"].pos.y, am_al["CA"].pos.z],
                                [am_al["CB"].pos.x, am_al["CB"].pos.y, am_al["CB"].pos.z],
                                [am_al["CG"].pos.x, am_al["CG"].pos.y, am_al["CG"].pos.z],
                                [am_al["ND1"].pos.x, am_al["ND1"].pos.y, am_al["ND1"].pos.z],
                            )
                            do_swap = (
                                (act_mode == "unify_M" and c2 > 0.0)
                                or (act_mode == "unify_P" and c2 < 0.0)
                                or (act_mode == "flip_all")
                            )
                            if do_swap:
                                nd1_a, cd2_a = am_al["ND1"], am_al["CD2"]
                                ce1_a, ne2_a = am_al["CE1"], am_al["NE2"]
                                p_nd1_old = gemmi.Position(nd1_a.pos.x, nd1_a.pos.y, nd1_a.pos.z)
                                b_nd1_old = float(nd1_a.b_iso)
                                nd1_a.pos = gemmi.Position(cd2_a.pos.x, cd2_a.pos.y, cd2_a.pos.z)
                                nd1_a.b_iso = float(cd2_a.b_iso)
                                cd2_a.pos = p_nd1_old
                                cd2_a.b_iso = b_nd1_old

                                p_ce1_old = gemmi.Position(ce1_a.pos.x, ce1_a.pos.y, ce1_a.pos.z)
                                b_ce1_old = float(ce1_a.b_iso)
                                ne2_a_pos = gemmi.Position(ne2_a.pos.x, ne2_a.pos.y, ne2_a.pos.z)
                                ne2_a_b = float(ne2_a.b_iso)
                                ce1_a.pos = ne2_a_pos
                                ce1_a.b_iso = ne2_a_b
                                ne2_a.pos = p_ce1_old
                                ne2_a.b_iso = b_ce1_old

                                p_cg_np = np.array([am_al["CG"].pos.x, am_al["CG"].pos.y, am_al["CG"].pos.z])
                                p_nd1_np = np.array([nd1_a.pos.x, nd1_a.pos.y, nd1_a.pos.z])
                                p_cd2_np = np.array([cd2_a.pos.x, cd2_a.pos.y, cd2_a.pos.z])
                                p_ce1_np = np.array([ce1_a.pos.x, ce1_a.pos.y, ce1_a.pos.z])
                                p_ne2_np = np.array([ne2_a.pos.x, ne2_a.pos.y, ne2_a.pos.z])
                                hd2_new = _sp2_bisector(p_cd2_np, p_cg_np, p_ne2_np, D_CH_AR)
                                he1_new = _sp2_bisector(p_ce1_np, p_nd1_np, p_ne2_np, D_CH_AR)
                                if "HD2" in am_al and hd2_new is not None:
                                    am_al["HD2"].pos = gemmi.Position(*hd2_new)
                                    am_al["HD2"].b_iso = 1.2 * float(cd2_a.b_iso)
                                if "HE1" in am_al and he1_new is not None:
                                    am_al["HE1"].pos = gemmi.Position(*he1_new)
                                    am_al["HE1"].b_iso = 1.2 * float(ce1_a.b_iso)

                            if st_has_h and taut_target in ("HID", "HIE", "HIP"):
                                # Remove existing HD1/HE2 on this altloc and add target ring N-H
                                for i_rm in range(len(r) - 1, -1, -1):
                                    if r[i_rm].altloc == al and r[i_rm].name.strip().upper() in ("HD1", "HE2"):
                                        del r[i_rm]
                                p_cg_np = np.array([am_al["CG"].pos.x, am_al["CG"].pos.y, am_al["CG"].pos.z])
                                p_nd1_np = np.array([am_al["ND1"].pos.x, am_al["ND1"].pos.y, am_al["ND1"].pos.z])
                                p_cd2_np = np.array([am_al["CD2"].pos.x, am_al["CD2"].pos.y, am_al["CD2"].pos.z])
                                p_ce1_np = np.array([am_al["CE1"].pos.x, am_al["CE1"].pos.y, am_al["CE1"].pos.z])
                                p_ne2_np = np.array([am_al["NE2"].pos.x, am_al["NE2"].pos.y, am_al["NE2"].pos.z])
                                if taut_target in ("HID", "HIP"):
                                    hd1_p = _sp2_bisector(p_nd1_np, p_cg_np, p_ce1_np, D_NH_SP2)
                                    if hd1_p is not None:
                                        ah = gemmi.Atom()
                                        ah.name = "HD1"
                                        ah.element = gemmi.Element("H")
                                        ah.altloc = al
                                        ah.occ = float(am_al["ND1"].occ)
                                        ah.b_iso = 1.2 * float(am_al["ND1"].b_iso)
                                        ah.pos = gemmi.Position(*hd1_p)
                                        r.add_atom(ah)
                                if taut_target in ("HIE", "HIP"):
                                    he2_p = _sp2_bisector(p_ne2_np, p_cd2_np, p_ce1_np, D_NH_SP2)
                                    if he2_p is not None:
                                        ah = gemmi.Atom()
                                        ah.name = "HE2"
                                        ah.element = gemmi.Element("H")
                                        ah.altloc = al
                                        ah.occ = float(am_al["NE2"].occ)
                                        ah.b_iso = 1.2 * float(am_al["NE2"].b_iso)
                                        ah.pos = gemmi.Position(*he2_p)
                                        r.add_atom(ah)

                    elif ed_fam == "cterm" and act_mode in ("CONH2_O_is_N", "CONH2_OXT_is_N"):
                        orig_by_alt = {
                            al: {a.name.strip().upper(): a for a in r if a.altloc in ("\0", " ", al)}
                            for al in alt_keys
                        }
                        seen_n_objs = set()
                        for al in alt_keys:
                            am_al = orig_by_alt[al]
                            if not all(k in am_al for k in ("C", "O", "OXT")):
                                continue
                            oa, oxta, ca_c = am_al["O"], am_al["OXT"], am_al["C"]
                            if act_mode == "CONH2_O_is_N":
                                # Old 'O' becomes amide nitrogen 'NXT'; old 'OXT' becomes neutral carbonyl 'O'
                                oa.name = "NXT"
                                oa.element = gemmi.Element("N")
                                oxta.name = "O"
                                oxta.element = gemmi.Element("O")
                                n_atom, o_atom = oa, oxta
                            else:
                                oxta.name = "NXT"
                                oxta.element = gemmi.Element("N")
                                n_atom, o_atom = oxta, oa
                            if st_has_h and id(n_atom) not in seen_n_objs:
                                seen_n_objs.add(id(n_atom))
                                hs_ct = _amide_nh2_protons(
                                    np.array([n_atom.pos.x, n_atom.pos.y, n_atom.pos.z]),
                                    np.array([ca_c.pos.x, ca_c.pos.y, ca_c.pos.z]),
                                    np.array([o_atom.pos.x, o_atom.pos.y, o_atom.pos.z]),
                                )
                                for h_nm, h_pt in zip(("HXT1", "HXT2"), hs_ct):
                                    ah = gemmi.Atom()
                                    ah.name = h_nm
                                    ah.element = gemmi.Element("H")
                                    ah.altloc = n_atom.altloc
                                    ah.occ = float(n_atom.occ)
                                    ah.b_iso = 1.2 * float(n_atom.b_iso)
                                    ah.pos = gemmi.Position(*h_pt)
                                    r.add_atom(ah)

    for rec in applied:
        st.raw_remarks.append(
            f"REMARK   3 SURFNTURF CHEMFIT {rec['res_tag']} {rec['from_state']} -> {rec['to_state']} "
            f"(p={rec['posterior']:.3f}, prior={rec['prior']:.3f})"
        )
    out_dir = os.path.dirname(os.path.abspath(pdb_out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    st.write_pdb(str(pdb_out_path))
    return applied


def fit_chemistry_blind_gated(
    spec: WaterFieldSpec,
    theta_init: np.ndarray,
    ds,
    renderer: MultiBRenderer,
    target_full: ReciprocalTarget,
    z_mob_m: np.ndarray,
    site_basis: ChemicalSiteBasis = None,
    mode: str = "auto",
    kmask_mode: str = "global_scalar",
    displace_mode: str = "none",
    keep_asu: np.ndarray = None,
    include_atomic_dfc: bool = True,
    lam_gamma: str = "auto",
    lam_kl: str = "auto",
    maxiter: int = 45,
    min_rval_gain: str = "auto",
):
    """Fit crystal environment `gamma` and/or per-site `zeta` on 90% `train_mask`, gating strictly on 5% `val_mask`.

    Guarantees zero R-free leakage (`free_mask` is never read during fitting or model selection) and zero `val_mask`
    leakage into parameter updates.
    """
    assert not np.any(target_full.train_mask & target_full.free_mask), "FREE SET LEAK IN TRAIN_MASK!"
    assert not np.any(target_full.val_mask & target_full.free_mask), "FREE SET LEAK IN VAL_MASK!"
    assert not np.any(target_full.train_mask & target_full.val_mask), "TRAIN/VAL OVERLAP!"

    targ_tr = target_full.for_training_subset()
    d_min = float(np.min(target_full.d_hkl)) if len(target_full.d_hkl) else 1.5
    res_scale = max(1.0, (d_min / 1.10) ** 3)
    v_asu = float(ds.grid.cell.volume) / float(max(len(ds.grid.ops), 1))
    vol_norm = 2500.0 / max(v_asu, 1500.0)
    lam_g_eff = (2.0e-4 * res_scale) if str(lam_gamma).lower() == "auto" else float(lam_gamma)
    lam_k_eff = (2.5e-5 * vol_norm * max(1.0, (d_min / 1.10) ** 2)) if str(lam_kl).lower() == "auto" else float(lam_kl)

    adapter = CrystalChemAdapter(spec, theta_init)
    gamma_zero = np.zeros(adapter.n_knobs, dtype=np.float64)
    has_sites = (site_basis is not None and site_basis.n_zeta > 0)

    # Stage 0: exact as-built PDB (`p_alt == 0`) + unmodified MD `theta_init` (`gamma == 0`)
    out_base = chem_loss_and_grad(
        spec, ds, renderer, targ_tr, z_mob_m, adapter, gamma_zero,
        site_basis=site_basis if has_sites else None,
        p_alt_override=(np.zeros(site_basis.n_zeta, dtype=np.float64) if has_sites else None),
        include_atomic_dfc=False, displace_mode=displace_mode, keep_asu=keep_asu,
        kmask_mode=kmask_mode, lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=False, strict_val_blind=True,
    )
    r_tr0, r_vl0, r_wk0, r_fr0 = eval_blind_rval_chem(target_full, out_base["f_part"], dfc=None, kmask_mode=kmask_mode)
    out_base.update({"r_train": r_tr0, "r_val": r_vl0, "r_work": r_wk0, "r_free": r_fr0, "gamma": gamma_zero})

    n_val = max(1, int(np.sum(target_full.val_mask)))
    rval_ref = r_vl0 if np.isfinite(r_vl0) else r_tr0
    if str(min_rval_gain).lower() == "auto":
        gain_req = max(1.5e-4, 0.45 * float(rval_ref) / math.sqrt(2.0 * n_val))
    else:
        gain_req = float(min_rval_gain)

    candidates = [("base", out_base)]

    # Stage 1: 6-knob mother-liquor environment adapter `gamma` (solute states held as-built)
    if mode in ("auto", "env", "joint"):
        def _obj_env(g_vec):
            ev = chem_loss_and_grad(
                spec, ds, renderer, targ_tr, z_mob_m, adapter, g_vec,
                site_basis=None, include_atomic_dfc=False,
                displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
                lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=True, strict_val_blind=True,
            )
            return ev["loss"], ev["grad_gamma"]

        res_env = minimize(_obj_env, gamma_zero, method="L-BFGS-B", jac=True, bounds=adapter.bounds(),
                           options={"maxiter": min(int(maxiter), 28), "ftol": 1e-10, "gtol": 1e-8})
        g_env = res_env.x
        out_env = chem_loss_and_grad(
            spec, ds, renderer, targ_tr, z_mob_m, adapter, g_env,
            site_basis=None, include_atomic_dfc=False,
            displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
            lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=False, strict_val_blind=True,
        )
        r_tr, r_vl, r_wk, r_fr = eval_blind_rval_chem(target_full, out_env["f_part"], dfc=None, kmask_mode=kmask_mode)
        out_env.update({"r_train": r_tr, "r_val": r_vl, "r_work": r_wk, "r_free": r_fr, "gamma": g_env})
        candidates.append(("env", out_env))
    else:
        g_env = gamma_zero

    # Stage 2: Per-site solute chemical states `zeta` (environment held at `gamma = 0`)
    if has_sites and mode in ("auto", "sites"):
        z0_init = np.zeros(site_basis.n_zeta, dtype=np.float64)
        z_bounds = [(-6.0, 6.0)] * site_basis.n_zeta

        def _obj_sites(z_vec):
            ev = chem_loss_and_grad(
                spec, ds, renderer, targ_tr, z_mob_m, adapter, gamma_zero,
                site_basis=site_basis, zeta=z_vec, include_atomic_dfc=include_atomic_dfc,
                displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
                lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=True, strict_val_blind=True,
            )
            return ev["loss"], ev["grad_zeta"]

        res_st = minimize(_obj_sites, z0_init, method="L-BFGS-B", jac=True, bounds=z_bounds,
                          options={"maxiter": min(int(maxiter), 28), "ftol": 1e-10, "gtol": 1e-8})
        z_st_warm = res_st.x
        out_st = chem_loss_and_grad(
            spec, ds, renderer, targ_tr, z_mob_m, adapter, gamma_zero,
            site_basis=site_basis, zeta=res_st.x, include_atomic_dfc=include_atomic_dfc,
            displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
            lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=False, strict_val_blind=True,
        )
        r_tr, r_vl, r_wk, r_fr = eval_blind_rval_chem(
            target_full, out_st["f_part"], dfc=(out_st["dfc"] if include_atomic_dfc else None), kmask_mode=kmask_mode
        )
        out_st.update({"r_train": r_tr, "r_val": r_vl, "r_work": r_wk, "r_free": r_fr,
                       "gamma": gamma_zero, "zeta": res_st.x})
        candidates.append(("sites", out_st))
    else:
        z_st_warm = np.zeros(site_basis.n_zeta, dtype=np.float64) if has_sites else np.zeros(0, dtype=np.float64)

    # Stage 3: Joint `(gamma, zeta)` optimization warm-started from `(g_env, z_st_warm)`
    if has_sites and mode in ("auto", "joint"):
        x0 = np.concatenate([g_env, z_st_warm])
        x_bounds = adapter.bounds() + [(-6.0, 6.0)] * site_basis.n_zeta
        ng = adapter.n_knobs
        jt_iters = min(int(maxiter), 18) if mode == "auto" else int(maxiter)

        def _obj_joint(x_vec):
            ev = chem_loss_and_grad(
                spec, ds, renderer, targ_tr, z_mob_m, adapter, x_vec[:ng],
                site_basis=site_basis, zeta=x_vec[ng:], include_atomic_dfc=include_atomic_dfc,
                displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
                lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=True, strict_val_blind=True,
            )
            return ev["loss"], np.concatenate([ev["grad_gamma"], ev["grad_zeta"]])

        res_jt = minimize(_obj_joint, x0, method="L-BFGS-B", jac=True, bounds=x_bounds,
                          options={"maxiter": jt_iters, "ftol": 1e-10, "gtol": 1e-8})
        g_jt, z_jt = res_jt.x[:ng], res_jt.x[ng:]
        out_jt = chem_loss_and_grad(
            spec, ds, renderer, targ_tr, z_mob_m, adapter, g_jt,
            site_basis=site_basis, zeta=z_jt, include_atomic_dfc=include_atomic_dfc,
            displace_mode=displace_mode, keep_asu=keep_asu, kmask_mode=kmask_mode,
            lam_gamma=lam_g_eff, lam_kl=lam_k_eff, compute_grad=False, strict_val_blind=True,
        )
        r_tr, r_vl, r_wk, r_fr = eval_blind_rval_chem(
            target_full, out_jt["f_part"], dfc=(out_jt["dfc"] if include_atomic_dfc else None), kmask_mode=kmask_mode
        )
        out_jt.update({"r_train": r_tr, "r_val": r_vl, "r_work": r_wk, "r_free": r_fr,
                       "gamma": g_jt, "zeta": z_jt})
        candidates.append(("joint", out_jt))

    rval_table = {}
    for c_name, c_out in candidates:
        sc = c_out["r_val"] if np.isfinite(c_out["r_val"]) else c_out["r_train"]
        rval_table[c_name] = round(float(sc), 6)

    if mode != "auto":
        # Explicit non-auto mode requested by caller (still fitted strictly on train_mask, zero R-free leak)
        chosen_name, chosen_out = candidates[-1]
    else:
        chosen_name, chosen_out = candidates[0]
        best_sc = rval_table["base"]
        for c_name, c_out in candidates[1:]:
            sc = rval_table[c_name]
            if sc < best_sc - gain_req:
                best_sc = sc
                chosen_name, chosen_out = c_name, c_out

    # Build human-readable chemistry summary
    gamma_sel = chosen_out.get("gamma", gamma_zero)
    knob_dict = {nm: round(float(val), 4) for nm, val in zip(CHEM_KNOB_NAMES, gamma_sel)}
    site_shifts = []
    if has_sites and chosen_out.get("site_probs") is not None:
        for s_info, p_vec in zip(site_basis.sites, chosen_out["site_probs"]):
            labels = s_info["state_labels"]
            best_s = int(np.argmax(p_vec))
            shift = float(p_vec[best_s] - s_info["p0"][best_s])
            non_zero_shift = float(1.0 - p_vec[0] - (1.0 - s_info["p0"][0]))
            if (best_s != 0 and (float(p_vec[best_s]) >= 0.50 or abs(shift) >= 0.15)) or (
                float(1.0 - p_vec[0]) >= 0.65 and non_zero_shift >= 0.15
            ):
                site_shifts.append({
                    "res_tag": s_info["res_tag"],
                    "family": s_info["family"],
                    "as_built": labels[0],
                    "favored": labels[best_s],
                    "p_favored": round(float(p_vec[best_s]), 4),
                    "p_prior": round(float(s_info["p0"][best_s]), 4),
                    "delta_p": round(shift, 4),
                    "state_probs": {lb: round(float(pv), 4) for lb, pv in zip(labels, p_vec) if float(pv) >= 0.02},
                })
        site_shifts.sort(key=lambda d: -d["p_favored"])

    chosen_out["selected_stage"] = chosen_name
    chosen_out["r_val_table"] = rval_table
    chosen_out["min_rval_gain"] = round(float(gain_req), 6)
    chosen_out["chem_knobs"] = knob_dict
    chosen_out["n_sites_enumerated"] = site_basis.n_sites if has_sites else 0
    chosen_out["site_shifts"] = site_shifts
    return chosen_out
