"""Coordinate-driven discrete hydration divot condensation on top of surfNturf continuous fields.

Implements Stage II discrete water-bead nucleation & exact F000-conserving basin condensation:
  1. Smooth support-normalized background envelope `rho_bg` (~2.9 A FWHM) separating local ordered excess from
     diffuse hydration continuum while keeping obligate protein-core vacuum identically zero.
  2. Pass-1 primary nucleation on symmetry-exact `ASUGrid` maxima of conditional open-conformer oxygen propensity
     `g_cond`, with 3D Cartesian sub-voxel quadratic peak polish, special-position orbit snapping, and strict
     crystal-symmetric oxygen-oxygen hard-core exclusion (`d_OO >= 2.65 A` across all space-group + lattice mates).
  3. Pass-2 H-bond network bridging (`r_OO ~ 2.80 A`) nucleating second-shell and groove-chain water divots bridged by
     two or more Pass-1 beads or a Pass-1 bead plus a protein polar/groove tether.
  4. Resolution-invariant 3D Cartesian potential Hessian stiffness gating (`lambda_iso` = harmonic mean of the 3
     curvature eigenvalues), analytically deconvolving local 3D harmonic well width into `B_j` and suppressing
     condensation along unconstrained 1D surface arcs or 2D bulk shells.
  5. Exact `F000`-conserving local basin draining + real-space `IT92 (O + 2H)` water-molecule stencil deposition
     (unit-cell electron count conserved to machine precision `< 1e-13`, `rho >= 0` everywhere, `0.0000` core vacuum).
"""
import math
import os
import numpy as np
import gemmi
from scipy import fft as sp_fft
from scipy.spatial import cKDTree
from scipy.special import expit

from .accel import parse_omp_threads
from .field import ASUGrid, RHO_BULK, R_OH

_O_IT92 = gemmi.Element("O").it92
_H_IT92 = gemmi.Element("H").it92
_O_A = np.array(list(_O_IT92.a) + [float(_O_IT92.c)], dtype=np.float64)
_O_B = np.array(list(_O_IT92.b) + [0.0], dtype=np.float64)
_H_A = np.array(list(_H_IT92.a) + [float(_H_IT92.c)], dtype=np.float64)
_H_B = np.array(list(_H_IT92.b) + [0.0], dtype=np.float64)


def eval_it92_water_radial(r: np.ndarray, B_iso: float) -> np.ndarray:
    """Exact real-space `IT92 (O + 2H)` spherically averaged water electron density (in `e/A^3`, integral == 10 e)."""
    r_arr = np.asarray(r, dtype=np.float64)
    r2 = r_arr * r_arr
    b_val = max(float(B_iso), 1.5)

    # Oxygen: sum_i a_i * (4*pi / beta_i)^(3/2) * exp(-4*pi^2 * r^2 / beta_i)
    beta_o = b_val + _O_B
    pref_o = _O_A * ((4.0 * math.pi / beta_o) ** 1.5)
    gam_o = (4.0 * math.pi * math.pi) / beta_o
    rho_o = np.sum(pref_o[None, :] * np.exp(-r2[:, None] * gam_o[None, :]), axis=1)

    # Two hydrogens spherically averaged on shell R_OH = 0.9572 A convolved with isotropic Gaussian beta_h
    beta_h = b_val + _H_B
    gam_h = (4.0 * math.pi * math.pi) / beta_h
    r_col = r_arr[:, None]
    small = r_col < 1e-5
    r_safe = np.where(small, 1.0, r_col)
    diff_exp = (
        np.exp(-gam_h[None, :] * ((r_safe - R_OH) ** 2))
        - np.exp(-gam_h[None, :] * ((r_safe + R_OH) ** 2))
    )
    denom = 2.0 * np.sqrt(math.pi * beta_h)[None, :] * r_safe * R_OH
    shell_r = diff_exp / denom
    if np.any(small):
        lim0 = ((4.0 * math.pi / beta_h) ** 1.5) * np.exp(-gam_h * (R_OH * R_OH))
        shell_r = np.where(small, lim0[None, :], shell_r)
    rho_2h = 2.0 * np.sum(_H_A[None, :] * shell_r, axis=1)
    return (rho_o + rho_2h).reshape(r_arr.shape)


def _find_26_local_maxima_mask(arr_3d: np.ndarray, min_val: float) -> np.ndarray:
    """Periodic 26-neighbor strict/tie-broken local maximum mask on a 3D crystal grid."""
    cand = arr_3d >= float(min_val)
    if not np.any(cand):
        return cand
    for d0 in (-1, 0, 1):
        s0 = np.roll(arr_3d, -d0, axis=0)
        for d1 in (-1, 0, 1):
            s1 = np.roll(s0, -d1, axis=1)
            for d2 in (-1, 0, 1):
                if d0 == 0 and d1 == 0 and d2 == 0:
                    continue
                nb = np.roll(s1, -d2, axis=2)
                # Strict > on forward half-space, >= on backward half-space breaks flat 2-voxel plateaus cleanly
                if (d0, d1, d2) > (0, 0, 0):
                    cand &= (arr_3d >= nb)
                else:
                    cand &= (arr_3d > nb)
                if not np.any(cand):
                    return cand
    return cand


def _cartesian_grad_and_hessian_at_ijk(V_3d: np.ndarray, ijk, O_mat: np.ndarray, F_mat: np.ndarray):
    """Exact periodic fractional-to-Cartesian gradient (`A^-1`) and 3x3 Hessian (`A^-2`) for any crystal system."""
    nu, nv, nw = V_3d.shape
    i0, i1, i2 = int(ijk[0]) % nu, int(ijk[1]) % nv, int(ijk[2]) % nw
    dims = (nu, nv, nw)
    hs = (1.0 / nu, 1.0 / nv, 1.0 / nw)

    v0 = float(V_3d[i0, i1, i2])
    gf = np.zeros(3, dtype=np.float64)
    Hf = np.zeros((3, 3), dtype=np.float64)

    p = [(i0 + 1) % nu, (i1 + 1) % nv, (i2 + 1) % nw]
    m = [(i0 - 1) % nu, (i1 - 1) % nv, (i2 - 1) % nw]
    c = [i0, i1, i2]

    vp0 = float(V_3d[p[0], c[1], c[2]])
    vm0 = float(V_3d[m[0], c[1], c[2]])
    vp1 = float(V_3d[c[0], p[1], c[2]])
    vm1 = float(V_3d[c[0], m[1], c[2]])
    vp2 = float(V_3d[c[0], c[1], p[2]])
    vm2 = float(V_3d[c[0], c[1], m[2]])

    gf[0] = (vp0 - vm0) / (2.0 * hs[0])
    gf[1] = (vp1 - vm1) / (2.0 * hs[1])
    gf[2] = (vp2 - vm2) / (2.0 * hs[2])

    Hf[0, 0] = (vp0 - 2.0 * v0 + vm0) / (hs[0] * hs[0])
    Hf[1, 1] = (vp1 - 2.0 * v0 + vm1) / (hs[1] * hs[1])
    Hf[2, 2] = (vp2 - 2.0 * v0 + vm2) / (hs[2] * hs[2])

    h01 = (
        float(V_3d[p[0], p[1], c[2]]) - float(V_3d[p[0], m[1], c[2]])
        - float(V_3d[m[0], p[1], c[2]]) + float(V_3d[m[0], m[1], c[2]])
    ) / (4.0 * hs[0] * hs[1])
    h02 = (
        float(V_3d[p[0], c[1], p[2]]) - float(V_3d[p[0], c[1], m[2]])
        - float(V_3d[m[0], c[1], p[2]]) + float(V_3d[m[0], c[1], m[2]])
    ) / (4.0 * hs[0] * hs[2])
    h12 = (
        float(V_3d[c[0], p[1], p[2]]) - float(V_3d[c[0], p[1], m[2]])
        - float(V_3d[c[0], m[1], p[2]]) + float(V_3d[c[0], m[1], m[2]])
    ) / (4.0 * hs[1] * hs[2])

    Hf[0, 1] = Hf[1, 0] = h01
    Hf[0, 2] = Hf[2, 0] = h02
    Hf[1, 2] = Hf[2, 1] = h12

    gx = F_mat.T @ gf
    Hx = F_mat.T @ Hf @ F_mat
    Hx = 0.5 * (Hx + Hx.T)
    return gx, Hx


def _expand_single_orbit_near_point(grid: ASUGrid, x_cart: np.ndarray, cutoff_A: float):
    """Return all symmetry + lattice images of `x_cart` within `cutoff_A` of `x_cart` (exact crystal metric)."""
    m_vec = grid.f_row_norms * (float(cutoff_A) + 0.10)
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

    xf = grid.F @ np.asarray(x_cart, dtype=np.float64)
    xf_wrap = xf - np.floor(xf)
    imgs = []
    for op in grid.ops:
        R = np.array(op.rot, dtype=np.float64) / op.DEN
        t = np.array(op.tran, dtype=np.float64) / op.DEN
        fr = R @ xf_wrap + t
        fr_base = fr - np.floor(fr) + (xf - xf_wrap)
        cand_f = fr_base[None, :] + shifts
        df = cand_f - xf[None, :]
        dc = df @ grid.O.T
        d = np.linalg.norm(dc, axis=1)
        keep = d <= float(cutoff_A)
        if np.any(keep):
            imgs.append((cand_f[keep] @ grid.O.T, d[keep]))
    if not imgs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    pts = np.vstack([p for p, _ in imgs])
    ds = np.concatenate([d for _, d in imgs])
    return pts, ds


def condense_hydration_divots(
    grid: ASUGrid,
    rho_cont_3d: np.ndarray,
    gO_asu: np.ndarray,
    aux: dict,
    B_map: float = 5.0,
    B_anchor_asu: np.ndarray = None,
    d_oo_min: float = 2.65,
    r_special_snap: float = 0.50,
    allow_disordered_special_pair: bool = False,
    d_solute_min: float = 2.20,
    B_bg: float = 120.0,
    sigma_pot: float = 0.35,
    gO_min_p1: float = 1.38,
    gcond_min_p1: float = 1.52,
    drho_min_p1: float = 0.05,
    r_bridge: float = 2.80,
    sig_bridge: float = 0.26,
    gO_min_p2: float = 1.02,
    drho_min_p2: float = 0.02,
    lam_0: float = 0.85,
    dlam: float = 0.28,
    eta_max: float = 0.80,
    eta_min_keep: float = 0.28,
    b_intr_min: float = 2.8,
    r_cap: float = 1.75,
    bg_floor_frac: float = 0.20,
    max_beads_asu: int = 320,
    return_residual_bulk: bool = False,
):
    """Condense 3D-stiff local minima of the Stage-I hydration potential into discrete `IT92 (O+2H)` water divots.

    Strictly conserves unit-cell `F000` (`< 1e-13`), space-group symmetry (`0` ULP), non-negativity (`rho >= 0`),
    obligate protein-core vacuum (`0.0000 e/A^3`), crystal-symmetric `d_OO >= d_oo_min` (`2.65 A` with zero exceptions
    when `allow_disordered_special_pair=False`, snapping sub-voxel candidates within `r_special_snap` onto exact
    special-position symmetry elements), and solute heavy-atom clearance (`d_hv >= d_solute_min` in at least one
    conformer, assigning matching `altloc` letters when open only in a specific altloc subset).
    """
    rho_in_3d = np.maximum(np.asarray(rho_cont_3d, dtype=np.float64), 0.0)
    n_asu = grid.n_asu
    nu, nv, nw = grid.shape
    vox_vol = float(grid.cell.volume) / float(grid.nvox)
    mult_vox = grid.orbit_mult * vox_vol
    n_ops = len(grid.ops)
    w_fft = parse_omp_threads(default=4, cap=8)

    rho_cont_asu = grid.full_3d_to_asu_mean(rho_in_3d)
    f_open_asu = np.asarray(aux.get("f_open_asu", np.ones(n_asu)), dtype=np.float64)
    gcore_asu = np.asarray(aux.get("gcore_asu", f_open_asu), dtype=np.float64)
    tpin_raw = (
        np.asarray(aux["T_pin_asu"], dtype=np.float64)
        if aux.get("T_pin_asu") is not None else np.zeros(n_asu, dtype=np.float64)
    )
    gO_m_raw = aux.get("gO_m")
    gO_m = (
        np.maximum(np.asarray(gO_m_raw, dtype=np.float64), 0.0)
        if (gO_m_raw is not None and np.asarray(gO_m_raw).ndim == 2 and np.asarray(gO_m_raw).shape[0] >= 1)
        else None
    )
    M_g = int(gO_m.shape[0]) if gO_m is not None else 0
    mw_g = None
    if M_g >= 1:
        mw_g = np.asarray(aux.get("member_weights", np.full(M_g, 1.0 / M_g)), dtype=np.float64)
        if len(mw_g) != M_g:
            mw_g = np.full(M_g, 1.0 / M_g, dtype=np.float64)
        mw_g = mw_g / max(float(np.sum(mw_g)), 1e-12)

    # Pose-pure ordered-peak weights a_m(p): reduces identically to single-pose when M == 1, while unmixing
    # tethered conformer peaks (gO_m > 1) from both clashing (gO_m ~ 0) and untethered bulk (gO_m ~ 1) poses.
    b_tot_m_raw = aux.get("B_tot_m")
    b_tot_pose_asu = aux.get("B_tot_asu")
    if M_g > 1:
        e_m = np.maximum(gO_m - 1.0, 0.0)
        a_m = mw_g[:, None] * (e_m * e_m + 1e-4 * np.maximum(gO_m, 1e-3))
        a_sum = np.maximum(np.sum(a_m, axis=0), 1e-12)
        g_pose_asu = np.sum(a_m * gO_m, axis=0) / a_sum
        tpin_asu = (np.sum(a_m * tpin_raw, axis=0) / a_sum) if (tpin_raw.ndim == 2 and tpin_raw.shape[0] == M_g) else (
            np.mean(tpin_raw, axis=0) if tpin_raw.ndim == 2 else tpin_raw
        )
        if b_tot_m_raw is not None:
            btm = np.asarray(b_tot_m_raw, dtype=np.float64)
            if btm.ndim == 2 and btm.shape[0] == M_g:
                b_tot_pose_asu = np.sum(a_m * btm, axis=0) / a_sum
    else:
        e_m = None
        g_pose_asu = gO_m[0] if M_g == 1 else np.maximum(gO_asu, 0.0)
        tpin_asu = tpin_raw[0] if (tpin_raw.ndim == 2 and tpin_raw.shape[0] == 1) else (
            np.mean(tpin_raw, axis=0) if tpin_raw.ndim == 2 else tpin_raw
        )
        if b_tot_m_raw is not None and b_tot_pose_asu is None:
            btm = np.asarray(b_tot_m_raw, dtype=np.float64)
            b_tot_pose_asu = btm[0] if btm.ndim == 2 else btm

    # Obligate core mask: strictly 0 inside obligate protein interior where both gcore and rho_cont vanish
    supp_asu = np.where((gcore_asu < 1e-3) & (rho_cont_asu < 2e-4), 0.0, 1.0)
    if not np.any(supp_asu > 0.0):
        if return_residual_bulk:
            return rho_in_3d.copy(), [], rho_in_3d.copy()
        return rho_in_3d.copy(), []
    supp_3d = grid.asu_to_full_3d(supp_asu)

    # Prebuild symmetry-expanded solute heavy-atom KD-trees for post-polish clash guard & altloc tagging (`G7`)
    d_sol_cut = float(d_solute_min)
    sol_cut_exp = d_sol_cut + 1.25
    conf_hv_trees = []
    conf_mw = np.asarray(aux.get("member_weights", [1.0]), dtype=np.float64)
    solute_hv_m = aux.get("solute_hv_xyz_m")
    if solute_hv_m:
        conf_mw = conf_mw / max(float(np.sum(conf_mw)), 1e-12)
        for hv_arr in solute_hv_m:
            if hv_arr is not None and len(hv_arr) > 0:
                SX_h, _ = grid.sym_expand(np.asarray(hv_arr, dtype=np.float64), cutoff_A=sol_cut_exp, dedup_self=True)
                conf_hv_trees.append(cKDTree(SX_h) if len(SX_h) > 0 else None)
            else:
                conf_hv_trees.append(None)

    pdb_alt_hv = aux.get("pdb_alt_hv")
    blank_hv_tree = None
    alt_hv_trees = {}
    if pdb_alt_hv is not None:
        b_xyz = pdb_alt_hv.get("blank")
        if b_xyz is not None and len(b_xyz) > 0:
            SX_bl, _ = grid.sym_expand(np.asarray(b_xyz, dtype=np.float64), cutoff_A=sol_cut_exp, dedup_self=True)
            if len(SX_bl) > 0:
                blank_hv_tree = cKDTree(SX_bl)
        for alt_L, (occ_L, l_xyz) in pdb_alt_hv.get("alts", {}).items():
            if l_xyz is not None and len(l_xyz) > 0:
                SX_al, _ = grid.sym_expand(np.asarray(l_xyz, dtype=np.float64), cutoff_A=sol_cut_exp, dedup_self=True)
                alt_hv_trees[str(alt_L)] = (float(occ_L), cKDTree(SX_al) if len(SX_al) > 0 else None)
            else:
                alt_hv_trees[str(alt_L)] = (float(occ_L), None)
    alt_keys_sorted = sorted(alt_hv_trees.keys())
    alt_to_idx = {k: i for i, k in enumerate(alt_keys_sorted)}
    all_protein_alt = bool(
        pdb_alt_hv is not None
        and (pdb_alt_hv.get("blank") is None or len(pdb_alt_hv.get("blank")) == 0)
        and len(alt_keys_sorted) >= 2
    )

    def _pick_best_open_alt(open_alts, tether_alts, u_idx: int) -> str:
        if not open_alts:
            return ""
        teth_dist = {t[0]: float(t[2]) for t in tether_alts}
        if gO_m is not None and M_g == len(alt_keys_sorted):
            cand_pool = [t[0] for t in tether_alts] if tether_alts else [t[0] for t in open_alts]
            best_L = max(
                cand_pool,
                key=lambda L: (
                    round(float(gO_m[alt_to_idx[L], u_idx]), 6),
                    -abs(teth_dist.get(L, 6.0) - 2.80),
                ),
            )
            return str(best_L)[:1]
        if tether_alts:
            best_L = min(tether_alts, key=lambda t: abs(float(t[2]) - 2.80))[0]
            return str(best_L)[:1]
        return str(open_alts[0][0])[:1]

    def _check_solute_clearance(x_pt, u_idx: int, pass_id: int):
        """Return `(ok, altloc_char, occ_cap, active_pose_mask, alt_meta)` checking per-pose clearance & tethering."""
        empty_meta = {"best_open_alt": "", "clash_alts": [], "all_protein_alt": all_protein_alt}
        xf = grid.F @ np.asarray(x_pt, dtype=np.float64)
        xw = (xf - np.floor(xf)) @ grid.O.T
        if blank_hv_tree is not None:
            d_bl, _ = blank_hv_tree.query(xw)
            if float(d_bl) < d_sol_cut:
                return False, " ", 0.0, None, empty_meta

        open_conf_w = 1.0
        active_pose_mask = None
        if conf_hv_trees:
            n_c = len(conf_hv_trees)
            open_mask = np.zeros(n_c, dtype=bool)
            w_acc = 0.0
            for m_i, tr_m in enumerate(conf_hv_trees):
                wm = float(conf_mw[m_i]) if m_i < len(conf_mw) else (1.0 / n_c)
                if tr_m is None:
                    open_mask[m_i] = True
                    w_acc += wm
                else:
                    dm, _ = tr_m.query(xw)
                    if float(dm) >= d_sol_cut:
                        open_mask[m_i] = True
                        w_acc += wm
            open_conf_w = w_acc
            if open_conf_w < 0.12:
                return False, " ", 0.0, None, empty_meta
            active_pose_mask = open_mask
            if gO_m is not None and M_g == n_c and n_c > 1:
                g_thr = 1.22 if pass_id == 1 else 0.95
                struct_mask = open_mask & (gO_m[:, u_idx] >= g_thr)
                if np.any(struct_mask):
                    w_struct = float(np.sum(conf_mw[struct_mask]))
                    if w_struct >= 0.10:
                        active_pose_mask = struct_mask
                        open_conf_w = w_struct

        if alt_hv_trees:
            open_alts = []
            clash_alts = []
            tether_alts = []
            for alt_L in alt_keys_sorted:
                occ_L, tr_L = alt_hv_trees[alt_L]
                if tr_L is None:
                    open_alts.append((alt_L, occ_L))
                else:
                    dL, _ = tr_L.query(xw)
                    dL_f = float(dL)
                    if dL_f >= d_sol_cut:
                        open_alts.append((alt_L, occ_L))
                        if dL_f <= 3.55:
                            tether_alts.append((alt_L, occ_L, dL_f))
                    else:
                        clash_alts.append(alt_L)
            best_open_L = _pick_best_open_alt(open_alts, tether_alts, u_idx)
            alt_meta = {
                "best_open_alt": best_open_L,
                "clash_alts": clash_alts,
                "all_protein_alt": all_protein_alt,
            }
            if not open_alts:
                # Allow vacancy-conformer sites when sum(alt occs) < 1 leaves open_conf_w >= 0.12
                if open_conf_w < 0.12:
                    return False, " ", 0.0, active_pose_mask, alt_meta
                return True, " ", float(np.clip(open_conf_w, 0.05, 1.0)), active_pose_mask, alt_meta
            if clash_alts:
                sum_open_alt = float(sum(t[1] for t in open_alts))
                eff_cap = open_conf_w if conf_hv_trees else sum_open_alt
                # Assign explicit single-letter altloc when a unique open altloc exists (e.g. A/B split);
                # when multiple altlocs are open (e.g. 15/16 open Arg rotamers), keep blank altloc in condense
                # while recording `best_open_alt` & `clash_alts` for explicit water placement (`place-waters`).
                tag_char = str(open_alts[0][0])[:1] if len(open_alts) == 1 else " "
                return True, tag_char, float(np.clip(eff_cap, 0.05, 1.0)), active_pose_mask, alt_meta
            if (
                active_pose_mask is not None
                and not np.all(active_pose_mask)
                and len(open_alts) >= 2
                and len(tether_alts) >= 1
            ):
                min_td = min(t[2] for t in tether_alts)
                best_teth = [t for t in tether_alts if t[2] <= min_td + 0.35]
                if len(best_teth) == 1:
                    # Swinging sidechain (no steric clash, but a single altloc tethers this water while others swung away)
                    tag_char = str(best_teth[0][0])[:1]
                    return True, tag_char, float(np.clip(open_conf_w, 0.05, 1.0)), active_pose_mask, alt_meta
            return True, " ", float(np.clip(open_conf_w, 0.05, 1.0)), active_pose_mask, alt_meta

        return True, " ", float(np.clip(open_conf_w, 0.05, 1.0)), active_pose_mask, empty_meta

    # 1. Support-normalized smooth background envelope (~2.9 A FWHM, R=3 A baseline analog)
    G_bg = np.exp(-float(B_bg) * grid.stol2)
    denom_bg_3d = np.maximum(
        sp_fft.irfftn(G_bg * sp_fft.rfftn(supp_3d, axes=(0, 1, 2), workers=w_fft), s=grid.shape, axes=(0, 1, 2), workers=w_fft),
        0.08,
    )
    num_bg_3d = sp_fft.irfftn(
        G_bg * sp_fft.rfftn(rho_in_3d, axes=(0, 1, 2), workers=w_fft), s=grid.shape, axes=(0, 1, 2), workers=w_fft
    )
    rho_bg_3d = np.maximum(supp_3d * (num_bg_3d / denom_bg_3d), 0.0)
    rho_bg_asu = grid.full_3d_to_asu_mean(rho_bg_3d)
    drho_asu = rho_cont_asu - rho_bg_asu

    # 2. Pose-conditioned open-conformer oxygen propensity (recovers both clashing & swinging-rotamer water peaks)
    open_gate = expit((f_open_asu - 0.12) / 0.04)
    if M_g > 1:
        g_cond_asu = g_pose_asu * open_gate
    else:
        g_cond_asu = (np.maximum(gO_asu, 0.0) / np.maximum(f_open_asu, 0.20)) * open_gate

    B_pot = 8.0 * (math.pi ** 2) * (float(sigma_pot) ** 2)
    G_pot_k = np.exp(-B_pot * grid.stol2)
    g_cond_sm_3d = np.maximum(
        sp_fft.irfftn(
            G_pot_k * sp_fft.rfftn(grid.asu_to_full_3d(g_cond_asu), axes=(0, 1, 2), workers=w_fft),
            s=grid.shape, axes=(0, 1, 2), workers=w_fft,
        ),
        1e-3,
    )
    g_cond_sm_asu = g_cond_sm_3d.ravel()[grid.asu_reps]
    V1_3d = -np.log(np.maximum(g_cond_sm_3d, 0.05))

    vox_spacings = np.array([
        grid.cell.a / nu, grid.cell.b / nv, grid.cell.c / nw
    ], dtype=np.float64)
    max_shift_A = 0.55 * float(np.max(vox_spacings))

    accepted_asu = []      # list of dicts with x_cart, n_stab, pass_id, lam_iso, eigs, g_cond, w_bridge

    def _rebuild_expanded_tree():
        if not accepted_asu:
            return None, None, None
        pts_arr = np.array([rec["x_cart"] for rec in accepted_asu], dtype=np.float64)
        SX, Si = grid.sym_expand(pts_arr, cutoff_A=float(d_oo_min) + 0.8, dedup_self=False)
        if len(SX) == 0:
            return None, None, None
        return cKDTree(SX), SX, Si

    def _try_accept_candidates(cand_u_indices, score_vec, V_field_3d, pass_id: int, w_bridge_asu=None):
        if len(cand_u_indices) == 0 or len(accepted_asu) >= int(max_beads_asu):
            return
        order = cand_u_indices[np.argsort(-score_vec[cand_u_indices])]
        tree_acc, SX_acc, Si_acc = _rebuild_expanded_tree()

        for u_idx in order:
            if len(accepted_asu) >= int(max_beads_asu):
                break
            lin = int(grid.asu_reps[u_idx])
            i0 = lin // (nv * nw)
            rem = lin - i0 * (nv * nw)
            i1 = rem // nw
            i2 = rem - i1 * nw
            x0 = grid.asu_xyz[u_idx]

            # Quick pre-check before Hessian / polish (only skip < 1.0 A before pose-overlap check when M_g > 1)
            if tree_acc is not None:
                d_prev, _ = tree_acc.query(x0)
                pre_cut = (1.00 if M_g > 1 else float(d_oo_min)) - max_shift_A - 0.05
                if float(d_prev) < pre_cut:
                    continue

            gx, Hx = _cartesian_grad_and_hessian_at_ijk(V_field_3d, (i0, i1, i2), grid.O, grid.F)
            evals, evecs = np.linalg.eigh(Hx)
            evals_reg = np.maximum(evals, 1.0)
            dx = -(evecs @ ((evecs.T @ gx) / evals_reg))
            dx_norm = float(np.linalg.norm(dx))
            if dx_norm > max_shift_A:
                dx = dx * (max_shift_A / dx_norm)
            x_cand = x0 + dx

            # Check crystal-symmetry self-images (special-position snapping vs strict d_OO >= d_oo_min exclusion)
            self_pts, self_ds = _expand_single_orbit_near_point(grid, x_cand, float(d_oo_min))
            close_spec = self_ds < float(r_special_snap)
            n_stab = max(1, int(np.sum(close_spec)))
            if n_stab > 1:
                x_cand = np.mean(self_pts[close_spec], axis=0)
                self_pts, self_ds = _expand_single_orbit_near_point(grid, x_cand, float(d_oo_min))
                n_stab = max(1, int(np.sum(self_ds < 0.15)))

            if not allow_disordered_special_pair:
                # G6: Zero exceptions — every non-coincident symmetry mate of the SAME pose must satisfy d_OO >= d_oo_min!
                if np.any((self_ds >= 0.15) & (self_ds < float(d_oo_min))):
                    continue
                has_disordered_self_mate = False
            else:
                if np.any((self_ds >= 0.15) & (self_ds < 1.65)):
                    continue
                has_disordered_self_mate = bool(np.any((self_ds >= 1.65) & (self_ds < float(d_oo_min))))

            # G7: Post-polish solute heavy-atom clash guard & active-pose mask
            sol_ok, altloc_tag, occ_cap_sol, cand_pose_mask, alt_meta = _check_solute_clearance(x_cand, int(u_idx), int(pass_id))
            if not sol_ok:
                continue

            # Hard-core exclusion: strict d_OO >= d_oo_min within EVERY pose; disjoint-pose altloc pairs allowed >= 1.00 A
            disjoint_prev_indices = []
            if tree_acc is not None:
                close_nb = tree_acc.query_ball_point(x_cand, float(d_oo_min))
                if close_nb:
                    clash_same_pose = False
                    for nb_k in close_nb:
                        d_nb = float(np.linalg.norm(SX_acc[nb_k] - x_cand))
                        j_prev = int(Si_acc[nb_k])
                        prev_mask = accepted_asu[j_prev].get("pose_mask")
                        coexist = (
                            cand_pose_mask is None
                            or prev_mask is None
                            or len(cand_pose_mask) != len(prev_mask)
                            or bool(np.any(cand_pose_mask & prev_mask))
                        )
                        if coexist or d_nb < 1.00:
                            clash_same_pose = True
                            break
                        disjoint_prev_indices.append(j_prev)
                    if clash_same_pose:
                        continue

            # Compute 3D harmonic stiffness lambda_iso (must be stiff in all 3 Cartesian directions!)
            pos_eigs = np.maximum(evals, 0.0)
            lam_iso = 3.0 / float(np.sum(1.0 / (pos_eigs + 0.10)))
            eta_j = float(eta_max) * float(expit((lam_iso - float(lam_0)) / float(dlam)))
            if eta_j < float(eta_min_keep):
                continue

            for j_prev in disjoint_prev_indices:
                accepted_asu[j_prev]["disordered_pair"] = True

            gO_by_alt = (
                {L: round(float(gO_m[i, u_idx]), 5) for i, L in enumerate(alt_keys_sorted)}
                if (gO_m is not None and M_g == len(alt_keys_sorted) and len(alt_keys_sorted) > 0)
                else {}
            )
            accepted_asu.append({
                "u_idx": int(u_idx),
                "x_cart": x_cand,
                "n_stab": int(n_stab),
                "disordered_pair": bool(has_disordered_self_mate or len(disjoint_prev_indices) > 0),
                "disordered_self_mate": bool(has_disordered_self_mate),
                "pose_mask": cand_pose_mask,
                "altloc": altloc_tag,
                "best_open_alt": alt_meta["best_open_alt"],
                "gO_by_alt": gO_by_alt,
                "clash_alts": alt_meta["clash_alts"],
                "has_solute_clash": bool(len(alt_meta["clash_alts"]) > 0),
                "all_protein_alt": bool(alt_meta["all_protein_alt"]),
                "occ_cap": float(occ_cap_sol),
                "pass_id": int(pass_id),
                "lam_iso": float(lam_iso),
                "eigs": pos_eigs.tolist(),
                "eta": float(eta_j),
                "g_cond": float(g_cond_asu[u_idx]),
                "gO": float(gO_asu[u_idx]),
                "f_open": float(f_open_asu[u_idx]),
                "w_bridge": float(w_bridge_asu[u_idx]) if w_bridge_asu is not None else 0.0,
            })
            # Incremental update of expanded tree
            tree_acc, SX_acc, Si_acc = _rebuild_expanded_tree()

    # Pass 1: Primary solute-tethered & groove-caged hydration maxima
    max_mask_p1_3d = _find_26_local_maxima_mask(g_cond_sm_3d, min_val=float(gcond_min_p1) * 0.85)
    max_p1_asu = max_mask_p1_3d.ravel()[grid.asu_reps]
    if M_g > 1:
        g_elig_p1 = (g_pose_asu >= float(gO_min_p1)) & ((mw_g @ e_m) >= 0.08)
    else:
        g_elig_p1 = (gO_asu >= float(gO_min_p1))
    elig_p1 = np.nonzero(
        max_p1_asu
        & (supp_asu > 0.5)
        & g_elig_p1
        & (g_cond_sm_asu >= float(gcond_min_p1))
        & (drho_asu >= float(drho_min_p1))
    )[0]
    score_p1 = g_cond_sm_asu * (1.0 + 0.25 * np.minimum(tpin_asu, 4.0))
    _try_accept_candidates(elig_p1, score_p1, V1_3d, pass_id=1, w_bridge_asu=None)

    # Pass 2: Second-shell & groove-chain water-bridged sites at ~2.80 A from Pass-1 beads
    if len(accepted_asu) > 0 and len(accepted_asu) < int(max_beads_asu):
        p1_pts = np.array([rec["x_cart"] for rec in accepted_asu], dtype=np.float64)
        p1_str = np.array([
            np.clip((rec["g_cond"] - 1.0) / 1.5, 0.30, 1.40) * rec["eta"]
            for rec in accepted_asu
        ], dtype=np.float64)
        SX_p1, Si_p1 = grid.sym_expand(p1_pts, cutoff_A=float(r_bridge) + 3.0 * float(sig_bridge) + 0.2, dedup_self=True)
        if len(SX_p1) > 0:
            tree_asu = cKDTree(grid.asu_xyz)
            nb_b = tree_asu.query_ball_point(SX_p1, float(r_bridge) + 3.0 * float(sig_bridge), workers=w_fft)
            lens_b = np.array([len(x) for x in nb_b], dtype=np.int32)
            if lens_b.sum() > 0:
                ai_b = np.repeat(np.arange(len(SX_p1), dtype=np.int32), lens_b)
                ui_b = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb_b if len(x)])
                db = np.linalg.norm(grid.asu_xyz[ui_b] - SX_p1[ai_b], axis=1)
                wb_pair = p1_str[Si_p1[ai_b]] * np.exp(-0.5 * ((db - float(r_bridge)) / float(sig_bridge)) ** 2)
                w_bridge_asu = np.bincount(ui_b, weights=wb_pair, minlength=n_asu)

                pot_p2_asu = g_cond_asu + 0.55 * w_bridge_asu * open_gate
                pot_p2_sm_3d = np.maximum(
                    sp_fft.irfftn(
                        G_pot_k * sp_fft.rfftn(grid.asu_to_full_3d(pot_p2_asu), axes=(0, 1, 2), workers=w_fft),
                        s=grid.shape, axes=(0, 1, 2), workers=w_fft,
                    ),
                    1e-3,
                )
                V2_3d = -np.log(np.maximum(pot_p2_sm_3d, 0.05))
                max_p2_3d = _find_26_local_maxima_mask(pot_p2_sm_3d, min_val=1.35)
                max_p2_asu = max_p2_3d.ravel()[grid.asu_reps]
                bridged_ok = (w_bridge_asu >= 1.10) | ((w_bridge_asu >= 0.58) & (tpin_asu >= 0.45))
                elig_p2 = np.nonzero(
                    max_p2_asu
                    & bridged_ok
                    & (supp_asu > 0.5)
                    & (gO_asu >= float(gO_min_p2))
                    & (rho_cont_asu >= 0.85 * RHO_BULK)
                )[0]
                score_p2 = pot_p2_sm_3d.ravel()[grid.asu_reps]
                _try_accept_candidates(elig_p2, score_p2, V2_3d, pass_id=2, w_bridge_asu=w_bridge_asu)

    if not accepted_asu:
        if return_residual_bulk:
            return rho_in_3d.copy(), [], rho_in_3d.copy()
        return rho_in_3d.copy(), []

    # 3. Local basin partition & exact F000-conserving drain -> IT92 (O+2H) deposition on ASUGrid
    J = len(accepted_asu)
    bead_xyz = np.array([rec["x_cart"] for rec in accepted_asu], dtype=np.float64)
    eta_vec = np.array([rec["eta"] for rec in accepted_asu], dtype=np.float64)

    sigma0_sq = float(sigma_pot) ** 2
    b_tot_in = b_tot_pose_asu if b_tot_pose_asu is not None else aux.get("B_tot_asu")
    B_vec = np.empty(J, dtype=np.float64)
    for j, rec in enumerate(accepted_asu):
        u_j = rec["u_idx"]
        b_base = float(B_map)
        if B_anchor_asu is not None:
            b_base = max(b_base, float(B_anchor_asu[u_j]))
        g_sm_j = max(float(g_cond_sm_asu[u_j]) + 0.55 * float(rec["w_bridge"]), 1.05)
        c_amp = float(np.clip((g_sm_j - 0.85) / g_sm_j, 0.30, 0.90))
        sig_site_sq = max(c_amp / max(rec["lam_iso"], 0.35) - sigma0_sq, float(b_intr_min) / (8.0 * math.pi * math.pi))
        b_cand = float(np.clip(b_base + 8.0 * (math.pi ** 2) * sig_site_sq, b_base + float(b_intr_min), 65.0))
        if B_anchor_asu is not None:
            b_cand = min(b_cand, max(float(B_anchor_asu[u_j]), b_base + float(b_intr_min)))
        elif b_tot_in is not None:
            # Never re-blur a site into a wider B than its active-pose Stage-I rendering kernel!
            b_s1 = float(b_tot_in[u_j])
            if b_s1 > float(B_map) + 0.5:
                b_cand = min(b_cand, b_s1)
        else:
            # Coordinate-only Stage I (no B_tot_asu): cap at Stage I's intrinsic MD width (B_map + 15 A^2)
            # so flat l2 curvature never smears an ordered peak wider than the input continuum!
            b_cand = min(b_cand, max(float(B_map) + 15.0, 18.0))
        B_vec[j] = b_cand
        rec["B_iso"] = B_vec[j]

    tree_asu = cKDTree(grid.asu_xyz)
    r_sten_max = 3.85
    SX_all, Si_all = grid.sym_expand(bead_xyz, cutoff_A=max(float(r_cap), r_sten_max) + 0.15, dedup_self=False)
    nb_all = tree_asu.query_ball_point(SX_all, max(float(r_cap), r_sten_max), workers=w_fft)
    lens_all = np.array([len(x) for x in nb_all], dtype=np.int32)
    if lens_all.sum() == 0:
        if return_residual_bulk:
            return rho_in_3d.copy(), [], rho_in_3d.copy()
        return rho_in_3d.copy(), []

    ai_s = np.repeat(np.arange(len(SX_all), dtype=np.int32), lens_all)
    ui_s = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb_all if len(x)])
    ji_s = Si_all[ai_s]
    d_s = np.linalg.norm(grid.asu_xyz[ui_s] - SX_all[ai_s], axis=1)

    # Basin capture weights within r_cap: take minimum distance per (bead_orbit j, ASU voxel u) so special-position
    # self-images never double-claim basin electrons.
    in_cap = d_s <= float(r_cap)
    if not np.any(in_cap):
        if return_residual_bulk:
            return rho_in_3d.copy(), [], rho_in_3d.copy()
        return rho_in_3d.copy(), []

    ui_c = ui_s[in_cap]
    ji_c = ji_s[in_cap]
    d_c = d_s[in_cap]
    order_c = np.lexsort((d_c, ui_c, ji_c))
    ui_cs = ui_c[order_c]
    ji_cs = ji_c[order_c]
    d_cs = d_c[order_c]
    uniq_mask = np.ones(len(d_cs), dtype=bool)
    if len(d_cs) > 1:
        uniq_mask[1:] = (ji_cs[1:] != ji_cs[:-1]) | (ui_cs[1:] != ui_cs[:-1])
    ui_u = ui_cs[uniq_mask]
    ji_u = ji_cs[uniq_mask]
    d_u = d_cs[uniq_mask]

    sig_cap = 0.56 * float(r_cap)
    w_raw = eta_vec[ji_u] * np.exp(-0.5 * ((d_u / sig_cap) ** 2)) * expit((float(r_cap) - d_u) / 0.14)
    w_sum_u = np.bincount(ui_u, weights=w_raw, minlength=n_asu)
    # Partition of unity capped at eta_max: sum_j p_j(u) <= eta_max < 1 everywhere
    cap_env_u = np.minimum(w_sum_u, float(eta_max))
    p_ju = w_raw * (cap_env_u[ui_u] / np.maximum(w_sum_u[ui_u], 1e-15))

    # Clamp rho_bg at RHO_BULK in the drain floor so strong peaks never elevate their own residual pedestal!
    avail_asu = supp_asu * np.maximum(rho_cont_asu - float(bg_floor_frac) * np.minimum(rho_bg_asu, RHO_BULK), 0.0)
    drho_ju = p_ju * avail_asu[ui_u]
    E_raw_j = np.bincount(ji_u, weights=drho_ju * mult_vox[ui_u], minlength=J)

    # Pauli hard-sphere & active-pose occupancy cap per discrete site (<= 10.2 * occ_cap electrons per site)
    scale_j = np.ones(J, dtype=np.float64)
    for j, rec in enumerate(accepted_asu):
        n_sites_cell = float(n_ops) / float(max(rec["n_stab"], 1))
        base_cap_e = 5.1 if rec.get("disordered_self_mate", False) else 10.2
        max_e_per_site = base_cap_e * float(rec.get("occ_cap", 1.0))
        e_cap_cell = max_e_per_site * n_sites_cell
        if E_raw_j[j] > e_cap_cell and E_raw_j[j] > 1e-12:
            scale_j[j] = e_cap_cell / E_raw_j[j]

    drho_ju = drho_ju * scale_j[ji_u]
    E_j = np.bincount(ji_u, weights=drho_ju * mult_vox[ui_u], minlength=J)

    # Open-conformer steric gate prevents IT92 Gaussian tails from spilling < 1.8 A into protein nuclei (`G7`),
    # while evaluating to 1.0 in open solvent (`gcore_asu ~ f_open_asu`) and preserving exact F000 via `norm_j`.
    sten_gate_asu = supp_asu * np.clip(gcore_asu / np.maximum(f_open_asu, 0.20), 0.0, 1.0)

    # Precompute IT92 water stencil sum per orbit j on ASUGrid & deposit exact E_j electrons
    drain_asu = np.zeros(n_asu, dtype=np.float64)
    dep_asu = np.zeros(n_asu, dtype=np.float64)

    # Group stencil pairs by bead j via sort on ji_s
    ord_s = np.argsort(ji_s, kind="mergesort")
    ji_ord = ji_s[ord_s]
    ui_ord = ui_s[ord_s]
    d_ord = d_s[ord_s]
    splits_s = np.searchsorted(ji_ord, np.arange(J + 1))

    # Group capture pairs by bead j so we only drain beads whose stencil norm > 0
    ord_d = np.argsort(ji_u, kind="mergesort")
    ji_d_ord = ji_u[ord_d]
    ui_d_ord = ui_u[ord_d]
    drho_d_ord = drho_ju[ord_d]
    splits_d = np.searchsorted(ji_d_ord, np.arange(J + 1))

    divot_records = []
    for j, rec in enumerate(accepted_asu):
        if E_j[j] <= 1e-5:
            continue
        s0, s1 = int(splits_s[j]), int(splits_s[j + 1])
        if s1 <= s0:
            continue
        u_sub = ui_ord[s0:s1]
        d_sub = d_ord[s0:s1]
        k_vals = eval_it92_water_radial(d_sub, B_vec[j]) * sten_gate_asu[u_sub]
        u_uniq, inv_u = np.unique(u_sub, return_inverse=True)
        sten_u = np.bincount(inv_u, weights=k_vals, minlength=len(u_uniq))
        norm_j = float(np.sum(sten_u * mult_vox[u_uniq]))
        if norm_j <= 1e-10:
            continue

        d0, d1 = int(splits_d[j]), int(splits_d[j + 1])
        drain_asu[ui_d_ord[d0:d1]] += drho_d_ord[d0:d1]
        dep_asu[u_uniq] += (E_j[j] / norm_j) * sten_u

        n_sites_cell = float(n_ops) / float(max(rec["n_stab"], 1))
        e_per_site = float(E_j[j]) / max(n_sites_cell, 1.0)
        occ_max_cryst = float(rec.get("occ_cap", 1.0)) / float(max(rec["n_stab"], 1))
        occ_cryst = float(np.clip((e_per_site / 10.0) / float(max(rec["n_stab"], 1)), 0.01, occ_max_cryst))
        e_basin_tot = e_per_site / max(float(rec["eta"]), 0.25)
        occ_basin = float(np.clip((e_basin_tot / 10.0) / float(max(rec["n_stab"], 1)), occ_cryst, occ_max_cryst))
        rec_out = dict(rec)
        rec_out["electrons_site"] = round(e_per_site, 4)
        rec_out["occ"] = round(occ_cryst, 3)
        rec_out["occ_basin"] = round(occ_basin, 3)
        divot_records.append(rec_out)

    rho_res_bulk_asu = np.maximum(rho_cont_asu - drain_asu, 0.0)
    rho_out_asu = np.maximum(rho_cont_asu - drain_asu + dep_asu, 0.0)
    rho_out_3d = grid.asu_to_full_3d(rho_out_asu)
    divot_records.sort(key=lambda r: -r["electrons_site"])
    if return_residual_bulk:
        return rho_out_3d, divot_records, grid.asu_to_full_3d(rho_res_bulk_asu)
    return rho_out_3d, divot_records


def write_predicted_divots_pdb(path: str, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, divot_records) -> int:
    """Write condensed hydration divots as standard crystallographic `HOH` `HETATM` records with `REMARK 3` metadata."""
    st = gemmi.Structure()
    st.cell = cell
    st.spacegroup_hm = sg.xhm()
    st.raw_remarks = [
        f"REMARK   3 SURFNTURF PREDICTED HYDRATION DIVOTS: {len(divot_records)} ASU SITES",
        "REMARK   3 NOTE: ATOM OCC IS CONDENSED BEAD OCCUPANCY E_DRAINED / (10e * N_STAB),",
        "REMARK   3       COMPLEMENTING <OUT>_RESIDUAL_BULK.CCP4 (1 - ETA REMAINS IN CONTINUUM).",
        "REMARK   3       TOTAL BASIN OCCUPANCY BEFORE ETA PARTITION IS LISTED BELOW AS OCC_BASIN.",
    ]
    model = gemmi.Model("1")
    chain = gemmi.Chain("W")
    for idx, rec in enumerate(divot_records, start=1):
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(idx, " ")
        res.het_flag = "H"
        atom = gemmi.Atom()
        atom.name = "O"
        atom.element = gemmi.Element("O")
        alt_c = str(rec.get("altloc", " ") or " ")[:1]
        if alt_c != " ":
            atom.altloc = alt_c
        x, y, z = rec["x_cart"]
        atom.pos = gemmi.Position(float(x), float(y), float(z))
        atom.occ = float(rec["occ"])
        atom.b_iso = float(rec["B_iso"])
        res.add_atom(atom)
        chain.add_residue(res)
        st.raw_remarks.append(
            f"REMARK   3 DIVOT {idx:4d} ALTLOC={alt_c!r} OCC={rec['occ']:.3f} "
            f"OCC_BASIN={rec.get('occ_basin', rec['occ']):.3f} B={rec['B_iso']:5.2f} ETA={rec.get('eta', 0.0):.3f}"
        )
    model.add_chain(chain)
    st.add_model(model)
    from .io import write_pdb_preserving_case
    write_pdb_preserving_case(st, str(path))
    return len(divot_records)
