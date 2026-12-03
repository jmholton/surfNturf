"""surfNturf core differentiable hydration field:
PMF + Lone Pairs + Langmuir + Multi-Step Tetrahedral OZ + Rosenfeld 0D Cavity Cap + Optional Crystal E-Field + IT92 Rendering.

Implements:
  1. Exact crystal-symmetry Asymmetric Unit (ASU) orbit indexing on 3D CCP4 grids (zero train/test leak).
  2. 10-class real chemical atom typing keeping explicit protein hydrogens + 3 explicit lone-pair virtual-site classes
     (`use_lp=True`: `LP_sp2` at 120 deg on C=O / aromatic N, `LP_neg` on COO-/oxyanions, `LP_sp3` at 109.47 deg on OH)
     and multi-altloc conformer completion (`reconnect`, `letters`, or `quantiles`).
  3. C2-smooth cardinal cubic B-spline radial potentials u_t(r) on [1.4, 5.6 A] pinned to 0 in bulk.
  4. Grand-canonical Langmuir saturation g_O = (1/alpha) * sigmoid(log(alpha/(1-alpha)) - U).
  5. Multi-step (`n_oz_steps=4`) radial Ornstein-Zernike + directional tetrahedral (109.47 deg, l=0,1,2 spherical
     harmonics on the 2.80 A H-bond shell) self-consistent network closure (`use_tet_oz=True`) with exact analytical
     empty-bulk asymptote subtraction (`zero_bulk_offset=True`, guaranteeing g_O(inf) == 1.000 identically).
  6. Parameter-free Rosenfeld 0D hard-sphere cavity packing cap (`use_pauli_cap=True`, r_cav = 1.30 A) enforcing at
     most ~1 water molecule (10 e) per 2.60 A oxygen exclusion sphere while leaving 1-HB/2-HB & bulk water untouched.
  7. Optional screened, Thole-damped AMBER-charge crystal electric-field polarization (`use_epol=False` by default)
     capturing |E|, |E|^2, and 3-body cross-atom cooperativity |sum_a E_a|^2 - sum_a |E_a|^2.
  8. Acceptor-only water-H orientation term (strictly zero net charge, conserving F000) + exact IT92 rendering.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import glob
import math
import os
import warnings
import numpy as np
import gemmi
from scipy import fft as sp_fft
from scipy.spatial import cKDTree
from scipy.special import expit

from .accel import (
    MAX_ACCEL_TYPES,
    get_backend,
    parse_omp_threads,
    ensure_omp_lib,
    accel_asu_to_full_3d,
    accel_full_3d_to_asu_grad,
    accel_full_3d_to_asu_mean,
    accel_eval_pmf_tensors,
    accel_eval_pmf_direct,
    accel_eval_cage_pin_additive,
    accel_eval_epol_additive,
    accel_eval_sol_hb,
    accel_oz_pauli_forward,
    accel_oz_pauli_backward,
    accel_omp_gemv_fwd,
    accel_omp_gemv_bwd,
    accel_blur_single_b_fwd,
    accel_solv_to_fpart,
    accel_fpart_grad_to_asu,
)

RHO_BULK = 0.3344          # pure liquid water electron density (e / A^3)
R_OH = 0.9572              # water O-H bond length (A)

ATOM_TYPES = [
    'O_carb',   # 0: neutral carbonyl/amide acceptor O (backbone O, ASN OD1, GLN OE1)
    'O_neg',    # 1: anionic carboxylate/oxyanion O + compact coordinating ions (F-, Mg2+, Zn2+, Ca2+, Na+, Fe, Cu, Mn)
    'O_hyd',    # 2: hydroxyl O (SER OG, THR OG1, TYR OH) + unprotonated aromatic N acceptor
    'N_don',    # 3: amide/amine/guanidinium/proline heavy N + large halides/cations (Cl-, Br-, I-, K+)
    'H_pol',    # 4: neutral polar H-bond donor H (bonded to neutral N or O)
    'H_pos',    # 5: cationic polar H-bond donor H (N-term, LYS HZ*, ARG HE/HH*, HIP)
    'C_sp2',    # 6: planar sp2 carbon + tetrahedral P/As core
    'C_sp3',    # 7: aliphatic sp3 carbon (CA, CB, etc.)
    'H_apol',   # 8: nonpolar carbon-bonded H
    'S_sul',    # 9: sulfur / selenium (CYS SG, MET SD, MSE SE)
]
LP_TYPES = [
    'LP_sp2',   # 10: sp2 lone-pair virtual site (carbonyl C=O 120 deg in-plane lobes; aromatic N external bisector)
    'LP_neg',   # 11: anionic carboxylate / oxyanion lone-pair virtual site
    'LP_sp3',   # 12: sp3 tetrahedral out-of-plane lone-pair virtual site (hydroxyl / ether O)
]
EXTENDED_ATOM_TYPES = ATOM_TYPES + LP_TYPES
ACCEPTOR_TYPES = (0, 1, 2)
TWO_TYPES = ['pol', 'apol']

_COMPACT_IONS = {
    'F', 'LI', 'BE', 'NA', 'MG', 'AL', 'CA', 'SC', 'TI', 'V', 'CR', 'MN', 'FE',
    'CO', 'NI', 'CU', 'ZN', 'GA', 'SR', 'Y', 'ZR', 'MO', 'CD', 'IN', 'SN', 'LA', 'HG', 'PB',
}
_LARGE_POLAR_IONS = {'CL', 'BR', 'I', 'K', 'RB', 'CS', 'BA', 'TL'}
_CTERM_AMIDE_CAPS = {'NHE', 'NH2', 'CT2'}
_STD_AA_BASE = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'CYX', 'GLN', 'GLU', 'GLY',
    'HIS', 'HID', 'HIE', 'HIP', 'ILE', 'LEU', 'LYS', 'MET', 'MSE',
    'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
}
_RESNAME_ALIASES = {
    'HSD': 'HID', 'HSE': 'HIE', 'HSP': 'HIP',
    'CHID': 'HID', 'CHIE': 'HIE', 'CHIP': 'HIP', 'CHIS': 'HIS',
    'NHID': 'HID', 'NHIE': 'HIE', 'NHIP': 'HIP', 'NHIS': 'HIS',
    'ASH': 'ASP', 'GLH': 'GLU', 'LYN': 'LYS', 'CYM': 'CYS',
}


def _canon_aa_resname(resname: str) -> str:
    """Normalize AMBER/CHARMM protonation & N/C-terminal residue aliases (e.g. CHID -> HID, HSE -> HIE)."""
    r = resname.strip().upper()
    if r in _RESNAME_ALIASES:
        return _RESNAME_ALIASES[r]
    if len(r) == 4 and r[0] in ('N', 'C') and r[1:] in _STD_AA_BASE:
        return r[1:]
    return r

R_MIN = 1.40
DR = 0.30
N_KNOTS = 14               # knots at 1.4, 1.7, ..., 5.3 A; knot 14 at 5.6 A is pinned to 0.0
R_CUT = R_MIN + DR * N_KNOTS   # 5.60 A

# Acceptor water-H polarization spline knots: 1.3, 1.55, ..., 3.3 A (9 knots; pinned to 0 at 3.55 A)
RH_MIN = 1.30
DRH = 0.25
N_HKNOTS = 9
RH_CUT = RH_MIN + DRH * N_HKNOTS  # 3.55 A

# Water-water Ornstein-Zernike radial shell radii (A) and Gaussian shell thickness (A)
OZ_RADII = np.array([1.25, 1.90, 2.80, 3.60, 4.50], dtype=np.float64)
OZ_SIGMA = 0.32

# Lone-pair, tetrahedral OZ, Rosenfeld 0D cavity cap, and crystal electric-field constants
D_LP = 0.65          # Lone-pair virtual-site offset from acceptor O/N nucleus (A)
R_TET = 2.80         # H-bond network shell radius for tetrahedral l=0,1,2 moments (A)
SIG_TET = 0.30       # Radial Gaussian width of 2.80 A H-bond shell window (A)
OZ_DAMP = 0.65       # Under-relaxation factor for multi-step self-consistent OZ closure
R_CAV = 1.30         # Rosenfeld 0D oxygen exclusion cavity radius (diameter 2.60 A < d_OO_min)
A_CAV = 0.10         # Smooth Fermi skin of 0D exclusion cavity indicator (A)
N_CAV_MAX = 1.05     # Hard-sphere 1-water ceiling per 2.60 A cavity
BETA_CAV = 10.0      # Sharpness of 0D cavity softplus cap
E_CUT = 7.50         # Crystal electric-field cutoff (A)
LAMBDA_DEBYE = 5.50  # Screened crystal dielectric decay length (A)
A_THOLE = 0.65       # Short-range Thole polarization damping length (A)
E_UNIT = 0.10        # Characteristic electric field unit (e / A^2) for O(1) conditioning

N_CAGE = 6           # 3D groove caging (opp, 3d) + directional H-bond lobes (don_pol, don_pos, bident_pos, acc_lp)
CAGE_CUT = 4.90      # Cutoff radius for 3D groove-caging & directional H-bond tensor (A)
N_BINTR = 3          # Intrinsic site thermal mobility B_intr(x; psi_B) parameters [raw_bmin, raw_db_surf, raw_gamma]
_BINTR_LEVELS = 5.0 * (2.0 ** (np.arange(13, dtype=np.float64) - 3.0))
_BINTR_Z0 = float(np.log(_BINTR_LEVELS[0]))
_BINTR_DZ = float(np.log(2.0))
_COND_C0 = 4.0       # Steric openness threshold in k_B T for conditional open-conformer OZ & PauliCap
_COND_W0 = 0.75      # Smooth transition width in k_B T for open-conformer indicator
_COND_SIG_REF = 1.0 / (1.0 + math.exp(-_COND_C0 / _COND_W0))

_DEFAULT_CLASS_Q = np.array(
    [-0.57, -0.80, -0.60, -0.45, +0.31, +0.38, +0.15, -0.05, +0.05, -0.20, 0.0, 0.0, 0.0],
    dtype=np.float64,
)

SP2_CARBONS = {
    ('ASP', 'CG'), ('GLU', 'CD'), ('ASN', 'CG'), ('GLN', 'CD'), ('ARG', 'CZ'),
    ('PHE', 'CG'), ('PHE', 'CD1'), ('PHE', 'CD2'), ('PHE', 'CE1'), ('PHE', 'CE2'), ('PHE', 'CZ'),
    ('TYR', 'CG'), ('TYR', 'CD1'), ('TYR', 'CD2'), ('TYR', 'CE1'), ('TYR', 'CE2'), ('TYR', 'CZ'),
    ('TRP', 'CG'), ('TRP', 'CD1'), ('TRP', 'CD2'), ('TRP', 'CE2'), ('TRP', 'CE3'),
    ('TRP', 'CZ2'), ('TRP', 'CZ3'), ('TRP', 'CH2'),
    ('HIS', 'CG'), ('HIS', 'CD2'), ('HIS', 'CE1'),
    ('HID', 'CG'), ('HID', 'CD2'), ('HID', 'CE1'),
    ('HIE', 'CG'), ('HIE', 'CD2'), ('HIE', 'CE1'),
    ('HIP', 'CG'), ('HIP', 'CD2'), ('HIP', 'CE1'),
}

_BACKBONE_Q = {
    'N': -0.4157, 'H': 0.2719, 'HN': 0.2719, 'CA': 0.0321, 'HA': 0.0823,
    'HA2': 0.0823, 'HA3': 0.0823, 'C': 0.5973, 'O': -0.5679, 'OXT': -0.7850,
}

_SIDECHAIN_Q = {
    'GLY': {'CA': -0.0502},
    'ASP': {'CG': 0.6028, 'OD1': -0.8014, 'OD2': -0.8014},
    'GLU': {'CD': 0.6376, 'OE1': -0.8188, 'OE2': -0.8188},
    'LYS': {'NZ': -0.3800, 'HZ1': 0.4600, 'HZ2': 0.4600, 'HZ3': 0.4600},
    'ARG': {'NE': -0.5300, 'HE': 0.3600, 'CZ': 0.8100,
            'NH1': -0.8600, 'HH11': 0.5200, 'HH12': 0.5200,
            'NH2': -0.8600, 'HH21': 0.5200, 'HH22': 0.5200},
    'ASN': {'CG': 0.6730, 'OD1': -0.5930, 'ND2': -0.9200, 'HD21': 0.4200, 'HD22': 0.4200},
    'GLN': {'CD': 0.6986, 'OE1': -0.6086, 'NE2': -0.9400, 'HE21': 0.4250, 'HE22': 0.4250},
    'SER': {'CB': 0.1271, 'OG': -0.6546, 'HG': 0.4275},
    'THR': {'CB': 0.2159, 'OG1': -0.6761, 'HG1': 0.4102},
    'TYR': {'CZ': 0.1587, 'OH': -0.5579, 'HH': 0.3992},
    'TRP': {'NE1': -0.3412, 'HE1': 0.3412},
    'CYS': {'CB': 0.0186, 'SG': -0.3119, 'HG': 0.1933},
    'CYX': {'CB': 0.0081, 'SG': -0.1081},
    'MET': {'CG': 0.0369, 'SD': -0.2738, 'CE': -0.0131},
    'MSE': {'CG': 0.0369, 'SE': -0.2738, 'CE': -0.0131},
    'PRO': {'N': -0.2548, 'CD': -0.0174, 'CA': 0.0605, 'C': 0.5973, 'O': -0.5679},
}


def softplus(x, beta=4.0):
    """Overflow-safe C-infinity softplus: (1/beta) * log(1 + exp(beta * x))."""
    bx = beta * np.asarray(x, dtype=np.float64)
    out = np.where(bx > 30.0, np.asarray(x, dtype=np.float64), np.log1p(np.exp(np.clip(bx, -60.0, 30.0))) / beta)
    return float(out) if np.ndim(x) == 0 else out


def _unit_vec(v):
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else None


class TetrahedralNetworkKernels:
    """Exact discrete `rfftn` kernels on `ASUGrid` for 2.80 A H-bond coordination & tetrahedral (109.47 deg) closure."""

    def __init__(self, grid: 'ASUGrid', r_hb: float = R_TET, sig_hb: float = SIG_TET):
        self.grid = grid
        self.shape = grid.shape
        self.vox_vol = float(grid.cell.volume) / float(grid.nvox)
        vox_mol = self.vox_vol * float(grid.n_bulk)

        df = grid.frac - np.rint(grid.frac)
        dr = df @ grid.O.T
        r = np.linalg.norm(dr, axis=1)
        inv_r = 1.0 / np.maximum(r, 1e-12)
        u = dr * inv_r[:, None]
        u[r < 1e-10] = 0.0

        w_sh = np.exp(-0.5 * ((r - float(r_hb)) / float(sig_hb)) ** 2)
        w_sh[r < 1e-10] = 0.0

        self.K0 = np.fft.rfftn(w_sh.reshape(self.shape), axes=(0, 1, 2))
        self.K0_conj = np.conj(self.K0)

        self.K1 = np.empty((3,) + self.K0.shape, dtype=np.complex128)
        for a in range(3):
            self.K1[a] = np.fft.rfftn((w_sh * u[:, a]).reshape(self.shape), axes=(0, 1, 2))
        self.K1_conj = np.conj(self.K1)

        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        s2 = math.sqrt(2.0)
        is2 = 1.0 / s2
        is6 = 1.0 / math.sqrt(6.0)
        phis = [
            is2 * (ux * ux - uy * uy),
            is6 * (2.0 * uz * uz - ux * ux - uy * uy),
            s2 * ux * uy,
            s2 * ux * uz,
            s2 * uy * uz,
        ]
        self.K2 = np.empty((5,) + self.K0.shape, dtype=np.complex128)
        for p in range(5):
            self.K2[p] = np.fft.rfftn((w_sh * phis[p]).reshape(self.shape), axes=(0, 1, 2))
        self.K2_conj = np.conj(self.K2)

        # Exact empty-bulk (g == 1, F_hbsol == 0) baseline constants for `zero_bulk_offset=True`
        xi_0 = math.log(2.0) / 4.0
        hb_0 = vox_mol * xi_0
        nc_0 = hb_0 * float(np.real(self.K0[0, 0, 0]))
        j1_0_sq = sum((hb_0 * float(np.real(self.K1[a, 0, 0, 0]))) ** 2 for a in range(3))
        q2_0_sq = sum((hb_0 * float(np.real(self.K2[p, 0, 0, 0]))) ** 2 for p in range(5))
        self.A_frust_0 = (q2_0_sq + (2.0 / 3.0) * j1_0_sq) / (1.0 + nc_0 * nc_0)
        self.sat_nc_0 = (nc_0 * nc_0) / (1.0 + 0.25 * nc_0 * nc_0)
        self.T_coop_0 = self.sat_nc_0 * math.exp(-2.0 * self.A_frust_0)


class ASUGrid:
    """Periodic 3D crystal grid with exact SpaceGroup Asymmetric Unit (ASU) reduction and Fourier kernels."""

    def __init__(self, cell, sg, full_shape, step=2):
        if cell is None or not cell.is_crystal():
            raise ValueError("ASUGrid requires a valid crystallographic UnitCell")
        self.cell = cell
        self.sg = sg if sg is not None else gemmi.SpaceGroup('P 1')
        self.full_shape = tuple(int(k) for k in full_shape)
        self.step = int(step)
        if self.step < 1 or any(k < self.step or (k % self.step) != 0 for k in self.full_shape):
            raise ValueError(f"Grid full_shape {self.full_shape} is not divisible by step={self.step}")
        self.shape = tuple(k // self.step for k in self.full_shape)
        nu, nv, nw = self.shape
        self.nvox = nu * nv * nw
        self.O = np.array(cell.orth.mat.tolist(), dtype=np.float64)
        self.F = np.array(cell.frac.mat.tolist(), dtype=np.float64)
        self.f_row_norms = np.linalg.norm(self.F, axis=1)
        self.ops = list(self.sg.operations())

        iu = np.arange(0, self.full_shape[0], self.step)[:nu] / self.full_shape[0]
        iv = np.arange(0, self.full_shape[1], self.step)[:nv] / self.full_shape[1]
        iw = np.arange(0, self.full_shape[2], self.step)[:nw] / self.full_shape[2]
        fr = np.stack(np.meshgrid(iu, iv, iw, indexing='ij'), axis=-1).reshape(-1, 3)
        self.frac = fr
        self.xyz = fr @ self.O.T

        grid_dims = np.array([nu, nv, nw], dtype=np.float64)
        ijk = np.stack(np.meshgrid(np.arange(nu), np.arange(nv), np.arange(nw), indexing='ij'), axis=-1).reshape(-1, 3)
        canon = np.arange(self.nvox, dtype=np.int64)
        for op in self.ops:
            R = np.array(op.rot, dtype=np.float64) / op.DEN
            t = np.array(op.tran, dtype=np.float64) / op.DEN
            mapped = ((ijk / grid_dims) @ R.T + t) * grid_dims
            if np.max(np.abs(mapped - np.rint(mapped))) >= 1e-6:
                raise ValueError(
                    f"Grid shape {self.shape} (full_shape={self.full_shape}, step={self.step}) is incompatible "
                    f"with symmetry operator {op.triplet()} of space group {self.sg.hm}"
                )
            mapped_i = np.mod(np.rint(mapped).astype(np.int64), np.array([nu, nv, nw], dtype=np.int64))
            lin = (mapped_i[:, 0] * nv + mapped_i[:, 1]) * nw + mapped_i[:, 2]
            canon = np.minimum(canon, lin)
        asu_reps, inv = np.unique(canon, return_inverse=True)
        self.asu_reps = asu_reps
        self.full_to_asu = inv.astype(np.int32)
        self.n_asu = len(asu_reps)
        self.asu_xyz = self.xyz[asu_reps]
        self.orbit_mult = np.bincount(self.full_to_asu, minlength=self.n_asu).astype(np.float64)

        h = np.fft.fftfreq(nu, 1.0 / nu)[:, None, None]
        k = np.fft.fftfreq(nv, 1.0 / nv)[None, :, None]
        l = np.fft.rfftfreq(nw, 1.0 / nw)[None, None, :]
        hkl = np.stack(np.broadcast_arrays(h, k, l), axis=-1)
        q_cart = hkl @ self.F
        inv_d2 = np.sum(q_cart ** 2, axis=-1)
        self.stol2 = inv_d2 / 4.0
        self.stol = np.sqrt(self.stol2)

        o_it = gemmi.Element('O').it92
        h_it = gemmi.Element('H').it92
        fO = np.full_like(self.stol2, o_it.c)
        for ai, bi in zip(o_it.a, o_it.b):
            fO = fO + ai * np.exp(-bi * self.stol2)
        fH = np.full_like(self.stol2, h_it.c)
        for ai, bi in zip(h_it.a, h_it.b):
            fH = fH + ai * np.exp(-bi * self.stol2)
        kr = 4.0 * np.pi * self.stol * R_OH
        j0 = np.where(kr > 1e-8, np.sin(kr) / np.where(kr > 1e-8, kr, 1.0), 1.0)
        self.f_water_0 = fO + 2.0 * fH * j0
        self.f_H_0 = fH.copy()
        self.f_H_0[0, 0, 0] = 0.0
        self.n_bulk = RHO_BULK / float(self.f_water_0[0, 0, 0])

        k_rad = 4.0 * np.pi * self.stol
        gauss_env = np.exp(-0.5 * (k_rad * OZ_SIGMA) ** 2)
        oz = []
        for Rq in OZ_RADII:
            x = k_rad * Rq
            sinc = np.where(x > 1e-8, np.sin(x) / np.where(x > 1e-8, x, 1.0), 1.0)
            oz.append(sinc * gauss_env)
        self.oz_kernels = np.stack(oz, axis=0)
        self.oz_dc = np.real(self.oz_kernels[:, 0, 0, 0]).astype(np.float64)

        self._tet_kernels = None
        self._cav_cache = None

    def get_tet_kernels(self) -> TetrahedralNetworkKernels:
        if self._tet_kernels is None:
            self._tet_kernels = TetrahedralNetworkKernels(self)
        return self._tet_kernels

    def get_cavity_kernel(self):
        """Return lazy-cached `(K_cav, K_cav_conj, n_cav_bulk)` for Rosenfeld 0D 1-water exclusion cap."""
        if self._cav_cache is None:
            df = self.frac - np.rint(self.frac)
            r = np.linalg.norm(df @ self.O.T, axis=1)
            w_cav = expit((R_CAV - r) / A_CAV).reshape(self.shape)
            K_cav = np.fft.rfftn(w_cav, axes=(0, 1, 2))
            K_cav_conj = np.conj(K_cav)
            vox_mol = (float(self.cell.volume) / float(self.nvox)) * float(self.n_bulk)
            n_cav_bulk = vox_mol * float(np.real(K_cav[0, 0, 0]))
            self._cav_cache = (K_cav, K_cav_conj, n_cav_bulk)
        return self._cav_cache

    def water_kernel(self, B_map):
        dw = np.exp(-float(B_map) * self.stol2)
        return self.f_water_0 * dw, self.f_H_0 * dw

    def asu_to_full_3d(self, arr_asu):
        bk = get_backend()
        if bk != 'python':
            host_bk = 'omp' if ensure_omp_lib() is not None else bk
            return accel_asu_to_full_3d(self, arr_asu, host_bk)
        return arr_asu[self.full_to_asu].reshape(self.shape)

    def full_3d_to_asu_grad(self, grad_3d):
        bk = get_backend()
        if bk != 'python':
            host_bk = 'omp' if ensure_omp_lib() is not None else bk
            return accel_full_3d_to_asu_grad(self, grad_3d, host_bk)
        return np.bincount(self.full_to_asu, grad_3d.ravel(), minlength=self.n_asu)

    def full_3d_to_asu_mean(self, arr_3d):
        bk = get_backend()
        if bk != 'python':
            host_bk = 'omp' if ensure_omp_lib() is not None else bk
            return accel_full_3d_to_asu_mean(self, arr_3d, host_bk)
        return np.bincount(self.full_to_asu, arr_3d.ravel(), minlength=self.n_asu) / self.orbit_mult

    def sym_expand(self, xyz, margin=None, cutoff_A=R_CUT, dedup_self: bool = False, dirs=None):
        """Expand Cartesian coordinates by all space-group and lattice images within `cutoff_A` of [0, 1)^3.

        When `dedup_self=True`, solute atoms whose symmetry self-images fall within 0.25 A of one another (e.g. within
        0.125 A of a 2-fold rotation axis) emit only one image per coincident self-orbit so PMF/OZ/Epol spline
        potentials are never multiplied 2x-6x. Pre-filtering stabilizers in O(n_ops * N) keeps high-symmetry groups fast.
        When `dirs` (`shape (N, 3)`) is provided, rotates unit vectors by `O @ R @ F` and returns `(SX, Si, Sdirs)`.
        """
        if len(xyz) == 0:
            if dirs is not None:
                return np.zeros((0, 3)), np.zeros(0, dtype=np.int32), np.zeros((0, 3))
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int32)
        m_vec = self.f_row_norms * (float(cutoff_A) + 0.05)
        if margin is not None:
            m_vec = np.maximum(m_vec, float(margin))
        k_max = [int(math.ceil(float(m_vec[a]))) for a in range(3)]
        shifts = np.stack(
            np.meshgrid(
                np.arange(-k_max[0], k_max[0] + 1, dtype=np.float64),
                np.arange(-k_max[1], k_max[1] + 1, dtype=np.float64),
                np.arange(-k_max[2], k_max[2] + 1, dtype=np.float64),
                indexing='ij',
            ),
            axis=-1,
        ).reshape(-1, 3)

        f = np.asarray(xyz, dtype=np.float64) @ self.F.T
        d_in = np.asarray(dirs, dtype=np.float64) if dirs is not None else None
        out_p, out_i = [], []
        out_d = [] if d_in is not None else None
        lo = -m_vec[None, :]
        hi = 1.0 + m_vec[None, :]
        op_mats = [(np.array(op.rot, dtype=np.float64) / op.DEN, np.array(op.tran, dtype=np.float64) / op.DEN)
                   for op in self.ops]
        spec_idx = None
        prev_spec_gs = []
        if dedup_self and len(op_mats) > 1:
            is_spec = np.zeros(len(f), dtype=bool)
            for Rc, tc in op_mats:
                if np.all(np.abs(Rc - np.eye(3)) < 1e-9) and np.all(np.abs(np.mod(tc + 0.5, 1.0) - 0.5) < 1e-9):
                    continue
                df0 = np.mod((f @ Rc.T + tc) - f + 0.5, 1.0) - 0.5
                is_spec |= (np.sum((df0 @ self.O.T) ** 2, axis=1) < 0.0625)
            if np.any(is_spec):
                spec_idx = np.nonzero(is_spec)[0]

        for R, t in op_mats:
            g = f @ R.T + t
            g -= np.floor(g)
            d_rot = (d_in @ (self.O @ R @ self.F).T) if d_in is not None else None
            active_atom = None
            if spec_idx is not None:
                gs = g[spec_idx]
                if prev_spec_gs:
                    dup_s = np.zeros(len(spec_idx), dtype=bool)
                    for gp in prev_spec_gs:
                        df = np.mod(gs - gp + 0.5, 1.0) - 0.5
                        dup_s |= (np.sum((df @ self.O.T) ** 2, axis=1) < 0.0625)
                    if np.any(dup_s):
                        active_atom = np.ones(len(f), dtype=bool)
                        active_atom[spec_idx[dup_s]] = False
                prev_spec_gs.append(gs)
            for s in shifts:
                h = g + s
                m = np.all((h >= lo) & (h < hi), axis=1)
                if active_atom is not None:
                    m = m & active_atom
                if np.any(m):
                    out_p.append(h[m] @ self.O.T)
                    out_i.append(np.nonzero(m)[0])
                    if out_d is not None:
                        out_d.append(d_rot[m])
        if not out_p:
            if out_d is not None:
                return np.zeros((0, 3)), np.zeros(0, dtype=np.int32), np.zeros((0, 3))
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int32)
        if out_d is not None:
            return np.vstack(out_p), np.concatenate(out_i).astype(np.int32), np.vstack(out_d)
        return np.vstack(out_p), np.concatenate(out_i).astype(np.int32)


def _rec_chain_icode(rec):
    if len(rec) == 7:
        return str(rec[5]).strip(), str(rec[6]).strip()
    if len(rec) >= 8:
        return str(rec[6]).strip(), str(rec[7]).strip()
    return '', ''


def _gemmi_chain_icode(ch_idx: int, ch: gemmi.Chain, r: gemmi.Residue):
    ch_tag = ch.name.strip() or f'#{ch_idx}'
    ic_tag = r.seqid.icode.strip() if r.seqid.icode != '\0' else ''
    return ch_tag, ic_tag


def assign_atom_partial_charges(atom_list, bonded_h_by_idx, bonded_hv_by_idx):
    """Assign electrostatically balanced AMBER-scale partial atomic charges `q_a` (in `e`) to ordered real atoms."""
    n = len(atom_list)
    q = np.zeros(n, dtype=np.float64)

    # Identify doubly protonated HIS/HIP rings and true C-terminal COO- (C bonded to O + OXT without an amide N)
    res_his_nd1_h = {}
    res_his_ne2_h = {}
    cterm_c_indices = set()
    cterm_oxt_indices = set()
    for i, rec in enumerate(atom_list):
        rseq, res, name, elem, _ = rec[:5]
        ch_id, ic_id = _rec_chain_icode(rec)
        rn_c = _canon_aa_resname(res)
        rkey = (ch_id, rseq, ic_id, rn_c)
        an = name.strip().upper()
        el = elem.strip().upper()
        if rn_c in ('HIS', 'HID', 'HIE', 'HIP') and el == 'N':
            if an == 'ND1':
                res_his_nd1_h[rkey] = len(bonded_h_by_idx[i]) > 0
            elif an == 'NE2':
                res_his_ne2_h[rkey] = len(bonded_h_by_idx[i]) > 0
        if an == 'OXT' and bonded_hv_by_idx[i] and len(bonded_h_by_idx[i]) == 0:
            c_idx = bonded_hv_by_idx[i][0]
            c_has_amide_n = any(atom_list[k][3].strip().upper() == 'N' for k in bonded_hv_by_idx[c_idx])
            if not c_has_amide_n:
                cterm_c_indices.add(c_idx)
                cterm_oxt_indices.add(i)

    def _is_cterm_amide_n(idx_n: int) -> bool:
        rn_u = atom_list[idx_n][1].strip().upper()
        an_u = atom_list[idx_n][2].strip().upper()
        el_u = atom_list[idx_n][3].strip().upper()
        if el_u != 'N':
            return False
        if rn_u in _CTERM_AMIDE_CAPS or an_u == 'NXT':
            return True
        if an_u == 'N' and len(bonded_h_by_idx[idx_n]) >= 2:
            hv_names = {atom_list[k][2].strip().upper() for k in bonded_hv_by_idx[idx_n]}
            if 'C' in hv_names and 'CA' not in hv_names:
                return True
        return False

    for i, rec in enumerate(atom_list):
        rseq, res, name, elem, _xyz = rec[:5]
        ch_id, ic_id = _rec_chain_icode(rec)
        rn_raw = res.strip().upper()
        rn = _canon_aa_resname(rn_raw)
        rkey = (ch_id, rseq, ic_id, rn)
        an = name.strip().upper()
        el = elem.strip().upper()
        if el == 'D':
            el = 'H'

        if rn_raw in ('CL', 'BR', 'I', 'F'):
            q[i] = -1.0
            continue
        if rn_raw in ('NA', 'K', 'LI', 'RB', 'CS'):
            q[i] = +1.0
            continue
        if rn_raw in ('MG', 'ZN', 'CA', 'MN', 'FE', 'CU', 'CO', 'NI', 'SR', 'BA', 'CD'):
            q[i] = +2.0
            continue
        if rn_raw in ('SO4', 'SUL'):
            q[i] = 1.40 if el == 'S' else -0.850
            continue
        if rn_raw in ('PO4', 'PI'):
            q[i] = 1.36 if el == 'P' else -0.840
            continue

        # C-terminal carboxylate (C + O + OXT sums to -0.9706 vs neutral C + O = +0.0294 -> exact -1.0000 shift)
        if i in cterm_c_indices and an == 'C':
            q[i] = 0.5994
            continue
        if an == 'O' and any(j in cterm_c_indices for j in bonded_hv_by_idx[i]):
            q[i] = -0.7850
            continue
        if an == 'OXT':
            q[i] = -0.7850 if (i in cterm_oxt_indices) else -0.5679
            continue

        # Neutral C-terminal primary amide (-CONH2 via NHE/NH2 cap or NXT+HXT1/HXT2; N + 2H == 0.0000)
        if _is_cterm_amide_n(i):
            q[i] = -0.8400
            continue
        if el == 'H' and bonded_hv_by_idx[i] and _is_cterm_amide_n(bonded_hv_by_idx[i][0]):
            n_nh = max(len(bonded_h_by_idx[bonded_hv_by_idx[i][0]]), 1)
            q[i] = 0.8400 / n_nh
            continue

        # Topology-based N-terminal cationic amine (NH3+ / PRO NH2+), independent of H atom naming (H1/H2/H3 vs H/H2/H3)
        _na_names = ('A', 'C', 'G', 'U', 'DA', 'DC', 'DG', 'DT', 'ADE', 'CYT', 'GUA', 'URI', 'THY')
        if an == 'N' and len(bonded_h_by_idx[i]) >= 2 and rn not in _na_names:
            q[i] = -0.2548 if rn == 'PRO' else -0.3000
            continue
        if el == 'H' and bonded_hv_by_idx[i] and rn not in _na_names:
            p_idx = bonded_hv_by_idx[i][0]
            if atom_list[p_idx][2].strip().upper() == 'N' and len(bonded_h_by_idx[p_idx]) >= 2 and not _is_cterm_amide_n(p_idx):
                n_nh = len(bonded_h_by_idx[p_idx])
                q[i] = (1.0000 / n_nh) if rn == 'PRO' else (1.1562 / n_nh)
                continue

        if rn in ('HIS', 'HID', 'HIE', 'HIP'):
            is_hip = (rn == 'HIP') or (res_his_nd1_h.get(rkey, False) and res_his_ne2_h.get(rkey, False))
            if an in _BACKBONE_Q:
                q[i] = _BACKBONE_Q[an]
            elif an == 'CG':
                q[i] = 0.1600 if is_hip else 0.0442
            elif an == 'CD2':
                q[i] = 0.1400 if is_hip else 0.0792
            elif an == 'CE1':
                q[i] = 0.2400 if is_hip else 0.1557
            elif an in ('ND1', 'NE2'):
                if is_hip:
                    q[i] = -0.3400
                else:
                    q[i] = -0.3811 if len(bonded_h_by_idx[i]) > 0 else -0.3629
            elif an in ('HD1', 'HE2'):
                q[i] = 0.5200 if is_hip else 0.3649
            elif el == 'C':
                q[i] = -0.05 * len(bonded_h_by_idx[i])
            elif el in ('H', 'D'):
                q[i] = 0.05
            continue

        if rn == 'CYS' and an in ('CB', 'SG') and (
            (an == 'SG' and len(bonded_h_by_idx[i]) == 0)
            or (an == 'CB' and any(
                atom_list[j][2].strip().upper() == 'SG' and len(bonded_h_by_idx[j]) == 0
                for j in bonded_hv_by_idx[i]
            ))
        ):
            q[i] = _SIDECHAIN_Q['CYX'][an]
            continue

        if rn in _SIDECHAIN_Q and an in _SIDECHAIN_Q[rn]:
            q[i] = _SIDECHAIN_Q[rn][an]
        elif an in _BACKBONE_Q:
            q[i] = _BACKBONE_Q[an]
        elif el == 'O':
            q[i] = -0.55 if len(bonded_h_by_idx[i]) == 0 else -0.62
        elif el == 'N':
            q[i] = -0.45 if len(bonded_h_by_idx[i]) > 0 else -0.52
        elif el == 'P':
            q[i] = 1.16
        elif el == 'C':
            # Balance attached nonpolar C-H (+0.05 each) so CH / CH2 / CH3 groups are strictly neutral
            q[i] = -0.05 * len(bonded_h_by_idx[i])
        elif el == 'H' and bonded_hv_by_idx[i]:
            pel = atom_list[bonded_hv_by_idx[i][0]][3].strip().upper()
            q[i] = 0.33 if pel in ('N', 'O') else 0.05
    return q


def _build_bonds_and_lone_pairs(ordered_atoms, xyz_real, typ_real, need_lp: bool, need_q: bool):
    """Build covalent neighbor lists on `ordered_atoms`, optional lone-pair virtual sites (10..12), and AMBER charges."""
    n_real = len(xyz_real)
    if n_real == 0:
        return xyz_real, typ_real, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)

    elems = ['H' if a[3].strip().upper() == 'D' else a[3].strip().upper() for a in ordered_atoms]
    is_h = np.array([el == 'H' for el in elems], dtype=bool)

    tree = cKDTree(xyz_real)
    nb_all = tree.query_ball_point(xyz_real, 1.95)
    bonded_h = [[] for _ in range(n_real)]
    bonded_hv = [[] for _ in range(n_real)]
    for i, nbrs in enumerate(nb_all):
        for j in nbrs:
            if j == i:
                continue
            d = float(np.linalg.norm(xyz_real[i] - xyz_real[j]))
            if is_h[i] and (not is_h[j]) and d <= 1.30:
                bonded_hv[i].append((d, j))
            elif (not is_h[i]) and is_h[j] and d <= 1.30:
                bonded_h[i].append((d, j))
            elif (not is_h[i]) and (not is_h[j]) and d <= 1.92:
                bonded_hv[i].append((d, j))
    bonded_h_idx = [[j for _, j in sorted(x)] for x in bonded_h]
    bonded_hv_idx = [[j for _, j in sorted(x)] for x in bonded_hv]

    q_real = assign_atom_partial_charges(ordered_atoms, bonded_h_idx, bonded_hv_idx) if need_q else None

    if not need_lp:
        q_out = q_real if need_q else np.zeros(0, dtype=np.float64)
        return xyz_real, typ_real, q_out, np.zeros(0, dtype=np.int32)

    lp_xyz = []
    lp_typ = []
    lp_parent = []
    c60, s60 = 0.5, 0.5 * math.sqrt(3.0)
    c_tet, s_tet = 1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0)

    for i in range(n_real):
        t = int(typ_real[i])
        el = elems[i]
        xi = xyz_real[i]

        if t in (0, 1) and el == 'O' and bonded_hv_idx[i]:
            c_idx = bonded_hv_idx[i][0]
            cel = elems[c_idx]
            u = _unit_vec(xi - xyz_real[c_idx])
            if u is None:
                continue
            lp_class = 10 if t == 0 else 11
            c_nbrs = [k for k in (bonded_hv_idx[c_idx] + bonded_h_idx[c_idx]) if k != i]
            if cel == 'C' and len(c_nbrs) >= 2:
                p_vec = xyz_real[c_nbrs[0]] - xyz_real[c_nbrs[1]]
                v = _unit_vec(p_vec - float(np.dot(p_vec, u)) * u)
                if v is not None:
                    lp_xyz.append(xi + D_LP * (c60 * u + s60 * v))
                    lp_typ.append(lp_class)
                    lp_parent.append(i)
                    lp_xyz.append(xi + D_LP * (c60 * u - s60 * v))
                    lp_typ.append(lp_class)
                    lp_parent.append(i)
                    continue
            lp_xyz.append(xi + D_LP * u)
            lp_typ.append(lp_class)
            lp_parent.append(i)

        elif t == 2 and el == 'O':
            nbrs = bonded_hv_idx[i] + bonded_h_idx[i]
            if len(nbrs) >= 2:
                a_u = _unit_vec(xyz_real[nbrs[0]] - xi)
                b_u = _unit_vec(xyz_real[nbrs[1]] - xi)
                if a_u is not None and b_u is not None:
                    u = _unit_vec(-(a_u + b_u))
                    w = _unit_vec(np.cross(a_u, b_u))
                    if u is not None and w is not None:
                        lp_xyz.append(xi + D_LP * (c_tet * u + s_tet * w))
                        lp_typ.append(12)
                        lp_parent.append(i)
                        lp_xyz.append(xi + D_LP * (c_tet * u - s_tet * w))
                        lp_typ.append(12)
                        lp_parent.append(i)
            elif len(nbrs) == 1:
                c_idx = nbrs[0]
                a_u = _unit_vec(xyz_real[c_idx] - xi)
                gp_nbrs = [k for k in bonded_hv_idx[c_idx] if k != i]
                if a_u is not None and gp_nbrs:
                    gp_vec = xyz_real[gp_nbrs[0]] - xyz_real[c_idx]
                    p_u = _unit_vec(gp_vec - float(np.dot(gp_vec, a_u)) * a_u)
                    if p_u is not None:
                        b_u = (-1.0 / 3.0) * a_u + (2.0 * math.sqrt(2.0) / 3.0) * p_u
                        u = _unit_vec(-(a_u + b_u))
                        w = _unit_vec(np.cross(a_u, b_u))
                        if u is not None and w is not None:
                            lp_xyz.append(xi + D_LP * (c_tet * u + s_tet * w))
                            lp_typ.append(12)
                            lp_parent.append(i)
                            lp_xyz.append(xi + D_LP * (c_tet * u - s_tet * w))
                            lp_typ.append(12)
                            lp_parent.append(i)

        elif t == 2 and el == 'N' and len(bonded_h_idx[i]) == 0 and len(bonded_hv_idx[i]) >= 2:
            c1, c2 = bonded_hv_idx[i][0], bonded_hv_idx[i][1]
            u1 = _unit_vec(xi - xyz_real[c1])
            u2 = _unit_vec(xi - xyz_real[c2])
            if u1 is not None and u2 is not None:
                u = _unit_vec(u1 + u2)
                if u is not None:
                    lp_xyz.append(xi + D_LP * u)
                    lp_typ.append(10)
                    lp_parent.append(i)

    if lp_xyz:
        xyz_ext = np.vstack([xyz_real, np.asarray(lp_xyz, dtype=np.float64)])
        typ_ext = np.concatenate([typ_real, np.asarray(lp_typ, dtype=np.int32)])
        q_ext = np.concatenate([q_real, np.zeros(len(lp_xyz), dtype=np.float64)]) if need_q else np.zeros(0)
        parent_arr = np.asarray(lp_parent, dtype=np.int32)
    else:
        xyz_ext = xyz_real
        typ_ext = typ_real
        q_ext = q_real if need_q else np.zeros(0)
        parent_arr = np.zeros(0, dtype=np.int32)
    return xyz_ext, typ_ext, q_ext, parent_arr


def classify_conformer_atoms(atoms_list, two_type_heavy_only=False, use_lp=False, return_charges=False, return_lp_parents=False):
    """Classify [(res_seq, res_name, atom_name, elem, xyz[, ...]), ...] into ATOM_TYPES (+ optional LP_TYPES 10..12)."""
    if two_type_heavy_only:
        xyz, typ = [], []
        for rec in atoms_list:
            el_u = rec[3].strip().upper()
            if el_u in ('H', 'D'):
                continue
            xyz.append(rec[4])
            is_pol = (el_u in ('N', 'O') or el_u in _COMPACT_IONS or el_u in _LARGE_POLAR_IONS)
            typ.append(0 if is_pol else 1)
        xyz_a = np.array(xyz, dtype=np.float64).reshape(-1, 3)
        typ_a = np.array(typ, dtype=np.int32)
        q_a = np.zeros(len(typ_a), dtype=np.float64)
        p_a = np.zeros(0, dtype=np.int32)
        if return_charges and return_lp_parents:
            return xyz_a, typ_a, q_a, p_a
        if return_charges:
            return xyz_a, typ_a, q_a
        if return_lp_parents:
            return xyz_a, typ_a, p_a
        return xyz_a, typ_a

    heavy_idx = [i for i, a in enumerate(atoms_list) if a[3].strip().upper() not in ('H', 'D')]
    hyd_idx = [i for i, a in enumerate(atoms_list) if a[3].strip().upper() in ('H', 'D')]
    heavy_elems = [atoms_list[i][3].strip().upper() for i in heavy_idx]
    h_xyz = np.array([atoms_list[i][4] for i in heavy_idx], dtype=np.float64).reshape(-1, 3)
    tree_h = cKDTree(h_xyz) if len(h_xyz) else None

    parent_of_hyd = {}
    nh_on_heavy = np.zeros(len(heavy_idx), dtype=np.int32)
    if hyd_idx and tree_h is not None:
        hy_xyz = np.array([atoms_list[i][4] for i in hyd_idx], dtype=np.float64).reshape(-1, 3)
        d, pi = tree_h.query(hy_xyz)
        for k, idx_a in enumerate(hyd_idx):
            if d[k] < 1.30:
                parent_of_hyd[idx_a] = pi[k]
                nh_on_heavy[pi[k]] += 1

    his_nd1 = []
    his_ne2 = []
    his_ring_has_h = set()
    for hi_local, idx_a in enumerate(heavy_idx):
        rec = atoms_list[idx_a]
        rseq, rname, aname, _, pos = rec[:5]
        ch_id, ic_id = _rec_chain_icode(rec)
        rn_c = _canon_aa_resname(rname)
        an_u = aname.strip().upper()
        if rn_c in ('HIS', 'HID', 'HIE', 'HIP') and nh_on_heavy[hi_local] >= 1:
            if an_u == 'ND1':
                his_nd1.append((hi_local, (ch_id, rseq, ic_id), pos))
                his_ring_has_h.add((ch_id, rseq, ic_id))
            elif an_u == 'NE2':
                his_ne2.append((hi_local, (ch_id, rseq, ic_id), pos))
                his_ring_has_h.add((ch_id, rseq, ic_id))
    hip_heavy_locals = set()
    for hi1, rkey1, p1 in his_nd1:
        for hi2, rkey2, p2 in his_ne2:
            if rkey1 == rkey2:
                dx = p1[0] - p2[0]
                dy = p1[1] - p2[1]
                dz = p1[2] - p2[2]
                if dx * dx + dy * dy + dz * dz < 2.65 * 2.65:
                    hip_heavy_locals.add(hi1)
                    hip_heavy_locals.add(hi2)

    _all_metal_ions = _COMPACT_IONS | _LARGE_POLAR_IONS
    heavy_is_cationic = np.zeros(len(heavy_idx), dtype=bool)
    xyz_out, typ_out = [], []

    for hi_local, idx_a in enumerate(heavy_idx):
        rec = atoms_list[idx_a]
        rseq, rname_raw, aname_raw, el_raw, pos = rec[:5]
        ch_id, ic_id = _rec_chain_icode(rec)
        rn_raw = rname_raw.strip().upper()
        rname = _canon_aa_resname(rn_raw)
        aname = aname_raw.strip().upper()
        el = el_raw.strip().upper()
        nh = nh_on_heavy[hi_local]

        if el == 'N':
            is_cterm_amide_n = (rn_raw in _CTERM_AMIDE_CAPS) or (aname == 'NXT')
            if not is_cterm_amide_n and aname == 'N' and nh >= 2 and tree_h is not None:
                cov_nb = [
                    atoms_list[heavy_idx[j]][2].strip().upper()
                    for j in tree_h.query_ball_point(h_xyz[hi_local], 1.68)
                    if j != hi_local
                ]
                if 'C' in cov_nb and 'CA' not in cov_nb:
                    is_cterm_amide_n = True
            if ((aname == 'N' and nh >= 2 and not is_cterm_amide_n)
                    or (rname == 'LYS' and aname == 'NZ' and not (rn_raw == 'LYN' and 0 < nh <= 2))
                    or (rname == 'ARG' and aname in ('NE', 'NH1', 'NH2'))
                    or (hi_local in hip_heavy_locals)
                    or ((ch_id, rseq, ic_id) not in his_ring_has_h and rname == 'HIP' and aname in ('ND1', 'NE2'))):
                heavy_is_cationic[hi_local] = True

        if el == 'O':
            is_amide_oxt = False
            if aname == 'OXT' and tree_h is not None and nh == 0:
                c_nbrs = [
                    j for j in tree_h.query_ball_point(h_xyz[hi_local], 1.65)
                    if j != hi_local and heavy_elems[j] == 'C'
                ]
                if c_nbrs:
                    c_j = c_nbrs[0]
                    is_amide_oxt = any(
                        k != c_j and heavy_elems[k] == 'N'
                        for k in tree_h.query_ball_point(h_xyz[c_j], 1.68)
                    )
            if ((aname == 'OXT' and not is_amide_oxt and nh == 0)
                    or aname in ('OP1', 'OP2', 'OP3', 'O1P', 'O2P', 'O3P')
                    or (rname == 'ASP' and aname in ('OD1', 'OD2') and nh == 0)
                    or (rname == 'GLU' and aname in ('OE1', 'OE2') and nh == 0)
                    or (rn_raw in ('SO4', 'PO4') and aname.startswith('O'))):
                t = 1
            elif (nh >= 1
                  or (rname == 'SER' and aname == 'OG')
                  or (rname == 'THR' and aname == 'OG1')
                  or (rname == 'TYR' and aname == 'OH')):
                t = 2
            else:
                # Ether / glycosidic / ribose O4' / phosphodiester O3',O5' (2 covalent non-metal heavy bonds) -> sp3 O_hyd (2)
                nbrs = tree_h.query_ball_point(h_xyz[hi_local], 1.82) if tree_h is not None else ()
                n_cov = sum(1 for j in nbrs if j != hi_local and heavy_elems[j] in ('C', 'P', 'S', 'SI', 'B', 'AS', 'SE'))
                t = 2 if n_cov >= 2 else 0
        elif el == 'N':
            if rname in ('HIS', 'HID', 'HIE', 'HIP') and aname in ('ND1', 'NE2'):
                if (ch_id, rseq, ic_id) in his_ring_has_h:
                    t = 2 if nh == 0 else 3
                else:
                    # 0 ring N-H present on this HIS (e.g. heavy-only PDB or partial-H PDB with complete_h=False):
                    # never default both nitrogens to anionic imidazolate HIS- unless coordinated to a metal ion!
                    coord_metal = (
                        tree_h is not None
                        and any(
                            j != hi_local and heavy_elems[j] in _all_metal_ions
                            for j in tree_h.query_ball_point(h_xyz[hi_local], 2.45)
                        )
                    )
                    if coord_metal and rname != 'HIP':
                        t = 2
                    else:
                        t = 2 if (rname in ('HIS', 'HID') and aname == 'NE2') or (rname == 'HIE' and aname == 'ND1') else 3
            else:
                t = 3
        elif el in ('S', 'SE'):
            t = 9
        elif el in _COMPACT_IONS:
            t = 1
        elif el in _LARGE_POLAR_IONS:
            t = 3
        elif el in ('P', 'AS'):
            t = 6
        else:
            t = 6 if (aname == 'C' or (rname, aname) in SP2_CARBONS) else 7
        xyz_out.append(pos)
        typ_out.append(t)

    for idx_a in hyd_idx:
        pos = atoms_list[idx_a][4]
        p_loc = parent_of_hyd.get(idx_a, None)
        if p_loc is not None:
            p_el = heavy_elems[p_loc]
            if p_el in ('N', 'O'):
                t = 5 if heavy_is_cationic[p_loc] else 4
            else:
                t = 8
        else:
            t = 8
        xyz_out.append(pos)
        typ_out.append(t)

    xyz_real = np.array(xyz_out, dtype=np.float64).reshape(-1, 3)
    typ_real = np.array(typ_out, dtype=np.int32)

    if not use_lp and not return_charges and not return_lp_parents:
        return xyz_real, typ_real

    ordered_atoms = [atoms_list[i] for i in (heavy_idx + hyd_idx)]
    xyz_ext, typ_ext, q_ext, lp_parents = _build_bonds_and_lone_pairs(
        ordered_atoms, xyz_real, typ_real, need_lp=bool(use_lp), need_q=bool(return_charges)
    )
    if return_charges and return_lp_parents:
        return xyz_ext, typ_ext, q_ext, lp_parents
    if return_charges:
        return xyz_ext, typ_ext, q_ext
    if return_lp_parents:
        return xyz_ext, typ_ext, lp_parents
    return xyz_ext, typ_ext


def _validate_ensemble_mode(mode: str) -> str:
    m = str(mode).strip()
    if m in ('auto', 'letters', 'quantiles', 'reconnect', 'geometry'):
        return m
    for pfx in ('reconnect_flex', 'geometry_flex'):
        if m.startswith(pfx) and (m[len(pfx):] == '' or m[len(pfx):].isdigit()):
            return m
    raise ValueError(
        f"Unknown ensemble mode {mode!r}; choose 'auto', 'letters', 'reconnect', or 'quantiles'."
    )


def _is_untangled_letters_ensemble(st, all_alts, has_partial_blank_hv, has_sub_unit_alt,
                                   split_res_sets, q_first_vals, nconf) -> bool:
    """Return True when `mode='auto'` can safely take altloc letters directly without `reconnect`.

    Covers:
      1. Classic uniform 2-state ('A'/'B') splits where every split residue shares the same letters & occupancy ratio.
      2. Already-untangled whole-molecule N-letter ensembles (e.g. `refine32` / `pseudo32` with `A-Z, a-f`, `len == nconf`)
         where every non-water residue carries the full letter set at uniform per-letter occupancies and all consecutive
         intra-letter peptide `C(i, L)-N(i+1, L)` bonds are closed (`<= 1.65 A`, rejecting shuffled/tangled models).
    """
    if (
        not all_alts
        or has_partial_blank_hv
        or has_sub_unit_alt
        or not split_res_sets
        or not all(s == all_alts for s in split_res_sets)
        or (len(q_first_vals) > 1 and (max(q_first_vals) - min(q_first_vals)) > 0.08)
    ):
        return False
    if all_alts.issubset({'A', 'B'}):
        return True
    if len(all_alts) != int(nconf):
        return False

    occ_by_L = {L: [] for L in all_alts}
    for ch in st[0]:
        prev_seq = None
        prev_c = {}
        for r in ch:
            if r.name in ('HOH', 'WAT', 'DOD'):
                continue
            r_hv_occ = {}
            cur_n = {}
            cur_c = {}
            for a in r:
                if a.occ <= 0 or a.element.name in ('H', 'D'):
                    continue
                alt_s = a.altloc.strip() if a.altloc != '\0' else ''
                if not alt_s:
                    return False
                r_hv_occ.setdefault(alt_s, []).append(float(a.occ))
                anm = a.name.strip()
                if anm == 'N':
                    cur_n[alt_s] = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                elif anm == 'C':
                    cur_c[alt_s] = (float(a.pos.x), float(a.pos.y), float(a.pos.z))
            if set(r_hv_occ.keys()) != all_alts:
                return False
            tot_q = sum(float(np.mean(v)) for v in r_hv_occ.values())
            if tot_q <= 1e-6:
                return False
            for L, vals in r_hv_occ.items():
                occ_by_L[L].append(float(np.mean(vals)) / tot_q)

            seq_num = int(r.seqid.num)
            icode = r.seqid.icode if r.seqid.icode != '\0' else ' '
            if prev_seq is not None and seq_num == prev_seq + 1 and icode == ' ' and prev_c and cur_n:
                for L in all_alts:
                    p_c = prev_c.get(L)
                    p_n = cur_n.get(L)
                    if p_c is not None and p_n is not None:
                        d2 = (p_c[0] - p_n[0]) ** 2 + (p_c[1] - p_n[1]) ** 2 + (p_c[2] - p_n[2]) ** 2
                        if d2 > 1.65 ** 2:
                            return False
            prev_seq = seq_num if icode == ' ' else None
            prev_c = cur_c

    for vals in occ_by_L.values():
        if len(vals) > 1 and (max(vals) - min(vals)) > 0.08:
            return False
    return True


def load_ensemble(path_or_dir, nconf=32, two_type_heavy_only=False, mode='auto',
                  return_weights=False, use_lp=False, return_charges=False, complete_h=True):
    """Load either a directory of member PDBs (m*.pdb) or a multi-altloc PDB/mmCIF."""
    from .hydrogens import complete_conformer_hydrogens
    from .reconnect import reconnect_pdb_to_conformers
    mode = _validate_ensemble_mode(mode)
    use_lp_eff = bool(use_lp) and (not two_type_heavy_only)

    def _finish(raw_atom_lists, wts):
        members = []
        charges = [] if return_charges else None
        for al in raw_atom_lists:
            if complete_h and not two_type_heavy_only:
                al = complete_conformer_hydrogens(al)
            if return_charges:
                x, t, q = classify_conformer_atoms(
                    al, two_type_heavy_only=two_type_heavy_only, use_lp=use_lp_eff, return_charges=True
                )
                members.append((x, t))
                charges.append(q)
            else:
                members.append(
                    classify_conformer_atoms(al, two_type_heavy_only=two_type_heavy_only, use_lp=use_lp_eff)
                )
        if return_charges and return_weights:
            return members, wts, charges
        if return_charges:
            return members, charges
        if return_weights:
            return members, wts
        return members

    if os.path.isdir(path_or_dir):
        files = sorted(glob.glob(os.path.join(path_or_dir, 'm*.pdb')))
        if not files:
            files = sorted(glob.glob(os.path.join(path_or_dir, '*.pdb')))
        if not files:
            raise ValueError(f"No .pdb files found in ensemble directory {path_or_dir!r}")
        raw_lists = []
        for f in files:
            st = gemmi.read_structure(f)
            al = []
            for ch_idx, ch in enumerate(st[0]):
                for r in ch:
                    if r.name in ('HOH', 'WAT', 'DOD'):
                        continue
                    ch_tag, ic_tag = _gemmi_chain_icode(ch_idx, ch, r)
                    for a in r:
                        if a.occ <= 0:
                            continue
                        al.append((r.seqid.num, r.name, a.name, a.element.name, a.pos.tolist(), ch_tag, ic_tag))
            raw_lists.append(al)
        wts = np.full(len(raw_lists), 1.0 / max(len(raw_lists), 1), dtype=np.float64)
        return _finish(raw_lists, wts)

    st = gemmi.read_structure(path_or_dir)
    all_alts = set()
    any_h_split_on_blank_hv = False
    has_partial_blank_hv = False
    has_sub_unit_alt = False
    n_pos_hv = 0
    split_res_sets = []
    split_q_first = []
    for ch in st[0]:
        for r in ch:
            if r.name in ('HOH', 'WAT', 'DOD'):
                continue
            r_blank_hv = False
            r_alt_hv = False
            r_alt_h_letters = set()
            r_hv_by_alt = {}
            for a in r:
                is_h = a.element.name in ('H', 'D')
                alt_s = a.altloc.strip() if a.altloc != '\0' else ''
                if not is_h and a.occ > 0:
                    n_pos_hv += 1
                    if alt_s:
                        all_alts.add(alt_s)
                        r_alt_hv = True
                        r_hv_by_alt.setdefault(alt_s, []).append(float(a.occ))
                    else:
                        r_blank_hv = True
                        if float(a.occ) < 0.95:
                            has_partial_blank_hv = True
                elif is_h and a.occ > 0 and alt_s:
                    r_alt_h_letters.add(alt_s)
                elif not is_h and alt_s:
                    r_alt_hv = True
            if r_hv_by_alt:
                split_res_sets.append(set(r_hv_by_alt.keys()))
                l0 = sorted(r_hv_by_alt.keys())[0]
                tot_q = sum(float(np.mean(v)) for v in r_hv_by_alt.values())
                if tot_q > 1e-6:
                    split_q_first.append((l0, float(np.mean(r_hv_by_alt[l0])) / tot_q))
                    if tot_q < 0.95:
                        has_sub_unit_alt = True
            if r_blank_hv and not r_alt_hv and r_alt_h_letters:
                any_h_split_on_blank_hv = True
                all_alts.update(r_alt_h_letters)

    if n_pos_hv == 0:
        raise ValueError(f"{path_or_dir}: no non-water heavy atoms with occupancy > 0 found")

    if (nconf <= 1 and not all_alts and not any_h_split_on_blank_hv) or (
        not all_alts and not any_h_split_on_blank_hv and not has_partial_blank_hv
    ):
        al = []
        for ch_idx, ch in enumerate(st[0]):
            for r in ch:
                if r.name in ('HOH', 'WAT', 'DOD'):
                    continue
                ch_tag, ic_tag = _gemmi_chain_icode(ch_idx, ch, r)
                for a in r:
                    if a.occ > 0:
                        al.append((r.seqid.num, r.name, a.name, a.element.name, a.pos.tolist(), ch_tag, ic_tag))
        return _finish([al], np.array([1.0], dtype=np.float64))

    first_alt = sorted(all_alts)[0] if all_alts else ''
    q_first_vals = [qf for (l0, qf) in split_q_first if l0 == first_alt]
    letters_auto_safe = _is_untangled_letters_ensemble(
        st, all_alts, has_partial_blank_hv, has_sub_unit_alt, split_res_sets, q_first_vals, nconf
    )
    use_letters = (mode == 'letters') or (mode == 'auto' and letters_auto_safe)
    if use_letters and all_alts:
        letters = sorted(all_alts)
        mem_lists = {L: [] for L in letters}
        vac_list = []
        occ_lists = {L: [] for L in letters}
        res_tot_occs = []
        for ch_idx, ch in enumerate(st[0]):
            for r in ch:
                if r.name in ('HOH', 'WAT', 'DOD'):
                    continue
                ch_tag, ic_tag = _gemmi_chain_icode(ch_idx, ch, r)
                blank_atoms = []
                blank_full = []
                blank_hv = False
                any_alt_hv = False
                by_alt_raw = {}
                for a in r:
                    rec = (r.seqid.num, r.name, a.name, a.element.name, a.pos.tolist(), ch_tag, ic_tag)
                    alt_s = a.altloc.strip() if a.altloc != '\0' else ''
                    is_h = a.element.name in ('H', 'D')
                    if not alt_s:
                        if a.occ > 0:
                            blank_atoms.append(rec)
                            if float(a.occ) >= 0.95 or is_h:
                                blank_full.append(rec)
                            if not is_h:
                                blank_hv = True
                    else:
                        if not is_h:
                            any_alt_hv = True
                        by_alt_raw.setdefault(alt_s, []).append((rec, a.occ, a.element.name))
                vac_list.extend(blank_full if nconf > 1 else blank_atoms)
                r_tot = 0.0
                r_has_alt = False
                for L in letters:
                    mem_lists[L].extend(blank_atoms)
                    if L in by_alt_raw:
                        hv_occs = [occ for (_, occ, el) in by_alt_raw[L] if el not in ('H', 'D') and occ > 0]
                        if hv_occs:
                            mem_lists[L].extend([rec for (rec, occ, el) in by_alt_raw[L] if occ > 0 or el in ('H', 'D')])
                            occ_lists[L].extend(hv_occs)
                            r_tot += float(np.mean(hv_occs))
                            r_has_alt = True
                        elif blank_hv and not any_alt_hv:
                            h_occs = [occ for (_, occ, _) in by_alt_raw[L] if occ > 0]
                            if h_occs:
                                mem_lists[L].extend([rec for (rec, occ, _) in by_alt_raw[L] if occ > 0])
                                occ_lists[L].extend(h_occs)
                if r_has_alt:
                    res_tot_occs.append(r_tot)
        wts = np.array([np.mean(occ_lists[L]) if occ_lists[L] else 1.0 for L in letters], dtype=np.float64)
        mean_tot = float(np.mean(res_tot_occs)) if res_tot_occs else float(wts.sum())
        if nconf > 1 and 0.0 < mean_tot < 0.95 and float(wts.sum()) < 0.95:
            w_vac = 1.0 - float(wts.sum())
            return _finish([mem_lists[L] for L in letters] + [vac_list], np.append(wts, w_vac))
        wts = wts / wts.sum()
        return _finish([mem_lists[L] for L in letters], wts)

    if mode == 'auto' or mode.startswith(('reconnect', 'geometry')):
        occ_flex = 0
        for pfx in ('reconnect_flex', 'geometry_flex'):
            if mode.startswith(pfx):
                occ_flex = int(mode[len(pfx):] or '0')
        _, confs, _ = reconnect_pdb_to_conformers(
            path_or_dir, nconf=nconf, occ_flex=occ_flex, quotas='hamilton', rebuild_h=True, add_missing_h=True
        )
        raw_lists = [
            [(a['seqnum'], a['resname'], a['name'], a['elem'], list(a['pos']),
              str(a.get('chain', '')).strip(), str(a.get('icode', '')).strip()) for a in c]
            for c in confs
        ]
        wts = np.full(len(raw_lists), 1.0 / len(raw_lists), dtype=np.float64)
        return _finish(raw_lists, wts)

    quantiles = (np.arange(nconf, dtype=np.float64) + 0.5) / nconf
    members_raw = [[] for _ in range(nconf)]
    for ch_idx, ch in enumerate(st[0]):
        for r in ch:
            if r.name in ('HOH', 'WAT', 'DOD'):
                continue
            ch_tag, ic_tag = _gemmi_chain_icode(ch_idx, ch, r)
            blank_hv_pts = [
                (a.pos.tolist(), min(float(a.occ), 1.0))
                for a in r
                if (a.altloc == '\0' or not a.altloc.strip()) and a.element.name not in ('H', 'D') and a.occ > 0
            ]
            blank_atoms_eff = []
            blank_hv = bool(blank_hv_pts)
            any_alt_hv = False
            by_alt_raw = {}
            for a in r:
                rec7 = (r.seqid.num, r.name, a.name, a.element.name, a.pos.tolist(), ch_tag, ic_tag)
                if a.altloc == '\0' or not a.altloc.strip():
                    if a.occ > 0:
                        if a.element.name not in ('H', 'D'):
                            eff = min(float(a.occ), 1.0)
                        else:
                            p_occ = 1.0
                            ap = a.pos.tolist()
                            best_d2 = 99.0
                            for hp, ho in blank_hv_pts:
                                d2 = (ap[0] - hp[0]) ** 2 + (ap[1] - hp[1]) ** 2 + (ap[2] - hp[2]) ** 2
                                if d2 < best_d2:
                                    best_d2 = d2
                                    if d2 <= 1.35 ** 2:
                                        p_occ = ho
                            eff = min(float(a.occ), p_occ, 1.0)
                        blank_atoms_eff.append((rec7, eff))
                else:
                    if a.element.name not in ('H', 'D') and a.occ > 0:
                        any_alt_hv = True
                    by_alt_raw.setdefault(a.altloc.strip(), []).append((rec7, a.occ))
            by_alt = {}
            hv_weights = {}
            for L, recs in by_alt_raw.items():
                hv_occs = [occ for (r7, occ) in recs if r7[3] not in ('H', 'D') and occ > 0]
                if hv_occs:
                    by_alt[L] = [r7 for (r7, occ) in recs if occ > 0 or r7[3] in ('H', 'D')]
                    hv_weights[L] = float(np.mean(hv_occs))
                elif blank_hv and not any_alt_hv:
                    h_occs = [occ for (_, occ) in recs if occ > 0]
                    if h_occs:
                        by_alt[L] = [r7 for (r7, occ) in recs if occ > 0]
                        hv_weights[L] = float(np.mean(h_occs))
            if not by_alt:
                for m, q in enumerate(quantiles):
                    if nconf > 1:
                        members_raw[m].extend([r7 for (r7, eff) in blank_atoms_eff if eff >= 0.95 or eff > q])
                    else:
                        members_raw[m].extend([r7 for (r7, _) in blank_atoms_eff])
                continue
            letters = sorted(by_alt.keys())
            weights = np.array([hv_weights[L] for L in letters], dtype=np.float64)
            tot_w = float(weights.sum())
            has_vac = bool(nconf > 1 and any_alt_hv and 0.0 < tot_w < 0.95)
            if not has_vac:
                weights = weights / tot_w
            cum = np.cumsum(weights)
            for m, q in enumerate(quantiles):
                if nconf > 1:
                    members_raw[m].extend([r7 for (r7, eff) in blank_atoms_eff if eff >= 0.95 or eff > q])
                else:
                    members_raw[m].extend([r7 for (r7, _) in blank_atoms_eff])
                idx_s = int(np.searchsorted(cum, q, side='right'))
                if idx_s < len(letters):
                    members_raw[m].extend(by_alt[letters[idx_s]])
                elif not has_vac:
                    members_raw[m].extend(by_alt[letters[-1]])
    wts = np.full(nconf, 1.0 / nconf, dtype=np.float64)
    return _finish(members_raw, wts)


def _bspline_weights(d, r_min, dr, n_knots):
    """Cardinal cubic B-spline basis weights for distances d on knots r_min + k*dr (k=0..n_knots-1), pinned 0 at n_knots."""
    s = np.clip((d - r_min) / dr, 0.0, float(n_knots))
    i = np.minimum(np.floor(s).astype(np.int32), n_knots - 1)
    f = s - i
    omf = 1.0 - f
    b0 = (omf ** 3) * (1.0 / 6.0)
    b1 = (3.0 * f ** 3 - 6.0 * f ** 2 + 4.0) * (1.0 / 6.0)
    b2 = (-3.0 * f ** 3 + 3.0 * f ** 2 + 3.0 * f + 1.0) * (1.0 / 6.0)
    b3 = (f ** 3) * (1.0 / 6.0)
    k0 = np.maximum(i - 1, 0)
    k1 = i
    k2 = i + 1
    k3 = i + 2
    return (k0, b0), (k1, b1), (k2, b2), (k3, b3)


def _compute_epol_additive_terms(grid: ASUGrid, tree_grid: cKDTree, xyz_real, typ_real, q_real):
    """Evaluate additive electric-field vector `(ex, ey, ez)`, `e_self_sq`, and `log_sgate` on ASU for a real-atom subset."""
    n_asu = grid.n_asu
    ex = np.zeros(n_asu, dtype=np.float64)
    ey = np.zeros(n_asu, dtype=np.float64)
    ez = np.zeros(n_asu, dtype=np.float64)
    e_self = np.zeros(n_asu, dtype=np.float64)
    lgate = np.zeros(n_asu, dtype=np.float64)
    if len(xyz_real) == 0:
        return ex, ey, ez, e_self, lgate

    SE, Sei = grid.sym_expand(xyz_real, cutoff_A=E_CUT, dedup_self=True)
    if len(SE) == 0:
        return ex, ey, ez, e_self, lgate
    St_e = typ_real[Sei]
    Sq_e = q_real[Sei]
    bk = get_backend()
    if bk != 'python':
        return accel_eval_epol_additive(grid, SE, St_e, Sq_e, bk)
    if tree_grid is None:
        tree_grid = cKDTree(grid.asu_xyz)
    nb_e = tree_grid.query_ball_point(SE, E_CUT)
    le = np.array([len(x) for x in nb_e], dtype=np.int32)
    if le.sum() == 0:
        return ex, ey, ez, e_self, lgate

    pts = grid.asu_xyz
    ae = np.repeat(np.arange(len(SE), dtype=np.int32), le)
    pe = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb_e if len(x)])
    rij = pts[pe] - SE[ae]
    d_e = np.maximum(np.linalg.norm(rij, axis=1), 1e-6)
    t_e = St_e[ae]
    q_e = Sq_e[ae]

    is_he = (t_e == 4) | (t_e == 5) | (t_e == 8)
    r_st = np.where(is_he, 1.35, 2.05)
    cl_e = d_e < (r_st + 0.75)
    if np.any(cl_e):
        lg = -np.logaddexp(0.0, -(d_e[cl_e] - r_st[cl_e]) / 0.14)
        lgate = np.bincount(pe[cl_e], weights=lg, minlength=n_asu)

    q_nz = np.abs(q_e) > 1e-4
    if np.any(q_nz):
        pe_q, d_q, rij_q, qq = pe[q_nz], d_e[q_nz], rij[q_nz], q_e[q_nz]
        u_th = d_q / A_THOLE
        f_thole = 1.0 - (1.0 + u_th + 0.5 * u_th * u_th) * np.exp(-u_th)
        eyuk = np.exp(-d_q / LAMBDA_DEBYE) * (1.0 / (d_q * d_q) + 1.0 / (LAMBDA_DEBYE * d_q))
        e_sc = (qq * f_thole * eyuk) / (E_UNIT * d_q)
        ex = np.bincount(pe_q, weights=e_sc * rij_q[:, 0], minlength=n_asu)
        ey = np.bincount(pe_q, weights=e_sc * rij_q[:, 1], minlength=n_asu)
        ez = np.bincount(pe_q, weights=e_sc * rij_q[:, 2], minlength=n_asu)
        e_self = np.bincount(pe_q, weights=(e_sc * d_q) ** 2, minlength=n_asu)

    return ex, ey, ez, e_self, lgate


def _epol_features_from_additive(ex, ey, ez, e_self, lgate):
    """Convert `(ex, ey, ez, e_self, lgate)` into `(N_asu, 3)` `[|E|, |E|^2, E_cross_coop]`."""
    s_gate = np.exp(lgate)
    g2 = s_gate * s_gate
    raw_sq = ex * ex + ey * ey + ez * ez
    etot_sq = g2 * raw_sq
    ecross = g2 * (raw_sq - e_self)
    f_mag = np.sqrt(etot_sq + 0.04) - 0.20
    f_sq = etot_sq / (1.0 + 0.08 * etot_sq)
    f_coop = np.tanh(0.25 * ecross)
    return np.column_stack([f_mag, f_sq, f_coop])


def _extract_member_bond_dirs(xyz, typ):
    """Return `(N, 3)` unit bond/lobe directions for polar donor H (`4,5`) and lone pairs (`10..12`)."""
    xyz_a = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    typ_a = np.asarray(typ, dtype=np.int32)
    n = len(typ_a)
    dirs = np.zeros((n, 3), dtype=np.float64)
    if n == 0:
        return dirs

    don_hv = np.nonzero((typ_a == 0) | (typ_a == 1) | (typ_a == 2) | (typ_a == 3))[0]
    pol_h = np.nonzero((typ_a == 4) | (typ_a == 5))[0]
    if len(don_hv) > 0 and len(pol_h) > 0:
        d_hv, idx_hv = cKDTree(xyz_a[don_hv]).query(xyz_a[pol_h])
        ok = d_hv <= 1.38
        if np.any(ok):
            vec = xyz_a[pol_h[ok]] - xyz_a[don_hv[idx_hv[ok]]]
            nrm = np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
            dirs[pol_h[ok]] = vec / nrm

    acc_hv = np.nonzero((typ_a == 0) | (typ_a == 1) | (typ_a == 2))[0]
    lp_idx = np.nonzero((typ_a == 10) | (typ_a == 11) | (typ_a == 12))[0]
    if len(acc_hv) > 0 and len(lp_idx) > 0:
        d_lp, idx_lp = cKDTree(xyz_a[acc_hv]).query(xyz_a[lp_idx])
        ok_lp = d_lp <= 0.85
        if np.any(ok_lp):
            vec_l = xyz_a[lp_idx[ok_lp]] - xyz_a[acc_hv[idx_lp[ok_lp]]]
            nrm_l = np.maximum(np.linalg.norm(vec_l, axis=1, keepdims=True), 1e-8)
            dirs[lp_idx[ok_lp]] = vec_l / nrm_l
    return dirs


def _zero_cage_pin_additive(n_asu: int):
    return tuple(np.zeros(n_asu, dtype=np.float64) for _ in range(18))


def _cos_taper(r, r0, r1):
    """Smooth C^1 cosine cutoff window: identically 1 for r <= r0 and 0 for r >= r1."""
    span = np.maximum(np.asarray(r1, dtype=np.float64) - np.asarray(r0, dtype=np.float64), 1e-12)
    t = np.clip((np.asarray(r, dtype=np.float64) - np.asarray(r0, dtype=np.float64)) / span, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(math.pi * t))


def _compute_cage_and_pin_additive(grid: ASUGrid, tree_grid: cKDTree, xyz_sub, typ_sub, dir_sub=None, two_type=False):
    """Evaluate 18 strictly additive, C^1-cutoff-tapered 3D groove-caging, directional H-bond, and pinning accumulators."""
    n_asu = grid.n_asu
    if len(xyz_sub) == 0:
        return _zero_cage_pin_additive(n_asu)
    if dir_sub is None:
        dir_sub = _extract_member_bond_dirs(xyz_sub, typ_sub)

    SX, Si, Sd = grid.sym_expand(xyz_sub, cutoff_A=CAGE_CUT, dedup_self=True, dirs=dir_sub)
    if len(SX) == 0:
        return _zero_cage_pin_additive(n_asu)
    St = typ_sub[Si]
    bk = get_backend()
    if bk != 'python':
        return accel_eval_cage_pin_additive(grid, SX, St, Sd, two_type, bk)
    if tree_grid is None:
        tree_grid = cKDTree(grid.asu_xyz)
    if two_type:
        r_cut_cp = np.full(len(St), CAGE_CUT, dtype=np.float64)
    else:
        r_cut_cp = np.where(
            (St == 4) | (St == 5), 2.86,
            np.where(St == 8, 2.08, np.where(St >= 10, 2.96, CAGE_CUT)),
        )
    w_kd = parse_omp_threads(default=4, cap=8)
    pts = grid.asu_xyz

    S0 = np.zeros(n_asu, dtype=np.float64)
    S1x = np.zeros(n_asu, dtype=np.float64)
    S1y = np.zeros(n_asu, dtype=np.float64)
    S1z = np.zeros(n_asu, dtype=np.float64)
    Mxx = np.zeros(n_asu, dtype=np.float64)
    Myy = np.zeros(n_asu, dtype=np.float64)
    Mzz = np.zeros(n_asu, dtype=np.float64)
    Mxy = np.zeros(n_asu, dtype=np.float64)
    Mxz = np.zeros(n_asu, dtype=np.float64)
    Myz = np.zeros(n_asu, dtype=np.float64)
    L_pol = np.zeros(n_asu, dtype=np.float64)
    L_pos = np.zeros(n_asu, dtype=np.float64)
    B_pos1 = np.zeros(n_asu, dtype=np.float64)
    B_pos2 = np.zeros(n_asu, dtype=np.float64)
    L_lp = np.zeros(n_asu, dtype=np.float64)
    lgate = np.zeros(n_asu, dtype=np.float64)
    tpin_hv = np.zeros(n_asu, dtype=np.float64)
    pnear_raw = np.zeros(n_asu, dtype=np.float64)

    chunk_sz = 256
    for c0 in range(0, len(SX), chunk_sz):
        c1 = min(c0 + chunk_sz, len(SX))
        SX_c = SX[c0:c1]
        St_c = St[c0:c1]
        Sd_c = Sd[c0:c1]
        nb = tree_grid.query_ball_point(SX_c, r_cut_cp[c0:c1], workers=w_kd)
        lc = np.array([len(x) for x in nb], dtype=np.int32)
        if lc.sum() == 0:
            continue

        ac = np.repeat(np.arange(len(SX_c), dtype=np.int32), lc)
        pc = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb if len(x)])
        rij = pts[pc] - SX_c[ac]
        d = np.maximum(np.linalg.norm(rij, axis=1), 1e-6)
        ti = St_c[ac]
        di = Sd_c[ac]

        real_m = np.ones_like(ti, dtype=bool) if two_type else (ti < 10)
        if np.any(real_m):
            pr, dr, tr, rij_r = pc[real_m], d[real_m], ti[real_m], rij[real_m]
            is_h = np.zeros_like(tr, dtype=bool) if two_type else ((tr == 4) | (tr == 5) | (tr == 8))
            r_st = np.where(is_h, 1.32, 2.05)
            cl = dr < (r_st + 0.75)
            if np.any(cl):
                tap_cl = _cos_taper(dr[cl], r_st[cl] + 0.35, r_st[cl] + 0.75)
                lg = -np.logaddexp(0.0, -(dr[cl] - r_st[cl]) / 0.14) * tap_cl
                lgate += np.bincount(pr[cl], weights=lg, minlength=n_asu)

            hv_m = (~is_h) & (dr < CAGE_CUT)
            if np.any(hv_m):
                ph, dh, th, rij_h = pr[hv_m], dr[hv_m], tr[hv_m], rij_r[hv_m]
                inv_dh = 1.0 / dh
                ux = rij_h[:, 0] * inv_dh
                uy = rij_h[:, 1] * inv_dh
                uz = rij_h[:, 2] * inv_dh
                tap_hv = _cos_taper(dh, 4.10, CAGE_CUT)
                w_wall = np.exp(-0.5 * ((dh - 3.35) / 0.75) ** 2) * expit((dh - 2.05) / 0.15) * tap_hv
                S0 += np.bincount(ph, weights=w_wall, minlength=n_asu)
                S1x += np.bincount(ph, weights=w_wall * ux, minlength=n_asu)
                S1y += np.bincount(ph, weights=w_wall * uy, minlength=n_asu)
                S1z += np.bincount(ph, weights=w_wall * uz, minlength=n_asu)
                Mxx += np.bincount(ph, weights=w_wall * ux * ux, minlength=n_asu)
                Myy += np.bincount(ph, weights=w_wall * uy * uy, minlength=n_asu)
                Mzz += np.bincount(ph, weights=w_wall * uz * uz, minlength=n_asu)
                Mxy += np.bincount(ph, weights=w_wall * ux * uy, minlength=n_asu)
                Mxz += np.bincount(ph, weights=w_wall * ux * uz, minlength=n_asu)
                Myz += np.bincount(ph, weights=w_wall * uy * uz, minlength=n_asu)
                pnear_raw += np.bincount(ph, weights=expit((4.40 - dh) / 0.45) * tap_hv, minlength=n_asu)

                pol_hv = ((th == 0) if two_type else ((th == 0) | (th == 1) | (th == 2) | (th == 3))) & (dh < 4.15)
                if np.any(pol_hv):
                    pp, dp = ph[pol_hv], dh[pol_hv]
                    w_tp = expit((3.25 - dp) / 0.20) * expit((dp - 2.25) / 0.15) * _cos_taper(dp, 3.65, 4.15)
                    tpin_hv += np.bincount(pp, weights=w_tp, minlength=n_asu)

        if not two_type:
            don_m = ((ti == 4) | (ti == 5)) & (d < 2.85)
            if np.any(don_m):
                pd, dd, td, rij_d, bd = pc[don_m], d[don_m], ti[don_m], rij[don_m], di[don_m]
                tap_d = _cos_taper(dd, 2.40, 2.85)
                has_b = np.sum(bd * bd, axis=1) > 0.25
                ct = np.where(has_b, np.maximum(0.0, np.sum(bd * rij_d, axis=1) / dd), 0.75)
                ct2 = ct * ct
                ct4 = ct2 * ct2
                ct6 = ct4 * ct2
                m4 = (td == 4)
                if np.any(m4):
                    l4 = ct6[m4] * np.exp(-0.5 * ((dd[m4] - 1.86) / 0.24) ** 2) * tap_d[m4]
                    L_pol += np.bincount(pd[m4], weights=l4, minlength=n_asu)
                m5 = (td == 5)
                if np.any(m5):
                    l5 = ct6[m5] * np.exp(-0.5 * ((dd[m5] - 1.80) / 0.25) ** 2) * tap_d[m5]
                    L_pos += np.bincount(pd[m5], weights=l5, minlength=n_asu)
                    b5 = ct4[m5] * np.exp(-0.5 * ((dd[m5] - 1.92) / 0.36) ** 2) * tap_d[m5]
                    B_pos1 += np.bincount(pd[m5], weights=b5, minlength=n_asu)
                    B_pos2 += np.bincount(pd[m5], weights=b5 * b5, minlength=n_asu)

            lp_m = (ti >= 10) & (d < 2.95)
            if np.any(lp_m):
                pl, dl, rij_l, bl = pc[lp_m], d[lp_m], rij[lp_m], di[lp_m]
                tap_lp = _cos_taper(dl, 2.50, 2.95)
                has_bl = np.sum(bl * bl, axis=1) > 0.25
                # Parent acceptor position is x_O = x_LP - D_LP * b_LP => x - x_O = rij_l + D_LP * b_LP
                v_par = rij_l + D_LP * bl
                r_par = np.maximum(np.linalg.norm(v_par, axis=1), 1e-6)
                ctl = np.where(has_bl, np.maximum(0.0, np.sum(bl * v_par, axis=1) / r_par), 0.75)
                ctl6 = (ctl * ctl) ** 3
                alp = ctl6 * np.exp(-0.5 * ((r_par - 2.76) / 0.25) ** 2) * tap_lp
                L_lp += np.bincount(pl, weights=alp, minlength=n_asu)

    return (
        S0, S1x, S1y, S1z, Mxx, Myy, Mzz, Mxy, Mxz, Myz,
        L_pol, L_pos, B_pos1, B_pos2, L_lp, lgate, tpin_hv, pnear_raw,
    )


def _add_cage_pin_tuples(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _cage_and_pin_from_additive(tup):
    """Convert 18 additive arrays into `(cage_feats_6, tpin_m, pnear_m, g_core_m)`.

    Geometry of `cage_opp` and `cage_3d` (`G5`):
      - Single isolated atom (`|S1| = S0`, `Tr(M^2) = S0^2`): `cage_opp == 0` and `cage_3d == 0` identically.
      - Opposing 2-wall groove (`+u, -u`): `S1 = 0`, maximizing `cage_opp = g_core * S0^2 / (1 + 0.25 * S0^2)`
        (~4x larger than a flat multi-atom sheet where collinear wall normals retain `|S1| ~ 0.85 * S0`),
        while collinear `M = S0 * u u^T` gives `cage_3d == 0`.
      - 3D pocket / corner (`S0^2 - Tr(M^2) > 0`): `cage_3d` measures non-collinear multi-axis 3D enclosure.
    """
    (
        S0, S1x, S1y, S1z, Mxx, Myy, Mzz, Mxy, Mxz, Myz,
        L_pol, L_pos, B_pos1, B_pos2, L_lp, lgate, tpin_hv, pnear_raw,
    ) = tup
    g_core = np.exp(np.clip(lgate, -60.0, 0.0))
    s0_sq = S0 * S0
    inv_den = 1.0 / (1.0 + 0.25 * s0_sq)
    s1_sq = S1x * S1x + S1y * S1y + S1z * S1z
    tr_m2 = Mxx * Mxx + Myy * Myy + Mzz * Mzz + 2.0 * (Mxy * Mxy + Mxz * Mxz + Myz * Myz)

    cage_opp = g_core * np.maximum(0.0, s0_sq - s1_sq) * inv_den
    cage_3d = g_core * np.maximum(0.0, s0_sq - tr_m2) * inv_den
    f_pol = g_core * np.tanh(0.85 * L_pol)
    f_pos = g_core * np.tanh(0.85 * L_pos)
    f_bid = g_core * np.tanh(1.25 * np.maximum(0.0, B_pos1 * B_pos1 - B_pos2))
    f_lp = g_core * np.tanh(0.85 * L_lp)

    cage_feats = np.column_stack([cage_opp, cage_3d, f_pol, f_pos, f_bid, f_lp])
    tpin = tpin_hv + 1.20 * (L_pol + L_pos + L_lp) + 0.35 * cage_opp + 0.25 * cage_3d
    pnear = 1.0 - np.exp(-0.60 * pnear_raw)
    return cage_feats, tpin, pnear, g_core


def _reduce_pin_and_near_asu(tpin_m, pnear_m, gcore_m, mw):
    """Accessibility-weighted reduction of per-conformer `(tpin_m, pnear_m)` to `(T_pin_asu, P_near_asu)`."""
    mw_col = np.asarray(mw, dtype=np.float64)[:, None]
    w_open = mw_col * (1e-3 + gcore_m)
    w_norm = w_open / np.sum(w_open, axis=0, keepdims=True)
    T_pin_asu = np.sum(w_norm * tpin_m, axis=0)
    P_near_asu = np.sum(mw_col * pnear_m, axis=0)
    return T_pin_asu, P_near_asu


def eval_bintr_asu_and_pullback(n_asu: int, T_pin_asu, P_near_asu, psi_bintr, warn_missing: bool = False):
    """Evaluate coordinate-only intrinsic thermal mobility `B_intr(x; psi_bintr)` (`>= 0`) and `dL/d(psi_bintr)`.

    `fac_surf = P_near * exp(-gam * T_pin) + (1 - P_near)` approaches `1.0` in open bulk (`P_near -> 0`),
    giving `B_intr(inf) = b_min + db_surf` consistently across code and documentation (`G3`).
    """
    p0, p1, p2 = [float(x) for x in psi_bintr]
    s0 = float(expit(p0)); ds0 = s0 * (1.0 - s0); b_min = 6.0 * s0
    s1 = float(expit(p1)); ds1 = s1 * (1.0 - s1); db_surf = 38.0 * s1
    s2 = float(expit(p2)); ds2 = s2 * (1.0 - s2); gam = 0.20 + 2.30 * s2

    if warn_missing and (T_pin_asu is None or P_near_asu is None):
        warnings.warn(
            "WaterFieldSpec.use_bintr=True evaluated without T_pin_asu/P_near_asu on DatasetBundle; "
            "pass include_bintr=True to build_asu_features / fast_build_asu_and_mobility.",
            RuntimeWarning,
            stacklevel=3,
        )
    T_pin = np.zeros(n_asu, dtype=np.float64) if T_pin_asu is None else np.asarray(T_pin_asu, dtype=np.float64)
    P_near = np.ones(n_asu, dtype=np.float64) if P_near_asu is None else np.asarray(P_near_asu, dtype=np.float64)

    e_pin = np.exp(-gam * T_pin)
    fac_surf = P_near * e_pin + (1.0 - P_near)
    B_intr = b_min + db_surf * fac_surf

    def pullback_psi(dL_dBintr):
        dB = np.asarray(dL_dBintr, dtype=np.float64)
        g0 = float(np.sum(dB)) * 6.0 * ds0
        g1 = float(np.sum(dB * fac_surf)) * 38.0 * ds1
        g2 = float(np.sum(dB * (-db_surf * P_near * T_pin * e_pin))) * 2.30 * ds2
        return np.array([g0, g1, g2], dtype=np.float64)

    return B_intr, pullback_psi


def _render_bintr_and_pullback(grid: ASUGrid, gO_in, gH_in, T_pin_asu, P_near_asu,
                               psi_bintr, B_map: float, need_grad: bool = False, fft_workers: int = 1,
                               warn_missing: bool = False, mw: np.ndarray = None):
    """Render per-pose `(gO_m, gH_m)` (or 1D `(gO_bar, gH_bar)`) with `B_tot^(m)(x) = max(B_map, 0.65) + B_intr^(m)(x; psi_bintr)`.

    Uses a 13-level Catmull-Rom log-B partition of unity (`sum_k c_k(z) === 1.000000`), conserving unit-cell
    electrons `F000` to `< 1e-15` while rendering each pose `m` at its own local well width `B_tot^(m)(x)`
    with zero extra 3D FFTs (`<= 13` FFTs total regardless of `M`).
    """
    n_asu = grid.n_asu
    gO_arr = np.asarray(gO_in, dtype=np.float64)
    is_2d = (gO_arr.ndim == 2)
    if is_2d:
        M = int(gO_arr.shape[0])
        mw_vec = np.full(M, 1.0 / max(M, 1), dtype=np.float64) if mw is None else np.asarray(mw, dtype=np.float64)
        mw_col = mw_vec[:, None]
        gO_2d = gO_arr
        gH_2d = np.asarray(gH_in, dtype=np.float64) if gH_in is not None else None
    else:
        M = 1
        mw_col = np.ones((1, 1), dtype=np.float64)
        gO_2d = gO_arr[None, :]
        gH_2d = np.asarray(gH_in, dtype=np.float64)[None, :] if gH_in is not None else None

    B_intr, pb_psi = eval_bintr_asu_and_pullback(
        n_asu, T_pin_asu, P_near_asu, psi_bintr, warn_missing=warn_missing
    )
    B_map_eff = max(float(B_map), 0.65)
    B_tot_raw = B_map_eff + B_intr
    B_tot = np.broadcast_to(B_tot_raw[None, :] if B_tot_raw.ndim == 1 else B_tot_raw, (M, n_asu))

    z_raw = np.log(B_tot)
    z_hi = math.log(1200.0)
    z = z_hi - softplus(z_hi - z_raw, beta=20.0)
    dz_dzraw = expit(20.0 * (z_hi - z_raw))

    s_pos = (z - _BINTR_Z0) / _BINTR_DZ
    i_fl = np.clip(np.floor(s_pos).astype(np.int32), 0, 11)
    f = s_pos - i_fl
    f2 = f * f
    f3 = f2 * f
    w0 = 0.5 * (-f3 + 2.0 * f2 - f)
    w1 = 0.5 * (3.0 * f3 - 5.0 * f2 + 2.0)
    w2 = 0.5 * (-3.0 * f3 + 4.0 * f2 + f)
    w3 = 0.5 * (f3 - f2)

    k0 = np.maximum(i_fl - 1, 0)
    k1 = i_fl
    k2 = i_fl + 1
    k3 = np.minimum(i_fl + 2, 12)
    idx_asu = np.broadcast_to(np.arange(n_asu, dtype=np.int64)[None, :], (M, n_asu))

    mw_gO = mw_col * gO_2d
    mw_gH = (mw_col * gH_2d) if gH_2d is not None else None

    uO_flat = np.zeros(13 * n_asu, dtype=np.float64)
    uH_flat = np.zeros(13 * n_asu, dtype=np.float64) if gH_2d is not None else None
    flat_ks = []
    for kr, wr in ((k0, w0), (k1, w1), (k2, w2), (k3, w3)):
        fidx = (kr.astype(np.int64) * n_asu + idx_asu).ravel()
        flat_ks.append(fidx)
        uO_flat += np.bincount(fidx, weights=(mw_gO * wr).ravel(), minlength=13 * n_asu)
        if gH_2d is not None:
            uH_flat += np.bincount(fidx, weights=(mw_gH * wr).ravel(), minlength=13 * n_asu)
    uO_k = uO_flat.reshape(13, n_asu)
    uH_k = uH_flat.reshape(13, n_asu) if gH_2d is not None else None

    act_k = [k for k in range(13) if (np.any(uO_k[k] != 0.0) or (uH_k is not None and np.any(uH_k[k] != 0.0)))]
    F_elec = np.zeros(grid.stol2.shape, dtype=np.complex128)
    for k in act_k:
        dw_k = np.exp(-_BINTR_LEVELS[k] * grid.stol2)
        cO_3d = grid.asu_to_full_3d(uO_k[k])
        Fk = grid.f_water_0 * sp_fft.rfftn(grid.n_bulk * cO_3d, axes=(0, 1, 2), workers=fft_workers)
        if uH_k is not None and np.any(uH_k[k] != 0.0):
            cH_3d = grid.asu_to_full_3d(uH_k[k])
            Fk = Fk + grid.f_H_0 * sp_fft.rfftn(grid.n_bulk * cH_3d, axes=(0, 1, 2), workers=fft_workers)
        F_elec += dw_k * Fk
    rho_3d = sp_fft.irfftn(F_elec, s=grid.shape, axes=(0, 1, 2), workers=fft_workers)
    B_ret = B_tot.copy() if is_2d else B_tot[0].copy()

    if not need_grad:
        return rho_3d, B_ret, None

    inv_dz = 1.0 / _BINTR_DZ
    dw0 = 0.5 * inv_dz * (-3.0 * f2 + 4.0 * f - 1.0)
    dw1 = 0.5 * inv_dz * (9.0 * f2 - 10.0 * f)
    dw2 = 0.5 * inv_dz * (-9.0 * f2 + 8.0 * f + 1.0)
    dw3 = 0.5 * inv_dz * (3.0 * f2 - 2.0 * f)

    def pullback_bintr(F_grho):
        aO_k = np.zeros((13, n_asu), dtype=np.float64)
        aH_k = np.zeros((13, n_asu), dtype=np.float64) if gH_2d is not None else None
        for k in act_k:
            dw_k = np.exp(-_BINTR_LEVELS[k] * grid.stol2)
            aO_3d = grid.n_bulk * sp_fft.irfftn(
                (dw_k * grid.f_water_0) * F_grho, s=grid.shape, axes=(0, 1, 2), workers=fft_workers
            )
            aO_k[k] = grid.full_3d_to_asu_grad(aO_3d)
            if gH_2d is not None:
                aH_3d = grid.n_bulk * sp_fft.irfftn(
                    (dw_k * grid.f_H_0) * F_grho, s=grid.shape, axes=(0, 1, 2), workers=fft_workers
                )
                aH_k[k] = grid.full_3d_to_asu_grad(aH_3d)

        aO_flat = aO_k.ravel()
        aH_flat = aH_k.ravel() if aH_k is not None else None
        dL_dgO_2d = np.zeros((M, n_asu), dtype=np.float64)
        dL_dgH_2d = np.zeros((M, n_asu), dtype=np.float64) if gH_2d is not None else None
        dL_dz_2d = np.zeros((M, n_asu), dtype=np.float64)

        for fidx, wr, dwr in zip(flat_ks, (w0, w1, w2, w3), (dw0, dw1, dw2, dw3)):
            vO = aO_flat[fidx].reshape(M, n_asu)
            dL_dgO_2d += mw_col * wr * vO
            dL_dz_2d += mw_gO * dwr * vO
            if gH_2d is not None:
                vH = aH_flat[fidx].reshape(M, n_asu)
                dL_dgH_2d += mw_col * wr * vH
                dL_dz_2d += mw_gH * dwr * vH

        dL_dBtot_2d = dL_dz_2d * dz_dzraw / B_tot
        grad_B_map = float(np.sum(dL_dBtot_2d)) if float(B_map) >= 0.65 else 0.0
        dL_dBintr_in = np.sum(dL_dBtot_2d, axis=0) if B_tot_raw.ndim == 1 else dL_dBtot_2d
        grad_psi = pb_psi(dL_dBintr_in)
        if is_2d:
            return dL_dgO_2d, dL_dgH_2d, grad_psi, grad_B_map
        return dL_dgO_2d[0], (dL_dgH_2d[0] if dL_dgH_2d is not None else None), grad_psi, grad_B_map

    return rho_3d, B_ret, pullback_bintr


def build_asu_features(grid: ASUGrid, members, n_types=None, include_hpol=True,
                       include_tet_oz=False, include_epol=False, charges=None,
                       member_weights=None, return_extra=False, max_workers=8,
                       include_cage=False, include_bintr=False):
    """Precompute per-member cubic B-spline tensors (and optional TetOZ / Epol / Cage / Bintr features) on ASU."""
    M = len(members)
    if n_types is None:
        max_t = max((int(np.max(t)) for _, t in members if len(t) > 0), default=9)
        n_types = 2 if max_t <= 1 else (13 if max_t >= 10 else 10)
    n_asu = grid.n_asu
    n_feat = int(n_types) * N_KNOTS
    two_type = (int(n_types) == 2)
    need_cp = bool(include_cage or include_bintr)
    Phi_O = np.zeros((M, n_asu, n_feat), dtype=np.float32)
    Phi_H = np.zeros((M, n_asu, len(ACCEPTOR_TYPES) * N_HKNOTS), dtype=np.float32) if include_hpol else None
    steric_H = np.ones((M, n_asu), dtype=np.float32) if include_hpol else None
    E_feats = np.zeros((M, n_asu, 3), dtype=np.float32) if include_epol else None
    Cage_feats = np.zeros((M, n_asu, N_CAGE), dtype=np.float32) if include_cage else None
    tpin_m = np.zeros((M, n_asu), dtype=np.float64) if include_bintr else None
    pnear_m = np.zeros((M, n_asu), dtype=np.float64) if include_bintr else None
    gcore_m = np.ones((M, n_asu), dtype=np.float64) if include_bintr else None
    sol_hb_m = np.zeros((M, n_asu), dtype=np.float64) if include_tet_oz else None

    pts = grid.asu_xyz
    bk = get_backend()
    use_accel_pmf = (bk != 'python' and int(n_types) <= MAX_ACCEL_TYPES)
    tree_grid = cKDTree(pts) if (not use_accel_pmf) else None
    vox_vol = float(grid.cell.volume) / float(grid.nvox)

    def _work_m(m):
        xyz, typ = members[m]
        if len(xyz) == 0:
            return
        if int(n_types) == 10 and np.any(typ >= 10):
            keep = typ < 10
            xyz_use, typ_use = xyz[keep], typ[keep]
        else:
            xyz_use, typ_use = xyz, typ

        SX, Si = grid.sym_expand(xyz_use, cutoff_A=R_CUT, dedup_self=True)
        if len(SX) > 0:
            St = typ_use[Si]
            if use_accel_pmf:
                po_m, ph_m, sh_m = accel_eval_pmf_tensors(grid, SX, St, int(n_types), bool(include_hpol), bk)
                Phi_O[m] = po_m
                if include_hpol:
                    Phi_H[m] = ph_m
                    steric_H[m] = sh_m
            else:
                nb = tree_grid.query_ball_point(SX, R_CUT)
                lens = np.array([len(x) for x in nb], dtype=np.int32)
                if lens.sum() > 0:
                    ai = np.repeat(np.arange(len(SX), dtype=np.int32), lens)
                    pi = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb if len(x)])
                    d = np.linalg.norm(pts[pi] - SX[ai], axis=1)
                    ti = St[ai]

                    buf = np.zeros(n_asu * n_feat, dtype=np.float64)
                    for kk, bw in _bspline_weights(d, R_MIN, DR, N_KNOTS):
                        valid = kk < N_KNOTS
                        if np.any(valid):
                            flat_col = ti[valid] * N_KNOTS + kk[valid]
                            flat_idx = pi[valid].astype(np.int64) * n_feat + flat_col
                            buf += np.bincount(flat_idx, weights=bw[valid], minlength=n_asu * n_feat)
                    Phi_O[m] = buf.reshape(n_asu, n_feat).astype(np.float32)

                    if include_hpol:
                        real_m = np.ones_like(ti, dtype=bool) if two_type else (ti < 10)
                        if np.any(real_m):
                            pr, dr, tr = pi[real_m], d[real_m], ti[real_m]
                            is_h_atom = np.zeros_like(tr, dtype=bool) if two_type else ((tr == 4) | (tr == 5) | (tr == 8))
                            r_clash = np.where(is_h_atom, 1.25, 1.55)
                            close = dr < (r_clash + 0.80)
                            if np.any(close):
                                l_excl = -np.logaddexp(0.0, -(dr[close] - r_clash[close]) / 0.12)
                                steric_H[m] = np.exp(np.bincount(pr[close], weights=l_excl, minlength=n_asu)).astype(np.float32)

                            acc_mask = ((tr == 0) if two_type else ((tr == 0) | (tr == 1) | (tr == 2))) & (dr < RH_CUT)
                            if np.any(acc_mask):
                                pi_a, d_a, ti_a = pr[acc_mask], dr[acc_mask], tr[acc_mask]
                                nhf = len(ACCEPTOR_TYPES) * N_HKNOTS
                                buf_h = np.zeros(n_asu * nhf, dtype=np.float64)
                                for kk, bw in _bspline_weights(d_a, RH_MIN, DRH, N_HKNOTS):
                                    valid = kk < N_HKNOTS
                                    if np.any(valid):
                                        flat_col = ti_a[valid] * N_HKNOTS + kk[valid]
                                        flat_idx = pi_a[valid].astype(np.int64) * nhf + flat_col
                                        buf_h += np.bincount(flat_idx, weights=bw[valid], minlength=n_asu * nhf)
                                Phi_H[m] = buf_h.reshape(n_asu, nhf).astype(np.float32)

        if need_cp:
            add_cp = _compute_cage_and_pin_additive(grid, tree_grid, xyz_use, typ_use, two_type=two_type)
            cf_m, tp_m, pn_m, gc_m = _cage_and_pin_from_additive(add_cp)
            if include_cage:
                Cage_feats[m] = cf_m.astype(np.float32)
            if include_bintr:
                tpin_m[m] = tp_m
                pnear_m[m] = pn_m
                gcore_m[m] = gc_m

        real_atoms = np.ones(len(typ), dtype=bool) if two_type else (typ < 10)
        xyz_r = xyz[real_atoms]
        typ_r = typ[real_atoms]

        if include_tet_oz and len(xyz_r) > 0:
            pol_hv = (typ_r == 0) if two_type else ((typ_r == 0) | (typ_r == 1) | (typ_r == 2) | (typ_r == 3))
            if np.any(pol_hv):
                SP, _ = grid.sym_expand(xyz_r[pol_hv], cutoff_A=1.8, dedup_self=True)
                if len(SP) > 0:
                    if bk != 'python':
                        sol_hb_m[m] = accel_eval_sol_hb(grid, SP, vox_vol, bk)
                    else:
                        nb_p = tree_grid.query_ball_point(SP, 1.5)
                        lp = np.array([len(x) for x in nb_p], dtype=np.int32)
                        if lp.sum() > 0:
                            ap = np.repeat(np.arange(len(SP), dtype=np.int32), lp)
                            pp = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb_p if len(x)])
                            dp = np.linalg.norm(pts[pp] - SP[ap], axis=1)
                            sig_b = 0.40
                            norm_vox = vox_vol / ((2.0 * math.pi * sig_b * sig_b) ** 1.5)
                            sol_hb_m[m] = np.bincount(pp, weights=norm_vox * np.exp(-0.5 * (dp / sig_b) ** 2), minlength=n_asu)

        if include_epol and len(xyz_r) > 0:
            if charges is not None and charges[m] is not None and len(charges[m]) >= len(typ):
                q_r = np.asarray(charges[m], dtype=np.float64)[real_atoms]
            elif charges is not None and charges[m] is not None and len(charges[m]) == len(xyz_r):
                q_r = np.asarray(charges[m], dtype=np.float64)
            else:
                q_r = _DEFAULT_CLASS_Q[np.clip(typ_r, 0, len(_DEFAULT_CLASS_Q) - 1)]
            ex, ey, ez, es, lg = _compute_epol_additive_terms(grid, tree_grid, xyz_r, typ_r, q_r)
            E_feats[m] = _epol_features_from_additive(ex, ey, ez, es, lg).astype(np.float32)

    if bk != 'python' or M == 1 or max_workers <= 1:
        for m in range(M):
            _work_m(m)
    else:
        with ThreadPoolExecutor(max_workers=min(int(max_workers), M)) as ex_pool:
            list(ex_pool.map(_work_m, range(M)))

    if not return_extra and not include_tet_oz and not include_epol and not need_cp:
        return Phi_O, Phi_H, steric_H

    extra = {
        'F_hbsol': sol_hb_m if include_tet_oz else None,
        'E_feats': E_feats,
        'Cage_feats': Cage_feats,
        'T_pin_asu': tpin_m if include_bintr else None,
        'P_near_asu': pnear_m if include_bintr else None,
    }
    return Phi_O, Phi_H, steric_H, extra


def _partition_common_and_diff_members(members, charges=None, dirs=None):
    """Split `members = [(xyz, typ), ...]` into `(com_xyz, com_typ, com_q[, com_dir]), diff_list` for ~10x M > 1 speedup."""
    M = len(members)
    has_q = charges is not None
    has_d = dirs is not None
    if M <= 1:
        q_list = [np.asarray(charges[0], dtype=np.float64)] if has_q else [None]
        if has_d:
            d_list = [np.asarray(dirs[0], dtype=np.float64)]
            return (
                np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64),
            ), [(members[m][0], members[m][1], q_list[m], d_list[m]) for m in range(M)]
        return (np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)), [
            (members[m][0], members[m][1], q_list[m]) for m in range(M)
        ]

    key_lists = []
    common_counts = None
    for m, (xyz, typ) in enumerate(members):
        q = np.rint(xyz * 10000.0).astype(np.int64)
        qq = (
            np.rint(np.asarray(charges[m], dtype=np.float64) * 10000.0).astype(np.int64)
            if (has_q and charges[m] is not None) else None
        )
        dd = (
            np.rint(np.asarray(dirs[m], dtype=np.float64) * 1000.0).astype(np.int64)
            if (has_d and dirs[m] is not None) else None
        )
        ks = []
        for i in range(len(typ)):
            qi = int(qq[i]) if qq is not None else 0
            di = (int(dd[i, 0]), int(dd[i, 1]), int(dd[i, 2])) if dd is not None else (0, 0, 0)
            ks.append((int(q[i, 0]), int(q[i, 1]), int(q[i, 2]), int(typ[i]), qi, di))
        key_lists.append(ks)
        cnt = Counter(ks)
        common_counts = cnt if common_counts is None else (common_counts & cnt)

    if not common_counts:
        if has_d:
            return (
                np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64),
            ), [
                (
                    members[m][0], members[m][1],
                    (np.asarray(charges[m], dtype=np.float64) if has_q and charges[m] is not None else None),
                    np.asarray(dirs[m], dtype=np.float64),
                )
                for m in range(M)
            ]
        return (np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)), [
            (members[m][0], members[m][1], (np.asarray(charges[m], dtype=np.float64) if has_q and charges[m] is not None else None))
            for m in range(M)
        ]

    rem0 = Counter(common_counts)
    com_xyz, com_typ, com_q, com_dir = [], [], [], []
    xyz0, typ0 = members[0]
    q0 = np.asarray(charges[0], dtype=np.float64) if (has_q and charges[0] is not None) else None
    d0 = np.asarray(dirs[0], dtype=np.float64) if (has_d and dirs[0] is not None) else None
    for i, k in enumerate(key_lists[0]):
        if rem0[k] > 0:
            rem0[k] -= 1
            com_xyz.append(xyz0[i])
            com_typ.append(typ0[i])
            if q0 is not None:
                com_q.append(q0[i])
            if d0 is not None:
                com_dir.append(d0[i])

    diff_members = []
    for m, ((xyz, typ), ks) in enumerate(zip(members, key_lists)):
        qm = np.asarray(charges[m], dtype=np.float64) if (has_q and charges[m] is not None) else None
        dm = np.asarray(dirs[m], dtype=np.float64) if (has_d and dirs[m] is not None) else None
        rem = Counter(common_counts)
        d_idx = []
        for i, k in enumerate(ks):
            if rem[k] > 0:
                rem[k] -= 1
            else:
                d_idx.append(i)
        if d_idx:
            idx_arr = np.asarray(d_idx, dtype=np.int32)
            if has_d:
                diff_members.append((xyz[idx_arr], typ[idx_arr], (qm[idx_arr] if qm is not None else None), dm[idx_arr]))
            else:
                diff_members.append((xyz[idx_arr], typ[idx_arr], (qm[idx_arr] if qm is not None else None)))
        else:
            if has_d:
                diff_members.append((
                    np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32),
                    (np.zeros(0, dtype=np.float64) if qm is not None else None),
                    np.zeros((0, 3), dtype=np.float64),
                ))
            else:
                diff_members.append((
                    np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32),
                    (np.zeros(0, dtype=np.float64) if qm is not None else None),
                ))

    if has_d:
        return (
            np.asarray(com_xyz, dtype=np.float64),
            np.asarray(com_typ, dtype=np.int32),
            np.asarray(com_q, dtype=np.float64) if com_q else np.zeros(0, dtype=np.float64),
            np.asarray(com_dir, dtype=np.float64) if com_dir else np.zeros((0, 3), dtype=np.float64),
        ), diff_members
    return (
        np.asarray(com_xyz, dtype=np.float64),
        np.asarray(com_typ, dtype=np.int32),
        np.asarray(com_q, dtype=np.float64) if com_q else np.zeros(0, dtype=np.float64),
    ), diff_members


class DatasetBundle:
    """Holds one MD dataset's ASU target, pre-flattened float64 BLAS feature matrices, and rendering kernel."""

    def __init__(self, name, grid: ASUGrid, rho_full, B_map, Phi_O, Phi_H=None, steric_H=None,
                 mask_asu=None, member_weights=None, F_hbsol=None, E_feats=None,
                 Cage_feats=None, T_pin_asu=None, P_near_asu=None):
        self.name = name
        self.grid = grid
        self.B_map = float(B_map)
        self.Kw, self.Kh = grid.water_kernel(B_map)
        self.M = int(Phi_O.shape[0])
        if member_weights is None:
            self.mw = np.full(self.M, 1.0 / max(self.M, 1), dtype=np.float64)
        else:
            mw = np.asarray(member_weights, dtype=np.float64)
            self.mw = mw / mw.sum()
        self.Phi_O_flat = np.ascontiguousarray(Phi_O, dtype=np.float64).reshape(self.M * grid.n_asu, -1)
        self.Phi_H_flat = (np.ascontiguousarray(Phi_H, dtype=np.float64).reshape(self.M * grid.n_asu, -1)
                           if Phi_H is not None else None)
        self.steric_H_64 = (np.ascontiguousarray(steric_H, dtype=np.float64)
                            if steric_H is not None else None)
        self.F_hbsol = F_hbsol
        self.E_feats_2d = (np.ascontiguousarray(E_feats, dtype=np.float64).reshape(self.M * grid.n_asu, 3)
                           if E_feats is not None else None)
        self.Cage_feats_2d = (np.ascontiguousarray(Cage_feats, dtype=np.float64).reshape(self.M * grid.n_asu, N_CAGE)
                              if Cage_feats is not None else None)
        self.T_pin_asu = np.ascontiguousarray(T_pin_asu, dtype=np.float64) if T_pin_asu is not None else None
        self.P_near_asu = np.ascontiguousarray(P_near_asu, dtype=np.float64) if P_near_asu is not None else None
        self.g_full = (rho_full / RHO_BULK).astype(np.float64) if rho_full is not None else None
        self.g_asu = grid.full_3d_to_asu_mean(self.g_full) if self.g_full is not None else None
        self.weights_asu = grid.orbit_mult.copy()
        if mask_asu is not None:
            self.weights_asu = self.weights_asu * mask_asu.astype(np.float64)
        self.w_sum = float(self.weights_asu.sum())


class WaterFieldSpec:
    """Configuration & parameter packing for the differentiable hydration field."""

    def __init__(self, n_types=None, use_langmuir=True, use_oz=True, use_hpol=True, use_blur=True,
                 fit_box_scale=False, n_datasets=1, use_lp=None, use_tet_oz=None, n_oz_steps=None,
                 use_epol=False, use_pauli_cap=None, zero_bulk_offset=None,
                 use_cage=False, use_cond_oz=False, oz_phys_bounds=False, use_bintr=False):
        is_default_v2 = (n_types is None)
        if is_default_v2:
            self.use_lp = True if use_lp is None else bool(use_lp)
            self.n_types = 13 if self.use_lp else 10
        else:
            nt = int(n_types)
            if nt == 2:
                self.use_lp = False
                self.n_types = 2
            elif nt == 13 or bool(use_lp):
                self.use_lp = True
                self.n_types = 13
            else:
                self.use_lp = False
                self.n_types = nt

        self.use_langmuir = bool(use_langmuir)
        self.use_oz = bool(use_oz)
        tet_default = is_default_v2 if use_tet_oz is None else bool(use_tet_oz)
        self.use_tet_oz = tet_default and self.use_oz
        if n_oz_steps is None:
            self.n_oz_steps = 4 if self.use_tet_oz else 1
        else:
            self.n_oz_steps = max(1, int(n_oz_steps)) if self.use_oz else 0
        self.use_epol = bool(use_epol)
        self.use_pauli_cap = is_default_v2 if use_pauli_cap is None else bool(use_pauli_cap)
        self.zero_bulk_offset = is_default_v2 if zero_bulk_offset is None else bool(zero_bulk_offset)
        self.use_hpol = bool(use_hpol)
        self.use_blur = bool(use_blur)
        self.use_cage = bool(use_cage)
        self.use_cond_oz = bool(use_cond_oz)
        self.oz_phys_bounds = bool(oz_phys_bounds)
        self.use_bintr = bool(use_bintr) and self.use_blur
        self.fit_box_scale = bool(fit_box_scale)
        self.n_datasets = int(n_datasets)

        self.n_pmf = self.n_types * N_KNOTS
        self.n_alpha = 1 if self.use_langmuir else 0
        self.n_oz = len(OZ_RADII) if self.use_oz else 0
        self.n_tet = 4 if self.use_tet_oz else 0
        self.n_epol = 3 if self.use_epol else 0
        self.n_hpol = (len(ACCEPTOR_TYPES) * N_HKNOTS) if self.use_hpol else 0
        self.n_cage = N_CAGE if self.use_cage else 0
        self.n_bintr = N_BINTR if self.use_bintr else 0
        self.n_scale = self.n_datasets if self.fit_box_scale else 0
        self.n_params = (
            self.n_pmf + self.n_alpha + self.n_oz + self.n_tet + self.n_epol
            + self.n_hpol + self.n_cage + self.n_bintr + self.n_scale
        )

    def init_params(self):
        w_pmf = np.zeros((self.n_types, N_KNOTS), dtype=np.float64)
        knots = R_MIN + DR * np.arange(N_KNOTS)
        n_real_t = 2 if self.n_types == 2 else min(10, self.n_types)
        for t in range(n_real_t):
            if self.n_types != 2 and t in (4, 5, 8):
                r0 = 1.75 if t in (4, 5) else 2.25
            elif self.n_types != 2 and t == 9:
                r0 = 3.25
            elif (self.n_types != 2 and t in (0, 1, 2, 3)) or (self.n_types == 2 and t == 0):
                r0 = 2.65
            else:
                r0 = 3.05
            w_pmf[t] = 4.0 * expit((r0 - knots) / 0.22)
        parts = [w_pmf.ravel()]
        if self.use_langmuir:
            parts.append(np.array([-4.5 if (self.use_tet_oz or self.use_pauli_cap) else -3.0]))
        if self.use_oz:
            if self.oz_phys_bounds and self.n_oz >= 3:
                oz0 = np.zeros(self.n_oz, dtype=np.float64)
                oz0[0] = 0.25
                oz0[1] = 1.50
                oz0[2] = -0.45
                parts.append(oz0)
            else:
                parts.append(np.zeros(self.n_oz))
        if self.use_tet_oz:
            if self.oz_phys_bounds:
                parts.append(np.array([0.25, -0.55, -0.20, 0.50], dtype=np.float64))
            else:
                parts.append(np.array([0.05, -0.05, 0.0, 0.50], dtype=np.float64))
        if self.use_epol:
            parts.append(np.zeros(3, dtype=np.float64))
        if self.use_hpol:
            parts.append(np.zeros(self.n_hpol))
        if self.use_cage:
            parts.append(np.array([-0.25, -0.25, -0.35, -0.45, -0.45, -0.35], dtype=np.float64))
        if self.use_bintr:
            parts.append(np.array([-1.10, -0.10, -0.20], dtype=np.float64))
        if self.fit_box_scale:
            parts.append(np.zeros(self.n_datasets))
        return np.concatenate(parts)

    def unpack_ext(self, theta):
        """Full 9-tuple unpack `(w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, w_cage, psi_bintr, log_k)`."""
        idx = 0
        w_pmf = theta[idx:idx + self.n_pmf]; idx += self.n_pmf
        logit_alpha = float(theta[idx]) if self.use_langmuir else None; idx += self.n_alpha
        v_oz = theta[idx:idx + self.n_oz] if self.use_oz else None; idx += self.n_oz
        w_tet = theta[idx:idx + self.n_tet] if self.use_tet_oz else None; idx += self.n_tet
        w_epol = theta[idx:idx + self.n_epol] if self.use_epol else None; idx += self.n_epol
        w_hpol = theta[idx:idx + self.n_hpol] if self.use_hpol else None; idx += self.n_hpol
        w_cage = theta[idx:idx + self.n_cage] if self.use_cage else None; idx += self.n_cage
        psi_bintr = theta[idx:idx + self.n_bintr] if self.use_bintr else None; idx += self.n_bintr
        log_k = theta[idx:idx + self.n_scale] if self.fit_box_scale else None
        return w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, w_cage, psi_bintr, log_k

    def unpack_all(self, theta):
        w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, _, _, log_k = self.unpack_ext(theta)
        return w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, log_k

    def unpack(self, theta):
        """Legacy 5-tuple unpack `(w_pmf, logit_alpha, v_oz, w_hpol, log_k)`."""
        w_pmf, logit_alpha, v_oz, _, _, w_hpol, log_k = self.unpack_all(theta)
        return w_pmf, logit_alpha, v_oz, w_hpol, log_k


def _activate_g_from_U(U_arr, use_langmuir: bool, z0: float, alpha: float):
    if use_langmuir:
        return expit(z0 - U_arr) / alpha
    return np.exp(-np.clip(U_arr, -4.5, 40.0))


def _dg_dU_and_dz0(g_arr, U_arr, use_langmuir: bool, alpha: float):
    if use_langmuir:
        s_arr = alpha * g_arr
        return -g_arr * (1.0 - s_arr), g_arr * (alpha - s_arr)
    in_r = (U_arr > -4.5) & (U_arr < 40.0)
    return np.where(in_r, -g_arr, 0.0), None


def _repulsive_open_indicator(U_arr):
    """C^1 repulsive-only barrier energy psi(U) >= 0 (0 for U <= 0) and s_open in (0, _COND_SIG_REF] (`G11`)."""
    u_pos = np.maximum(np.asarray(U_arr, dtype=np.float64), 0.0)
    u2 = u_pos * u_pos
    psi_rep = u2 / np.sqrt(u2 + 1.0)
    return expit((_COND_C0 - psi_rep) / _COND_W0)


def _extract_pose_fhbs_batch(grid: ASUGrid, F_hbsol, m_indices, need_rhosol: bool, fft_workers: int):
    """Resolve per-pose `(F_hbs_batch, rho_sol_batch)` for pose indices `m_indices` from ASU `sol_hb_m` or complex `F_hbsol`."""
    B = len(m_indices)
    cplx_shape = (grid.shape[0], grid.shape[1], grid.shape[2] // 2 + 1)
    if F_hbsol is None:
        return np.zeros((B,) + cplx_shape, dtype=np.complex128), None
    arr = np.asarray(F_hbsol)
    if np.iscomplexobj(arr):
        if arr.ndim == 4:
            F_b = np.ascontiguousarray(arr[m_indices], dtype=np.complex128)
        else:
            F_b = np.broadcast_to(np.asarray(arr, dtype=np.complex128)[None, ...], (B,) + cplx_shape).copy()
        rho_b = (
            sp_fft.irfftn(F_b, s=grid.shape, axes=(1, 2, 3), workers=fft_workers)
            if need_rhosol else None
        )
        return F_b, rho_b
    # Real ASU array: (M, n_asu) or (n_asu,)
    if arr.ndim == 2:
        sub_asu = np.asarray(arr[m_indices], dtype=np.float64)
    else:
        sub_asu = np.broadcast_to(np.asarray(arr, dtype=np.float64)[None, :], (B, grid.n_asu))
    rho_b = np.stack([grid.asu_to_full_3d(sub_asu[b]) for b in range(B)], axis=0)
    F_b = sp_fft.rfftn(rho_b, axes=(1, 2, 3), workers=fft_workers)
    return F_b, (rho_b if need_rhosol else None)


def _oz_pauli_batch_fwd_python(spec: WaterFieldSpec, grid: ASUGrid, U_batch: np.ndarray,
                               logit_alpha, v_oz, w_tet, F_hbsol, m_indices,
                               need_grad: bool, fft_workers: int):
    """Exact pose-pure multi-step OZ + TetOZ + Pauli forward pass on a batch of `B` poses (zero cross-pose mixing)."""
    B, n_asu = U_batch.shape
    alpha = float(expit(logit_alpha)) if spec.use_langmuir else 0.0
    z0 = float(logit_alpha) if spec.use_langmuir else 0.0

    use_cond = bool(getattr(spec, 'use_cond_oz', False))
    if use_cond:
        s_open = _repulsive_open_indicator(U_batch)
        f_eff = 0.15 + 0.85 * (s_open / _COND_SIG_REF)
    else:
        s_open = None
        f_eff = None

    g0_b = _activate_g_from_U(U_batch, spec.use_langmuir, z0, alpha)
    g_cur = g0_b

    step_tape = []
    F_hbs_b = rho_sol_b = None
    if spec.use_oz:
        K_steps = max(1, int(spec.n_oz_steps))
        eta = 1.0 if K_steps == 1 else OZ_DAMP
        vox_mol = (float(grid.cell.volume) / float(grid.nvox)) * float(grid.n_bulk)
        xi_bulk = math.log(2.0) / 4.0

        if spec.use_tet_oz:
            w_frust, w_tcoop, w_nc, raw_bsol = [float(x) for x in w_tet]
            beta_sol = float(softplus(raw_bsol, beta=1.0))
            tk = grid.get_tet_kernels()
            F_hbs_b, rho_sol_b = _extract_pose_fhbs_batch(grid, F_hbsol, m_indices, need_grad, fft_workers)
        else:
            w_frust = w_tcoop = w_nc = beta_sol = 0.0
            tk = None

        c_bulk = 0.0
        if spec.zero_bulk_offset:
            c_bulk = xi_bulk * float(np.dot(v_oz, grid.oz_dc[:spec.n_oz]))
            if spec.use_tet_oz:
                c_bulk += w_frust * tk.A_frust_0 + w_tcoop * tk.T_coop_0 + w_nc * tk.sat_nc_0

        dU_cum = np.zeros((B, n_asu), dtype=np.float64)
        W_hat = np.tensordot(v_oz, grid.oz_kernels[:spec.n_oz], axes=(0, 0))
        for _s in range(K_steps):
            g_in = g_cur
            if use_cond:
                xi_asu = f_eff * softplus((g_in / f_eff) - 1.0, beta=4.0)
            else:
                xi_asu = softplus(g_in - 1.0, beta=4.0)
            xi_3d = np.stack([grid.asu_to_full_3d(xi_asu[b]) for b in range(B)], axis=0)
            F_xi = sp_fft.rfftn(xi_3d, axes=(1, 2, 3), workers=fft_workers)
            dU_step_3d = sp_fft.irfftn(
                W_hat[None, ...] * F_xi, s=grid.shape, axes=(1, 2, 3), workers=fft_workers
            )

            tet_cache = None
            if spec.use_tet_oz:
                F_hb = beta_sol * F_hbs_b + vox_mol * F_xi
                Nc = sp_fft.irfftn(tk.K0[None, ...] * F_hb, s=grid.shape, axes=(1, 2, 3), workers=fft_workers)
                J1 = sp_fft.irfftn(tk.K1[None, ...] * F_hb[:, None, ...], s=grid.shape, axes=(2, 3, 4), workers=fft_workers)
                Q2 = sp_fft.irfftn(tk.K2[None, ...] * F_hb[:, None, ...], s=grid.shape, axes=(2, 3, 4), workers=fft_workers)

                j1_sq = np.sum(J1 * J1, axis=1)
                q2_sq = np.sum(Q2 * Q2, axis=1)
                num_f = q2_sq + (2.0 / 3.0) * j1_sq
                den_f = 1.0 + Nc * Nc
                A_frust = num_f / den_f

                nc2 = Nc * Nc
                den_c = 1.0 + 0.25 * nc2
                sat_nc = nc2 / den_c
                exp_af = np.exp(-2.0 * A_frust)
                T_coop = sat_nc * exp_af

                dU_step_3d = dU_step_3d + w_frust * A_frust + w_tcoop * T_coop + w_nc * sat_nc
                if need_grad:
                    tet_cache = (Nc, J1, Q2, den_f, A_frust, den_c, sat_nc, exp_af, T_coop)

            if spec.zero_bulk_offset:
                dU_step_3d = dU_step_3d - c_bulk

            dU_step_asu = np.stack([grid.full_3d_to_asu_mean(dU_step_3d[b]) for b in range(B)], axis=0)
            dU_cum_next = (1.0 - eta) * dU_cum + eta * dU_step_asu
            U_tot_next = U_batch + dU_cum_next
            g_next = _activate_g_from_U(U_tot_next, spec.use_langmuir, z0, alpha)

            if need_grad:
                step_tape.append((g_in, F_xi, tet_cache, U_tot_next, g_next))

            dU_cum = dU_cum_next
            g_cur = g_next

    g_raw = g_cur
    cav_cache = None
    if spec.use_pauli_cap:
        K_cav, K_cav_conj, n_cav_bulk = grid.get_cavity_kernel()
        vox_mol = (float(grid.cell.volume) / float(grid.nvox)) * float(grid.n_bulk)
        g_cav_in = (g_raw / f_eff) if use_cond else g_raw
        cav_3d_in = np.stack([vox_mol * grid.asu_to_full_3d(g_cav_in[b]) for b in range(B)], axis=0)
        n_cav_3d = sp_fft.irfftn(
            K_cav[None, ...] * sp_fft.rfftn(cav_3d_in, axes=(1, 2, 3), workers=fft_workers),
            s=grid.shape, axes=(1, 2, 3), workers=fft_workers,
        )
        n_cav_asu = np.stack([grid.full_3d_to_asu_mean(n_cav_3d[b]) for b in range(B)], axis=0)
        c_cap_0 = float(softplus(n_cav_bulk - N_CAV_MAX, beta=BETA_CAV))
        D_cav = 1.0 + softplus(n_cav_asu - N_CAV_MAX, beta=BETA_CAV) - c_cap_0
        inv_D = 1.0 / D_cav
        gO_b = g_raw * inv_D
        if need_grad:
            cav_cache = (g_raw, n_cav_asu, inv_D, K_cav_conj, vox_mol)
    else:
        gO_b = g_raw

    cond_cache = (s_open, f_eff, g_raw) if (need_grad and use_cond) else None
    batch_tape = (g0_b, alpha, step_tape, cav_cache, rho_sol_b, cond_cache) if need_grad else None
    return gO_b, batch_tape


def _oz_pauli_batch_bwd_python(spec: WaterFieldSpec, grid: ASUGrid, U_batch: np.ndarray,
                               v_oz, w_tet, batch_tape, dL_dgO_b: np.ndarray, w_fft: int):
    """Exact reverse-mode pullback of `_oz_pauli_batch_fwd_python` for `B` poses."""
    g0_b, alpha, step_tape, cav_cache, rho_sol_b, cond_cache = batch_tape
    B, n_asu = U_batch.shape
    use_cond = (cond_cache is not None)
    if use_cond:
        s_open, f_eff, g_raw_c = cond_cache
        dL_df_eff = np.zeros((B, n_asu), dtype=np.float64)
    else:
        s_open = f_eff = g_raw_c = dL_df_eff = None

    dL_dg_cur = np.asarray(dL_dgO_b, dtype=np.float64)
    if spec.use_pauli_cap and cav_cache is not None:
        g_raw, n_cav_asu, inv_D, K_cav_conj, vox_mol_c = cav_cache
        dL_dgraw = dL_dg_cur * inv_D
        dL_dDcav = -(dL_dg_cur * g_raw) * (inv_D * inv_D)
        dL_dncav_asu = dL_dDcav * expit(BETA_CAV * (n_cav_asu - N_CAV_MAX))
        dL_dncav_3d = np.stack([grid.asu_to_full_3d(dL_dncav_asu[b] / grid.orbit_mult) for b in range(B)], axis=0)
        dL_dgraw_3d = vox_mol_c * sp_fft.irfftn(
            K_cav_conj[None, ...] * sp_fft.rfftn(dL_dncav_3d, axes=(1, 2, 3), workers=w_fft),
            s=grid.shape, axes=(1, 2, 3), workers=w_fft,
        )
        dL_dgcav = np.stack([grid.full_3d_to_asu_grad(dL_dgraw_3d[b]) for b in range(B)], axis=0)
        if use_cond:
            dL_dgraw_add = dL_dgcav / f_eff
            dL_df_eff += -dL_dgcav * (g_raw_c / (f_eff * f_eff))
        else:
            dL_dgraw_add = dL_dgcav
        dL_dg_cur = dL_dgraw + dL_dgraw_add

    dL_dUsol = np.zeros_like(U_batch, dtype=np.float64)
    grad_logit_alpha = 0.0
    grad_voz = np.zeros(spec.n_oz, dtype=np.float64)
    grad_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None

    if spec.use_oz:
        K_steps = len(step_tape)
        eta = 1.0 if K_steps == 1 else OZ_DAMP
        vox_mol = (float(grid.cell.volume) / float(grid.nvox)) * float(grid.n_bulk)
        xi_bulk = math.log(2.0) / 4.0
        W_hat = np.tensordot(v_oz, grid.oz_kernels[:spec.n_oz], axes=(0, 0))

        if spec.use_tet_oz:
            w_frust, w_tcoop, w_nc, raw_bsol = [float(x) for x in w_tet]
            dsig_bsol = float(expit(raw_bsol))
            tk = grid.get_tet_kernels()
        else:
            w_frust = w_tcoop = w_nc = dsig_bsol = 0.0
            tk = None

        n2_g = int(grid.shape[2])
        w_rfft = np.full(n2_g // 2 + 1, 2.0 / float(grid.nvox), dtype=np.float64)
        w_rfft[0] = 1.0 / float(grid.nvox)
        if n2_g % 2 == 0:
            w_rfft[-1] = 1.0 / float(grid.nvox)

        dL_ddU_cum_next = np.zeros((B, n_asu), dtype=np.float64)
        for s in range(K_steps - 1, -1, -1):
            g_in, F_xi, tet_cache, U_tot_s, g_m_s = step_tape[s]
            dg_dU, dg_dz = _dg_dU_and_dz0(g_m_s, U_tot_s, spec.use_langmuir, alpha)
            dL_dUtot_s = dL_dg_cur * dg_dU
            if spec.use_langmuir:
                grad_logit_alpha += float(np.sum(dL_dg_cur * dg_dz))
            dL_dUsol += dL_dUtot_s

            dL_ddU_cum_s = dL_ddU_cum_next + dL_dUtot_s
            dL_ddU_step_asu = eta * dL_ddU_cum_s
            dL_ddU_cum_prev = (1.0 - eta) * dL_ddU_cum_s

            G3 = np.stack([grid.asu_to_full_3d(dL_ddU_step_asu[b] / grid.orbit_mult) for b in range(B)], axis=0)
            sum_G3 = float(np.sum(G3)) if spec.zero_bulk_offset else 0.0

            F_G3 = sp_fft.rfftn(G3, axes=(1, 2, 3), workers=w_fft)
            re_prod = np.sum(F_G3.real * F_xi.real + F_G3.imag * F_xi.imag, axis=0)
            grad_voz += np.tensordot(
                grid.oz_kernels[:spec.n_oz], re_prod * w_rfft[None, None, :], axes=((1, 2, 3), (0, 1, 2))
            )
            if spec.zero_bulk_offset:
                grad_voz -= sum_G3 * xi_bulk * grid.oz_dc[:spec.n_oz]

            dL_dxi_3d = sp_fft.irfftn(W_hat[None, ...] * F_G3, s=grid.shape, axes=(1, 2, 3), workers=w_fft)

            if spec.use_tet_oz:
                Nc, J1, Q2, den_f, A_frust, den_c, sat_nc, exp_af, T_coop = tet_cache
                grad_wtet[0] += float(np.sum(G3 * A_frust)) - (sum_G3 * tk.A_frust_0 if spec.zero_bulk_offset else 0.0)
                grad_wtet[1] += float(np.sum(G3 * T_coop)) - (sum_G3 * tk.T_coop_0 if spec.zero_bulk_offset else 0.0)
                grad_wtet[2] += float(np.sum(G3 * sat_nc)) - (sum_G3 * tk.sat_nc_0 if spec.zero_bulk_offset else 0.0)

                dG_dA = G3 * (w_frust - 2.0 * w_tcoop * T_coop)
                dG_dsat = G3 * (w_tcoop * exp_af + w_nc)
                inv_denf = 1.0 / den_f
                dG_dnum = dG_dA * inv_denf
                dsat_dNc = (2.0 * Nc) / (den_c * den_c)
                dG_dNc = dG_dsat * dsat_dNc - dG_dA * (2.0 * Nc * A_frust * inv_denf)

                F_adj_hb = tk.K0_conj[None, ...] * sp_fft.rfftn(dG_dNc, axes=(1, 2, 3), workers=w_fft)
                dG_dJ1 = (4.0 / 3.0) * dG_dnum[:, None, ...] * J1
                F_adj_hb = F_adj_hb + np.sum(
                    tk.K1_conj[None, ...] * sp_fft.rfftn(dG_dJ1, axes=(2, 3, 4), workers=w_fft), axis=1
                )
                dG_dQ2 = 2.0 * dG_dnum[:, None, ...] * Q2
                F_adj_hb = F_adj_hb + np.sum(
                    tk.K2_conj[None, ...] * sp_fft.rfftn(dG_dQ2, axes=(2, 3, 4), workers=w_fft), axis=1
                )

                dL_drho_hb_3d = sp_fft.irfftn(F_adj_hb, s=grid.shape, axes=(1, 2, 3), workers=w_fft)
                dL_dxi_3d = dL_dxi_3d + vox_mol * dL_drho_hb_3d
                if rho_sol_b is not None:
                    grad_wtet[3] += dsig_bsol * float(np.sum(dL_drho_hb_3d * rho_sol_b))

            dL_dxi_asu = np.stack([grid.full_3d_to_asu_grad(dL_dxi_3d[b]) for b in range(B)], axis=0)
            if use_cond:
                g_cond_s = g_in / f_eff
                sig4 = expit(4.0 * (g_cond_s - 1.0))
                sp_s = softplus(g_cond_s - 1.0, beta=4.0)
                dL_dg_cur = dL_dxi_asu * sig4
                dL_df_eff += dL_dxi_asu * (sp_s - sig4 * g_cond_s)
            else:
                dL_dg_cur = dL_dxi_asu * expit(4.0 * (g_in - 1.0))
            dL_ddU_cum_next = dL_ddU_cum_prev

    dg0_dU, dg0_dz = _dg_dU_and_dz0(g0_b, U_batch, spec.use_langmuir, alpha)
    dL_dUsol += dL_dg_cur * dg0_dU
    if spec.use_langmuir:
        grad_logit_alpha += float(np.sum(dL_dg_cur * dg0_dz))

    if use_cond:
        u_pos = np.maximum(U_batch, 0.0)
        u2 = u_pos * u_pos
        dpsi_dU = u_pos * (u2 + 2.0) / ((u2 + 1.0) * np.sqrt(u2 + 1.0))
        gamma_f = 0.85 / (_COND_SIG_REF * _COND_W0)
        dL_dUsol += (-gamma_f * dL_df_eff) * (s_open * (1.0 - s_open) * dpsi_dU)

    return dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet


def _dedup_pose_groups(U_sol: np.ndarray, F_hbsol, use_tet: bool):
    """Find exact duplicate poses (`0.0` ULP identical `U_sol[m]` and `F_hbsol[m]`) to avoid redundant FFTs."""
    M = int(U_sol.shape[0])
    if M <= 1:
        return [0], [[0]]
    fh_arr = np.asarray(F_hbsol) if (use_tet and F_hbsol is not None) else None
    per_pose_fh = (fh_arr is not None and ((np.iscomplexobj(fh_arr) and fh_arr.ndim == 4) or (not np.iscomplexobj(fh_arr) and fh_arr.ndim == 2)))

    reps = []
    groups = []
    buckets = {}
    for m in range(M):
        um = U_sol[m]
        sig = (float(um[0]), float(um[len(um) // 2]), float(um[-1]), round(float(np.sum(um)), 6))
        if per_pose_fh:
            fm = fh_arr[m].ravel()
            sig = sig + (float(np.real(fm[0])), float(np.real(fm[-1])), round(float(np.real(np.sum(fm))), 6))
        matched = False
        for g_idx in buckets.get(sig, ()):
            r = reps[g_idx]
            if np.array_equal(um, U_sol[r]) and (not per_pose_fh or np.array_equal(fh_arr[m], fh_arr[r])):
                groups[g_idx].append(m)
                matched = True
                break
        if not matched:
            g_idx = len(reps)
            reps.append(m)
            groups.append([m])
            buckets.setdefault(sig, []).append(g_idx)
    return reps, groups


def _run_oz_and_pauli_forward(spec: WaterFieldSpec, grid: ASUGrid, U_sol, mw, logit_alpha,
                              v_oz, w_tet, F_hbsol, need_grad: bool = False, fft_workers: int = 1):
    """Pose-pure multi-step OZ + tetrahedral 3-body closure + zero-bulk-offset + Rosenfeld 0D cavity cap.

    Evaluates each pose `m` independently (`Ensemble({M_m, w_m}) === sum_m w_m SinglePose(M_m)` to `< 1e-15`),
    eliminating ghost cross-conformer OZ repulsion, Pauli suppression, and TetOZ dilution.
    """
    bk = get_backend()
    if bk != 'python':
        return accel_oz_pauli_forward(
            spec, grid, U_sol, mw, logit_alpha, v_oz, w_tet, F_hbsol, need_grad, fft_workers, bk
        )

    U_arr = np.asarray(U_sol, dtype=np.float64)
    mw_arr = np.asarray(mw, dtype=np.float64)
    M, n_asu = U_arr.shape
    has_tet = bool(spec.use_oz and spec.use_tet_oz)
    chunk = 4 if has_tet else 8
    direct_cap = 4 if has_tet else 32

    if not need_grad:
        reps, groups = _dedup_pose_groups(U_arr, F_hbsol, has_tet)
        gO_m = np.empty((M, n_asu), dtype=np.float64)
        for i0 in range(0, len(reps), chunk):
            sub_reps = np.asarray(reps[i0:i0 + chunk], dtype=np.intp)
            gO_sub, _ = _oz_pauli_batch_fwd_python(
                spec, grid, U_arr[sub_reps], logit_alpha, v_oz, w_tet, F_hbsol, sub_reps,
                need_grad=False, fft_workers=fft_workers,
            )
            for loc_i, g_idx in enumerate(range(i0, i0 + len(sub_reps))):
                for m_dst in groups[g_idx]:
                    gO_m[m_dst] = gO_sub[loc_i]
        return gO_m, mw_arr @ gO_m, None

    if M <= direct_cap:
        idx_all = np.arange(M, dtype=np.intp)
        gO_m, btape = _oz_pauli_batch_fwd_python(
            spec, grid, U_arr, logit_alpha, v_oz, w_tet, F_hbsol, idx_all,
            need_grad=True, fft_workers=fft_workers,
        )
        return gO_m, mw_arr @ gO_m, ('py_direct', btape)

    # Exact chunked gradient checkpointing for M > 4 (bounds peak 3D FFT RAM regardless of M)
    gO_m = np.empty((M, n_asu), dtype=np.float64)
    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        idx_c = np.arange(m0, m1, dtype=np.intp)
        gO_m[m0:m1], _ = _oz_pauli_batch_fwd_python(
            spec, grid, U_arr[m0:m1], logit_alpha, v_oz, w_tet, F_hbsol, idx_c,
            need_grad=False, fft_workers=fft_workers,
        )
    return gO_m, mw_arr @ gO_m, ('py_ckpt', logit_alpha, F_hbsol, chunk)


def _pullback_oz_and_pauli_to_Usol(spec: WaterFieldSpec, grid: ASUGrid, mw: np.ndarray,
                                   U_sol: np.ndarray, v_oz, w_tet, tape, dL_dgO_m: np.ndarray, w_fft: int = 1):
    """Exact reverse-mode pullback of pose-pure `_run_oz_and_pauli_forward`."""
    bk = get_backend()
    if bk != 'python' and not (isinstance(tape, tuple) and len(tape) >= 2 and str(tape[0]).startswith('py_')):
        return accel_oz_pauli_backward(spec, grid, mw, U_sol, v_oz, w_tet, tape, dL_dgO_m, w_fft, bk)

    U_arr = np.asarray(U_sol, dtype=np.float64)
    dg_arr = np.asarray(dL_dgO_m, dtype=np.float64)
    M = int(U_arr.shape[0])

    if isinstance(tape, tuple) and tape[0] == 'py_direct':
        return _oz_pauli_batch_bwd_python(spec, grid, U_arr, v_oz, w_tet, tape[1], dg_arr, w_fft)

    _, logit_alpha, F_hbsol, chunk = tape
    dL_dUsol = np.empty_like(U_arr, dtype=np.float64)
    grad_logit_alpha = 0.0
    grad_voz = np.zeros(spec.n_oz, dtype=np.float64)
    grad_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None

    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        idx_c = np.arange(m0, m1, dtype=np.intp)
        _, btape = _oz_pauli_batch_fwd_python(
            spec, grid, U_arr[m0:m1], logit_alpha, v_oz, w_tet, F_hbsol, idx_c,
            need_grad=True, fft_workers=w_fft,
        )
        du_c, ga_c, gv_c, gw_c = _oz_pauli_batch_bwd_python(
            spec, grid, U_arr[m0:m1], v_oz, w_tet, btape, dg_arr[m0:m1], w_fft
        )
        dL_dUsol[m0:m1] = du_c
        grad_logit_alpha += ga_c
        grad_voz += gv_c
        if grad_wtet is not None and gw_c is not None:
            grad_wtet += gw_c

    return dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet


def compute_pmf_density_with_pullback(spec: WaterFieldSpec, ds, theta, ds_index=0,
                                      need_grad=True, use_f32_blas=True):
    """Evaluate per-conformer `(gO_m, gH_m, scale_k)` and exact reverse-mode pullback to `theta`."""
    w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, w_cage, _, log_k = spec.unpack_ext(theta)
    grid = ds.grid
    M = ds.M
    n_asu = grid.n_asu
    mw = ds.mw
    w_fft = parse_omp_threads(default=4, cap=8)

    if getattr(ds, 'Phi_O_flat', None) is not None:
        PhiO = ds.Phi_O_flat if ds.Phi_O_flat.shape[1] == spec.n_pmf else ds.Phi_O_flat[:, :spec.n_pmf]
        U_sol = (PhiO @ w_pmf).reshape(M, n_asu)
    elif use_f32_blas and getattr(ds, 'Phi_O_2d_f32', None) is not None:
        PhiO32 = ds.Phi_O_2d_f32 if ds.Phi_O_2d_f32.shape[1] == spec.n_pmf else ds.Phi_O_2d_f32[:, :spec.n_pmf]
        U_sol = (PhiO32 @ w_pmf.astype(np.float32)).reshape(M, n_asu).astype(np.float64)
    else:
        U_sol = np.empty((M, n_asu), dtype=np.float64)
        for m in range(M):
            U_sol[m] = ds.Phi_O_f32[m, :, :spec.n_pmf].astype(np.float64) @ w_pmf

    E2d = getattr(ds, 'E_feats_2d', None)
    if spec.use_epol and E2d is not None and w_epol is not None:
        U_sol = U_sol + (E2d @ w_epol).reshape(M, n_asu)

    C2d = getattr(ds, 'Cage_feats_2d', None)
    if spec.use_cage and w_cage is not None:
        if C2d is not None:
            U_sol = U_sol + (C2d @ w_cage).reshape(M, n_asu)
        else:
            warnings.warn(
                "WaterFieldSpec.use_cage=True evaluated without Cage_feats_2d on DatasetBundle; "
                "pass include_cage=True to build_asu_features / fast_build_asu_and_mobility.",
                RuntimeWarning,
                stacklevel=2,
            )

    F_hbsol = getattr(ds, 'F_hbsol', None)
    gO_m, _, tape = _run_oz_and_pauli_forward(
        spec, grid, U_sol, mw, logit_alpha, v_oz, w_tet, F_hbsol, need_grad=need_grad, fft_workers=w_fft
    )

    has_hpol = spec.use_hpol and w_hpol is not None and (
        getattr(ds, 'Phi_H_flat', None) is not None or getattr(ds, 'Phi_H_f32', None) is not None
    )
    if has_hpol:
        if getattr(ds, 'Phi_H_flat', None) is not None:
            raw_h = (ds.Phi_H_flat @ w_hpol).reshape(M, n_asu)
        elif use_f32_blas and getattr(ds, 'Phi_H_2d_f32', None) is not None:
            raw_h = (ds.Phi_H_2d_f32 @ w_hpol.astype(np.float32)).reshape(M, n_asu).astype(np.float64)
        else:
            raw_h = np.empty((M, n_asu), dtype=np.float64)
            for m in range(M):
                raw_h[m] = ds.Phi_H_f32[m].astype(np.float64) @ w_hpol
        th_h = np.tanh(raw_h)
        gH_m = ds.steric_H_64 * th_h
    else:
        th_h = None
        gH_m = None

    scale_k = float(np.exp(log_k[ds_index])) if (spec.fit_box_scale and log_k is not None) else 1.0
    if not need_grad:
        return gO_m, gH_m, scale_k, None

    def pullback_theta(dL_dgO_m, dL_dgH_m=None, dL_dlogk=0.0):
        grad_theta = np.zeros_like(theta)
        if spec.fit_box_scale:
            grad_theta[-spec.n_scale + ds_index] = float(dL_dlogk)

        if has_hpol and dL_dgH_m is not None:
            dL_draw = dL_dgH_m * ds.steric_H_64 * (1.0 - th_h ** 2)
            i0 = spec.n_pmf + spec.n_alpha + spec.n_oz + spec.n_tet + spec.n_epol
            if getattr(ds, 'Phi_H_flat', None) is not None:
                grad_theta[i0:i0 + spec.n_hpol] = dL_draw.ravel() @ ds.Phi_H_flat
            elif use_f32_blas and getattr(ds, 'Phi_H_2d_f32', None) is not None:
                grad_theta[i0:i0 + spec.n_hpol] = (dL_draw.ravel().astype(np.float32) @ ds.Phi_H_2d_f32).astype(np.float64)
            else:
                acc_h = np.zeros(spec.n_hpol, dtype=np.float64)
                for m in range(M):
                    acc_h += dL_draw[m] @ ds.Phi_H_f32[m].astype(np.float64)
                grad_theta[i0:i0 + spec.n_hpol] = acc_h

        dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet = _pullback_oz_and_pauli_to_Usol(
            spec, grid, mw, U_sol, v_oz, w_tet, tape, dL_dgO_m, w_fft=w_fft
        )

        if getattr(ds, 'Phi_O_flat', None) is not None:
            PhiO = ds.Phi_O_flat if ds.Phi_O_flat.shape[1] == spec.n_pmf else ds.Phi_O_flat[:, :spec.n_pmf]
            grad_theta[:spec.n_pmf] = dL_dUsol.ravel() @ PhiO
        elif use_f32_blas and getattr(ds, 'Phi_O_2d_f32', None) is not None:
            PhiO32 = ds.Phi_O_2d_f32 if ds.Phi_O_2d_f32.shape[1] == spec.n_pmf else ds.Phi_O_2d_f32[:, :spec.n_pmf]
            grad_theta[:spec.n_pmf] = (dL_dUsol.ravel().astype(np.float32) @ PhiO32).astype(np.float64)
        else:
            acc_o = np.zeros(spec.n_pmf, dtype=np.float64)
            for m in range(M):
                acc_o += dL_dUsol[m] @ ds.Phi_O_f32[m, :, :spec.n_pmf].astype(np.float64)
            grad_theta[:spec.n_pmf] = acc_o

        idx = spec.n_pmf
        if spec.use_langmuir:
            grad_theta[idx] = grad_logit_alpha
            idx += 1
        if spec.use_oz:
            grad_theta[idx:idx + spec.n_oz] = grad_voz
            idx += spec.n_oz
        if spec.use_tet_oz:
            grad_theta[idx:idx + 4] = grad_wtet
            idx += 4
        if spec.use_epol:
            if E2d is not None:
                grad_theta[idx:idx + 3] = dL_dUsol.ravel() @ E2d
            idx += 3
        if spec.use_hpol:
            idx += spec.n_hpol
        if spec.use_cage:
            if C2d is not None:
                grad_theta[idx:idx + spec.n_cage] = dL_dUsol.ravel() @ C2d
            idx += spec.n_cage

        return grad_theta

    return gO_m, gH_m, scale_k, pullback_theta


def forward_direct(spec: WaterFieldSpec, grid: ASUGrid, members, member_weights, theta, B_map: float = 5.0,
                   return_per_member: bool = False, charges=None, return_aux: bool = False):
    """Memory-lean, zero-feature-tensor forward evaluation `(g_hat_asu, gO_bar_asu)` for inference (`surfnturf predict`)."""
    w_pmf, logit_alpha, v_oz, w_tet, w_epol, w_hpol, w_cage, psi_bintr, _ = spec.unpack_ext(theta)
    M = len(members)
    n_asu = grid.n_asu
    mw = np.asarray(member_weights, dtype=np.float64)
    mw = mw / mw.sum()
    two_type = (spec.n_types == 2)
    w_fft = parse_omp_threads(default=4, cap=8)

    W_pmf_pad = np.zeros((spec.n_types, N_KNOTS + 3), dtype=np.float64)
    W_pmf_pad[:, :N_KNOTS] = w_pmf.reshape(spec.n_types, N_KNOTS)

    include_hpol = bool(spec.use_hpol and w_hpol is not None)
    need_per_m_h = bool(return_per_member or (spec.use_blur and spec.use_bintr and psi_bintr is not None))
    if include_hpol:
        W_h_pad = np.zeros((len(ACCEPTOR_TYPES), N_HKNOTS + 3), dtype=np.float64)
        W_h_pad[:, :N_HKNOTS] = w_hpol.reshape(len(ACCEPTOR_TYPES), N_HKNOTS)
        gH_m = np.zeros((M, n_asu), dtype=np.float64) if need_per_m_h else None
        gH_bar = np.zeros(n_asu, dtype=np.float64)
    else:
        W_h_pad = None
        gH_m = None
        gH_bar = None

    include_epol = bool(spec.use_epol and w_epol is not None)
    need_cp = bool(spec.use_cage or spec.use_bintr or return_aux)
    pts = grid.asu_xyz
    bk = get_backend()
    use_accel_pmf = (bk != 'python' and int(spec.n_types) <= MAX_ACCEL_TYPES)
    tree_grid = cKDTree(pts) if (not use_accel_pmf) else None
    vox_vol = float(grid.cell.volume) / float(grid.nvox)

    def _eval_atom_subset(xyz_sub, typ_sub, q_sub=None, d_sub=None):
        u_vec = np.zeros(n_asu, dtype=np.float64)
        lst_vec = np.zeros(n_asu, dtype=np.float64) if include_hpol else None
        rh_vec = np.zeros(n_asu, dtype=np.float64) if include_hpol else None
        hb_vec = np.zeros(n_asu, dtype=np.float64) if spec.use_tet_oz else None
        ep_tup = (
            np.zeros(n_asu), np.zeros(n_asu), np.zeros(n_asu), np.zeros(n_asu), np.zeros(n_asu)
        ) if include_epol else None
        cp_tup = _zero_cage_pin_additive(n_asu) if need_cp else None

        if len(xyz_sub) == 0:
            return u_vec, lst_vec, rh_vec, hb_vec, ep_tup, cp_tup

        if spec.n_types == 10 and np.any(typ_sub >= 10):
            keep = typ_sub < 10
            xyz_use, typ_use = xyz_sub[keep], typ_sub[keep]
            d_use = d_sub[keep] if d_sub is not None else None
        else:
            xyz_use, typ_use = xyz_sub, typ_sub
            d_use = d_sub

        SX, Si = grid.sym_expand(xyz_use, cutoff_A=R_CUT, dedup_self=True)
        if len(SX) > 0:
            St = typ_use[Si]
            if use_accel_pmf:
                u_vec, lst_vec, rh_vec = accel_eval_pmf_direct(
                    grid, SX, St, int(spec.n_types), include_hpol, W_pmf_pad, W_h_pad, bk
                )
            else:
                chunk_sz = 256
                for c0 in range(0, len(SX), chunk_sz):
                    c1 = min(c0 + chunk_sz, len(SX))
                    SX_c = SX[c0:c1]
                    St_c = St[c0:c1]
                    nb = tree_grid.query_ball_point(SX_c, R_CUT, workers=w_fft)
                    lens = np.array([len(x) for x in nb], dtype=np.int32)
                    if lens.sum() == 0:
                        continue
                    ai = np.repeat(np.arange(len(SX_c), dtype=np.int32), lens)
                    pi = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb if len(x)])
                    d = np.linalg.norm(pts[pi] - SX_c[ai], axis=1)
                    ti = St_c[ai]

                    (k0, b0), (k1, b1), (k2, b2), (k3, b3) = _bspline_weights(d, R_MIN, DR, N_KNOTS)
                    u_pair = (
                        W_pmf_pad[ti, k0] * b0
                        + W_pmf_pad[ti, k1] * b1
                        + W_pmf_pad[ti, k2] * b2
                        + W_pmf_pad[ti, k3] * b3
                    )
                    u_vec += np.bincount(pi, weights=u_pair, minlength=n_asu)

                    if include_hpol:
                        real_m = np.ones_like(ti, dtype=bool) if two_type else (ti < 10)
                        if np.any(real_m):
                            pr, dr, tr = pi[real_m], d[real_m], ti[real_m]
                            is_h_atom = np.zeros_like(tr, dtype=bool) if two_type else ((tr == 4) | (tr == 5) | (tr == 8))
                            r_clash = np.where(is_h_atom, 1.25, 1.55)
                            close = dr < (r_clash + 0.80)
                            if np.any(close):
                                l_excl = -np.logaddexp(0.0, -(dr[close] - r_clash[close]) / 0.12)
                                lst_vec += np.bincount(pr[close], weights=l_excl, minlength=n_asu)
                            acc_mask = ((tr == 0) if two_type else ((tr == 0) | (tr == 1) | (tr == 2))) & (dr < RH_CUT)
                            if np.any(acc_mask):
                                pi_a, d_a, ti_a = pr[acc_mask], dr[acc_mask], tr[acc_mask]
                                (hk0, hb0), (hk1, hb1), (hk2, hb2), (hk3, hb3) = _bspline_weights(d_a, RH_MIN, DRH, N_HKNOTS)
                                h_pair = (
                                    W_h_pad[ti_a, hk0] * hb0
                                    + W_h_pad[ti_a, hk1] * hb1
                                    + W_h_pad[ti_a, hk2] * hb2
                                    + W_h_pad[ti_a, hk3] * hb3
                                )
                                rh_vec += np.bincount(pi_a, weights=h_pair, minlength=n_asu)

        if need_cp:
            cp_tup = _compute_cage_and_pin_additive(grid, tree_grid, xyz_use, typ_use, dir_sub=d_use, two_type=two_type)

        real_atoms = np.ones(len(typ_sub), dtype=bool) if two_type else (typ_sub < 10)
        xyz_r = xyz_sub[real_atoms]
        typ_r = typ_sub[real_atoms]

        if spec.use_tet_oz and len(xyz_r) > 0:
            pol_hv = (typ_r == 0) if two_type else ((typ_r == 0) | (typ_r == 1) | (typ_r == 2) | (typ_r == 3))
            if np.any(pol_hv):
                SP, _ = grid.sym_expand(xyz_r[pol_hv], cutoff_A=1.8, dedup_self=True)
                if len(SP) > 0:
                    if bk != 'python':
                        hb_vec = accel_eval_sol_hb(grid, SP, vox_vol, bk)
                    else:
                        nb_p = tree_grid.query_ball_point(SP, 1.5)
                        lp = np.array([len(x) for x in nb_p], dtype=np.int32)
                        if lp.sum() > 0:
                            ap = np.repeat(np.arange(len(SP), dtype=np.int32), lp)
                            pp = np.concatenate([np.asarray(x, dtype=np.int32) for x in nb_p if len(x)])
                            dp = np.linalg.norm(pts[pp] - SP[ap], axis=1)
                            sig_b = 0.40
                            norm_vox = vox_vol / ((2.0 * math.pi * sig_b * sig_b) ** 1.5)
                            hb_vec = np.bincount(pp, weights=norm_vox * np.exp(-0.5 * (dp / sig_b) ** 2), minlength=n_asu)

        if include_epol and len(xyz_r) > 0:
            if q_sub is not None and len(q_sub) == len(typ_sub):
                q_r = q_sub[real_atoms]
            elif q_sub is not None and len(q_sub) == len(xyz_r):
                q_r = q_sub
            else:
                q_r = _DEFAULT_CLASS_Q[np.clip(typ_r, 0, len(_DEFAULT_CLASS_Q) - 1)]
            ep_tup = _compute_epol_additive_terms(grid, tree_grid, xyz_r, typ_r, q_r)

        return u_vec, lst_vec, rh_vec, hb_vec, ep_tup, cp_tup

    if need_cp:
        dirs_list = [_extract_member_bond_dirs(x, t) for x, t in members]
        (com_xyz, com_typ, com_q, com_dir), diff_members = _partition_common_and_diff_members(
            members, charges=charges, dirs=dirs_list
        )
        u_com, lst_com, rh_com, hb_com, ep_com, cp_com = _eval_atom_subset(
            com_xyz, com_typ, (com_q if len(com_q) else None), com_dir
        )
    else:
        (com_xyz, com_typ, com_q), diff_members = _partition_common_and_diff_members(members, charges=charges)
        u_com, lst_com, rh_com, hb_com, ep_com, cp_com = _eval_atom_subset(
            com_xyz, com_typ, (com_q if len(com_q) else None), None
        )

    U_sol = np.empty((M, n_asu), dtype=np.float64)
    sol_hb_m = np.empty((M, n_asu), dtype=np.float64) if spec.use_tet_oz else None
    tpin_m = np.zeros((M, n_asu), dtype=np.float64) if need_cp else None
    pnear_m = np.zeros((M, n_asu), dtype=np.float64) if need_cp else None
    gcore_m = np.ones((M, n_asu), dtype=np.float64) if need_cp else None

    for m, diff_rec in enumerate(diff_members):
        if need_cp:
            xyz_d, typ_d, q_d, dir_d = diff_rec
        else:
            xyz_d, typ_d, q_d = diff_rec
            dir_d = None
        u_d, lst_d, rh_d, hb_d, ep_d, cp_d = _eval_atom_subset(xyz_d, typ_d, q_d, dir_d)
        U_sol[m] = u_com + u_d
        if include_epol:
            ef = _epol_features_from_additive(
                ep_com[0] + ep_d[0], ep_com[1] + ep_d[1], ep_com[2] + ep_d[2],
                ep_com[3] + ep_d[3], ep_com[4] + ep_d[4],
            )
            U_sol[m] += ef @ w_epol
        if need_cp:
            cf_m, tp_m, pn_m, gc_m = _cage_and_pin_from_additive(_add_cage_pin_tuples(cp_com, cp_d))
            if spec.use_cage and w_cage is not None:
                U_sol[m] += cf_m @ w_cage
            tpin_m[m] = tp_m
            pnear_m[m] = pn_m
            gcore_m[m] = gc_m
        if spec.use_tet_oz:
            sol_hb_m[m] = hb_com + hb_d
        if include_hpol:
            hm = np.exp(lst_com + lst_d) * np.tanh(rh_com + rh_d)
            if need_per_m_h:
                gH_m[m] = hm
            gH_bar += mw[m] * hm

    gO_m, gO_bar, _ = _run_oz_and_pauli_forward(
        spec, grid, U_sol, mw, logit_alpha, v_oz, w_tet, sol_hb_m, need_grad=False, fft_workers=w_fft
    )

    B_tot_m = None
    B_tot_asu = None
    rho_3d = None
    if spec.use_blur:
        if spec.use_bintr and psi_bintr is not None:
            rho_3d, B_tot_m, _ = _render_bintr_and_pullback(
                grid, gO_m, gH_m, tpin_m, pnear_m, psi_bintr, B_map,
                need_grad=False, fft_workers=w_fft, mw=mw,
            )
            B_tot_asu = np.sum((mw[:, None] * gO_m) * B_tot_m, axis=0) / np.maximum(gO_bar, 1e-8)
            g_hat = grid.full_3d_to_asu_mean(rho_3d) / RHO_BULK
        else:
            if bk != 'python':
                rho_3d, g_hat = accel_blur_single_b_fwd(grid, gO_bar, gH_bar, B_map, w_fft, bk)
            else:
                Kw, Kh = grid.water_kernel(B_map)
                gO_3d = grid.asu_to_full_3d(gO_bar)
                F_elec = Kw * sp_fft.rfftn(grid.n_bulk * gO_3d, axes=(0, 1, 2), workers=w_fft)
                if gH_bar is not None:
                    gH_3d = grid.asu_to_full_3d(gH_bar)
                    F_elec = F_elec + Kh * sp_fft.rfftn(grid.n_bulk * gH_3d, axes=(0, 1, 2), workers=w_fft)
                rho_3d = sp_fft.irfftn(F_elec, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
                g_hat = grid.full_3d_to_asu_mean(rho_3d) / RHO_BULK
    else:
        g_hat = gO_bar

    if return_aux:
        s_open = _repulsive_open_indicator(U_sol)
        f_open_asu = np.clip((mw @ s_open) / _COND_SIG_REF, 0.0, 1.0)
        gcore_bar = (mw @ gcore_m) if gcore_m is not None else f_open_asu
        solute_hv_m = []
        for x_m, t_m in members:
            if two_type:
                solute_hv_m.append(np.asarray(x_m, dtype=np.float64))
            else:
                hv_sel = (t_m < 10) & (t_m != 4) & (t_m != 5) & (t_m != 8)
                solute_hv_m.append(np.asarray(x_m[hv_sel], dtype=np.float64))
        aux = {
            'rho_3d': rho_3d,
            'gO_m': gO_m,
            's_open_m': s_open,
            'f_open_asu': f_open_asu,
            'gcore_asu': gcore_bar,
            'T_pin_asu': tpin_m,
            'P_near_asu': pnear_m,
            'B_tot_m': B_tot_m if B_tot_m is not None else np.full((M, n_asu), float(B_map), dtype=np.float64),
            'B_tot_asu': B_tot_asu if B_tot_asu is not None else np.full(n_asu, float(B_map), dtype=np.float64),
            'solute_hv_xyz_m': solute_hv_m,
            'member_weights': mw,
        }
        if return_per_member:
            return g_hat, gO_bar, gO_m, gH_m, aux
        return g_hat, gO_bar, aux

    if return_per_member:
        return g_hat, gO_bar, gO_m, gH_m
    return g_hat, gO_bar


def forward_and_grad(spec: WaterFieldSpec, ds: DatasetBundle, theta, ds_index=0,
                     loss_mode='l2', compute_grad=True, ext_dL_dghat=None, return_grad_B=False):
    """Evaluate predicted `g_hat` on ASU (and loss + exact analytical gradient w.r.t. `theta` and optionally `B_map`)."""
    grid = ds.grid
    mw = ds.mw
    _, _, _, _, _, _, _, psi_bintr, _ = spec.unpack_ext(theta)
    gO_m, gH_m, scale_k, pb_theta = compute_pmf_density_with_pullback(
        spec, ds, theta, ds_index=ds_index, need_grad=compute_grad, use_f32_blas=False
    )
    gO_bar = mw @ gO_m
    gH_bar = (mw @ gH_m) if gH_m is not None else None

    w_fft = parse_omp_threads(default=4, cap=8)
    pb_bintr = None
    if spec.use_blur:
        if spec.use_bintr and psi_bintr is not None:
            F_elec = None
            rho_3d, _, pb_bintr = _render_bintr_and_pullback(
                grid, gO_m, gH_m, getattr(ds, 'T_pin_asu', None), getattr(ds, 'P_near_asu', None),
                psi_bintr, ds.B_map, need_grad=compute_grad, fft_workers=w_fft, warn_missing=True, mw=mw,
            )
            g_hat_base = grid.full_3d_to_asu_mean(rho_3d) / RHO_BULK
        else:
            gO_3d = grid.asu_to_full_3d(gO_bar)
            F_elec = ds.Kw * sp_fft.rfftn(grid.n_bulk * gO_3d, axes=(0, 1, 2), workers=w_fft)
            if gH_bar is not None:
                gH_3d = grid.asu_to_full_3d(gH_bar)
                F_elec = F_elec + ds.Kh * sp_fft.rfftn(grid.n_bulk * gH_3d, axes=(0, 1, 2), workers=w_fft)
            rho_3d = sp_fft.irfftn(F_elec, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
            g_hat_base = grid.full_3d_to_asu_mean(rho_3d) / RHO_BULK
    else:
        F_elec = None
        g_hat_base = gO_bar
    g_hat = scale_k * g_hat_base

    if not compute_grad:
        return g_hat, gO_bar

    if ext_dL_dghat is not None:
        if callable(ext_dL_dghat):
            loss, dL_dghat = ext_dL_dghat(g_hat)
            loss = float(loss)
            dL_dghat = np.asarray(dL_dghat, dtype=np.float64)
        else:
            loss = 0.0
            dL_dghat = np.asarray(ext_dL_dghat, dtype=np.float64)
    else:
        w_asu = ds.weights_asu
        inv_w = 1.0 / ds.w_sum
        target = ds.g_asu
        if loss_mode == 'kl':
            eps = 1e-4
            rad = np.hypot(g_hat, eps)
            g_tilde = 0.5 * (g_hat + rad)
            dg_tilde = 0.5 * (1.0 + g_hat / rad)
            t_pos = np.maximum(target, 0.0)
            ref = np.where(t_pos > eps, t_pos * np.log(np.maximum(t_pos, eps)) - t_pos, 0.0)
            loss_vec = (g_tilde - t_pos * np.log(g_tilde)) + ref
            loss = float(np.sum(w_asu * loss_vec) * inv_w)
            dL_dghat = w_asu * inv_w * (1.0 - t_pos / g_tilde) * dg_tilde
        else:
            diff = g_hat - target
            loss = float(0.5 * np.sum(w_asu * (diff ** 2)) * inv_w)
            dL_dghat = w_asu * inv_w * diff

    dL_dlogk = float(np.sum(dL_dghat * g_hat))
    dL_dbase = dL_dghat * scale_k

    grad_psi_bintr = None
    dL_dgO_m = None
    dL_dgH_m = None
    if spec.use_blur:
        g_rho_3d = grid.asu_to_full_3d((dL_dbase / RHO_BULK) / grid.orbit_mult)
        F_grho = sp_fft.rfftn(g_rho_3d, axes=(0, 1, 2), workers=w_fft)
        if pb_bintr is not None:
            dL_dgO_m, dL_dgH_m, grad_psi_bintr, grad_B_bintr = pb_bintr(F_grho)
            grad_B = grad_B_bintr if return_grad_B else 0.0
        else:
            grad_gO_3d = grid.n_bulk * sp_fft.irfftn(ds.Kw * F_grho, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
            dL_dgO_bar = grid.full_3d_to_asu_grad(grad_gO_3d)
            if gH_bar is not None:
                grad_gH_3d = grid.n_bulk * sp_fft.irfftn(ds.Kh * F_grho, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
                dL_dgH_bar = grid.full_3d_to_asu_grad(grad_gH_3d)
            else:
                dL_dgH_bar = None
            if return_grad_B:
                nw = grid.shape[2]
                rfft_w = np.full(nw // 2 + 1, 2.0, dtype=np.float64)
                rfft_w[0] = 1.0
                if nw % 2 == 0:
                    rfft_w[-1] = 1.0
                grad_B = -float(np.sum(rfft_w * grid.stol2 * np.real(np.conj(F_grho) * F_elec))) / float(grid.nvox)
            else:
                grad_B = 0.0
            dL_dgO_m = np.outer(mw, dL_dgO_bar)
            dL_dgH_m = np.outer(mw, dL_dgH_bar) if dL_dgH_bar is not None else None
    else:
        dL_dgO_m = np.outer(mw, dL_dbase)
        dL_dgH_m = None
        grad_B = 0.0

    grad_theta = pb_theta(dL_dgO_m, dL_dgH_m, dL_dlogk)
    if grad_psi_bintr is not None and spec.use_bintr:
        i_bi = (
            spec.n_pmf + spec.n_alpha + spec.n_oz + spec.n_tet
            + spec.n_epol + spec.n_hpol + spec.n_cage
        )
        grad_theta[i_bi:i_bi + spec.n_bintr] = grad_psi_bintr

    if return_grad_B:
        return loss, grad_theta, grad_B, g_hat, gO_bar
    return loss, grad_theta, g_hat, gO_bar


def solv_to_fpart(solv_3d, cell_volume, hkl):
    """Direct FFT structure factors F_part(h) matching gemmi.transform_map_to_f_phi (+2*pi*i convention)."""
    bk = get_backend()
    if bk != 'python':
        return accel_solv_to_fpart(solv_3d, cell_volume, hkl, bk)
    nu, nv, nw = solv_3d.shape
    hkl = np.asarray(hkl, dtype=np.int64)
    F_grid = np.fft.ifftn(np.asarray(solv_3d, dtype=np.float64), axes=(0, 1, 2))
    out = float(cell_volume) * F_grid[hkl[:, 0] % nu, hkl[:, 1] % nv, hkl[:, 2] % nw]
    in_nyq = (
        (hkl[:, 0] >= -(nu // 2)) & (hkl[:, 0] <= (nu - 1) // 2) &
        (hkl[:, 1] >= -(nv // 2)) & (hkl[:, 1] <= (nv - 1) // 2) &
        (hkl[:, 2] >= -(nw // 2)) & (hkl[:, 2] <= (nw - 1) // 2)
    )
    if not np.all(in_nyq):
        out = np.where(in_nyq, out, 0.0 + 0.0j)
    return out


def fpart_grad_to_asu(grid: ASUGrid, g_hat, hkl, dL_dFpart, clamp_nonneg=True):
    """Exact adjoint of `solv_3d = maximum(asu_to_full_3d(g_hat) * RHO_BULK, 0) -> solv_to_fpart(...)`."""
    bk = get_backend()
    if bk != 'python':
        return accel_fpart_grad_to_asu(grid, g_hat, hkl, dL_dFpart, clamp_nonneg, RHO_BULK, bk)
    nu, nv, nw = grid.shape
    hkl = np.asarray(hkl, dtype=np.int64)
    in_nyq = (
        (hkl[:, 0] >= -(nu // 2)) & (hkl[:, 0] <= (nu - 1) // 2) &
        (hkl[:, 1] >= -(nv // 2)) & (hkl[:, 1] <= (nv - 1) // 2) &
        (hkl[:, 2] >= -(nw // 2)) & (hkl[:, 2] <= (nw - 1) // 2)
    )
    Q = np.zeros((nu, nv, nw), dtype=np.complex128)
    dF = np.asarray(dL_dFpart, dtype=np.complex128)
    if not np.all(in_nyq):
        hkl = hkl[in_nyq]
        dF = dF[in_nyq]
    np.add.at(Q, (hkl[:, 0] % nu, hkl[:, 1] % nv, hkl[:, 2] % nw), dF)
    dL_dsolv_3d = (float(grid.cell.volume) / float(grid.nvox)) * np.real(np.fft.fftn(Q, axes=(0, 1, 2)))
    if clamp_nonneg:
        rho_3d = grid.asu_to_full_3d(g_hat) * RHO_BULK
        dL_drho_3d = np.where(rho_3d > 0.0, dL_dsolv_3d, 0.0)
    else:
        dL_drho_3d = dL_dsolv_3d
    return grid.full_3d_to_asu_grad(dL_drho_3d) * RHO_BULK


def fpart_forward_and_grad(spec: WaterFieldSpec, ds: DatasetBundle, theta, B_map, hkl,
                           fpart_loss_and_grad_fn, ds_index=0, clamp_nonneg=True):
    """Single-pass reciprocal-space F_part evaluation + exact analytical backprop to (theta, B_map)."""
    grid = ds.grid
    B_val = float(B_map)
    if ds.B_map != B_val or ds.Kw is None:
        ds.B_map = B_val
        ds.Kw, ds.Kh = grid.water_kernel(B_val)

    saved_fpart = [None]

    def _asu_hook(g_hat):
        rho_3d = grid.asu_to_full_3d(g_hat) * RHO_BULK
        solv_3d = np.maximum(rho_3d, 0.0) if clamp_nonneg else rho_3d
        f_part = solv_to_fpart(solv_3d, grid.cell.volume, hkl)
        saved_fpart[0] = f_part
        loss_val, dL_dF = fpart_loss_and_grad_fn(f_part)
        dL_dghat = fpart_grad_to_asu(grid, g_hat, hkl, dL_dF, clamp_nonneg=clamp_nonneg)
        return loss_val, dL_dghat

    loss, grad_theta, grad_B, _, _ = forward_and_grad(
        spec, ds, theta, ds_index=ds_index, compute_grad=True,
        ext_dL_dghat=_asu_hook, return_grad_B=True
    )
    return loss, grad_theta, grad_B, saved_fpart[0]


def fit_kmask_per_bin(f_calc, f_part, k_tot, f_obs, work_mask, bin_idx, n_bins,
                      loss_type='l2', huber_delta=1.0, k_bounds=(0.0, 3.0), n_newton=8):
    """Variable-Projection per-bin k_mask >= 0 minimizing the exact work-set amplitude loss (dL / dk_mask = 0)."""
    k_min, k_max = float(k_bounds[0]), float(k_bounds[1])
    k_bins = np.zeros(n_bins, dtype=np.float64)
    grid_k = np.linspace(k_min, k_max, 61)
    eps_abs = 1e-12

    for b in range(n_bins):
        sel = work_mask & (bin_idx == b)
        if not np.any(sel):
            continue
        fc = f_calc[sel]
        fp = f_part[sel]
        kt = k_tot[sel]
        fo = f_obs[sel]

        fm_grid = kt[:, None] * (fc[:, None] + fp[:, None] * grid_k[None, :])
        res_grid = np.abs(fm_grid) - fo[:, None]
        if loss_type == 'huber':
            obj_grid = np.sum((huber_delta ** 2) * (np.sqrt(1.0 + (res_grid / huber_delta) ** 2) - 1.0), axis=0)
        else:
            obj_grid = 0.5 * np.sum(res_grid ** 2, axis=0)
        kb = float(grid_k[int(np.argmin(obj_grid))])

        for _ in range(n_newton):
            fm = kt * (fc + kb * fp)
            afm = np.maximum(np.abs(fm), eps_abs)
            u = fm / afm
            kt_fp = kt * fp
            d_afm = np.real(np.conj(u) * kt_fp)
            d2_afm = (np.abs(kt_fp) ** 2 - d_afm ** 2) / afm
            r = afm - fo
            if loss_type == 'huber':
                s = np.sqrt(1.0 + (r / huber_delta) ** 2)
                psi1 = r / s
                psi2 = 1.0 / (s ** 3)
            else:
                psi1 = r
                psi2 = np.ones_like(r)
            g1 = float(np.sum(psi1 * d_afm))
            h2 = float(np.sum(psi2 * (d_afm ** 2) + np.maximum(psi1, 0.0) * d2_afm))
            if abs(g1) < 1e-12 or h2 <= 0.0:
                break
            kb_new = float(np.clip(kb - g1 / h2, k_min, k_max))
            if abs(kb_new - kb) < 1e-12:
                kb = kb_new
                break
            kb = kb_new
        k_bins[b] = kb

    return k_bins, k_bins[bin_idx]


def smoothness_penalty_and_grad(spec: WaterFieldSpec, theta, lam_pmf=2e-3, lam_hpol=2e-3, lam_oz=1e-4, lam_extra=2e-4):
    """Second-difference spline curvature & L2 regularization across all active parameter blocks."""
    w_pmf, _, v_oz, w_tet, w_epol, w_hpol, w_cage, psi_bintr, _ = spec.unpack_ext(theta)
    grad = np.zeros_like(theta)
    pen = 0.0

    W = w_pmf.reshape(spec.n_types, N_KNOTS)
    Wp = np.hstack([W, np.zeros((spec.n_types, 1))])
    d2 = Wp[:, 2:] - 2.0 * Wp[:, 1:-1] + Wp[:, :-2]
    pen += 0.5 * lam_pmf * float(np.sum(d2 ** 2))
    gW = np.zeros_like(Wp)
    gW[:, :-2] += lam_pmf * d2
    gW[:, 1:-1] -= 2.0 * lam_pmf * d2
    gW[:, 2:] += lam_pmf * d2
    pen += 0.5 * lam_pmf * float(np.sum(W[:, -1] ** 2))
    gW[:, -2] += lam_pmf * W[:, -1]
    if spec.use_lp and spec.n_types > 10:
        pen += 0.5 * (0.25 * lam_pmf) * float(np.sum(W[10:] ** 2))
        gW[10:, :N_KNOTS] += (0.25 * lam_pmf) * W[10:]
    grad[:spec.n_pmf] = gW[:, :N_KNOTS].ravel()

    idx = spec.n_pmf + spec.n_alpha
    if spec.use_oz and v_oz is not None:
        pen += 0.5 * lam_oz * float(np.sum(v_oz ** 2))
        grad[idx:idx + spec.n_oz] = lam_oz * v_oz
        idx += spec.n_oz

    if spec.use_tet_oz and w_tet is not None:
        reg_t = np.array([w_tet[0], w_tet[1], w_tet[2], w_tet[3] - 0.50], dtype=np.float64)
        pen += 0.5 * lam_extra * float(np.sum(reg_t ** 2))
        grad[idx:idx + 4] = lam_extra * reg_t
        idx += 4

    if spec.use_epol and w_epol is not None:
        pen += 0.5 * lam_extra * float(np.sum(w_epol ** 2))
        grad[idx:idx + 3] = lam_extra * w_epol
        idx += 3

    if spec.use_hpol and w_hpol is not None:
        H = w_hpol.reshape(len(ACCEPTOR_TYPES), N_HKNOTS)
        Hp = np.hstack([H, np.zeros((len(ACCEPTOR_TYPES), 1))])
        dh2 = Hp[:, 2:] - 2.0 * Hp[:, 1:-1] + Hp[:, :-2]
        pen += 0.5 * lam_hpol * float(np.sum(dh2 ** 2) + 0.2 * np.sum(H ** 2))
        gH = np.zeros_like(Hp)
        gH[:, :-2] += lam_hpol * dh2
        gH[:, 1:-1] -= 2.0 * lam_hpol * dh2
        gH[:, 2:] += lam_hpol * dh2
        gH[:, :N_HKNOTS] += 0.2 * lam_hpol * H
        grad[idx:idx + spec.n_hpol] = gH[:, :N_HKNOTS].ravel()
        idx += spec.n_hpol

    if spec.use_cage and w_cage is not None:
        pen += 0.5 * lam_extra * float(np.sum(w_cage ** 2))
        grad[idx:idx + spec.n_cage] = lam_extra * w_cage
        idx += spec.n_cage

    if spec.use_bintr and psi_bintr is not None:
        reg_b = psi_bintr - np.array([-1.10, -0.10, -0.20], dtype=np.float64)
        pen += 0.5 * lam_extra * float(np.sum(reg_b ** 2))
        grad[idx:idx + spec.n_bintr] = lam_extra * reg_b
        idx += spec.n_bintr

    return pen, grad


def param_bounds(spec: WaterFieldSpec):
    """Physical box bounds for L-BFGS-B."""
    n_base = 2 if spec.n_types == 2 else min(10, spec.n_types)
    bounds = [(-6.0, 25.0)] * (n_base * N_KNOTS)
    if spec.use_lp and spec.n_types > 10:
        bounds.extend([(-5.0, 8.0)] * ((spec.n_types - 10) * N_KNOTS))
    if spec.use_langmuir:
        bounds.append((-6.5 if (spec.use_tet_oz or spec.use_pauli_cap) else -6.0, -0.8))
    if spec.use_oz:
        if spec.oz_phys_bounds and spec.n_oz >= 3:
            # 1.25 A and 1.90 A: repulsive oxygen hard-core exclusion moat (>= 0);
            # 2.80 A: attractive first water-water H-bond shell (<= 0).
            oz_b = [(0.0, 5.0), (0.0, 5.0), (-4.0, 0.0)]
            for _ in range(spec.n_oz - 3):
                oz_b.append((-4.0, 4.0))
            bounds.extend(oz_b)
        else:
            bounds.extend([(-5.0, 5.0)] * spec.n_oz)
    if spec.use_tet_oz:
        if spec.oz_phys_bounds:
            bounds.extend([(0.0, 4.0), (-4.0, 0.0), (-2.0, 0.5), (-3.0, 3.0)])
        else:
            bounds.extend([(0.0, 4.0), (-4.0, 0.5), (-2.0, 2.0), (-3.0, 3.0)])
    if spec.use_epol:
        bounds.extend([(-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)])
    if spec.use_hpol:
        bounds.extend([(-4.0, 4.0)] * spec.n_hpol)
    if spec.use_cage:
        bounds.extend([(-5.0, 1.0)] * spec.n_cage)
    if spec.use_bintr:
        bounds.extend([(-4.0, 3.0), (-3.5, 3.5), (-3.5, 3.5)])
    if spec.fit_box_scale:
        bounds.extend([(-0.35, 0.35)] * spec.n_scale)
    return bounds
