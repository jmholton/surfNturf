"""Verification suite for surfNturf Stage I (Cage + CondOZ + B_intr + HP loss + neg divots) and Stage II (Condense)."""
import math
import os
import tempfile
import unittest
import numpy as np
import gemmi
from scipy.spatial import cKDTree

from surfnturf.field import (
    CAGE_CUT,
    RHO_BULK,
    ASUGrid,
    DatasetBundle,
    WaterFieldSpec,
    _compute_cage_and_pin_additive,
    build_asu_features,
    compute_pmf_density_with_pullback,
    eval_bintr_asu_and_pullback,
    forward_and_grad,
    forward_direct,
    smoothness_penalty_and_grad,
    param_bounds,
)
from surfnturf.bmob import (
    MultiBRenderer,
    ReciprocalTarget,
    SlimDatasetBundle,
    fast_build_asu_and_mobility,
    multiB_fpart_loss_and_grad,
)
from surfnturf.chemfit import (
    ChemicalSiteBasis,
    CrystalChemAdapter,
    chem_loss_and_grad,
)
from surfnturf.condense import (
    condense_hydration_divots,
    eval_it92_water_radial,
    write_predicted_divots_pdb,
)
from surfnturf.divot import CrystalGridOps, WatershedDivotDict
from surfnturf.io import load_saved_spec_and_theta, save_spec_and_theta
from surfnturf.train import _make_voxel_plus_f000_loss


def _make_test_ensemble():
    """Two-conformer polar + cationic + hydrophobic pocket with explicit lone pairs."""
    # Conformer 0: C=O acceptor + LP_sp2, bidentate Arg-like N_don + 2 H_pos, C_sp3 wall
    xyz0 = np.array([
        [3.10, 4.20, 5.00],                 # C_sp2 (carbonyl C)
        [3.10, 4.20, 6.23],                 # O_carb (carbonyl O)
        [3.10 + 0.563, 4.20, 6.23 + 0.325], # LP_sp2 lobe 1 (d=0.65 A from O_carb)
        [3.10 - 0.563, 4.20, 6.23 + 0.325], # LP_sp2 lobe 2
        [6.80, 4.40, 7.20],                 # N_don
        [5.92, 4.40, 6.72],                 # H_pos 1 (d=1.00 A from N_don)
        [6.80, 5.28, 6.72],                 # H_pos 2 (d=1.00 A from N_don)
        [4.50, 6.90, 5.60],                 # O_neg
        [4.50, 2.10, 6.40],                 # C_sp3 hydrophobic wall
        [2.20, 2.30, 2.40],                 # C_sp3 core cluster
    ], dtype=np.float64)
    typ0 = np.array([6, 0, 10, 10, 3, 5, 5, 1, 7, 7], dtype=np.int32)

    # Conformer 1: shifted sidechain blocking part of cleft + hydroxyl donor H_pol
    xyz1 = xyz0.copy()
    xyz1[7] = [4.90, 6.10, 6.30]
    xyz1 = np.vstack([
        xyz1,
        [[3.80, 6.20, 8.40], [3.80, 5.35, 8.00]],  # O_hyd + H_pol
    ])
    typ1 = np.concatenate([typ0, np.array([2, 4], dtype=np.int32)])
    members = [(xyz0, typ0), (xyz1, typ1)]
    wts = np.array([0.60, 0.40], dtype=np.float64)
    bisos = [np.full(len(typ0), 11.0), np.full(len(typ1), 14.0)]
    return members, wts, bisos


class TestDivotPredictionUpgrades(unittest.TestCase):

    def test_cage_cond_oz_bintr_gradients_and_direct_equivalence(self):
        cell = gemmi.UnitCell(11.6, 12.2, 13.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (16, 16, 18), step=1)
        members, wts, _ = _make_test_ensemble()

        spec = WaterFieldSpec(
            n_types=13, use_langmuir=True, use_oz=True, use_hpol=True, use_blur=True,
            fit_box_scale=True, n_datasets=1, use_lp=True, use_tet_oz=True, n_oz_steps=4,
            use_pauli_cap=True, zero_bulk_offset=True,
            use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
        )
        rng = np.random.default_rng(20261125)
        theta = spec.init_params() + 0.08 * rng.standard_normal(spec.n_params)
        bnds = param_bounds(spec)
        theta = np.clip(theta, [b[0] + 0.02 for b in bnds], [b[1] - 0.02 for b in bnds])

        # Verify physical OZ bounds
        _, _, v_oz_chk, w_tet_chk, _, _, _, _, _ = spec.unpack_ext(theta)
        self.assertGreaterEqual(float(v_oz_chk[0]), 0.0)
        self.assertGreaterEqual(float(v_oz_chk[1]), 0.0)
        self.assertLessEqual(float(v_oz_chk[2]), 0.0)
        self.assertLessEqual(float(w_tet_chk[1]), 0.0)

        Phi_O, Phi_H, steric_H, extra = build_asu_features(
            grid, members, n_types=13, include_hpol=True, include_tet_oz=True,
            member_weights=wts, return_extra=True, include_cage=True, include_bintr=True, max_workers=1,
        )
        rng_t = np.random.default_rng(77)
        targ_3d = grid.asu_to_full_3d(np.clip(1.0 + 0.4 * rng_t.standard_normal(grid.n_asu), 0.05, 4.0)) * RHO_BULK
        ds = DatasetBundle(
            "t1", grid, targ_3d, B_map=5.5, Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H,
            member_weights=wts, F_hbsol=extra["F_hbsol"], E_feats=extra["E_feats"],
            Cage_feats=extra["Cage_feats"], T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )

        # 1. Exact equivalence between forward_direct (with M=2 common/diff partition) and forward_and_grad
        spec_noscale = WaterFieldSpec(
            n_types=13, use_langmuir=True, use_oz=True, use_hpol=True, use_blur=True,
            fit_box_scale=False, n_datasets=1, use_lp=True, use_tet_oz=True, n_oz_steps=4,
            use_pauli_cap=True, zero_bulk_offset=True,
            use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
        )
        th_ns = theta[:spec_noscale.n_params].copy()
        gh_fg, gO_fg = forward_and_grad(spec_noscale, ds, th_ns, compute_grad=False)
        gh_dir, gO_dir, aux = forward_direct(spec_noscale, grid, members, wts, th_ns, B_map=5.5, return_aux=True)
        # build_asu_features caches Phi_O/Phi_H/Cage_feats in float32 (~1e-7), while forward_direct evaluates float64
        self.assertLess(float(np.max(np.abs(gO_fg - gO_dir))), 5e-6)
        self.assertLess(float(np.max(np.abs(gh_fg - gh_dir))), 5e-6)
        self.assertEqual(aux["rho_3d"].shape, grid.shape)

        # 2. Save / load roundtrip preserves new flags & theta identically
        with tempfile.TemporaryDirectory() as td:
            p_npz = save_spec_and_theta(os.path.join(td, "m.npz"), spec_noscale, th_ns)
            sp_ld, th_ld = load_saved_spec_and_theta(p_npz)
            self.assertTrue(sp_ld.use_cage)
            self.assertTrue(sp_ld.use_cond_oz)
            self.assertTrue(sp_ld.oz_phys_bounds)
            self.assertTrue(sp_ld.use_bintr)
            np.testing.assert_allclose(th_ld, th_ns, atol=1e-14)

        # 3. Analytical vs central FD gradient across all parameter blocks + B_map
        loss0, grad_th, grad_B, _, _ = forward_and_grad(
            spec, ds, theta, loss_mode="l2", compute_grad=True, return_grad_B=True
        )
        self.assertTrue(np.isfinite(loss0))
        eps = 1e-6
        # Probe representative indices in every block: PMF, LP, alpha, v_oz, w_tet, w_hpol, w_cage, psi_bintr, log_k
        probe_idx = sorted(set(
            [0, 3, 15, 72, 145, 175]
            + list(range(spec.n_pmf, spec.n_params))
        ))
        max_err = 0.0
        for idx in probe_idx:
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            lp, _, _, _ = forward_and_grad(spec, ds, tp, loss_mode="l2", compute_grad=True)
            lm, _, _, _ = forward_and_grad(spec, ds, tm, loss_mode="l2", compute_grad=True)
            fd = (lp - lm) / (2.0 * eps)
            err = abs(float(grad_th[idx]) - fd) / max(1.0, abs(fd), abs(float(grad_th[idx])))
            max_err = max(max_err, err)
        self.assertLess(max_err, 5e-7)

        # Check grad_B under use_bintr=True
        ds_bp = DatasetBundle(
            "t1p", grid, targ_3d, B_map=5.5 + eps, Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H,
            member_weights=wts, F_hbsol=extra["F_hbsol"], Cage_feats=extra["Cage_feats"],
            T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )
        ds_bm = DatasetBundle(
            "t1m", grid, targ_3d, B_map=5.5 - eps, Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H,
            member_weights=wts, F_hbsol=extra["F_hbsol"], Cage_feats=extra["Cage_feats"],
            T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )
        lbp, _, _, _ = forward_and_grad(spec, ds_bp, theta, loss_mode="l2", compute_grad=True)
        lbm, _, _, _ = forward_and_grad(spec, ds_bm, theta, loss_mode="l2", compute_grad=True)
        fd_B = (lbp - lbm) / (2.0 * eps)
        self.assertLess(abs(grad_B - fd_B) / max(1.0, abs(fd_B)), 5e-7)

        # Check smoothness_penalty_and_grad across new Cage + Bintr blocks
        _, g_pen = smoothness_penalty_and_grad(spec, theta)
        for idx in range(spec.n_params - 12, spec.n_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            pp, _ = smoothness_penalty_and_grad(spec, tp)
            pm, _ = smoothness_penalty_and_grad(spec, tm)
            self.assertAlmostEqual(float(g_pen[idx]), (pp - pm) / (2.0 * eps), places=8)

    def test_highpass_f000_training_loss_gradient_and_zero_dc(self):
        cell = gemmi.UnitCell(10.0, 11.0, 12.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (12, 12, 14), step=1)
        rng = np.random.default_rng(101)
        targ_asu = np.clip(1.0 + 0.5 * rng.standard_normal(grid.n_asu), 0.1, 3.5)
        Phi_dummy = np.zeros((1, grid.n_asu, 28), dtype=np.float32)
        ds = DatasetBundle("hp", grid, grid.asu_to_full_3d(targ_asu) * RHO_BULK, B_map=5.0, Phi_O=Phi_dummy)

        loss_fn = _make_voxel_plus_f000_loss(ds, "l2", lam_f000=0.25, lam_hp=0.40)
        gh = targ_asu + 0.35 * rng.standard_normal(grid.n_asu)
        l0, g0 = loss_fn(gh)

        eps = 1e-6
        for u in (0, 5, 19, grid.n_asu // 2, grid.n_asu - 1):
            gp = gh.copy()
            gm = gh.copy()
            gp[u] += eps
            gm[u] -= eps
            lp, _ = loss_fn(gp)
            lm, _ = loss_fn(gm)
            fd = (lp - lm) / (2.0 * eps)
            self.assertLess(abs(float(g0[u]) - fd) / max(1.0, abs(fd)), 1e-8)

        # Verify pure high-pass loss is strictly invariant to uniform DC shifts (W_hp(0) == 0)
        hp_only = _make_voxel_plus_f000_loss(ds, "l2", lam_f000=0.0, lam_hp=1.0)
        l_base, _ = hp_only(gh)
        # Subtract voxel L2 part by evaluating at target + delta vs target + delta + c when only HP differs
        fn_a = _make_voxel_plus_f000_loss(ds, "l2", lam_f000=0.0, lam_hp=0.8)
        fn_b = _make_voxel_plus_f000_loss(ds, "l2", lam_f000=0.0, lam_hp=0.0)
        hp_a = fn_a(gh)[0] - fn_b(gh)[0]
        hp_shifted = fn_a(gh + 2.5)[0] - fn_b(gh + 2.5)[0]
        self.assertAlmostEqual(hp_a, hp_shifted, places=12)
        self.assertGreater(l_base, 0.0)

    def test_chemfit_with_cage_and_cond_oz_gradients(self):
        cell = gemmi.UnitCell(11.6, 12.2, 13.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (14, 14, 16), step=1)
        members, wts, bisos = _make_test_ensemble()

        spec = WaterFieldSpec(
            n_types=13, use_langmuir=True, use_oz=True, use_hpol=True, use_blur=True,
            use_lp=True, use_tet_oz=True, n_oz_steps=4, use_pauli_cap=True, zero_bulk_offset=True,
            use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
        )
        rng = np.random.default_rng(314)
        theta0 = spec.init_params() + 0.05 * rng.standard_normal(spec.n_params)
        Phi_O, Phi_H, steric_H, _, extra = fast_build_asu_and_mobility(
            grid, members, bisos, n_types=13, include_hpol=True, include_tet_oz=True,
            member_weights=wts, return_extra=True, include_cage=True, include_bintr=True, max_workers=1,
        )
        ds_slim = SlimDatasetBundle(
            "ch", grid, B_map=5.0, Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H,
            member_weights=wts, F_hbsol=extra["F_hbsol"], Cage_feats=extra["Cage_feats"],
            T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )
        _, _, _, _, _, _, _, psi_bi_ch, _ = spec.unpack_ext(theta0)
        ds_slim.B_intr_asu, _ = eval_bintr_asu_and_pullback(
            grid.n_asu, ds_slim.T_pin_asu, ds_slim.P_near_asu, psi_bi_ch
        )
        renderer = MultiBRenderer(grid, fft_workers=1)

        # Synthetic reciprocal work/free target
        hkl = np.array([[1, 0, 1], [0, 1, 2], [2, 1, 1], [1, 2, 2], [0, 2, 1], [2, 2, 1]], dtype=np.int64)
        n_h = len(hkl)
        f_calc = (12.0 + 3.0 * rng.standard_normal(n_h)) * np.exp(1j * rng.uniform(-math.pi, math.pi, n_h))
        f_obs = np.abs(f_calc) + 2.5 + np.abs(rng.standard_normal(n_h))
        work_m = np.array([True, True, True, True, True, False])
        free_m = ~work_m
        d_hkl = 1.0 / np.sqrt(np.asarray(cell.calculate_1_d2_array(hkl), dtype=np.float64))
        target = ReciprocalTarget(
            hkl, f_obs, work_m, free_m, f_calc, np.ones(n_h), np.zeros(n_h, dtype=np.int32), 1, d_hkl,
            train_mask=work_m, val_mask=np.zeros(n_h, dtype=bool), spacegroup=sg,
        )

        adapter = CrystalChemAdapter(spec, theta0)
        gamma = np.array([0.12, -0.08, 0.09, -0.11, 0.07, 0.10], dtype=np.float64)
        z_mob = np.full((1, grid.n_asu), math.log(8.0), dtype=np.float64)
        out = chem_loss_and_grad(
            spec, ds_slim, renderer, target, z_mob, adapter, gamma,
            kmask_mode="fixed_one", compute_grad=True,
        )
        eps = 1e-6
        for k in range(6):
            gp = gamma.copy()
            gm = gamma.copy()
            gp[k] += eps
            gm[k] -= eps
            lp = chem_loss_and_grad(spec, ds_slim, renderer, target, z_mob, adapter, gp, kmask_mode="fixed_one", compute_grad=False)["loss"]
            lm = chem_loss_and_grad(spec, ds_slim, renderer, target, z_mob, adapter, gm, kmask_mode="fixed_one", compute_grad=False)["loss"]
            fd = (lp - lm) / (2.0 * eps)
            self.assertLess(abs(float(out["grad_gamma"][k]) - fd) / max(1.0, abs(fd)), 5e-5)

    def test_watershed_divot_dict_retains_negative_divots_past_cap(self):
        cell = gemmi.UnitCell(22.0, 22.0, 22.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 1")
        cgrid = CrystalGridOps(cell, sg, (32, 32, 32), conv="plus", fft_workers=1)
        rng = np.random.default_rng(42)
        res_3d = 0.01 * rng.standard_normal((32, 32, 32))
        open_3d = np.ones((32, 32, 32), dtype=np.float64)

        # Place 5 strong positive peaks (+0.52..+0.68) and 2 WEAKER negative holes (-0.36, -0.34) to test G10 sign quota!
        pos_ijk = [(4, 4, 4, 0.68), (12, 4, 4, 0.64), (20, 4, 4, 0.60), (28, 4, 4, 0.56), (4, 14, 4, 0.52)]
        neg_ijk = [(16, 16, 16, -0.36), (25, 25, 25, -0.34)]
        grid_xyz = cgrid.xyz_full.reshape(cgrid.shape + (3,))
        for i, j, k, amp in pos_ijk + neg_ijk:
            ctr = grid_xyz[i, j, k]
            d2 = np.sum((grid_xyz - ctr[None, None, None, :]) ** 2, axis=-1)
            res_3d += amp * np.exp(-0.5 * d2 / (0.95 ** 2))

        wdict = WatershedDivotDict(cgrid, res_3d, open_3d, z_peak=2.5, z_floor=1.2, max_divots=4)
        self.assertEqual(wdict.K, 4)
        signs = {t[1] for t in wdict.meta}
        self.assertIn(1.0, signs)
        self.assertIn(-1.0, signs)
        delta, _ = wdict.forward_and_pullback(np.ones(wdict.K, dtype=np.float64), compute_grad=False)
        self.assertLess(float(np.min(delta)), -0.05)
        self.assertGreater(float(np.max(delta)), 0.05)

    def test_it92_radial_water_integral_and_fourier_match(self):
        r = np.linspace(0.0, 6.0, 6001)
        dr = r[1] - r[0]
        for B_val in (6.0, 12.0, 28.0):
            rho_r = eval_it92_water_radial(r, B_val)
            elec = float(np.sum(4.0 * math.pi * (r * r) * rho_r) * dr)
            self.assertAlmostEqual(elec, 10.0, places=2)

        cell = gemmi.UnitCell(14.0, 14.0, 14.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 1")
        grid = ASUGrid(cell, sg, (56, 56, 56), step=1)
        Kw, _ = grid.water_kernel(14.0)
        rho_fft = np.fft.irfftn(Kw, s=grid.shape) * (float(grid.nvox) / float(cell.volume))
        df = grid.frac - np.rint(grid.frac)
        dist = np.linalg.norm(df @ grid.O.T, axis=1)
        rho_ana = eval_it92_water_radial(dist, 14.0).reshape(grid.shape)
        self.assertLess(float(np.max(np.abs(rho_fft - rho_ana))), 2e-3)

    def test_condense_f000_symmetry_vacuum_hardcore_and_stiffness_gating(self):
        # Monoclinic P 1 21 1 (beta = 101 deg) tests non-orthogonal Cartesian Hessian & 2-fold special-position snapping!
        cell = gemmi.UnitCell(16.0, 15.0, 16.0, 90.0, 101.0, 90.0)
        sg = gemmi.SpaceGroup("P 1 21 1")
        grid = ASUGrid(cell, sg, (40, 38, 40), step=1)
        asu_xyz = grid.asu_xyz
        n_asu = grid.n_asu

        # Obligate protein core sphere centered at (4.5, 4.0, 4.5) + symmetry mate
        core_ctr = np.array([[4.5, 4.0, 4.5]], dtype=np.float64)
        SC, _ = grid.sym_expand(core_ctr, cutoff_A=4.0)
        d_core, _ = cKDTree(SC).query(asu_xyz)
        gcore_asu = np.where(d_core < 2.2, 0.0, 1.0)
        f_open_asu = gcore_asu.copy()

        #   (A) Three tight 3D-pinned primary pockets forming a 109.47-deg 3D tetrahedral tripod (2.80 A from p_mid, 4.57 A apart!)
        #   (B) A weak second-shell peak p_mid at 2.80 A from the tripod (gO = 1.18 < gO_min_p1, bridged & 3D-pinned in Pass 2!)
        #   (C) An unpinned 1D cylindrical ridge (sigma = 0.45 x 0.48 x 3.0 A) with high gO = 3.2 that MUST be rejected by stiffness!
        p_mid = np.array([8.2, 7.5, 9.2], dtype=np.float64)
        s_th = math.sin(math.radians(70.53))
        c_th = math.cos(math.radians(70.53))
        p_a1 = p_mid + 2.80 * np.array([s_th, 0.0, -c_th])
        p_a2 = p_mid + 2.80 * np.array([-0.5 * s_th, 0.8660254 * s_th, -c_th])
        p_a3 = p_mid + 2.80 * np.array([-0.5 * s_th, -0.8660254 * s_th, -c_th])
        p_ridge = np.array([2.8, 12.2, 8.0], dtype=np.float64)

        gO_asu = gcore_asu.copy()

        def _add_sym_gauss(center, amp, sigmas):
            SX, _ = grid.sym_expand(center[None, :], cutoff_A=6.0)
            out = np.zeros(n_asu, dtype=np.float64)
            for s_pt in SX:
                dv = asu_xyz - s_pt[None, :]
                q2 = (dv[:, 0] / sigmas[0]) ** 2 + (dv[:, 1] / sigmas[1]) ** 2 + (dv[:, 2] / sigmas[2]) ** 2
                out += amp * np.exp(-0.5 * q2)
            return out

        gO_asu += _add_sym_gauss(p_a1, 4.2, (0.48, 0.48, 0.48))
        gO_asu += _add_sym_gauss(p_a2, 4.0, (0.48, 0.48, 0.48))
        gO_asu += _add_sym_gauss(p_a3, 3.9, (0.48, 0.48, 0.48))
        gO_asu += _add_sym_gauss(p_mid, 0.18, (0.42, 0.42, 0.42))   # total gO ~ 1.18 (< gO_min_p1=1.38, >= gO_min_p2=1.02)
        gO_asu += _add_sym_gauss(p_ridge, 2.2, (0.45, 0.48, 3.00))  # 1D open arc -> must NOT condense into sharp bead!
        gO_asu *= gcore_asu

        Kw, _ = grid.water_kernel(12.0)
        rho_in_3d = np.maximum(
            np.fft.irfftn(Kw * np.fft.rfftn(grid.n_bulk * grid.asu_to_full_3d(gO_asu)), s=grid.shape),
            0.0,
        )
        # Zero obligate core strictly to verify 0.0000 core preservation
        core_3d = grid.asu_to_full_3d(gcore_asu) < 0.5
        rho_in_3d[core_3d] = 0.0

        aux = {
            "f_open_asu": f_open_asu,
            "gcore_asu": gcore_asu,
            "T_pin_asu": np.where(d_core < 5.0, 1.2, 0.8),
            "B_tot_asu": np.full(n_asu, 12.0),
        }
        rho_out_3d, recs = condense_hydration_divots(grid, rho_in_3d, gO_asu, aux, B_map=5.0)

        # 1. Exact F000 conservation (< 1e-12) and non-negativity
        f000_in = float(np.mean(rho_in_3d) * cell.volume)
        f000_out = float(np.mean(rho_out_3d) * cell.volume)
        self.assertLess(abs(f000_out - f000_in), 1e-11)
        self.assertGreaterEqual(float(np.min(rho_out_3d)), 0.0)

        # 2. Strict obligate-core vacuum preservation (== 0.000000 e/A^3)
        self.assertEqual(float(np.max(np.abs(rho_out_3d[core_3d]))), 0.0)

        # 3. Exact crystal space-group symmetry across all grid voxels
        rho_reproj = grid.asu_to_full_3d(grid.full_3d_to_asu_mean(rho_out_3d))
        self.assertLess(float(np.max(np.abs(rho_out_3d - rho_reproj))), 1e-13)

        # 4. Both Pass-1 pockets and Pass-2 2.80 A bridge nucleated, while 1D ridge is rejected!
        self.assertGreaterEqual(len(recs), 3)
        passes = {r["pass_id"] for r in recs}
        self.assertIn(1, passes)
        self.assertIn(2, passes)
        bead_pts = np.array([r["x_cart"] for r in recs], dtype=np.float64)
        SX_b, _ = grid.sym_expand(bead_pts, cutoff_A=4.0)
        d_ridge = float(np.min(np.linalg.norm(SX_b - p_ridge[None, :], axis=1)))
        self.assertGreater(d_ridge, 2.0)

        # 5. Hard-core exclusion d_OO >= 2.65 A between distinct beads
        for j, r in enumerate(recs):
            if not r["disordered_pair"]:
                ds_j, _ = cKDTree(SX_b).query(r["x_cart"], k=min(4, len(SX_b)))
                for dj in np.atleast_1d(ds_j):
                    if dj > 0.20:
                        self.assertGreaterEqual(float(dj), 2.649)

        # 6. PDB writer produces valid crystallographic HOH records readable by gemmi
        with tempfile.TemporaryDirectory() as td:
            pdb_p = os.path.join(td, "pred_divots.pdb")
            n_w = write_predicted_divots_pdb(pdb_p, cell, sg, recs)
            self.assertEqual(n_w, len(recs))
            st = gemmi.read_structure(pdb_p)
            self.assertEqual(len(st[0][0]), len(recs))

    def test_trainer_228_param_and_predict_condense_roundtrip(self):
        from surfnturf.io import predict_maps_for_target, write_ccp4
        from surfnturf.train import fit_surfnturf_model

        with tempfile.TemporaryDirectory() as td:
            cell = gemmi.UnitCell(16.0, 16.0, 16.0, 90.0, 90.0, 90.0)
            sg = gemmi.SpaceGroup("P 21 21 21")
            pdb_p = os.path.join(td, "mini.pdb")
            map_p = os.path.join(td, "mini.ccp4")
            with open(pdb_p, "w", encoding="utf-8", newline="\n") as f:
                f.write("CRYST1   16.000   16.000   16.000  90.00  90.00  90.00 P 21 21 21    4\n")
                f.write("ATOM      1  N   ALA A   1       4.000   4.000   4.000  1.00 10.00           N\n")
                f.write("ATOM      2  CA  ALA A   1       5.460   4.000   4.000  1.00 10.00           C\n")
                f.write("ATOM      3  C   ALA A   1       6.010   5.420   4.000  1.00 10.00           C\n")
                f.write("ATOM      4  O   ALA A   1       5.280   6.410   4.000  1.00 11.00           O\n")
                f.write("ATOM      5  CB  ALA A   1       5.980   3.240   5.230  1.00 12.00           C\nEND\n")
            grid_t = ASUGrid(cell, sg, (16, 16, 16), step=1)
            rho_syn = grid_t.asu_to_full_3d(np.full(grid_t.n_asu, 0.30, dtype=np.float64))
            write_ccp4(map_p, rho_syn, cell, sg)

            npz_228 = os.path.join(td, "fit_228.npz")
            res = fit_surfnturf_model(
                [("mini", map_p, pdb_p, 5.0)],
                use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
                lam_f000=0.25, lam_hp=0.35, step=2, maxiter=2, out_npz=npz_228,
            )
            self.assertEqual(res["spec"].n_params, 228)
            sp_ld, _ = load_saved_spec_and_theta(npz_228)
            self.assertEqual(sp_ld.n_params, 228)
            self.assertTrue(sp_ld.use_cage)
            self.assertTrue(sp_ld.use_cond_oz)
            self.assertTrue(sp_ld.use_bintr)

            _, _, _, _, _, _, solv_off = predict_maps_for_target(
                pdb_p, weights=npz_228, exact_shape=(16, 16, 16), condense="off"
            )
            _, _, _, _, _, _, solv_on = predict_maps_for_target(
                pdb_p, weights=npz_228, exact_shape=(16, 16, 16), condense="on"
            )
            self.assertAlmostEqual(float(np.mean(solv_off)), float(np.mean(solv_on)), places=11)

    def test_review_g2_multib_bintr_parity_and_gradients(self):
        cell = gemmi.UnitCell(11.6, 12.2, 13.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (14, 14, 16), step=1)
        members, wts, bisos = _make_test_ensemble()
        spec = WaterFieldSpec(
            n_types=13, use_langmuir=True, use_oz=True, use_hpol=True, use_blur=True,
            use_lp=True, use_tet_oz=True, n_oz_steps=4, use_pauli_cap=True, zero_bulk_offset=True,
            use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
        )
        rng = np.random.default_rng(20261126)
        theta = spec.init_params() + 0.06 * rng.standard_normal(spec.n_params)
        bnds = param_bounds(spec)
        theta = np.clip(theta, [b[0] + 0.02 for b in bnds], [b[1] - 0.02 for b in bnds])

        Phi_O, Phi_H, steric_H, _, extra = fast_build_asu_and_mobility(
            grid, members, bisos, n_types=13, include_hpol=True, include_tet_oz=True,
            member_weights=wts, return_extra=True, include_cage=True, include_bintr=True, max_workers=1,
        )
        ds = SlimDatasetBundle(
            "g2", grid, B_map=5.5, Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H,
            member_weights=wts, F_hbsol=extra["F_hbsol"], Cage_feats=extra["Cage_feats"],
            T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )
        _, _, _, _, _, _, _, psi_bi, _ = spec.unpack_ext(theta)
        ds.B_intr_asu, _ = eval_bintr_asu_and_pullback(grid.n_asu, ds.T_pin_asu, ds.P_near_asu, psi_bi)
        renderer = MultiBRenderer(grid, fft_workers=1)

        # 1. Parity between forward_direct(B_map=5.5) and MultiBRenderer(z_raw=log(5.5), b_intr_asu)
        gh_dir, _ = forward_direct(spec, grid, members, wts, theta, B_map=5.5)
        gO_m, gH_m, sk, _ = compute_pmf_density_with_pullback(spec, ds, theta, need_grad=False)
        gh_mb, B_eff, _ = renderer.render_and_pullback(
            gO_m, gH_m, wts, np.full((1, grid.n_asu), math.log(5.5)), scale_k=sk,
            compute_grad=False, b_intr_asu=ds.B_intr_asu,
        )
        self.assertLess(float(np.max(np.abs(gh_dir - gh_mb))), 2e-4)
        self.assertGreater(float(np.min(B_eff[(wts @ gO_m) > 1e-3])), 5.5)

        # 2. Exact analytical gradient of multiB_fpart_loss_and_grad wrt z_raw_m AND psi_bintr in theta
        hkl = np.array([[1, 0, 1], [0, 1, 2], [2, 1, 1], [1, 2, 2], [0, 2, 1]], dtype=np.int64)
        n_h = len(hkl)
        f_calc = (10.0 + 2.0 * rng.standard_normal(n_h)) * np.exp(1j * rng.uniform(-math.pi, math.pi, n_h))
        f_obs = np.abs(f_calc) + 3.0
        work_m = np.array([True, True, True, True, False])
        d_hkl = 1.0 / np.sqrt(np.asarray(cell.calculate_1_d2_array(hkl), dtype=np.float64))
        target = ReciprocalTarget(
            hkl, f_obs, work_m, ~work_m, f_calc, np.ones(n_h), np.zeros(n_h, dtype=np.int32), 1, d_hkl,
            train_mask=work_m, val_mask=np.zeros(n_h, dtype=bool), spacegroup=sg,
        )
        z_raw = np.log(4.5) + 0.15 * rng.standard_normal((2, grid.n_asu))
        ev = multiB_fpart_loss_and_grad(
            renderer, target, ds, z_raw, spec=spec, theta=theta, compute_grad=True,
            use_f32_blas=False, kmask_mode="fixed_one", lam_f000=0.05, target_mean_eA3=0.22,
        )
        eps = 1e-6
        # Check psi_bintr (last 3 parameters of theta)
        for idx in range(spec.n_params - 3, spec.n_params):
            tp = theta.copy(); tm = theta.copy()
            tp[idx] += eps; tm[idx] -= eps
            lp = multiB_fpart_loss_and_grad(
                renderer, target, ds, z_raw, spec=spec, theta=tp, compute_grad=False,
                use_f32_blas=False, kmask_mode="fixed_one", lam_f000=0.05, target_mean_eA3=0.22,
            )["loss"]
            lm = multiB_fpart_loss_and_grad(
                renderer, target, ds, z_raw, spec=spec, theta=tm, compute_grad=False,
                use_f32_blas=False, kmask_mode="fixed_one", lam_f000=0.05, target_mean_eA3=0.22,
            )["loss"]
            fd = (lp - lm) / (2.0 * eps)
            self.assertLess(abs(float(ev["grad_theta"][idx]) - fd) / max(1e-4, abs(fd)), 5e-5)
        # Check z_raw_m
        dz_dir = rng.standard_normal(z_raw.shape)
        dz_dir /= np.linalg.norm(dz_dir)
        lp_z = multiB_fpart_loss_and_grad(
            renderer, target, ds, z_raw + eps * dz_dir, spec=spec, theta=theta, compute_grad=False,
            use_f32_blas=False, kmask_mode="fixed_one", lam_f000=0.05, target_mean_eA3=0.22,
        )["loss"]
        lm_z = multiB_fpart_loss_and_grad(
            renderer, target, ds, z_raw - eps * dz_dir, spec=spec, theta=theta, compute_grad=False,
            use_f32_blas=False, kmask_mode="fixed_one", lam_f000=0.05, target_mean_eA3=0.22,
        )["loss"]
        fd_z = (lp_z - lm_z) / (2.0 * eps)
        an_z = float(np.sum(ev["grad_z_raw_m"] * dz_dir))
        self.assertLess(abs(an_z - fd_z) / max(1e-4, abs(fd_z)), 5e-5)

    def test_review_g4_g11_g13_cutoff_continuity_empty_bulk_and_warnings(self):
        cell = gemmi.UnitCell(16.0, 16.0, 16.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 1")
        grid = ASUGrid(cell, sg, (16, 16, 16), step=1)
        tree_g = cKDTree(grid.asu_xyz)

        # G4: Smooth C^1 cutoff across CAGE_CUT = 4.90 A (heavy O), 2.85 A (H_pol), and 2.95 A (LP_sp2)
        for r_cut_val, atype, bdir in (
            (CAGE_CUT, 0, [0.0, 0.0, 0.0]),
            (2.85, 4, [1.0, 0.0, 0.0]),
            (2.95, 10, [1.0, 0.0, 0.0]),
        ):
            xyz_in = np.array([[8.0 - (r_cut_val - 1e-4), 8.0, 8.0]], dtype=np.float64)
            xyz_out = np.array([[8.0 - (r_cut_val + 1e-4), 8.0, 8.0]], dtype=np.float64)
            typ_a = np.array([atype], dtype=np.int32)
            dir_a = np.array([bdir], dtype=np.float64)
            tup_in = _compute_cage_and_pin_additive(grid, tree_g, xyz_in, typ_a, dir_sub=dir_a)
            tup_out = _compute_cage_and_pin_additive(grid, tree_g, xyz_out, typ_a, dir_sub=dir_a)
            u_probe = int(np.argmin(np.linalg.norm(grid.asu_xyz - np.array([8.0, 8.0, 8.0]), axis=1)))
            for a_in, a_out in zip(tup_in, tup_out):
                self.assertLess(abs(float(a_in[u_probe]) - float(a_out[u_probe])), 1e-7)

        # G11: Empty bulk exactness (g == 1 to < 1e-14) AND f_open <= 1.0 in deep attractive wells
        spec = WaterFieldSpec(
            n_types=13, use_lp=True, use_tet_oz=True, n_oz_steps=4,
            use_pauli_cap=True, zero_bulk_offset=True, use_cage=True, use_cond_oz=True, use_bintr=True,
        )
        theta = spec.init_params()
        empty_mem = [(np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32))]
        gh_emp, gO_emp, aux_emp = forward_direct(spec, grid, empty_mem, [1.0], theta, B_map=5.0, return_aux=True)
        self.assertLess(float(np.max(np.abs(gO_emp - 1.0))), 1e-14)
        self.assertLess(float(np.max(np.abs(gh_emp - 1.0))), 1e-13)
        self.assertAlmostEqual(float(np.max(aux_emp["f_open_asu"])), 1.0, places=14)

        members, wts, _ = _make_test_ensemble()
        _, _, aux_att = forward_direct(spec, grid, members, wts, theta, B_map=5.0, return_aux=True)
        self.assertLessEqual(float(np.max(aux_att["f_open_asu"])), 1.0 + 1e-15)
        self.assertAlmostEqual(float(np.max(aux_att["f_open_asu"])), 1.0, places=12)

        # G13: RuntimeWarning when Cage_feats_2d or T_pin_asu is omitted on a DatasetBundle
        Phi_O_only, Phi_H_only, steric_only = build_asu_features(grid, members, n_types=13, include_hpol=True)
        ds_missing = DatasetBundle("miss", grid, np.ones(grid.shape) * RHO_BULK, 5.0, Phi_O_only, Phi_H_only, steric_only, member_weights=wts)
        with self.assertWarns(RuntimeWarning):
            forward_and_grad(spec, ds_missing, theta, compute_grad=False)

    def test_review_g1_g6_g7_g12_special_pos_altloc_and_bmob_condense_sharpening(self):
        from surfnturf.io import predict_maps_for_target, read_ccp4_map_checked

        # 1. G6: Genuine 2-fold rotation axis in P 2 2 2 (NOT a screw axis) snaps candidate & enforces d_OO >= 2.65 A
        cell_p222 = gemmi.UnitCell(16.0, 16.0, 16.0, 90.0, 90.0, 90.0)
        sg_p222 = gemmi.SpaceGroup("P 2 2 2")
        grid_p222 = ASUGrid(cell_p222, sg_p222, (40, 40, 40), step=1)
        asu_xyz = grid_p222.asu_xyz
        n_asu = grid_p222.n_asu
        # Place a stiff 3D Gaussian peak 0.18 A off the 2-fold rotation axis (x=0, y=8.0, z=0): (-x, y, -z) is 0.36 A away!
        p_near_2fold = np.array([[0.18, 8.0, 0.0]], dtype=np.float64)
        SX_2f, _ = grid_p222.sym_expand(p_near_2fold, cutoff_A=5.0)
        gO_2f = np.ones(n_asu, dtype=np.float64)
        for s_pt in SX_2f:
            d2 = np.sum((asu_xyz - s_pt[None, :]) ** 2, axis=1)
            gO_2f += 3.2 * np.exp(-0.5 * d2 / (0.44 ** 2))
        Kw, _ = grid_p222.water_kernel(10.0)
        rho_2f = np.maximum(
            np.fft.irfftn(Kw * np.fft.rfftn(grid_p222.n_bulk * grid_p222.asu_to_full_3d(gO_2f)), s=grid_p222.shape),
            0.0,
        )
        aux_2f = {
            "f_open_asu": np.ones(n_asu),
            "gcore_asu": np.ones(n_asu),
            "T_pin_asu": np.full(n_asu, 2.0),
            "B_tot_asu": np.full(n_asu, 10.0),
        }
        _, recs_2f = condense_hydration_divots(grid_p222, rho_2f, gO_2f, aux_2f, B_map=5.0)
        self.assertGreaterEqual(len(recs_2f), 1)
        spec_beads = [r for r in recs_2f if r["n_stab"] >= 2]
        self.assertGreaterEqual(len(spec_beads), 1)
        b0 = spec_beads[0]
        self.assertLess(math.hypot(b0["x_cart"][0], b0["x_cart"][2]), 1e-6)
        self.assertLessEqual(b0["occ"], 0.50)

        # Strict d_OO >= 2.65 A across ALL distinct symmetry mates (zero exceptions!)
        all_b = np.array([r["x_cart"] for r in recs_2f], dtype=np.float64)
        SX_all_b, _ = grid_p222.sym_expand(all_b, cutoff_A=4.0, dedup_self=False)
        for r in recs_2f:
            ds_all = np.linalg.norm(SX_all_b - r["x_cart"][None, :], axis=1)
            non_self = ds_all[ds_all >= 0.15]
            if len(non_self) > 0:
                self.assertGreaterEqual(float(np.min(non_self)), 2.65 - 1e-6)

        # 2. G1 + G7 + G12 + G14: End-to-end polar pocket with A/B altloc clash + --bmob dry_a4 condensation
        # Build a multi-H-bond polar groove where altloc B of SER 3 OG blocks the pocket water while altloc A leaves it open!
        pocket_pdb = "\n".join([
            "CRYST1   18.000   18.000   18.000  90.00  90.00  90.00 P 1           1",
            "ATOM      1  N   ASP A   1       6.200   9.000   9.000  1.00 10.00           N",
            "ATOM      2  CA  ASP A   1       5.200   8.000   9.000  1.00 10.00           C",
            "ATOM      3  C   ASP A   1       5.800   6.600   9.000  1.00 10.00           C",
            "ATOM      4  O   ASP A   1       7.020   6.450   9.000  1.00 10.00           O",
            "ATOM      5  CB  ASP A   1       6.000   8.200  10.300  1.00 10.00           C",
            "ATOM      6  CG  ASP A   1       7.200   9.100  10.200  1.00 10.00           C",
            "ATOM      7  OD1 ASP A   1       7.350   9.950   9.300  1.00 10.00           O",
            "ATOM      8  OD2 ASP A   1       8.050   8.950  11.100  1.00 10.00           O",
            "ATOM      9  N   ASN A   2      11.800   9.000   9.000  1.00 10.00           N",
            "ATOM     10  CA  ASN A   2      12.800   8.000   9.000  1.00 10.00           C",
            "ATOM     11  C   ASN A   2      12.200   6.600   9.000  1.00 10.00           C",
            "ATOM     12  O   ASN A   2      10.980   6.450   9.000  1.00 10.00           O",
            "ATOM     13  CB  ASN A   2      12.000   8.200   7.700  1.00 10.00           C",
            "ATOM     14  CG  ASN A   2      10.800   9.100   7.800  1.00 10.00           C",
            "ATOM     15  OD1 ASN A   2      10.650   9.950   8.700  1.00 10.00           O",
            "ATOM     16  ND2 ASN A   2       9.950   8.950   6.900  1.00 10.00           N",
            # Altloc A (occ 0.60) keeps SER 3 OG away; Altloc B (occ 0.40) swings OG into (9.0, 8.6, 9.0) clashing with pocket water!
            "ATOM     17  N  ASER A   3       9.000  12.800   9.000  0.60 11.00           N",
            "ATOM     18  CA ASER A   3       9.000  11.600  10.000  0.60 11.00           C",
            "ATOM     19  C  ASER A   3       9.000  12.100  11.450  0.60 11.00           C",
            "ATOM     20  O  ASER A   3       9.000  13.300  11.700  0.60 11.00           O",
            "ATOM     21  CB ASER A   3       9.000  10.300   9.200  0.60 11.00           C",
            "ATOM     22  OG ASER A   3       9.000  10.550   7.820  0.60 11.00           O",
            "ATOM     23  N  BSER A   3       9.000  12.800   9.000  0.40 11.00           N",
            "ATOM     24  CA BSER A   3       9.000  11.600  10.000  0.40 11.00           C",
            "ATOM     25  C  BSER A   3       9.000  12.100  11.450  0.40 11.00           C",
            "ATOM     26  O  BSER A   3       9.000  13.300  11.700  0.40 11.00           O",
            "ATOM     27  CB BSER A   3       9.000  10.100   9.500  0.40 11.00           C",
            "ATOM     28  OG BSER A   3       9.000   8.750   9.000  0.40 11.00           O",
            "END",
        ]) + "\n"

        with tempfile.TemporaryDirectory() as td:
            pdb_p = os.path.join(td, "pocket.pdb")
            div_p = os.path.join(td, "divots.pdb")
            res_p = os.path.join(td, "res_bulk.ccp4")
            with open(pdb_p, "w", encoding="utf-8", newline="\n") as f:
                f.write(pocket_pdb)

            _, _, grid_pk, _, _, _, solv_cont = predict_maps_for_target(
                pdb_p, weights="v2_l2", bmob_preset="dry_a4", grid_spacing=0.45, condense="off"
            )
            _, _, _, _, _, _, solv_cond = predict_maps_for_target(
                pdb_p, weights="v2_l2", bmob_preset="dry_a4", grid_spacing=0.45, condense="on",
                divots_pdb_out=div_p, residual_bulk_out=res_p,
            )
            st_div = gemmi.read_structure(div_p)
            beads = [a for r in st_div[0][0] for a in r]
            # G14: Non-empty condensed beads!
            self.assertGreaterEqual(len(beads), 1)
            # G1: Condensation under --bmob dry_a4 SHARPENS stiff pocket peaks rather than blurring them to 43 A^2!
            self.assertGreater(float(np.max(solv_cond)), float(np.max(solv_cont)))
            self.assertLess(min(a.b_iso for a in beads), 25.0)
            # Exact F000 conservation & residual_bulk complement
            self.assertAlmostEqual(float(np.mean(solv_cond)), float(np.mean(solv_cont)), places=11)
            res_arr, _, _, _ = read_ccp4_map_checked(res_p)
            self.assertLess(float(np.mean(res_arr)), float(np.mean(solv_cont)))

            # G7: Zero beads within 2.20 A of blank-altloc heavy atoms, and any bead clashing with B OG has altloc 'A' and occ <= 0.60!
            st_in = gemmi.read_structure(pdb_p)
            blank_hv = np.array([
                a.pos.tolist() for ch in st_in[0] for r in ch for a in r
                if (a.altloc == "\0" or not a.altloc.strip()) and a.element.name not in ("H", "D")
            ], dtype=np.float64)
            b_og = np.array([9.0, 8.75, 9.0])
            for a in beads:
                pt = np.array([a.pos.x, a.pos.y, a.pos.z])
                d_bl = float(np.min(np.linalg.norm(blank_hv - pt[None, :], axis=1)))
                self.assertGreaterEqual(d_bl, 2.20 - 1e-4)
                if float(np.linalg.norm(pt - b_og)) < 2.20:
                    alt_got = a.altloc.strip() if a.altloc != "\0" else ""
                    self.assertEqual(alt_got, "A")
                    self.assertLessEqual(float(a.occ), 0.601)


if __name__ == "__main__":
    unittest.main()
