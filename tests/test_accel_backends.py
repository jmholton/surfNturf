"""Parity & analytical gradient verification of C+OpenMP (`omp`) and CUDA+cuFFT (`cuda`)
backends against the portable pure-Python (`python`) reference implementation.
"""

import io
import json
import unittest
from contextlib import redirect_stdout
import gemmi
import numpy as np

from surfnturf.accel import (
    accel_asu_to_full_3d,
    accel_full_3d_to_asu_grad,
    accel_full_3d_to_asu_mean,
    available_backends,
    backend_info,
    get_backend,
    use_backend,
)
from surfnturf.bmob import (
    MultiBRenderer,
    SpatialSmoother3D,
    build_mobility_features,
    classify_conformer_atoms_with_bfac,
    fast_build_asu_and_mobility,
)
from surfnturf.chemfit import _calc_atom_list_fcalc, _local_asu_fields
from surfnturf.cli import main as cli_main
from surfnturf.field import (
    ASUGrid,
    DatasetBundle,
    WaterFieldSpec,
    build_asu_features,
    forward_and_grad,
    forward_direct,
    fpart_grad_to_asu,
    solv_to_fpart,
)
from surfnturf.hydrogens import complete_conformer_hydrogens


def _make_test_crystal_and_ensemble():
    """Build a chiral P 21 21 21 test cell (big enough to include >6.5 A deep bulk) + 3-conformer peptide."""
    cell = gemmi.UnitCell(19.2, 20.4, 21.6, 90.0, 90.0, 90.0)
    sg = gemmi.SpaceGroup("P 21 21 21")
    grid = ASUGrid(cell, sg, full_shape=(24, 24, 28), step=1)

    base_atoms = [
        (1, "ASP", "N",   "N", [4.10, 5.20, 6.10], 11.0, "A", ""),
        (1, "ASP", "CA",  "C", [5.45, 5.55, 6.45], 10.5, "A", ""),
        (1, "ASP", "C",   "C", [6.35, 4.35, 6.60], 10.8, "A", ""),
        (1, "ASP", "O",   "O", [5.95, 3.20, 6.40], 12.2, "A", ""),
        (1, "ASP", "CB",  "C", [5.98, 6.50, 5.38], 13.0, "A", ""),
        (1, "ASP", "CG",  "C", [5.20, 7.80, 5.30], 15.0, "A", ""),
        (1, "ASP", "OD1", "O", [4.02, 7.82, 5.72], 16.5, "A", ""),
        (1, "ASP", "OD2", "O", [5.78, 8.80, 4.82], 17.2, "A", ""),
        (2, "SER", "N",   "N", [7.60, 4.65, 6.95], 11.4, "A", ""),
        (2, "SER", "CA",  "C", [8.62, 3.62, 7.12], 12.0, "A", ""),
        (2, "SER", "CB",  "C", [9.95, 4.25, 7.52], 14.0, "A", ""),
        (2, "SER", "OG",  "O", [9.82, 5.10, 8.65], 16.0, "A", ""),
        (2, "SER", "C",   "C", [8.80, 2.82, 5.84], 12.5, "A", ""),
        (2, "SER", "O",   "O", [8.20, 1.75, 5.68], 13.8, "A", ""),
        (3, "CYS", "N",   "N", [9.65, 3.35, 4.96], 13.0, "A", ""),
        (3, "CYS", "CA",  "C", [9.95, 2.70, 3.70], 13.5, "A", ""),
        (3, "CYS", "CB",  "C", [11.10, 3.42, 3.00], 15.2, "A", ""),
        (3, "CYS", "SG",  "S", [10.65, 5.08, 2.48], 18.0, "A", ""),
        (3, "CYS", "C",   "C", [10.30, 1.24, 3.92], 14.0, "A", ""),
        (3, "CYS", "O",   "O", [9.62, 0.38, 3.35], 15.5, "A", ""),
        (3, "CYS", "OXT", "O", [11.25, 0.98, 4.68], 16.2, "A", ""),
    ]

    shifts = [
        np.array([0.00, 0.00, 0.00]),
        np.array([0.18, -0.14, 0.10]),
        np.array([-0.12, 0.22, -0.16]),
    ]
    members = []
    members_biso = []
    charges = []
    for m_i, sh in enumerate(shifts):
        al = []
        for rseq, rname, aname, elem, pos, biso, ch, ic in base_atoms:
            p_m = (np.asarray(pos, dtype=np.float64) + (sh if rseq == 2 else 0.25 * sh)).tolist()
            al.append((rseq, rname, aname, elem, p_m, biso + 1.5 * m_i, ch, ic))
        al_h = complete_conformer_hydrogens(al)
        x_m, t_m, b_m, q_m = classify_conformer_atoms_with_bfac(
            al_h, two_type_heavy_only=False, use_lp=True, return_charges=True
        )
        members.append((x_m, t_m))
        members_biso.append(b_m)
        charges.append(q_m)

    mw = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    return cell, sg, grid, members, members_biso, charges, mw


class TestAccelBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.avail = available_backends()
        cls.accel_bks = [b for b in cls.avail if b != "python"]
        cls.cell, cls.sg, cls.grid, cls.members, cls.members_biso, cls.charges, cls.mw = (
            _make_test_crystal_and_ensemble()
        )

    def test_backend_switcher_and_cli_info(self):
        self.assertIn("python", self.avail)
        # C+OpenMP must be available whenever gcc/clang is installed
        self.assertIn("omp", self.avail, f"Expected 'omp' backend to compile cleanly: {backend_info()}")

        orig = get_backend()
        try:
            with use_backend("python") as active:
                self.assertEqual(active, "python")
                self.assertEqual(get_backend(), "python")
                with use_backend("omp") as inner:
                    self.assertEqual(inner, "omp")
                    self.assertEqual(get_backend(), "omp")
                self.assertEqual(get_backend(), "python")
        finally:
            self.assertEqual(get_backend(), orig)

        with self.assertRaises(ValueError):
            with use_backend("nonexistent_backend"):
                pass

        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["backends"])
        parsed = json.loads(buf.getvalue())
        self.assertIn("python", parsed["available"])
        self.assertIn("omp", parsed["available"])

    def test_asu_grid_orbit_ops_parity(self):
        rng = np.random.default_rng(101)
        # Test both P 21 21 21 and high-symmetry P 41 21 2 (8 ops + 2-fold diagonal special positions)
        grids = [
            self.grid,
            ASUGrid(gemmi.UnitCell(16.0, 16.0, 20.0, 90.0, 90.0, 90.0), gemmi.SpaceGroup("P 41 21 2"), (16, 16, 20), step=1),
        ]
        for g in grids:
            x_asu = rng.standard_normal(g.n_asu)
            f_3d = rng.standard_normal(g.shape)
            with use_backend("python"):
                ref_full = g.asu_to_full_3d(x_asu)
                ref_grad = g.full_3d_to_asu_grad(f_3d)
                ref_mean = g.full_3d_to_asu_mean(f_3d)

            for bk in self.accel_bks:
                got_full = accel_asu_to_full_3d(g, x_asu, bk)
                got_grad = accel_full_3d_to_asu_grad(g, f_3d, bk)
                got_mean = accel_full_3d_to_asu_mean(g, f_3d, bk)
                np.testing.assert_allclose(got_full, ref_full, rtol=1e-14, atol=1e-14, err_msg=f"asu_to_full ({bk})")
                np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-13, atol=1e-13, err_msg=f"full_to_asu_grad ({bk})")
                np.testing.assert_allclose(got_mean, ref_mean, rtol=1e-13, atol=1e-13, err_msg=f"full_to_asu_mean ({bk})")

    def test_build_asu_features_all_channels_parity(self):
        with use_backend("python"):
            ref_po, ref_ph, ref_sh, ref_ex = build_asu_features(
                self.grid, self.members, n_types=13, include_hpol=True,
                include_tet_oz=True, include_epol=True, charges=self.charges,
                member_weights=self.mw, return_extra=True,
                include_cage=True, include_bintr=True,
            )
            ref_po10, ref_ph10, ref_sh10 = build_asu_features(
                self.grid, self.members[:1], n_types=10, include_hpol=True
            )

        for bk in self.accel_bks:
            with use_backend(bk):
                po, ph, sh, ex = build_asu_features(
                    self.grid, self.members, n_types=13, include_hpol=True,
                    include_tet_oz=True, include_epol=True, charges=self.charges,
                    member_weights=self.mw, return_extra=True,
                    include_cage=True, include_bintr=True,
                )
                po10, ph10, sh10 = build_asu_features(
                    self.grid, self.members[:1], n_types=10, include_hpol=True
                )

            np.testing.assert_allclose(po, ref_po, rtol=1e-6, atol=1e-6, err_msg=f"Phi_O 13-type ({bk})")
            np.testing.assert_allclose(ph, ref_ph, rtol=1e-6, atol=1e-6, err_msg=f"Phi_H 13-type ({bk})")
            np.testing.assert_allclose(sh, ref_sh, rtol=1e-6, atol=1e-6, err_msg=f"steric_H 13-type ({bk})")
            np.testing.assert_allclose(ex["Cage_feats"], ref_ex["Cage_feats"], rtol=1e-6, atol=1e-6, err_msg=f"Cage ({bk})")
            np.testing.assert_allclose(ex["E_feats"], ref_ex["E_feats"], rtol=1e-6, atol=1e-6, err_msg=f"Epol ({bk})")
            np.testing.assert_allclose(ex["F_hbsol"], ref_ex["F_hbsol"], rtol=1e-11, atol=1e-11, err_msg=f"F_hbsol ({bk})")
            np.testing.assert_allclose(ex["T_pin_asu"], ref_ex["T_pin_asu"], rtol=1e-12, atol=1e-12, err_msg=f"T_pin ({bk})")
            np.testing.assert_allclose(ex["P_near_asu"], ref_ex["P_near_asu"], rtol=1e-12, atol=1e-12, err_msg=f"P_near ({bk})")
            np.testing.assert_allclose(po10, ref_po10, rtol=1e-6, atol=1e-6, err_msg=f"Phi_O 10-type ({bk})")
            np.testing.assert_allclose(ph10, ref_ph10, rtol=1e-6, atol=1e-6, err_msg=f"Phi_H 10-type ({bk})")
            np.testing.assert_allclose(sh10, ref_sh10, rtol=1e-6, atol=1e-6, err_msg=f"steric_H 10-type ({bk})")

    def test_fast_build_asu_and_mobility_parity(self):
        with use_backend("python"):
            ref_po, ref_ph, ref_sh, ref_mob, ref_ex = fast_build_asu_and_mobility(
                self.grid, self.members, self.members_biso, n_types=13, include_hpol=True,
                include_tet_oz=True, include_epol=True, charges=self.charges,
                member_weights=self.mw, return_extra=True,
                include_cage=True, include_bintr=True,
            )
            ref_mob_only = build_mobility_features(self.grid, self.members, self.members_biso)

        # Ensure test box exercises deep-bulk voxels beyond the 5.30 A cell-list radius
        self.assertGreater(float(np.max(ref_mob.d_min)), 6.0)

        for bk in self.accel_bks:
            with use_backend(bk):
                po, ph, sh, mob, ex = fast_build_asu_and_mobility(
                    self.grid, self.members, self.members_biso, n_types=13, include_hpol=True,
                    include_tet_oz=True, include_epol=True, charges=self.charges,
                    member_weights=self.mw, return_extra=True,
                    include_cage=True, include_bintr=True,
                )
                mob_only = build_mobility_features(self.grid, self.members, self.members_biso)

            np.testing.assert_allclose(po, ref_po, rtol=1e-6, atol=1e-6, err_msg=f"fast Phi_O ({bk})")
            np.testing.assert_allclose(ph, ref_ph, rtol=1e-6, atol=1e-6, err_msg=f"fast Phi_H ({bk})")
            np.testing.assert_allclose(sh, ref_sh, rtol=1e-6, atol=1e-6, err_msg=f"fast steric_H ({bk})")
            np.testing.assert_allclose(mob.d_min, ref_mob.d_min, rtol=1e-12, atol=1e-12, err_msg=f"d_min ({bk})")
            np.testing.assert_allclose(mob.B_prot, ref_mob.B_prot, rtol=1e-11, atol=1e-11, err_msg=f"B_prot ({bk})")
            np.testing.assert_allclose(mob.B_prot_tb32, ref_mob.B_prot_tb32, rtol=1e-11, atol=1e-11, err_msg=f"B_tb32 ({bk})")
            np.testing.assert_allclose(mob.N_tether, ref_mob.N_tether, rtol=1e-12, atol=1e-12, err_msg=f"N_tether ({bk})")
            np.testing.assert_allclose(mob_only.d_min, ref_mob_only.d_min, rtol=1e-12, atol=1e-12, err_msg=f"mob_only d_min ({bk})")
            np.testing.assert_allclose(mob_only.B_prot, ref_mob_only.B_prot, rtol=1e-11, atol=1e-11, err_msg=f"mob_only B_prot ({bk})")
            np.testing.assert_allclose(ex["T_pin_asu"], ref_ex["T_pin_asu"], rtol=1e-12, atol=1e-12)

    def test_forward_direct_and_oz_pauli_grad_parity_and_fd(self):
        rng = np.random.default_rng(202)
        spec = WaterFieldSpec(
            n_types=13, use_langmuir=True, use_oz=True, use_tet_oz=True, n_oz_steps=4,
            use_epol=True, use_pauli_cap=True, zero_bulk_offset=True, use_hpol=True,
            use_blur=True, use_cage=True, use_cond_oz=True, use_bintr=False, fit_box_scale=True,
        )
        theta = spec.init_params() + 0.08 * rng.standard_normal(spec.n_params)

        with use_backend("python"):
            ref_gh, ref_go, ref_gom, ref_ghm, ref_aux = forward_direct(
                spec, self.grid, self.members, self.mw, theta, B_map=9.5,
                return_per_member=True, charges=self.charges, return_aux=True,
            )
            po, ph, sh, ex = build_asu_features(
                self.grid, self.members, n_types=13, include_hpol=True,
                include_tet_oz=True, include_epol=True, charges=self.charges,
                member_weights=self.mw, return_extra=True, include_cage=True, include_bintr=True,
            )
            target_3d = self.grid.asu_to_full_3d(np.clip(ref_gh + 0.1 * rng.standard_normal(self.grid.n_asu), 0.0, None) * 0.3344)
            ds = DatasetBundle(
                "t", self.grid, target_3d, 9.5, po, ph, sh,
                member_weights=self.mw, F_hbsol=ex["F_hbsol"],
                E_feats=ex["E_feats"], Cage_feats=ex["Cage_feats"],
                T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
            )
            ref_loss, ref_grad, ref_gradB, ref_fg_gh, ref_fg_go = forward_and_grad(
                spec, ds, theta, loss_mode="kl", compute_grad=True, return_grad_B=True
            )

        for bk in self.accel_bks:
            with use_backend(bk):
                gh, go, gom, ghm, aux = forward_direct(
                    spec, self.grid, self.members, self.mw, theta, B_map=9.5,
                    return_per_member=True, charges=self.charges, return_aux=True,
                )
                loss, grad, gradB, fg_gh, fg_go = forward_and_grad(
                    spec, ds, theta, loss_mode="kl", compute_grad=True, return_grad_B=True
                )

            np.testing.assert_allclose(gh, ref_gh, rtol=1e-10, atol=1e-10, err_msg=f"forward_direct g_hat ({bk})")
            np.testing.assert_allclose(go, ref_go, rtol=1e-10, atol=1e-10, err_msg=f"forward_direct gO_bar ({bk})")
            np.testing.assert_allclose(gom, ref_gom, rtol=1e-10, atol=1e-10, err_msg=f"forward_direct gO_m ({bk})")
            np.testing.assert_allclose(ghm, ref_ghm, rtol=1e-10, atol=1e-10, err_msg=f"forward_direct gH_m ({bk})")
            np.testing.assert_allclose(aux["rho_3d"], ref_aux["rho_3d"], rtol=1e-10, atol=1e-10)

            self.assertAlmostEqual(loss, ref_loss, places=11, msg=f"loss ({bk})")
            self.assertAlmostEqual(gradB, ref_gradB, places=10, msg=f"grad_B ({bk})")
            np.testing.assert_allclose(fg_gh, ref_fg_gh, rtol=1e-11, atol=1e-11, err_msg=f"fg g_hat ({bk})")
            np.testing.assert_allclose(fg_go, ref_fg_go, rtol=1e-11, atol=1e-11, err_msg=f"fg gO_bar ({bk})")
            np.testing.assert_allclose(grad, ref_grad, rtol=1e-10, atol=1e-10, err_msg=f"grad_theta ({bk})")

            # Central finite-difference check on nonlinear Langmuir + OZ + TetOZ + Cage + BoxScale indices
            eps = 1e-6
            probe_indices = [
                0,
                spec.n_pmf,                       # logit_alpha
                spec.n_pmf + 1,                   # v_oz[0]
                spec.n_pmf + 3,                   # v_oz[2]
                spec.n_pmf + spec.n_oz + 1,       # w_tet[0] (w_frust)
                spec.n_pmf + spec.n_oz + 4,       # w_tet[3] (raw_bsol)
                spec.n_params - 1,                # log_k
            ]
            with use_backend(bk):
                for idx in probe_indices:
                    tp = theta.copy(); tp[idx] += eps
                    tm = theta.copy(); tm[idx] -= eps
                    lp = forward_and_grad(spec, ds, tp, loss_mode="kl", compute_grad=True)[0]
                    lm = forward_and_grad(spec, ds, tm, loss_mode="kl", compute_grad=True)[0]
                    fd = (lp - lm) / (2.0 * eps)
                    self.assertAlmostEqual(grad[idx], fd, places=6, msg=f"FD mismatch at idx={idx} ({bk})")

    def test_multib_renderer_and_spatial_smoother_parity_and_fd(self):
        rng = np.random.default_rng(303)
        n_asu = self.grid.n_asu
        M = 3
        gO_m = np.exp(0.3 * rng.standard_normal((M, n_asu)))
        gH_m = 0.25 * np.tanh(rng.standard_normal((M, n_asu)))
        b_intr = 4.0 + 10.0 * rng.random(n_asu)
        dL_dghat = rng.standard_normal(n_asu)

        with use_backend("python"):
            sm_py = SpatialSmoother3D(self.grid, fwhm_A=3.2)
            eta = rng.standard_normal(n_asu)
            adj_in = rng.standard_normal(n_asu)
            ref_sm_f = sm_py.forward(eta)
            ref_sm_a = sm_py.adjoint(adj_in)
            # Adjoint dot-product check: <adj_in, S(eta)> == <S*(adj_in), eta>
            self.assertAlmostEqual(float(np.dot(adj_in, ref_sm_f)), float(np.dot(ref_sm_a, eta)), places=10)

            rend = MultiBRenderer(self.grid)
            z_full = 2.2 + 0.7 * rng.standard_normal((M, n_asu))
            z_coll = 2.5 + 0.6 * rng.standard_normal((1, n_asu))

            ref_gh1, ref_be1, pb1 = rend.render_and_pullback(
                gO_m, gH_m, self.mw, z_full, scale_k=1.08, compute_grad=True,
                b_intr_asu=b_intr, return_grad_bintr=True,
            )
            ref_pb1 = pb1(dL_dghat)

            ref_gh2, ref_be2, pb2 = rend.render_and_pullback(
                gO_m, gH_m, self.mw, z_coll, scale_k=0.94, compute_grad=True,
                b_intr_asu=None, return_grad_bintr=False,
            )
            ref_pb2 = pb2(dL_dghat)

        for bk in self.accel_bks:
            with use_backend(bk):
                sm_f = sm_py.forward(eta)
                sm_a = sm_py.adjoint(adj_in)
                gh1, be1, pb1_bk = rend.render_and_pullback(
                    gO_m, gH_m, self.mw, z_full, scale_k=1.08, compute_grad=True,
                    b_intr_asu=b_intr, return_grad_bintr=True,
                )
                got_pb1 = pb1_bk(dL_dghat)

                gh2, be2, pb2_bk = rend.render_and_pullback(
                    gO_m, gH_m, self.mw, z_coll, scale_k=0.94, compute_grad=True,
                    b_intr_asu=None, return_grad_bintr=False,
                )
                got_pb2 = pb2_bk(dL_dghat)

            np.testing.assert_allclose(sm_f, ref_sm_f, rtol=1e-12, atol=1e-12, err_msg=f"smoother fwd ({bk})")
            np.testing.assert_allclose(sm_a, ref_sm_a, rtol=1e-12, atol=1e-12, err_msg=f"smoother adj ({bk})")

            np.testing.assert_allclose(gh1, ref_gh1, rtol=1e-11, atol=1e-11, err_msg=f"MultiB g_hat full ({bk})")
            np.testing.assert_allclose(be1, ref_be1, rtol=1e-11, atol=1e-11, err_msg=f"MultiB B_eff full ({bk})")
            for got_t, ref_t, nm in zip(got_pb1, ref_pb1, ("dgO", "dgH", "dz", "dlogk", "dBintr")):
                np.testing.assert_allclose(got_t, ref_t, rtol=1e-10, atol=1e-10, err_msg=f"MultiB pb1 {nm} ({bk})")

            np.testing.assert_allclose(gh2, ref_gh2, rtol=1e-11, atol=1e-11, err_msg=f"MultiB g_hat collapse ({bk})")
            np.testing.assert_allclose(be2, ref_be2, rtol=1e-11, atol=1e-11, err_msg=f"MultiB B_eff collapse ({bk})")
            for got_t, ref_t, nm in zip(got_pb2, ref_pb2, ("dgO", "dgH", "dz", "dlogk")):
                np.testing.assert_allclose(got_t, ref_t, rtol=1e-10, atol=1e-10, err_msg=f"MultiB pb2 {nm} ({bk})")

    def test_fpart_and_it92_fcalc_and_local_chem_fields_parity(self):
        rng = np.random.default_rng(404)
        # Include both inside-Nyquist and outside-Nyquist Miller indices
        hkl = rng.integers(-14, 15, size=(320, 3), dtype=np.int64)
        ghat = 0.8 + 0.5 * rng.standard_normal(self.grid.n_asu)
        solv_3d = np.maximum(self.grid.asu_to_full_3d(ghat) * 0.3344, 0.0)
        dL_dF = rng.standard_normal(len(hkl)) + 1j * rng.standard_normal(len(hkl))

        q_cart = hkl.astype(np.float64) @ self.grid.F
        stol2 = 0.25 * np.sum(q_cart ** 2, axis=-1)
        atom_specs = [
            ([4.2, 5.1, 6.3], "N", 11.5, 1.0),
            ([5.4, 5.9, 6.8], "O", 14.2, 0.75),
            ([6.1, 4.7, 7.2], "C", 12.0, 1.0),
            ([4.9, 6.6, 5.4], "S", 18.0, 0.50),
            ([3.6, 4.8, 6.0], "H", 13.8, 1.0),
            ([5.8, 6.4, 7.3], "D", 15.0, 0.75),
        ]
        local_atoms = [
            (np.asarray(x_m[i]), int(t_m[i]))
            for x_m, t_m in [self.members[0]]
            for i in range(min(18, len(t_m)))
        ]

        with use_backend("python"):
            ref_fp = solv_to_fpart(solv_3d, self.cell.volume, hkl)
            ref_fg_c = fpart_grad_to_asu(self.grid, ghat, hkl, dL_dF, clamp_nonneg=True)
            ref_fg_u = fpart_grad_to_asu(self.grid, ghat, hkl, dL_dF, clamp_nonneg=False)
            ref_fc = _calc_atom_list_fcalc(self.cell, self.sg, hkl, stol2, atom_specs, {})
            ref_co, ref_ch, ref_ls = _local_asu_fields(self.grid, None, local_atoms, n_types=13, include_hpol=True)

        for bk in self.accel_bks:
            with use_backend(bk):
                fp = solv_to_fpart(solv_3d, self.cell.volume, hkl)
                fg_c = fpart_grad_to_asu(self.grid, ghat, hkl, dL_dF, clamp_nonneg=True)
                fg_u = fpart_grad_to_asu(self.grid, ghat, hkl, dL_dF, clamp_nonneg=False)
                fc = _calc_atom_list_fcalc(self.cell, self.sg, hkl, stol2, atom_specs, {})
                co, ch, ls = _local_asu_fields(self.grid, None, local_atoms, n_types=13, include_hpol=True)

            np.testing.assert_allclose(fp, ref_fp, rtol=1e-11, atol=1e-11, err_msg=f"solv_to_fpart ({bk})")
            np.testing.assert_allclose(fg_c, ref_fg_c, rtol=1e-11, atol=1e-11, err_msg=f"fpart_grad clamp ({bk})")
            np.testing.assert_allclose(fg_u, ref_fg_u, rtol=1e-11, atol=1e-11, err_msg=f"fpart_grad unclamp ({bk})")
            np.testing.assert_allclose(fc, ref_fc, rtol=1e-11, atol=1e-11, err_msg=f"_calc_atom_list_fcalc ({bk})")
            np.testing.assert_allclose(co.toarray(), ref_co.toarray(), rtol=1e-12, atol=1e-12, err_msg=f"local csr_o ({bk})")
            np.testing.assert_allclose(ch.toarray(), ref_ch.toarray(), rtol=1e-12, atol=1e-12, err_msg=f"local csr_h ({bk})")
            np.testing.assert_allclose(ls, ref_ls, rtol=1e-12, atol=1e-12, err_msg=f"local lster ({bk})")

    @unittest.skipUnless("cuda" in available_backends(), "CUDA GPU not present on this host")
    def test_cuda_explicit_backend_active(self):
        with use_backend("cuda") as active:
            self.assertEqual(active, "cuda")
            info = backend_info()
            self.assertTrue(info["cuda"]["available"])
            self.assertGreaterEqual(info["cuda"]["device_count"], 1)


if __name__ == "__main__":
    unittest.main()
