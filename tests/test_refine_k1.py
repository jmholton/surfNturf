"""Unit tests for unit-scale (`k_mask === 1.000`) Phenix refinement integration (`surfnturf.refine` & `phenix_k1`)."""
import os
import tempfile
import unittest
import numpy as np
import gemmi

from surfnturf.cli import parse_cli_args, _strip_leading_double_dash
from surfnturf.refine import inspect_fmodel_mtz_metrics


class TestRefineK1Integration(unittest.TestCase):
    def test_cli_refine_and_phenix_k1_parsing(self):
        ns = parse_cli_args([
            "refine", "model.pdb", "data.mtz",
            "--out-prefix", "out/run1",
            "--solvent-mode", "haze_peak",
            "--rounds", "2",
            "--macro-cycles", "3",
            "--strategy", "individual_sites+occupancies",
            "--fix-k-mask", "1.0",
            "--",
            "opts.eff",
            "wxc_scale=1.2",
        ])
        self.assertEqual(ns.command, "refine")
        self.assertEqual(ns.solvent_mode, "haze_peak")
        self.assertEqual(ns.rounds, 2)
        self.assertEqual(ns.macro_cycles, 3)
        self.assertEqual(ns.fix_k_mask, "1.0")
        self.assertEqual(_strip_leading_double_dash(ns.phenix_args), ["opts.eff", "wxc_scale=1.2"])

        ns2 = parse_cli_args([
            "phenix-k1", "--fix-k-mask", "1.0", "--",
            "model.pdb", "data.mtz", "output.prefix=chk",
        ])
        self.assertEqual(ns2.command, "phenix-k1")
        self.assertEqual(_strip_leading_double_dash(ns2.phenix_args), ["model.pdb", "data.mtz", "output.prefix=chk"])

    def test_inspect_fmodel_mtz_metrics_verifies_unit_kmask(self):
        mtz = gemmi.Mtz(with_base=True)
        mtz.cell = gemmi.UnitCell(30.0, 32.0, 34.0, 90.0, 90.0, 90.0)
        mtz.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
        mtz.add_dataset("fmodel")
        for col, ctype in (
            ("FOBS", "F"),
            ("R_FREE_FLAGS", "I"),
            ("FMODEL", "F"),
            ("PHIFMODEL", "P"),
            ("FCALC", "F"),
            ("PHIFCALC", "P"),
            ("FMASK", "F"),
            ("PHIFMASK", "P"),
            ("K_ISOTROPIC", "W"),
            ("K_ANISOTROPIC", "W"),
            ("K_MASK", "W"),
        ):
            mtz.add_column(col, ctype)

        rows = []
        rng = np.random.default_rng(42)
        for h in range(1, 7):
            for k in range(0, 6):
                for l in range(0, 6):
                    fo = float(50.0 + 10.0 * rng.standard_normal())
                    fm = float(fo * (1.0 + 0.05 * rng.standard_normal()))
                    fl = 1.0 if ((h + k + l) % 10 == 0) else 0.0
                    ki = 0.96 + 0.01 * h
                    ka = 1.01
                    km = 1.0
                    rows.append([h, k, l, fo, fl, fm, 0.0, 40.0, 0.0, 12.0, 90.0, ki, ka, km])
        mtz.set_data(np.asarray(rows, dtype=np.float32))

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "unit_f_model.mtz")
            mtz.write_to_file(p)
            m = inspect_fmodel_mtz_metrics(p)
            self.assertAlmostEqual(m["k_mask_min"], 1.0, places=6)
            self.assertAlmostEqual(m["k_mask_max"], 1.0, places=6)
            self.assertAlmostEqual(m["bin1_k_mask"], 1.0, places=6)
            self.assertAlmostEqual(m["vacuum_pedestal_eA3"], 0.0, places=6)
            self.assertGreater(m["k_iso_max"], m["k_iso_min"])
            self.assertLess(m["r_work"], 0.10)
            self.assertLess(m["r_free"], 0.10)

            # Floating k_mask = 0.75 at low angle -> (1 - 0.75) * 0.14 = +0.0350 e/A^3 core vacuum pedestal
            rows_fl = np.asarray(rows, dtype=np.float32).copy()
            rows_fl[:, -1] = 0.75
            mtz.set_data(rows_fl)
            p_fl = os.path.join(td, "float_f_model.mtz")
            j_fl = os.path.join(td, "score_fl.json")
            mtz.write_to_file(p_fl)
            m_fl = inspect_fmodel_mtz_metrics(p_fl, mean_solv_eA3=0.14)
            self.assertAlmostEqual(m_fl["bin1_k_mask"], 0.75, places=5)
            self.assertAlmostEqual(m_fl["vacuum_pedestal_eA3"], 0.035, places=5)

            import io as _io
            import json as _json
            from contextlib import redirect_stdout
            from surfnturf.cli import main as cli_main
            buf_s = _io.StringIO()
            with redirect_stdout(buf_s):
                cli_main(["score-k1", "--fmodel-mtz", p_fl, "--mean-solv-eA3", "0.14", "--out-json", j_fl])
            self.assertIn("core pedestal=+0.0350 e/A^3", buf_s.getvalue())
            with open(j_fl, encoding="utf-8") as jf:
                j_d = _json.load(jf)
            self.assertAlmostEqual(j_d["input_fmodel_vacuum_pedestal_eA3"], 0.035, places=5)

    def test_phenix_k1_scaler_hook_if_cctbx_available(self):
        try:
            import mmtbx.f_model  # noqa: F401
            from cctbx import crystal, miller, xray
            from cctbx.array_family import flex
        except ImportError:
            self.skipTest("cctbx/mmtbx not installed in current Python interpreter")

        from surfnturf.phenix_k1 import install_phenix_k1_hooks
        install_phenix_k1_hooks()

        cs = crystal.symmetry((24.0, 25.0, 26.0, 90, 90, 90), "P 21 21 21")
        xrs = xray.structure(crystal_symmetry=cs)
        for i, xyz in enumerate([(0.15, 0.22, 0.31), (0.35, 0.41, 0.18), (0.62, 0.14, 0.55), (0.28, 0.67, 0.44)]):
            xrs.add_scatterer(xray.scatterer(label=f"C{i}", site=xyz, u=0.12))

        ms = miller.build_set(crystal_symmetry=cs, anomalous_flag=False, d_min=1.8)
        fc_true = ms.structure_factors_from_scatterers(xray_structure=xrs, algorithm="direct").f_calc()
        # Construct synthetic user solvent F_mask and exact scaled F_obs with non-unit resolution envelope
        ss = ms.d_spacings().data()
        ss_np = 1.0 / (4.0 * ss.as_numpy_array() ** 2)
        fc_np = fc_true.data().as_numpy_array()
        fm_np = np.ascontiguousarray(fc_np * (-0.25 * np.exp(-15.0 * ss_np)), dtype=np.complex128)
        f_mask = fc_true.customized_copy(data=flex.complex_double(fm_np))
        k_env_np = 2.3 * np.exp(-6.0 * ss_np)
        ftot_np = np.ascontiguousarray(k_env_np * (fc_np + fm_np), dtype=np.complex128)
        # Inject one extreme outlier reflection to exercise remove_outliers -> select(in_place=True, deep_copy_xray_structure=False)
        ftot_np[0] = ftot_np[0] * 50.0 + 5000.0
        f_tot = fc_true.customized_copy(data=flex.complex_double(ftot_np))
        f_obs = f_tot.amplitudes().set_observation_type_xray_amplitude()
        flags = f_obs.generate_r_free_flags(fraction=0.10, max_free=None, use_lattice_symmetry=False)
        if not isinstance(flags.data(), flex.bool):
            flags = flags.customized_copy(data=(flags.data() == 1))

        fmodel = mmtbx.f_model.manager(f_obs=f_obs, r_free_flags=flags, xray_structure=xrs)
        fmodel.set_user_f_masks([f_mask], fix_k_mask=1.0)
        fmodel.update_xray_structure(update_f_calc=True, update_f_mask=True)
        fmodel.update_all_scales(update_f_part1=False, remove_outliers=True, fast=True)
        # Also exercise deep_copy() -> select(selection=None) used inside mmtbx.refinement.weights
        fmodel_dc = fmodel.deep_copy()
        self.assertEqual(fmodel_dc._user_fix_k_mask, 1.0)

        km_arr = fmodel.k_masks()[0].as_numpy_array()
        ki_arr = fmodel.k_isotropic().as_numpy_array()
        np.testing.assert_allclose(km_arr, 1.0, atol=1e-12)
        self.assertGreater(float(np.max(ki_arr) - np.min(ki_arr)), 0.05)
        self.assertLess(float(fmodel.r_free()), 0.025)

        # P1 regression test: _inject_user_solvent_and_k1 with file_name=None and fix_k_mask=1.0 MUST NOT lock flat mask!
        import io as _io
        import phenix.refinement
        f_tot_flat = fc_true.customized_copy(data=flex.complex_double(np.ascontiguousarray(fc_np + 0.35 * fm_np, dtype=np.complex128)))
        f_obs_flat = f_tot_flat.amplitudes().set_observation_type_xray_amplitude()
        fmodel_flat = mmtbx.f_model.manager(f_obs=f_obs_flat, r_free_flags=flags, xray_structure=xrs)
        mp_scope = phenix.refinement.master_params() if callable(phenix.refinement.master_params) else phenix.refinement.master_params
        rp_extract = mp_scope.extract().refinement
        rp_extract.input.bulk_solvent_map.file_name = None
        rp_extract.input.bulk_solvent_map.fix_k_mask = 1.0
        log_buf = _io.StringIO()
        # Trigger validate/injection helper indirectly via fmodel check + verify warning when file_name is None
        import phenix.programs.phenix_refine as pr_mod
        prog_dummy = type("_DummyProg", (), {"joint_xn": False, "fmodel": fmodel_flat, "params": type("_P", (), {"refinement": rp_extract})(), "log": log_buf})()
        # Call only our post-validate hook logic by mocking orig_validate -> no-op on _DummyProg
        orig_val_cls = pr_mod.Program.validate
        fmodel_flat.update_xray_structure(update_f_calc=True, update_f_mask=True)
        # Invoke _inject_user_solvent_and_k1 closure via closure cell inspection or verify directly:
        for cell_obj in (orig_val_cls.__closure__ or ()):
            fn_cand = cell_obj.cell_contents
            if callable(fn_cand) and getattr(fn_cand, "__name__", "") == "_inject_user_solvent_and_k1":
                fn_cand(fmodel_flat, rp_extract.input.bulk_solvent_map, rp_extract, log_buf)
                break
        self.assertIn("fix_k_mask=1.0 ignored because bulk_solvent_map.file_name is None", log_buf.getvalue())
        self.assertIsNone(getattr(fmodel_flat, "_user_fix_k_mask", None))
        fmodel_flat.update_all_scales(update_f_part1=False, remove_outliers=False, fast=True)
        km_flat = fmodel_flat.k_masks()[0].as_numpy_array()
        self.assertLess(float(np.mean(km_flat)), 0.85)

        # §4.3 regression test: low_res_d_cut=6.0 ties d > 6 A bins to smooth Wilson curve instead of sinking on beamstop drop
        ms_lo = miller.build_set(crystal_symmetry=cs, anomalous_flag=False, d_min=2.0)
        fc_lo = ms_lo.structure_factors_from_scatterers(xray_structure=xrs, algorithm="direct").f_calc()
        d_lo_np = ms_lo.d_spacings().data().as_numpy_array()
        ss_lo_np = 1.0 / (4.0 * d_lo_np ** 2)
        fc_lo_np = fc_lo.data().as_numpy_array()
        fm_lo_np = np.ascontiguousarray(fc_lo_np * (-0.20 * np.exp(-18.0 * ss_lo_np)), dtype=np.complex128)
        fmask_lo = fc_lo.customized_copy(data=flex.complex_double(fm_lo_np))
        # Simulate 35% beamstop clipping ONLY on d > 8.0 A reflections
        clip_env = np.where(d_lo_np > 8.0, 0.65, 1.00) * 1.8 * np.exp(-4.0 * ss_lo_np)
        fobs_clip = fc_lo.customized_copy(
            data=flex.complex_double(np.ascontiguousarray(clip_env * (fc_lo_np + fm_lo_np), dtype=np.complex128))
        ).amplitudes().set_observation_type_xray_amplitude()
        fl_lo = fobs_clip.generate_r_free_flags(fraction=0.10, max_free=None, use_lattice_symmetry=False)
        if not isinstance(fl_lo.data(), flex.bool):
            fl_lo = fl_lo.customized_copy(data=(fl_lo.data() == 1))

        fm_untied = mmtbx.f_model.manager(f_obs=fobs_clip, r_free_flags=fl_lo, xray_structure=xrs)
        fm_untied.set_user_f_masks([fmask_lo], fix_k_mask=1.0, low_res_d_cut=0.0)
        fm_untied.update_all_scales(update_f_part1=False, remove_outliers=False, fast=True)

        fm_tied = mmtbx.f_model.manager(f_obs=fobs_clip, r_free_flags=fl_lo, xray_structure=xrs)
        fm_tied.set_user_f_masks([fmask_lo], fix_k_mask=1.0, low_res_d_cut=6.0)
        fm_tied.update_all_scales(update_f_part1=False, remove_outliers=False, fast=True)

        # In fm_tied, residual per-bin multiplier (k_isotropic / k_isotropic_exp) in d > 8 A is held above fm_untied's sink
        ki_un = fm_untied.k_isotropic().as_numpy_array()
        ki_ti = fm_tied.k_isotropic().as_numpy_array()
        if np.any(d_lo_np > 8.0):
            self.assertGreater(float(np.mean(ki_ti[d_lo_np > 8.0])), float(np.mean(ki_un[d_lo_np > 8.0])) + 0.05)

    def test_phenix_k1_end_to_end_zero_cycle_if_phenix_available(self):
        from surfnturf.refine import discover_phenix_python, invoke_phenix_k1_subprocess
        try:
            pp = discover_phenix_python()
        except RuntimeError:
            self.skipTest("phenix.python not available in current environment")

        pdb_txt = (
            "CRYST1   20.000   21.000   22.000  90.00  90.00  90.00 P 21 21 21    4\n"
            "ATOM      1  N   ALA A   1       4.000   5.000   6.000  1.00 12.00           N\n"
            "ATOM      2  CA  ALA A   1       5.450   5.000   6.000  1.00 12.00           C\n"
            "ATOM      3  C   ALA A   1       6.000   6.420   6.000  1.00 12.00           C\n"
            "ATOM      4  O   ALA A   1       5.300   7.420   6.000  1.00 13.00           O\n"
            "ATOM      5  CB  ALA A   1       6.000   4.220   4.820  1.00 13.00           C\n"
            "END\n"
        )
        with tempfile.TemporaryDirectory() as td:
            pdb_p = os.path.join(td, "mini.pdb")
            with open(pdb_p, "w", encoding="utf-8", newline="\n") as f:
                f.write(pdb_txt)
            st = gemmi.read_structure(pdb_p)
            dc = gemmi.DensityCalculatorX()
            dc.d_min = 2.2
            dc.set_grid_cell_and_spacegroup(st)
            dc.put_model_density_on_grid(st[0])
            sf = gemmi.transform_map_to_f_phi(dc.grid, half_l=True).prepare_asu_data(dmin=2.2)
            H = np.asarray(sf.miller_array, dtype=np.int32)
            Fc = np.asarray(sf.value_array, dtype=np.complex128)
            Fp = -0.18 * Fc
            Fo = np.maximum(np.abs(1.15 * (Fc + Fp)), 1.0)
            fl = ((np.arange(len(H)) % 10) == 0).astype(np.float32)

            data_mtz = os.path.join(td, "data.mtz")
            m_d = gemmi.Mtz(with_base=True)
            m_d.cell = st.cell
            m_d.spacegroup = gemmi.find_spacegroup_by_name("P 21 21 21")
            m_d.add_dataset("xtal")
            m_d.add_column("FP", "F")
            m_d.add_column("SIGFP", "Q")
            m_d.add_column("R-free-flags", "I")
            m_d.set_data(np.column_stack([H, Fo, 0.05 * Fo + 0.1, fl]).astype(np.float32))
            m_d.write_to_file(data_mtz)

            fpart_mtz = os.path.join(td, "fpart.mtz")
            m_p = gemmi.Mtz(with_base=True)
            m_p.cell = st.cell
            m_p.spacegroup = m_d.spacegroup
            m_p.add_dataset("bulk")
            m_p.add_column("FPART", "F")
            m_p.add_column("PHIPART", "P")
            m_p.set_data(np.column_stack([H, np.abs(Fp), np.degrees(np.angle(Fp))]).astype(np.float32))
            m_p.write_to_file(fpart_mtz)

            e2e_log = os.path.join(td, "e2e.log")
            try:
                invoke_phenix_k1_subprocess(
                    pp,
                    [
                        pdb_p,
                        data_mtz,
                        "refinement.main.number_of_macro_cycles=0",
                        f"refinement.input.bulk_solvent_map.file_name={fpart_mtz}",
                        "output.export_final_f_model=True",
                        "output.prefix=e2e",
                        "--overwrite",
                    ],
                    fix_k_mask=1.0,
                    cwd=td,
                    log_path=e2e_log,
                )
            except RuntimeError as exc:
                log_txt = ""
                if os.path.isfile(e2e_log):
                    with open(e2e_log, "r", encoding="utf-8", errors="replace") as lf:
                        log_txt = lf.read()
                comb = f"{exc}\n{log_txt}"
                if "molprobity.reduce" in comb or "reduce: not found" in comb:
                    self.skipTest("Host Phenix installation lacks molprobity.reduce")
                raise
            fm_out = os.path.join(td, "e2e_001_f_model.mtz")
            map_out = os.path.join(td, "e2e_001.mtz")
            self.assertTrue(os.path.isfile(fm_out))
            self.assertTrue(os.path.isfile(map_out))
            metrics = inspect_fmodel_mtz_metrics(fm_out)
            self.assertAlmostEqual(metrics["k_mask_min"], 1.0, places=5)
            self.assertAlmostEqual(metrics["k_mask_max"], 1.0, places=5)
            m_coeffs = gemmi.read_mtz_file(map_out)
            self.assertIn("FOFCWT", m_coeffs.column_labels())


if __name__ == "__main__":
    unittest.main()
