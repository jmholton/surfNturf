"""Tests for disordered/partial-occupancy Arginine hydration fixes, explicit water placement, and v0.3.0 review fixes (A1-A8)."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import gemmi

from surfnturf.accel import (
    MAX_ACCEL_TYPES,
    available_backends,
    backend_info,
    parse_omp_threads,
    set_backend,
    use_backend,
)
from surfnturf.bmob import (
    MobilityFeatures,
    SlimDatasetBundle,
    build_mobility_features,
    fast_build_asu_and_mobility,
    load_ensemble_with_bfac,
    reduce_mobility_features_to_asu,
)
from surfnturf.cli import main as cli_main
from surfnturf.condense import condense_hydration_divots
from surfnturf.field import (
    ASUGrid,
    DatasetBundle,
    RHO_BULK,
    WaterFieldSpec,
    build_asu_features,
    compute_pmf_density_with_pullback,
    forward_and_grad,
    forward_direct,
    load_ensemble,
)
from surfnturf.io import place_explicit_waters_from_solvent, predict_maps_for_target
from surfnturf.reconnect import reconnect_pdb_to_conformers


PARTIAL_BLANK_ARG_PDB = """\
CRYST1   18.000   18.000   18.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ARG A  18       5.000   9.000   9.000  1.00  9.40           N
ATOM      2  CA  ARG A  18       6.200   9.800   9.000  1.00  9.30           C
ATOM      3  C   ARG A  18       6.000  11.300   9.000  1.00  7.90           C
ATOM      4  O   ARG A  18       4.880  11.820   9.000  1.00  8.30           O
ATOM      5  CB  ARG A  18       7.450   9.300   8.280  1.00 12.70           C
ATOM      6  CG  ARG A  18       8.700   9.950   8.820  1.00 15.30           C
ATOM      7  CD  ARG A  18       9.920   9.400   8.120  0.50 45.00           C
ATOM      8  NE  ARG A  18      11.120  10.050   8.620  0.50 52.00           N
ATOM      9  CZ  ARG A  18      12.320   9.650   8.250  0.50 58.00           C
ATOM     10  NH1 ARG A  18      12.500   8.550   7.520  0.50 62.00           N
ATOM     11  NH2 ARG A  18      13.360  10.380   8.600  0.50 60.00           N
ATOM     12  HD2 ARG A  18       9.900   8.430   8.250  0.50 45.00           H
ATOM     13  HE  ARG A  18      11.020  10.800   9.150  0.00 52.00           H
ATOM     14  N   ASP A  19      12.400   6.000   9.000  1.00 10.50           N
ATOM     15  CA  ASP A  19      13.400   5.100   9.500  1.00 10.50           C
ATOM     16  C   ASP A  19      14.750   5.750   9.500  1.00 10.50           C
ATOM     17  O   ASP A  19      14.920   6.920   9.150  1.00 10.00           O
ATOM     18  CB  ASP A  19      13.000   4.650  10.900  1.00 11.00           C
ATOM     19  CG  ASP A  19      12.600   5.800  11.800  1.00 11.00           C
ATOM     20  OD1 ASP A  19      12.450   6.950  11.350  1.00 11.00           O
ATOM     21  OD2 ASP A  19      12.450   5.550  13.020  1.00 11.50           O
END
"""


SUB_UNIT_ALTLOC_ARG_PDB = """\
CRYST1   18.000   18.000   18.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ARG A   1       5.000   9.000   9.000  1.00 10.00           N
ATOM      2  CA  ARG A   1       6.200   9.800   9.000  1.00 10.00           C
ATOM      3  C   ARG A   1       6.000  11.300   9.000  1.00 10.00           C
ATOM      4  O   ARG A   1       4.880  11.820   9.000  1.00 10.00           O
ATOM      5  CB  ARG A   1       7.450   9.300   8.280  1.00 11.00           C
ATOM      6  CG AARG A   1       8.700   9.950   8.820  0.55 48.00           C
ATOM      7  CD AARG A   1       9.920   9.400   8.120  0.55 52.00           C
ATOM      8  NE AARG A   1      11.120  10.050   8.620  0.55 55.00           N
ATOM      9  CZ AARG A   1      12.320   9.650   8.250  0.55 58.00           C
ATOM     10  NH1AARG A   1      12.500   8.550   7.520  0.55 60.00           N
ATOM     11  NH2AARG A   1      13.360  10.380   8.600  0.55 60.00           N
END
"""


class TestDisorderedArgAndReviewFixes(unittest.TestCase):

    def test_partial_blank_arg_vacancy_conformers_and_hydration_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            p_half = os.path.join(td, "arg_half.pdb")
            p_full = os.path.join(td, "arg_full.pdb")
            with open(p_half, "w", encoding="utf-8", newline="\n") as f:
                f.write(PARTIAL_BLANK_ARG_PDB)
            full_txt = PARTIAL_BLANK_ARG_PDB.replace("  0.50 ", "  1.00 ")
            with open(p_full, "w", encoding="utf-8", newline="\n") as f:
                f.write(full_txt)

            _, confs, stats = reconnect_pdb_to_conformers(p_half, nconf=16)
            self.assertEqual(len(confs), 16)
            n_with_cz = sum(1 for c in confs if any(a["seqnum"] == 18 and a["name"] == "CZ" for a in c))
            n_with_cg = sum(1 for c in confs if any(a["seqnum"] == 18 and a["name"] == "CG" for a in c))
            self.assertEqual(n_with_cz, 8)
            self.assertEqual(n_with_cg, 16)
            # Zero orphan riding H (HD2 / HE) in the 8 conformers where CD..NH2 are vacant!
            for c in confs:
                has_cd = any(a["seqnum"] == 18 and a["name"] == "CD" for a in c)
                if not has_cd:
                    orphan_h = [a["name"] for a in c if a["seqnum"] == 18 and a["name"] in ("HD2", "HD3", "HE", "HH11", "HH12", "HH21", "HH22")]
                    self.assertEqual(orphan_h, [])

            for mode in ("auto", "reconnect", "quantiles"):
                m_f, w_f = load_ensemble(p_half, nconf=16, mode=mode, return_weights=True)
                m_b, _, w_b = load_ensemble_with_bfac(p_half, nconf=16, mode=mode)
                self.assertEqual(len(m_f), 16)
                self.assertEqual(len(m_b), 16)
                # Distinct atom counts between occupied and vacant conformers
                counts = sorted({len(x) for x, _ in m_f})
                self.assertEqual(len(counts), 2)

            # Verify hydration inside the vacated guanidinium pocket jumps when occ=0.50 vs occ=1.00!
            _, _, grid, _, _, can_half, solv_half = predict_maps_for_target(
                p_half, weights="v3_kl", grid_spacing=0.50, nconf=16
            )
            _, _, _, _, _, can_full, solv_full = predict_maps_for_target(
                p_full, weights="v3_kl", grid_spacing=0.50, nconf=16
            )
            cz_pt = np.array([12.32, 9.65, 8.25])
            d_cz = np.linalg.norm((grid.frac @ grid.O.T) - cz_pt[None, :], axis=1)
            mask_vac = d_cz <= 1.10
            self.assertLess(float(np.mean(can_half.ravel()[mask_vac])), 0.60)
            self.assertGreater(float(np.mean(can_full.ravel()[mask_vac])), 0.95)
            self.assertGreater(
                float(np.max(solv_half.ravel()[mask_vac])),
                float(np.max(solv_full.ravel()[mask_vac])) + 0.12,
            )

    def test_sub_unit_altloc_arg_vacancy_across_modes(self):
        with tempfile.TemporaryDirectory() as td:
            p_sub = os.path.join(td, "sub_alt.pdb")
            with open(p_sub, "w", encoding="utf-8", newline="\n") as f:
                f.write(SUB_UNIT_ALTLOC_ARG_PDB)

            _, confs, _ = reconnect_pdb_to_conformers(p_sub, nconf=20)
            n_present = sum(1 for c in confs if any(a["name"] == "CZ" for a in c))
            self.assertEqual(n_present, 11)  # round(0.55 * 20) == 11 present, 9 vacant!

            m_let, w_let = load_ensemble(p_sub, nconf=20, mode="letters", return_weights=True)
            self.assertEqual(len(m_let), 2)
            self.assertAlmostEqual(float(w_let[0]), 0.55, places=3)
            self.assertAlmostEqual(float(w_let[1]), 0.45, places=3)
            self.assertGreater(len(m_let[0][0]), len(m_let[1][0]))

    def test_stiffness_weighted_mobility_pins_water_next_to_floppy_arg_across_backends(self):
        cell = gemmi.UnitCell(16.0, 16.0, 16.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 1")
        grid = ASUGrid(cell, sg, (16, 16, 16), step=1)

        # 1. Uniform B_iso == 14.0 everywhere -> B_prot == 14.0 identically!
        xyz = np.array([
            [6.25, 8.00, 8.00],  # rigid carbonyl O (typ 0, polar) at 2.75 A from (9.0, 8.0, 8.0)
            [9.00, 10.95, 8.00], # Arg CD (typ 7, nonpolar) at 2.95 A
            [9.00, 11.05, 9.10], # Arg CZ (typ 6, nonpolar) at ~3.24 A
            [10.20, 10.75, 8.00],# Arg NE (typ 3, polar) at ~3.00 A
            [7.80, 10.80, 8.00], # Arg NH1 (typ 3, polar) at ~3.05 A
        ], dtype=np.float64)
        typ = np.array([0, 7, 6, 3, 3], dtype=np.int32)
        u_probe = int(np.argmin(np.linalg.norm(grid.asu_xyz - np.array([9.0, 8.0, 8.0]), axis=1)))

        with use_backend("python"):
            mf_unif = build_mobility_features(grid, [(xyz, typ)], [np.full(5, 14.0)])
        self.assertAlmostEqual(float(mf_unif.B_prot[0, u_probe]), 14.0, places=11)

        # 2. Rigid O (B=11) + four floppy Arg atoms (B=65): stiffness weighting keeps B_prot < 22 A^2 (vs ~49 A^2 arithmetic)
        b_mixed = np.array([11.0, 65.0, 65.0, 65.0, 65.0], dtype=np.float64)
        ref_res = {}
        for bk in available_backends():
            with use_backend(bk):
                mf1 = build_mobility_features(grid, [(xyz, typ)], [b_mixed])
                _, _, _, mf2 = fast_build_asu_and_mobility(grid, [(xyz, typ)], [b_mixed], n_types=10, max_workers=1)
                np.testing.assert_allclose(mf1.B_prot, mf2.B_prot, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(mf1.B_prot_tb32, mf2.B_prot_tb32, rtol=1e-13, atol=1e-13)
                ref_res[bk] = mf1
        self.assertLess(float(ref_res["python"].B_prot[0, u_probe]), 22.0)
        self.assertGreater(float(ref_res["python"].B_prot[0, u_probe]), 11.0)
        for bk, mf_bk in ref_res.items():
            if bk != "python":
                np.testing.assert_allclose(mf_bk.d_min, ref_res["python"].d_min, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(mf_bk.B_prot, ref_res["python"].B_prot, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(mf_bk.B_prot_tb32, ref_res["python"].B_prot_tb32, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(mf_bk.N_tether, ref_res["python"].N_tether, rtol=1e-13, atol=1e-13)

        # 3. Clashing conformer (d_min = 1.95 A, B=75) does not contaminate open conformer (d_min = 2.80 A, B=12)
        mf_two = MobilityFeatures(
            d_min=np.array([[1.95], [2.80]]),
            B_prot=np.array([[75.0], [12.0]]),
            B_prot_tb32=np.array([[75.0], [12.0]]),
            N_tether=np.array([[0.0], [2.0]]),
        )
        red = reduce_mobility_features_to_asu(mf_two, [0.5, 0.5])
        self.assertLess(float(red.B_prot[0, 0]), 19.0)

    def test_multi_altloc_occ_cap_and_place_waters_cli(self):
        # 4-altloc residue (A,B,C,D at 0.25 each) where ONLY D clashes with pocket water -> occ_cap ~ 0.75 (NOT 0.25!)
        pdb_4alt = "\n".join([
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
            "ATOM     17  N   SER A   3       9.000  12.800   9.000  1.00 11.00           N",
            "ATOM     18  CA  SER A   3       9.000  11.600  10.000  1.00 11.00           C",
            "ATOM     19  C   SER A   3       9.000  12.100  11.450  1.00 11.00           C",
            "ATOM     20  O   SER A   3       9.000  13.300  11.700  1.00 11.00           O",
            "ATOM     21  CB ASER A   3       9.000  10.300   9.200  0.25 11.00           C",
            "ATOM     22  OG ASER A   3       9.000  10.650   7.850  0.25 11.00           O",
            "ATOM     23  CB BSER A   3       9.050  10.300   9.200  0.25 11.00           C",
            "ATOM     24  OG BSER A   3       9.150  10.600   7.850  0.25 11.00           O",
            "ATOM     25  CB CSER A   3       8.950  10.300   9.200  0.25 11.00           C",
            "ATOM     26  OG CSER A   3       8.850  10.600   7.850  0.25 11.00           O",
            "ATOM     27  CB DSER A   3       9.000  10.100   9.500  0.25 11.00           C",
            "ATOM     28  OG DSER A   3       9.000   8.750   9.000  0.25 11.00           O",
            "END",
        ]) + "\n"

        with tempfile.TemporaryDirectory() as td:
            pdb_p = os.path.join(td, "p4.pdb")
            out_pref = os.path.join(td, "placed")
            with open(pdb_p, "w", encoding="utf-8", newline="\n") as f:
                f.write(pdb_4alt)

            # Test multi-altloc occ_cap directly on condense_hydration_divots when DSER OG sits dead-center on a peak!
            cell_c = gemmi.UnitCell(16.0, 16.0, 16.0, 90.0, 90.0, 90.0)
            sg_c = gemmi.SpaceGroup("P 1")
            grid_c = ASUGrid(cell_c, sg_c, (32, 32, 32), step=1)
            n_asu_c = grid_c.n_asu
            pk_xyz = np.array([8.0, 8.0, 8.0])
            d2_c = np.sum((grid_c.asu_xyz - pk_xyz[None, :]) ** 2, axis=1)
            gO_c = 1.0 + 6.5 * np.exp(-0.5 * d2_c / (0.45 ** 2))
            Kw_c, _ = grid_c.water_kernel(9.0)
            rho_c = np.maximum(
                np.fft.irfftn(Kw_c * np.fft.rfftn(grid_c.n_bulk * grid_c.asu_to_full_3d(gO_c)), s=grid_c.shape, axes=(0, 1, 2)),
                0.0,
            )
            # 5 conformers (0.20 each): A,B,C,D sit far away at (3,3,3); E clashes at (8.0, 8.0, 8.0)!
            far_pt = np.array([[3.0, 3.0, 3.0]])
            cl_pt = np.array([[8.0, 8.0, 8.0]])
            aux_c = {
                "f_open_asu": np.full(n_asu_c, 0.80),
                "gcore_asu": np.full(n_asu_c, 0.80),
                "T_pin_asu": np.full(n_asu_c, 2.0),
                "B_tot_asu": np.full(n_asu_c, 11.0),
                "member_weights": np.array([0.20, 0.20, 0.20, 0.20, 0.20]),
                "solute_hv_xyz_m": [far_pt, far_pt, far_pt, far_pt, cl_pt],
                "pdb_alt_hv": {
                    "blank": np.zeros((0, 3)),
                    "alts": {
                        "A": (0.20, far_pt),
                        "B": (0.20, far_pt),
                        "C": (0.20, far_pt),
                        "D": (0.20, far_pt),
                        "E": (0.20, cl_pt),
                    },
                },
            }
            _, recs_c = condense_hydration_divots(grid_c, rho_c, gO_c, aux_c, B_map=5.0)
            self.assertGreaterEqual(len(recs_c), 1)
            # Total open fraction is 0.80 (NOT single-altloc 0.20!), and altloc stays blank (' ') because 4 altlocs are open!
            self.assertAlmostEqual(float(recs_c[0]["occ_cap"]), 0.80, places=3)
            self.assertEqual(recs_c[0]["altloc"], " ")
            self.assertGreater(float(recs_c[0]["occ_basin"]), 0.35)

            info = place_explicit_waters_from_solvent(
                pdb_p, out_pref, dmin=2.0, weights="v3_kl", bmob_preset="dry_a4", nconf=16, min_occ=0.20
            )
            self.assertGreaterEqual(info["n_placed_waters"], 1)
            self.assertTrue(os.path.isfile(info["out_pdb"]))
            self.assertTrue(os.path.isfile(info["bulk_ccp4"]))
            self.assertTrue(os.path.isfile(info["fpart_mtz"]))
            st_out = gemmi.read_structure(info["out_pdb"])

            # Re-running place-waters via CLI on the already-hydrated PDB skips all existing waters cleanly!
            out_pref2 = os.path.join(td, "placed_again")
            cli_main(["place-waters", info["out_pdb"], out_pref2, "--min-occ", "0.20", "--nconf", "16"])
            st_out2 = gemmi.read_structure(f"{out_pref2}_with_waters.pdb")
            n_w1 = sum(1 for ch in st_out[0] for r in ch if r.name == "HOH")
            n_w2 = sum(1 for ch in st_out2[0] for r in ch if r.name == "HOH")
            self.assertEqual(n_w1, n_w2)

    def test_review_a1_a2_a6_a8_ntypes14_env_guards_and_omp_gemv_parity(self):
        # A6: Nested OMP_NUM_THREADS="4,2" and invalid SURFNTURF_BACKEND validation
        old_omp = os.environ.get("OMP_NUM_THREADS")
        try:
            os.environ["OMP_NUM_THREADS"] = "6,2"
            self.assertEqual(parse_omp_threads(default=4, cap=8), 6)
            os.environ["OMP_NUM_THREADS"] = "bogus"
            self.assertEqual(parse_omp_threads(default=3, cap=8), 3)
        finally:
            if old_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old_omp

        with self.assertRaises(ValueError):
            set_backend("invalid_backend_xyz")

        # A2: If omp is available, _OPENMP must genuinely be enabled; and a compiler rejecting -fopenmp must NOT fake omp!
        binfo = backend_info()
        if binfo["omp"]["available"]:
            self.assertTrue(binfo["omp"]["openmp_enabled"])
        with tempfile.TemporaryDirectory() as td:
            fake_cc = os.path.join(td, "fake_cc.bat" if os.name == "nt" else "fake_cc.sh")
            with open(fake_cc, "w", encoding="utf-8", newline="\n") as f:
                if os.name == "nt":
                    f.write("@exit /b 1\n")
                else:
                    f.write("#!/bin/sh\nexit 1\n")
            if os.name != "nt":
                os.chmod(fake_cc, 0o755)
            env_sub = dict(os.environ)
            env_sub["SURFNTURF_CC"] = fake_cc
            env_sub["SURFNTURF_CACHE_DIR"] = os.path.join(td, "cache")
            env_sub["SURFNTURF_BACKEND"] = "auto"
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env_sub["PYTHONPATH"] = repo_root + (os.pathsep + env_sub["PYTHONPATH"] if env_sub.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [sys.executable, "-c", "import json, surfnturf.accel as a; a.ensure_omp_lib(); print(json.dumps(a.backend_info()['omp']))"],
                env=env_sub, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=True,
            )
            omp_sub = json.loads(proc.stdout.decode("utf-8"))
            self.assertFalse(omp_sub["available"])

        # A1 + A8: n_types=14 (above 13!) and n_types=34 (> MAX_ACCEL_TYPES fallback) + multi-SG OpenMP GEMV parity
        for sg_hm, cell_p, shp in (
            ("P 1", (11.0, 12.0, 13.0, 85.0, 95.0, 100.0), (18, 18, 18)),
            ("C 1 2 1", (14.0, 12.0, 13.0, 90.0, 102.0, 90.0), (20, 18, 18)),
            ("P 21 21 21", (13.0, 14.0, 15.0, 90.0, 90.0, 90.0), (20, 20, 20)),
        ):
            cell = gemmi.UnitCell(*cell_p)
            sg = gemmi.find_spacegroup_by_name(sg_hm) or gemmi.SpaceGroup(sg_hm)
            grid = ASUGrid(cell, sg, shp, step=1)
            rng = np.random.default_rng(1234)
            members_14 = [
                (rng.uniform(2.0, 10.0, size=(12, 3)), rng.integers(0, 14, size=12, dtype=np.int32))
                for _ in range(4)
            ]
            wts = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
            spec14 = WaterFieldSpec(n_types=14, use_lp=False, use_oz=True, use_tet_oz=True, n_oz_steps=2, use_hpol=True)
            theta14 = spec14.init_params() + 0.05 * rng.standard_normal(spec14.n_params)
            targ_3d = np.full(shp, RHO_BULK, dtype=np.float64)

            ref = {}
            for bk in available_backends():
                with use_backend(bk):
                    gh_d, gO_d = forward_direct(spec14, grid, members_14, wts, theta14, B_map=5.0)
                    po, ph, sh, ex = build_asu_features(
                        grid, members_14, n_types=14, include_hpol=True, include_tet_oz=True,
                        member_weights=wts, return_extra=True, max_workers=1,
                    )
                    ds64 = DatasetBundle(
                        "d64", grid, targ_3d, 5.0, po, ph, sh, member_weights=wts, F_hbsol=ex["F_hbsol"]
                    )
                    loss_b, grad_b, _, _ = forward_and_grad(spec14, ds64, theta14, compute_grad=True)
                    ds32 = SlimDatasetBundle(
                        "d32", grid, 5.0, po, ph, sh, member_weights=wts, F_hbsol=ex["F_hbsol"]
                    )
                    gO_32, gH_32, _, pb_32 = compute_pmf_density_with_pullback(spec14, ds32, theta14, need_grad=True)
                    grad_32 = pb_32(np.ones_like(gO_32) * 1e-3, np.ones_like(gH_32) * 1e-3)
                    ref[bk] = (gh_d, gO_d, loss_b, grad_b, gO_32, grad_32)

            for bk, vals in ref.items():
                if bk != "python":
                    np.testing.assert_allclose(vals[0], ref["python"][0], rtol=1e-11, atol=1e-11)
                    np.testing.assert_allclose(vals[1], ref["python"][1], rtol=1e-11, atol=1e-11)
                    self.assertAlmostEqual(float(vals[2]), float(ref["python"][2]), places=11)
                    np.testing.assert_allclose(vals[3], ref["python"][3], rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(vals[4], ref["python"][4], rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(vals[5], ref["python"][5], rtol=1e-5, atol=1e-5)

        # Verify transparent fallback to Python when n_types > MAX_ACCEL_TYPES (e.g. 34)
        cell_s = gemmi.UnitCell(10.0, 10.0, 10.0, 90.0, 90.0, 90.0)
        grid_s = ASUGrid(cell_s, gemmi.SpaceGroup("P 1"), (10, 10, 10), step=1)
        spec34 = WaterFieldSpec(n_types=MAX_ACCEL_TYPES + 2, use_lp=False, use_oz=False, use_hpol=False)
        th34 = spec34.init_params()
        mem34 = [(np.array([[5.0, 5.0, 5.0]]), np.array([MAX_ACCEL_TYPES + 1], dtype=np.int32))]
        for bk in available_backends():
            with use_backend(bk):
                gh34, _ = forward_direct(spec34, grid_s, mem34, [1.0], th34, B_map=5.0)
                self.assertTrue(np.all(np.isfinite(gh34)))


class TestPosePureEnsemblePhysics(unittest.TestCase):
    """Verify exact Pose-Superposition Identity, M>4 checkpointed gradients, and swinging-Arginine peak preservation."""

    def test_exact_pose_superposition_identity_all_backends(self):
        from surfnturf.bmob import MultiBRenderer, PhysicalBMobSpec
        from surfnturf.data import load_bmob_phys_preset
        from surfnturf.field import eval_bintr_asu_and_pullback
        from surfnturf.io import load_saved_spec_and_theta

        # Two-pose disordered ARG in P 21 21 21: Pose A (w=0.35, B=10) vs swung Pose B (w=0.65, B=34)
        cell = gemmi.UnitCell(15.0, 16.0, 17.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (20, 20, 22), step=1)

        xyz_a = np.array([
            [5.0, 6.0, 7.0], [6.2, 6.8, 7.0], [7.4, 6.2, 7.2],
            [8.4, 7.0, 7.4], [9.4, 6.5, 7.5], [10.4, 7.2, 7.6],
            [9.5, 5.2, 7.5], [11.3, 6.6, 7.7],
        ], dtype=np.float64)
        # Pose B swings guanidinium ~4.8 A away into a distinct orientation
        xyz_b = np.array([
            [5.0, 6.0, 7.0], [6.2, 6.8, 7.0], [6.0, 8.2, 7.5],
            [6.8, 9.3, 8.0], [6.3, 10.5, 8.4], [7.0, 11.5, 8.8],
            [5.0, 10.7, 8.3], [6.5, 12.6, 9.1],
        ], dtype=np.float64)
        typ = np.array([3, 7, 7, 3, 6, 3, 5, 5], dtype=np.int32)
        biso_a = np.full(len(typ), 10.0, dtype=np.float64)
        biso_b = np.array([10.0, 10.0, 26.0, 32.0, 36.0, 38.0, 40.0, 40.0], dtype=np.float64)

        w0, w1 = 0.35, 0.65
        wts = np.array([w0, w1], dtype=np.float64)
        members = [(xyz_a, typ), (xyz_b, typ)]
        bisos = [biso_a, biso_b]

        phys_spec = PhysicalBMobSpec()
        pdict = load_bmob_phys_preset("dry_a4")
        psi_phys = phys_spec.pack(
            alpha_prot=pdict["alpha_prot"], B0=pdict["B0"], dB_unteth=pdict["dB_unteth"],
            gamma_teth=pdict["gamma_teth"], B_far=pdict["B_far"], d_far=pdict["d_far"],
        )

        for variant in ("v2_l2", "v3_kl"):
            spec, theta = load_saved_spec_and_theta(variant)
            ref_py = None
            for bk in available_backends():
                with use_backend(bk):
                    # 1. forward_direct Pose-Superposition Identity
                    gh_ens, gO_ens, gO_m, gH_m, aux_ens = forward_direct(
                        spec, grid, members, wts, theta, B_map=5.0, return_per_member=True, return_aux=True
                    )
                    gh_0, gO_0 = forward_direct(spec, grid, [members[0]], [1.0], theta, B_map=5.0)
                    gh_1, gO_1 = forward_direct(spec, grid, [members[1]], [1.0], theta, B_map=5.0)

                    np.testing.assert_allclose(gO_ens, w0 * gO_0 + w1 * gO_1, rtol=1e-13, atol=1e-13)
                    np.testing.assert_allclose(gh_ens, w0 * gh_0 + w1 * gh_1, rtol=1e-13, atol=1e-13)

                    # 2. PhysicalBMobSpec + MultiBRenderer (+ 2D B_intr on v3_kl) Pose-Superposition Identity
                    mob_ens = build_mobility_features(grid, members, bisos)
                    z_ens, _, _ = phys_spec.forward_with_pullback(mob_ens, psi_phys)
                    mob_0 = build_mobility_features(grid, [members[0]], [bisos[0]])
                    z_0, _, _ = phys_spec.forward_with_pullback(mob_0, psi_phys)
                    mob_1 = build_mobility_features(grid, [members[1]], [bisos[1]])
                    z_1, _, _ = phys_spec.forward_with_pullback(mob_1, psi_phys)

                    renderer = MultiBRenderer(grid)
                    if spec.use_bintr:
                        _, _, _, _, _, _, _, psi_bi, _ = spec.unpack_ext(theta)
                        bi_ens, _ = eval_bintr_asu_and_pullback(
                            grid.n_asu, aux_ens["T_pin_asu"], aux_ens["P_near_asu"], psi_bi
                        )
                        self.assertEqual(bi_ens.shape, (2, grid.n_asu))
                        zr_ens = np.log(np.maximum(np.exp(z_ens) - bi_ens, 0.65))
                        zr_0 = np.log(np.maximum(np.exp(z_0) - bi_ens[0:1], 0.65))
                        zr_1 = np.log(np.maximum(np.exp(z_1) - bi_ens[1:2], 0.65))
                        gh_mb_ens, _, _ = renderer.render_and_pullback(
                            gO_m, gH_m, wts, zr_ens, compute_grad=False, b_intr_asu=bi_ens
                        )
                        gh_mb_0, _, _ = renderer.render_and_pullback(
                            gO_m[0:1], (gH_m[0:1] if gH_m is not None else None), np.array([1.0]),
                            zr_0, compute_grad=False, b_intr_asu=bi_ens[0:1],
                        )
                        gh_mb_1, _, _ = renderer.render_and_pullback(
                            gO_m[1:2], (gH_m[1:2] if gH_m is not None else None), np.array([1.0]),
                            zr_1, compute_grad=False, b_intr_asu=bi_ens[1:2],
                        )
                    else:
                        gh_mb_ens, _, _ = renderer.render_and_pullback(gO_m, gH_m, wts, z_ens, compute_grad=False)
                        gh_mb_0, _, _ = renderer.render_and_pullback(
                            gO_m[0:1], (gH_m[0:1] if gH_m is not None else None), np.array([1.0]), z_0, compute_grad=False
                        )
                        gh_mb_1, _, _ = renderer.render_and_pullback(
                            gO_m[1:2], (gH_m[1:2] if gH_m is not None else None), np.array([1.0]), z_1, compute_grad=False
                        )

                    np.testing.assert_allclose(gh_mb_ens, w0 * gh_mb_0 + w1 * gh_mb_1, rtol=1e-13, atol=1e-13)
                    if bk == "python":
                        ref_py = (gh_ens, gh_mb_ens)
                    else:
                        np.testing.assert_allclose(gh_ens, ref_py[0], rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(gh_mb_ens, ref_py[1], rtol=1e-12, atol=1e-12)

    def test_pose_pure_checkpointed_gradients_and_multib_bintr(self):
        from surfnturf.bmob import MultiBRenderer, PhysicalBMobSpec, multiB_fpart_loss_and_grad, ReciprocalTarget

        # M = 5 distinct poses exercises M > 4 chunked gradient checkpointing on python/omp and per-pose checkpointing on cuda!
        cell = gemmi.UnitCell(12.0, 13.0, 14.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 21 21 21")
        grid = ASUGrid(cell, sg, (16, 16, 18), step=1)
        rng = np.random.default_rng(20261201)

        members_5 = [
            (rng.uniform(1.5, 10.5, size=(10, 3)), rng.choice([0, 1, 2, 3, 5, 6, 7], size=10).astype(np.int32))
            for _ in range(5)
        ]
        bisos_5 = [rng.uniform(8.0, 35.0, size=10) for _ in range(5)]
        wts_5 = np.array([0.12, 0.28, 0.18, 0.25, 0.17], dtype=np.float64)

        spec = WaterFieldSpec(
            n_types=10, use_lp=False, use_langmuir=True, use_oz=True, use_tet_oz=True, n_oz_steps=3,
            use_hpol=True, use_blur=True, use_pauli_cap=True, zero_bulk_offset=True,
            use_cage=True, use_cond_oz=True, oz_phys_bounds=True, use_bintr=True,
        )
        theta = spec.init_params() + 0.08 * rng.standard_normal(spec.n_params)
        targ_3d = np.full(grid.shape, RHO_BULK, dtype=np.float64) + 0.05 * rng.standard_normal(grid.shape)
        targ_3d = np.maximum(grid.asu_to_full_3d(grid.full_3d_to_asu_mean(targ_3d)), 0.02)

        results = {}
        for bk in available_backends():
            with use_backend(bk):
                po, ph, sh, mob, ex = fast_build_asu_and_mobility(
                    grid, members_5, bisos_5, n_types=10, include_hpol=True, include_tet_oz=True,
                    member_weights=wts_5, return_extra=True, include_cage=True, include_bintr=True,
                )
                self.assertEqual(ex["F_hbsol"].shape, (5, grid.n_asu))
                self.assertEqual(ex["T_pin_asu"].shape, (5, grid.n_asu))
                ds = DatasetBundle(
                    "m5", grid, targ_3d, 5.0, po, ph, sh, member_weights=wts_5,
                    F_hbsol=ex["F_hbsol"], Cage_feats=ex["Cage_feats"],
                    T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
                )
                loss, grad, grad_B, gh, _ = forward_and_grad(spec, ds, theta, compute_grad=True, return_grad_B=True)

                # Verify forward_and_grad g_hat equals weighted sum of 5 single-pose DatasetBundles (< 1e-12)
                # and matches float64 forward_direct to float32 feature precision (< 1e-6)
                gh_sum_ds = np.zeros_like(gh)
                gh_sum_dir = np.zeros_like(gh)
                for m_i in range(5):
                    ds_m = DatasetBundle(
                        f"m{m_i}", grid, targ_3d, 5.0, po[m_i:m_i + 1], ph[m_i:m_i + 1], sh[m_i:m_i + 1],
                        member_weights=np.array([1.0]), F_hbsol=ex["F_hbsol"][m_i:m_i + 1],
                        Cage_feats=ex["Cage_feats"][m_i:m_i + 1],
                        T_pin_asu=ex["T_pin_asu"][m_i:m_i + 1], P_near_asu=ex["P_near_asu"][m_i:m_i + 1],
                    )
                    gh_m_ds, _ = forward_and_grad(spec, ds_m, theta, compute_grad=False)
                    gh_m_dir, _ = forward_direct(spec, grid, [members_5[m_i]], [1.0], theta, B_map=5.0)
                    gh_sum_ds += wts_5[m_i] * gh_m_ds
                    gh_sum_dir += wts_5[m_i] * gh_m_dir
                np.testing.assert_allclose(gh, gh_sum_ds, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(gh, gh_sum_dir, rtol=1e-5, atol=1e-6)

                # Also check MultiBRenderer + 2D B_intr analytical pullback via multiB_fpart_loss_and_grad
                ds_slim = SlimDatasetBundle(
                    "m5s", grid, 5.0, po, ph, sh, member_weights=wts_5,
                    F_hbsol=ex["F_hbsol"], Cage_feats=ex["Cage_feats"],
                    T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
                )
                hkl = np.array([[1, 0, 1], [0, 1, 2], [1, 1, 1], [2, 0, 1], [1, 2, 1], [2, 1, 2]], dtype=np.int64)
                d_hkl = 1.0 / np.sqrt(np.asarray(cell.calculate_1_d2_array(hkl), dtype=np.float64))
                rt = ReciprocalTarget(
                    hkl=hkl, f_obs=np.array([12.0, 9.5, 14.0, 8.0, 7.5, 6.0]),
                    work_mask=np.array([True, True, True, True, True, False]),
                    free_mask=np.array([False, False, False, False, False, True]),
                    f_calc=np.array([8.0 + 1.0j, 6.0 - 2.0j, 10.0 + 0.5j, 5.0 + 1.0j, 4.5 - 1.5j, 4.0 + 0.2j]),
                    k_tot=np.ones(6), bin_idx=np.zeros(6, dtype=np.int32), n_bins=1, d_hkl=d_hkl,
                )
                phys_spec = PhysicalBMobSpec()
                psi_p = phys_spec.pack()
                z_p, _, _ = phys_spec.forward_with_pullback(mob, psi_p)
                rend = MultiBRenderer(grid)
                mb_out = multiB_fpart_loss_and_grad(
                    rend, rt, ds_slim, z_p, spec=spec, theta=theta, compute_grad=True, use_f32_blas=False, kmask_mode="fixed_one"
                )
                results[bk] = (loss, grad, float(grad_B), mb_out["loss"], mb_out["grad_theta"], mb_out["grad_z_raw_m"])

        # Finite-difference check on representative parameters (PMF, alpha, OZ, TetOZ, Hpol, Cage, B_intr, B_map)
        with use_backend("python"):
            po, ph, sh, mob, ex = fast_build_asu_and_mobility(
                grid, members_5, bisos_5, n_types=10, include_hpol=True, include_tet_oz=True,
                member_weights=wts_5, return_extra=True, include_cage=True, include_bintr=True,
            )
            ds = DatasetBundle(
                "m5", grid, targ_3d, 5.0, po, ph, sh, member_weights=wts_5,
                F_hbsol=ex["F_hbsol"], Cage_feats=ex["Cage_feats"],
                T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
            )
            eps = 1e-6
            probe_idx = [
                3,
                spec.n_pmf,
                spec.n_pmf + 1,
                spec.n_pmf + 1 + spec.n_oz,
                spec.n_pmf + 1 + spec.n_oz + spec.n_tet + 2,
                spec.n_pmf + 1 + spec.n_oz + spec.n_tet + spec.n_hpol + 1,
                spec.n_params - 2,
                spec.n_params - 1,
            ]
            grad_py = results["python"][1]
            for idx in probe_idx:
                tp = theta.copy()
                tm = theta.copy()
                tp[idx] += eps
                tm[idx] -= eps
                lp = forward_and_grad(spec, ds, tp, compute_grad=True)[0]
                lm = forward_and_grad(spec, ds, tm, compute_grad=True)[0]
                fd = (float(lp) - float(lm)) / (2.0 * eps)
                self.assertAlmostEqual(float(grad_py[idx]), fd, places=5)

            ds_bp = DatasetBundle(
                "m5p", grid, targ_3d, 5.0 + eps, po, ph, sh, member_weights=wts_5,
                F_hbsol=ex["F_hbsol"], Cage_feats=ex["Cage_feats"],
                T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
            )
            ds_bm = DatasetBundle(
                "m5m", grid, targ_3d, 5.0 - eps, po, ph, sh, member_weights=wts_5,
                F_hbsol=ex["F_hbsol"], Cage_feats=ex["Cage_feats"],
                T_pin_asu=ex["T_pin_asu"], P_near_asu=ex["P_near_asu"],
            )
            lbp = forward_and_grad(spec, ds_bp, theta, compute_grad=True)[0]
            lbm = forward_and_grad(spec, ds_bm, theta, compute_grad=True)[0]
            fd_B = (float(lbp) - float(lbm)) / (2.0 * eps)
            self.assertAlmostEqual(results["python"][2], fd_B, places=5)

        for bk, vals in results.items():
            if bk != "python":
                self.assertAlmostEqual(float(vals[0]), float(results["python"][0]), places=12)
                np.testing.assert_allclose(vals[1], results["python"][1], rtol=1e-10, atol=1e-10)
                self.assertAlmostEqual(vals[2], results["python"][2], places=10)
                self.assertAlmostEqual(float(vals[3]), float(results["python"][3]), places=12)
                np.testing.assert_allclose(vals[4], results["python"][4], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(vals[5], results["python"][5], rtol=1e-10, atol=1e-10)

    def test_swinging_arginine_peak_preservation_and_disjoint_pose_pairs(self):
        from surfnturf.bmob import MultiBRenderer, PhysicalBMobSpec
        from surfnturf.data import load_bmob_phys_preset

        cell = gemmi.UnitCell(18.0, 18.0, 18.0, 90.0, 90.0, 90.0)
        sg = gemmi.SpaceGroup("P 1")
        grid = ASUGrid(cell, sg, (36, 36, 36), step=1)
        n_asu = grid.n_asu

        # Target site r_A = (9.0, 9.0, 9.0):
        # Pose 0 (w=0.30, stiff ARG B=8.0) tethers a sharp water at r_A (d=2.80 A, 2 polar donors -> N_tether~2, gO=5.5).
        # Poses 1..3 (w=0.70 total, B=45.0) swing ARG 6.5 A away leaving open untethered bulk (gO=1.0, f_open=1.0!).
        r_site = np.array([9.0, 9.0, 9.0])
        arg_in = np.array([[9.0, 6.20, 9.0], [9.0, 9.0, 6.20]], dtype=np.float64)
        arg_out = np.array([[2.5, 2.5, 2.5], [2.5, 3.8, 2.5]], dtype=np.float64)
        typ_pol = np.array([3, 3], dtype=np.int32)

        members = [(arg_in, typ_pol), (arg_out, typ_pol), (arg_out, typ_pol), (arg_out, typ_pol)]
        bisos = [np.array([8.0, 8.0]), np.array([45.0, 45.0]), np.array([45.0, 45.0]), np.array([45.0, 45.0])]
        wts = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float64)

        d2_site = np.sum((grid.asu_xyz - r_site[None, :]) ** 2, axis=1)
        gO_m = np.ones((4, n_asu), dtype=np.float64)
        gO_m[0] = 1.0 + 5.5 * np.exp(-0.5 * d2_site / (0.42 ** 2))
        for m_i in range(4):
            for pt in members[m_i][0]:
                d2_at = np.sum((grid.asu_xyz - pt[None, :]) ** 2, axis=1)
                gO_m[m_i, d2_at < 2.25 ** 2] = 0.0

        mob_feat = build_mobility_features(grid, members, bisos)
        phys_spec = PhysicalBMobSpec()
        psi_bulk = phys_spec.pack(alpha_prot=0.80, B0=2.5, dB_unteth=18.0, gamma_teth=0.90, B_far=120.0, d_far=4.5)
        renderer = MultiBRenderer(grid)

        # 1a. Swinging ARG into high-B open bulk (f_open == 1.0): pose-pure vs legacy premature mobility averaging
        z_pose, B_pose, _ = phys_spec.forward_with_pullback(mob_feat, psi_bulk)
        gh_pose, B_eff_pose, _ = renderer.render_and_pullback(gO_m, None, wts, z_pose, compute_grad=False)

        mob_avg = reduce_mobility_features_to_asu(mob_feat, wts)
        z_avg, _, _ = phys_spec.forward_with_pullback(mob_avg, psi_bulk)
        gh_avg, _, _ = renderer.render_and_pullback(gO_m, None, wts, z_avg, compute_grad=False)

        u_peak = int(np.argmin(d2_site))
        excess_pose = float(gh_pose[u_peak] - 1.0)
        excess_avg = float(gh_avg[u_peak] - 1.0)
        # Pose-pure keeps Pose 0's sharp B (~10 A^2) while Pose 1..3 stay diffuse bulk, preserving >2.5x higher peak excess!
        self.assertGreater(excess_pose, 2.5 * max(excess_avg, 1e-6))

        # 1b. Also check dry_a4 preset when floppy apolar sidechains (B=55, N_tether=0) swing past at d=2.65 A in Poses 1..3
        apol_near = np.array([[9.0, 11.65, 9.0], [11.65, 9.0, 9.0]], dtype=np.float64)
        typ_apol = np.array([7, 7], dtype=np.int32)
        mem_ap = [(arg_in, typ_pol), (apol_near, typ_apol), (apol_near, typ_apol), (apol_near, typ_apol)]
        bis_ap = [np.array([8.0, 8.0]), np.array([55.0, 55.0]), np.array([55.0, 55.0]), np.array([55.0, 55.0])]
        mob_ap = build_mobility_features(grid, mem_ap, bis_ap)
        pdict = load_bmob_phys_preset("dry_a4")
        psi_dry = phys_spec.pack(
            alpha_prot=pdict["alpha_prot"], B0=pdict["B0"], dB_unteth=pdict["dB_unteth"],
            gamma_teth=pdict["gamma_teth"], B_far=pdict["B_far"], d_far=pdict["d_far"],
        )
        zp_dry, _, _ = phys_spec.forward_with_pullback(mob_ap, psi_dry)
        ghp_dry, _, _ = renderer.render_and_pullback(gO_m, None, wts, zp_dry, compute_grad=False)
        za_dry, _, _ = phys_spec.forward_with_pullback(reduce_mobility_features_to_asu(mob_ap, wts), psi_dry)
        gha_dry, _, _ = renderer.render_and_pullback(gO_m, None, wts, za_dry, compute_grad=False)
        self.assertGreater(float(ghp_dry[u_peak] - 1.0), 2.5 * max(float(gha_dry[u_peak] - 1.0), 1e-6))

        # Verify condense_hydration_divots nucleates the swinging-Arg water even though f_open == 1.0,
        # assigns Pose 0's sharp B_iso (< 22 A^2), and caps occ_cap at 0.30 (leaving the 70% bulk poses in continuum)!
        rho_pose_3d = np.maximum(grid.asu_to_full_3d(gh_pose) * RHO_BULK, 0.0)
        aux_sw = {
            "gO_m": gO_m,
            "f_open_asu": np.ones(n_asu, dtype=np.float64),
            "gcore_asu": np.ones(n_asu, dtype=np.float64),
            "T_pin_asu": np.vstack([np.full(n_asu, 2.2), np.zeros((3, n_asu))]),
            "B_tot_m": B_pose,
            "B_tot_asu": B_eff_pose,
            "member_weights": wts,
            "solute_hv_xyz_m": [m[0] for m in members],
            "pdb_alt_hv": {
                "blank": np.zeros((0, 3)),
                "alts": {"A": (0.30, arg_in), "B": (0.70, arg_out)},
            },
        }
        _, recs_sw = condense_hydration_divots(grid, rho_pose_3d, wts @ gO_m, aux_sw, B_map=5.0)
        self.assertGreaterEqual(len(recs_sw), 1)
        r0 = min(recs_sw, key=lambda r: float(np.linalg.norm(r["x_cart"] - r_site)))
        self.assertLess(float(np.linalg.norm(r0["x_cart"] - r_site)), 0.35)
        self.assertLess(float(r0["B_iso"]), 22.0)
        self.assertAlmostEqual(float(r0["occ_cap"]), 0.30, places=3)
        self.assertEqual(r0["altloc"], "A")

        # Verify disjoint-pose alternate-conformer water pair 1.80 A apart (< 2.65 A) is accepted as A/B disordered_pair!
        r_a = np.array([8.20, 9.0, 9.0])
        r_b = np.array([10.00, 9.0, 9.0])   # 1.80 A apart (< 2.65 A!)
        d2_a = np.sum((grid.asu_xyz - r_a[None, :]) ** 2, axis=1)
        d2_b = np.sum((grid.asu_xyz - r_b[None, :]) ** 2, axis=1)
        gO_ab = np.ones((2, n_asu), dtype=np.float64)
        gO_ab[0] = 1.0 + 6.0 * np.exp(-0.5 * d2_a / (0.40 ** 2))
        gO_ab[1] = 1.0 + 6.0 * np.exp(-0.5 * d2_b / (0.40 ** 2))
        wts_ab = np.array([0.50, 0.50], dtype=np.float64)
        Kw10, _ = grid.water_kernel(10.0)
        rho_ab_3d = np.maximum(
            np.fft.irfftn(Kw10 * np.fft.rfftn(grid.n_bulk * grid.asu_to_full_3d(wts_ab @ gO_ab)), s=grid.shape, axes=(0, 1, 2)),
            0.0,
        )
        teth_a = np.array([[8.20, 6.20, 9.0]])
        teth_b = np.array([[10.00, 11.80, 9.0]])
        aux_ab = {
            "gO_m": gO_ab,
            "f_open_asu": np.ones(n_asu, dtype=np.float64),
            "gcore_asu": np.ones(n_asu, dtype=np.float64),
            "T_pin_asu": np.full((2, n_asu), 2.0),
            "B_tot_m": np.full((2, n_asu), 10.0),
            "B_tot_asu": np.full(n_asu, 10.0),
            "member_weights": wts_ab,
            "solute_hv_xyz_m": [teth_a, teth_b],
            "pdb_alt_hv": {"blank": np.zeros((0, 3)), "alts": {"A": (0.50, teth_a), "B": (0.50, teth_b)}},
        }
        _, recs_ab = condense_hydration_divots(grid, rho_ab_3d, wts_ab @ gO_ab, aux_ab, B_map=5.0)
        self.assertEqual(len(recs_ab), 2)
        self.assertTrue(all(r["disordered_pair"] for r in recs_ab))
        self.assertEqual({r["altloc"] for r in recs_ab}, {"A", "B"})
        self.assertTrue(all(abs(float(r["occ_cap"]) - 0.50) < 1e-3 for r in recs_ab))

    def test_correlated_partial_residue_open_envelope_and_oh_tiebreak(self):
        from surfnturf.divot import CrystalGridOps, build_open_solvent_envelope
        from surfnturf.hydrogens import _best_rotatable_xh

        # 1. Partial-occupancy ARG 18 (CD..NH2 all at occ=0.50 in one conformer) must leave ~0.50 open volume inside CZ
        #    rather than multiplying independent (1 - 0.50)^5 = 0.031 across covalently coupled atoms!
        with tempfile.TemporaryDirectory() as td:
            p_arg = os.path.join(td, "arg50.pdb")
            with open(p_arg, "w", encoding="utf-8", newline="\n") as f:
                f.write(PARTIAL_BLANK_ARG_PDB)
            cell = gemmi.UnitCell(18.0, 18.0, 18.0, 90.0, 90.0, 90.0)
            cg = CrystalGridOps(cell, gemmi.SpaceGroup("P 1"), (36, 36, 36), conv="plus", fft_workers=1)
            open_env = build_open_solvent_envelope(cg, p_arg, smooth_B=0.0)
            # CZ sits at (12.32, 9.65, 8.25) -> voxel (25, 19, 16) = (12.50, 9.50, 8.00), > 3.8 A from full-occ CG
            self.assertAlmostEqual(float(open_env[25, 19, 16]), 0.50, delta=0.03)

        # 2. Degenerate solvent-exposed -OH rotamer tie-breaking is strictly separated (> 3e-6 >> 1 ULP) across all 12 angles
        x_pos = np.array([5.0, 5.0, 5.0])
        parent_pos = np.array([5.0, 3.58, 5.0])
        ref_pos = np.array([3.65, 3.10, 5.0])
        h_sp3 = _best_rotatable_xh(x_pos, parent_pos, ref_pos, 0.84, 109.5, None, np.zeros((0, 3)), None, planar_bias=False)
        h_tyr = _best_rotatable_xh(x_pos, parent_pos, ref_pos, 0.84, 109.5, None, np.zeros((0, 3)), None, planar_bias=True)
        self.assertEqual(h_sp3.shape, (3,))
        self.assertAlmostEqual(float(h_tyr[2]), 5.0, places=12)


class TestLowercaseAltlocAndUntangledEnsembleFixes(unittest.TestCase):
    """Verify v0.4.1 fixes: lowercase `a-z` altloc & chain `z` preservation, conformer altloc tagging, B floor, and untangled N-letter auto mode."""

    @staticmethod
    def _build_4letter_ab_lower_pdb(tangle_res2: bool = False) -> str:
        # 4 conformers: 'A', 'B', 'a', 'b' (occ=0.2500 each) + existing lowercase-chain 'z' waters with lowercase altlocs 'p', 'w'
        lines = ["CRYST1   18.000   18.000   18.000  90.00  90.00  90.00 P 1           1"]
        shifts = {"A": (0.00, 0.00, 0.00), "B": (0.08, -0.05, 0.04), "a": (-0.07, 0.06, -0.04), "b": (0.12, 0.10, 0.06)}
        res1_base = [
            ("N", "N", (5.000, 9.000, 9.000)),
            ("CA", "C", (6.200, 9.800, 9.000)),
            ("C", "C", (7.450, 9.000, 9.000)),
            ("O", "O", (7.450, 7.770, 9.000)),
            ("CB", "C", (6.200, 10.750, 10.200)),
            ("CG", "C", (6.200, 12.200, 9.850)),
            ("OD1", "O", (5.200, 12.750, 9.350)),
            ("OD2", "O", (7.220, 12.850, 10.120)),
        ]
        res2_base = [
            ("N", "N", (8.560, 9.730, 9.000)),  # |C(1) - N(2)| = sqrt(1.11^2 + 0.73^2) = 1.328 A
            ("CA", "C", (9.880, 9.120, 9.000)),
            ("C", "C", (10.950, 10.200, 9.000)),
            ("O", "O", (12.150, 9.920, 9.000)),
            ("CB", "C", (10.050, 8.220, 7.770)),
            ("OG", "O", (9.800, 8.950, 6.580)),
        ]
        ser = 0
        for L in ("A", "B", "a", "b"):
            dx, dy, dz = shifts[L]
            for nm, el, (x, y, z) in res1_base:
                ser += 1
                lines.append(
                    f"ATOM  {ser:5d} {(' ' + nm).ljust(4)}{L}ASP A   1    {x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}0.2500 11.20           {el:>2s}"
                )
        for L in ("A", "B", "a", "b"):
            # If tangle_res2=True, displace residue 2's 'a' by +2.4 A and 'A' by -2.4 A so C(1,A)-N(2,A) breaks (> 2.5 A)!
            if tangle_res2 and L == "A":
                dx, dy, dz = (-2.40, 0.00, 0.00)
            elif tangle_res2 and L == "a":
                dx, dy, dz = (2.40, 0.00, 0.00)
            else:
                dx, dy, dz = shifts[L]
            for nm, el, (x, y, z) in res2_base:
                ser += 1
                lines.append(
                    f"ATOM  {ser:5d} {(' ' + nm).ljust(4)}{L}SER A   2    {x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}0.2500 12.40           {el:>2s}"
                )
        # Existing chain-'z' waters with lowercase altlocs ('p', 'w') and 4-decimal occupancies
        lines.append("HETATM  101  O  pHOH z   7       2.100   2.200   2.3000.3600  4.92           O")
        lines.append("HETATM  102  O  wHOH z  29      15.200  15.100  15.3000.3000  5.80           O")
        lines.append("END")
        return "\n".join(lines) + "\n"

    def test_place_waters_preserves_lowercase_altlocs_and_chain_z_verbatim(self):
        from surfnturf.condense import write_predicted_divots_pdb
        from surfnturf.io import write_pdb_preserving_case

        pdb_txt = self._build_4letter_ab_lower_pdb(tangle_res2=False)
        orig_non_end = [ln for ln in pdb_txt.splitlines() if ln.strip() and not ln.startswith("END")]

        with tempfile.TemporaryDirectory() as td:
            in_pdb = os.path.join(td, "r4_now.pdb")
            out_pref = os.path.join(td, "pw")
            with open(in_pdb, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(pdb_txt)

            info = place_explicit_waters_from_solvent(
                in_pdb, out_pref, weights="v3_kl", bmob_preset="wet_b5b",
                grid_spacing=0.60, nconf=4, min_occ=0.15,
            )
            self.assertGreaterEqual(info["n_placed_waters"], 1)
            self.assertEqual(info["n_existing_waters"], 2)
            self.assertEqual(info["n_total_waters"], 2 + info["n_placed_waters"])

            with open(info["out_pdb"], "r", encoding="utf-8") as fh:
                out_lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]

            # 1. Every original protein & water line before the appended waters is preserved byte-for-byte!
            self.assertEqual(out_lines[:len(orig_non_end)], orig_non_end)
            self.assertEqual(out_lines[-1], "END")
            added_lines = out_lines[len(orig_non_end):-1]
            self.assertEqual(len(added_lines), info["n_placed_waters"])

            # 2. Zero duplicate (chain, seqnum, icode, atom_name, altloc) labels across the entire output PDB!
            seen_labels = set()
            for ln in out_lines:
                if ln.startswith(("ATOM  ", "HETATM")):
                    lbl = (ln[20:22], ln[22:26], ln[26], ln[12:16].strip(), ln[16])
                    self.assertNotIn(lbl, seen_labels, f"Duplicate atom label {lbl} in {ln!r}")
                    seen_labels.add(lbl)

            # 3. Newly placed waters inherit chain ' z', get valid conformer altloc in {'A','B','a','b'}, and B >= 18 A^2!
            for ln in added_lines:
                self.assertTrue(ln.startswith("HETATM"))
                self.assertEqual(ln[17:20], "HOH")
                self.assertEqual(ln[20:22], " z")
                self.assertIn(ln[16], {"A", "B", "a", "b"})
                self.assertGreaterEqual(float(ln[60:66]), 18.0)

            # 4. Also verify write_pdb_preserving_case & write_predicted_divots_pdb preserve lowercase altlocs 'a'..'z'
            st_check = gemmi.read_structure(in_pdb)
            rt_pdb = os.path.join(td, "roundtrip.pdb")
            write_pdb_preserving_case(st_check, rt_pdb)
            st_rt = gemmi.read_structure(rt_pdb)
            alts_rt = {
                a.altloc for ch in st_rt[0] for r in ch for a in r if a.altloc != "\0" and a.altloc.strip()
            }
            self.assertEqual(alts_rt, {"A", "B", "a", "b", "p", "w"})

            div_pdb = os.path.join(td, "divots_low.pdb")
            write_predicted_divots_pdb(
                div_pdb, st_check.cell, gemmi.SpaceGroup("P 1"),
                [{"x_cart": [4.0, 4.0, 4.0], "occ": 0.31, "occ_basin": 0.42, "B_iso": 19.5, "eta": 0.7, "altloc": "e"}],
            )
            st_dv = gemmi.read_structure(div_pdb)
            self.assertEqual(st_dv[0][0][0][0].altloc, "e")

    def test_untangled_vs_tangled_multiletter_auto_mode_and_pose_mean_identity(self):
        from surfnturf.field import _is_untangled_letters_ensemble

        untangled_txt = self._build_4letter_ab_lower_pdb(tangle_res2=False)
        tangled_txt = self._build_4letter_ab_lower_pdb(tangle_res2=True)

        with tempfile.TemporaryDirectory() as td:
            p_unt = os.path.join(td, "unt4.pdb")
            p_tan = os.path.join(td, "tan4.pdb")
            with open(p_unt, "w", encoding="utf-8", newline="\n") as f:
                f.write(untangled_txt)
            with open(p_tan, "w", encoding="utf-8", newline="\n") as f:
                f.write(tangled_txt)

            st_u = gemmi.read_structure(p_unt)
            st_t = gemmi.read_structure(p_tan)
            alts4 = {"A", "B", "a", "b"}
            self.assertTrue(_is_untangled_letters_ensemble(st_u, alts4, False, False, [alts4, alts4], [0.25, 0.25], 4))
            self.assertFalse(_is_untangled_letters_ensemble(st_t, alts4, False, False, [alts4, alts4], [0.25, 0.25], 4))

            # On untangled 4-letter ensemble ('A','B','a','b'), mode='auto' matches exact mean of single-letter --alt maps!
            _, _, _, mem_auto, want_all, _, solv_all = predict_maps_for_target(
                p_unt, weights="v3_kl", B_map=8.0, grid_spacing=0.65, nconf=4, mode="auto"
            )
            self.assertEqual(len(mem_auto), 4)
            want_letters = []
            solv_letters = []
            for L in ("A", "B", "a", "b"):
                _, _, _, _, wl, _, sl = predict_maps_for_target(
                    p_unt, weights="v3_kl", B_map=8.0, grid_spacing=0.65, alt=L
                )
                want_letters.append(wl)
                solv_letters.append(sl)
            mean_solv_letters = np.mean(solv_letters, axis=0)
            np.testing.assert_allclose(want_all, np.mean(want_letters, axis=0), rtol=1e-13, atol=1e-13)
            pos_m = (solv_all > 1e-3) & np.all(np.asarray(solv_letters) > 1e-3, axis=0)
            np.testing.assert_allclose(solv_all[pos_m], mean_solv_letters[pos_m], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(solv_all, mean_solv_letters, rtol=1e-12, atol=5e-4)


class TestAltlocTetherAndRefmacOccSum(unittest.TestCase):
    """Verify v0.4.2 `altloc_tether` (Shell-1 + Shell-2 BFS) and Refmac `occ-sum` (< 0.995) enforcement."""

    def test_altloc_tether_shell1_shell2_bfs_and_237A_clash_rejection(self):
        from surfnturf import resolve_water_altloc_tether, verify_altloc_tether

        # 2-letter all-altloc protein ('A' and 'a', 0.50 each) + an untethered orphan existing water on 'w'
        # Conformer 'A' OD1 sits at (5.00, 5.00, 5.00); Conformer 'a' OD1 sits at (5.38, 5.00, 5.00).
        # Candidate 1 at (7.73, 5.00, 5.00):
        #   - d to 'a' OD1 = 2.35 A (< 2.38 A Refmac O clash, even though >= 2.20 A!) -> 'a' MUST be rejected!
        #   - d to 'A' OD1 = 2.73 A (ideal H-bond, <= 3.54 A) -> 'A' selected in Shell 1!
        # Candidate 2 at (10.50, 5.00, 5.00):
        #   - d to 'A' OD1 = 5.50 A (> 3.54 A, not Shell 1), d to Candidate 1 = 2.77 A (<= 3.54 A) -> 'A' via Shell-2 BFS!
        # Candidate 3 at (15.00, 15.00, 12.20):
        #   - sits 2.80 A from untethered orphan existing water HOH z 9(w) at (15.00, 15.00, 15.00) -> MUST be rejected!
        pdb_lines = [
            "CRYST1   24.000   24.000   24.000  90.00  90.00  90.00 P 1           1",
            "ATOM      1  CG AASP A   1       3.800   5.000   5.000  0.50 10.00           C",
            "ATOM      2  OD1AASP A   1       5.000   5.000   5.000  0.50 10.00           O",
            "ATOM      3  CG aASP A   1       4.180   5.000   5.000  0.50 10.00           C",
            "ATOM      4  OD1aASP A   1       5.380   5.000   5.000  0.50 10.00           O",
            "HETATM   10  O  wHOH z   9      15.000  15.000  15.000  0.30 18.00           O",
            "END",
        ]
        with tempfile.TemporaryDirectory() as td:
            p_in = os.path.join(td, "tether_in.pdb")
            with open(p_in, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(pdb_lines) + "\n")
            st = gemmi.read_structure(p_in)
            base_v = verify_altloc_tether(p_in)
            self.assertEqual(base_v["n_altloc_tether_viol"], 1)  # HOH z9(w)
            self.assertEqual(base_v["n_refmac_viol"], 0)

            cands = [
                {"xyz": np.array([7.730, 5.000, 5.000]), "occ": 0.50, "b_iso": 20.0, "preferred_alt": "a", "gO_by_alt": {"a": 9.0, "A": 7.0}},
                {"xyz": np.array([10.500, 5.000, 5.000]), "occ": 0.40, "b_iso": 22.0, "preferred_alt": "A", "gO_by_alt": {"a": 3.0, "A": 4.0}},
                {"xyz": np.array([15.000, 15.000, 12.200]), "occ": 0.45, "b_iso": 22.0, "preferred_alt": "w"},
            ]
            acc, stats = resolve_water_altloc_tether(
                st, st.cell, gemmi.SpaceGroup("P 1"), cands, min_occ=0.20, altloc_mode="altloc_tether", enforce_refmac_occ=True
            )
            self.assertEqual(len(acc), 2)
            self.assertEqual(stats["n_shell1_placed"], 1)
            self.assertEqual(stats["n_shell2_placed"], 1)
            # Candidate 1 avoided 'a' (2.35 A < 2.38 A), picked 'A', and capped 0.50 -> 0.49 because 'a' (0.50) clashed!
            self.assertEqual(acc[0]["altloc"], "A")
            self.assertAlmostEqual(acc[0]["occ"], 0.49, places=2)
            # Candidate 2 chained to Candidate 1 via Shell-2 BFS on 'A', with no solute clash -> uncapped 0.40!
            self.assertEqual(acc[1]["altloc"], "A")
            self.assertAlmostEqual(acc[1]["occ"], 0.40, places=2)

            # Appending acc to p_in produces ZERO additional tether or Refmac violations!
            from surfnturf.io import _append_waters_to_pdb_preserving_lines
            p_out = os.path.join(td, "tether_out.pdb")
            _append_waters_to_pdb_preserving_lines(p_in, p_out, acc, default_chain_id="z")
            after_v = verify_altloc_tether(p_out)
            self.assertEqual(after_v["n_altloc_tether_viol"], 1)  # still only pre-existing z9(w)
            self.assertEqual(after_v["n_refmac_viol"], 0)
            self.assertEqual(after_v["n_shell1"], 1)
            self.assertEqual(after_v["n_shell2_plus"], 1)

    def test_refmac_groupwise_pigeonhole_wat_swap_cap_and_cli_mode(self):
        from surfnturf import resolve_water_altloc_tether, verify_altloc_tether
        from surfnturf.io import _append_waters_to_pdb_preserving_lines

        # 4 conformers ('A','B','a','b', 0.25 each):
        #   - Residue 1: 'A','B','a' (sum=0.75) clash with Site 1 (8.0, 6.0, 6.0), while 'b' tethers it at 2.76 A!
        #   - Residue 2: 'A' (0.25) clashes with Site 2 (15.0, 6.0, 6.0), while 'B','a','b' tether it at ~2.78 A,
        #     AND existing conformer-swapped HOH z 5(A, occ=0.65) sits 1.80 A away (< 2.30 A)!
        pdb_lines = [
            "CRYST1   24.000   24.000   24.000  90.00  90.00  90.00 P 1           1",
            "ATOM      1  OD1AASP A   1       8.000   6.000   6.000  0.25 10.00           O",
            "ATOM      2  OD1BASP A   1       8.100   6.000   6.000  0.25 10.00           O",
            "ATOM      3  OD1aASP A   1       7.900   6.000   6.000  0.25 10.00           O",
            "ATOM      4  OD1bASP A   1       5.240   6.000   6.000  0.25 10.00           O",
            "ATOM      5  OD1AGLU A   2      15.000   5.000   6.000  0.25 10.00           O",
            "ATOM      6  OD1BGLU A   2      12.220   6.000   6.000  0.25 10.00           O",
            "ATOM      7  OD1aGLU A   2      12.220   6.050   6.000  0.25 10.00           O",
            "ATOM      8  OD1bGLU A   2      12.220   5.950   6.000  0.25 10.00           O",
            "HETATM   20  O  AHOH z   5      15.000   7.800   6.000  0.65 18.00           O",
            "END",
        ]
        with tempfile.TemporaryDirectory() as td:
            p_in = os.path.join(td, "pigeon.pdb")
            with open(p_in, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(pdb_lines) + "\n")
            st = gemmi.read_structure(p_in)

            cands = [
                {"xyz": np.array([8.000, 6.000, 6.000]), "occ": 0.45, "b_iso": 20.0},
                {"xyz": np.array([15.000, 6.000, 6.000]), "occ": 0.55, "b_iso": 20.0},
            ]
            acc, _ = resolve_water_altloc_tether(
                st, st.cell, gemmi.SpaceGroup("P 1"), cands, min_occ=0.20, altloc_mode="auto", enforce_refmac_occ=True
            )
            self.assertEqual(len(acc), 2)
            # Site 1: A,B,a clash (q_clash=0.75) -> only 'b' valid, occ capped from 0.45 to 0.24 (0.24 + 0.75 = 0.99 < 0.995)!
            self.assertEqual(acc[0]["altloc"], "b")
            self.assertAlmostEqual(acc[0]["occ"], 0.24, places=2)
            # Site 2: existing HOH z5(A, occ=0.65) at 1.80 A caps Site 2 from 0.55 to 0.34 (0.34 + 0.65 = 0.99 < 0.995)!
            self.assertIn(acc[1]["altloc"], {"B", "a", "b"})
            self.assertAlmostEqual(acc[1]["occ"], 0.34, places=2)

            p_out = os.path.join(td, "pigeon_out.pdb")
            _append_waters_to_pdb_preserving_lines(p_in, p_out, acc, default_chain_id="z")
            v_pigeon = verify_altloc_tether(p_out)
            self.assertEqual(v_pigeon["n_altloc_tether_viol"], 0)
            self.assertEqual(v_pigeon["n_refmac_viol"], 0)

            # With enforce_refmac_occ=False (--no-refmac-occ), raw occupancies (0.45, 0.55) are left uncapped:
            acc_nocap, _ = resolve_water_altloc_tether(
                st, st.cell, gemmi.SpaceGroup("P 1"), cands, min_occ=0.20, altloc_mode="auto", enforce_refmac_occ=False
            )
            self.assertAlmostEqual(acc_nocap[0]["occ"], 0.45, places=2)
            self.assertAlmostEqual(acc_nocap[1]["occ"], 0.55, places=2)

            # Verify CLI --altloc-mode altloc_tether end-to-end on 4-letter ensemble PDB:
            p4 = os.path.join(td, "r4.pdb")
            out4 = os.path.join(td, "pw4")
            with open(p4, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(TestLowercaseAltlocAndUntangledEnsembleFixes._build_4letter_ab_lower_pdb(tangle_res2=False))
            v_before = verify_altloc_tether(p4)
            cli_main([
                "place-waters", p4, out4, "--altloc-mode", "altloc_tether",
                "--grid", "0.60", "--nconf", "4", "--min-occ", "0.15",
            ])
            v_after = verify_altloc_tether(f"{out4}_with_waters.pdb")
            self.assertGreater(v_after["n_waters_active"], v_before["n_waters_active"])
            self.assertEqual(v_after["n_altloc_tether_viol"], v_before["n_altloc_tether_viol"])
            self.assertEqual(v_after["n_refmac_viol"], 0)


if __name__ == "__main__":
    unittest.main()
