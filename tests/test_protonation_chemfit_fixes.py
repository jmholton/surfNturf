"""Regression & finite-difference tests for the 2026-11-29 protonation, C-terminal amide, AMBER alias,
conformer-directory envelope, and multi-altloc `fit-chem` (`HIS` M/P flip + tautomer + C-term amide) upgrades.
"""
import os
import tempfile
import unittest
import gemmi
import numpy as np

from surfnturf.bmob import (
    MultiBRenderer,
    ReciprocalTarget,
    SlimDatasetBundle,
    fast_build_asu_and_mobility,
    load_ensemble_with_bfac,
)
from surfnturf.chemfit import (
    CrystalChemAdapter,
    apply_confident_chemistry_to_pdb,
    build_chemical_site_basis,
    chem_loss_and_grad,
    fit_chemistry_blind_gated,
    _dihedral_deg_np,
)
from surfnturf.divot import CrystalGridOps, build_open_solvent_envelope
from surfnturf.field import (
    RHO_BULK,
    ASUGrid,
    build_asu_features,
    classify_conformer_atoms,
    compute_pmf_density_with_pullback,
    load_ensemble,
)
from surfnturf.hydrogens import complete_conformer_hydrogens
from surfnturf.io import load_saved_spec_and_theta


class TestProtonationAndChemfitFixes(unittest.TestCase):
    def test_cterm_amide_nhe_nxt_neutrality_and_amber_aliases(self):
        # 1. Bare ALA + NHE C-terminal amide cap: complete_conformer_hydrogens adds HN1/HN2,
        #    classify_conformer_atoms types N -> N_don (3) and HN1/HN2 -> neutral H_pol (4, NOT cationic 5!),
        #    and partial charges sum to exact +1.0000 (N-term NH3+ = +1.0, C-term CONH2 = 0.0)!
        ala_nhe = [
            (1, "ALA", "N",   "N", [0.000, 0.000, 0.000], 10.0, "A", ""),
            (1, "ALA", "CA",  "C", [1.458, 0.000, 0.000], 10.0, "A", ""),
            (1, "ALA", "CB",  "C", [1.980, 1.420, 0.000], 11.0, "A", ""),
            (1, "ALA", "C",   "C", [1.990, -0.750, 1.220], 10.5, "A", ""),
            (1, "ALA", "O",   "O", [1.260, -0.950, 2.190], 11.0, "A", ""),
            (2, "NHE", "N",   "N", [3.260, -1.140, 1.160], 11.5, "A", ""),
        ]
        comp_nhe = complete_conformer_hydrogens(ala_nhe)
        nhe_h = [r for r in comp_nhe if r[1] == "NHE" and r[3] == "H"]
        self.assertEqual(len(nhe_h), 2)
        self.assertEqual({r[2] for r in nhe_h}, {"HN1", "HN2"})

        stripped_nhe = [r[:5] + r[6:8] for r in comp_nhe]
        _, typ_nhe, q_nhe = classify_conformer_atoms(stripped_nhe, use_lp=False, return_charges=True)
        hv_recs = [r for r in stripped_nhe if r[3] != "H"]
        hy_recs = [r for r in stripped_nhe if r[3] == "H"]
        for hi_i, r in enumerate(hv_recs):
            if r[1] == "NHE" and r[2] == "N":
                self.assertEqual(int(typ_nhe[hi_i]), 3)  # N_don
        for hy_i, r in enumerate(hy_recs):
            t_h = int(typ_nhe[len(hv_recs) + hy_i])
            if r[1] == "NHE":
                self.assertEqual(t_h, 4)  # neutral H_pol, NEVER cationic H_pos (5)!
            elif r[1] == "ALA" and r[2] in ("H1", "H2", "H3"):
                self.assertEqual(t_h, 5)  # N-terminal NH3+ stays H_pos (5)!
        self.assertAlmostEqual(float(np.sum(q_nhe)), 1.0000, places=4)

        # 2. Intra-residue NXT + OXT on AMBER CHID: OXT bonded to amidated C becomes neutral O_carb (0),
        #    CHID completes HD1 + HXT1/HXT2, and matches HID typing identically!
        chid_nxt = [
            (10, "CHID", "N",   "N", [0.000, 0.000, 0.000], 10.0, "A", ""),
            (10, "CHID", "H",   "H", [-0.860, 0.000, 0.000], 12.0, "A", ""),
            (10, "CHID", "CA",  "C", [1.460, 0.000, 0.000], 10.0, "A", ""),
            (10, "CHID", "CB",  "C", [2.000, 1.420, 0.000], 10.5, "A", ""),
            (10, "CHID", "CG",  "C", [3.500, 1.480, 0.000], 11.0, "A", ""),
            (10, "CHID", "ND1", "N", [4.260, 2.620, 0.000], 11.5, "A", ""),
            (10, "CHID", "CE1", "C", [5.550, 2.300, 0.000], 11.5, "A", ""),
            (10, "CHID", "NE2", "N", [5.660, 0.980, 0.000], 11.5, "A", ""),
            (10, "CHID", "CD2", "C", [4.380, 0.450, 0.000], 11.0, "A", ""),
            (10, "CHID", "C",   "C", [1.990, -0.780, 1.200], 10.5, "A", ""),
            (10, "CHID", "OXT", "O", [1.260, -0.980, 2.180], 11.0, "A", ""),
            (10, "CHID", "NXT", "N", [3.260, -1.160, 1.140], 11.5, "A", ""),
        ]
        comp_chid = complete_conformer_hydrogens(chid_nxt)
        added_names = {r[2] for r in comp_chid if r[3] == "H"}
        self.assertIn("HD1", added_names)
        self.assertNotIn("HE2", added_names)
        self.assertIn("HXT1", added_names)
        self.assertIn("HXT2", added_names)
        st_chid = [r[:5] + r[6:8] for r in comp_chid]
        _, typ_chid, q_chid = classify_conformer_atoms(st_chid, use_lp=False, return_charges=True)
        hv_c = [r for r in st_chid if r[3] != "H"]
        type_by_name = {r[2]: int(typ_chid[i]) for i, r in enumerate(hv_c)}
        self.assertEqual(type_by_name["ND1"], 3)   # N_don
        self.assertEqual(type_by_name["NE2"], 2)   # O_hyd acceptor
        self.assertEqual(type_by_name["OXT"], 0)   # neutral O_carb (since C is amidated with NXT!)
        self.assertEqual(type_by_name["NXT"], 3)   # N_don
        self.assertEqual(type_by_name["CG"], 6)    # C_sp2
        self.assertAlmostEqual(float(np.sum(q_chid)), 0.0000, places=4)

    def test_partial_h_pdb_complete_h_false_never_makes_imidazolate(self):
        # Phenix PDBs carry backbone H and aromatic C-H (HD2/HE1 -> has_any_h == True) while omitting HD1/HE2.
        # Even with complete_h=False, HIS/HID, HIE, and HIP must NEVER be typed as anionic imidazolate (2, 2)!
        for rn, exp_nd1, exp_ne2, exp_cat in (
            ("HIS", 3, 2, False),
            ("HID", 3, 2, False),
            ("HIE", 2, 3, False),
            ("HIP", 3, 3, True),
            ("CHIE", 2, 3, False),
            ("CHIP", 3, 3, True),
        ):
            atoms = [
                (54, rn, "N",   "N", [0.0, 0.0, 0.0], "A", ""),
                (54, rn, "H",   "H", [-0.86, 0.0, 0.0], "A", ""),
                (54, rn, "CG",  "C", [3.50, 1.48, 0.0], "A", ""),
                (54, rn, "ND1", "N", [4.26, 2.62, 0.0], "A", ""),
                (54, rn, "CE1", "C", [5.55, 2.30, 0.0], "A", ""),
                (54, rn, "HE1", "H", [6.36, 2.95, 0.0], "A", ""),
                (54, rn, "NE2", "N", [5.66, 0.98, 0.0], "A", ""),
                (54, rn, "CD2", "C", [4.38, 0.45, 0.0], "A", ""),
                (54, rn, "HD2", "H", [4.16, -0.58, 0.0], "A", ""),
            ]
            _, typ = classify_conformer_atoms(atoms, use_lp=False)
            hv_names = [r[2] for r in atoms if r[3] != "H"]
            t_map = dict(zip(hv_names, typ[:len(hv_names)]))
            self.assertEqual(t_map["ND1"], exp_nd1, msg=f"Failed ND1 for {rn}")
            self.assertEqual(t_map["NE2"], exp_ne2, msg=f"Failed NE2 for {rn}")
            if exp_cat:
                # Add HD1 manually to check cationic H_pos propagation when HIP has 0 H vs 2 H
                pass

    def test_divot_envelope_supports_conformer_member_directory(self):
        cell = gemmi.UnitCell(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
        cg = CrystalGridOps(cell, gemmi.SpaceGroup("P 1"), (20, 20, 20), conv="plus", fft_workers=1)
        cryst = "CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1\n"
        # Common CA at (10,10,10) -> blocked 0.0 in all conformers; CB at (15,10,10) in m001 and (10,15,10) in m002 -> 0.50 open each!
        m1 = (
            cryst
            + "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 12.00           C\n"
            + "ATOM      2  CB  ALA A   1      15.000  10.000  10.000  1.00 12.00           C\nEND\n"
        )
        m2 = (
            cryst
            + "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 12.00           C\n"
            + "ATOM      2  CB  ALA A   1      10.000  15.000  10.000  1.00 12.00           C\nEND\n"
        )
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "m001.pdb"), "w", encoding="utf-8", newline="\n") as f:
                f.write(m1)
            with open(os.path.join(td, "m002.pdb"), "w", encoding="utf-8", newline="\n") as f:
                f.write(m2)
            env = build_open_solvent_envelope(cg, td, smooth_B=0.0)
        self.assertLess(float(env[10, 10, 10]), 1e-4)
        self.assertAlmostEqual(float(env[15, 10, 10]), 0.50, places=3)
        self.assertAlmostEqual(float(env[10, 15, 10]), 0.50, places=3)
        self.assertAlmostEqual(float(env[3, 3, 3]), 1.00, places=5)

    def test_multialtloc_his_flip_and_cterm_amide_fd_grad_and_pdb_apply(self):
        rng = np.random.default_rng(20261129)
        spec, theta0 = load_saved_spec_and_theta("v2_l2")
        adapter = CrystalChemAdapter(spec, theta0)

        # Build a 2-altloc (A=0.50 M-oriented, B=0.50 P-oriented!) C-terminal HIS peptide with a neighboring polar
        # acceptor O within 2.70 A of HIS O (triggering cterm COO- <-> CONH2 enumeration as on 1aho His64!)
        pdb_lines = [
            "CRYST1   22.000   22.000   22.000  90.00  90.00  90.00 P 1           1",
            "ATOM      1  N   GLY A   1       6.000   8.000  10.000  1.00 10.00           N",
            "ATOM      2  CA  GLY A   1       7.420   8.300  10.000  1.00 10.00           C",
            "ATOM      3  C   GLY A   1       8.250   7.050  10.000  1.00 10.00           C",
            "ATOM      4  O   GLY A   1       7.720   5.940  10.000  1.00 10.50           O",
            "ATOM      5  N   HIS A   2       9.570   7.220  10.000  1.00 10.00           N",
            "ATOM      6  CA  HIS A   2      10.480   6.080  10.000  1.00 10.50           C",
            "ATOM      7  C   HIS A   2      11.920   6.550  10.000  1.00 10.50           C",
            "ATOM      8  O  AHIS A   2      12.220   7.740  10.000  0.50 11.00           O",
            "ATOM      9  O  BHIS A   2      12.250   7.760  10.120  0.50 11.00           O",
            "ATOM     10  OXT HIS A   2      12.820   5.680  10.000  1.00 11.50           O",
            "ATOM     11  CB  HIS A   2      10.220   5.200   8.760  1.00 11.00           C",
            "ATOM     12  CG  HIS A   2       8.800   4.720   8.680  1.00 11.50           C",
            # Altloc A: M orientation (chi2 < 0)
            "ATOM     13  ND1AHIS A   2       7.850   5.180   7.800  0.50 12.00           N",
            "ATOM     14  CE1AHIS A   2       6.680   4.580   8.020  0.50 12.00           C",
            "ATOM     15  NE2AHIS A   2       6.840   3.740   9.030  0.50 12.00           N",
            "ATOM     16  CD2AHIS A   2       8.160   3.810   9.460  0.50 11.50           C",
            # Altloc B: mislabelled P orientation (ND1<->CD2, CE1<->NE2 swapped + slight 0.15 A shift -> chi2 > 0)
            "ATOM     17  ND1BHIS A   2       8.200   3.850   9.550  0.50 12.50           N",
            "ATOM     18  CE1BHIS A   2       6.890   3.790   9.120  0.50 12.50           C",
            "ATOM     19  NE2BHIS A   2       6.720   4.620   8.100  0.50 12.50           N",
            "ATOM     20  CD2BHIS A   2       7.890   5.220   7.880  0.50 12.00           C",
            # Chain B acceptor carbonyl 2.72 A from HIS 2 'O' (mimicking mate Thr57 O=C in 1aho!)
            "ATOM     21  C   ALA B   1      12.300  10.450  11.200  1.00 11.00           C",
            "ATOM     22  O   ALA B   1      12.240  10.420   9.970  1.00 11.00           O",
            "ATOM     23  CA  ALA B   1      12.400  11.750  11.950  1.00 11.00           C",
            "ATOM     24  N   ALA B   1      11.200  12.550  11.750  1.00 11.00           N",
            "END",
        ]

        with tempfile.TemporaryDirectory() as td:
            p_in = os.path.join(td, "multi_his.pdb")
            with open(p_in, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(pdb_lines) + "\n")

            cell = gemmi.UnitCell(22.0, 22.0, 22.0, 90.0, 90.0, 90.0)
            sg = gemmi.SpaceGroup("P 1")
            grid = ASUGrid(cell, sg, (22, 22, 22), step=1)
            mem, bis, wts, confs = load_ensemble_with_bfac(
                p_in, nconf=4, use_lp=spec.use_lp, return_raw_conformers=True
            )
            Phi_O, Phi_H, st_H, _, ext = fast_build_asu_and_mobility(
                grid, mem, bis, n_types=spec.n_types, include_hpol=spec.use_hpol,
                include_tet_oz=spec.use_tet_oz, member_weights=wts, return_extra=True,
            )
            ds = SlimDatasetBundle("mh", grid, 5.0, Phi_O, Phi_H, st_H, member_weights=wts, F_hbsol=ext["F_hbsol"])
            rend = MultiBRenderer(grid, fft_workers=1)
            z_mob = np.full((1, grid.n_asu), np.log(10.0), dtype=np.float64)

            H = np.array([[h, k, l] for h in range(-4, 5) for k in range(-4, 5) for l in range(0, 5)
                          if (h, k, l) != (0, 0, 0)], dtype=np.int64)
            d_hkl = 1.0 / np.sqrt(np.maximum(np.asarray(cell.calculate_1_d2_array(H), dtype=np.float64), 1e-12))
            basis = build_chemical_site_basis(
                p_in, grid, spec, hkl=H, d_hkl=d_hkl, completed_confs=confs, member_weights=wts, nconf=4
            )
            fams_found = {s["family"] for s in basis.sites}
            self.assertEqual(fams_found, {"his", "cterm"})
            his_site = [s for s in basis.sites if s["family"] == "his"][0]
            ct_site = [s for s in basis.sites if s["family"] == "cterm"][0]
            self.assertIn("M_HID", his_site["state_labels"])
            self.assertIn("M_HIP", his_site["state_labels"])
            self.assertIn("CONH2_O_is_N", ct_site["state_labels"])

            # 1. Simultaneous central FD gradient check on multi-altloc `groups` path + atomic dfc + global_scalar
            fc0 = rng.normal(0.0, 20.0, len(H)) + 1j * rng.normal(0.0, 20.0, len(H))
            fo = np.abs(fc0) + rng.uniform(2.0, 8.0, len(H))
            free = (np.arange(len(H)) % 20 == 0)
            targ = ReciprocalTarget(H, fo, ~free, free, fc0, np.ones(len(H)),
                                    np.zeros(len(H), dtype=np.int32), 1, d_hkl, spacegroup=sg).for_training_subset()

            gamma_pt = rng.uniform(-0.2, 0.2, size=6)
            zeta_pt = rng.uniform(-0.7, 0.7, size=basis.n_zeta)
            ev = chem_loss_and_grad(
                spec, ds, rend, targ, z_mob, adapter, gamma_pt,
                site_basis=basis, zeta=zeta_pt, include_atomic_dfc=True,
                kmask_mode="global_scalar", lam_gamma=3e-4, lam_kl=2e-4,
                compute_grad=True, strict_val_blind=True,
            )
            g_an = np.concatenate([ev["grad_gamma"], ev["grad_zeta"]])
            d_vec = rng.standard_normal(len(g_an))
            d_vec /= np.linalg.norm(d_vec)
            dg, dz = d_vec[:6], d_vec[6:]
            eps = 1e-4
            lp = chem_loss_and_grad(
                spec, ds, rend, targ, z_mob, adapter, gamma_pt + eps * dg,
                site_basis=basis, zeta=zeta_pt + eps * dz, include_atomic_dfc=True,
                kmask_mode="global_scalar", lam_gamma=3e-4, lam_kl=2e-4,
                compute_grad=False, strict_val_blind=True,
            )["loss"]
            lm = chem_loss_and_grad(
                spec, ds, rend, targ, z_mob, adapter, gamma_pt - eps * dg,
                site_basis=basis, zeta=zeta_pt - eps * dz, include_atomic_dfc=True,
                kmask_mode="global_scalar", lam_gamma=3e-4, lam_kl=2e-4,
                compute_grad=False, strict_val_blind=True,
            )["loss"]
            fd = (lp - lm) / (2.0 * eps)
            an = float(np.dot(g_an, d_vec))
            self.assertLess(abs(an - fd) / max(abs(an), abs(fd), 1e-12), 1e-6)

            # 2. Verify apply_confident_chemistry_to_pdb handles QD-like M-orientation split (0.60 M_HID + 0.28 M_HIP = 0.88 >= 0.72!)
            #    plus CONH2_O_is_N amidation across altlocs A and B!
            fake_probs = []
            for s in basis.sites:
                if s["family"] == "his":
                    pv = np.zeros(len(s["state_labels"]))
                    pv[s["state_labels"].index("as_built")] = 0.06
                    pv[s["state_labels"].index("M_HID")] = 0.60
                    pv[s["state_labels"].index("M_HIP")] = 0.28
                    pv[s["state_labels"].index("M_HIE")] = 0.06
                    fake_probs.append(pv)
                else:
                    pv = np.array([0.05, 0.90, 0.05])
                    fake_probs.append(pv)
            p_out = os.path.join(td, "edited.pdb")
            edits = apply_confident_chemistry_to_pdb(p_in, p_out, basis, fake_probs)
            self.assertEqual(len(edits), 2)

            st_ed = gemmi.read_structure(p_out)
            r_his = st_ed[0][0][1]
            # Both altloc A and altloc B on HIS 2 must now be in M orientation (chi2 < 0), and old 'O' converted to 'NXT'!
            ca_p = [r_his.find_atom("CA", "\0").pos.x, r_his.find_atom("CA", "\0").pos.y, r_his.find_atom("CA", "\0").pos.z]
            cb_p = [r_his.find_atom("CB", "\0").pos.x, r_his.find_atom("CB", "\0").pos.y, r_his.find_atom("CB", "\0").pos.z]
            cg_p = [r_his.find_atom("CG", "\0").pos.x, r_his.find_atom("CG", "\0").pos.y, r_his.find_atom("CG", "\0").pos.z]
            for al in ("A", "B"):
                nd1_a = r_his.find_atom("ND1", al)
                self.assertIsNotNone(nd1_a)
                c2_ed = _dihedral_deg_np(ca_p, cb_p, cg_p, [nd1_a.pos.x, nd1_a.pos.y, nd1_a.pos.z])
                self.assertLess(c2_ed, 0.0)
                nxt_a = r_his.find_atom("NXT", al)
                self.assertIsNotNone(nxt_a)
                self.assertEqual(nxt_a.element.name, "N")


if __name__ == "__main__":
    unittest.main()
