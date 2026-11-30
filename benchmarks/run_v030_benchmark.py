"""Reproducible unified v0.3.0 benchmark & retraining script (`G9`, `G15`, §4.3, §5.3–§5.5).

Executes all evaluation stages under one identical crystallographic & real-space ruler:
  - `--stage tests`     : Run full `surfnturf` unit test suite (including `cctbx`/`phenix_k1` integration tests).
  - `--stage train`     : Train clean 228-parameter `v3` weight sets (`lam_hp=0.0`, `0.08`, and `kl`) on the 4 pure-MD
                          `hurry` trajectories (with `G3`/`G4`/`G11` fixed) and score all candidates on `hurry` MD.
  - `--stage md150`     : Evaluate `v2_l2` (219p) and `v3_*` (228p) on `1aho` `(192,144,256)` against `MD2019`,
                          `150` hydration divots (`cw_md2019_R3_list.txt`), `restsites.txt`, and `G1`/`G7` checks.
  - `--stage xray_1aho` : Unified `nconf=32` Phenix `0`-cycle (floating `k_mask` AND `fix_k_mask=1.0` with `d_cut=6.0`
                          vs `0.0`) + `score-k1` benchmark on synthetic `MD2019` (`gt_data.mtz`) and real `1aho`
                          (`0.96 A`, DRY & WET, `0`-shot, `fit-bmob` `auto`/`joint`, `haze`, `haze_peak`, `hybrid`,
                          including §5.5 `k_mask(bin) -> 1.0` profile verification).
  - `--stage xray_ood`  : Unified `nconf=32` out-of-distribution benchmark on `8c5n` (`0.75 A`), `3que` (`2.70 A`),
                          and `9arn` (`1.41 A`).
  - `--stage refine_k1` : 3-macrocycle `surfnturf refine` / `phenix-k1` benchmark on `1aho` (`0.96 A`, DRY & WET)
                          comparing floating `k_mask`, `mode=slow`, `K_MASK===1.000 (d_cut=0)`, and `K_MASK===1.000 (d_cut=6.0)`.
  - `--stage merge`     : Merge all stage JSONs into `v030_benchmark_results.json` and report the blind `work_val`
                          winner (`G15`, zero `R-free` selection leakage).
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import sys
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout

import gemmi
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.special import expit

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from surfnturf.bmob import load_reciprocal_target_from_fmodel_mtz
from surfnturf.cli import main as cli_main
from surfnturf.condense import _find_26_local_maxima_mask
from surfnturf.data import get_pretrained_weights_path
from surfnturf.field import RHO_BULK, DatasetBundle, build_asu_features, forward_and_grad, load_ensemble, solv_to_fpart
from surfnturf.io import (
    extract_ordered_waters,
    load_saved_spec_and_theta,
    predict_maps_for_target,
    read_ccp4_map_checked,
)
from surfnturf.refine import discover_phenix_python, inspect_fmodel_mtz_metrics, invoke_phenix_k1_subprocess, run_unit_scale_refinement
from surfnturf.train import fit_surfnturf_model, load_ccp4_map_and_grid


def call_cli(argv: list[str]):
    t0 = time.time()
    so, se = io.StringIO(), io.StringIO()
    with redirect_stdout(so), redirect_stderr(se):
        cli_main(argv)
    return round(time.time() - t0, 2), so.getvalue().strip(), se.getvalue().strip()


def strip_waters_pdb(in_pdb: str, out_pdb: str) -> None:
    st = gemmi.read_structure(in_pdb)
    for mdl in st:
        for ch in mdl:
            for i in range(len(ch) - 1, -1, -1):
                if ch[i].name.strip().upper() in ("HOH", "WAT", "DOD", "H2O"):
                    del ch[i]
    os.makedirs(os.path.dirname(os.path.abspath(out_pdb)), exist_ok=True)
    st.write_pdb(out_pdb)


def _valid_mtz(path: str) -> bool:
    if not path or not os.path.isfile(path) or os.path.getsize(path) < 512:
        return False
    try:
        m = gemmi.read_mtz_file(path)
        return m.nreflections > 0
    except Exception:
        return False


def _valid_ccp4(path: str) -> bool:
    if not path or not os.path.isfile(path) or os.path.getsize(path) < 1024:
        return False
    try:
        m = gemmi.read_ccp4_map(path, setup=False)
        return m.grid.nu > 0
    except Exception:
        return False


def call_cli_cached(argv: list[str], expected_mtz: str | None = None, expected_ccp4: str | None = None):
    if expected_mtz and _valid_mtz(expected_mtz) and (not expected_ccp4 or _valid_ccp4(expected_ccp4)):
        return 0.0, "(cached)", ""
    return call_cli(argv)


def run_phenix_0cyc_k1(
    pp: str,
    pdb_path: str,
    data_mtz: str,
    out_dir: str,
    prefix: str,
    fpart_mtz: str | None = None,
    lig_cifs: list[str] | None = None,
    fix_k_mask: float | None = None,
    low_res_d_cut: float = 6.0,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    fm_p = os.path.join(out_dir, f"{prefix}_001_f_model.mtz")
    map_p = os.path.join(out_dir, f"{prefix}_001.mtz")
    if _valid_mtz(fm_p):
        try:
            metrics = inspect_fmodel_mtz_metrics(fm_p)
            metrics["fmodel_mtz"] = fm_p
            metrics["map_mtz"] = map_p
            return metrics
        except Exception:
            pass

    args = [
        os.path.abspath(pdb_path),
        os.path.abspath(data_mtz),
        "refinement.main.number_of_macro_cycles=0",
        "output.export_final_f_model=True",
        f"output.prefix={prefix}",
        "--overwrite",
    ]
    if fpart_mtz:
        args.extend([
            f"refinement.input.bulk_solvent_map.file_name={os.path.abspath(fpart_mtz)}",
            "refinement.input.bulk_solvent_map.amplitudes_label=FPART",
            "refinement.input.bulk_solvent_map.phases_label=PHIPART",
        ])
    for cif in (lig_cifs or []):
        if os.path.isfile(cif):
            args.append(os.path.abspath(cif))

    log_p = os.path.join(out_dir, f"{prefix}_phenix.log")
    invoke_phenix_k1_subprocess(
        pp,
        args,
        fix_k_mask=fix_k_mask,
        low_res_k_iso_d_cut=low_res_d_cut,
        cwd=out_dir,
        log_path=log_p,
        omp_threads=1,
    )
    metrics = inspect_fmodel_mtz_metrics(fm_p)
    metrics["fmodel_mtz"] = fm_p
    metrics["map_mtz"] = map_p
    return metrics


def score_arm_unified(
    pp: str,
    pdb_path: str,
    data_mtz: str,
    fm_ref_mtz: str | None,
    out_dir: str,
    tag: str,
    solv_prefix: str | None = None,
    lig_cifs: list[str] | None = None,
    also_phx_k1: bool = False,
) -> dict:
    fpart_mtz = f"{solv_prefix}_fpart.mtz" if solv_prefix else None
    sf_ccp4 = None
    if solv_prefix:
        sf_ccp4 = f"{solv_prefix}_bulk.ccp4" if os.path.isfile(f"{solv_prefix}_bulk.ccp4") else f"{solv_prefix}_solvent.ccp4"

    m_float = run_phenix_0cyc_k1(
        pp, pdb_path, data_mtz, os.path.join(out_dir, f"phx_{tag}_float"), tag,
        fpart_mtz=fpart_mtz, lig_cifs=lig_cifs, fix_k_mask=None,
    )
    fm_out = m_float["fmodel_mtz"]
    fm_use = fm_ref_mtz or fm_out

    res = {
        "phx_float_rwork": m_float["r_work"],
        "phx_float_rfree": m_float["r_free"],
        "phx_float_kmask_min": m_float["k_mask_min"],
        "phx_float_kmask_mean": m_float["k_mask_mean"],
        "phx_float_kmask_max": m_float["k_mask_max"],
        "phx_float_shells": m_float["shells"],
        "fm_mtz": fm_out,
    }

    if sf_ccp4 and os.path.isfile(sf_ccp4):
        targ, cell, _ = load_reciprocal_target_from_fmodel_mtz(fm_use, data_mtz_path=data_mtz)
        s3, _, _, _ = read_ccp4_map_checked(sf_ccp4)
        fp = solv_to_fpart(s3, cell.volume, targ.hkl)
        k1 = targ.eval_unscaled_k1(fp, n_iso_bins=11)
        r_tr, r_vl, r_wk_1k, r_fr_1k = targ.eval_blind_rval(fp, kmask_mode="fixed_one")
        k1["r_train_1scalar"] = round(float(r_tr), 6)
        k1["r_val_1scalar"] = round(float(r_vl), 6)
        k1["mean_eA3"] = round(float(np.mean(s3)), 5)
        k1["max_eA3"] = round(float(np.max(s3)), 4)
        k1["f000_cell_e"] = round(float(np.mean(s3) * cell.volume), 1)
        k1["core_zero_pct"] = round(float(100.0 * np.mean(np.abs(s3) < 1e-6)), 2)
        res["k1_ruler"] = k1

    if also_phx_k1 and fpart_mtz:
        m_k1_d6 = run_phenix_0cyc_k1(
            pp, pdb_path, data_mtz, os.path.join(out_dir, f"phx_{tag}_k1_d6"), f"{tag}_k1d6",
            fpart_mtz=fpart_mtz, lig_cifs=lig_cifs, fix_k_mask=1.0, low_res_d_cut=6.0,
        )
        m_k1_d0 = run_phenix_0cyc_k1(
            pp, pdb_path, data_mtz, os.path.join(out_dir, f"phx_{tag}_k1_d0"), f"{tag}_k1d0",
            fpart_mtz=fpart_mtz, lig_cifs=lig_cifs, fix_k_mask=1.0, low_res_d_cut=0.0,
        )
        res["phx_k1_dcut6"] = {
            "r_work": m_k1_d6["r_work"],
            "r_free": m_k1_d6["r_free"],
            "k_mask_min": m_k1_d6["k_mask_min"],
            "k_mask_max": m_k1_d6["k_mask_max"],
            "shells": m_k1_d6["shells"],
        }
        res["phx_k1_dcut0"] = {
            "r_work": m_k1_d0["r_work"],
            "r_free": m_k1_d0["r_free"],
            "shells": m_k1_d0["shells"],
        }
    return res


def eval_gt_truth(fm_mtz_path: str, gt_truth_mtz_path: str, raw_solv_ccp4: str | None = None) -> dict:
    def _load(fn, pairs, reals=()):
        m = gemmi.read_mtz_file(fn)
        m.switch_to_asu_hkl()
        h = m.make_miller_array()
        d = {}
        for a, p in pairs:
            d[a] = m.column_with_label(a).array * np.exp(1j * np.deg2rad(m.column_with_label(p).array))
        for r in reals:
            d[r] = m.column_with_label(r).array
        return h, {tuple(x): i for i, x in enumerate(h)}, d, m.cell

    hm, _, M, cell = _load(fm_mtz_path, [("FCALC", "PHIFCALC"), ("FMASK", "PHIFMASK")], ["K_MASK"])
    ht, kt, T, _ = _load(gt_truth_mtz_path, [("FT", "PHIT"), ("Fprot", "PHIprot"), ("Fsolv", "PHIsolv")], ["FreeR_flag"])
    pairs = [(i, kt[tuple(x)]) for i, x in enumerate(hm) if tuple(x) in kt]
    im = np.array([p[0] for p in pairs])
    it = np.array([p[1] for p in pairs])
    Fc = M["FCALC"][im]
    sol_phx = (M["K_MASK"] * M["FMASK"])[im]
    FT, Fs = T["FT"][it], T["Fsolv"][it]
    free = T["FreeR_flag"][it] == 0
    h_sub = hm[im]

    def _cc(a, b):
        den = math.sqrt(float((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum()))
        return float(np.real(a * np.conj(b)).sum() / max(den, 1e-12))

    def _metrics(sol_vec):
        mod = Fc + sol_vec
        k = float((np.abs(mod) * np.abs(FT)).sum() / max(float((np.abs(mod) ** 2).sum()), 1e-12))
        rw = float(np.abs(k * np.abs(mod[~free]) - np.abs(FT[~free])).sum() / np.abs(FT[~free]).sum())
        rf = float(np.abs(k * np.abs(mod[free]) - np.abs(FT[free])).sum() / np.abs(FT[free]).sum())
        es_k1 = float(np.abs(sol_vec - Fs).sum() / np.abs(Fs).sum())
        return {
            "r_true_work": round(rw, 5),
            "r_true_free": round(rf, 5),
            "CC_solv_all": round(_cc(sol_vec, Fs), 4),
            "E_solv_k1": round(es_k1, 5),
        }

    out = {"phenix_scaled": _metrics(sol_phx)}
    if raw_solv_ccp4 and os.path.isfile(raw_solv_ccp4):
        s3, _, _, _ = read_ccp4_map_checked(raw_solv_ccp4)
        fp_raw = solv_to_fpart(s3, cell.volume, h_sub)
        out["unscaled_k1"] = _metrics(fp_raw)
    return out


def discrete_divot_recall_vs_hoh(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, divots_pdb_path: str, hoh_xyz: np.ndarray) -> dict:
    if not os.path.isfile(divots_pdb_path) or len(hoh_xyz) == 0:
        return {}
    pred_xyz, _ = extract_ordered_waters(divots_pdb_path)
    if len(pred_xyz) == 0:
        return {"n_pred_asu": 0, "n_hoh_asu": int(len(hoh_xyz))}
    F_m = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    O_m = np.array(cell.orth.mat.tolist(), dtype=np.float64)
    shifts = np.stack(np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], indexing="ij"), axis=-1).reshape(-1, 3)

    def _expand(pts):
        pf = pts @ F_m.T
        pf_w = pf - np.floor(pf)
        acc = []
        for op in sg.operations():
            R = np.array(op.rot, dtype=np.float64) / op.DEN
            t = np.array(op.tran, dtype=np.float64) / op.DEN
            fr = pf_w @ R.T + t[None, :]
            fr = fr - np.floor(fr)
            for sh in shifts:
                acc.append((fr + sh[None, :]) @ O_m.T)
        return np.vstack(acc), pf_w @ O_m.T

    SX_pred, pw_cell = _expand(pred_xyz)
    SX_hoh, hw_cell = _expand(hoh_xyz)
    d_hoh_to_pred, _ = cKDTree(SX_pred).query(hw_cell)
    d_pred_to_hoh, _ = cKDTree(SX_hoh).query(pw_cell)
    top_k = min(50, len(d_pred_to_hoh))
    return {
        "n_pred_asu": int(len(pred_xyz)),
        "n_hoh_asu": int(len(hoh_xyz)),
        "hoh_recall_0p8A": round(float(100.0 * np.mean(d_hoh_to_pred <= 0.80)), 2),
        "hoh_recall_1p0A": round(float(100.0 * np.mean(d_hoh_to_pred <= 1.00)), 2),
        "hoh_recall_1p2A": round(float(100.0 * np.mean(d_hoh_to_pred <= 1.20)), 2),
        "top50_prec_1p0A": round(float(100.0 * np.mean(d_pred_to_hoh[:top_k] <= 1.00)), 2),
        "all_prec_1p2A": round(float(100.0 * np.mean(d_pred_to_hoh <= 1.20)), 2),
    }


def inspect_weights_summary(npz_path: str) -> dict:
    sp, th = load_saved_spec_and_theta(npz_path)
    _, logit_alpha, v_oz, w_tet, _, _, w_cage, psi_bintr, _ = sp.unpack_ext(th)
    alpha = float(expit(logit_alpha))
    b_min = 6.0 * float(expit(psi_bintr[0])) if psi_bintr is not None else None
    db_surf = 38.0 * float(expit(psi_bintr[1])) if psi_bintr is not None else None
    gam_pin = 0.20 + 2.30 * float(expit(psi_bintr[2])) if psi_bintr is not None else None
    return {
        "n_params": int(sp.n_params),
        "logit_alpha": round(float(logit_alpha), 4),
        "inv_alpha": round(1.0 / max(alpha, 1e-12), 2),
        "v_oz": [round(float(x), 4) for x in v_oz] if v_oz is not None else None,
        "w_tet": [round(float(x), 4) for x in w_tet] if w_tet is not None else None,
        "w_cage": [round(float(x), 4) for x in w_cage] if w_cage is not None else None,
        "b_intr": {
            "b_min": round(b_min, 3),
            "db_surf": round(db_surf, 3),
            "b_bulk_inf": round(b_min + db_surf, 3),
            "gamma_pin": round(gam_pin, 3),
        } if psi_bintr is not None else None,
    }


def stage_tests(work_dir: str) -> None:
    t0 = time.time()
    repo_tests = os.path.join(REPO_ROOT, "tests")
    suite = unittest.defaultTestLoader.discover(start_dir=repo_tests, pattern="test_*.py")
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    result = runner.run(suite)
    out = {
        "tests_run": int(result.testsRun),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "successful": bool(result.wasSuccessful()),
        "elapsed_s": round(time.time() - t0, 2),
    }
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "tests.json"), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(out, jf, indent=2)
    with open(os.path.join(res_dir, "tests.log"), "w", encoding="utf-8", newline="\n") as lf:
        lf.write(buf.getvalue())
    print(f"TESTS: {out}", flush=True)
    if not result.wasSuccessful():
        print(buf.getvalue(), file=sys.stderr)
        sys.exit(1)


def stage_train_single(work_dir: str, manifest_path: str, variant_name: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with open(manifest_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    datasets = [(d["name"], d["map"], d["model"], float(d["B"])) for d in items]

    spec_map = {
        "v3_l2_hp00": ("l2", 0.25, 0.00),
        "v3_l2_hp08": ("l2", 0.25, 0.08),
        "v3_kl_hp10": ("kl", 0.25, 0.10),
    }
    loss_m, lf0, lhp = spec_map[variant_name]
    wt_dir = os.path.join(work_dir, "weights")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(wt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    out_npz = os.path.join(wt_dir, f"{variant_name}.npz")
    r = fit_surfnturf_model(
        datasets,
        loss_mode=loss_m,
        n_types=10,
        use_lp=True,
        use_tet_oz=True,
        use_pauli_cap=True,
        zero_bulk_offset=True,
        use_cage=True,
        use_cond_oz=True,
        oz_phys_bounds=True,
        use_bintr=True,
        fit_box_scale=False,
        lam_f000=lf0,
        lam_hp=lhp,
        step=2,
        nconf=32,
        maxiter=220,
        out_npz=out_npz,
    )
    meta = {
        "npz": out_npz,
        "loss_mode": loss_m,
        "lam_f000": lf0,
        "lam_hp": lhp,
        "nit": r["nit"],
        "dt_s": r["dt_s"],
        "f000_diag": r["f000_diag"],
        "summary": inspect_weights_summary(out_npz),
    }
    with open(os.path.join(res_dir, f"train_{variant_name}.json"), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(meta, jf, indent=2)
    print(f"TRAINED {variant_name}: nit={r['nit']} dt={r['dt_s']}s f000={r['f000_diag']}", flush=True)


def stage_eval_hurry(work_dir: str, manifest_path: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with open(manifest_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    datasets = [(d["name"], d["map"], d["model"], float(d["B"])) for d in items]
    wt_dir = os.path.join(work_dir, "weights")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    train_meta = {}
    for vn in ("v3_l2_hp00", "v3_l2_hp08", "v3_kl_hp10"):
        mp = os.path.join(res_dir, f"train_{vn}.json")
        if os.path.isfile(mp):
            with open(mp, "r", encoding="utf-8") as f:
                train_meta[vn] = json.load(f)

    eval_candidates = {
        "v2_l2": get_pretrained_weights_path("v2_l2"),
        "v2_kl": get_pretrained_weights_path("v2_kl"),
        "v3_l2_hp00": os.path.join(wt_dir, "v3_l2_hp00.npz"),
        "v3_l2_hp08": os.path.join(wt_dir, "v3_l2_hp08.npz"),
        "v3_kl_hp10": os.path.join(wt_dir, "v3_kl_hp10.npz"),
    }
    hurry_eval = {k: {} for k in eval_candidates}
    for dname, map_p, mdl_p, b_val in datasets:
        grid, rho_sub = load_ccp4_map_and_grid(map_p, step=2)
        members, wts = load_ensemble(mdl_p, nconf=32, return_weights=True, use_lp=True)
        Phi_O, Phi_H, steric_H, extra = build_asu_features(
            grid, members, n_types=13, include_hpol=True, include_tet_oz=True,
            member_weights=wts, return_extra=True, include_cage=True, include_bintr=True,
        )
        ds = DatasetBundle(
            name=dname, grid=grid, rho_full=rho_sub, B_map=float(b_val),
            Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H, member_weights=wts,
            F_hbsol=extra["F_hbsol"], E_feats=extra["E_feats"],
            Cage_feats=extra["Cage_feats"], T_pin_asu=extra["T_pin_asu"], P_near_asu=extra["P_near_asu"],
        )
        targ_3d = rho_sub
        w_cell = grid.orbit_mult.astype(np.float64) / float(grid.nvox)
        targ_mean = float(np.dot(w_cell, ds.g_asu) * RHO_BULK)
        for cand_k, npz_p in eval_candidates.items():
            if not os.path.isfile(npz_p):
                continue
            sp_c, th_c = load_saved_spec_and_theta(npz_p)
            gh_asu, _ = forward_and_grad(sp_c, ds, th_c, compute_grad=False)
            pred_3d = grid.asu_to_full_3d(gh_asu) * RHO_BULK
            cc = float(np.corrcoef(targ_3d.ravel(), pred_3d.ravel())[0, 1])
            rmse = float(np.sqrt(np.mean((targ_3d - pred_3d) ** 2)))
            pred_mean = float(np.dot(w_cell, gh_asu) * RHO_BULK)
            hurry_eval[cand_k][dname] = {
                "cc": round(cc, 4),
                "rmse_eA3": round(rmse, 4),
                "pred_mean_eA3": round(pred_mean, 5),
                "targ_mean_eA3": round(targ_mean, 5),
                "f000_ratio": round(pred_mean / max(targ_mean, 1e-8), 4),
            }

    out = {
        "trained_models": train_meta,
        "v2_l2_summary": inspect_weights_summary(eval_candidates["v2_l2"]),
        "hurry_4md": hurry_eval,
    }
    with open(os.path.join(res_dir, "train_and_hurry.json"), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(out, jf, indent=2)
    print("STAGE_EVAL_HURRY_DONE", flush=True)


def stage_train(work_dir: str, manifest_path: str, threads: int) -> None:
    for vn in ("v3_l2_hp00", "v3_l2_hp08", "v3_kl_hp10"):
        stage_train_single(work_dir, manifest_path, vn, threads)
    stage_eval_hurry(work_dir, manifest_path, threads)


def _sample_trilin(arr_3d: np.ndarray, cell: gemmi.UnitCell, xyz: np.ndarray) -> np.ndarray:
    Fm = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    fr = np.mod(np.asarray(xyz, dtype=np.float64) @ Fm.T, 1.0)
    coords = [fr[:, a] * arr_3d.shape[a] for a in range(3)]
    return map_coordinates(arr_3d, coords, order=1, mode="wrap")


def _sample_sphere_max(arr_3d: np.ndarray, cell: gemmi.UnitCell, centers: np.ndarray, rad=0.80, step=0.25) -> np.ndarray:
    n = int(math.ceil(rad / step))
    offs = [
        (ix * step, iy * step, iz * step)
        for ix in range(-n, n + 1)
        for iy in range(-n, n + 1)
        for iz in range(-n, n + 1)
        if (ix * step) ** 2 + (iy * step) ** 2 + (iz * step) ** 2 <= rad * rad
    ]
    offs_a = np.array(offs, dtype=np.float64)
    best = np.full(len(centers), -1e9, dtype=np.float64)
    for off in offs_a:
        best = np.maximum(best, _sample_trilin(arr_3d, cell, centers + off[None, :]))
    return best


def stage_md150(work_dir: str, divot_stage_dir: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    wt_dir = os.path.join(work_dir, "weights")
    m_dir = os.path.join(work_dir, "maps_192")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(m_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    pdb_wet = "/petabyte/home/jamesh/projects/build_challenge/1aho/1aho_best_so_far_trimmed.pdb"
    if not os.path.isfile(pdb_wet):
        pdb_wet = glob.glob("/scratch/jamesh/**/1aho_best_so_far_trimmed.pdb")[0]
    pdb_dry = os.path.join(m_dir, "1aho_dry.pdb")
    strip_waters_pdb(pdb_wet, pdb_dry)

    def _load_p212121(p):
        m = gemmi.read_ccp4_map(str(p), setup=False)
        if m.grid.spacegroup is None or int(m.header_i32(23)) == 0:
            m.grid.spacegroup = gemmi.SpaceGroup("P 21 21 21")
        m.setup(float("nan"))
        return np.nan_to_num(np.array(m.grid, copy=True, dtype=np.float64), nan=0.0), m.grid.unit_cell

    md_arr, cell = _load_p212121(os.path.join(divot_stage_dir, "solvent_RestAll.map"))
    r3_arr, _ = _load_p212121(os.path.join(divot_stage_dir, "md2019_R3_bulk.map"))

    arms_cfg = [
        ("v2_l2_cont", get_pretrained_weights_path("v2_l2"), "off", None),
        ("v2_l2_cond", get_pretrained_weights_path("v2_l2"), "on", None),
        ("v2_l2_drya4_cont", get_pretrained_weights_path("v2_l2"), "off", "dry_a4"),
        ("v2_l2_drya4_cond", get_pretrained_weights_path("v2_l2"), "on", "dry_a4"),
        ("v3_l2_hp00_cont", os.path.join(wt_dir, "v3_l2_hp00.npz"), "off", None),
        ("v3_l2_hp00_cond", os.path.join(wt_dir, "v3_l2_hp00.npz"), "on", None),
        ("v3_l2_hp00_drya4_cond", os.path.join(wt_dir, "v3_l2_hp00.npz"), "on", "dry_a4"),
        ("v3_l2_hp08_cont", os.path.join(wt_dir, "v3_l2_hp08.npz"), "off", None),
        ("v3_l2_hp08_cond", os.path.join(wt_dir, "v3_l2_hp08.npz"), "on", None),
        ("v3_kl_hp10_cont", os.path.join(wt_dir, "v3_kl_hp10.npz"), "off", None),
        ("v3_kl_hp10_cond", os.path.join(wt_dir, "v3_kl_hp10.npz"), "on", None),
    ]

    map_dict = {"MD2019": md_arr}
    clash_checks = {}
    wx_1aho, _ = extract_ordered_waters(pdb_wet)
    st_1aho = gemmi.read_structure(pdb_wet)
    sg_1aho = gemmi.SpaceGroup(st_1aho.spacegroup_hm)

    # Precompute blank-altloc and per-altloc heavy atoms of 1aho_dry for G7 audit check
    st_dry = gemmi.read_structure(pdb_dry)
    F_m = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    O_m = np.array(cell.orth.mat.tolist(), dtype=np.float64)
    shifts = np.stack(np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], indexing="ij"), axis=-1).reshape(-1, 3)

    blank_hv = []
    alt_a_hv, alt_b_hv = [], []
    hv_pts, hv_is_pol, hv_key = [], [], []
    for ch in st_dry[0]:
        for r in ch:
            if r.name in ("HOH", "WAT", "DOD"):
                continue
            for a in r:
                if a.occ <= 0 or a.element.name in ("H", "D"):
                    continue
                pos = a.pos.tolist()
                hv_pts.append(pos)
                hv_is_pol.append(a.element.name in ("N", "O"))
                hv_key.append((r.seqid.num, a.name))
                al = a.altloc.strip() if a.altloc != "\0" else ""
                if not al:
                    blank_hv.append(pos)
                    alt_a_hv.append(pos)
                    alt_b_hv.append(pos)
                elif al == "A":
                    alt_a_hv.append(pos)
                elif al == "B":
                    alt_b_hv.append(pos)

    def _sym_tree(pts_list):
        if not pts_list:
            return None
        pts = np.asarray(pts_list, dtype=np.float64).reshape(-1, 3)
        pf = pts @ F_m.T
        pf = pf - np.floor(pf)
        acc = []
        for op in sg_1aho.operations():
            R = np.array(op.rot, dtype=np.float64) / op.DEN
            t = np.array(op.tran, dtype=np.float64) / op.DEN
            fr = pf @ R.T + t[None, :]
            fr = fr - np.floor(fr)
            for sh in shifts:
                cand = fr + sh[None, :]
                keep = np.all((cand >= -0.2) & (cand <= 1.2), axis=1)
                if np.any(keep):
                    acc.append(cand[keep] @ O_m.T)
        return cKDTree(np.vstack(acc)) if acc else None

    tr_blank = _sym_tree(blank_hv)
    tr_alt_a = _sym_tree(alt_a_hv)
    tr_alt_b = _sym_tree(alt_b_hv)

    # Grid voxel distances to obligate heavy atoms (either blank-altloc < 0.80 A, or < 0.80 A in ALL conformers A & B!)
    iu = np.arange(192, dtype=np.float64) / 192.0
    iv = np.arange(144, dtype=np.float64) / 144.0
    iw = np.arange(256, dtype=np.float64) / 256.0
    g_xyz = np.stack(np.meshgrid(iu, iv, iw, indexing="ij"), axis=-1).reshape(-1, 3) @ O_m.T
    d_va, _ = tr_alt_a.query(g_xyz)
    d_vb, _ = tr_alt_b.query(g_xyz)
    obligate_lt_08 = (d_va < 0.80) & (d_vb < 0.80)
    if tr_blank is not None:
        d_vbl, _ = tr_blank.query(g_xyz)
        obligate_lt_08 = obligate_lt_08 | (d_vbl < 0.80)
    vox_lt_08_blank = obligate_lt_08.reshape(192, 144, 256)

    for lbl, wt_p, cond_f, bmob_p in arms_cfg:
        pfx = os.path.join(m_dir, lbl)
        div_pdb = f"{pfx}_divots.pdb" if cond_f == "on" else None
        argv = [
            "predict", pdb_dry, pfx,
            "--shape", "192,144,256", "--dmin", "none",
            "--weights", wt_p, "--B", "5.0", "--condense", cond_f, "--nconf", "32",
        ]
        if bmob_p:
            argv.extend(["--bmob", bmob_p])
        if div_pdb:
            argv.extend(["--divots-pdb", div_pdb])
        have_map = _valid_ccp4(f"{pfx}_solvent.ccp4") and os.path.getsize(f"{pfx}_solvent.ccp4") >= 28312000
        have_div = (not div_pdb) or (os.path.isfile(div_pdb) and os.path.getsize(div_pdb) > 0)
        if not (have_map and have_div):
            call_cli(argv)
        arr_s, _ = _load_p212121(f"{pfx}_solvent.ccp4")
        map_dict[lbl] = arr_s

        if div_pdb and os.path.isfile(div_pdb):
            st_d = gemmi.read_structure(div_pdb)
            beads = [a for r in st_d[0][0] for a in r]
            b_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in beads], dtype=np.float64) if beads else np.zeros((0, 3))
            if len(b_xyz) > 0:
                bw = ((b_xyz @ F_m.T) % 1.0) @ O_m.T
                d_bl = tr_blank.query(bw)[0] if tr_blank is not None else np.full(len(bw), 99.0)
                d_ca, _ = tr_alt_a.query(bw)
                d_cb, _ = tr_alt_b.query(bw)
                both_clash = int(np.sum((d_ca < 2.20) & (d_cb < 2.20)))
                blank_clash = int(np.sum(d_bl < 2.20))
                untagged_ab_clash = sum(
                    1 for idx_a, a in enumerate(beads)
                    if (d_ca[idx_a] < 2.20 or d_cb[idx_a] < 2.20) and (a.altloc == "\0" or not a.altloc.strip())
                )
            else:
                both_clash = blank_clash = untagged_ab_clash = 0
            clash_checks[lbl] = {
                "n_beads_asu": len(beads),
                "min_b_iso": round(min((a.b_iso for a in beads), default=0.0), 2),
                "med_b_iso": round(float(np.median([a.b_iso for a in beads])) if beads else 0.0, 2),
                "blank_hv_clash_lt_2p2A": blank_clash,
                "all_conf_clash_lt_2p2A": both_clash,
                "untagged_alt_clash_lt_2p2A": untagged_ab_clash,
                "vox_lt_0p8A_blank_gt_0p1eA3": int(np.sum(arr_s[vox_lt_08_blank] > 0.10)),
                "hoh_match": discrete_divot_recall_vs_hoh(cell, sg_1aho, div_pdb, wx_1aho),
            }

    divots = []
    for ln in open(os.path.join(divot_stage_dir, "cw_md2019_R3_list.txt"), encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        sp = ln.split()
        divots.append((int(sp[0]), float(sp[8]), float(sp[9]), float(sp[10])))
    rest_map = {}
    for ln in open(os.path.join(divot_stage_dir, "restsites.txt"), encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        sp = ln.split()
        rest_map[int(sp[0])] = int(sp[1])

    hv_pts_a = np.asarray(hv_pts, dtype=np.float64)
    hv_pol_a = np.asarray(hv_is_pol, dtype=bool)
    hf = (hv_pts_a @ F_m.T) % 1.0
    exp_x, exp_p, exp_k = [], [], []
    for op in sg_1aho.operations():
        R = np.array(op.rot, dtype=np.float64) / op.DEN
        t = np.array(op.tran, dtype=np.float64) / op.DEN
        fr = (hf @ R.T + t[None, :]) % 1.0
        for sh in shifts:
            cand = fr + sh[None, :]
            keep = np.all((cand >= -0.2) & (cand <= 1.2), axis=1)
            if np.any(keep):
                exp_x.append(cand[keep] @ O_m.T)
                exp_p.append(hv_pol_a[keep])
                exp_k.extend([hv_key[i] for i in np.nonzero(keep)[0]])
    SX = np.vstack(exp_x)
    SP = np.concatenate(exp_p)

    ctrs = np.array([[x, y, z] for _, x, y, z in divots], dtype=np.float64)
    r3_c = _sample_trilin(r3_arr, cell, ctrs)
    c_vals = {k: _sample_trilin(arr, cell, ctrs) for k, arr in map_dict.items()}
    pk_vals = {k: _sample_sphere_max(arr, cell, ctrs, rad=0.80, step=0.25) for k, arr in map_dict.items()}

    meta = []
    for idx_d, (did, cx, cy, cz) in enumerate(divots):
        dd = np.linalg.norm(SX - np.array([cx, cy, cz])[None, :], axis=1)
        d_all = float(np.min(dd))
        d_pol = float(np.min(dd[SP])) if np.any(SP) else 99.0
        hb_idx = np.nonzero(SP & (dd >= 2.35) & (dd <= 3.35))[0]
        n_hb = len({exp_k[i] for i in hb_idx})
        meta.append({"id": did, "n_rest": rest_map.get(did, 0), "d_all": d_all, "d_pol": d_pol, "n_hb": n_hb, "i": idx_d})

    cats = [
        ("ALL_150", [m["i"] for m in meta]),
        ("A_altloc_clash", [m["i"] for m in meta if m["d_all"] < 2.35]),
        ("B_2nd_shell", [m["i"] for m in meta if m["d_all"] >= 2.35 and m["d_pol"] > 3.35]),
        ("C_1HB_1st_shell", [m["i"] for m in meta if m["d_all"] >= 2.35 and m["d_pol"] <= 3.35 and m["n_hb"] <= 1]),
        ("D_multiHB_cleft", [m["i"] for m in meta if m["d_all"] >= 2.35 and m["d_pol"] <= 3.35 and m["n_hb"] >= 2]),
        ("E_unrestrained", [m["i"] for m in meta if m["n_rest"] == 0]),
    ]
    div_table = {}
    for cname, idxs in cats:
        idx_a = np.array(idxs, dtype=np.int32)
        div_table[cname] = {"N": int(len(idx_a)), "models": {}}
        for k in map_dict:
            hc = int(np.sum((c_vals[k][idx_a] - r3_c[idx_a]) > 0.613))
            hp = int(np.sum((pk_vals[k][idx_a] - r3_c[idx_a]) > 0.613))
            div_table[cname]["models"][k] = {
                "hit_center": hc,
                "hit_pk08": hp,
                "med_center": round(float(np.median(c_vals[k][idx_a])), 3),
                "med_pk08": round(float(np.median(pk_vals[k][idx_a])), 3),
            }

    global_1aho = {}
    for k, arr in map_dict.items():
        diff_r3 = arr - r3_arr
        pos_e = float(np.sum(np.maximum(diff_r3, 0.0))) * float(cell.volume) / float(arr.size) / 4.0
        global_1aho[k] = {
            "max_eA3": round(float(np.max(arr)), 3),
            "mean_eA3": round(float(np.mean(arr)), 5),
            "ord_pos_e_asu": round(pos_e, 1),
            "cc_vs_md2019": round(float(np.corrcoef(md_arr.ravel(), arr.ravel())[0, 1]), 4),
            "peaks_ge_1p5_asu": round(float(np.sum(_find_26_local_maxima_mask(arr, 1.5))) / 4.0, 1),
        }

    out = {
        "global_1aho": global_1aho,
        "clash_and_g1_g7_audit": clash_checks,
        "divot_150_table": div_table,
    }
    with open(os.path.join(res_dir, "md150.json"), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(out, jf, indent=2)
    print("STAGE_MD150_DONE", flush=True)


def stage_xray_gt(work_dir: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    pp = discover_phenix_python()
    wt_dir = os.path.join(work_dir, "weights")
    g_sub = os.path.join(work_dir, "xray_gt_md2019")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(g_sub, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    cands = {
        "v2_l2": get_pretrained_weights_path("v2_l2"),
        "v3_l2_hp00": os.path.join(wt_dir, "v3_l2_hp00.npz"),
        "v3_l2_hp08": os.path.join(wt_dir, "v3_l2_hp08.npz"),
        "v3_kl_hp10": os.path.join(wt_dir, "v3_kl_hp10.npz"),
    }
    gt_dir = "/scratch/jamesh/maperror_gtcc2_2026-11-11/gt"
    gt_pdb = os.path.join(gt_dir, "start.pdb")
    gt_data = os.path.join(gt_dir, "gt_data.mtz")
    gt_truth = os.path.join(gt_dir, "gt_truth.mtz")
    gt_res = {}
    if os.path.isfile(gt_pdb) and os.path.isfile(gt_data) and os.path.isfile(gt_truth):
        sc_gf = score_arm_unified(pp, gt_pdb, gt_data, None, g_sub, "flat")
        fm_gt = sc_gf.pop("fm_mtz")
        sc_gf["truth"] = eval_gt_truth(fm_gt, gt_truth, None)
        gt_res["flat"] = sc_gf
        for wn, wp in cands.items():
            px = os.path.join(g_sub, f"0shot_{wn}")
            call_cli(["predict", gt_pdb, px, "--hkl", gt_data, "--weights", wp, "--B", "5.0", "--nconf", "32"])
            sc = score_arm_unified(pp, gt_pdb, gt_data, fm_gt, g_sub, f"0shot_{wn}", solv_prefix=px)
            fm_x = sc.pop("fm_mtz")
            sc["truth"] = eval_gt_truth(fm_x, gt_truth, f"{px}_solvent.ccp4")
            gt_res[f"0shot_{wn}"] = sc

            bm = os.path.join(g_sub, f"bmob_{wn}")
            call_cli(["fit-bmob", "--pdb", gt_pdb, "--fmodel-mtz", fm_gt, "--data-mtz", gt_data, "--hkl", gt_data, "--weights", wp, "--nconf", "32", "--out", bm])
            sc_b = score_arm_unified(pp, gt_pdb, gt_data, fm_gt, g_sub, f"bmob_{wn}", solv_prefix=bm)
            fm_b = sc_b.pop("fm_mtz")
            sc_b["truth"] = eval_gt_truth(fm_b, gt_truth, f"{bm}_solvent.ccp4")
            gt_res[f"bmob_{wn}"] = sc_b

            for arm in ("haze_peak", "hybrid"):
                dv = os.path.join(g_sub, f"{arm}_{wn}")
                call_cli(["fit-divot", "--pdb", gt_pdb, "--fmodel-mtz", fm_b, "--data-mtz", gt_data, "--hkl", gt_data, "--base-ccp4", f"{bm}_solvent.ccp4", "--arm", arm, "--workers", str(threads), "--out", dv])
                sc_d = score_arm_unified(pp, gt_pdb, gt_data, fm_gt, g_sub, f"{arm}_{wn}", solv_prefix=dv)
                fm_d = sc_d.pop("fm_mtz")
                sc_d["truth"] = eval_gt_truth(fm_d, gt_truth, f"{dv}_solvent.ccp4")
                gt_res[f"{arm}_{wn}"] = sc_d
    with open(os.path.join(res_dir, "xray_gt.json"), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(gt_res, jf, indent=2)
    print("STAGE_XRAY_GT_DONE", flush=True)


def stage_xray_1aho_cand(work_dir: str, cand_filter: str | None, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    pp = discover_phenix_python()
    wt_dir = os.path.join(work_dir, "weights")
    sub_tag = f"xray_1aho_{cand_filter}" if cand_filter else "xray_1aho"
    x_dir = os.path.join(work_dir, sub_tag)
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(x_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    all_cands = {
        "v2_l2": get_pretrained_weights_path("v2_l2"),
        "v3_l2_hp00": os.path.join(wt_dir, "v3_l2_hp00.npz"),
        "v3_l2_hp08": os.path.join(wt_dir, "v3_l2_hp08.npz"),
        "v3_kl_hp10": os.path.join(wt_dir, "v3_kl_hp10.npz"),
    }
    cands = {cand_filter: all_cands[cand_filter]} if cand_filter else all_cands

    pdb_wet = "/petabyte/home/jamesh/projects/build_challenge/1aho/1aho_best_so_far_trimmed.pdb"
    if not os.path.isfile(pdb_wet):
        pdb_wet = glob.glob("/scratch/jamesh/**/1aho_best_so_far_trimmed.pdb")[0]
    pdb_dry = os.path.join(x_dir, "1aho_dry.pdb")
    strip_waters_pdb(pdb_wet, pdb_dry)
    data_mtz = "/petabyte/home/jamesh/projects/phenix_user_solvent/example/refme.mtz"

    real_1aho = {}
    sc_df = score_arm_unified(pp, pdb_dry, data_mtz, None, x_dir, "dry_flat")
    fm_dry = sc_df.pop("fm_mtz")
    real_1aho["dry_flat"] = sc_df

    sc_wf = score_arm_unified(pp, pdb_wet, data_mtz, None, x_dir, "wet_flat")
    fm_wet = sc_wf.pop("fm_mtz")
    real_1aho["wet_flat"] = sc_wf

    for wn, wp in cands.items():
        for cond_f in ("off", "on"):
            sfx = "cont" if cond_f == "off" else "cond"
            pd = os.path.join(x_dir, f"dry_0shot_{wn}_{sfx}")
            call_cli_cached(["predict", pdb_dry, pd, "--hkl", data_mtz, "--weights", wp, "--B", "5.0", "--condense", cond_f, "--nconf", "32"], f"{pd}_fpart.mtz", f"{pd}_solvent.ccp4")
            scd = score_arm_unified(pp, pdb_dry, data_mtz, fm_dry, x_dir, f"dry_0shot_{wn}_{sfx}", solv_prefix=pd, also_phx_k1=(cond_f == "off"))
            scd.pop("fm_mtz", None)
            real_1aho[f"dry_0shot_{wn}_{sfx}"] = scd

            pw = os.path.join(x_dir, f"wet_0shot_{wn}_{sfx}")
            call_cli_cached(["predict", pdb_wet, pw, "--hkl", data_mtz, "--weights", wp, "--B", "5.0", "--condense", cond_f, "--nconf", "32"], f"{pw}_fpart.mtz", f"{pw}_solvent.ccp4")
            scw = score_arm_unified(pp, pdb_wet, data_mtz, fm_wet, x_dir, f"wet_0shot_{wn}_{sfx}", solv_prefix=pw, also_phx_k1=(cond_f == "off"))
            scw.pop("fm_mtz", None)
            real_1aho[f"wet_0shot_{wn}_{sfx}"] = scw

            p_da4 = os.path.join(x_dir, f"dry_physB_{wn}_{sfx}")
            call_cli_cached(["predict", pdb_dry, p_da4, "--hkl", data_mtz, "--weights", wp, "--bmob", "dry_a4", "--condense", cond_f, "--nconf", "32"], f"{p_da4}_fpart.mtz", f"{p_da4}_solvent.ccp4")
            sc_da4 = score_arm_unified(pp, pdb_dry, data_mtz, fm_dry, x_dir, f"dry_physB_{wn}_{sfx}", solv_prefix=p_da4)
            sc_da4.pop("fm_mtz", None)
            real_1aho[f"dry_physB_{wn}_{sfx}"] = sc_da4

        bm_d = os.path.join(x_dir, f"dry_bmob_{wn}")
        call_cli_cached(["fit-bmob", "--pdb", pdb_dry, "--fmodel-mtz", fm_dry, "--data-mtz", data_mtz, "--hkl", data_mtz, "--weights", wp, "--nconf", "32", "--out", bm_d], f"{bm_d}_fpart.mtz", f"{bm_d}_solvent.ccp4")
        sc_bmd = score_arm_unified(pp, pdb_dry, data_mtz, fm_dry, x_dir, f"dry_bmob_{wn}", solv_prefix=bm_d, also_phx_k1=True)
        fm_bmd = sc_bmd.pop("fm_mtz")
        real_1aho[f"dry_bmob_{wn}"] = sc_bmd

        bm_dj = os.path.join(x_dir, f"dry_bmob_joint_{wn}")
        call_cli_cached(["fit-bmob", "--pdb", pdb_dry, "--fmodel-mtz", fm_dry, "--data-mtz", data_mtz, "--hkl", data_mtz, "--weights", wp, "--mode", "joint", "--nconf", "32", "--out", bm_dj], f"{bm_dj}_fpart.mtz", f"{bm_dj}_solvent.ccp4")
        sc_bmdj = score_arm_unified(pp, pdb_dry, data_mtz, fm_dry, x_dir, f"dry_bmob_joint_{wn}", solv_prefix=bm_dj, also_phx_k1=True)
        sc_bmdj.pop("fm_mtz", None)
        real_1aho[f"dry_bmob_joint_{wn}"] = sc_bmdj

        for arm in ("haze", "haze_peak", "hybrid"):
            dv_d = os.path.join(x_dir, f"dry_{arm}_{wn}")
            call_cli_cached(["fit-divot", "--pdb", pdb_dry, "--fmodel-mtz", fm_bmd, "--data-mtz", data_mtz, "--hkl", data_mtz, "--base-ccp4", f"{bm_d}_solvent.ccp4", "--arm", arm, "--workers", str(threads), "--out", dv_d], f"{dv_d}_fpart.mtz", f"{dv_d}_solvent.ccp4")
            sc_dvd = score_arm_unified(pp, pdb_dry, data_mtz, fm_dry, x_dir, f"dry_{arm}_{wn}", solv_prefix=dv_d, also_phx_k1=True)
            sc_dvd.pop("fm_mtz", None)
            real_1aho[f"dry_{arm}_{wn}"] = sc_dvd

        bm_w = os.path.join(x_dir, f"wet_bmob_{wn}")
        call_cli_cached(["fit-bmob", "--pdb", pdb_wet, "--fmodel-mtz", fm_wet, "--data-mtz", data_mtz, "--hkl", data_mtz, "--weights", wp, "--nconf", "32", "--out", bm_w], f"{bm_w}_fpart.mtz", f"{bm_w}_solvent.ccp4")
        sc_bmw = score_arm_unified(pp, pdb_wet, data_mtz, fm_wet, x_dir, f"wet_bmob_{wn}", solv_prefix=bm_w, also_phx_k1=True)
        fm_bmw = sc_bmw.pop("fm_mtz")
        real_1aho[f"wet_bmob_{wn}"] = sc_bmw

        for arm in ("haze_peak", "hybrid"):
            dv_w = os.path.join(x_dir, f"wet_{arm}_{wn}")
            call_cli_cached(["fit-divot", "--pdb", pdb_wet, "--fmodel-mtz", fm_bmw, "--data-mtz", data_mtz, "--hkl", data_mtz, "--base-ccp4", f"{bm_w}_solvent.ccp4", "--arm", arm, "--workers", str(threads), "--out", dv_w], f"{dv_w}_fpart.mtz", f"{dv_w}_solvent.ccp4")
            sc_dvw = score_arm_unified(pp, pdb_wet, data_mtz, fm_wet, x_dir, f"wet_{arm}_{wn}", solv_prefix=dv_w, also_phx_k1=True)
            sc_dvw.pop("fm_mtz", None)
            real_1aho[f"wet_{arm}_{wn}"] = sc_dvw

    out_fn = f"xray_1aho_{cand_filter}.json" if cand_filter else "xray_1aho_all.json"
    with open(os.path.join(res_dir, out_fn), "w", encoding="utf-8", newline="\n") as jf:
        json.dump(real_1aho, jf, indent=2)
    print(f"STAGE_XRAY_1AHO_DONE {cand_filter or 'all'}", flush=True)


def stage_xray_1aho(work_dir: str, threads: int) -> None:
    stage_xray_gt(work_dir, threads)
    stage_xray_1aho_cand(work_dir, None, threads)


def stage_xray_ood(work_dir: str, code: str, threads: int, cand_filter: str | None = None) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    pp = discover_phenix_python()
    wt_dir = os.path.join(work_dir, "weights")
    # Share xray_{code} directory for read/write of distinct <arm>_<wn> files while isolating phx_flat per cand if needed
    o_dir = os.path.join(work_dir, f"xray_{code}")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(o_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    w_bench = "/scratch/jamesh/surfnturf_bench8_2026-11-20"
    manifest8 = json.load(open(os.path.join(w_bench, "stage", "manifest.json"), encoding="utf-8"))
    st_d = os.path.join(w_bench, "stage", code)
    wet_p = os.path.join(st_d, f"{code}.pdb")
    dry_p = os.path.join(st_d, f"{code}_dry.pdb")
    d_mtz = os.path.join(st_d, f"{code}_data.mtz")
    ligs = [os.path.join(st_d, fn) for fn in manifest8[code].get("lig_cifs", [])]

    all_cands = {
        "v2_l2": get_pretrained_weights_path("v2_l2"),
        "v3_l2_hp00": os.path.join(wt_dir, "v3_l2_hp00.npz"),
        "v3_l2_hp08": os.path.join(wt_dir, "v3_l2_hp08.npz"),
        "v3_kl_hp10": os.path.join(wt_dir, "v3_kl_hp10.npz"),
    }
    cands = {cand_filter: all_cands[cand_filter]} if cand_filter else all_cands

    wx, _ = extract_ordered_waters(wet_p)
    wat_recall = {}
    for wn, wp in cands.items():
        for cond_f in ("off", "on"):
            sfx = "cont" if cond_f == "off" else "cond"
            div_pdb = os.path.join(o_dir, f"{code}_{wn}_divots.pdb") if cond_f == "on" else None
            cell_w, sg_w, _, _, want_3d, _, solv_3d = predict_maps_for_target(
                dry_p, weights=wp, B_map=5.0, grid_spacing=0.45, nconf=32, condense=cond_f, divots_pdb_out=div_pdb
            )
            gs = gemmi.FloatGrid(*solv_3d.shape)
            gs.set_unit_cell(cell_w)
            gs.spacegroup = sg_w
            np.array(gs, copy=False)[:] = solv_3d.astype(np.float32)
            s_vals = np.array([gs.interpolate_value(gemmi.Position(*xyz)) for xyz in wx], dtype=np.float64) if len(wx) else np.zeros(0)
            rec = {
                "n_hoh": int(len(wx)),
                "med_solv_eA3": round(float(np.median(s_vals)), 3) if len(wx) else None,
                "pct_solv_gt_08eA3": round(float(100.0 * np.mean(s_vals > 0.80)), 2) if len(wx) else None,
                "mean_solv_eA3": round(float(np.mean(solv_3d)), 5),
                "max_solv_eA3": round(float(np.max(solv_3d)), 3),
            }
            if div_pdb:
                rec["divot_pdb_match"] = discrete_divot_recall_vs_hoh(cell_w, sg_w, div_pdb, wx)
            wat_recall[f"{wn}_{sfx}"] = rec

    arms = {}
    flat_dir = o_dir if _valid_mtz(os.path.join(o_dir, "phx_dry_flat_float", "dry_flat_001_f_model.mtz")) else os.path.join(o_dir, f"flat_{cand_filter or 'all'}")
    sc_df = score_arm_unified(pp, dry_p, d_mtz, None, flat_dir, "dry_flat", lig_cifs=ligs)
    fm_d = sc_df.pop("fm_mtz")
    arms["dry_flat"] = sc_df

    flat_w_dir = o_dir if _valid_mtz(os.path.join(o_dir, "phx_wet_flat_float", "wet_flat_001_f_model.mtz")) else os.path.join(o_dir, f"flat_{cand_filter or 'all'}")
    sc_wf = score_arm_unified(pp, wet_p, d_mtz, None, flat_w_dir, "wet_flat", lig_cifs=ligs)
    fm_w = sc_wf.pop("fm_mtz")
    arms["wet_flat"] = sc_wf

    for wn, wp in cands.items():
        for cond_f in ("off", "on"):
            sfx = "cont" if cond_f == "off" else "cond"
            pd = os.path.join(o_dir, f"dry_0shot_{wn}_{sfx}")
            call_cli_cached(["predict", dry_p, pd, "--hkl", d_mtz, "--weights", wp, "--B", "5.0", "--condense", cond_f, "--nconf", "32"], f"{pd}_fpart.mtz", f"{pd}_solvent.ccp4")
            scd = score_arm_unified(pp, dry_p, d_mtz, fm_d, o_dir, f"dry_0shot_{wn}_{sfx}", solv_prefix=pd, lig_cifs=ligs)
            scd.pop("fm_mtz", None)
            arms[f"dry_0shot_{wn}_{sfx}"] = scd

            pw = os.path.join(o_dir, f"wet_0shot_{wn}_{sfx}")
            call_cli_cached(["predict", wet_p, pw, "--hkl", d_mtz, "--weights", wp, "--B", "5.0", "--condense", cond_f, "--nconf", "32"], f"{pw}_fpart.mtz", f"{pw}_solvent.ccp4")
            scw = score_arm_unified(pp, wet_p, d_mtz, fm_w, o_dir, f"wet_0shot_{wn}_{sfx}", solv_prefix=pw, lig_cifs=ligs)
            scw.pop("fm_mtz", None)
            arms[f"wet_0shot_{wn}_{sfx}"] = scw

        bmd = os.path.join(o_dir, f"dry_bmob_{wn}")
        call_cli_cached(["fit-bmob", "--pdb", dry_p, "--fmodel-mtz", fm_d, "--data-mtz", d_mtz, "--hkl", d_mtz, "--weights", wp, "--nconf", "32", "--out", bmd], f"{bmd}_fpart.mtz", f"{bmd}_solvent.ccp4")
        sc_bmd = score_arm_unified(pp, dry_p, d_mtz, fm_d, o_dir, f"dry_bmob_{wn}", solv_prefix=bmd, lig_cifs=ligs)
        fm_bmd = sc_bmd.pop("fm_mtz")
        arms[f"dry_bmob_{wn}"] = sc_bmd

        div_arms = ("haze_peak", "hybrid") if code == "8c5n" else ("haze_peak",)
        for arm in div_arms:
            dv = os.path.join(o_dir, f"dry_{arm}_{wn}")
            call_cli_cached(["fit-divot", "--pdb", dry_p, "--fmodel-mtz", fm_bmd, "--data-mtz", d_mtz, "--hkl", d_mtz, "--base-ccp4", f"{bmd}_solvent.ccp4", "--arm", arm, "--workers", str(threads), "--out", dv], f"{dv}_fpart.mtz", f"{dv}_solvent.ccp4")
            sc_dv = score_arm_unified(pp, dry_p, d_mtz, fm_d, o_dir, f"dry_{arm}_{wn}", solv_prefix=dv, lig_cifs=ligs)
            sc_dv.pop("fm_mtz", None)
            arms[f"dry_{arm}_{wn}"] = sc_dv

        bmw = os.path.join(o_dir, f"wet_bmob_{wn}")
        call_cli_cached(["fit-bmob", "--pdb", wet_p, "--fmodel-mtz", fm_w, "--data-mtz", d_mtz, "--hkl", d_mtz, "--weights", wp, "--nconf", "32", "--out", bmw], f"{bmw}_fpart.mtz", f"{bmw}_solvent.ccp4")
        sc_bmw = score_arm_unified(pp, wet_p, d_mtz, fm_w, o_dir, f"wet_bmob_{wn}", solv_prefix=bmw, lig_cifs=ligs)
        fm_bmw = sc_bmw.pop("fm_mtz")
        arms[f"wet_bmob_{wn}"] = sc_bmw

        w_arm = "hybrid" if code == "8c5n" else "haze_peak"
        dvw = os.path.join(o_dir, f"wet_{w_arm}_{wn}")
        call_cli_cached(["fit-divot", "--pdb", wet_p, "--fmodel-mtz", fm_bmw, "--data-mtz", d_mtz, "--hkl", d_mtz, "--base-ccp4", f"{bmw}_solvent.ccp4", "--arm", w_arm, "--workers", str(threads), "--out", dvw], f"{dvw}_fpart.mtz", f"{dvw}_solvent.ccp4")
        sc_dvw = score_arm_unified(pp, wet_p, d_mtz, fm_w, o_dir, f"wet_{w_arm}_{wn}", solv_prefix=dvw, lig_cifs=ligs)
        sc_dvw.pop("fm_mtz", None)
        arms[f"wet_{w_arm}_{wn}"] = sc_dvw

    out_fn = f"xray_{code}_{cand_filter}.json" if cand_filter else f"xray_{code}.json"
    with open(os.path.join(res_dir, out_fn), "w", encoding="utf-8", newline="\n") as jf:
        json.dump({"code": code, "water_recall": wat_recall, "arms": arms}, jf, indent=2)
    print(f"STAGE_XRAY_OOD_DONE {code} {cand_filter or 'all'}", flush=True)


def _sample_fofc_at_hoh108(map_mtz_path: str, pdb_wet_path: str) -> dict | None:
    if not map_mtz_path or not os.path.isfile(map_mtz_path):
        return None
    st = gemmi.read_structure(pdb_wet_path)
    pos108 = None
    for ch in st[0]:
        for r in ch:
            if r.name in ("HOH", "WAT") and r.seqid.num == 108:
                for a in r:
                    if a.element.name == "O":
                        pos108 = a.pos
                        break
    if pos108 is None:
        return None
    mtz = gemmi.read_mtz_file(map_mtz_path)
    if "FOFCWT" not in mtz.column_labels():
        return None
    grid_fofc = mtz.transform_f_phi_to_map("FOFCWT", "PHFOFCWT", sample_rate=3.0)
    arr = np.array(grid_fofc, copy=False)
    sig = float(np.std(arr))
    val = float(grid_fofc.interpolate_value(pos108))
    return {"eA3": round(val, 4), "sigma": round(val / max(sig, 1e-8), 2)}


def stage_refine_k1(work_dir: str, weights_choice: str, threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    r_dir = os.path.join(work_dir, "refine_k1")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(r_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    inp_dir = "/scratch/jamesh/surfnturf_refine_k1_2026-11-26/inputs"
    pdb_wet = os.path.join(inp_dir, "trimmed_wet.pdb")
    pdb_dry = os.path.join(inp_dir, "trimmed_dry.pdb")
    data_mtz = os.path.join(inp_dir, "refme_ex.mtz")
    md_fpart = os.path.join(inp_dir, "md2019_all.mtz")

    wt_use = weights_choice
    wt_cand = os.path.join(work_dir, "weights", f"{weights_choice}.npz")
    if os.path.isfile(wt_cand):
        wt_use = wt_cand

    arms_out = {}
    # 1. MD2019 3-macrocycle comparison: float vs dcut=0 vs dcut=6.0
    for tag_m, pdb_in in (("dry", pdb_dry), ("wet", pdb_wet)):
        if tag_m == "wet":
            # Displace ordered HOH from MD2019 solvent_RestAll.map onto refme_ex.mtz
            fp_use = os.path.join(r_dir, "md2019_wet_bulk_fpart.mtz")
            if not _valid_mtz(fp_use):
                from surfnturf.field import ASUGrid
                from surfnturf.io import displace_ordered_waters, write_fpart_mtz_on_hkl
                md_map_p = "/scratch/jamesh/surfnturf_divot_pred_2026-11-25/solvent_RestAll.map"
                m_md = gemmi.read_ccp4_map(md_map_p, setup=False)
                m_md.grid.spacegroup = gemmi.SpaceGroup("P 21 21 21")
                m_md.setup(float("nan"))
                arr_md = np.nan_to_num(np.array(m_md.grid, copy=True, dtype=np.float64), nan=0.0)
                g_md = ASUGrid(m_md.grid.unit_cell, gemmi.SpaceGroup("P 21 21 21"), arr_md.shape, step=1)
                wx, wo = extract_ordered_waters(pdb_wet)
                bulk_md, _, _ = displace_ordered_waters(g_md, arr_md, wx, wo)
                tmp_fp = f"{fp_use}.{weights_choice}.tmp.mtz"
                write_fpart_mtz_on_hkl(bulk_md, m_md.grid.unit_cell, data_mtz, tmp_fp, sg=gemmi.SpaceGroup("P 21 21 21"))
                os.replace(tmp_fp, fp_use)
        else:
            fp_use = md_fpart

        for mode_lbl, fkm, dcut in (
            ("float", None, 0.0),
            ("k1_dcut0", 1.0, 0.0),
            ("k1_dcut6", 1.0, 6.0),
        ):
            out_p = os.path.join(r_dir, f"md2019_{tag_m}_{mode_lbl}")
            sum_j = f"{out_p}_refine_summary.json"
            if os.path.isfile(sum_j) and _valid_mtz(f"{out_p}_001_f_model.mtz"):
                fin = dict(json.load(open(sum_j, encoding="utf-8"))["final"])
            else:
                s = run_unit_scale_refinement(
                    pdb_in, data_mtz, out_p,
                    solvent_mode="fpart", fpart_mtz=fp_use,
                    rounds=1, macro_cycles=3, strategy="individual_sites+occupancies",
                    fix_k_mask=fkm, low_res_k_iso_d_cut=dcut, workers=threads,
                )
                fin = dict(s["final"])
            fin["hoh108_fofc"] = _sample_fofc_at_hoh108(fin.get("map_coeffs_mtz"), pdb_wet)
            arms_out[f"md2019_{tag_m}_{mode_lbl}"] = fin

    # 2. Zero-MD surfnturf refine (3 macrocycles) comparing float vs k1_dcut6 on haze_peak & hybrid
    w_pfx = "snt" if weights_choice == "v2_l2" else f"snt_{weights_choice}"
    for tag_m, pdb_in in (("dry", pdb_dry), ("wet", pdb_wet)):
        for smode in ("haze_peak", "hybrid"):
            for mode_lbl, fkm, dcut in (("float", None, 0.0), ("k1_dcut6", 1.0, 6.0)):
                out_p = os.path.join(r_dir, f"{w_pfx}_{tag_m}_{smode}_{mode_lbl}")
                sum_j = f"{out_p}_refine_summary.json"
                if os.path.isfile(sum_j) and _valid_mtz(f"{out_p}_001_f_model.mtz"):
                    fin = dict(json.load(open(sum_j, encoding="utf-8"))["final"])
                else:
                    s = run_unit_scale_refinement(
                        pdb_in, data_mtz, out_p,
                        solvent_mode=smode, weights=wt_use,
                        rounds=1, macro_cycles=3, strategy="individual_sites+occupancies",
                        fix_k_mask=fkm, low_res_k_iso_d_cut=dcut, nconf=32, workers=threads,
                    )
                    fin = dict(s["final"])
                fin["hoh108_fofc"] = _sample_fofc_at_hoh108(fin.get("map_coeffs_mtz"), pdb_wet)
                arms_out[f"snt_{tag_m}_{smode}_{mode_lbl}"] = fin

    out_fn = "refine_k1.json" if weights_choice == "v2_l2" else f"refine_k1_{weights_choice}.json"
    with open(os.path.join(res_dir, out_fn), "w", encoding="utf-8", newline="\n") as jf:
        json.dump({"weights_used": wt_use, "arms": arms_out}, jf, indent=2)
    print(f"STAGE_REFINE_K1_DONE {weights_choice}", flush=True)


def stage_merge(work_dir: str, out_json: str) -> None:
    res_dir = os.path.join(work_dir, "results")
    merged = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for key, fname in (
        ("unit_tests", "tests.json"),
        ("train_and_hurry", "train_and_hurry.json"),
        ("md150", "md150.json"),
        ("refine_k1", "refine_k1.json"),
        ("refine_k1_v3_l2_hp00", "refine_k1_v3_l2_hp00.json"),
    ):
        fp = os.path.join(res_dir, fname)
        if os.path.isfile(fp):
            with open(fp, "r", encoding="utf-8") as f:
                merged[key] = json.load(f)

    for code in ("8c5n", "3que", "9arn"):
        full_p = os.path.join(res_dir, f"xray_{code}.json")
        if os.path.isfile(full_p):
            with open(full_p, "r", encoding="utf-8") as f:
                merged[f"xray_{code}"] = json.load(f)
        else:
            wr_acc, arms_acc = {}, {}
            for cn in ("v2_l2", "v3_l2_hp00", "v3_l2_hp08", "v3_kl_hp10"):
                cp = os.path.join(res_dir, f"xray_{code}_{cn}.json")
                if os.path.isfile(cp):
                    with open(cp, "r", encoding="utf-8") as f:
                        sub = json.load(f)
                    wr_acc.update(sub.get("water_recall", {}))
                    arms_acc.update(sub.get("arms", {}))
            if wr_acc or arms_acc:
                merged[f"xray_{code}"] = {"code": code, "water_recall": wr_acc, "arms": arms_acc}

    # Assemble xray_1aho from either combined xray_1aho.json or split xray_gt.json + xray_1aho_<cand>.json
    x1_full = os.path.join(res_dir, "xray_1aho.json")
    if os.path.isfile(x1_full):
        with open(x1_full, "r", encoding="utf-8") as f:
            merged["xray_1aho"] = json.load(f)
    else:
        gt_d = {}
        gt_p = os.path.join(res_dir, "xray_gt.json")
        if os.path.isfile(gt_p):
            with open(gt_p, "r", encoding="utf-8") as f:
                gt_d = json.load(f)
        r1_d = {}
        all_p = os.path.join(res_dir, "xray_1aho_all.json")
        if os.path.isfile(all_p):
            with open(all_p, "r", encoding="utf-8") as f:
                r1_d.update(json.load(f))
        for cn in ("v2_l2", "v3_l2_hp00", "v3_l2_hp08", "v3_kl_hp10"):
            cp = os.path.join(res_dir, f"xray_1aho_{cn}.json")
            if os.path.isfile(cp):
                with open(cp, "r", encoding="utf-8") as f:
                    r1_d.update(json.load(f))
        if gt_d or r1_d:
            merged["xray_1aho"] = {"md2019_gt": gt_d, "real_1aho": r1_d}

    # Objective G15 / §5.3 default-weight audit table (blind work_val + uncontaminated R_free verification)
    if all(k in merged for k in ("xray_1aho", "xray_8c5n", "xray_3que")):
        comp = {}
        a1 = merged["xray_1aho"].get("real_1aho", {})
        a8 = merged["xray_8c5n"].get("arms", {})
        a3 = merged["xray_3que"].get("arms", {})
        for wn in ("v2_l2", "v3_l2_hp00", "v3_l2_hp08", "v3_kl_hp10"):
            if f"dry_0shot_{wn}_cont" not in a1 or f"dry_0shot_{wn}_cont" not in a8 or f"dry_0shot_{wn}_cont" not in a3:
                continue
            comp[wn] = {
                "1aho_dry_0shot_rval": a1[f"dry_0shot_{wn}_cont"]["k1_ruler"]["r_val_1scalar"],
                "1aho_dry_0shot_rfree_phx": a1[f"dry_0shot_{wn}_cont"]["phx_float_rfree"],
                "1aho_dry_0shot_rfree_k1_dcut6": a1[f"dry_0shot_{wn}_cont"]["phx_k1_dcut6"]["r_free"],
                "1aho_wet_0shot_rfree_phx": a1[f"wet_0shot_{wn}_cont"]["phx_float_rfree"],
                "1aho_dry_bmob_rfree_phx": a1[f"dry_bmob_{wn}"]["phx_float_rfree"],
                "1aho_dry_bmob_rfree_k1_dcut6": a1[f"dry_bmob_{wn}"]["phx_k1_dcut6"]["r_free"],
                "8c5n_dry_0shot_rval": a8[f"dry_0shot_{wn}_cont"]["k1_ruler"]["r_val_1scalar"],
                "8c5n_dry_0shot_rfree_phx": a8[f"dry_0shot_{wn}_cont"]["phx_float_rfree"],
                "8c5n_dry_bmob_rfree_phx": a8[f"dry_bmob_{wn}"]["phx_float_rfree"],
                "3que_dry_0shot_rval": a3[f"dry_0shot_{wn}_cont"]["k1_ruler"]["r_val_1scalar"],
                "3que_dry_0shot_rfree_phx": a3[f"dry_0shot_{wn}_cont"]["phx_float_rfree"],
                "3que_dry_bmob_rfree_phx": a3[f"dry_bmob_{wn}"]["phx_float_rfree"],
            }
        merged["g15_head_to_head"] = comp

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8", newline="\n") as jf:
        json.dump(merged, jf, indent=2)
    print(f"MERGED -> {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=[
            "tests", "train", "train_single", "eval_hurry",
            "md150", "xray_gt", "xray_1aho_cand", "xray_1aho", "xray_ood", "refine_k1", "merge",
        ],
    )
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--manifest", default="/scratch/jamesh/surfnturf_divot_pred_2026-11-25/manifest_4md.json")
    ap.add_argument("--divot-stage-dir", default="/scratch/jamesh/surfnturf_divot_pred_2026-11-25")
    ap.add_argument("--variant", default="v3_l2_hp00")
    ap.add_argument("--cand", default=None)
    ap.add_argument("--code", default="8c5n", choices=["8c5n", "3que", "9arn"])
    ap.add_argument("--weights", default="v2_l2")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    wdir = os.path.abspath(args.work_dir)
    os.makedirs(wdir, exist_ok=True)
    if args.stage == "tests":
        stage_tests(wdir)
    elif args.stage == "train":
        stage_train(wdir, args.manifest, args.threads)
    elif args.stage == "train_single":
        stage_train_single(wdir, args.manifest, args.variant, args.threads)
    elif args.stage == "eval_hurry":
        stage_eval_hurry(wdir, args.manifest, args.threads)
    elif args.stage == "md150":
        stage_md150(wdir, args.divot_stage_dir, args.threads)
    elif args.stage == "xray_gt":
        stage_xray_gt(wdir, args.threads)
    elif args.stage == "xray_1aho_cand":
        stage_xray_1aho_cand(wdir, args.cand, args.threads)
    elif args.stage == "xray_1aho":
        stage_xray_1aho(wdir, args.threads)
    elif args.stage == "xray_ood":
        stage_xray_ood(wdir, args.code, args.threads, cand_filter=args.cand)
    elif args.stage == "refine_k1":
        stage_refine_k1(wdir, args.weights, args.threads)
    elif args.stage == "merge":
        out_j = args.out_json or os.path.join(wdir, "results", "v030_benchmark_results.json")
        stage_merge(wdir, out_j)


if __name__ == "__main__":
    main()
