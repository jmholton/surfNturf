"""Turnkey unit-scale (`k_mask === 1.000`) crystallographic refinement coupling `surfNturf` and `phenix.refine`.

Prevents `phenix.refine` from down-scaling (`k_mask(s) < 1`) and vacuum-offsetting calibrated `e/A^3` solvent models:
  1. Fits or predicts an `F000`-calibrated, `0.0000 e/A^3` protein-core-vacuum solvent field strictly on the 90%
     `work_train` split (gated on 5% `work_val`, `R-free` test set 100% untouched),
  2. Executes `phenix.refine` via `surfnturf.phenix_k1` with `refinement.input.bulk_solvent_map.fix_k_mask=1.0`
     (`K_MASK(h) === 1.000000` at every reflection, `update_f_part1=False`, `apply_overall_isotropic_scale_to_adp=False`,
     and full `mode=fast` per-bin `k_isotropic(s) * k_anisotropic(h)` active),
  3. Optionally iterates outer macro-rounds (`--rounds N`), refreshing the `surfNturf` solvent field as protein/water
     coordinates and occupancies improve, and verifies `K_MASK === 1.000` in the exported `*_f_model.mtz`.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import gemmi


def discover_phenix_python(explicit_path: str | None = None) -> str:
    """Locate a working `phenix.python` executable."""
    if explicit_path:
        if os.path.isfile(explicit_path) and os.access(explicit_path, os.X_OK):
            return explicit_path
        found = shutil.which(explicit_path)
        if found:
            return found
        raise FileNotFoundError(f"Requested --phenix-python {explicit_path!r} not found or not executable.")

    # 1. If current interpreter already has mmtbx + phenix.programs.phenix_refine, use sys.executable directly!
    try:
        import mmtbx.f_model.f_model  # noqa: F401
        import phenix.programs.phenix_refine  # noqa: F401
        return sys.executable
    except ImportError:
        pass

    # 2. Check PATH and PHENIX env vars
    for env_k in ("PHENIX", "LIBTBX_PREFIX"):
        pfx = os.environ.get(env_k, "")
        if pfx:
            for rel in ("bin/phenix.python", "phenix_bin/phenix.python", "build/bin/phenix.python"):
                cand = os.path.join(pfx, rel)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    return cand

    which_pp = shutil.which("phenix.python")
    if which_pp:
        return which_pp

    # 3. Standard beamline cluster & local WSL installations (Phenix 2.x and 1.21*)
    candidates = [
        "/programs/phenix-2.2-6143/bin/phenix.python",
        "/programs/phenix-2.1rc2-6037/phenix_bin/phenix.python",
        "/programs/phenix-2.1-6048/phenix_bin/phenix.python",
        "/programs/phenix-1.21-5207/build/bin/phenix.python",
        "/programs/phenix-1.21rc1-4903/build/bin/phenix.python",
    ] + sorted(glob.glob("/opt/xtal/phenix-*/build/bin/phenix.python"), reverse=True) + sorted(
        glob.glob("/opt/xtal/phenix-*/bin/phenix.python"), reverse=True
    )
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand

    raise RuntimeError(
        "Could not locate `phenix.python` on PATH or standard `/programs/phenix-*` / `/opt/xtal/phenix-*` locations; "
        "source `phenix_env.sh` or pass `--phenix-python /path/to/phenix.python`."
    )


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def invoke_phenix_k1_subprocess(
    phenix_python: str,
    phenix_args: list[str],
    fix_k_mask: float | None = 1.0,
    low_res_k_iso_d_cut: float = 6.0,
    disable_f_part1: bool = True,
    suppress_adp_back_trace: bool = True,
    cwd: str | None = None,
    log_path: str | None = None,
    omp_threads: int = 1,
) -> None:
    """Run `surfnturf.phenix_k1` under `phenix_python` with `CCTBX_CONDA_USE_ENVIRONMENT_VARIABLES=1`."""
    env = os.environ.copy()
    repo = _repo_root()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo}{os.pathsep}{prev_pp}" if prev_pp else repo
    # Required so libtbx dispatchers preserve PYTHONPATH into phenix's conda python
    env["CCTBX_CONDA_USE_ENVIRONMENT_VARIABLES"] = "1"
    env["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))

    fk_arg = "none" if fix_k_mask is None else f"{float(fix_k_mask):.8g}"
    script_path = os.path.join(repo, "surfnturf", "phenix_k1.py")
    cmd = [
        phenix_python,
        script_path,
        f"--fix-k-mask={fk_arg}",
        f"--low-res-kiso-dcut={float(low_res_k_iso_d_cut):.6g}",
    ]
    if not disable_f_part1:
        cmd.append("--keep-f-part1")
    if not suppress_adp_back_trace:
        cmd.append("--keep-adp-back-trace")
    cmd.extend(list(phenix_args))

    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            tail = ""
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                    tail = "".join(rf.readlines()[-40:])
            except OSError:
                pass
            raise RuntimeError(f"phenix_k1 exited with code {proc.returncode} (see {log_path}):\n{tail}")
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"phenix_k1 exited with code {proc.returncode}")


def inspect_fmodel_mtz_metrics(
    fmodel_mtz_path: str,
    free_flag_value: int | None = None,
    mean_solv_eA3: float = 0.14,
) -> dict:
    """Read `R_work`, `R_free`, `K_MASK`, `K_ISOTROPIC`, shell R-factors, and `(1 - bin1_k_mask) * <rho_solv>` pedestal."""
    from .bmob import free_mask_from_flags

    m = gemmi.read_mtz_file(fmodel_mtz_path)
    d = np.asarray(m.make_d_array(), dtype=np.float64)
    col = lambda name: np.asarray(m.column_with_label(name).array, dtype=np.float64)
    fo = col("FOBS")
    fm = col("FMODEL")
    fl = col("R_FREE_FLAGS")
    km = col("K_MASK")
    ki = col("K_ISOTROPIC")
    ka = col("K_ANISOTROPIC")

    valid = np.isfinite(fo) & (fo > 0.0) & np.isfinite(fm)
    free_m = free_mask_from_flags(fl, valid, free_flag_value=free_flag_value, source_desc=fmodel_mtz_path)
    work_m = valid & (~free_m)

    def _rfac(sel):
        den = float(np.sum(fo[sel])) if np.any(sel) else 0.0
        return float(np.sum(np.abs(fo[sel] - fm[sel])) / den) if den > 0.0 else float("nan")

    shells = {}
    for label, d_hi_lo in (
        (">10.0A", (999.0, 10.0)),
        ("10.0-6.0A", (10.0, 6.0)),
        ("6.0-3.0A", (6.0, 3.0)),
        ("3.0-1.5A", (3.0, 1.5)),
        ("<=1.5A", (1.5, 0.0)),
    ):
        in_sh = valid & (d <= d_hi_lo[0]) & (d > d_hi_lo[1])
        sw = in_sh & work_m
        sf = in_sh & free_m
        if np.any(in_sh):
            shells[label] = {
                "n_work": int(np.sum(sw)),
                "n_free": int(np.sum(sf)),
                "r_work": round(_rfac(sw), 6) if np.any(sw) else None,
                "r_free": round(_rfac(sf), 6) if np.any(sf) else None,
                "k_mask_mean": round(float(np.mean(km[in_sh])), 6),
                "k_iso_mean": round(float(np.mean(ki[in_sh])), 6),
                "k_aniso_mean": round(float(np.mean(ka[in_sh])), 6),
            }

    if ">10.0A" in shells:
        bin1_km = float(shells[">10.0A"]["k_mask_mean"])
    elif np.any(valid):
        d_cut_10pct = float(np.percentile(d[valid], 90.0))
        bin1_km = float(np.mean(km[valid & (d >= d_cut_10pct)]))
    else:
        bin1_km = 1.0
    pedestal_eA3 = (1.0 - bin1_km) * float(mean_solv_eA3)

    return {
        "fmodel_mtz": fmodel_mtz_path,
        "n_work": int(np.sum(work_m)),
        "n_free": int(np.sum(free_m)),
        "r_work": round(_rfac(work_m), 6),
        "r_free": round(_rfac(free_m), 6),
        "k_mask_min": round(float(np.min(km[valid])), 6),
        "k_mask_mean": round(float(np.mean(km[valid])), 6),
        "k_mask_max": round(float(np.max(km[valid])), 6),
        "bin1_k_mask": round(bin1_km, 6),
        "mean_solv_eA3": round(float(mean_solv_eA3), 5),
        "vacuum_pedestal_eA3": round(pedestal_eA3, 6),
        "k_iso_min": round(float(np.min(ki[valid])), 6),
        "k_iso_max": round(float(np.max(ki[valid])), 6),
        "shells": shells,
    }


def _run_cli_inproc(argv: list[str]) -> None:
    from .cli import main as cli_main
    cli_main(argv)


def run_unit_scale_refinement(
    pdb_path: str,
    data_mtz_path: str,
    out_prefix: str,
    *,
    solvent_mode: str = "bmob",
    fpart_mtz: str | None = None,
    fmodel_mtz: str | None = None,
    weights: str = "l2",
    bmob_mode: str = "auto",
    kmask_fit_mode: str = "fixed_one",
    rounds: int = 1,
    macro_cycles: int = 3,
    strategy: str | None = None,
    fix_k_mask: float | None = 1.0,
    low_res_k_iso_d_cut: float = 6.0,
    disable_f_part1: bool = True,
    suppress_adp_back_trace: bool = True,
    grid_spacing: float = 0.45,
    nconf: int = 32,
    free_flag_value: int | None = None,
    condense: str = "auto",
    phenix_python: str | None = None,
    extra_phenix_args: list[str] | None = None,
    workers: int = 4,
) -> dict:
    """Execute `rounds` outer cycles of `surfNturf` solvent modelling + unit-scale `phenix.refine`."""
    t0 = time.time()
    pp = discover_phenix_python(phenix_python)
    pdb_abs = os.path.abspath(pdb_path)
    mtz_abs = os.path.abspath(data_mtz_path)
    out_abs = os.path.abspath(out_prefix)
    out_dir = os.path.dirname(out_abs) or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    extra_args = list(extra_phenix_args or [])
    # Resolve relative .eff / file paths in extra_args before running in out_dir
    resolved_extra = []
    for a in extra_args:
        if "=" not in a and not a.startswith("-") and os.path.exists(a):
            resolved_extra.append(os.path.abspath(a))
        else:
            resolved_extra.append(a)

    cur_pdb = pdb_abs
    cur_fmodel = os.path.abspath(fmodel_mtz) if fmodel_mtz else None
    solv_mode = solvent_mode.lower()
    n_rounds = max(1, int(rounds))
    round_records = []

    for r_idx in range(1, n_rounds + 1):
        r_tag = f"{out_abs}_r{r_idx:02d}" if n_rounds > 1 else out_abs
        solv_pfx = f"{r_tag}_snt"

        # 1. Build or update FPART/PHIPART MTZ
        if solv_mode == "fpart":
            if not fpart_mtz:
                raise ValueError("--solvent-mode fpart requires --fpart-mtz <path>.")
            cur_fpart = os.path.abspath(fpart_mtz)
            cur_solv_ccp4 = None
        elif solv_mode == "predict":
            if fix_k_mask is not None:
                print(
                    "surfnturf warning: locking k_mask on a 0-shot 'predict' map sends any uncalibrated first-shell "
                    "sharpness mismatch into Fo-Fc / low-angle k_iso; prefer --solvent-mode bmob or haze_peak.",
                    file=sys.stderr,
                )
            pred_argv = [
                "predict", cur_pdb, solv_pfx,
                "--weights", str(weights),
                "--grid", str(grid_spacing),
                "--nconf", str(nconf),
                "--hkl", mtz_abs,
                "--condense", str(condense),
            ]
            wx_check = gemmi.read_structure(cur_pdb)
            has_wat = any(r.name in ("HOH", "WAT", "DOD") for ch in wx_check[0] for r in ch)
            pred_argv.extend(["--bmob", "wet_b5b" if has_wat else "dry_a4"])
            _run_cli_inproc(pred_argv)
            cur_fpart = f"{solv_pfx}_fpart.mtz"
            cur_solv_ccp4 = f"{solv_pfx}_bulk.ccp4" if os.path.isfile(f"{solv_pfx}_bulk.ccp4") else f"{solv_pfx}_solvent.ccp4"
        else:
            # Need an f_model.mtz for cur_pdb to fit B(x) / divots against 90% work_train |Fo|
            if cur_fmodel is None or not os.path.isfile(cur_fmodel):
                boot_pfx = f"{r_tag}_boot0"
                boot_base = os.path.basename(boot_pfx)
                # Bootstrap with 0-shot surfNturf FPART at k_mask=1 so initial FCALC & K_ANISO have clean low-angle scaling
                pred0_pfx = f"{r_tag}_init0"
                wx_check = gemmi.read_structure(cur_pdb)
                has_wat = any(r.name in ("HOH", "WAT", "DOD") for ch in wx_check[0] for r in ch)
                _run_cli_inproc([
                    "predict", cur_pdb, pred0_pfx,
                    "--weights", str(weights),
                    "--bmob", ("wet_b5b" if has_wat else "dry_a4"),
                    "--grid", str(grid_spacing),
                    "--nconf", str(nconf),
                    "--hkl", mtz_abs,
                    "--condense", str(condense),
                ])
                boot_args = [
                    cur_pdb, mtz_abs,
                    "refinement.main.number_of_macro_cycles=0",
                    f"refinement.input.bulk_solvent_map.file_name={pred0_pfx}_fpart.mtz",
                    "output.export_final_f_model=True",
                    f"output.prefix={boot_base}",
                    "--overwrite",
                ] + [x for x in resolved_extra if not x.startswith("output.prefix=") and "number_of_macro_cycles" not in x]
                invoke_phenix_k1_subprocess(
                    pp,
                    boot_args,
                    fix_k_mask=fix_k_mask,
                    low_res_k_iso_d_cut=low_res_k_iso_d_cut,
                    disable_f_part1=disable_f_part1,
                    suppress_adp_back_trace=suppress_adp_back_trace,
                    cwd=out_dir,
                    log_path=f"{boot_pfx}_phenix.log",
                )
                cur_fmodel = f"{boot_pfx}_001_f_model.mtz"

            bmob_pfx = solv_pfx if solv_mode == "bmob" else f"{solv_pfx}_bmob"
            bmob_argv = [
                "fit-bmob",
                "--pdb", cur_pdb,
                "--fmodel-mtz", cur_fmodel,
                "--data-mtz", mtz_abs,
                "--hkl", mtz_abs,
                "--out", bmob_pfx,
                "--weights", str(weights),
                "--mode", str(bmob_mode),
                "--kmask-mode", str(kmask_fit_mode),
                "--grid", str(grid_spacing),
                "--nconf", str(nconf),
            ]
            if free_flag_value is not None:
                bmob_argv.extend(["--free-flag-value", str(free_flag_value)])
            _run_cli_inproc(bmob_argv)

            if solv_mode == "bmob":
                cur_fpart = f"{bmob_pfx}_fpart.mtz"
                cur_solv_ccp4 = f"{bmob_pfx}_solvent.ccp4"
            else:
                div_argv = [
                    "fit-divot",
                    "--pdb", cur_pdb,
                    "--fmodel-mtz", cur_fmodel,
                    "--data-mtz", mtz_abs,
                    "--hkl", mtz_abs,
                    "--base-ccp4", f"{bmob_pfx}_solvent.ccp4",
                    "--arm", solv_mode,
                    "--k-solv-mode", "fixed_one",
                    "--workers", str(workers),
                    "--out", solv_pfx,
                ]
                if free_flag_value is not None:
                    div_argv.extend(["--free-flag-value", str(free_flag_value)])
                _run_cli_inproc(div_argv)
                cur_fpart = f"{solv_pfx}_fpart.mtz"
                cur_solv_ccp4 = f"{solv_pfx}_solvent.ccp4"

        # 2. Run Phenix coordinate/occupancy/ADP refinement at strict k_mask === fix_k_mask
        phx_base = os.path.basename(r_tag)
        phx_args = [
            cur_pdb,
            mtz_abs,
            f"refinement.main.number_of_macro_cycles={int(macro_cycles)}",
            f"refinement.input.bulk_solvent_map.file_name={cur_fpart}",
            "refinement.input.bulk_solvent_map.amplitudes_label=FPART",
            "refinement.input.bulk_solvent_map.phases_label=PHIPART",
            "output.export_final_f_model=True",
            f"output.prefix={phx_base}",
            "--overwrite",
        ]
        if strategy:
            phx_args.append(f"refinement.refine.strategy={strategy}")
        for x in resolved_extra:
            if not x.startswith("output.prefix=") and "number_of_macro_cycles" not in x:
                phx_args.append(x)

        phx_log = f"{r_tag}_phenix.log"
        invoke_phenix_k1_subprocess(
            pp,
            phx_args,
            fix_k_mask=fix_k_mask,
            low_res_k_iso_d_cut=low_res_k_iso_d_cut,
            disable_f_part1=disable_f_part1,
            suppress_adp_back_trace=suppress_adp_back_trace,
            cwd=out_dir,
            log_path=phx_log,
        )

        out_pdb = f"{r_tag}_001.pdb"
        out_mtz = f"{r_tag}_001.mtz"
        out_fmodel = f"{r_tag}_001_f_model.mtz"
        if not os.path.isfile(out_fmodel):
            raise RuntimeError(f"Expected {out_fmodel} after phenix_k1 run (check {phx_log}).")

        mean_solv_val = 0.14
        if cur_solv_ccp4 and os.path.isfile(cur_solv_ccp4):
            try:
                from .io import read_ccp4_map_checked
                s_arr, _, _, _ = read_ccp4_map_checked(cur_solv_ccp4)
                mean_solv_val = float(np.mean(s_arr))
            except Exception:
                pass
        metrics = inspect_fmodel_mtz_metrics(out_fmodel, free_flag_value=free_flag_value, mean_solv_eA3=mean_solv_val)
        if fix_k_mask is not None:
            tol = 1e-4
            if abs(metrics["k_mask_min"] - float(fix_k_mask)) > tol or abs(metrics["k_mask_max"] - float(fix_k_mask)) > tol:
                raise RuntimeError(
                    f"Unit-scale lock check failed in {out_fmodel}: K_MASK in "
                    f"[{metrics['k_mask_min']}, {metrics['k_mask_max']}] != {float(fix_k_mask)}"
                )

        metrics["round"] = r_idx
        metrics["solvent_mode"] = solv_mode
        metrics["fpart_mtz"] = cur_fpart
        metrics["solvent_ccp4"] = cur_solv_ccp4
        metrics["refined_pdb"] = out_pdb if os.path.isfile(out_pdb) else cur_pdb
        metrics["map_coeffs_mtz"] = out_mtz if os.path.isfile(out_mtz) else None
        metrics["phenix_log"] = phx_log
        round_records.append(metrics)

        if os.path.isfile(out_pdb):
            cur_pdb = out_pdb
        cur_fmodel = out_fmodel

    summary = {
        "input_pdb": pdb_abs,
        "data_mtz": mtz_abs,
        "solvent_mode": solv_mode,
        "fix_k_mask": fix_k_mask,
        "rounds": n_rounds,
        "macro_cycles_per_round": int(macro_cycles),
        "strategy": strategy,
        "elapsed_s": round(time.time() - t0, 2),
        "final": round_records[-1],
        "history": round_records,
    }
    summary_json = f"{out_abs}_refine_summary.json"
    with open(summary_json, "w", encoding="utf-8", newline="\n") as jf:
        json.dump(summary, jf, indent=2)
    summary["summary_json"] = summary_json
    return summary
