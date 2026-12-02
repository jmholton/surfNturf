#!/usr/bin/env python3
"""Reproducible kernel & end-to-end CLI benchmark + parity suite for surfNturf (`python`, `omp`, `cuda`).

Records git commit SHA, hostname, CPU/GPU metadata, `OMP_NUM_THREADS`, exact input file paths & MD5 checksums,
kernel timings + floating-point parity against the portable Python reference, and unscaled `k_mask=1` `R_free`.

Single-host run:
  OMP_NUM_THREADS=8 python benchmarks/run_accel_benchmarks.py \\
      --target /scratch/jamesh/surfnturf_protonation_2026-11-28/arms/members_A0_stock \\
      --fmodel-mtz /scratch/jamesh/surfnturf_v030_review_2026-11-26/xray_1aho_v2_l2/phx_dry_flat_float/dry_flat_001_f_model.mtz \\
      --data-mtz /petabyte/home/jamesh/projects/phenix_user_solvent/example/refme.mtz \\
      --out benchmarks/accel_host_run.json

Combine multi-host runs into a single summary JSON:
  python benchmarks/run_accel_benchmarks.py --merge accel_voltron.json accel_octamus1.json \\
      --out benchmarks/accel_benchmarks_1aho.json
"""
import argparse
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _md5_path(path: str) -> str:
    if os.path.isdir(path):
        h = hashlib.md5()
        for fn in sorted(os.listdir(path)):
            fp = os.path.join(path, fn)
            if os.path.isfile(fp):
                h.update(fn.encode("utf-8"))
                with open(fp, "rb") as f:
                    h.update(f.read())
        return h.hexdigest()
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", REPO_ROOT, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5, check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.decode("utf-8").strip()
            if sha:
                return sha
    except Exception:
        pass
    return os.environ.get("SURFNTURF_GIT_COMMIT", "unknown")


def run_benchmark(
    target_path: str,
    fmodel_mtz: str = None,
    data_mtz: str = None,
    grid_spacing: float = 0.45,
    nconf: int = 32,
):
    import numpy as np
    import gemmi
    from surfnturf.accel import available_backends, backend_info, parse_omp_threads, use_backend
    from surfnturf.bmob import (
        MultiBRenderer,
        SlimDatasetBundle,
        fast_build_asu_and_mobility,
        load_ensemble_with_bfac,
        load_reciprocal_target_from_fmodel_mtz,
    )
    from surfnturf.cli import main as cli_main
    from surfnturf.data import get_pretrained_weights_path
    from surfnturf.field import (
        ASUGrid,
        compute_pmf_density_with_pullback,
        forward_direct,
        solv_to_fpart,
    )
    from surfnturf.io import (
        choose_sg_grid_shape,
        load_saved_spec_and_theta,
        predict_maps_for_target,
        read_ccp4_map_checked,
        resolve_crystal_symmetry,
    )

    spec, theta = load_saved_spec_and_theta(get_pretrained_weights_path("l2"))
    if os.path.isdir(target_path):
        pdbs = sorted(f for f in os.listdir(target_path) if f.endswith(".pdb"))
        st0 = gemmi.read_structure(os.path.join(target_path, pdbs[0]))
    else:
        st0 = gemmi.read_structure(target_path)
    cell, sg = resolve_crystal_symmetry(st0.cell, st0.spacegroup_hm, source_desc=target_path)
    shape = choose_sg_grid_shape(cell, sg, grid_spacing)
    grid = ASUGrid(cell, sg, shape, step=1)
    members, bisos, wts = load_ensemble_with_bfac(target_path, nconf=nconf, use_lp=spec.use_lp)

    rec_target = None
    if fmodel_mtz and os.path.isfile(fmodel_mtz):
        dm_arg = data_mtz if (data_mtz and os.path.isfile(data_mtz)) else None
        rec_target, _, _ = load_reciprocal_target_from_fmodel_mtz(fmodel_mtz, data_mtz_path=dm_arg)

    bks = list(available_backends())
    for bk in bks:
        with use_backend(bk):
            _ = backend_info()

    meta = {
        "git_commit": _git_commit(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS", ""),
        "parsed_omp_threads": parse_omp_threads(default=4, cap=32),
        "backend_info": backend_info(),
        "inputs": {
            "target": os.path.abspath(target_path),
            "target_md5": _md5_path(target_path),
            "fmodel_mtz": os.path.abspath(fmodel_mtz) if fmodel_mtz else None,
            "fmodel_md5": _md5_path(fmodel_mtz) if (fmodel_mtz and os.path.isfile(fmodel_mtz)) else None,
            "data_mtz": os.path.abspath(data_mtz) if data_mtz else None,
            "data_md5": _md5_path(data_mtz) if (data_mtz and os.path.isfile(data_mtz)) else None,
            "M": len(members),
            "grid_shape": list(shape),
            "nvox": int(grid.nvox),
            "n_asu": int(grid.n_asu),
            "n_hkl": int(len(rec_target.hkl)) if rec_target is not None else None,
        },
    }

    kernels = {}
    ref_tensors = {}
    for bk in bks:
        with use_backend(bk):
            t0 = time.perf_counter()
            po, ph, sh, mf, ex = fast_build_asu_and_mobility(
                grid, members, bisos, n_types=spec.n_types, include_hpol=spec.use_hpol,
                include_tet_oz=spec.use_tet_oz, member_weights=wts, return_extra=True,
            )
            dt_build = time.perf_counter() - t0

            t0 = time.perf_counter()
            gh_dir, gO_dir = forward_direct(spec, grid, members, wts, theta, B_map=5.0)
            dt_dir = time.perf_counter() - t0

            ds = SlimDatasetBundle("bench", grid, 5.0, po, ph, sh, member_weights=wts, F_hbsol=ex["F_hbsol"])
            t0 = time.perf_counter()
            gO_m, gH_m, sk, pb = compute_pmf_density_with_pullback(spec, ds, theta, need_grad=True)
            grad_th = pb(
                np.ones_like(gO_m) * 1e-4,
                (np.ones_like(gH_m) * 1e-4) if gH_m is not None else None,
            )
            dt_fg = time.perf_counter() - t0

            renderer = MultiBRenderer(grid)
            z_in = np.log(np.clip(mf.B_prot, 2.0, 200.0))
            t0 = time.perf_counter()
            gh_mb, _, pb_mb = renderer.render_and_pullback(gO_m, gH_m, wts, z_in, scale_k=sk, compute_grad=True)
            _, _, dz_mb, _ = pb_mb(np.ones(grid.n_asu, dtype=np.float64) * 1e-4)
            dt_mb = time.perf_counter() - t0

            rec = {
                "fast_build_asu_and_mobility_s": round(dt_build, 4),
                "forward_direct_M32_s": round(dt_dir, 4),
                "forward_and_grad_M32_s": round(dt_fg, 4),
                "multib_render_and_pullback_M32_s": round(dt_mb, 4),
            }
            if bk == "python":
                ref_tensors = {
                    "po": po, "b_prot": mf.B_prot, "gh_dir": gh_dir, "grad_th": grad_th,
                    "gh_mb": gh_mb, "dz_mb": dz_mb,
                }
            elif ref_tensors:
                rec["max_diff_Phi_O"] = float(np.max(np.abs(po - ref_tensors["po"])))
                rec["max_diff_B_prot"] = float(np.max(np.abs(mf.B_prot - ref_tensors["b_prot"])))
                rec["max_diff_gh_direct"] = float(np.max(np.abs(gh_dir - ref_tensors["gh_dir"])))
                rec["max_diff_grad_theta_rel"] = float(
                    np.max(np.abs(grad_th - ref_tensors["grad_th"]))
                    / max(float(np.max(np.abs(ref_tensors["grad_th"]))), 1e-12)
                )
                rec["max_diff_multib_gh"] = float(np.max(np.abs(gh_mb - ref_tensors["gh_mb"])))
                rec["max_diff_multib_dz"] = float(np.max(np.abs(dz_mb - ref_tensors["dz_mb"])))
            kernels[bk] = rec

    workflows = {}
    ref_maps = {}
    for bk in bks:
        with use_backend(bk):
            t0 = time.perf_counter()
            c_out, _, _, _, _, _, solv_3d = predict_maps_for_target(
                target_path, weights="l2", B_map=5.0, grid_spacing=grid_spacing, exact_shape=shape, nconf=nconf
            )
            dt_pred = time.perf_counter() - t0

            t0 = time.perf_counter()
            _, _, _, _, _, _, solv_cond = predict_maps_for_target(
                target_path, weights="l2", bmob_preset="dry_a4", condense="on",
                grid_spacing=grid_spacing, exact_shape=shape, nconf=nconf,
            )
            dt_cond = time.perf_counter() - t0

            wrec = {
                "predict_s": round(dt_pred, 4),
                "predict_condense_s": round(dt_cond, 4),
            }

            solv_bmob = None
            if rec_target is not None:
                fp_pred = solv_to_fpart(solv_3d, c_out.volume, rec_target.hkl)
                fp_cond = solv_to_fpart(solv_cond, c_out.volume, rec_target.hkl)
                wrec["predict_r_free_k1"] = round(float(rec_target.eval_unscaled_k1(fp_pred)["r_free_k1_kiso"]), 5)
                wrec["predict_condense_r_free_k1"] = round(float(rec_target.eval_unscaled_k1(fp_cond)["r_free_k1_kiso"]), 5)

                with tempfile.TemporaryDirectory() as td:
                    bm_pref = os.path.join(td, "bmob")
                    bm_argv = [
                        "fit-bmob", "--pdb", target_path, "--fmodel-mtz", fmodel_mtz, "--out", bm_pref,
                        "--grid", str(grid_spacing), "--nconf", str(nconf),
                    ]
                    if data_mtz and os.path.isfile(data_mtz):
                        bm_argv.extend(["--data-mtz", data_mtz])
                    t0 = time.perf_counter()
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        cli_main(bm_argv)
                    dt_bmob = time.perf_counter() - t0
                    solv_bmob, _, _, _ = read_ccp4_map_checked(f"{bm_pref}_solvent.ccp4")
                    fp_bmob = solv_to_fpart(solv_bmob, c_out.volume, rec_target.hkl)
                    wrec["fit_bmob_s"] = round(dt_bmob, 4)
                    wrec["fit_bmob_r_free_k1"] = round(float(rec_target.eval_unscaled_k1(fp_bmob)["r_free_k1_kiso"]), 5)

            if bk == "python":
                ref_maps = {"pred": solv_3d, "cond": solv_cond, "bmob": solv_bmob}
            elif ref_maps:
                wrec["predict_max_map_diff_vs_python_eA3"] = float(np.max(np.abs(solv_3d - ref_maps["pred"])))
                wrec["predict_condense_max_map_diff_vs_python_eA3"] = float(np.max(np.abs(solv_cond - ref_maps["cond"])))
                if solv_bmob is not None and ref_maps.get("bmob") is not None:
                    wrec["fit_bmob_max_map_diff_vs_python_eA3"] = float(np.max(np.abs(solv_bmob - ref_maps["bmob"])))

            workflows[bk] = wrec

    return {"metadata": meta, "kernels": kernels, "workflows": workflows}


def merge_runs(paths):
    hosts = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        h = d.get("metadata", {}).get("hostname", os.path.basename(p)).split(".")[0]
        hosts[h] = d
    return {
        "generated_by": "benchmarks/run_accel_benchmarks.py --merge",
        "hosts": hosts,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default=None, help="Input PDB or conformer directory.")
    p.add_argument("--fmodel-mtz", default=None, help="Optional *_f_model.mtz for R_free scoring & fit-bmob.")
    p.add_argument("--data-mtz", default=None, help="Optional diffraction MTZ with FreeR_flag.")
    p.add_argument("--grid", type=float, default=0.45, help="Grid spacing in A (default: 0.45).")
    p.add_argument("--nconf", type=int, default=32, help="Conformer count (default: 32).")
    p.add_argument("--merge", nargs="+", default=None, help="Merge multiple single-host JSON outputs into one summary JSON.")
    p.add_argument("--out", required=True, help="Output JSON path.")
    args = p.parse_args()

    if args.merge:
        res = merge_runs(args.merge)
    else:
        if not args.target:
            p.error("--target is required unless --merge is specified.")
        res = run_benchmark(
            args.target,
            fmodel_mtz=args.fmodel_mtz,
            data_mtz=args.data_mtz,
            grid_spacing=args.grid,
            nconf=args.nconf,
        )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
