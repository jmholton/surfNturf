"""General-purpose L-BFGS-B trainer for fitting surfNturf hydration PMF+LP+TetOZ+Cage+Bintr weights to MD solvent maps."""
import math
import os
import sys
import time
import numpy as np
import gemmi
from scipy import fft as sp_fft
from scipy.optimize import minimize

from .accel import parse_omp_threads
from .field import (
    RHO_BULK, ASUGrid, DatasetBundle, WaterFieldSpec, load_ensemble, build_asu_features,
    forward_and_grad, smoothness_penalty_and_grad, param_bounds
)
from .io import (
    choose_sg_grid_shape, resolve_crystal_symmetry, read_ccp4_map_checked,
    check_crystal_compatibility, _sample_structure_for_target, save_spec_and_theta,
)


def _fourier_resample_3d(arr_3d: np.ndarray, new_shape) -> np.ndarray:
    """Periodic trigonometric (FFT) resampling of real 3D array `arr_3d` onto `new_shape`."""
    old_shape = arr_3d.shape
    new_shape = tuple(int(n) for n in new_shape)
    if old_shape == new_shape:
        return arr_3d.copy()
    F_old = np.fft.fftn(np.asarray(arr_3d, dtype=np.float64))
    F_new = np.zeros(new_shape, dtype=np.complex128)
    lims = [min(o, n) for o, n in zip(old_shape, new_shape)]
    h0, h1, h2 = [(L + 1) // 2 for L in lims]
    t0, t1, t2 = [L // 2 for L in lims]

    for s0_o, s0_n in ((slice(0, h0), slice(0, h0)), (slice(old_shape[0] - t0, old_shape[0]), slice(new_shape[0] - t0, new_shape[0]))):
        for s1_o, s1_n in ((slice(0, h1), slice(0, h1)), (slice(old_shape[1] - t1, old_shape[1]), slice(new_shape[1] - t1, new_shape[1]))):
            for s2_o, s2_n in ((slice(0, h2), slice(0, h2)), (slice(old_shape[2] - t2, old_shape[2]), slice(new_shape[2] - t2, new_shape[2]))):
                F_new[s0_n, s1_n, s2_n] = F_old[s0_o, s1_o, s2_o]

    scale = float(np.prod(new_shape)) / float(np.prod(old_shape))
    return np.real(np.fft.ifftn(F_new)) * scale


def load_ccp4_map_and_grid(map_path: str, step: int = 2):
    """Read a CCP4 solvent electron-density map (in `e/A^3`) and construct its symmetry-exact `ASUGrid`."""
    full_arr, cell, sg, _ = read_ccp4_map_checked(map_path)
    step = int(step)
    try:
        grid = ASUGrid(cell, sg, full_arr.shape, step=step)
        sub_arr = full_arr[::step, ::step, ::step][:grid.shape[0], :grid.shape[1], :grid.shape[2]]
        return grid, sub_arr
    except ValueError:
        approx_sp = max(
            cell.a / max(full_arr.shape[0] / max(step, 1), 1.0),
            cell.b / max(full_arr.shape[1] / max(step, 1), 1.0),
            cell.c / max(full_arr.shape[2] / max(step, 1), 1.0),
        )
        safe_shape = choose_sg_grid_shape(cell, sg, grid_spacing=approx_sp)
        print(
            f"surfnturf: {map_path} shape {full_arr.shape} with step={step} is incompatible with {sg.hm}; "
            f"Fourier-resampling onto symmetry-exact grid {safe_shape}",
            file=sys.stderr,
        )
        res_arr = _fourier_resample_3d(full_arr, safe_shape)
        grid = ASUGrid(cell, sg, safe_shape, step=1)
        return grid, res_arr


def _make_voxel_plus_f000_loss(ds: DatasetBundle, loss_mode: str, lam_f000: float,
                               target_mean_eA3=None, lam_hp: float = 0.0, sigma_hp: float = 1.15):
    """Build exact analytical `(loss, dL_dghat)` combining voxel L2/KL, unit-cell F000, and zero-DC high-pass contrast."""
    grid = ds.grid
    w_asu = ds.weights_asu
    inv_w = 1.0 / ds.w_sum
    target = ds.g_asu
    w_cell = grid.orbit_mult.astype(np.float64) / float(grid.nvox)
    g_mean_targ = (float(target_mean_eA3) / RHO_BULK) if target_mean_eA3 is not None else float(np.dot(w_cell, target))
    lam_f = float(lam_f000)
    lam_h = float(lam_hp)
    w_fft = parse_omp_threads(default=4, cap=8)

    if lam_h > 0.0:
        B_hp = 8.0 * (math.pi ** 2) * (float(sigma_hp) ** 2)
        W_hp = 1.0 - np.exp(-B_hp * grid.stol2)
        W_hp[0, 0, 0] = 0.0
        W_hp2 = W_hp * W_hp
    else:
        W_hp = W_hp2 = None

    def _loss_and_grad(g_hat: np.ndarray):
        if loss_mode == "kl":
            eps = 1e-4
            rad = np.hypot(g_hat, eps)
            g_tilde = 0.5 * (g_hat + rad)
            dg_tilde = 0.5 * (1.0 + g_hat / rad)
            t_pos = np.maximum(target, 0.0)
            ref = np.where(t_pos > eps, t_pos * np.log(np.maximum(t_pos, eps)) - t_pos, 0.0)
            loss_vec = (g_tilde - t_pos * np.log(g_tilde)) + ref
            loss = float(np.sum(w_asu * loss_vec) * inv_w)
            dL = w_asu * inv_w * (1.0 - t_pos / g_tilde) * dg_tilde
        else:
            diff = g_hat - target
            loss = float(0.5 * np.sum(w_asu * (diff ** 2)) * inv_w)
            dL = w_asu * inv_w * diff

        if lam_f > 0.0:
            dm = float(np.dot(w_cell, g_hat)) - g_mean_targ
            loss += 0.5 * lam_f * (dm * dm)
            dL = dL + (lam_f * dm) * w_cell

        if lam_h > 0.0:
            F_d = sp_fft.rfftn(grid.asu_to_full_3d(g_hat - target), axes=(0, 1, 2), workers=w_fft)
            r_hp_3d = sp_fft.irfftn(W_hp * F_d, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
            loss += 0.5 * lam_h * float(np.mean(r_hp_3d * r_hp_3d))
            grad_hp_3d = sp_fft.irfftn(W_hp2 * F_d, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
            dL = dL + (lam_h / float(grid.nvox)) * grid.full_3d_to_asu_grad(grad_hp_3d)

        return loss, dL

    return _loss_and_grad


def fit_surfnturf_model(datasets_spec, loss_mode: str = "l2", n_types: int = 10,
                        use_lp: bool = True, use_tet_oz: bool = True, n_oz_steps: int = None,
                        use_epol: bool = False, use_pauli_cap: bool = True, zero_bulk_offset: bool = True,
                        use_cage: bool = False, use_cond_oz: bool = False, oz_phys_bounds: bool = False,
                        use_bintr: bool = False, use_langmuir: bool = True, use_oz: bool = True,
                        use_hpol: bool = True, use_blur: bool = True, fit_box_scale: bool = False,
                        lam_f000: float = 0.25, lam_hp: float = 0.0, sigma_hp: float = 1.15,
                        target_mean_eA3: float = None,
                        step: int = 2, nconf: int = 32, lam_pmf: float = 2e-3, lam_hpol: float = 2e-3,
                        lam_oz: float = 1e-4, lam_extra: float = 2e-4, maxiter: int = 220,
                        init_theta=None, out_npz: str = None):
    """Fit a surfNturf `WaterFieldSpec` jointly across one or more `(name, map_path, model_path, B_map)` datasets.

    Defaults (`fit_box_scale=False, zero_bulk_offset=True, lam_f000=0.25, lam_hp=0.0, sigma_hp=1.15`) train at strict
    unit chemical scale (`k_solv == 1.000` in e/A^3), enforcing unit-cell `F000_solv` conservation and empty-bulk
    asymptote `g_O(inf) == 1.000`. Optional `use_cage`, `use_cond_oz`, `oz_phys_bounds`, `use_bintr`, and `lam_hp > 0`
    (`sigma_hp = 1.15 A` -> `B_hp = 104.4 A^2`) add 3D groove-caging, intrinsic site mobility `B_intr(x)`, and zero-DC
    high-pass Fourier contrast weighting.
    """
    t0 = time.time()
    two_type = (int(n_types) == 2)
    use_lp_eff = bool(use_lp) and (not two_type)
    eff_n_types = 2 if two_type else (13 if use_lp_eff else 10)
    use_tet_eff = bool(use_tet_oz) and bool(use_oz)
    eff_oz_steps = (4 if use_tet_eff else 1) if n_oz_steps is None else int(n_oz_steps)
    use_epol_eff = bool(use_epol) and (not two_type)
    use_cage_eff = bool(use_cage) and (not two_type)
    use_cond_oz_eff = bool(use_cond_oz) and bool(use_oz)
    oz_phys_eff = bool(oz_phys_bounds)
    use_bintr_eff = bool(use_bintr) and bool(use_blur) and (not two_type)

    bundles = []
    for name, map_path, model_path, b_val in datasets_spec:
        grid, rho_sub = load_ccp4_map_and_grid(map_path, step=step)
        st_mdl = _sample_structure_for_target(model_path)
        if st_mdl.cell.is_crystal():
            mdl_cell, mdl_sg = resolve_crystal_symmetry(st_mdl.cell, st_mdl.spacegroup_hm, source_desc=str(model_path))
            check_crystal_compatibility(grid.cell, grid.sg, str(map_path), mdl_cell, mdl_sg, str(model_path))
        if use_epol_eff:
            members, wts, charges = load_ensemble(
                model_path, nconf=nconf, two_type_heavy_only=two_type, return_weights=True,
                use_lp=use_lp_eff, return_charges=True
            )
        else:
            members, wts = load_ensemble(
                model_path, nconf=nconf, two_type_heavy_only=two_type, return_weights=True,
                use_lp=use_lp_eff
            )
            charges = None

        feat_res = build_asu_features(
            grid, members, n_types=eff_n_types, include_hpol=bool(use_hpol),
            include_tet_oz=use_tet_eff, include_epol=use_epol_eff,
            charges=charges, member_weights=wts, return_extra=True,
            include_cage=use_cage_eff, include_bintr=use_bintr_eff,
        )
        Phi_O, Phi_H, steric_H, extra = feat_res
        bundles.append(DatasetBundle(
            name=name, grid=grid, rho_full=rho_sub, B_map=float(b_val),
            Phi_O=Phi_O, Phi_H=Phi_H, steric_H=steric_H, member_weights=wts,
            F_hbsol=extra['F_hbsol'], E_feats=extra['E_feats'],
            Cage_feats=extra['Cage_feats'], T_pin_asu=extra['T_pin_asu'], P_near_asu=extra['P_near_asu'],
        ))

    spec = WaterFieldSpec(
        n_types=eff_n_types, use_langmuir=bool(use_langmuir), use_oz=bool(use_oz),
        use_hpol=bool(use_hpol), use_blur=bool(use_blur), fit_box_scale=bool(fit_box_scale),
        n_datasets=len(bundles), use_lp=use_lp_eff, use_tet_oz=use_tet_eff,
        n_oz_steps=eff_oz_steps, use_epol=use_epol_eff,
        use_pauli_cap=bool(use_pauli_cap), zero_bulk_offset=bool(zero_bulk_offset),
        use_cage=use_cage_eff, use_cond_oz=use_cond_oz_eff,
        oz_phys_bounds=oz_phys_eff, use_bintr=use_bintr_eff,
    )
    theta0 = spec.init_params()
    if init_theta is not None:
        it = np.asarray(init_theta, dtype=np.float64)
        n_cp = min(len(theta0), len(it))
        theta0[:n_cp] = it[:n_cp]
    bounds = param_bounds(spec)
    theta0 = np.clip(theta0, [b[0] for b in bounds], [b[1] for b in bounds])
    inv_nd = 1.0 / max(len(bundles), 1)
    ext_losses = [
        _make_voxel_plus_f000_loss(
            ds, loss_mode, lam_f000, target_mean_eA3=target_mean_eA3, lam_hp=lam_hp, sigma_hp=sigma_hp
        )
        if (float(lam_f000) > 0.0 or float(lam_hp) > 0.0 or target_mean_eA3 is not None) else None
        for ds in bundles
    ]

    def obj_and_grad(th):
        tot_loss, tot_grad = smoothness_penalty_and_grad(
            spec, th, lam_pmf=lam_pmf, lam_hpol=lam_hpol, lam_oz=lam_oz, lam_extra=lam_extra
        )
        for idx, ds in enumerate(bundles):
            l_i, g_i, _, _ = forward_and_grad(
                spec, ds, th, ds_index=idx, loss_mode=loss_mode, compute_grad=True,
                ext_dL_dghat=ext_losses[idx],
            )
            tot_loss += inv_nd * l_i
            tot_grad += inv_nd * g_i
        return tot_loss, tot_grad

    res = minimize(
        obj_and_grad, theta0, method="L-BFGS-B", jac=True, bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-8}
    )

    spec_export = WaterFieldSpec(
        n_types=eff_n_types, use_langmuir=bool(use_langmuir), use_oz=bool(use_oz),
        use_hpol=bool(use_hpol), use_blur=bool(use_blur), fit_box_scale=False, n_datasets=1,
        use_lp=use_lp_eff, use_tet_oz=use_tet_eff, n_oz_steps=eff_oz_steps,
        use_epol=use_epol_eff, use_pauli_cap=bool(use_pauli_cap), zero_bulk_offset=bool(zero_bulk_offset),
        use_cage=use_cage_eff, use_cond_oz=use_cond_oz_eff,
        oz_phys_bounds=oz_phys_eff, use_bintr=use_bintr_eff,
    )
    theta_export = res.x[:spec_export.n_params].copy()

    # Measure unit-cell F000 / mean density balance across training datasets at exported k == 1.000
    f000_diag = {}
    for ds in bundles:
        gh_exp, _ = forward_and_grad(spec_export, ds, theta_export, ds_index=0, compute_grad=False)
        w_cell = ds.grid.orbit_mult.astype(np.float64) / float(ds.grid.nvox)
        pred_mean = float(np.dot(w_cell, gh_exp) * RHO_BULK)
        targ_mean = float(np.dot(w_cell, ds.g_asu) * RHO_BULK)
        f000_diag[ds.name] = {
            "pred_mean_eA3": round(pred_mean, 5),
            "targ_mean_eA3": round(targ_mean, 5),
            "ratio": round(pred_mean / max(targ_mean, 1e-8), 4),
        }

    written_npz = None
    if out_npz is not None:
        written_npz = save_spec_and_theta(
            out_npz, spec_export, theta_export,
            extra_meta={
                "loss_mode": loss_mode,
                "fit_box_scale": int(bool(fit_box_scale)),
                "lam_f000": float(lam_f000),
                "lam_hp": float(lam_hp),
                "sigma_hp": float(sigma_hp),
            },
        )

    return {
        "spec": spec_export,
        "theta": theta_export,
        "theta_full": res.x,
        "loss": float(res.fun),
        "nit": int(res.nit),
        "success": bool(res.success),
        "dt_s": round(time.time() - t0, 2),
        "f000_diag": f000_diag,
        "out_npz": written_npz,
    }
