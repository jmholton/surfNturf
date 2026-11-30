# -*- coding: utf-8 -*-
"""Unit-scale (`k_mask === 1.000`) bulk-solvent refinement driver for `phenix.refine`.

Why this module exists (`PHYSICAL_PRINCIPLES.md` §12, `VACUUM_OFFSET_ANALYSIS.md` §4.1):
  - Standard `phenix.refine` (`mode=fast`, `mmtbx.bulk_solvent.scaler`) refits `k_mask(s)` independently in every
    resolution bin (`F_model = k_iso(s) * k_aniso(h) * [F_calc + k_mask(s) * F_mask]`). When supplied an absolute-scale
    `e/A^3` solvent map (`MD2019` or `surfNturf`), per-bin `k_mask(s) != 1` rescales solvent relative to protein —
    cutting accurate ordered sites (`HOH 108`) when `k_mask < 1` at high angle, rotating model phases `Delta phi(h)`,
    and introducing a `(1 - g(0)) <rho_solv>` differential protein-core vacuum pedestal whenever low-angle `k_mask != 1`.
  - Stock Phenix `mode=slow fix_k_sol=1.0 fix_b_sol=0.0` holds `K_MASK = 1.000` only by disabling Phenix's per-bin
    `k_isotropic(s)` envelope, costing `~0.3%-1.1%` in `R_free` from overall protein/Wilson shell scaling alone.

`surfnturf.phenix_k1` resolves this in memory (Python 2.7 & Python 3 compatible across `phenix-1.21rc1` / `1.21` and `2.x`):
  - Applies `fix_k_mask` **only** when a user bulk-solvent MTZ (`bulk_solvent_map.file_name`) is supplied — never
    locking Phenix's internal flat `0/1` mask (`P1` guard).
  - Holds `K_MASK(h) === fix_k_mask` (`1.000000`) across every reflection while keeping `mode=fast` `k_isotropic_exp(s)`,
    per-bin `_k_isotropic_as_scale_k1`, and `k_anisotropic(h)` active on `F_calc(h) + fix_k_mask * F_mask(h)` (work-only).
  - Optionally ties low-resolution `k_isotropic` bins (`d > low_res_k_iso_d_cut`, default `6.0 A`, `0` to disable) to
    the smooth continuous `k_isotropic_exp(s)` curve anchored at `d <= 6.0 A`, preventing Babinet-collinear or
    beamstop-clipped innermost bins from acting as a compensating low-angle protein-scale sink.
  - Exposes explicit PHIL/CLI switches for `disable_f_part1` (default `True` when `fix_k_mask` is set) and
    `suppress_adp_back_trace` (default `True` when `fix_k_mask` is set), leaving stock Phenix behavior untouched
    whenever `fix_k_mask` is `None`.
"""
from __future__ import division, print_function

import os
import sys

# When invoked directly as `phenix.python .../surfnturf/phenix_k1.py`, remove `.../surfnturf` from sys.path
# so sibling `surfnturf/io.py` never shadows Python's standard-library `io` module.
if __name__ == "__main__":
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _pkg_dir]

_HOOKS_INSTALLED = False


def _tag_mask_array(fm, fix_k_mask, low_res_d_cut=0.0):
    if fm is not None:
        if fix_k_mask is not None:
            fm._surfnturf_fix_k_mask = float(fix_k_mask)
            fm._surfnturf_low_res_d_cut = float(low_res_d_cut)
        else:
            fm._surfnturf_fix_k_mask = None
            fm._surfnturf_low_res_d_cut = 0.0
    return fm


def install_phenix_k1_hooks():
    """Idempotently install user-solvent + fixed-`k_mask` + per-bin-`k_iso` hooks into `mmtbx` and `phenix`."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    import iotbx.phil
    from scitbx.array_family import flex
    from mmtbx import bulk_solvent
    import mmtbx.f_model.f_model as f_model_mod
    import mmtbx.bulk_solvent.f_model_all_scales as fmas_mod
    import mmtbx.bulk_solvent.scaler as scaler_mod

    # ------------------------------------------------------------------
    # 1. mmtbx.f_model.manager: preserve _user_f_masks & _user_fix_k_mask
    # ------------------------------------------------------------------
    Manager = f_model_mod.manager
    orig_init = Manager.__init__
    orig_select = Manager.select
    orig_update_xrs = Manager.update_xray_structure
    orig_update_all_scales = Manager.update_all_scales
    orig_update_f_part1 = getattr(Manager, "update_f_part1", None)
    orig_update_f_part1_all = getattr(Manager, "update_f_part1_all", None)
    has_native_user_masks = hasattr(Manager, "set_user_f_masks")

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not hasattr(self, "_user_f_masks"):
            self._user_f_masks = None
        if not hasattr(self, "_user_fix_k_mask"):
            self._user_fix_k_mask = None
        if not hasattr(self, "_user_low_res_d_cut"):
            self._user_low_res_d_cut = 0.0
        if not hasattr(self, "_user_suppress_bt"):
            self._user_suppress_bt = True
        if not hasattr(self, "_user_disable_f_part1"):
            self._user_disable_f_part1 = True

    def _set_user_f_masks(self, f_masks, fix_k_mask=None, low_res_d_cut=0.0,
                          suppress_adp_back_trace=True, disable_f_part1=True):
        if fix_k_mask is not None:
            self._user_fix_k_mask = float(fix_k_mask)
            self._user_low_res_d_cut = float(low_res_d_cut)
            self._user_suppress_bt = bool(suppress_adp_back_trace)
            self._user_disable_f_part1 = bool(disable_f_part1)
        km = getattr(self, "_user_fix_k_mask", None)
        dcut = float(getattr(self, "_user_low_res_d_cut", 0.0))
        self._user_f_masks = [_tag_mask_array(fm, km, dcut) for fm in f_masks] if f_masks is not None else None

    def _set_fix_k_mask(self, fix_k_mask, low_res_d_cut=0.0):
        self._user_fix_k_mask = None if fix_k_mask is None else float(fix_k_mask)
        self._user_low_res_d_cut = float(low_res_d_cut)
        if getattr(self, "_user_f_masks", None) is not None:
            self._user_f_masks = [
                _tag_mask_array(fm, self._user_fix_k_mask, self._user_low_res_d_cut) for fm in self._user_f_masks
            ]

    def _patched_select(self, selection=None, in_place=False, deep_copy_xray_structure=True, *args, **kwargs):
        if selection is None:
            selection = flex.bool(self.f_obs().data().size(), True)
        km = getattr(self, "_user_fix_k_mask", None)
        dcut = float(getattr(self, "_user_low_res_d_cut", 0.0))
        sbt = bool(getattr(self, "_user_suppress_bt", True))
        dfp1 = bool(getattr(self, "_user_disable_f_part1", True))
        um = getattr(self, "_user_f_masks", None)
        sel_um = [_tag_mask_array(fm.select(selection=selection), km, dcut) for fm in um] if um is not None else None

        # Native call (with _patched_init already defining all _user_* keys on result so in_place=True never fails)
        result = orig_select(
            self,
            selection=selection,
            in_place=in_place,
            deep_copy_xray_structure=deep_copy_xray_structure,
            *args,
            **kwargs
        )
        for obj in ((self, result) if in_place else (result,)):
            obj._user_fix_k_mask = km
            obj._user_low_res_d_cut = dcut
            obj._user_suppress_bt = sbt
            obj._user_disable_f_part1 = dfp1
            if sel_um is not None:
                obj._user_f_masks = sel_um
            elif km is not None and obj.arrays is not None and getattr(obj.arrays, "core", None) is not None:
                for fm in obj.f_masks():
                    _tag_mask_array(fm, km, dcut)
        return result

    def _patched_update_xrs(self, xray_structure=None, update_f_calc=False, update_f_mask=False,
                            force_update_f_mask=False, *args, **kwargs):
        km = getattr(self, "_user_fix_k_mask", None)
        dcut = float(getattr(self, "_user_low_res_d_cut", 0.0))
        if getattr(self, "_user_f_masks", None) is not None and km is not None:
            for fm in self._user_f_masks:
                _tag_mask_array(fm, km, dcut)
        if has_native_user_masks or getattr(self, "_user_f_masks", None) is None or not update_f_mask:
            res = orig_update_xrs(
                self,
                xray_structure=xray_structure,
                update_f_calc=update_f_calc,
                update_f_mask=update_f_mask,
                force_update_f_mask=force_update_f_mask,
                *args,
                **kwargs
            )
        else:
            orig_update_xrs(
                self,
                xray_structure=xray_structure,
                update_f_calc=update_f_calc,
                update_f_mask=False,
                force_update_f_mask=False,
                *args,
                **kwargs
            )
            res = self.update_core(f_mask=self._user_f_masks)
        if km is not None and self.arrays is not None and getattr(self.arrays, "core", None) is not None:
            for fm in self.f_masks():
                _tag_mask_array(fm, km, dcut)
        return res

    def _patched_update_all_scales(self, *args, **kwargs):
        saved_km = getattr(self, "_user_fix_k_mask", None)
        saved_dcut = float(getattr(self, "_user_low_res_d_cut", 0.0))
        saved_sbt = bool(getattr(self, "_user_suppress_bt", True))
        saved_dfp1 = bool(getattr(self, "_user_disable_f_part1", True))
        saved_um = getattr(self, "_user_f_masks", None)
        if saved_km is not None:
            if saved_sbt:
                kwargs["apply_back_trace"] = False
            if saved_dfp1 and "update_f_part1" in kwargs:
                kwargs["update_f_part1"] = False
        res = orig_update_all_scales(self, *args, **kwargs)
        if saved_km is not None and getattr(self, "_user_fix_k_mask", None) is None:
            self._user_fix_k_mask = saved_km
            self._user_low_res_d_cut = saved_dcut
            self._user_suppress_bt = saved_sbt
            self._user_disable_f_part1 = saved_dfp1
            if saved_um is not None:
                f_obs_cur = self.f_obs()
                from cctbx import miller as cctbx_miller
                realigned = []
                for fm_old in saved_um:
                    if fm_old.indices().size() == f_obs_cur.indices().size() and fm_old.indices().all_eq(f_obs_cur.indices()):
                        realigned.append(_tag_mask_array(fm_old, saved_km, saved_dcut))
                    else:
                        zd = flex.complex_double(f_obs_cur.indices().size(), 0 + 0j)
                        mt = cctbx_miller.match_indices(f_obs_cur.indices(), fm_old.indices())
                        for i_fo, i_u in mt.pairs():
                            zd[i_fo] = fm_old.data()[i_u]
                        realigned.append(_tag_mask_array(f_obs_cur.array(data=zd), saved_km, saved_dcut))
                self._user_f_masks = realigned
        return res

    Manager.__init__ = _patched_init
    Manager.set_user_f_masks = _set_user_f_masks
    Manager.set_fix_k_mask = _set_fix_k_mask
    Manager.select = _patched_select
    Manager.update_xray_structure = _patched_update_xrs
    Manager.update_all_scales = _patched_update_all_scales
    if orig_update_f_part1 is not None:
        def _patched_update_f_part1(self, *args, **kwargs):
            if getattr(self, "_user_fix_k_mask", None) is not None and getattr(self, "_user_disable_f_part1", True):
                return None
            return orig_update_f_part1(self, *args, **kwargs)
        Manager.update_f_part1 = _patched_update_f_part1
    if orig_update_f_part1_all is not None:
        def _patched_update_f_part1_all(self, *args, **kwargs):
            if getattr(self, "_user_fix_k_mask", None) is not None and getattr(self, "_user_disable_f_part1", True):
                return None
            return orig_update_f_part1_all(self, *args, **kwargs)
        Manager.update_f_part1_all = _patched_update_f_part1_all

    # ------------------------------------------------------------------
    # 2. mmtbx.bulk_solvent.f_model_all_scales: honor suppress_adp_back_trace
    # ------------------------------------------------------------------
    FMASRun = fmas_mod.run
    orig_uss2 = FMASRun.update_solvent_and_scale_2

    def _patched_uss2(self, fast, params, apply_back_trace, refine_hd_scattering, log):
        km = getattr(self, "_user_fix_k_mask", None)
        dcut = float(getattr(self, "_user_low_res_d_cut", 0.0))
        if km is not None:
            if getattr(self, "_user_suppress_bt", True):
                apply_back_trace = False
            for fm in self.f_masks():
                _tag_mask_array(fm, km, dcut)
        return orig_uss2(
            self,
            fast=fast,
            params=params,
            apply_back_trace=apply_back_trace,
            refine_hd_scattering=refine_hd_scattering,
            log=log,
        )

    FMASRun.update_solvent_and_scale_2 = _patched_uss2

    # ------------------------------------------------------------------
    # 3. mmtbx.bulk_solvent.scaler.run: hold k_mask === fix_k_mask while
    #    fitting k_isotropic_exp(s), per-bin k_isotropic(s) (with optional
    #    d > low_res_d_cut Babinet sink tie), & k_anisotropic(h)
    # ------------------------------------------------------------------
    ScalerRun = scaler_mod.run
    orig_scaler_init = ScalerRun.__init__
    orig_set_k_iso_exp = ScalerRun.set_k_isotropic_exp
    orig_kmask_grid = ScalerRun.k_mask_grid_search
    orig_bss_scaling = ScalerRun.bulk_solvent_scaling

    def _safe_k_iso_per_bin(scaler_self, km_fixed):
        import mmtbx.arrays
        k_isotropic = flex.double(scaler_self.ss.size(), 1.0)
        core_data = mmtbx.arrays.init(
            f_calc=scaler_self.core.f_calc,
            f_masks=scaler_self.core.f_mask(),
            k_isotropic_exp=scaler_self.core.k_isotropic_exp,
            k_anisotropic=scaler_self.core.k_anisotropic,
            k_masks=km_fixed,
        ).data

        sk1_bins = []
        valid_bins = []
        for cas in scaler_self.cores_and_selections:
            _selection, _core, _selection_use, sel_work = cas
            if sel_work.count(True) > 0:
                sk1 = float(bulk_solvent.scale(scaler_self.f_obs.data(), core_data.f_model, sel_work))
                if sk1 > 0.0:
                    sk1_bins.append(sk1)
                    valid_bins.append(True)
                    continue
            sk1_bins.append(1.0)
            valid_bins.append(False)

        d_cut = float(getattr(scaler_self, "_surfnturf_low_res_d_cut", 0.0))
        if d_cut > 0.0 and len(sk1_bins) > 1 and hasattr(scaler_self, "ss_bin_values"):
            ss_cut = 1.0 / (4.0 * d_cut * d_cut)
            anchor_idx = None
            for idx_b, ok_b in enumerate(valid_bins):
                if ok_b and float(scaler_self.ss_bin_values[idx_b][2]) >= ss_cut:
                    anchor_idx = idx_b
                    break
            if anchor_idx is not None and anchor_idx > 0:
                sk_anchor = sk1_bins[anchor_idx]
                for idx_b in range(anchor_idx):
                    sk1_bins[idx_b] = sk_anchor

        for idx_b, cas in enumerate(scaler_self.cores_and_selections):
            selection = cas[0]
            k_isotropic = k_isotropic.set_selected(selection, sk1_bins[idx_b])
        return k_isotropic

    def _patched_scaler_init(self, f_obs, f_calc, f_mask, *args, **kwargs):
        fm0 = f_mask[0] if isinstance(f_mask, (list, tuple)) and len(f_mask) > 0 else f_mask
        self._surfnturf_fix_k_mask = getattr(fm0, "_surfnturf_fix_k_mask", None)
        self._surfnturf_low_res_d_cut = float(getattr(fm0, "_surfnturf_low_res_d_cut", 0.0))
        orig_scaler_init(self, f_obs, f_calc, f_mask, *args, **kwargs)
        if self._surfnturf_fix_k_mask is not None and self.bulk_solvent:
            km_fixed = flex.double(self.f_obs.size(), float(self._surfnturf_fix_k_mask))
            if not self.core.k_mask().all_eq(float(self._surfnturf_fix_k_mask)):
                self.core = self.core.update(k_masks=km_fixed)
                self.apply_overall_scale()

    def _patched_set_k_iso_exp(self, r_start, verbose, b_lower_limit=-100):
        fix_km = getattr(self, "_surfnturf_fix_k_mask", None)
        if fix_km is not None and self.bulk_solvent:
            km_fixed = flex.double(self.f_obs.size(), float(fix_km))
            if not self.core.k_mask().all_eq(float(fix_km)):
                self.core = self.core.update(k_masks=km_fixed)
                r_start = self.r_factor()
        return orig_set_k_iso_exp(self, r_start=r_start, verbose=verbose, b_lower_limit=b_lower_limit)

    def _patched_kmask_grid(self, r_start):
        fix_km = getattr(self, "_surfnturf_fix_k_mask", None)
        if fix_km is None:
            return orig_kmask_grid(self, r_start=r_start)
        km_val = float(fix_km)
        km_fixed = flex.double(self.f_obs.size(), km_val)
        k_iso = _safe_k_iso_per_bin(self, km_fixed)
        r_try = self.try_scale(k_mask=km_fixed, k_isotropic=k_iso)
        if r_try <= r_start or self.bss_result.k_isotropic is None:
            self.core = self.core.update(k_masks=km_fixed, k_isotropic=k_iso)
            nb = len(self.cores_and_selections)
            self.bss_result.k_mask_bin_orig = flex.double(nb, km_val)
            self.bss_result.k_mask_bin_smooth = flex.double(nb, km_val)
            self.bss_result.k_mask = km_fixed
            self.bss_result.k_isotropic = k_iso
        return self.r_factor()

    def _patched_bss_scaling(self, r_start):
        fix_km = getattr(self, "_surfnturf_fix_k_mask", None)
        if fix_km is None:
            return orig_bss_scaling(self, r_start=r_start)
        km_val = float(fix_km)
        km_fixed = flex.double(self.f_obs.size(), km_val)
        k_iso = _safe_k_iso_per_bin(self, km_fixed)
        r_try = self.try_scale(k_mask=km_fixed, k_isotropic=k_iso)
        if r_try < r_start:
            self.core = self.core.update(k_isotropic=k_iso, k_masks=km_fixed)
            self.bss_result.k_isotropic = k_iso
            self.bss_result.k_mask = km_fixed
        return self.r_factor()

    ScalerRun.__init__ = _patched_scaler_init
    ScalerRun.set_k_isotropic_exp = _patched_set_k_iso_exp
    ScalerRun.k_mask_grid_search = _patched_kmask_grid
    ScalerRun.bulk_solvent_scaling = _patched_bss_scaling

    # ------------------------------------------------------------------
    # 4. phenix.refinement PHIL & phenix_refine.Program injection
    # ------------------------------------------------------------------
    import phenix.refinement
    import phenix.programs.phenix_refine as pr_mod
    from libtbx.utils import Sorry

    k1_extra_fields = """
          fix_k_mask = None
            .type = float
            .help = When set (e.g. 1.0) alongside bulk_solvent_map.file_name, locks k_mask identically \
                    to fix_k_mask across all reflections while retaining per-bin k_isotropic * k_anisotropic.
          low_res_k_iso_d_cut = 6.0
            .type = float
            .help = Tie per-bin k_isotropic in bins with d_mean > low_res_k_iso_d_cut (A) to the smooth \
                    Wilson k_isotropic_exp curve anchored at d <= low_res_k_iso_d_cut (0 disables).
          disable_f_part1 = True
            .type = bool
            .help = Disable Phenix update_f_part1 negative-blob patching when fix_k_mask is active.
          suppress_adp_back_trace = True
            .type = bool
            .help = Keep overall crystal Wilson B on outer k_isotropic(s) rather than shifting atomic ADPs \
                    and k_mask when fix_k_mask is active.
    """
    k1_only_phil_str = "refinement {\n  input {\n    bulk_solvent_map {\n%s\n    }\n  }\n}\n" % k1_extra_fields
    full_bsm_phil_str = (
        "refinement {\n  input {\n    bulk_solvent_map {\n"
        "      file_name = None\n        .type = path\n"
        "      amplitudes_label = FPART\n        .type = str\n"
        "      phases_label = PHIPART\n        .type = str\n"
        "%s\n    }\n  }\n}\n" % k1_extra_fields
    )

    def _extend_phil_str(p_str):
        if "fix_k_mask" in p_str:
            return p_str
        if "bulk_solvent_map" in p_str:
            return p_str + "\n" + k1_only_phil_str
        return p_str + "\n" + full_bsm_phil_str

    if hasattr(pr_mod.Program, "master_phil_str") and isinstance(pr_mod.Program.master_phil_str, str):
        pr_mod.Program.master_phil_str = _extend_phil_str(pr_mod.Program.master_phil_str)
    if hasattr(pr_mod.Program, "xray_master_phil_str") and isinstance(pr_mod.Program.xray_master_phil_str, str):
        if "fix_k_mask" not in pr_mod.Program.xray_master_phil_str:
            pr_mod.Program.xray_master_phil_str = "  xray {\n    %s\n  }\n" % pr_mod.Program.master_phil_str
    if hasattr(phenix.refinement, "master_params"):
        if callable(phenix.refinement.master_params):
            orig_mp_fn = phenix.refinement.master_params
            def _patched_master_params(*a, **kw):
                sc = orig_mp_fn(*a, **kw)
                s_txt = sc.as_str()
                if "fix_k_mask" in s_txt:
                    return sc
                return iotbx.phil.parse(_extend_phil_str(s_txt), process_includes=True)
            phenix.refinement.master_params = _patched_master_params
        elif hasattr(phenix.refinement.master_params, "as_str"):
            mp_str = phenix.refinement.master_params.as_str()
            if "fix_k_mask" not in mp_str:
                phenix.refinement.master_params = iotbx.phil.parse(_extend_phil_str(mp_str), process_includes=True)

    def _inject_user_solvent_and_k1(fmodel, bsm_params, rp_params, log):
        # P1 guard: NEVER lock Phenix's internal flat 0/1 mask when no user solvent MTZ was given!
        if bsm_params is None or getattr(bsm_params, "file_name", None) is None:
            req_km = getattr(bsm_params, "fix_k_mask", None) if bsm_params is not None else None
            if req_km is not None and log is not None:
                print(
                    "  surfNturf warning: fix_k_mask=%s ignored because bulk_solvent_map.file_name is None "
                    "(leaving Phenix flat-mask k_mask floating)." % str(req_km),
                    file=log,
                )
            return

        import iotbx.mtz
        from cctbx import miller as cctbx_miller

        mtz_obj = iotbx.mtz.object(file_name=bsm_params.file_name)
        ma_list = mtz_obj.as_miller_arrays()
        amp_array = None
        phi_array = None
        for ma in ma_list:
            if bsm_params.amplitudes_label in ma.info().labels:
                amp_array = ma
            if bsm_params.phases_label in ma.info().labels:
                phi_array = ma
        if amp_array is None:
            raise Sorry("Column '%s' not found in %s" % (bsm_params.amplitudes_label, bsm_params.file_name))
        if phi_array is None:
            raise Sorry("Column '%s' not found in %s" % (bsm_params.phases_label, bsm_params.file_name))

        f_complex = amp_array.phase_transfer(phase_source=phi_array, deg=True).map_to_asu()
        f_obs = fmodel.f_obs()
        zero_data = flex.complex_double(f_obs.indices().size(), 0 + 0j)
        match = cctbx_miller.match_indices(f_obs.indices(), f_complex.indices())
        for i_fobs, i_user in match.pairs():
            zero_data[i_fobs] = f_complex.data()[i_user]
        f_mask = f_obs.array(data=zero_data)

        fix_km = getattr(bsm_params, "fix_k_mask", None)
        dcut = float(getattr(bsm_params, "low_res_k_iso_d_cut", 6.0) or 0.0)
        dis_fp1 = bool(getattr(bsm_params, "disable_f_part1", True))
        sup_bt = bool(getattr(bsm_params, "suppress_adp_back_trace", True))

        fmodel.set_user_f_masks(
            [f_mask],
            fix_k_mask=fix_km,
            low_res_d_cut=dcut,
            suppress_adp_back_trace=sup_bt,
            disable_f_part1=dis_fp1,
        )
        if getattr(fmodel, "_user_f_masks", None) is not None and hasattr(fmodel, "update_core"):
            try:
                fmodel.update_core(f_mask=fmodel._user_f_masks)
            except Exception:
                pass

        # P2: Only alter Phenix f_part1 / ADP back-trace settings when fix_k_mask is active AND requested
        if fix_km is not None and rp_params is not None:
            if dis_fp1:
                rp_params.main.update_f_part1 = False
            if sup_bt:
                rp_params.main.apply_overall_isotropic_scale_to_adp = False

        if log is not None:
            print("Using user-supplied bulk solvent map from: %s" % bsm_params.file_name, file=log)
            print("  amplitude column: %s   phase column: %s" % (bsm_params.amplitudes_label, bsm_params.phases_label), file=log)
            if fix_km is not None:
                print(
                    "  surfNturf unit-scale solvent lock active: k_mask === %.6f "
                    "(low_res_k_iso_d_cut=%.2f A, disable_f_part1=%s, suppress_adp_back_trace=%s)"
                    % (float(fix_km), dcut, dis_fp1, sup_bt),
                    file=log,
                )

    if hasattr(pr_mod, "_inject_user_bulk_solvent"):
        pr_mod._inject_user_bulk_solvent = lambda fmodel, params, log: None

    orig_validate = pr_mod.Program.validate

    def _patched_validate(self):
        orig_validate(self)
        if not getattr(self, "joint_xn", False) and getattr(self, "fmodel", None) is not None:
            rp = self.params.refinement
            bsm = getattr(rp.input, "bulk_solvent_map", None)
            _inject_user_solvent_and_k1(self.fmodel, bsm, rp, self.log)

    pr_mod.Program.validate = _patched_validate

    # Phenix 1.21rc1 / 1.21 rebuilds a fresh fmodel_xray inside phenix.refinement.fmodels.run(params=...)
    try:
        import phenix.refinement.fmodels as pr_fmodels_mod
    except ImportError:
        pr_fmodels_mod = None
    if pr_fmodels_mod is not None and hasattr(pr_fmodels_mod, "run"):
        orig_fmodels_run = pr_fmodels_mod.run

        def _patched_fmodels_run(params, *args, **kwargs):
            fmodels_obj = orig_fmodels_run(params, *args, **kwargs)
            fm_x = fmodels_obj.fmodel_xray() if hasattr(fmodels_obj, "fmodel_xray") else None
            if fm_x is not None and getattr(fm_x, "_user_f_masks", None) is None:
                bsm = getattr(params.input, "bulk_solvent_map", None) if hasattr(params, "input") else None
                log_arg = kwargs.get("log", None)
                _inject_user_solvent_and_k1(fm_x, bsm, params, log_arg)
            return fmodels_obj

        pr_fmodels_mod.run = _patched_fmodels_run

    _HOOKS_INSTALLED = True


def run_phenix_refine_with_k1(argv=None):
    """Install hooks and invoke `phenix.refine` in-process across Phenix 1.21 (Python 2.7) and 2.x (Python 3)."""
    argv = list(sys.argv[1:] if argv is None else argv)

    fix_km_cli = "1.0"
    dcut_cli = None
    keep_fp1 = False
    keep_bt = False
    clean_args = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--fix-k-mask" and i + 1 < len(argv):
            fix_km_cli = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--fix-k-mask="):
            fix_km_cli = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--low-res-kiso-dcut" and i + 1 < len(argv):
            dcut_cli = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--low-res-kiso-dcut="):
            dcut_cli = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--keep-f-part1":
            keep_fp1 = True
            i += 1
            continue
        if tok == "--keep-adp-back-trace":
            keep_bt = True
            i += 1
            continue
        clean_args.append(tok)
        i += 1

    # Only inject fix_k_mask PHIL if requested (P1 guard in _inject_user_solvent_and_k1 still checks file_name != None)
    has_explicit_phil = any("fix_k_mask" in a for a in clean_args)
    if not has_explicit_phil and str(fix_km_cli).strip().lower() not in ("", "none", "float", "free"):
        clean_args.append("refinement.input.bulk_solvent_map.fix_k_mask=%s" % float(fix_km_cli))
    if dcut_cli is not None and not any("low_res_k_iso_d_cut" in a for a in clean_args):
        clean_args.append("refinement.input.bulk_solvent_map.low_res_k_iso_d_cut=%s" % float(dcut_cli))
    if keep_fp1:
        clean_args.append("refinement.input.bulk_solvent_map.disable_f_part1=False")
    if keep_bt:
        clean_args.append("refinement.input.bulk_solvent_map.suppress_adp_back_trace=False")

    # Python < 3.7 lacks argparse.parse_intermixed_args; hoist standalone --flags (e.g. --overwrite) before positionals
    if sys.version_info < (3, 7):
        opt_toks = [a for a in clean_args if a.startswith("-")]
        pos_toks = [a for a in clean_args if not a.startswith("-")]
        clean_args = opt_toks + pos_toks

    install_phenix_k1_hooks()
    from phenix.programs import phenix_refine

    if hasattr(phenix_refine, "run_phenix_refine"):
        phenix_refine.run_phenix_refine(args=clean_args)
    else:
        from iotbx.cli_parser import run_program
        run_kw = {"program_class": phenix_refine.Program, "args": clean_args}
        if hasattr(phenix_refine, "PhenixRefineParser"):
            run_kw["parser_class"] = phenix_refine.PhenixRefineParser
        if hasattr(phenix_refine, "custom_process_arguments"):
            run_kw["custom_process_arguments"] = phenix_refine.custom_process_arguments
            run_kw["unused_phil_raises_sorry"] = False
        run_program(**run_kw)


if __name__ == "__main__":
    run_phenix_refine_with_k1()
