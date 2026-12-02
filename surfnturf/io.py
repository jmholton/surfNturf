"""High-level prediction, CCP4/MTZ I/O, and ordered-water displacement for surfNturf."""
import glob
import os
import sys
import numpy as np
import gemmi
from scipy.spatial import cKDTree

from .data import get_pretrained_weights_path, load_bmob_phys_preset
from .field import (
    RHO_BULK, ASUGrid, WaterFieldSpec, _gemmi_chain_icode,
    classify_conformer_atoms, load_ensemble, forward_direct, solv_to_fpart,
    eval_bintr_asu_and_pullback,
)
from .bmob import (
    build_mobility_features, load_ensemble_with_bfac,
    reduce_mobility_features_to_asu, PhysicalBMobSpec, MultiBRenderer
)


def resolve_crystal_symmetry(cell: gemmi.UnitCell, sg_or_hm, source_desc: str = "<structure>"):
    """Validate crystallographic unit cell and resolve space group cleanly (handling rhombohedral vs hexagonal R)."""
    if cell is None or not cell.is_crystal():
        raise ValueError(f"{source_desc}: missing or invalid crystallographic unit cell (CRYST1)")
    if isinstance(sg_or_hm, gemmi.SpaceGroup):
        return cell, sg_or_hm
    sg_hm = (sg_or_hm or "").strip()
    if not sg_hm:
        print(f"surfnturf: {source_desc} has no space group; assuming 'P 1'", file=sys.stderr)
        sg_hm = "P 1"
    sg = gemmi.find_spacegroup_by_name(sg_hm, alpha=cell.alpha, gamma=cell.gamma)
    if sg is None:
        try:
            sg = gemmi.SpaceGroup(sg_hm)
        except Exception as exc:
            raise ValueError(f"{source_desc}: unrecognized space group {sg_hm!r}") from exc
    return cell, sg


def read_ccp4_map_checked(map_path: str):
    """Read a CCP4 map and resolve `(arr_3d, cell, sg, has_explicit_sg)`, warning if header ISPG is missing/zero."""
    m = gemmi.read_ccp4_map(str(map_path), setup=False)
    ispg = int(m.header_i32(23))
    has_sg = (ispg > 0) and (m.grid.spacegroup is not None)
    m.setup(float("nan"))
    arr_3d = np.array(m.grid, copy=True, dtype=np.float64)
    sg_hm = m.grid.spacegroup.hm if (has_sg and m.grid.spacegroup is not None) else ""
    cell, sg = resolve_crystal_symmetry(m.grid.unit_cell, sg_hm, source_desc=str(map_path))
    return arr_3d, cell, sg, has_sg


def check_crystal_compatibility(cell_a: gemmi.UnitCell, sg_a: gemmi.SpaceGroup, desc_a: str,
                                cell_b: gemmi.UnitCell, sg_b: gemmi.SpaceGroup, desc_b: str,
                                rel_tol: float = 0.01, ang_tol: float = 1.0) -> bool:
    """Warn on stderr if two crystallographic inputs disagree in space group or unit-cell parameters."""
    ok = True
    if sg_a is not None and sg_b is not None and sg_a.xhm() != sg_b.xhm():
        print(
            f"surfnturf warning: space group mismatch between {desc_a} ({sg_a.xhm()!r}, #{sg_a.number}) "
            f"and {desc_b} ({sg_b.xhm()!r}, #{sg_b.number})",
            file=sys.stderr,
        )
        ok = False
    if cell_a is not None and cell_b is not None and cell_a.is_crystal() and cell_b.is_crystal():
        pa = np.array(cell_a.parameters, dtype=np.float64)
        pb = np.array(cell_b.parameters, dtype=np.float64)
        rel_abc = float(np.max(np.abs(pa[:3] - pb[:3]) / np.maximum(0.5 * (pa[:3] + pb[:3]), 1e-6)))
        max_ang = float(np.max(np.abs(pa[3:] - pb[3:])))
        if rel_abc > float(rel_tol) or max_ang > float(ang_tol):
            fmt_a = "({:.2f}, {:.2f}, {:.2f}, {:.1f}, {:.1f}, {:.1f})".format(*pa)
            fmt_b = "({:.2f}, {:.2f}, {:.2f}, {:.1f}, {:.1f}, {:.1f})".format(*pb)
            print(
                f"surfnturf warning: unit-cell mismatch between {desc_a} {fmt_a} and {desc_b} {fmt_b}",
                file=sys.stderr,
            )
            ok = False
    return ok


def choose_sg_grid_shape(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, grid_spacing: float = 0.45):
    """Choose FFT-friendly grid dimensions `(nu, nv, nw)` exact for all symmetry operations of `sg`."""
    gg = gemmi.FloatGrid()
    gg.set_unit_cell(cell)
    gg.spacegroup = sg
    gg.set_size_from_spacing(float(grid_spacing), gemmi.GridSizeRounding.Up)
    return (int(gg.nu), int(gg.nv), int(gg.nw))


def load_saved_spec_and_theta(npz_or_variant="l2"):
    """Load `(WaterFieldSpec, theta)` from a `.npz` path or bundled preset name ('l2', 'kl', 'v1_l2', 'v1_kl')."""
    npz_path = get_pretrained_weights_path(npz_or_variant)
    D = dict(np.load(npz_path, allow_pickle=True))
    n_types = int(D["n_types"])
    use_lp = bool(D["use_lp"]) if "use_lp" in D else (n_types == 13)
    use_tet_oz = bool(D["use_tet_oz"]) if "use_tet_oz" in D else False
    n_oz_steps = int(D["n_oz_steps"]) if "n_oz_steps" in D else (4 if use_tet_oz else 1)
    use_epol = bool(D["use_epol"]) if "use_epol" in D else False
    use_pauli_cap = bool(D["use_pauli_cap"]) if "use_pauli_cap" in D else False
    zero_bulk_offset = bool(D["zero_bulk_offset"]) if "zero_bulk_offset" in D else False
    use_cage = bool(D["use_cage"]) if "use_cage" in D else False
    use_cond_oz = bool(D["use_cond_oz"]) if "use_cond_oz" in D else False
    oz_phys_bounds = bool(D["oz_phys_bounds"]) if "oz_phys_bounds" in D else False
    use_bintr = bool(D["use_bintr"]) if "use_bintr" in D else False

    spec = WaterFieldSpec(
        n_types=n_types,
        use_langmuir=bool(D["use_langmuir"]),
        use_oz=bool(D["use_oz"]),
        use_hpol=bool(D["use_hpol"]),
        use_blur=bool(D["use_blur"]),
        fit_box_scale=False,
        n_datasets=1,
        use_lp=use_lp,
        use_tet_oz=use_tet_oz,
        n_oz_steps=n_oz_steps,
        use_epol=use_epol,
        use_pauli_cap=use_pauli_cap,
        zero_bulk_offset=zero_bulk_offset,
        use_cage=use_cage,
        use_cond_oz=use_cond_oz,
        oz_phys_bounds=oz_phys_bounds,
        use_bintr=use_bintr,
    )
    theta_raw = D["theta"].astype(np.float64)
    theta = theta_raw[:spec.n_params].copy()
    return spec, theta


def save_spec_and_theta(npz_path: str, spec: WaterFieldSpec, theta: np.ndarray, extra_meta: dict = None) -> str:
    """Save `(WaterFieldSpec, theta)` to a portable surfNturf `.npz` weights file and return the written path."""
    out_path = str(npz_path) if str(npz_path).endswith(".npz") else f"{npz_path}.npz"
    payload = {
        "n_types": np.int32(spec.n_types),
        "use_langmuir": np.bool_(spec.use_langmuir),
        "use_oz": np.bool_(spec.use_oz),
        "use_hpol": np.bool_(spec.use_hpol),
        "use_blur": np.bool_(spec.use_blur),
        "use_lp": np.bool_(spec.use_lp),
        "use_tet_oz": np.bool_(spec.use_tet_oz),
        "n_oz_steps": np.int32(spec.n_oz_steps),
        "use_epol": np.bool_(spec.use_epol),
        "use_pauli_cap": np.bool_(spec.use_pauli_cap),
        "zero_bulk_offset": np.bool_(spec.zero_bulk_offset),
        "use_cage": np.bool_(spec.use_cage),
        "use_cond_oz": np.bool_(spec.use_cond_oz),
        "oz_phys_bounds": np.bool_(spec.oz_phys_bounds),
        "use_bintr": np.bool_(spec.use_bintr),
        "theta": np.asarray(theta[:spec.n_params], dtype=np.float64),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            payload[k] = v
    np.savez(out_path, **payload)
    return out_path


def load_single_alt(pdb_path: str, alt_letter: str, two_type: bool = False,
                    use_lp: bool = False, return_charges: bool = False, complete_h: bool = True):
    """Extract a single conformer (`blank + alt_letter`) from a PDB/mmCIF structure."""
    from .hydrogens import complete_conformer_hydrogens
    st = gemmi.read_structure(pdb_path)
    al = []
    matched_alt = 0
    seen_alts = set()
    for ch_idx, ch in enumerate(st[0]):
        for r in ch:
            if r.name in ("HOH", "WAT", "DOD"):
                continue
            ch_tag, ic_tag = _gemmi_chain_icode(ch_idx, ch, r)
            for a in r:
                if a.occ <= 0:
                    continue
                alt_s = a.altloc.strip() if a.altloc != "\0" else ""
                if alt_s:
                    seen_alts.add(alt_s)
                if not alt_s or alt_s == alt_letter:
                    if alt_s == alt_letter:
                        matched_alt += 1
                    al.append((r.seqid.num, r.name, a.name, a.element.name, a.pos.tolist(), ch_tag, ic_tag))
    if matched_alt == 0 and seen_alts:
        print(
            f"surfnturf: altloc {alt_letter!r} not found in {pdb_path} (available: {sorted(seen_alts)}); "
            f"using blank-altloc atoms only",
            file=sys.stderr,
        )
    if not al:
        raise ValueError(f"{pdb_path}: no non-water atoms with occupancy > 0 matched altloc {alt_letter!r}")
    if complete_h and not two_type:
        al = complete_conformer_hydrogens(al)
    wts = np.array([1.0], dtype=np.float64)
    if return_charges:
        x, t, q = classify_conformer_atoms(
            al, two_type_heavy_only=two_type, use_lp=(use_lp and not two_type), return_charges=True
        )
        return [(x, t)], wts, [q]
    return [classify_conformer_atoms(al, two_type_heavy_only=two_type, use_lp=(use_lp and not two_type))], wts


def extract_ordered_waters(pdb_path: str):
    """Extract ordered water heavy-atom Cartesian positions and occupancies (`occ > 0`) from a structure."""
    if os.path.isdir(pdb_path):
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    st = gemmi.read_structure(pdb_path)
    wx, wo = [], []
    for ch in st[0]:
        for r in ch:
            if r.name not in ("HOH", "WAT", "DOD"):
                continue
            for a in r:
                if a.element.name in ("H", "D") or a.occ <= 0:
                    continue
                wx.append(a.pos.tolist())
                wo.append(float(a.occ))
    if not wx:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.array(wx, dtype=np.float64), np.array(wo, dtype=np.float64)


def displace_ordered_waters(grid: ASUGrid, total_3d: np.ndarray, wat_xyz: np.ndarray, wat_occ: np.ndarray,
                            rex_override: float = None):
    """Displace ordered crystallographic waters from total solvent density while conserving total solvent electrons."""
    if len(wat_xyz) == 0:
        return total_3d.copy(), 0.0, 0.0
    vox = grid.cell.volume / float(grid.nvox)
    e_ord = 8.0 * float(np.sum(wat_occ)) * len(grid.ops)
    total_asu = grid.full_3d_to_asu_mean(total_3d)
    mult_vox = grid.orbit_mult * vox
    tot_elec = float(np.sum(total_asu * mult_vox))
    target_elec = max(0.0, tot_elec - e_ord)

    SW, Swi = grid.sym_expand(wat_xyz, cutoff_A=3.35)
    tg = cKDTree(grid.asu_xyz)
    nb = tg.query_ball_point(SW, 3.3)
    lens = np.array([len(x) for x in nb], dtype=np.int32)
    if lens.sum() == 0:
        return total_3d.copy(), 0.0, e_ord
    gi = np.concatenate([np.array(x, dtype=np.int32) for x in nb if len(x)])
    wi = np.repeat(np.arange(len(SW), dtype=np.int32), lens)
    dw = np.linalg.norm(grid.asu_xyz[gi] - SW[wi], axis=1)
    ow = wat_occ[Swi[wi]]

    def bulk_asu_of(rex):
        occ_hole = np.bincount(gi, ow / (1.0 + np.exp(-(rex - dw) / 0.15)), minlength=grid.n_asu)
        return total_asu * np.clip(1.0 - occ_hole, 0.0, 1.0)

    if rex_override is not None:
        rex = float(rex_override)
    else:
        lo, hi = 0.50, 3.10
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if float(np.sum(bulk_asu_of(mid) * mult_vox)) > target_elec:
                lo = mid
            else:
                hi = mid
        rex = 0.5 * (lo + hi)

    bulk_asu = bulk_asu_of(rex)
    bulk_3d = grid.asu_to_full_3d(bulk_asu)
    return bulk_3d, rex, e_ord


def write_ccp4(path: str, arr_3d: np.ndarray, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup):
    """Write a 3D float array (`e/A^3` or dimensionless relative density) to a CCP4 map file."""
    gg = gemmi.FloatGrid(*arr_3d.shape)
    gg.set_unit_cell(cell)
    gg.spacegroup = sg
    np.array(gg, copy=False)[:] = arr_3d.astype(np.float32)
    mo = gemmi.Ccp4Map()
    mo.grid = gg
    mo.update_ccp4_header()
    mo.write_ccp4_map(path)


def write_fpart_mtz_on_hkl(arr_3d: np.ndarray, cell: gemmi.UnitCell, ref_mtz_path: str, out_mtz_path: str,
                           col_names=("FPART", "PHIPART"), sg: gemmi.SpaceGroup = None):
    """Direct FFT structure-factor evaluation onto `ref_mtz_path`'s exact Miller indices (Nyquist-safe)."""
    ref_mtz = gemmi.read_mtz_file(ref_mtz_path)
    check_crystal_compatibility(cell, sg, "solvent map", ref_mtz.cell, ref_mtz.spacegroup, str(ref_mtz_path))
    H = np.array(ref_mtz.make_miller_array(), dtype=np.int64)
    nu, nv, nw = arr_3d.shape
    in_nyq = (
        (H[:, 0] >= -(nu // 2)) & (H[:, 0] <= (nu - 1) // 2) &
        (H[:, 1] >= -(nv // 2)) & (H[:, 1] <= (nv - 1) // 2) &
        (H[:, 2] >= -(nw // 2)) & (H[:, 2] <= (nw - 1) // 2)
    )
    n_out = int(np.sum(~in_nyq))
    if n_out > 0:
        print(
            f"surfnturf: {n_out}/{len(H)} reflections in {ref_mtz_path} exceed grid {arr_3d.shape} Nyquist limit "
            f"and are set to FPART=0",
            file=sys.stderr,
        )
    vals = solv_to_fpart(arr_3d, cell.volume, H)

    out = gemmi.Mtz(with_base=True)
    out.cell = ref_mtz.cell
    out.spacegroup = ref_mtz.spacegroup
    out.add_dataset("bulk")
    out.add_column(col_names[0], "F")
    out.add_column(col_names[1], "P")
    data = np.column_stack([H, np.abs(vals), np.degrees(np.angle(vals))]).astype(np.float32)
    out.set_data(data)
    out.write_to_file(out_mtz_path)


def write_fpart_mtz_to_dmin(arr_3d: np.ndarray, cell: gemmi.UnitCell, sg: gemmi.SpaceGroup,
                            dmin: float, out_mtz_path: str, col_names=("FPART", "PHIPART")):
    """Write reciprocal-space asymmetric-unit FPART/PHIPART structure factors up to `dmin` (pure gemmi)."""
    F_mat = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    perp_spacings = 1.0 / (np.linalg.norm(F_mat, axis=1) * np.array(arr_3d.shape, dtype=np.float64))
    nyq_dmin = float(2.0 * np.max(perp_spacings))
    if nyq_dmin > float(dmin) * 1.02:
        print(
            f"surfnturf: grid {arr_3d.shape} has Nyquist limit {nyq_dmin:.3f} A > requested dmin={float(dmin):.3f} A; "
            f"use a finer grid spacing (<= {0.48 * float(dmin):.3f} A) to cover the full resolution sphere",
            file=sys.stderr,
        )

    gg = gemmi.FloatGrid(*arr_3d.shape)
    gg.set_unit_cell(cell)
    gg.spacegroup = sg
    np.array(gg, copy=False)[:] = arr_3d.astype(np.float32)
    sf = gemmi.transform_map_to_f_phi(gg, half_l=True)
    asu_data = sf.prepare_asu_data(dmin=float(dmin), with_000=False)

    out = gemmi.Mtz(with_base=True)
    out.cell = cell
    out.spacegroup = sg
    out.add_dataset("bulk")
    out.add_column(col_names[0], "F")
    out.add_column(col_names[1], "P")
    H = asu_data.miller_array
    vals = asu_data.value_array
    data = np.column_stack([H, np.abs(vals), np.degrees(np.angle(vals))]).astype(np.float32)
    out.set_data(data)
    out.write_to_file(out_mtz_path)


def _sample_structure_for_target(target_path: str) -> gemmi.Structure:
    if os.path.isdir(target_path):
        pdbs = sorted(glob.glob(os.path.join(target_path, "m*.pdb")))
        if not pdbs:
            pdbs = sorted(glob.glob(os.path.join(target_path, "*.pdb")))
        if not pdbs:
            raise ValueError(f"No .pdb files found in ensemble directory {target_path!r}")
        return gemmi.read_structure(pdbs[0])
    return gemmi.read_structure(target_path)


def _extract_pdb_solute_alt_heavy_atoms(target_path: str, alt: str = "all"):
    """Extract blank-altloc and per-altloc-letter heavy solute atom coordinates (`G7` clash & altloc tagging)."""
    if target_path is None or os.path.isdir(str(target_path)):
        return None
    st = gemmi.read_structure(str(target_path))
    if len(st) == 0:
        return None
    blank_xyz = []
    by_alt_xyz = {}
    by_alt_occ = {}
    for ch in st[0]:
        for r in ch:
            if r.name in ("HOH", "WAT", "DOD"):
                continue
            for a in r:
                if a.occ <= 0 or a.element.name in ("H", "D"):
                    continue
                alt_s = a.altloc.strip() if a.altloc != "\0" else ""
                if alt != "all" and alt_s and alt_s != alt:
                    continue
                if not alt_s or alt != "all":
                    # Partial-occupancy blank-altloc atoms (< 0.95, e.g. disordered ARG sidechain at occ=0.50) are
                    # vacant in (1 - occ) of conformers; let per-conformer conf_hv_trees govern their clearance & occ_cap.
                    if alt != "all" or float(a.occ) >= 0.95:
                        blank_xyz.append(a.pos.tolist())
                else:
                    by_alt_xyz.setdefault(alt_s, []).append(a.pos.tolist())
                    by_alt_occ.setdefault(alt_s, []).append(float(a.occ))
    alts_out = {}
    for L in sorted(by_alt_xyz.keys()):
        # Complete conformer L includes all blank-altloc heavy atoms + altloc-L heavy atoms
        pts_L = blank_xyz + by_alt_xyz[L]
        alts_out[L] = (float(np.median(by_alt_occ[L])), np.asarray(pts_L, dtype=np.float64).reshape(-1, 3))
    return {
        "blank": np.asarray(blank_xyz, dtype=np.float64).reshape(-1, 3),
        "alts": alts_out,
    }


def _resolve_condense_flag(condense, spec: WaterFieldSpec) -> bool:
    c = str(condense if condense is not None else "auto").strip().lower()
    if c in ("1", "on", "true", "yes"):
        return True
    if c in ("0", "off", "false", "no", "none", "auto"):
        return False
    raise ValueError(f"Invalid condense={condense!r}; expected 'auto', 'on'/'1', or 'off'/'0'")


def predict_maps_for_target(target_path: str, weights="l2", B_map: float = 5.0, grid_spacing: float = 0.45,
                            exact_shape=None, alt: str = "all", nconf: int = 32, mode: str = "auto",
                            bmob_preset: str = None, members_override=None, weights_override=None,
                            cell_override=None, sg_override=None, charges_override=None, complete_h: bool = True,
                            condense: str = "auto", divots_pdb_out: str = None, residual_bulk_out: str = None,
                            bisos_override=None):
    """Predict `(cell, sg, grid, members, want_3d, cannot_3d, solv_3d)` for any PDB/mmCIF or member directory."""
    from .condense import condense_hydration_divots, write_predicted_divots_pdb

    spec, theta = load_saved_spec_and_theta(weights)
    two_type = (spec.n_types == 2)
    need_lp = bool(spec.use_lp)
    need_q = bool(spec.use_epol)
    do_condense = _resolve_condense_flag(condense, spec)
    need_cond_pass = bool(do_condense or divots_pdb_out or residual_bulk_out)

    if bmob_preset is not None and (members_override is None or bisos_override is not None):
        if members_override is not None:
            members = members_override
            bisos = bisos_override
            wts = (
                np.asarray(weights_override, dtype=np.float64)
                if weights_override is not None
                else np.full(len(members), 1.0 / len(members), dtype=np.float64)
            )
            wts = wts / wts.sum()
            charges = charges_override
            cell, sg = resolve_crystal_symmetry(cell_override, sg_override, source_desc="members_override")
        else:
            st = _sample_structure_for_target(target_path)
            cell, sg = resolve_crystal_symmetry(
                cell_override or st.cell,
                sg_override or st.spacegroup_hm,
                source_desc=str(target_path),
            )
            if need_q:
                members, bisos, wts, charges = load_ensemble_with_bfac(
                    target_path, nconf=nconf, two_type_heavy_only=two_type, mode=mode, alt=alt,
                    use_lp=need_lp, return_charges=True, complete_h=complete_h,
                )
            else:
                members, bisos, wts = load_ensemble_with_bfac(
                    target_path, nconf=nconf, two_type_heavy_only=two_type, mode=mode, alt=alt,
                    use_lp=need_lp, return_charges=False, complete_h=complete_h,
                )
                charges = None

        shape = (
            tuple(int(k) for k in exact_shape)
            if exact_shape is not None
            else choose_sg_grid_shape(cell, sg, grid_spacing)
        )
        grid = ASUGrid(cell, sg, shape, step=1)
        if need_cond_pass or spec.use_bintr:
            _, gO_asu, gO_m, gH_m, aux = forward_direct(
                spec, grid, members, wts, theta, B_map=B_map,
                return_per_member=True, charges=charges, return_aux=True,
            )
        else:
            _, gO_asu, gO_m, gH_m = forward_direct(
                spec, grid, members, wts, theta, B_map=B_map, return_per_member=True, charges=charges
            )
            aux = None
        mob_feat = build_mobility_features(grid, members, bisos, two_type_heavy_only=two_type)
        phys_spec = PhysicalBMobSpec()
        pdict = load_bmob_phys_preset(bmob_preset)
        psi = phys_spec.pack(
            alpha_prot=pdict["alpha_prot"], B0=pdict["B0"], dB_unteth=pdict["dB_unteth"],
            gamma_teth=pdict["gamma_teth"], B_far=pdict["B_far"], d_far=pdict["d_far"]
        )
        z_phys, _, _ = phys_spec.forward_with_pullback(mob_feat, psi)
        if spec.use_bintr:
            _, _, _, _, _, _, _, psi_bintr, _ = spec.unpack_ext(theta)
            b_intr_asu, _ = eval_bintr_asu_and_pullback(
                grid.n_asu, aux.get("T_pin_asu"), aux.get("P_near_asu"), psi_bintr
            )
            b_intr_bcast = b_intr_asu[None, :] if b_intr_asu.ndim == 1 else b_intr_asu
            z_render = np.log(np.maximum(np.exp(z_phys) - b_intr_bcast, 0.65))
        else:
            b_intr_asu = None
            b_intr_bcast = None
            z_render = z_phys
        renderer = MultiBRenderer(grid)
        g_hat_asu, B_eff_asu, _ = renderer.render_and_pullback(
            gO_m, gH_m, wts, z_render, scale_k=1.0, compute_grad=False, b_intr_asu=b_intr_asu
        )
        want_3d = grid.asu_to_full_3d(gO_asu)
        cannot_3d = 1.0 - np.clip(want_3d / 0.5, 0.0, 1.0)
        solv_3d = np.maximum(grid.asu_to_full_3d(g_hat_asu) * RHO_BULK, 0.0)
        if need_cond_pass:
            # G1: Pass per-pose B_tot_m and actual rendered B_eff_asu in aux['B_tot_asu'] with B_anchor_asu=None
            # so condensation sharpens stiff 3D basins to their active-pose B without cross-pose smearing.
            aux["B_tot_m"] = (
                np.maximum(np.exp(z_render) + b_intr_bcast, 1e-12)
                if b_intr_bcast is not None else np.exp(z_render)
            )
            aux["B_tot_asu"] = B_eff_asu
            if members_override is None and target_path is not None:
                aux["pdb_alt_hv"] = _extract_pdb_solute_alt_heavy_atoms(target_path, alt=alt)
            solv_cond_3d, divot_recs, res_bulk_3d = condense_hydration_divots(
                grid, solv_3d, gO_asu, aux, B_map=B_map, B_anchor_asu=None, return_residual_bulk=True
            )
            if divots_pdb_out:
                write_predicted_divots_pdb(divots_pdb_out, cell, sg, divot_recs)
            if residual_bulk_out:
                write_ccp4(residual_bulk_out, res_bulk_3d, cell, sg)
            if do_condense:
                solv_3d = solv_cond_3d
        return cell, sg, grid, members, want_3d, cannot_3d, solv_3d

    charges = charges_override
    if members_override is not None:
        members = members_override
        wts = weights_override if weights_override is not None else np.full(len(members), 1.0 / len(members))
        cell, sg = resolve_crystal_symmetry(cell_override, sg_override, source_desc="members_override")
    elif os.path.isdir(target_path):
        st = _sample_structure_for_target(target_path)
        cell, sg = resolve_crystal_symmetry(
            cell_override or st.cell, sg_override or st.spacegroup_hm, source_desc=str(target_path)
        )
        if need_q:
            members, wts, charges = load_ensemble(
                target_path, two_type_heavy_only=two_type, return_weights=True,
                use_lp=need_lp, return_charges=True, complete_h=complete_h,
            )
        else:
            members, wts = load_ensemble(
                target_path, two_type_heavy_only=two_type, return_weights=True,
                use_lp=need_lp, complete_h=complete_h,
            )
    else:
        st = gemmi.read_structure(target_path)
        cell, sg = resolve_crystal_symmetry(
            cell_override or st.cell, sg_override or st.spacegroup_hm, source_desc=str(target_path)
        )
        if alt != "all":
            if need_q:
                members, wts, charges = load_single_alt(
                    target_path, alt, two_type=two_type, use_lp=need_lp, return_charges=True, complete_h=complete_h
                )
            else:
                members, wts = load_single_alt(
                    target_path, alt, two_type=two_type, use_lp=need_lp, complete_h=complete_h
                )
        else:
            if need_q:
                members, wts, charges = load_ensemble(
                    target_path, nconf=nconf, two_type_heavy_only=two_type,
                    mode=mode, return_weights=True, use_lp=need_lp, return_charges=True, complete_h=complete_h,
                )
            else:
                members, wts = load_ensemble(
                    target_path, nconf=nconf, two_type_heavy_only=two_type,
                    mode=mode, return_weights=True, use_lp=need_lp, complete_h=complete_h,
                )

    shape = tuple(int(k) for k in exact_shape) if exact_shape is not None else choose_sg_grid_shape(cell, sg, grid_spacing)
    grid = ASUGrid(cell, sg, shape, step=1)
    if need_cond_pass:
        g_hat_asu, gO_asu, aux = forward_direct(
            spec, grid, members, wts, theta, B_map=B_map, charges=charges, return_aux=True
        )
    else:
        g_hat_asu, gO_asu = forward_direct(spec, grid, members, wts, theta, B_map=B_map, charges=charges)
        aux = None
    want_3d = grid.asu_to_full_3d(gO_asu)
    cannot_3d = 1.0 - np.clip(want_3d / 0.5, 0.0, 1.0)
    solv_3d = np.maximum(grid.asu_to_full_3d(g_hat_asu) * RHO_BULK, 0.0)
    if need_cond_pass:
        if members_override is None:
            aux["pdb_alt_hv"] = _extract_pdb_solute_alt_heavy_atoms(target_path, alt=alt)
        solv_cond_3d, divot_recs, res_bulk_3d = condense_hydration_divots(
            grid, solv_3d, gO_asu, aux, B_map=B_map, return_residual_bulk=True
        )
        if divots_pdb_out:
            write_predicted_divots_pdb(divots_pdb_out, cell, sg, divot_recs)
        if residual_bulk_out:
            write_ccp4(residual_bulk_out, res_bulk_3d, cell, sg)
        if do_condense:
            solv_3d = solv_cond_3d
    return cell, sg, grid, members, want_3d, cannot_3d, solv_3d


def place_explicit_waters_from_solvent(
    pdb_path: str,
    out_prefix: str,
    hkl_mtz: str = None,
    dmin: float = None,
    weights: str = "v3_kl",
    B_map: float = 5.0,
    bmob_preset: str = "dry_a4",
    grid_spacing: float = 0.45,
    exact_shape=None,
    nconf: int = 32,
    mode: str = "auto",
    min_occ: float = 0.20,
    min_dist_existing_wat: float = 2.20,
    chain_id: str = "W",
    complete_h: bool = True,
):
    """Place explicit `HOH` atoms at predicted hydration sites into `pdb_path` and write matched displaced continuum.

    Recommended route when ordered crystal water peaks (e.g. next to disordered or partial-occupancy Arginine)
    need full occupancy/B refinement in `FCALC` without over-sharpening unrefined `FPART` beads:
      1. Predicts multi-conformer hydration sites (`weights='v3_kl'` by default for conditional OZ + guanidinium forks)
         while preserving smooth continuous `solv_3d` (`weights='l2'` if preferred, or same `weights`).
      2. Filters candidate sites against all existing `HOH/WAT/DOD` atoms across crystal symmetry (`>= min_dist_existing_wat`)
         and uses full open-basin occupancy `occ_basin <= occ_cap` (with altloc tag when appropriate).
      3. Writes `{out_prefix}_with_waters.pdb`, `{out_prefix}_bulk.ccp4` (with both existing and newly placed `HOH`
         cleanly displaced so `FCALC + FPART` never double-counts electrons), and optional `{out_prefix}_fpart.mtz`.
    """
    import tempfile

    if os.path.isdir(str(pdb_path)):
        raise ValueError(f"place_explicit_waters_from_solvent requires a PDB/mmCIF file, got directory {pdb_path!r}")

    out_dir = os.path.dirname(os.path.abspath(out_prefix))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tf:
        tmp_div_pdb = tf.name
    try:
        cell, sg, grid, _, want_3d, cannot_3d, solv_3d = predict_maps_for_target(
            pdb_path,
            weights=weights,
            B_map=B_map,
            grid_spacing=grid_spacing,
            exact_shape=exact_shape,
            nconf=nconf,
            mode=mode,
            bmob_preset=bmob_preset,
            complete_h=complete_h,
            condense="off",
            divots_pdb_out=tmp_div_pdb,
        )
        st_div = gemmi.read_structure(tmp_div_pdb)
        raw_cands = []
        # Parse OCC_BASIN from REMARK 3 lines written by write_predicted_divots_pdb
        occ_basin_by_seq = {}
        for rem in st_div.raw_remarks:
            if "DIVOT " in rem and "OCC_BASIN=" in rem:
                toks = rem.split()
                try:
                    d_idx = int(toks[toks.index("DIVOT") + 1])
                    for tk in toks:
                        if tk.startswith("OCC_BASIN="):
                            occ_basin_by_seq[d_idx] = float(tk.split("=", 1)[1])
                except (ValueError, IndexError):
                    pass
        if len(st_div) > 0:
            for ch in st_div[0]:
                for r in ch:
                    for a in r:
                        seq_i = int(r.seqid.num)
                        alt_c = a.altloc.strip() if a.altloc != "\0" else ""
                        occ_b = occ_basin_by_seq.get(seq_i, float(a.occ))
                        raw_cands.append({
                            "xyz": np.array([float(a.pos.x), float(a.pos.y), float(a.pos.z)], dtype=np.float64),
                            "occ": float(occ_b),
                            "b_iso": float(a.b_iso),
                            "altloc": alt_c,
                        })
    finally:
        if os.path.isfile(tmp_div_pdb):
            try:
                os.remove(tmp_div_pdb)
            except OSError:
                pass

    st = gemmi.read_structure(str(pdb_path))
    exist_wx_list, exist_wo_list, exist_walt_list = [], [], []
    for ch in st[0]:
        for r in ch:
            if r.name not in ("HOH", "WAT", "DOD"):
                continue
            for a in r:
                if a.element.name in ("H", "D") or a.occ <= 0:
                    continue
                exist_wx_list.append(a.pos.tolist())
                exist_wo_list.append(float(a.occ))
                exist_walt_list.append(a.altloc.strip() if a.altloc != "\0" else "")
    exist_wx = np.array(exist_wx_list, dtype=np.float64) if exist_wx_list else np.zeros((0, 3), dtype=np.float64)
    exist_tree = None
    SW_ex = None
    Swi_ex = None
    if len(exist_wx) > 0:
        SW_ex, Swi_ex = grid.sym_expand(exist_wx, cutoff_A=float(min_dist_existing_wat) + 1.0, dedup_self=True)
        if len(SW_ex) > 0:
            exist_tree = cKDTree(SW_ex)

    accepted = []
    for cand in raw_cands:
        if cand["occ"] < float(min_occ):
            continue
        xf = grid.F @ cand["xyz"]
        xw = (xf - np.floor(xf)) @ grid.O.T
        if exist_tree is not None:
            close_ex = exist_tree.query_ball_point(xw, float(min_dist_existing_wat))
            if close_ex:
                c_alt = cand["altloc"]
                clash_ex = False
                for k_ex in close_ex:
                    d_ex = float(np.linalg.norm(SW_ex[k_ex] - xw))
                    ex_alt = exist_walt_list[int(Swi_ex[k_ex])]
                    # Mutually exclusive non-blank altlocs ('A' vs 'B') may sit >= 1.00 A apart; same/blank altlocs require >= min_dist_existing_wat
                    if d_ex < 1.00 or (not c_alt) or (not ex_alt) or (c_alt == ex_alt):
                        clash_ex = True
                        break
                if clash_ex:
                    continue
        accepted.append(cand)

    # Choose water chain & starting residue sequence number
    wat_chain = None
    max_seq = 0
    for ch in st[0]:
        for r in ch:
            if r.seqid.num > max_seq and (ch.name == chain_id or r.name in ("HOH", "WAT", "DOD")):
                max_seq = int(r.seqid.num)
            if r.name in ("HOH", "WAT", "DOD") and wat_chain is None:
                wat_chain = ch
    if wat_chain is None:
        for ch in st[0]:
            if ch.name == chain_id:
                wat_chain = ch
                max_seq = max([int(r.seqid.num) for r in ch] or [0])
                break
    if wat_chain is None:
        wat_chain = gemmi.Chain(str(chain_id) or "W")
        st[0].add_chain(wat_chain)
        wat_chain = st[0][-1]

    for k, cand in enumerate(accepted, start=1):
        res = gemmi.Residue()
        res.name = "HOH"
        res.seqid = gemmi.SeqId(max_seq + k, " ")
        res.het_flag = "H"
        at = gemmi.Atom()
        at.name = "O"
        at.element = gemmi.Element("O")
        if cand["altloc"]:
            at.altloc = cand["altloc"][:1]
        at.pos = gemmi.Position(float(cand["xyz"][0]), float(cand["xyz"][1]), float(cand["xyz"][2]))
        at.occ = round(float(cand["occ"]), 2)
        at.b_iso = round(float(cand["b_iso"]), 2)
        res.add_atom(at)
        wat_chain.add_residue(res)

    out_pdb = f"{out_prefix}_with_waters.pdb"
    st.write_pdb(out_pdb)

    all_wx, all_wo = extract_ordered_waters(out_pdb)
    bulk_3d, r_ex, e_disp = displace_ordered_waters(grid, solv_3d, all_wx, all_wo)

    write_ccp4(f"{out_prefix}_solvent.ccp4", solv_3d, cell, sg)
    write_ccp4(f"{out_prefix}_bulk.ccp4", bulk_3d, cell, sg)
    fpart_path = None
    if hkl_mtz and os.path.isfile(str(hkl_mtz)):
        fpart_path = f"{out_prefix}_fpart.mtz"
        write_fpart_mtz_on_hkl(bulk_3d, cell, str(hkl_mtz), fpart_path, sg=sg)
    elif dmin is not None and str(dmin).lower() != "none":
        fpart_path = f"{out_prefix}_fpart.mtz"
        write_fpart_mtz_to_dmin(bulk_3d, cell, sg, float(dmin), fpart_path)

    return {
        "out_pdb": out_pdb,
        "solvent_ccp4": f"{out_prefix}_solvent.ccp4",
        "bulk_ccp4": f"{out_prefix}_bulk.ccp4",
        "fpart_mtz": fpart_path,
        "n_existing_waters": int(len(exist_wx)),
        "n_placed_waters": int(len(accepted)),
        "n_total_waters": int(len(all_wx)),
        "r_displace_A": round(float(r_ex), 3),
        "displaced_electrons_cell": round(float(e_disp), 2),
    }
