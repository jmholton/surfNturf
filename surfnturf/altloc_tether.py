"""Neighbor-altloc existence (`altloc_tether`) and Refmac occupancy-sum enforcement for crystallographic waters.

Enforces two coupled physical and crystallographic invariants on explicit `HOH`/`WAT`/`DOD` records:

1. **`altloc_tether` (neighbor-altloc existence & H-bond BFS rule)**:
   - Every placed water has strictly positive occupancy (`occ > 0`).
   - Every active water carrying altloc `L` (`' '` or conformer character `'A'..'Z'`, `'a'..'z'`, `'0'..'9'`)
     must see the **same** altloc `L` on at least one active macromolecular/solute atom within unshrunk
     van der Waals repelling distance plus `margin` (`d <= d_repel(O_wat, el) + margin`, default `margin = 0.50 A`:
     `O: 3.54 A`, `N: 3.57 A`, `C: 3.72 A`, `S: 3.82 A`, `H/D: 3.22 A`), **or** bridge via `2.30 <= d_OO <= 3.04 + margin`
     (`3.54 A`) to another active water carrying the **same** altloc `L` that is BFS-reachable from a protein-anchored
     site of altloc `L`.

2. **Refmac compatibility (`occ-sum` & nonbond clash rule)**:
   - Zero same-altloc or blank-altloc water-solute steric clashes (`d < d_clash`: `O: 2.38 A`, `N: 2.38 A`,
     `C: 2.75 A`, `S: 2.85 A`, polar `H/D: 1.45 A`, apolar `H/D: 1.75 A`).
   - Zero same-altloc or blank-altloc water-water overlaps (`d_OO < 2.30 A`, including non-trivial crystal symmetry mates).
   - Strict `< 1.0` (`< 0.995`, i.e. `<= 0.99` after 2-decimal PDB `%6.2f` rounding) occupancy sum across all
     cross-altloc clashing pairs and multi-altloc residue/cluster pigeonhole groups:
     `q_wat_group + sum_{M in clashing_alts(r_inst)} q_{res, M} <= 0.99 < 0.995` for every neighboring symmetry-expanded
     residue instance `r_inst`, and `sum_{w in <2.30A cluster} q_w <= 0.99 < 0.995`.
"""
from collections import defaultdict
import math
import numpy as np
import gemmi
from scipy.spatial import cKDTree

# Unshrunk vdW repelling distances for water oxygen (r_O = 1.52 A)
ALTLOC_TETHER_D_REPEL_HEAVY = {
    "C": 3.22,  # 1.52 + 1.70
    "N": 3.07,  # 1.52 + 1.55
    "O": 3.04,  # 1.52 + 1.52
    "S": 3.32,  # 1.52 + 1.80
}
ALTLOC_TETHER_D_REPEL_H = 2.72  # 1.52 + 1.20
ALTLOC_TETHER_DEFAULT_MARGIN = 0.50

# Refmac steric clash thresholds (permitting donor-acceptor H-bonding >= 2.38 A)
REFMAC_D_CLASH_HEAVY = {
    "C": 2.75,
    "N": 2.38,
    "O": 2.38,
    "S": 2.85,
}
_METAL_COORD_ELEMENTS = frozenset({
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
    "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG",
})
REFMAC_D_CLASH_HPOL = 1.45
REFMAC_D_CLASH_HAPOL = 1.75
REFMAC_D_CLASH_WAT = 2.30
REFMAC_OCC_SUM_LIMIT = 0.995


def _norm_alt(alt_val: str) -> str:
    if not alt_val or alt_val == "\0":
        return " "
    c = alt_val[0]
    return " " if c == " " else c


def _extract_solute_and_waters(st: gemmi.Structure):
    """Extract active solute atoms, all water records, and per-residue letter occupancies from `st[0]`."""
    prot = []
    wats = []
    res_letter_occ = {}
    if len(st) == 0:
        return prot, wats, res_letter_occ

    for ch in st[0]:
        for r in ch:
            ic = r.seqid.icode if r.seqid.icode != "\0" else " "
            is_wat = r.name in ("HOH", "WAT", "DOD")
            if not is_wat:
                rkey = (ch.name, int(r.seqid.num), ic, r.name)
                by_L_hv = defaultdict(list)
                by_L_all = defaultdict(list)
                heavy_by_alt_name = {}
                for a in r:
                    occ_f = float(a.occ)
                    if occ_f <= 0.0:
                        continue
                    alt = _norm_alt(a.altloc)
                    el = a.element.name.upper()
                    by_L_all[alt].append(occ_f)
                    if el not in ("H", "D"):
                        by_L_hv[alt].append(occ_f)
                        heavy_by_alt_name[(alt, a.name)] = a
                occ_map = {}
                for L, vals in by_L_all.items():
                    hv_vals = by_L_hv.get(L)
                    occ_map[L] = float(np.mean(hv_vals if hv_vals else vals))
                res_letter_occ[rkey] = occ_map

                for a in r:
                    occ_f = float(a.occ)
                    if occ_f <= 0.0:
                        continue
                    alt = _norm_alt(a.altloc)
                    el = a.element.name.upper()
                    is_hpol = False
                    if el in ("H", "D"):
                        best_d, best_el = 99.0, "C"
                        p0 = np.array(a.pos.tolist(), dtype=np.float64)
                        for (halt, _), ha in heavy_by_alt_name.items():
                            if halt in (alt, " "):
                                d = float(np.linalg.norm(p0 - np.array(ha.pos.tolist(), dtype=np.float64)))
                                if d < best_d:
                                    best_d, best_el = d, ha.element.name.upper()
                        is_hpol = best_el in ("N", "O", "S")
                        d_repel = ALTLOC_TETHER_D_REPEL_H
                        d_clash = REFMAC_D_CLASH_HPOL if is_hpol else REFMAC_D_CLASH_HAPOL
                    else:
                        d_repel = ALTLOC_TETHER_D_REPEL_HEAVY.get(el, 3.22)
                        d_clash = 1.85 if el in _METAL_COORD_ELEMENTS else REFMAC_D_CLASH_HEAVY.get(el, 2.75)

                    prot.append({
                        "chain": ch.name,
                        "resseq": int(r.seqid.num),
                        "icode": ic,
                        "resname": r.name,
                        "name": a.name,
                        "alt": alt,
                        "occ": occ_f,
                        "el": el,
                        "is_hpol": is_hpol,
                        "d_repel": float(d_repel),
                        "d_clash": float(d_clash),
                        "pos": [float(a.pos.x), float(a.pos.y), float(a.pos.z)],
                    })
            else:
                for a in r:
                    el = a.element.name.upper()
                    if el in ("H", "D"):
                        continue
                    wats.append({
                        "chain": ch.name,
                        "resseq": int(r.seqid.num),
                        "icode": ic,
                        "resname": r.name,
                        "name": a.name,
                        "alt": _norm_alt(a.altloc),
                        "occ": float(a.occ),
                        "el": el,
                        "pos": [float(a.pos.x), float(a.pos.y), float(a.pos.z)],
                    })
    return prot, wats, res_letter_occ


def _sym_expand_near_points(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, atoms_list, ref_xyz: np.ndarray, pad_A: float):
    """Expand `atoms_list` across all space-group + lattice images within `pad_A` of `ref_xyz`'s fractional bbox."""
    if not atoms_list or ref_xyz is None or len(ref_xyz) == 0:
        return []
    if not cell.is_crystal():
        out = []
        for idx, rec in enumerate(atoms_list):
            r = dict(rec)
            r["sym_id"] = 0
            r["orig_idx"] = int(idx)
            out.append(r)
        return out

    ops = sg.operations()
    F = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    O = np.array(cell.orth.mat.tolist(), dtype=np.float64)
    f_row_norms = np.linalg.norm(F, axis=1)
    f_pad = f_row_norms * (float(pad_A) + 0.25)

    xyz_src = np.array([a["pos"] for a in atoms_list], dtype=np.float64)
    f_src = xyz_src @ F.T

    f_ref = np.asarray(ref_xyz, dtype=np.float64).reshape(-1, 3) @ F.T
    f_min = np.min(f_ref, axis=0) - f_pad
    f_max = np.max(f_ref, axis=0) + f_pad

    s_lo = np.floor(f_min).astype(np.int64) - 1
    s_hi = np.ceil(f_max).astype(np.int64) + 1
    shifts = np.stack(
        np.meshgrid(
            np.arange(s_lo[0], s_hi[0] + 1, dtype=np.float64),
            np.arange(s_lo[1], s_hi[1] + 1, dtype=np.float64),
            np.arange(s_lo[2], s_hi[2] + 1, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    expanded = []
    sym_counter = 1
    for op in ops:
        rot = np.array(op.rot, dtype=np.float64) / float(op.DEN)
        tr = np.array(op.tran, dtype=np.float64) / float(op.DEN)
        is_ident_op = (op.triplet() == "x,y,z")
        u_raw = f_src @ rot.T + tr[None, :]
        u_wrap = u_raw - np.floor(u_raw)

        for sh in shifts:
            u = u_wrap + sh[None, :]
            in_box = np.all((u >= f_min[None, :]) & (u <= f_max[None, :]), axis=1)
            idxs = np.nonzero(in_box)[0]
            if len(idxs) > 0:
                c_xyz = u[idxs] @ O.T
                for k_loc, orig_i in enumerate(idxs):
                    pt = c_xyz[k_loc]
                    is_exact_asu = bool(
                        is_ident_op and float(np.max(np.abs(pt - xyz_src[int(orig_i)]))) < 1e-3
                    )
                    rec = dict(atoms_list[int(orig_i)])
                    rec["pos"] = [float(pt[0]), float(pt[1]), float(pt[2])]
                    rec["sym_id"] = 0 if is_exact_asu else sym_counter
                    rec["orig_idx"] = int(orig_i)
                    expanded.append(rec)
            sym_counter += 1
    return expanded


def _refmac_cap_from_conflict(conflict_occ: float) -> float:
    """Largest 2-decimal occupancy `q <= 1.00` such that `q + conflict_occ < 0.995` (`q + conflict_occ <= 0.99`)."""
    return float(math.floor(max(0.0, 0.994 - float(conflict_occ)) * 100.0 + 1e-9) / 100.0)


def verify_altloc_tether(pdb_or_st, margin: float = ALTLOC_TETHER_DEFAULT_MARGIN, allow_blank_bridge: bool = False) -> dict:
    """Verify `altloc_tether` and Refmac `occ-sum` compatibility across all water records in `pdb_or_st`."""
    st = gemmi.read_structure(str(pdb_or_st)) if isinstance(pdb_or_st, str) else pdb_or_st
    prot, wats, res_letter_occ = _extract_solute_and_waters(st)
    sg = (
        gemmi.find_spacegroup_by_name(st.spacegroup_hm, alpha=st.cell.alpha, gamma=st.cell.gamma)
        or gemmi.SpaceGroup(st.spacegroup_hm or "P 1")
    )

    altloc_tether_violations = []
    refmac_violations = []

    active_wats = []
    for w in wats:
        if w["occ"] <= 0.0:
            altloc_tether_violations.append(
                f"HOH {w['chain']}{w['resseq']}({w['alt']}): ZERO_OCC ({w['occ']:.2f})"
            )
        else:
            w_cp = dict(w)
            w_cp["w_idx"] = len(active_wats)
            active_wats.append(w_cp)

    if not active_wats:
        return {
            "n_waters_total": len(wats),
            "n_waters_active": 0,
            "n_shell1": 0,
            "n_shell2_plus": 0,
            "n_altloc_tether_viol": len(altloc_tether_violations),
            "n_refmac_viol": 0,
            "n_violations": len(altloc_tether_violations),
            "altloc_tether_violations": altloc_tether_violations,
            "refmac_violations": [],
            "violations": list(altloc_tether_violations),
        }

    wat_xyz = np.array([w["pos"] for w in active_wats], dtype=np.float64)
    max_search_r = max(3.32 + float(margin), 3.04 + float(margin), 3.00) + 0.20
    exp_prot = _sym_expand_near_points(st.cell, sg, prot, wat_xyz, pad_A=max_search_r)
    exp_wat = _sym_expand_near_points(st.cell, sg, active_wats, wat_xyz, pad_A=max_search_r)

    ptree = cKDTree(np.array([a["pos"] for a in exp_prot], dtype=np.float64)) if exp_prot else None
    wtree = cKDTree(np.array([a["pos"] for a in exp_wat], dtype=np.float64)) if exp_wat else None

    # Build co-located water groups (same ASU residue OR cross-altloc < 2.30 A spatial overlap)
    parent = list(range(len(active_wats)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    by_asu_res = defaultdict(list)
    for aw in active_wats:
        by_asu_res[(aw["chain"], aw["resseq"], aw["icode"])].append(aw["w_idx"])
    for idxs in by_asu_res.values():
        for k in range(1, len(idxs)):
            _union(idxs[0], idxs[k])

    prot_anchored = set()
    wat_edges = defaultdict(list)
    per_wat_clash_letters = defaultdict(lambda: defaultdict(set))

    for aw in active_wats:
        wi = aw["w_idx"]
        wx = wat_xyz[wi]
        walt = aw["alt"]
        wocc = aw["occ"]
        has_prot_same_alt = (len(prot) == 0)

        if ptree is not None:
            for phi in ptree.query_ball_point(wx, 3.32 + float(margin) + 0.02):
                pa = exp_prot[phi]
                d = float(np.linalg.norm(wx - np.asarray(pa["pos"], dtype=np.float64)))
                if d <= pa["d_repel"] + float(margin) and pa["alt"] == walt:
                    has_prot_same_alt = True
                if d < pa["d_clash"]:
                    same_c = (walt == " " or pa["alt"] == " " or walt == pa["alt"])
                    occ_sum = wocc + pa["occ"]
                    if same_c:
                        refmac_violations.append(
                            f"HOH {aw['chain']}{aw['resseq']}({walt},q={wocc:.2f}) <-> "
                            f"{pa['resname']}{pa['resseq']}({pa['alt']},q={pa['occ']:.2f}){pa['name']}: "
                            f"SAME_ALTLOC_PROT_CLASH d={d:.2f}A"
                        )
                    else:
                        r_inst = (pa["chain"], pa["resseq"], pa["icode"], pa["resname"], pa["sym_id"])
                        per_wat_clash_letters[wi][r_inst].add(pa["alt"])
                        if occ_sum >= REFMAC_OCC_SUM_LIMIT:
                            refmac_violations.append(
                                f"HOH {aw['chain']}{aw['resseq']}({walt},q={wocc:.2f}) <-> "
                                f"{pa['resname']}{pa['resseq']}({pa['alt']},q={pa['occ']:.2f}){pa['name']}: "
                                f"REFMAC_OCC_PROT_CLASH sum_q={occ_sum:.2f} d={d:.2f}A"
                            )

        if has_prot_same_alt:
            prot_anchored.add(wi)

        if wtree is not None:
            for whi in wtree.query_ball_point(wx, 3.04 + float(margin) + 0.02):
                wa = exp_wat[whi]
                wj = int(wa["orig_idx"])
                if wj == wi and wa["sym_id"] == 0:
                    continue
                dw = float(np.linalg.norm(wx - np.asarray(wa["pos"], dtype=np.float64)))
                same_wat_res_asu = (
                    wa["sym_id"] == 0
                    and wa["chain"] == aw["chain"]
                    and wa["resseq"] == aw["resseq"]
                    and wa["icode"] == aw["icode"]
                )
                if dw < REFMAC_D_CLASH_WAT and not same_wat_res_asu:
                    same_c = (walt == " " or wa["alt"] == " " or walt == wa["alt"])
                    occ_sum = wocc + wa["occ"]
                    if same_c:
                        refmac_violations.append(
                            f"HOH {aw['chain']}{aw['resseq']}({walt}) <-> "
                            f"HOH {wa['chain']}{wa['resseq']}({wa['alt']})[s{wa['sym_id']}]: "
                            f"SAME_ALTLOC_WAT_OVERLAP d={dw:.2f}A"
                        )
                    elif occ_sum >= REFMAC_OCC_SUM_LIMIT:
                        refmac_violations.append(
                            f"HOH {aw['chain']}{aw['resseq']}({walt},q={wocc:.2f}) <-> "
                            f"HOH {wa['chain']}{wa['resseq']}({wa['alt']},q={wa['occ']:.2f})[s{wa['sym_id']}]: "
                            f"REFMAC_OCC_WAT_OVERLAP sum_q={occ_sum:.2f} d={dw:.2f}A"
                        )
                if REFMAC_D_CLASH_WAT <= dw <= (3.04 + float(margin)):
                    if wa["alt"] == walt or (allow_blank_bridge and (walt == " " or wa["alt"] == " ")):
                        wat_edges[wi].append(wj)

    coloc_groups = defaultdict(list)
    for aw in active_wats:
        coloc_groups[_find(aw["w_idx"])].append(aw)

    for gid, grp in coloc_groups.items():
        qw_tot = sum(x["occ"] for x in grp)
        w0 = grp[0]
        alts_s = "".join(x["alt"] for x in grp)
        if len(grp) >= 2 and qw_tot >= REFMAC_OCC_SUM_LIMIT:
            refmac_violations.append(
                f"HOH {w0['chain']}{w0['resseq']}({alts_s},q_tot={qw_tot:.2f}): "
                f"REFMAC_COLOC_WAT_OCC_GE1 sum={qw_tot:.2f}"
            )
        r_dict = defaultdict(set)
        for x in grp:
            for r_inst, cl_s in per_wat_clash_letters[x["w_idx"]].items():
                r_dict[r_inst].update(cl_s)
            # Exclude own altlocs if another member of the coloc group is in cl_s? No, same-altloc was already flagged!
        for r_inst, cl_set in r_dict.items():
            p_rkey = (r_inst[0], r_inst[1], r_inst[2], r_inst[3])
            occ_cl = sum(res_letter_occ.get(p_rkey, {}).get(L, 0.0) for L in cl_set)
            if qw_tot + occ_cl >= REFMAC_OCC_SUM_LIMIT:
                refmac_violations.append(
                    f"HOH {w0['chain']}{w0['resseq']}({alts_s},q_tot={qw_tot:.2f}) vs "
                    f"{r_inst[3]}{r_inst[1]}[s{r_inst[4]}] clash_alts={''.join(sorted(cl_set))}(q_clash={occ_cl:.2f}): "
                    f"REFMAC_GROUP_PIGEONHOLE sum={qw_tot + occ_cl:.2f}"
                )

    reachable = set(prot_anchored)
    changed = True
    while changed:
        changed = False
        for wi, nbs in wat_edges.items():
            if wi not in reachable and any(nb in reachable for nb in nbs):
                reachable.add(wi)
                changed = True

    for aw in active_wats:
        wi = aw["w_idx"]
        if wi not in reachable:
            altloc_tether_violations.append(
                f"HOH {aw['chain']}{aw['resseq']}({aw['alt']}) occ={aw['occ']:.2f}: "
                f"FAILS_ALTLOC_TETHER (altloc not present on any anchored neighbor within d_repel+{float(margin):.2f}A)"
            )

    tether_u = list(dict.fromkeys(altloc_tether_violations))
    refmac_u = list(dict.fromkeys(refmac_violations))
    all_v = tether_u + refmac_u
    return {
        "n_waters_total": len(wats),
        "n_waters_active": len(active_wats),
        "n_shell1": len(prot_anchored),
        "n_shell2_plus": len(reachable - prot_anchored),
        "n_altloc_tether_viol": len(tether_u),
        "n_refmac_viol": len(refmac_u),
        "n_violations": len(all_v),
        "altloc_tether_violations": tether_u,
        "refmac_violations": refmac_u,
        "violations": all_v,
        "_reachable_indices": reachable,
        "_active_wats": active_wats,
        "_per_wat_clash_letters": per_wat_clash_letters,
    }


def _non_identity_self_sym_min_dist(cell: gemmi.UnitCell, sg: gemmi.SpaceGroup, x_cart: np.ndarray, cutoff_A: float) -> float:
    """Minimum distance from `x_cart` to any non-identity crystal symmetry/lattice image (`sym_id != 0`) within `cutoff_A`."""
    if not cell.is_crystal():
        return 999.0
    ops = sg.operations()
    F = np.array(cell.frac.mat.tolist(), dtype=np.float64)
    O = np.array(cell.orth.mat.tolist(), dtype=np.float64)
    f_pad = np.linalg.norm(F, axis=1) * (float(cutoff_A) + 0.15)
    k_max = [int(math.ceil(float(f_pad[a]))) for a in range(3)]
    shifts = np.stack(
        np.meshgrid(
            np.arange(-k_max[0], k_max[0] + 1, dtype=np.float64),
            np.arange(-k_max[1], k_max[1] + 1, dtype=np.float64),
            np.arange(-k_max[2], k_max[2] + 1, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    xf = F @ np.asarray(x_cart, dtype=np.float64)
    xf_wrap = xf - np.floor(xf)
    best = 999.0
    for op in ops:
        is_ident_op = (op.triplet() == "x,y,z")
        rot = np.array(op.rot, dtype=np.float64) / float(op.DEN)
        tr = np.array(op.tran, dtype=np.float64) / float(op.DEN)
        fr = rot @ xf_wrap + tr
        fr_base = fr - np.floor(fr) + (xf - xf_wrap)
        cand_f = fr_base[None, :] + shifts
        dc = (cand_f - xf[None, :]) @ O.T
        ds = np.linalg.norm(dc, axis=1)
        for s_idx, d_val in enumerate(ds):
            if is_ident_op and float(np.max(np.abs(cand_f[s_idx] - xf))) < 1e-6:
                continue
            if float(d_val) < best:
                best = float(d_val)
    return best


def resolve_water_altloc_tether(
    st: gemmi.Structure,
    cell: gemmi.UnitCell,
    sg: gemmi.SpaceGroup,
    raw_cands: list,
    min_occ: float = 0.20,
    min_dist_existing_wat: float = 2.20,
    altloc_mode: str = "auto",
    enforce_refmac_occ: bool = True,
    tether_margin: float = ALTLOC_TETHER_DEFAULT_MARGIN,
):
    """Filter, assign tethered `altloc`, and cap `occ` on candidate waters under `altloc_tether` + Refmac `occ-sum`."""
    amode = str(altloc_mode or "auto").strip().lower()
    if amode not in ("auto", "altloc_tether", "letter", "blank"):
        raise ValueError(
            f"Invalid altloc_mode={altloc_mode!r}; expected 'auto', 'altloc_tether', 'letter', or 'blank'"
        )

    elig_cands = [dict(c) for c in raw_cands if float(c.get("occ", 0.0)) >= float(min_occ)]
    if not elig_cands:
        return [], {"n_shell1_placed": 0, "n_shell2_placed": 0}

    prot, _, res_letter_occ = _extract_solute_and_waters(st)
    base_ver = verify_altloc_tether(st, margin=tether_margin)
    exist_active = base_ver.get("_active_wats", [])
    exist_reachable = base_ver.get("_reachable_indices", set())
    exist_clash_map = base_ver.get("_per_wat_clash_letters", {})

    protein_alt_letters = sorted({pa["alt"] for pa in prot if pa["alt"] != " "})
    has_blank_protein = any(pa["alt"] == " " for pa in prot)
    wat_clash_cut = max(REFMAC_D_CLASH_WAT + 0.01, 2.31) if enforce_refmac_occ else float(min_dist_existing_wat)

    cand_xyz = np.array([c["xyz"] for c in elig_cands], dtype=np.float64)
    max_r = max(3.32 + float(tether_margin), 3.04 + float(tether_margin), float(min_dist_existing_wat), 2.75) + 0.25
    exp_prot = _sym_expand_near_points(cell, sg, prot, cand_xyz, pad_A=max_r)
    ptree = cKDTree(np.array([a["pos"] for a in exp_prot], dtype=np.float64)) if exp_prot else None

    exp_exist_w = _sym_expand_near_points(cell, sg, exist_active, cand_xyz, pad_A=max_r)
    ew_tree = cKDTree(np.array([a["pos"] for a in exp_exist_w], dtype=np.float64)) if exp_exist_w else None

    # Precompute static solute + existing-water contact geometry per candidate
    cand_geom = []
    for cand in elig_cands:
        wx = np.asarray(cand["xyz"], dtype=np.float64)
        self_sym_d = _non_identity_self_sym_min_dist(cell, sg, wx, cutoff_A=2.70)
        if enforce_refmac_occ and self_sym_d < wat_clash_cut:
            cand_geom.append(None)
            continue

        blank_clash = False
        clash_by_alt = set()
        clash_by_res_inst = defaultdict(set)
        clash_atom_occ_by_alt = defaultdict(float)
        prot_tether_blank = (len(prot) == 0)
        prot_tether_slack = {}
        min_margin_by_alt = defaultdict(lambda: 9.9)
        min_margin_blank = 9.9
        hbond_by_alt = defaultdict(float)
        hbond_blank = 0.0

        if ptree is not None:
            for phi in ptree.query_ball_point(wx, 3.32 + float(tether_margin) + 0.02):
                pa = exp_prot[phi]
                d = float(np.linalg.norm(wx - np.asarray(pa["pos"], dtype=np.float64)))
                palt = pa["alt"]
                margin_cl = d - pa["d_clash"]
                if enforce_refmac_occ:
                    is_cl = (d < pa["d_clash"])
                else:
                    is_cl = (pa["el"] not in ("H", "D") and d < 2.20)

                if is_cl:
                    if palt == " ":
                        blank_clash = True
                        break
                    clash_by_alt.add(palt)
                    r_inst = (pa["chain"], pa["resseq"], pa["icode"], pa["resname"], pa["sym_id"])
                    clash_by_res_inst[r_inst].add(palt)
                    if pa["occ"] > clash_atom_occ_by_alt[palt]:
                        clash_atom_occ_by_alt[palt] = pa["occ"]
                else:
                    if palt == " ":
                        if margin_cl < min_margin_blank:
                            min_margin_blank = margin_cl
                    else:
                        if margin_cl < min_margin_by_alt[palt]:
                            min_margin_by_alt[palt] = margin_cl

                slack_t = (pa["d_repel"] + float(tether_margin)) - d
                if slack_t >= 0.0:
                    if palt == " ":
                        prot_tether_blank = True
                    else:
                        if slack_t > prot_tether_slack.get(palt, -1.0):
                            prot_tether_slack[palt] = slack_t

                # Smooth local H-bond geometry score on exact candidate coordinate wx
                hb = 0.0
                if pa["el"] in ("O", "N") and 2.38 <= d <= 3.35:
                    hb = math.exp(-0.5 * ((d - 2.78) / 0.28) ** 2)
                elif pa["el"] in ("H", "D") and pa["is_hpol"] and 1.45 <= d <= 2.35:
                    hb = math.exp(-0.5 * ((d - 1.88) / 0.25) ** 2)
                if hb > 0.0:
                    if palt == " ":
                        hbond_blank += hb
                    else:
                        hbond_by_alt[palt] += hb

        if blank_clash:
            cand_geom.append(None)
            continue

        ew_hits = []
        if ew_tree is not None:
            for whi in ew_tree.query_ball_point(wx, max(3.04 + float(tether_margin), float(min_dist_existing_wat), 2.35) + 0.02):
                wa = exp_exist_w[whi]
                dw = float(np.linalg.norm(wx - np.asarray(wa["pos"], dtype=np.float64)))
                ew_hits.append((dw, wa))

        cand_geom.append({
            "wx": wx,
            "clash_by_alt": clash_by_alt,
            "clash_by_res_inst": clash_by_res_inst,
            "clash_atom_occ_by_alt": clash_atom_occ_by_alt,
            "prot_tether_blank": prot_tether_blank,
            "prot_tether_slack": prot_tether_slack,
            "min_margin_by_alt": min_margin_by_alt,
            "min_margin_blank": min_margin_blank,
            "hbond_by_alt": hbond_by_alt,
            "hbond_blank": hbond_blank,
            "ew_hits": ew_hits,
        })

    accepted = []
    accepted_clash_maps = []
    resolved_flags = [False] * len(elig_cands)
    n_shell1 = 0
    n_shell2 = 0

    def _rebuild_accepted_expanded():
        if not accepted:
            return None, []
        acc_recs = [
            {
                "alt": (c["altloc"][:1] if c.get("altloc") else " "),
                "occ": float(c["occ"]),
                "pos": [float(c["xyz"][0]), float(c["xyz"][1]), float(c["xyz"][2])],
                "acc_idx": idx,
            }
            for idx, c in enumerate(accepted)
        ]
        exp_a = _sym_expand_near_points(cell, sg, acc_recs, cand_xyz, pad_A=max_r)
        if not exp_a:
            return None, []
        return cKDTree(np.array([a["pos"] for a in exp_a], dtype=np.float64)), exp_a

    def _try_resolve_one(idx: int, allow_wat_bridge: bool, acc_tree, exp_acc):
        geom = cand_geom[idx]
        if geom is None:
            return None
        cand = elig_cands[idx]
        wx = geom["wx"]
        occ_raw = round(float(cand["occ"]), 2)
        if occ_raw <= 0.0:
            return None

        clash_by_alt = geom["clash_by_alt"]
        prot_tether_slack = geom["prot_tether_slack"]
        ew_hits = geom["ew_hits"]

        acc_hits = []
        if acc_tree is not None:
            for ahi in acc_tree.query_ball_point(wx, max(3.04 + float(tether_margin), 2.70) + 0.02):
                wa = exp_acc[ahi]
                dw = float(np.linalg.norm(wx - np.asarray(wa["pos"], dtype=np.float64)))
                acc_hits.append((dw, wa))

        wat_bridge_alts = set()
        wat_bridge_blank = False
        if allow_wat_bridge:
            for dw, wa in ew_hits:
                if REFMAC_D_CLASH_WAT <= dw <= (3.04 + float(tether_margin)):
                    if int(wa["orig_idx"]) in exist_reachable:
                        if wa["alt"] == " ":
                            wat_bridge_blank = True
                        else:
                            wat_bridge_alts.add(wa["alt"])
            for dw, wa in acc_hits:
                if REFMAC_D_CLASH_WAT <= dw <= (3.04 + float(tether_margin)):
                    if wa["alt"] == " ":
                        wat_bridge_blank = True
                    else:
                        wat_bridge_alts.add(wa["alt"])

        # Build candidate altloc list to test
        test_alts = []
        base_alt = str(cand.get("base_alt", "") or "").strip()[:1]
        pref_alt = str(cand.get("preferred_alt", "") or "").strip()[:1]

        if amode == "blank":
            test_alts = [" "]
        elif amode == "letter":
            if protein_alt_letters:
                test_alts = list(protein_alt_letters)
            else:
                test_alts = [" "]
        else:
            # 'auto' / 'altloc_tether'
            if not protein_alt_letters:
                test_alts = [" "]
            elif not has_blank_protein or len(clash_by_alt) > 0:
                test_alts = list(protein_alt_letters)
            else:
                # Hybrid PDB with blank backbone and zero solute clashes at wx:
                # Use explicit letter if condense tagged a swinging-sidechain site (`base_alt`) or if blank protein doesn't tether wx.
                if base_alt and (base_alt in prot_tether_slack or base_alt in wat_bridge_alts):
                    test_alts = [base_alt] + [L for L in protein_alt_letters if L != base_alt]
                elif geom["prot_tether_blank"] or wat_bridge_blank:
                    test_alts = [" "]
                else:
                    test_alts = list(protein_alt_letters)

        gO_by_alt = cand.get("gO_by_alt") or {}
        best_choice = None

        for c_alt in test_alts:
            # 1. Solute clash check
            if c_alt == " ":
                if len(clash_by_alt) > 0:
                    continue
                is_prot_teth = bool(geom["prot_tether_blank"])
                is_wat_teth = bool(wat_bridge_blank)
            else:
                if c_alt in clash_by_alt:
                    continue
                is_prot_teth = (c_alt in prot_tether_slack)
                is_wat_teth = (c_alt in wat_bridge_alts)

            # 2. Neighbor-altloc tether check (skip only when amode == 'blank' was explicitly forced by caller)
            if amode != "blank" and not (is_prot_teth or is_wat_teth):
                continue

            # 3. Existing & already-accepted water distance checks
            wat_ok = True
            close_wat_occ = 0.0
            close_exist_indices = set()
            close_acc_indices = set()

            for dw, ew in ew_hits:
                ew_alt = ew["alt"]
                same_w = (c_alt == " " or ew_alt == " " or c_alt == ew_alt)
                if same_w:
                    if dw < max(wat_clash_cut, float(min_dist_existing_wat)):
                        wat_ok = False
                        break
                else:
                    mutually_excl_swap = bool(dw >= 1.00 and (ew_alt in clash_by_alt))
                    if dw < float(min_dist_existing_wat) and not mutually_excl_swap:
                        wat_ok = False
                        break
                    if dw < wat_clash_cut:
                        close_wat_occ += max(float(ew["occ"]), round(float(ew["occ"]), 2))
                        if ew["sym_id"] == 0:
                            close_exist_indices.add(int(ew["orig_idx"]))
            if not wat_ok:
                continue

            for dw, aw in acc_hits:
                aw_alt = aw["alt"]
                same_w = (c_alt == " " or aw_alt == " " or c_alt == aw_alt)
                if same_w:
                    if dw < max(2.65, wat_clash_cut):
                        wat_ok = False
                        break
                else:
                    if dw < 1.00:
                        wat_ok = False
                        break
                    if dw < wat_clash_cut:
                        close_wat_occ += max(float(aw["occ"]), round(float(aw["occ"]), 2))
                        if aw["sym_id"] == 0:
                            close_acc_indices.add(int(aw["acc_idx"]))
            if not wat_ok:
                continue

            # 4. Refmac occupancy-sum & groupwise pigeonhole cap
            q_eff = min(occ_raw, 1.00)
            if enforce_refmac_occ:
                has_prot_cl = len(clash_by_alt) > 0
                has_wat_cl = close_wat_occ > 0.0
                if has_prot_cl or has_wat_cl:
                    max_res_cl = 0.0
                    for r_inst, cl_s in geom["clash_by_res_inst"].items():
                        p_rkey = (r_inst[0], r_inst[1], r_inst[2], r_inst[3])
                        occ_cl = sum(res_letter_occ.get(p_rkey, {}).get(M, 0.0) for M in cl_s)
                        if occ_cl > max_res_cl:
                            max_res_cl = occ_cl
                    max_pair_cl = max(
                        (occ_m for m_alt, occ_m in geom["clash_atom_occ_by_alt"].items() if m_alt != c_alt),
                        default=0.0,
                    )
                    q_cap_prot = _refmac_cap_from_conflict(max(max_res_cl, max_pair_cl)) if has_prot_cl else 1.00
                    q_cap_wat = _refmac_cap_from_conflict(close_wat_occ) if has_wat_cl else 1.00
                    q_cap = min(q_cap_prot, q_cap_wat)
                    q_eff = min(occ_raw, q_cap)

                    min_occ_floor = max(
                        0.01, round(float(min_occ), 2) - (0.01 if q_cap < occ_raw else 0.0)
                    )
                    if q_eff < min_occ_floor or q_eff <= 0.0:
                        continue

            if c_alt == " ":
                t_slack = 0.50 if is_prot_teth else 0.25
                c_margin = geom["min_margin_blank"]
                hb_sc = geom["hbond_blank"]
                go_sc = float(cand.get("gO", 1.0))
            else:
                t_slack = float(prot_tether_slack.get(c_alt, 0.20 if is_wat_teth else 0.0))
                c_margin = min(geom["min_margin_blank"], geom["min_margin_by_alt"][c_alt])
                hb_sc = geom["hbond_blank"] + geom["hbond_by_alt"][c_alt]
                go_sc = float(gO_by_alt.get(c_alt, 1.0))

            safe_margins = 1 if (t_slack >= 0.18 and c_margin >= 0.10) else 0
            phys_score = (
                go_sc
                + 1.50 * hb_sc
                + 0.35 * min(max(t_slack, 0.0), 0.80)
                + 0.35 * min(max(c_margin, 0.0), 0.50)
            )
            rank_key = (
                1 if is_prot_teth else 0,
                round(q_eff, 2),
                safe_margins,
                round(phys_score, 5),
                1 if (c_alt != " " and c_alt == pref_alt) else 0,
            )
            if best_choice is None or rank_key > best_choice[0]:
                best_choice = (rank_key, c_alt, q_eff, 1 if is_prot_teth else 2)

        return best_choice

    # Pass A: Direct Shell-1 protein-tethered waters
    acc_tree, exp_acc = None, []
    for idx in range(len(elig_cands)):
        res = _try_resolve_one(idx, allow_wat_bridge=False, acc_tree=acc_tree, exp_acc=exp_acc)
        if res is not None:
            _, chosen_alt, q_eff, shell_id = res
            out_c = dict(elig_cands[idx])
            out_c["altloc"] = "" if chosen_alt == " " else chosen_alt[:1]
            out_c["occ"] = round(float(q_eff), 2)
            out_c["shell"] = shell_id
            accepted.append(out_c)
            accepted_clash_maps.append(cand_geom[idx]["clash_by_res_inst"])
            resolved_flags[idx] = True
            n_shell1 += 1
            acc_tree, exp_acc = _rebuild_accepted_expanded()

    # Pass B: Shell 2+ water-water BFS bridged waters
    progress = True
    while progress:
        progress = False
        for idx in range(len(elig_cands)):
            if resolved_flags[idx]:
                continue
            res = _try_resolve_one(idx, allow_wat_bridge=True, acc_tree=acc_tree, exp_acc=exp_acc)
            if res is not None:
                _, chosen_alt, q_eff, shell_id = res
                out_c = dict(elig_cands[idx])
                out_c["altloc"] = "" if chosen_alt == " " else chosen_alt[:1]
                out_c["occ"] = round(float(q_eff), 2)
                out_c["shell"] = shell_id
                accepted.append(out_c)
                accepted_clash_maps.append(cand_geom[idx]["clash_by_res_inst"])
                resolved_flags[idx] = True
                if shell_id == 1:
                    n_shell1 += 1
                else:
                    n_shell2 += 1
                acc_tree, exp_acc = _rebuild_accepted_expanded()
                progress = True

    return accepted, {"n_shell1_placed": int(n_shell1), "n_shell2_placed": int(n_shell2)}
