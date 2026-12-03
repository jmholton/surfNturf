# surfNturf

**Differentiable multi-conformer crystal hydration (*Surf*), conformer reconnection (*Turf*), 3D water mobility $B(\mathbf{x})$, chemical-state feedback, amphiphilic micelle modelling, and X-ray bulk-solvent structure factors.**

The classic shrunken continuum bulk-solvent mask (`r_probe`, `r_shrink`, and resolution-dependent `k_mask(s)` / `B_sol`; Jiang & Brünger 1994; Fokine & Urzhumtsev 2002; Afonine et al. 2005, 2013) has been a cornerstone of macromolecular crystallography for over three decades—capturing low-angle solvent scattering robustly with minimal parameters via a single compromise boundary (`r_vdW + r_probe - r_shrink ≈ r_vdW + 0.2 Å`). Between `~4 Å` and atomic resolution, however, crystal solvent exhibits rich local structure beyond a uniform continuum: polar donors and acceptors organize sharp first and second hydration shells, hydrophobic groups create wider (`~3.4 Å`) van der Waals depletion zones, alternate macromolecular conformers (*Turf*) share pockets with partial-occupancy water (*Surf*), mother-liquor cosolvents and detergent micelles shift solvent electron density away from pure water, and water mobility $B(\mathbf{x})$ spans two orders of magnitude from tethered clefts to open channels.

Building directly on `phenix.refine`'s user-supplied `FPART / PHIPART` solvent framework, **surfNturf** extends the continuum mask with a fast, analytically differentiable, space-group-exact hydration and solvent architecture trained once on explicit-water crystal MD and transferable in seconds to any single-conformer, multi-altloc, or multi-model crystal structure — with **zero MD simulation required at application time**.

![From the Shrunken Continuum Mask to Structured Crystal Hydration](docs/flat_vs_surfnturf.svg)

---

## Physical Architecture (*Surf* & *Turf*)

Given any crystallographic structure (single-conformer, `A/B`, heterogeneous multi-altloc PDB/mmCIF, or a directory of `m*.pdb` conformers from an external linear-programming untangler such as Passmore's `Untangler`), **surfNturf** evaluates seven physically coupled layers on the exact crystal Asymmetric Unit (`ASUGrid`):

1. **Conformer Completion — *Turf* (`surfnturf.reconnect` or external `m*.pdb` ensembles):**
   Accepts pre-untangled conformer directories (`m01.pdb .. mNN.pdb`) directly, or expands heterogeneous multi-altloc PDB/mmCIF files on the fly into $M$ (default `32`) sterically compatible complete conformers via a fast Kuhn–Munkres Hungarian + interval-cut heuristic (`surfnturf reconnect`), filtering riding-H ghost altlocs, preserving DNA/disulfide/metal/glycan bonds, and re-bisecting cross-letter amide `H/D` atoms.
2. **10-Class Protonation-Aware Solute–Water PMF + Explicit $sp^2 / sp^3$ Lone Pairs (`182` solute parameters; optional `+Cage` `6` parameters & `+Epol` `3` parameters):**
   Separates explicit polar donor hydrogens (`H_pol` at `1.85 Å`, cationic `H_pos` at `1.78 Å`), nonpolar `C–H` (`H_apol`), anionic carboxylate/coordinating ions (`O_neg`), carbonyl (`O_carb`), hydroxyl/ether/aromatic-acceptor (`O_hyd`), donor `N` / large polar ions (`N_don`), `C_sp2` / `P`, `C_sp3`, and `S_sul` / `Se`—augmented with explicit lone-pair virtual sites at $d_{\text{LP}} = 0.65\text{ \AA}$ (`LP_sp2` at $120^\circ$ on `C=O` / aromatic `N`, `LP_neg` on `COO-`, and tetrahedral `LP_sp3` at $109.47^\circ$ on `OH` and `C–O–C` / `P–O–C` bridges) using $C^2$ cardinal cubic B-splines on `[1.40, 5.60 Å]`. Optional Stage-I `v3` weights (`--weights v3_l2` / `surfnturf train --v3`) add `6` $C^1$-tapered rotation-invariant 3D steric groove-caging (`cage_opp`, `cage_3d`) and narrow $\cos^6\theta$ collinear donor-H / cationic chelation / lone-pair lobe terms (`use_cage=True`), while screened AMBER-charge crystal electric-field polarization (`+Epol`, `3` parameters) is available via `surfnturf train --epol`.
3. **Grand-Canonical Langmuir Saturation (`1` parameter) + Rosenfeld 0D Cavity Cap (`0` parameters):**
   $$g_1^{(m)}(\mathbf{x}) = \frac{1}{\alpha}\,\sigma\!\left(\ln\frac{\alpha}{1-\alpha} - U_0^{(m)}(\mathbf{x})\right)$$
   Multi-tethered groove waters cooperate multiplicatively while a parameter-free Rosenfeld 0D exclusion cavity cap ($r_{\text{cav}} = 1.30\text{ \AA}$, diameter $2.60\text{ \AA} < d_{\text{OO},\min}$, conditional on open-conformer fraction $f_{\text{eff}}(\mathbf{x}) \in (0.15, 1.0]$ when `use_cond_oz=True`) enforces $\le 1$ water molecule (`~10 e`) per exclusion sphere.
4. **4-Step Tetrahedral ($109.47^\circ$) Ornstein–Zernike Closure (`9` parameters) & Acceptor Water-H Polarization (`27` parameters):**
   Iterates $K = 4$ damped self-consistent steps combining 5 radial Gaussian shells (`1.25..4.50 Å`; physical hard-core depletion moat $v_{\text{oz}}[1.25, 1.90\text{ \AA}] \ge 0$ and attractive H-bond shell $v_{\text{oz}}[2.80\text{ \AA}] \le 0$ enforced when `oz_phys_bounds=True`) and exact spherical-harmonic ($l = 0, 1, 2$) Stillinger–Weber / mW 3-body tetrahedral coordination on the `2.80 Å` H-bond shell ($\bar{g}_O(\infty) \equiv 1.000$), resolving 1- and 2-tethered ordered waters alongside a strictly zero-net-charge (`f_H(0) = 0`) acceptor-directed water-hydrogen polarization term.
5. **Exact `IT92` `(O + 2H)` Rendering, Optional Intrinsic Pinning Mobility $B_{\text{intr}}(\mathbf{x})$ (`3` parameters), Discrete Divot Condensation (`condense.py`), 3D Mobility $B(\mathbf{x})$, Vacuum-Exact `haze(x)`, and Sparse `PeakDict` / `WatershedDivotDict`:**
   * Renders molecular water number density into electron density (`e/Å³`) with International Tables `IT92` oxygen + orientational `2H` (`r_OH = 0.9572 Å`) form factors (plus optional coordinate-only intrinsic site thermal mobility $B_{\text{intr}}(\mathbf{x}; \boldsymbol{\psi}_B)$ in `v3_l2`/`v3_kl`, composed coherently inside `MultiBRenderer` as $B_{\text{tot}} = B_{\text{mob}} + B_{\text{intr}}$), trained strictly at $k_{\text{box}} \equiv 1$ with unit-cell $F_{000,\text{solv}}$ anchoring (`lam_f000 = 0.25`) and optional zero-DC high-pass Fourier contrast weighting (`sigma_hp = 1.15 Å`, `lam_hp = 0.0` for `l2`/`v3_l2`, `0.10` for `v3_kl`).
   * **`surfnturf.condense` (`--condense on`, `--divots-pdb out.pdb`)**: Optional coordinate-driven 2-pass discrete water-bead nucleator & `F000`-exact basin condenser (strict `d_OO >= 2.65 Å` crystal-symmetric hard-core, `0.50 Å` special-position snapping, post-polish `< 2.20 Å` macromolecular clash rejection with automatic open-conformer `altloc` assignment, `2.80 Å` Pass-2 H-bond network bridging, and 3D Cartesian potential Hessian stiffness gate $\lambda_{\text{iso}}$), outputting condensed `IT92 (O + 2H)` solvent maps, `<out>_residual_bulk.ccp4` drained-continuum maps, and crystallographic `HOH` coordinate PDBs.
   * **`surfnturf.bmob`**: Renders spatially varying water mobility $B(\mathbf{x}) \in [0.625, 2560]\text{ \AA}^2$ via a `13`-level Catmull–Rom partition-of-unity basis on $\ln B$, refined against `90% work_train` $|F_{\text{obs}}|$ under strict pure-water `--kmask-mode fixed_one` ($k_{\text{mask}} \equiv 1$, default across all modes including `--mode joint` with $F_{000,\text{solv}}$ conservation, eliminating gauge collinearity between $B(\mathbf{x})$ and per-shell $k_{\text{mask}}(s)$) or `--kmask-mode global_scalar` ($k_{\text{bulk}} = \rho_{\text{mother}} / \rho_{\text{water}} \in [0.65, 1.50]$ for non-water mother liquors).
   * **`surfnturf.divot` & `surfnturf score-k1`**: Captures crystal-specific interstitial cavities, cryoprotectant/ion pockets, and sub-voxel hydration peaks from exact `e/Å³` work-set `mFo - DFc` maps via source-normalized `1.0000×` $F_{000}$-conserving two-width solvent redistribution (`VacuumConservingHazeField`, `--arm haze` / `--arm haze_peak`, preserving exact `0.0000` protein-core vacuum to `< 1e-13` without `softplus` floor offsets), continuous-coordinate `IT92` peaks (`ContinuousPeakDict`), Bader steepest-ascent basins (`WatershedDivotDict`), or wall-clamped mass-conserving transport (`W_mc`), locking `--k-solv-mode fixed_one` with strict blind hyperparameter selection on unseen `5% work_val` (`5% R-free` untouched). Paired with `surfnturf score-k1` (`ReciprocalTarget.eval_unscaled_k1`) to evaluate any solvent map or `FPART` MTZ under strict $k_{\text{mask}} \equiv 1.000$ + work-set per-bin $k_{\text{iso}}(s)\,k_{\text{aniso}}(\mathbf{h})$—avoiding both the $(1 - g(0))\langle\rho_{\text{solv}}\rangle$ differential protein-core vacuum pedestal and the Argand-plane phase rotation ($\Delta\phi$ up to `2°–6°` + centric $180^\circ$ flips) induced whenever per-bin $k_{\text{mask}}(s) \neq 1$ rescales $F_{\text{mask}}(\mathbf{h})$ relative to $F_{\text{calc}}(\mathbf{h})$ (see [PHYSICAL_PRINCIPLES.md §12](PHYSICAL_PRINCIPLES.md#12-the-solvent-vacuum-offset--k_masks-phase-shift-defect)).
6. **Differentiable Chemical Feedback (`surfnturf.chemfit` / `surfnturf fit-chem`):**
   Adapts 6 physical mother-liquor environment knobs (`anionic_well`, `neutral_acc_well`, `donor_well`, `apolar_contrast`, `pocket_activity`, `network_coop`) alongside continuous soft-Boltzmann posteriors over discrete chemical/tautomer/rotamer states (`ASN/GLN` $180^\circ$ flips, `HIS` `HID/HIE/HIP+`, `ASP/GLU` `COO-/COOH`, and `SER/THR/TYR` `-OH` rotamers) via sparse `ASU` feature deltas + analytical `IT92` $\Delta F_{\text{calc}}(\mathbf{h})$, fitted strictly on `90% work_train` and gated on unseen `5% work_val` (`5% R-free` never read).
7. **Amphiphilic Detergent Micelle / Lipid-Belt Model (`surfnturf.micelle` / `surfnturf fit-micelle`):**
   Automatically detects transmembrane hydrophobic belts and 12-sector azimuthal central aqueous pores (`detect_transmembrane_belt`) from coordinates alone, carving a smooth $C^\infty$ 3-zone partition of unity (low-density aliphatic tail core + high-density polar headgroup collar + structured aqueous `surfNturf` inside central pores and crystal channels) gated against a `1`-scalar `aqueous_blur` baseline on unseen `5% work_val`.

Every layer has **exact hand-derived analytical reverse-mode adjoints** (BLAS `DGEMV` + real `rfftn`/`irfftn` Parseval 3D FFTs, verified against central finite differences to `1e-10`–`1e-6` across float64 layers and `< 2e-4` with float32 BLAS feature caching). For full mathematical derivations of all layers, see [PHYSICAL_PRINCIPLES.md](PHYSICAL_PRINCIPLES.md).

---

## Installation

`surfNturf` requires Python `>= 3.9` with `numpy`, `scipy`, and `gemmi` (all pre-installed in modern Phenix `2.x` and CCP4 `9` Python environments):

```bash
git clone https://github.com/jmholton/surfNturf.git
cd surfNturf
pip install -e .
```

On read-only synchrotron/cluster installations (`phenix.python` or `ccp4-python`), `surfNturf` also runs **directly from the git checkout without `pip install`**:

```bash
phenix.python -m surfnturf --help
phenix.python -m surfnturf test
```

### Compute Backends (`python` Reference, `C + OpenMP`, and `CUDA + cuFFT`)

The portable pure-Python (`numpy` + `scipy` + `gemmi`) implementation is always available as the canonical reference (`--backend python`). When `gcc`/`clang` or `nvcc` + a CUDA GPU are present, `surfNturf` automatically compiles and caches zero-dependency native shared libraries (`surfnturf/_csrc/accel_omp.c` and `surfnturf/_csrc/accel_cuda.cu`, loaded via `ctypes` directly inside `phenix.python` with no `torch` or `cupy` requirement):

```bash
surfnturf backends                                  # inspect available/active backends, OpenMP threads, & GPU
surfnturf --backend python predict model.pdb out/s  # portable Python reference
surfnturf --backend omp    predict model.pdb out/s  # C99 + OpenMP multi-core CPU backend
surfnturf --backend cuda   predict model.pdb out/s  # IEEE-754 float64 CUDA + cuFFT GPU backend
SURFNTURF_BACKEND=omp surfnturf fit-bmob ...        # environment-variable selection (default: auto)
```

---

## Quickstart

### 1. Zero-MD Hydration Maps & `FPART/PHIPART` Structure Factors
Predict de-blurred water oxygen relative probability (`_want.ccp4`), steric exclusion (`_cannot.ccp4` in `[0, 1]`), rendered total solvent density (`_solvent.ccp4` in `e/Å³`), ordered-water-displaced bulk solvent (`_bulk.ccp4`), and reciprocal-space `FPART/PHIPART` structure factors (`_fpart.mtz`):

```bash
# Onto the exact Miller indices of an experimental diffraction MTZ:
surfnturf predict model.pdb out/solv --hkl refme.mtz

# Or from a directory of Untangler / ensemble member PDBs (m01.pdb .. m32.pdb):
surfnturf predict untangled_members/ out/solv --hkl refme.mtz

# Or directly via phenix.python without pip install:
phenix.python -m surfnturf predict model.pdb out/solv hkl=refme.mtz B=5.0

# Dry prediction (ignoring any existing HOH records in model.pdb):
surfnturf predict model.pdb out/solv_dry --hkl refme.mtz --ignore-waters

# With zero-shot 6-parameter physical 3D mobility B(x):
surfnturf predict model.pdb out/solv_phys --hkl refme.mtz --bmob dry_a4 --ignore-waters

# Coordinate-only discrete hydration divot condensation + predicted crystallographic HOH PDB:
surfnturf predict model.pdb out/solv_cond --hkl refme.mtz --condense on --divots-pdb out/pred_divots.pdb --ignore-waters

# Place explicit HOH atoms (enforcing altloc_tether + Refmac occ-sum <= 0.99 compatibility & preserving a-z altlocs) + displaced FPART:
surfnturf place-waters model.pdb out/pw --hkl refme.mtz --weights v3_kl --bmob wet_b5b
```

Use the resulting `out/solv_fpart.mtz` in `phenix.refine` (user bulk-solvent build):

```bash
phenix.refine model.pdb refme.mtz \
  refinement.input.bulk_solvent_map.file_name=out/solv_fpart.mtz \
  refinement.input.bulk_solvent_map.amplitudes_label=FPART \
  refinement.input.bulk_solvent_map.phases_label=PHIPART
```

### 2. Heuristic Multi-Altloc Conformer Reconnection (`surfnturf reconnect`)
Expand a heterogeneous multi-altloc PDB/mmCIF into `32` clash-free reconnected conformer PDBs (`m01.pdb .. m32.pdb`):

```bash
surfnturf reconnect model_multialt.pdb out/members --nconf 32
```

### 3. Work-Set X-Ray Mobility $B(\mathbf{x})$ & Sparse Peak/Divot Refinement
First export a 0-cycle `*_f_model.mtz` from `phenix.refine` with `output.export_final_f_model=True` (providing `FOBS`, `R_FREE_FLAGS`, `FCALC`, `PHIFCALC`, `FMASK`, `PHIFMASK`, `FMODEL`, `PHIFMODEL`, `K_MASK`, and `K_ISOTROPIC`/`K_ANISOTROPIC`). All X-ray fitting commands (`fit-bmob`, `fit-divot`, `fit-chem`, `fit-micelle`) share a deterministic symmetry-invariant `90% work_train / 5% work_val / 5% R-free` split (supporting `0..19` CCP4, `0/1`, SHELX `-1/1`, or `--free-flag-value`), automatically complete missing riding hydrogens across protein & nucleic-acid PDBs, scale spatial `B(x)` smoothing with resolution (`--fwhm auto` $\to 3.2\text{ \AA}$ for $d_{\min} \le 1.0\text{ \AA}$, $\max(3.2\text{ \AA}, 3.5\,d_{\min})$ at lower resolution), and gate stage complexity strictly on unseen `5% work_val` (the R-free test set is never touched):

```bash
# Blind work_val-gated 3D water mobility B(x) on 90% work_train |Fo| (default --mode auto, strict pure-water k_mask = 1):
surfnturf fit-bmob --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --out out/bmob

# For high-salt / PEG / cryoprotectant mother liquors (floating k_bulk on work_train + optional input-FMASK fallback):
surfnturf fit-bmob --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --out out/bmob_ml --kmask-mode global_scalar --fallback-fmodel

# Or joint 3D water mobility B(x) + PMF refinement on work_train |Fo| (strict fixed_one + F000 conservation):
surfnturf fit-bmob --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --out out/bmob_joint --mode joint

# Vacuum-exact 1.0000x F000-conserving haze(x) + positive-only PeakDict (0.0000 core, R-free untouched):
surfnturf fit-divot --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --base-ccp4 out/bmob_solvent.ccp4 --out out/haze_peak --arm haze_peak

# Or blind work_val-gated sparse PeakDict + WatershedDivotDict refinement (k_solv = 1, protein core masked, R-free untouched):
surfnturf fit-divot --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --base-ccp4 out/bmob_solvent.ccp4 --out out/hybrid --arm hybrid

# Unconfounded strict k_mask === 1.000 + work-set per-bin k_iso * k_aniso ruler (with 1-scalar k0 control):
surfnturf score-k1 --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --fpart-mtz out/hybrid_fpart.mtz
```

### 4. Unit-Scale Crystallographic Refinement (`surfnturf refine` & `surfnturf phenix-k1`)
Standard `phenix.refine` (`mode=fast`) refits `k_mask(s)` independently in every resolution bin—down-scaling high-angle solvent (`k_mask = 0.38–0.75`), manufacturing fake `+12σ` positive `mFo - DFc` peaks at accurate multi-tethered hydration sites (`HOH 108`), rotating model phases, and introducing a `(1 - g(0))<ρ_solv>` protein-core vacuum pedestal whenever low-angle `k_mask ≠ 1` (while stock `mode=slow fix_k_sol=1.0 fix_b_sol=0.0` discards Phenix's per-bin `k_isotropic(s)` envelope, costing `~0.7%–1.1%` in `R_free`).

`surfnturf refine` and `surfnturf phenix-k1` ([surfnturf/phenix_k1.py](surfnturf/phenix_k1.py), [surfnturf/refine.py](surfnturf/refine.py)) work across **both Phenix `1.21rc1`/`1.21` (Python 2.7) and Phenix `2.x` (Python 3)**, locking `K_MASK(h) === 1.000000` across all reflections in memory **only when a user `bulk_solvent_map.file_name` is supplied** (leaving Phenix's flat `0/1` mask floating otherwise)—**retaining full `mode=fast` per-bin `k_isotropic(s) * k_anisotropic(h)` scaling**, tying Babinet-collinear ultra-low-angle `k_iso` bins (`d > 6.0 Å`) smoothly to the Wilson `k_isotropic_exp(s)` curve (`--low-res-kiso-dcut 6.0`), and optionally suppressing `apply_back_trace` ADP gauge drift and `update_f_part1` negative-blob injection (`--keep-adp-back-trace` / `--keep-f-part1` to retain stock behavior)—without modifying system Phenix installations on disk (a standalone patch for `phenix_user_solvent` is also provided in [patches/phenix_user_solvent_fix_kmask.patch](patches/phenix_user_solvent_fix_kmask.patch); when evaluating stock floating-`k_mask` `*_f_model.mtz` files, `surfnturf score-k1` also reports the resulting `(1 - bin1 k_mask) * <ρ_solv>` core vacuum pedestal directly):

```bash
# Coupled outer-loop surfNturf solvent (fit on 90% work_train, gated on 5% work_val) + unit-scale phenix.refine:
surfnturf refine model.pdb refme.mtz --out-prefix out/ref_k1 \
  --solvent-mode haze_peak --rounds 2 --macro-cycles 3 \
  --strategy "individual_sites+occupancies"

# Or drop-in phenix.refine pass-through with any precomputed calibrated FPART/PHIPART MTZ:
surfnturf phenix-k1 --fix-k-mask 1.0 -- model.pdb refme.mtz \
  refinement.input.bulk_solvent_map.file_name=out/haze_peak_fpart.mtz \
  refinement.main.number_of_macro_cycles=3 \
  refinement.refine.strategy="individual_sites+occupancies" \
  output.export_final_f_model=True output.prefix=out/ref_k1
```

### 5. Differentiable Chemical Feedback & Amphiphilic Detergent Micelles
```bash
# Blind work_val-gated mother-liquor adaptation + ASN/GLN flip, HIS tautomer, ASP/GLU protonation & -OH rotamer inference:
surfnturf fit-chem --pdb model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --out out/chem --out-pdb out/model_chem.pdb

# Blind work_val-gated transmembrane detergent-micelle / lipid-belt model (preserves aqueous central pores; auto-skips soluble proteins):
surfnturf fit-micelle --pdb membrane_model.pdb --fmodel-mtz score_001_f_model.mtz --data-mtz refme.mtz --out out/micelle
```

### 6. Python API

```python
import surfnturf

cell, sg, grid, members, want_3d, cannot_3d, solv_3d = surfnturf.predict_maps_for_target(
    "model.pdb", weights="l2", B_map=5.0, grid_spacing=0.45, nconf=32
)
surfnturf.write_ccp4("solvent.ccp4", solv_3d, cell, sg)
surfnturf.write_fpart_mtz_to_dmin(solv_3d, cell, sg, dmin=1.0, out_mtz_path="solvent_fpart.mtz")
```

---

## Benchmarks

All `v0.3.0` benchmarks below are computed at `nconf = 32` under one identical scripted crystallographic & real-space ruler ([benchmarks/run_v030_benchmark.py](benchmarks/run_v030_benchmark.py) $\to$ [benchmarks/v030_benchmark_results.json](benchmarks/v030_benchmark_results.json)). Headline X-ray rows quote the **default `l2` weights** (`219` parameters, `pmf_v2_l2.npz`, selected strictly without `R-free` leakage because `219`-parameter `l2` leads `228`-parameter `v3_l2` on blind `work_val` and held-out `R_free` across `1aho` `DRY`, `8C5N` `hybrid`, and `9ARN`), while `228`-parameter Stage-I `Cage + CondOZ + PhysBounds + B_intr` weights remain bundled as `--weights v3_l2` (`pmf_v3_l2.npz`, `lam_f000 = 0.25`, `lam_hp = 0.0`) and `--weights v3_kl` (`pmf_v3_kl.npz`, `lam_f000 = 0.25`, `lam_hp = 0.10`, `sigma_hp = 1.15 Å`), alongside `kl` (`pmf_v2_kl.npz`) and `v1_l2` / `v1_kl` (`173` parameters):

1. **Zero-shot MD hydration, `150`-divot real-space recovery, & beamstop $F_{000}$ conservation (`1aho` pure-MD `hurry` trajectories & `150` hydration divots, `nconf = 32`):**
   * Across the 4 pure-MD `hurry` trajectories (`longcalm`, `b5`, `k1B`, `longconv`), default `l2` achieves `CC = 0.8455 / 0.8880 / 0.7856 / 0.9182` (`RMSE = 0.1477 / 0.1154 / 0.1921 / 0.0841 e/Å³`, unit-cell `F000` ratio `1.036×–1.072×`), while `--weights v3_l2` (`228`p) improves correlation across **all 4** trajectories (`CC = 0.8568 / 0.8949 / 0.8054 / 0.9239`, `RMSE = 0.1427 / 0.1121 / 0.1844 / 0.0818 e/Å³`, `F000` ratio `1.029×–1.081×`; `v3_kl`: `0.992×–1.039×`).
   * On `1aho` `(192,144,256)` (`0` X-ray data, `0` MD at inference; `MD2019` `mean = 0.13575 e/Å³`, `+924.9 e/ASU` ordered excess), default `l2` achieves `CC = 0.8546` (`mean = 0.13920 e/Å³`) with `90/150 (60.0%)` continuous `r <= 0.80 Å` divot recall and **`115/150 (76.7%)`** under `--bmob dry_a4 --condense on` (`max = 5.29 e/Å³`, median bead `B_iso = 9.26 Å²`). With `--weights v3_l2`, continuous recall rises to **`99/150 (66.0%)`** (`CC = 0.8577`, `+923.6 e/ASU`) and `--condense on` reaches **`121/150 (80.7%)`** (`median peak = 1.84 e/Å³`), including **`54/64 (84.4%)`** altloc-clashing pockets, **`11/18 (61.1%)`** pure second-shell bridged sites, and **`51/68 (75.0%)`** unrestrained divots—with `0` blank-altloc heavy-atom clashes `< 2.20 Å`, `0` untagged altloc clashes, and `0` voxels `> 0.10 e/Å³` within `0.80 Å` of obligate heavy atoms.
2. **Ground-truth synthetic diffraction benchmark (`MD2019` noise-free `gt_data.mtz` / `gt_truth.mtz`, default `l2`, `nconf = 32`, R-free test set untouched):**
   * Zero-MD `surfNturf` (default `l2`) progresses on `0`-cycle `Phenix` (`R_work / R_free`) from `18.77% / 17.96%` (flat mask, `CC_solv = 0.443`, `E_solv,k1 = 0.963`) → **`13.97% / 13.35%`** (`0`-shot `l2`, `score-k1`: `14.04% / 13.36%`, `CC_solv = 0.816`, `E_solv,k1 = 0.687`) → **`12.91% / 12.47%`** (`fit-bmob`, `CC_solv = 0.848`; `v3_l2`: `12.78% / 12.44%`, `CC_solv = 0.854`) → **`9.42% / 9.35%`** (`+ fit-divot --arm haze_peak`, `CC_solv = 0.933`) → **`7.23% / 8.16%`** (`+ fit-divot --arm hybrid`, `score-k1`: `7.36% / 8.30%`, **`R_true_work / R_true_free = 6.34% / 7.22%`**, `CC_solv = 0.963`, `E_solv,k1 = 0.356`).
3. **Real `1aho` experimental diffraction (`0.96 Å`, `P 21 21 21`, `0`-cycle `phenix.refine` floating & `phenix-k1` locked rulers on `1aho_best_so_far_trimmed.pdb`, default `l2`, `nconf = 32`, `0` MD):**
   * **`DRY` (`0` coordinate waters):** `17.22% / 17.95%` (Phenix flat mask) → **`12.85% / 13.66%`** (`0`-shot `l2`; locked `phenix-k1` `d_cut = 6 Å`: **`13.68%`** `R_free`) → **`11.83% / 13.12%`** (`fit-bmob --mode auto`, strict `k_mask = 1`) or **`11.97% / 13.10%`** (`--mode joint`, bringing floating `k_mask` across all shells to **`0.968–1.050`**; locked `phenix-k1`: `13.20%`) → **`10.32% / 11.83%`** (`+ fit-divot --arm haze_peak`, locked `phenix-k1`: `11.93%`) → **`9.13% / 11.56%`** (`+ fit-divot --arm hybrid`, locked `phenix-k1`: **`11.61%`**).
   * **`WET` (ordered waters displaced):** `14.35% / 15.35%` (Phenix flat mask) → **`11.52% / 12.64%`** (`0`-shot `l2`; locked `phenix-k1` `d_cut = 6 Å`: **`12.61%`**, `-0.03%` vs floating) → **`10.88% / 12.20%`** (`fit-bmob --mode auto`; `v3_l2`: `10.76% / 12.14%`) → **`9.75% / 11.44%`** (`+ fit-divot --arm haze_peak`, locked `phenix-k1`: `11.47%`) → **`8.80% / 11.30%`** (`+ fit-divot --arm hybrid`, locked `phenix-k1`: **`11.40%`**; `v3_l2`: `8.82% / 11.14%`, locked `11.27%`).
4. **Cross-protein, cross-space-group, `2.70 Å`–`0.75 Å` out-of-distribution generalization (`1aho` MD weights frozen, `nconf = 32`):**
   * **`8C5N` (`0.75 Å`, `P 1 21 1`, `161` experimental waters):** Default `l2` places median `1.049 e/Å³` (`65.8% > 0.8 e/Å³`) on deposited `HOH` (`--divots-pdb`: `69.6%` recall within `1.2 Å`, `68.0%` top-50 precision at `1.0 Å`; `--weights v3_l2 --condense on`: **`1.407 e/Å³`**, `74.5% > 0.8 e/Å³`, `72.7%` recall). `DRY` `R_work / R_free` (default `l2`) drops `21.22% / 21.71%` (flat) → **`19.14% / 19.61%`** (`0`-shot; `v3_l2`: `18.98% / 19.42%`) → **`17.69% / 18.59%`** (`fit-bmob`; `v3_l2`: `17.24% / 18.19%`) → **`14.64% / 15.59%`** (`+ haze_peak`) → **`12.99% / 14.27%`** (`+ hybrid`, beating `161`-water `WET` + flat mask `14.60% / 15.51%` with zero coordinate waters); `WET` drops `14.60% / 15.51%` → **`14.05% / 14.99%`** (`0`-shot) → **`13.56% / 14.45%`** (`fit-bmob`) → **`11.73% / 12.92%`** (`+ hybrid`).
   * **`3QUE` (`2.70 Å`, `P 63 2 2`) & `9ARN` (`1.41 Å`, `H 3 2`):** On `3QUE`, default `l2` gives `DRY fit-bmob` `22.55% / 29.94%` (`r_val = 21.91%`), while `--weights v3_l2` raises median predicted `HOH` density from `0.806` to **`1.213 e/Å³`** (`1.422 e/Å³` condensed, `64.3% > 0.8 e/Å³`) and improves `DRY fit-bmob` to **`22.27% / 29.44%`** (`WET fit-bmob`: `21.81% / 29.62%`). On `9ARN`, default `l2` drops `DRY` `29.18% / 34.01%` (flat) → **`28.56% / 32.57%`** (`fit-bmob`) and `WET` `31.37%` (`0`-shot) → **`30.68%`** (`fit-bmob`), while `--weights v3_l2 --condense on` recalls **`76.3%`** of `38` crystallographic waters within `1.2 Å` (`30.0%` top-50 precision).
5. **Blind chemical feedback (`fit-chem`) & amphiphilic micelle modelling (`fit-micelle`) (`5% R-free` untouched):**
   * **`fit-chem` across `2.70 Å`–`0.75 Å` experimental data:** On room-temperature `3QUE` (`2.70 Å`, `PEG 4000 + 50 mM BOG`), blind `work_val` rejects per-site degrees of freedom and selects `stage = env`, improving `0`-cycle `DRY` `R_work / R_free` from `22.12% / 29.17%` to **`21.77% / 28.83%`** (`WET`: `21.70% / 29.18%` → **`21.47% / 28.92%`**). On `1aho` (`0.96 Å`, `MPD + CaCl2`), `DRY` `stage = env` improves `12.93% / 13.95%` → **`12.73% / 13.77%`** (`> 5 Å` `R_free` `-1.01%`) while `WET` gates cleanly to `base`. On sub-atomic `8C5N` (`0.75 Å`), `work_val` selects `stage = joint` (`18.59%` → **`18.36%`** `R_free`), identifying `13` high-posterior chemical states (`GLN62` $180^\circ$ flip, `HIS186` `HID → HIE`, protonated `ASP196` `COOH`, and `10` `-OH` rotamers).
   * **`fit-micelle` specificity & transmembrane $\beta$-barrel recovery:** `detect_transmembrane_belt` rejects soluble crystals from coordinates alone (`1aho`, `8C5N`, and cytosolic p38 $\alpha$ kinase `3QUE` co-crystallized with `50 mM BOG` additive), and `work_val` + `aqueous_blur` gates non-micelle transmembrane helix `9ARN` (HIV-1 gp41 in `Li2SO4 + PEG-1500`) to `aqueous_gated` (`0` false-positive micelle overfitting). On an `88`-residue transmembrane $\beta$-barrel in a BOG-like detergent belt (`1.80 Å`, `5% R-free` untouched), `fit-micelle` drops `0`-cycle `Phenix` `R_work / R_free` from `17.81% / 17.03%` (flat mask) and `7.86% / 7.89%` (aqueous `fit-bmob`) to **`4.14% / 4.09%`**, recovering $\rho_{\text{tail}} = 0.264\text{ e/\AA}^3$ and $\rho_{\text{head}} = 0.404\text{ e/\AA}^3$ while preserving structured water inside the central polar lumen.

6. **Multi-macrocycle unit-scale coordinate/occupancy refinement (`surfnturf refine` & `surfnturf phenix-k1`, `1aho` `0.96 Å`, `3` macro-cycles, default `l2`, `nconf = 32`):**
   * **Unit-scale `phenix-k1` (`K_MASK === 1.0000`) + low-angle `k_iso` constraint (`--low-res-kiso-dcut 6.0`):** On `MD2019` + `1aho` (`3` macro-cycles, `individual_sites+occupancies`), stock floating `k_mask` (`mode=fast`) crushes high-angle `k_mask` down to `0.707` (`DRY`) / `0.430` (`WET`), whereas `surfnturf phenix-k1` locks `K_MASK === 1.0000` with per-bin `k_iso * k_aniso` retained and ties Babinet-collinear `d > 6.0 Å` `k_iso` shells (`DRY`: `11.16% / 12.79%`, `R(>10 Å) = 14.34%`, `k_iso(>10 Å) = 0.921` at `d_cut = 0` → **`11.16% / 12.77%`**, `R(>10 Å) = 14.11%`, `k_iso(>10 Å) = 0.942` at `d_cut = 6.0 Å`; `WET`: `10.71% / 12.30%`, `R(>10 Å) = 15.81%` → **`10.70% / 12.28%`**, `R(>10 Å) = 15.57%`, `HOH 108 = +0.14 e/Å³ / +1.05σ`).
   * **Coupled zero-MD `surfnturf refine` (`3` macro-cycles, default `l2`):** Locking `K_MASK === 1.0000` (`d_cut = 6.0 Å`, zero protein-core vacuum pedestal, zero `k_mask` phase skew) prevents high-angle `k_mask` collapse on `WET haze_peak` (`k_mask = 0.460..1.051` floating → **`1.0000`**, `9.61% / 11.70%`, `HOH 108 = -0.02 e/Å³ / -0.21σ`), lowers `DRY hybrid` `R_work` and near-beamstop `R(>10 Å)` (`9.81% / 11.92%`, `R(>10 Å) = 19.30%` floating → **`9.31% / 11.97%`**, `R(>10 Å) = 16.58%`), and outperforms floating `k_mask` on `WET hybrid` (`8.75% / 11.24%` floating → **`8.71% / 11.12%`** `K_MASK === 1.0000`, `HOH 108 = -0.03 e/Å³ / -0.31σ`).

---

## Verification Suite

Run all `82` analytical vs. central finite-difference gradient, pose-pure ensemble superposition, symmetry, $F_{000}$ conservation, discrete divot condensation, explicit `place-waters` lowercase-altloc preservation, vacuum-exact core, end-to-end unit-scale `phenix_k1` refinement, and zero-`R-free`-leakage checks:

```bash
surfnturf test
# or:
pytest
```

## License

MIT License — Copyright (c) 2026 James Holton. See [LICENSE](LICENSE).
