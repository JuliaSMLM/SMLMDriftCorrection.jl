# SMLMDriftCorrection

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaSMLM.github.io/SMLMDriftCorrection.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaSMLM.github.io/SMLMDriftCorrection.jl/dev)
[![Build Status](https://github.com/JuliaSMLM/SMLMDriftCorrection.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaSMLM/SMLMDriftCorrection.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/JuliaSMLM/SMLMDriftCorrection.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaSMLM/SMLMDriftCorrection.jl)

Fiducial-free drift correction for single-molecule localization microscopy (SMLM): correcting both intra-dataset drift (within each acquisition) and inter-dataset drift (between acquisitions) using entropy minimization with Legendre polynomial models. Works on 2D and 3D localization data. All distance units are in μm.

## Installation

```julia
using Pkg
Pkg.add("SMLMDriftCorrection")
```

## Quick Start

```julia
using SMLMDriftCorrection

# Default configuration
(smld_corrected, info) = driftcorrect(smld, DriftConfig())

# Custom configuration
config = DriftConfig(quality=:iterative, degree=3, verbose=1)
(smld_corrected, info) = driftcorrect(smld, config)

# Extract drift trajectory for plotting
traj = drift_trajectory(info.model)
# traj.frames, traj.x, traj.y ready for plotting
```

For complete SMLM workflows (detection + fitting + frame-connection + drift correction + rendering), see [SMLMAnalysis.jl](https://github.com/JuliaSMLM/SMLMAnalysis.jl).

## Configuration

`driftcorrect(smld, config::DriftConfig)` is the primary interface. `DriftConfig` is a `@kwdef` struct:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `quality` | `:singlepass` | Quality tier (`:fft`, `:singlepass`, `:iterative`, `:joint`) |
| `degree` | `2` | Legendre polynomial degree for intra-dataset drift. A drift it cannot follow leaves part of the data off (with a warning): chunk one long movie |
| `dataset_mode` | `:registered` | Multi-dataset handling (`:registered` or `:continuous`) |
| `chunk_frames` | `0` | Split datasets into chunks of about N frames (continuous mode; registered mode ignores it with a warning). `:joint` chooses the length itself, in both modes |
| `n_chunks` | `0` | Alternative: number of chunks per dataset |
| `maxn` | `100` | Maximum neighbors for entropy calculation |
| `max_iterations` | `10` | Iterations per attempt for `:iterative` mode; a run that has not converged is retried from its current model up to 3 times |
| `convergence_tol` | `0.001` | Convergence tolerance (μm) for `:iterative` mode |
| `warm_start` | `nothing` | Previous `info.model` for warm starting |
| `auto_roi` | `false` | Use dense ROI subset for faster estimation |
| `verbose` | `0` | Verbosity (0=quiet, 1=info, 2=debug) |

```julia
# Config struct (preferred - reusable, composable)
config = DriftConfig(quality=:iterative, degree=3, verbose=1)
(smld_corrected, info) = driftcorrect(smld, config)

# Keyword convenience form also supported
(smld_corrected, info) = driftcorrect(smld; quality=:iterative, degree=3, verbose=1)
```

**Quality tier guidance:** `:singlepass` works well for most data. Use `:fft` for fast previews (about 2 to 4 times faster; it corrects shifts between datasets, not the drift within one). Use `:iterative` when maximum accuracy is needed (iterates intra↔inter until convergence). Use `:joint` for sparse data: it fits the drift within all datasets and the shifts between them together, and is usually faster than `:singlepass`. Join the localizations of each blink over frames first ([SMLMFrameConnection.jl](https://github.com/JuliaSMLM/SMLMFrameConnection.jl)), and take out bright places that are fixed on the camera, such as hot pixels: in sparse data the fit can follow them.

**Dataset mode guidance:** Use `:registered` (default) when datasets are independent acquisitions of the same FOV. Use `:continuous` when data is one long acquisition, in one file or split across files, with `chunk_frames` or `n_chunks` for a long one (at least about 500 localizations per chunk). The two modes run different inter-dataset algorithms; `quality=:fft` ignores `dataset_mode`.

## Output Format

`driftcorrect()` returns `(smld_corrected::SMLD, info::DriftInfo)`.

| Output | Description |
|--------|-------------|
| `smld_corrected` | Drift-corrected localizations (main output) |
| `info.model` | Fitted `LegendrePolynomial` drift model |
| `info.elapsed_s` | Wall time (seconds) |
| `info.backend` | Computation backend (`:cpu`) |
| `info.iterations` | Iterations completed (0 for `:fft`, 1 for `:singlepass`, repeats of the last climb for `:joint`) |
| `info.converged` | Whether convergence was achieved |
| `info.entropy` | Final entropy bound per localization, in nats (lower is sharper for the same localizations and `maxn`; not comparable between data sets); already per localization, not a sum over them |
| `info.history` | Entropy after the singlepass start and after each kept iteration, each per localization in nats like `info.entropy` (`:iterative` only; empty otherwise) |
| `info.residual_correlation` | Position-frame correlation diagnostic on the corrected data (`intra_summary`, `intra_per_dataset`, `inter`); see `position_frame_correlation` below |
| `info.slice_error` | Largest shift (μm) of a time slice of the corrected data from all other localizations; over 15 nm and over twice `info.slice_error_chance` (what arises by chance) logs a warning; `NaN` with too few localizations (a dataset or chunk with fewer than 200 logs a warning too) |
| `info.slices` | Every slice and its shift: `(dataset, frames, n_locs, x, y)` |
| `info.roi_indices` | Indices used for ROI subset (`nothing` if `auto_roi=false`, if `auto_roi`'s region is refused, and for every continuation) |

Localizations with a position or uncertainty that is not finite, or an uncertainty of 0 (failed localization fits), are left out of the fit, counted in a warning, and moved by the correction found like the others.

## Algorithm Pipeline

1. **Intra-dataset**: For each dataset, fit Legendre polynomial drift over time via entropy minimization with adaptive KDTree neighbor rebuilding (threaded across datasets)
2. **Inter-dataset**: Align datasets using constant shifts. Registered mode uses a cross-correlation seed, entropy refinement, and an overlap arbiter. With two datasets only the second is aligned, against the first. With three or more, every dataset including the reference is aligned against the others; a move within 30 nm of the current shift is damped by (N-1)/N (N = number of datasets) to remove the overcount from updating all datasets at once. Larger moves into another basin are applied in full. Datasets are counted only if they have localizations; an empty dataset is skipped. Continuous mode aligns consecutive-chunk boundaries by cross-correlation, with endpoint-chaining as a per-boundary fallback.
3. **Iterative** (`:iterative` only): Repeat intra↔inter until the inter+intra parameter changes fall below `convergence_tol` or the entropy cost plateaus (relative improvement of its drift-dependent part < 1e-4, both modes); a pass that raises the entropy ends the loop (continuous mode undoes it; registered mode keeps its shifts between datasets, which the overlap check chose, and its intra models only if they lower the entropy)

`:joint` replaces these steps by one fit of all polynomials and shifts together (see [Theory and Workflow](https://juliasmlm.github.io/SMLMDriftCorrection.jl/stable/theory_workflow/)).

Datasets are aligned on their shared molecules, or on a few fiducial beads (three or more) where no molecule of one dataset returns in another. Beads are found also after the localizations of each blink were joined over frames ([SMLMFrameConnection.jl](https://github.com/JuliaSMLM/SMLMFrameConnection.jl)), if they stay on to the end of each dataset; one that goes dark early puts the shift off by up to half the drift within the dataset. A warning names datasets whose shift chance alone explains.

No tier but `:joint` applies a cross-correlation shift with a component over 5 μm. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions). Continuous `:singlepass` and `:iterative` drop such a boundary CC and fall back to endpoint chaining at that boundary without a warning. See [Theory and Workflow](https://juliasmlm.github.io/SMLMDriftCorrection.jl/stable/theory_workflow/) for the alignment rules.

The Legendre polynomial basis provides better optimization conditioning than standard polynomials because the basis functions are orthogonal over the normalized time domain [-1, 1].

## Aligning Independent SMLDs

`align_smld` aligns a vector of independent SMLD structures to a common reference (the first) using rigid shifts (or, in 2D, an affine transform). `method=:entropy` does not apply a shift with a component over 5 μm and warns when it finds one; `method=:fft` applies any. Use case: aligning separate acquisitions or multi-color channels that image the same FOV.

```julia
using SMLMDriftCorrection

# Entropy method (CC initial guess + entropy refinement, default)
(aligned, info) = align_smld([smld_ch1, smld_ch2]; method=:entropy)
info.shifts  # [zeros(2), [dx, dy]] -- shift applied to each SMLD

# FFT method (cross-correlation only, faster)
(aligned, info) = align_smld([smld_ch1, smld_ch2]; method=:fft)

# Config struct form
config = AlignConfig(method=:entropy, maxn=100, histbinsize=0.05)
(aligned, info) = align_smld(smlds, config)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `:entropy` | `:entropy` (CC + entropy refinement) or `:fft` (CC only) |
| `transform` | `:shift` | `:shift` (2D or 3D translation) or `:affine` (2D affine correction) |
| `maxn` | `100` | Maximum neighbors for entropy calculation |
| `histbinsize` | `0.05` | Histogram bin size (μm) for cross-correlation |
| `verbose` | `0` | Verbosity (0=quiet, 1=info) |

Shift alignment works on both 2D and 3D data; `transform=:affine` is 2D only. Shift alignment is threaded across datasets. The entropy method uses regularization toward the CC result to prevent optimizer divergence. The channels may share many molecules, or only a few fiducial beads (two or more; three where blinks were joined over frames). A warning says when chance alone explains the sites that the shift brings together. See the [`align_smld` API reference](https://juliasmlm.github.io/SMLMDriftCorrection.jl/stable/api/#SMLMDriftCorrection.align_smld) for affine requirements.

| Alignment output | Description |
|------------------|-------------|
| `aligned` | Aligned SMLDs (the first is unchanged) |
| `info.shifts` | Shift of each SMLD (for `:affine`, the displacement at its centroid) |
| `info.transforms` | Shift transforms, or similarity approximations of the affine corrections (`tx`, `ty` are the translation at the coordinate origin, not the displacement in `info.shifts`) |
| `info.diagnostic` | Exact affine coefficients and global shifts for `:affine`; `nothing` for `:shift` |

## Utility Functions

### drift_trajectory
```julia
traj = drift_trajectory(info.model)
traj = drift_trajectory(info.model; cumulative=true)  # polynomials joined end to end, inter shifts left out
```
Extract drift trajectory for plotting. Returns NamedTuple with `frames`, `x`, `y` (and `z` for 3D), `dataset`.

### position_frame_correlation
```julia
diag = position_frame_correlation(smld_corrected; K=20, mode=:intra)  # or mode=:inter
```
Residual-drift diagnostic: correlation of local position residuals with frame number (`:intra`, per dataset) or dataset index (`:inter`). `driftcorrect` stores it in `info.residual_correlation`.

### filter_emitters
```julia
smld_roi = filter_emitters(smld, mask)  # boolean mask or indices
```
Select emitters by boolean mask or index vector. Useful for ROI selection before correction.

### Warm Start / Continuation
```julia
# Warm start from previous model
config = DriftConfig(warm_start=info1.model)
(smld2, info2) = driftcorrect(smld2, config)

# Continue iterating from previous result
(smld2, info2) = driftcorrect(smld, info1; max_iterations=5)
```
Pass the original, uncorrected `smld` with its `info1`. Continuation reuses the original run's `dataset_mode` and chunking, so it also works on chunked continuous results.

## Algorithm References

> Cnossen, J., Cui, T.J., Joo, C. and Smith, C. "Drift correction in localization microscopy using entropy minimization." *Optics Express*, 29(18), 27961-27974, 2021. [DOI: 10.1364/OE.426620](https://doi.org/10.1364/OE.426620)

> Wester, M.J., Schodt, D.J., Mazloom-Farsibaf, H., Fazel, M., Pallikkuth, S. and Lidke, K.A. "Robust, fiducial-free drift correction for super-resolution imaging." *Scientific Reports*, 11, 23672, 2021. [DOI: 10.1038/s41598-021-02850-7](https://doi.org/10.1038/s41598-021-02850-7)

> Schodt, D.J.\*, Wester, M.J.\*, et al. "SMITE: Single Molecule Imaging Toolbox Extraordinaire (MATLAB)." *Journal of Open Source Software*, 8(90), 5563, 2023. [DOI: 10.21105/joss.05563](https://doi.org/10.21105/joss.05563) — MATLAB implementation of this algorithm

## Related Packages

- **[SMLMAnalysis.jl](https://github.com/JuliaSMLM/SMLMAnalysis.jl)** - Complete SMLM workflow (detection + fitting + frame-connection + rendering)
- **[SMLMData.jl](https://github.com/JuliaSMLM/SMLMData.jl)** - Core data types for SMLM
- **[SMLMFrameConnection.jl](https://github.com/JuliaSMLM/SMLMFrameConnection.jl)** - Frame connection (linking blinks across frames)
- **[SMLMSim.jl](https://github.com/JuliaSMLM/SMLMSim.jl)** - SMLM data simulation

## License

MIT License - see [LICENSE](LICENSE) file for details.
