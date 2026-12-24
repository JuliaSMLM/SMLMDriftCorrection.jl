```@meta
CurrentModule = SMLMDriftCorrection
```

# Configuration

The primary interface follows the JuliaSMLM tuple pattern:

```julia
(smld_corrected, info) = driftcorrect(smld, config)
```

where `config` is a [`DriftConfig`](@ref) and `info` is a [`DriftInfo`](@ref).

## Input: DriftConfig

```@docs
DriftConfig
```

### Quality Tiers

The `quality` parameter selects the algorithm complexity:

- **`:fft`** -- Fast cross-correlation of histogram images. No intra-dataset correction. Best for quick previews or very large datasets. It ignores `dataset_mode`.
- **`:singlepass`** (default) -- One pass of entropy-based intra-dataset correction followed by cross-correlation-seeded, entropy-refined inter-dataset alignment. Good balance of speed and accuracy.
- **`:iterative`** -- Iterates intra and inter correction until both parameter changes fall below `convergence_tol` or the entropy cost plateaus (relative improvement of its drift-dependent part < 1e-4, both dataset modes); a pass that raises the entropy ends the loop (continuous mode undoes it; registered mode keeps its shifts between datasets, which the overlap check chose, and its intra models only if they lower the entropy). `max_iterations` is the number of iterations per attempt; a run that has not converged is retried from its current model up to 3 times.

### Dataset Modes

The `dataset_mode` parameter selects the inter-dataset algorithm. In `:iterative`, continuous mode also adds boundary priors to the intra fit. `quality=:fft` ignores `dataset_mode` and uses the registered-style CC passes:

- **`:registered`** (default) -- Datasets are independent acquisitions of the same field of view (e.g., SeqSRM). With two datasets only the second is aligned, against the first. With three or more, every dataset including the reference is aligned against the others; moves within 30 nm of the current shift are damped by (N-1)/N (N = number of datasets) to remove the overcount from updating all datasets at once. Larger moves into another basin are applied in full. Datasets are counted only if they have localizations; an empty dataset is skipped.
- **`:continuous`** -- One long acquisition split into multiple files or chunks. Each inter-chunk shift is measured by cross-correlating consecutive chunks (with endpoint-chaining kept only as a per-boundary fallback), then entropy-refined with continuity regularization.

No tier, `:fft` included, applies a cross-correlation shift with a component over 5 μm. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions). Continuous `:singlepass` and `:iterative` drop such a boundary CC and fall back to endpoint chaining at that boundary without a warning. See [Theory and Workflow](@ref "Theory and Workflow") for the alignment rules.

### Chunking (Continuous Mode)

For long continuous acquisitions, a single polynomial may not capture complex drift. Use `chunk_frames` or `n_chunks` to split each dataset into temporal segments, each modeled independently. Registered mode ignores both with a warning:

```julia
# Split into ~4000-frame chunks: round(n_frames / 4000) equal chunks, the last
# taking the remainder (5999 frames stay one chunk)
config = DriftConfig(dataset_mode=:continuous, chunk_frames=4000)

# Or specify number of chunks
config = DriftConfig(dataset_mode=:continuous, n_chunks=3)
```

Each chunk gets its own polynomial; consecutive chunks are aligned by cross-correlation (endpoint-chaining only as a fallback), which keeps a single mis-fit boundary from propagating down the chain.

### Auto-ROI

When `auto_roi=true`, the algorithm selects a dense rectangular subregion of the field of view for drift estimation, then applies the fitted model to all localizations. This can significantly speed up processing for large datasets while trading some accuracy (~1.4 nm vs ~0.5 nm RMSD in testing). The subregion is used only when it holds localizations of every dataset (every chunk, in chunked continuous mode) wherever in time the dataset has any: over the frames the dataset is observed in, from its first to its last, each twentieth that has localizations must have some in the subregion. The subregion is sized with the degree of the model actually fitted (a warm start's). Otherwise the fitted polynomial would be extrapolated to the other localizations' frames, and the run fits all localizations instead (`info.roi_indices` is then `nothing`).

The ROI size is determined by `σ_loc`, `σ_target`, and `roi_safety_factor`, for each dataset (or chunk): the region holds that many localizations times the number of datasets, and all localizations are used when there are fewer than twice as many:

```julia
config = DriftConfig(auto_roi=true, σ_loc=0.010, σ_target=0.001)
```

The estimated ROI indices are stored in `info.roi_indices`.

### Warm Starting

Pass a previously fitted model to initialize optimization:

```julia
# From a previous correction
(smld1, info1) = driftcorrect(smld1, DriftConfig(degree=2))

# Use as starting point for new data
config2 = DriftConfig(warm_start=info1.model)
(smld2, info2) = driftcorrect(smld2, config2)
```

## Output: DriftInfo

```@docs
DriftInfo
```

### Accessing Results

```julia
(smld_corrected, info) = driftcorrect(smld, DriftConfig())

# Diagnostics
info.converged     # :iterative met its convergence test (always true for :fft and :singlepass); not a measure of quality
info.entropy       # final entropy bound per localization, in nats (lower is sharper); not a sum over localizations
info.elapsed_s     # wall time in seconds
info.iterations    # iterations completed (0 for :fft, 1 for :singlepass)
info.candidates    # every setting tried with its entropy (when a vector of configs was given)
info.residual_correlation  # linear trend of local position with frame number; not a measure of quality
info.history       # entropy after the singlepass start and each kept iteration, per localization in nats (:iterative only; empty otherwise)
info.roi_indices   # indices used for ROI subset (nothing if auto_roi=false, if its region is refused, and for every continuation)
```

### Choosing the Degree and the Chunk Length

Compare settings by the entropy of the corrected data, which `driftcorrect` does when it is given several configs with the same `maxn`:

```julia
configs = [DriftConfig(; dataset_mode=:continuous, degree, chunk_frames)
           for (degree, chunk_frames) in [(1, 0), (2, 0), (3, 0), (2, 5000), (2, 2500), (3, 2500)]]
(smld_corrected, info) = driftcorrect(smld, configs)
info.candidates  # every setting with its entropy; the result is that of the lowest
```

The lowest entropy finds a setting that can follow the drift if the list has one, so include settings with chunks. It does not reject a degree too high for the data, because the entropy goes on falling as the degree rises: list only degrees the number of localizations supports.

### Drift Trajectory

Extract the fitted drift model for plotting:

```julia
traj = drift_trajectory(info.model)
# traj.frames, traj.x, traj.y (and traj.z for 3D)

# Joins the datasets' polynomials end to end, without the inter shifts of later datasets (in
# continuous mode, the shift at each chunk boundary); the default above is the drift that was subtracted
traj = drift_trajectory(info.model; cumulative=true)
```

### Continuation

Pass `DriftInfo` directly to continue iterating from a previous result:

```julia
(smld1, info1) = driftcorrect(smld, DriftConfig(quality=:singlepass))

# Continue with more iterations
(smld2, info2) = driftcorrect(smld, info1; max_iterations=5)
```

Pass the original, uncorrected `smld` with its `info1`. Continuation reuses the original run's `dataset_mode` and chunking, so it also works on chunked continuous results.

## SMLD Alignment

For aligning independent SMLD structures (e.g., multi-color channels or separate acquisitions of the same FOV), use `align_smld` with `AlignConfig`.

### Input: AlignConfig

```@docs
AlignConfig
```

### Output: AlignInfo

```@docs
AlignInfo
```

### Usage

```julia
# Entropy method (default) -- CC initial guess + entropy refinement
(aligned, info) = align_smld([smld_ch1, smld_ch2])
info.shifts  # [zeros(2), [dx, dy]]

# FFT method -- cross-correlation only
(aligned, info) = align_smld(smlds; method=:fft)

# Config struct form
config = AlignConfig(method=:entropy, maxn=100)
(aligned, info) = align_smld(smlds, config)
```

The entropy method regularizes toward the cross-correlation initial guess to prevent optimizer divergence. It does not apply a shift with a component over 5 μm, and warns when the cross-correlation finds one; `method=:fft` applies a shift of any size. Shift alignment works on both 2D and 3D data, threaded across datasets. Use `transform=:affine` for a 2D affine correction; see [`align_smld`](@ref) for requirements. `info.transforms` then holds similarity approximations from the reference to each input (`tx`, `ty` are the translation at the coordinate origin, not the displacement in `info.shifts`), while `info.diagnostic` holds the exact affine coefficients and global shifts.
