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

The `quality` parameter selects the algorithm:

- **`:fft`** -- Fast cross-correlation of histogram images. No intra-dataset correction. Best for quick previews or very large datasets. It ignores `dataset_mode`.
- **`:singlepass`** (default) -- One pass of entropy-based intra-dataset correction followed by cross-correlation-seeded, entropy-refined inter-dataset alignment. Good balance of speed and accuracy.
- **`:iterative`** -- Iterates intra and inter correction until both parameter changes fall below `convergence_tol` or the entropy cost plateaus (relative improvement of its drift-dependent part < 1e-4, both dataset modes); a pass that raises the entropy ends the loop (continuous mode undoes it; registered mode keeps its shifts between datasets, which the overlap check chose, and its intra models only if they lower the entropy). `max_iterations` is the number of iterations per attempt; a run that has not converged is retried from its current model up to 3 times.
- **`:joint`** -- Fits the drift within all datasets and the shifts between them together, on the localizations of all datasets at once. The most accurate tier on sparse data, where a dataset by itself holds too few localizations to show its drift, and usually the fastest that corrects drift within datasets (not where few datasets can be linked to each other). Join the localizations of each blink over frames first ([SMLMFrameConnection.jl](https://github.com/JuliaSMLM/SMLMFrameConnection.jl)): every localization counts as one independent observation. Take out bright places that are fixed on the camera, such as hot pixels: in data with about as few true localizations the fit can follow them instead of the sample. It cuts the datasets into chunks itself (see [Chunking](@ref)). Where the data show no other place for a dataset, it stays where it was measured: with few localizations that hardly return, the answer is close to no correction. `maxn`, `max_iterations` and `convergence_tol` do not apply to it.

### Dataset Modes

The `dataset_mode` parameter selects the inter-dataset algorithm. In `:iterative`, continuous mode also adds boundary priors to the intra fit. In `:joint`, both modes are the same fit; continuous mode adds a pull between the end of the drift of one chunk and the start of the next. `quality=:fft` ignores `dataset_mode` and uses the registered-style CC passes:

- **`:registered`** (default) -- Datasets are independent acquisitions of the same field of view (e.g., SeqSRM). With two datasets only the second is aligned, against the first. With three or more, every dataset including the reference is aligned against the others; moves within 30 nm of the current shift are damped by (N-1)/N (N = number of datasets) to remove the overcount from updating all datasets at once. Larger moves into another basin are applied in full. Datasets are counted only if they have localizations; an empty dataset is skipped.
- **`:continuous`** -- One long acquisition split into multiple files or chunks. Each inter-chunk shift is measured by cross-correlating consecutive chunks (with endpoint-chaining kept only as a per-boundary fallback), then entropy-refined with continuity regularization.

No tier but `:joint` applies a cross-correlation shift with a component over 5 μm; `:joint` takes any that stands out clearly. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions). Continuous `:singlepass` and `:iterative` drop such a boundary CC and fall back to endpoint chaining at that boundary without a warning. See [Theory and Workflow](@ref "Theory and Workflow") for the alignment rules.

### Chunking

A drift that a polynomial of the chosen `degree` cannot follow (for example a line plus one wave over the movie) is not fitted by the closest polynomial: the fit makes as many localizations compact as it can, so the result can be right for part of the movie and tens of nm off for the rest, and in such cases it can be worse than no correction. This concerns above all one long movie at the default settings, which do not chunk. A finished correction is checked for it, with a warning (see [Check of the Corrected Data](@ref)).

For one long movie use `chunk_frames` or `n_chunks`, which split each dataset into temporal segments, each modeled independently. A chunk should hold at least about 500 localizations. Registered mode ignores both with a warning, except with `quality=:joint`.

`quality=:joint` cuts the datasets itself, in both dataset modes, unless one of the two is given: it fits whole datasets, then chunks of about 5000, 2000 and 1000 frames, and takes the shorter ones where they make the corrected localizations more likely by enough for the coefficients that they add. So a stage that settles is followed, and datasets whose few localizations need all their frames to find each other stay whole. Dense data (3000 localizations and more in 1000 frames) are cut into chunks of 1000 frames at once. Trying the lengths takes up to a few times as long as one fit. `n_chunks=1` keeps the datasets whole in any case. In registered mode the drift goes on from chunk to chunk within a dataset, not from one dataset to the next. A bead whose localizations were joined over the whole dataset has one position for all its chunks and is left out of the fit; if the datasets are not held together by molecules, they are fitted whole, with the beads. `info.chunk_frames` says what was chosen.

For the default tier, for example:

```julia
# Split into ~2500-frame chunks: round(n_frames / 2500) equal chunks, the last
# taking the remainder (3749 frames stay one chunk)
config = DriftConfig(dataset_mode=:continuous, chunk_frames=2500)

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
info.converged     # true if convergence criterion met
info.entropy       # final entropy bound per localization, in nats; lower is sharper for the same localizations and maxn, not comparable between data sets
info.elapsed_s     # wall time in seconds
info.iterations    # iterations completed (0 for :fft, 1 for :singlepass)
info.residual_correlation  # position-frame correlation diagnostic (intra_summary, intra_per_dataset, inter)
info.slice_error         # largest shift (μm) of a time slice of the corrected data from the rest
info.slice_error_chance  # the shift (μm) that arises by chance; a warning is logged above 15 nm and twice this
info.slices              # every slice: (dataset, frames, n_locs, x, y)
info.history       # entropy after the singlepass start and each kept iteration, per localization in nats (:iterative only; empty otherwise)
info.roi_indices   # indices used for ROI subset (nothing if auto_roi=false, if its region is refused, and for every continuation)
```

### Localizations the Fit Leaves Out

A localization fit that failed often leaves an uncertainty of `Inf`, `NaN` or 0 (GaussMLE writes `Inf`). The entropy has no value for such a localization, nor for one whose position is not finite. `driftcorrect` and `align_smld` leave them out of the fit, `info.entropy` and the check below, count them in a warning, and apply the correction found to them too, so the output holds the same localizations as the input. Data without a single usable uncertainty, such as the true positions of a simulation, throw an `ArgumentError` in `driftcorrect`, except with `quality=:fft`, which reads none (the reported entropy is then not finite); `align_smld` returns the shift of the cross-correlation for them, with a warning under `method=:entropy`.

### Check of the Corrected Data

Every call of `driftcorrect` ends with a check that uses no drift model. Each dataset, or each chunk, is cut into slices of at least 200 localizations, consecutive in time (up to 8, fewer in very long data), and each slice is compared with all other localizations: its shift, in x and y, is where the position differences pile up. After a right correction all shifts are near zero. For comparison, groups of the same size are spread evenly over all the data; their shifts show what arises by chance. The shift found for each slice is taken off before, and each localization is compared with those outside its own slice, so that drift left in many datasets does not count as chance.

A warning names the worst slice when its shift is over 15 nm and over twice the chance level. When molecules return so rarely that the groups find no partners, the chance level is `NaN` and the warning goes by the 15 nm alone. There are two usual reasons:

- the drift within a dataset is not one the polynomial follows: use chunks, or a higher `degree`;
- the stage jumped: split the data at that frame. A polynomial smooths a jump, in chunks too.

Partners are looked for within 1 μm along x and y. A slice's shift is that of its larger part, so a jump near the edge of a slice can go unseen, and so can a short part of each dataset, as where the stage settles within its first frames. A dataset or chunk with fewer than 200 localizations gives no slice, and a second warning says so: a drift fitted to so few can be wrong by micrometers without another sign. A slice counts as shifted by more than 50 nm only where that shift explains the data clearly better than no shift does. Where molecules seldom return, a few pairs of neighbors can otherwise look like a shift after a right correction. Slices for which the data cannot tell are named in a warning of their own: too few of their molecules are seen again, or they lie farther off. The correction can then be right or wrong. The same is said where the farthest slice lies more than 30 nm off, but chance alone puts parts of the data more than half as far. `slice_error` is `NaN` where the data give no two slices, or fewer than half of them find partners. With `quality=:fft`, which corrects no drift within a dataset, the warning says that instead. In 3D the check covers x and y, not z.

Registered datasets get a check of their shifts too: a warning says when a dataset brings no more of its sites within 30 nm of the other datasets than chance does. Its molecules then hardly return in the others and no shared beads were found, joined over frames or not, so nothing in the data shows that its shift is right.

### Drift Trajectory

Extract the fitted drift model for plotting:

```julia
traj = drift_trajectory(info.model)
# traj.frames, traj.x, traj.y (and traj.z for 3D)

# Joins the datasets' polynomials end to end and leaves out the inter shifts (in continuous
# mode, the shift at each chunk boundary); the default above is the fitted drift, inter + intra
traj = drift_trajectory(info.model; cumulative=true)
```

### Apply the Drift to Other Localizations

The drift found corrects any localizations with the same dataset and frame numbers, for example those left out of the fit. `others` needs the `n_frames` and `n_datasets` of the fitted data:

```julia
others_corrected = SMLMDriftCorrection.correctdrift(others, info)
```

Pass `info`, not `info.model`: after a run with chunks the model is numbered by chunks, and `info` knows how the datasets were cut.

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

The shift is searched by three cross-correlations: of all localizations, of at most 4 per histogram bin, and of one per bin. The first finds a few fiducial beads, seen in every frame, among thousands of molecules that each SMLD has of its own. A bright spot that only one of the SMLDs has captures it; the second and third then find the shared molecules. Each of the three shifts is judged by the sites it brings within 30 nm of a site of the reference, a site counting once however often it was localized: how many shifts of the field would match as many by chance? This is asked for all sites and for those seen more than 10, 30, 100, 300 and 1000 times, and the shift with the smallest number is taken. `method=:entropy` refines it on the sites that gave this number, which with beads are the beads.

Where the localizations of each blink were joined over frames first (SMLMFrameConnection), a bead that is always on is a single localization, and no correlation of counts finds it. Its uncertainty still tells it from a molecule: if the shift found is in doubt, the localizations worth more than 10, 30, 100, 300 and 1000 usual ones (the median variance over their own) are compared by themselves. All differences between one of an SMLD and one of the reference are formed, and the shift where most of them lie is judged by the same number; what chance gives is counted from the pairs up to 1 μm beside that shift, because bright spots that lie in groups, as in one cell, meet more often than spots spread over the field.

A warning says when chance alone explains the matches (more than 0.05 such shifts are expected). The shift can then be wrong by micrometers. A single shared bead is found, with this warning: nothing in the data tells it from two spots that are not the same. In 248 simulated pairs of channels of 31 kinds, with shared molecules, shared beads, bright spots of their own, or nothing in common, no shift more than 100 nm off came without it.
