# Main interface for drift correction with progressive quality tiers

"""
    driftcorrect(smld; kwargs...) -> (corrected_smld, info)
    driftcorrect(smld, config::DriftConfig) -> (corrected_smld, info)

Main interface for drift correction. Uses Legendre polynomial model with
entropy-based cost function and adaptive KDTree neighbor building.

# Arguments
- `smld`: SMLD structure containing (X, Y) or (X, Y, Z) localization coordinates (μm)
- `config`: Optional `DriftConfig` struct (alternative to keyword arguments)

# Keyword Arguments
- `quality=:singlepass`: Quality tier (`:fft`, `:singlepass`, `:iterative`)
- `degree=2`: Polynomial degree for intra-dataset drift model
- `dataset_mode=:registered`: selects the inter-dataset algorithm (`quality=:fft` ignores it):
    - `:registered`: datasets are independent acquisitions (CC-primary inter alignment)
    - `:continuous`: one acquisition split into files or chunks (consecutive-chunk CC)
- `chunk_frames=0`: For continuous mode, split each dataset into chunks of this many frames
- `n_chunks=0`: Alternative to chunk_frames - specify number of chunks per dataset
- `maxn=100`: Maximum number of neighbors for entropy calculation
- `max_iterations=10`: Iterations per attempt for `:iterative` mode; a run that has not converged is retried from its current model up to 3 times
- `convergence_tol=0.001`: Convergence tolerance (μm) for `:iterative` mode
- `warm_start=nothing`: Previous model for warm starting optimization. It takes the input's
  frame counts, so its coefficients only seed the fit; datasets the input has beyond the
  model's start at zero. A model of other spatial dimensions throws an `ArgumentError`. With
  `quality=:fft`, which fits no intra drift, its intra polynomials are applied as they are
- `verbose=0`: Verbosity level (0=quiet, 1=info, 2=debug)
- `auto_roi=false`: Set to `true` for faster (but slightly less accurate) estimation using a dense ROI subset
- `σ_loc=0.010`: Typical localization precision (μm) for ROI sizing
- `σ_target=0.001`: Target drift precision (μm) for ROI sizing
- `roi_safety_factor=4.0`: Safety multiplier for required localizations
- `shift_scale=1.0`: Has no effect: no dataset mode reads it (registered mode stopped using
  it as an L2 inter-shift prior in 0.2.7). Kept so existing calls and configs still
  construct; a non-default value logs a warning.

# Quality Tiers
- `:fft`: Fast cross-correlation only (~10x faster, less accurate)
- `:singlepass`: One pass of intra then inter correction (default). Intra is threaded per dataset; registered inter is threaded per dataset (continuous CC seeding is sequential, its refine threaded then sequential)
- `:iterative`: Iterates intra↔inter until both inter and intra parameter changes fall below `convergence_tol`, or the entropy cost plateaus (relative improvement of its drift-dependent part < 1e-4, both dataset modes); a pass that raises the entropy is undone and ends the loop

# Returns
Tuple `(corrected_smld, info)` where `info::DriftInfo` contains:
- `model`: Fitted drift model (LegendrePolynomial)
- `elapsed_s`: Wall time in seconds
- `backend`: Computation backend (`:cpu`)
- `iterations`: Number of iterations completed
- `converged`: Whether convergence was achieved
- `entropy`: Final entropy bound per localization, in nats (lower is sharper)
- `history`: Entropy after the singlepass start and after each kept iteration (`:iterative` only; empty for `:fft` and `:singlepass`)
- `residual_correlation`: Position-frame correlation diagnostic on corrected data; see [`position_frame_correlation`](@ref)

# Errors
A cross-correlation that fails in the FFT logs an `@error` line and stops the call
by rethrowing its original error. No quality tier continues without it. An input
the cross-correlation refuses throws its own error without an `@error` line.
On threaded paths, the original error arrives inside a `TaskFailedException` or
`CompositeException`.

# Example
```julia
# Basic usage
(smld_corrected, info) = driftcorrect(smld)

# Using DriftConfig
config = DriftConfig(; quality=:iterative, degree=3, verbose=1)
(smld_corrected, info) = driftcorrect(smld, config)

# Fast FFT-only mode
(smld_corrected, info) = driftcorrect(smld; quality=:fft)

# Warm start from previous result
(smld1, info1) = driftcorrect(smld1; degree=2)
(smld2, info2) = driftcorrect(smld2; warm_start=info1.model)

# Extract drift trajectory for plotting
traj = drift_trajectory(info.model)
```
"""
function driftcorrect(smld::SMLD;
    quality::Symbol = :singlepass,
    degree::Int = 2,
    dataset_mode::Symbol = :registered,
    chunk_frames::Int = 0,
    n_chunks::Int = 0,
    maxn::Int = 100,
    max_iterations::Int = 10,
    convergence_tol::Float64 = 0.001,
    warm_start::Union{Nothing, AbstractIntraInter} = nothing,
    verbose::Int = 0,
    auto_roi::Bool = false,
    σ_loc::Float64 = 0.010,
    σ_target::Float64 = 0.001,
    roi_safety_factor::Float64 = 4.0,
    shift_scale::Float64 = 1.0)

    config = DriftConfig(; quality, degree, dataset_mode, chunk_frames, n_chunks,
        maxn, max_iterations, convergence_tol, warm_start, verbose,
        auto_roi, σ_loc, σ_target, roi_safety_factor, shift_scale)
    return driftcorrect(smld, config)
end

function driftcorrect(smld::SMLD, config::DriftConfig)
    (; quality, degree, dataset_mode, chunk_frames, n_chunks,
       maxn, max_iterations, convergence_tol, warm_start, verbose,
       auto_roi, σ_loc, σ_target, roi_safety_factor, shift_scale) = config

    t_start = time_ns()

    maxn >= 1 || throw(ArgumentError("maxn must be at least 1 (neighbors per localization), got $maxn"))

    # Validate quality tier
    if quality ∉ (:fft, :singlepass, :iterative)
        error("Unknown quality: $quality. Use :fft, :singlepass, or :iterative")
    end

    # Validate dataset_mode
    if dataset_mode ∉ (:registered, :continuous)
        error("Unknown dataset_mode: $dataset_mode. Use :registered or :continuous")
    end

    # shift_scale is accepted for compatibility but read by no mode (see docstring)
    if shift_scale != 1.0
        @warn("SMLMDriftCorrection: shift_scale=$shift_scale has no effect; no dataset mode " *
              "reads it (registered mode stopped using it as an inter-shift prior in 0.2.7)",
              maxlog=1)
    end

    # Handle chunking for continuous mode
    chunk_info = nothing
    smld_work = smld

    if dataset_mode == :continuous && (chunk_frames > 0 || n_chunks > 0)
        chunk_info = chunk_smld(smld; chunk_frames=chunk_frames, n_chunks=n_chunks)
        smld_work = chunk_info.smld

        if verbose > 0
            @info("SMLMDriftCorrection: chunking into $(chunk_info.n_chunks) chunks per dataset " *
                  "($(chunk_info.frames_per_chunk) frames each, $(smld_work.n_datasets) total chunks)")
        end
    end

    # Frames in each dataset (chunks of one acquisition can differ in length: the last takes
    # the remainder)
    frame_counts = chunk_info === nothing ? fill(smld_work.n_frames, smld_work.n_datasets) :
                                            _chunk_frame_counts(chunk_info)

    # Handle automatic ROI subsampling for faster estimation
    smld_estimation = smld_work
    roi_indices = nothing  # Track which indices were used (nothing if not subsampled)

    if auto_roi
        n_locs_total = length(smld_work.emitters)
        n_locs_required = calculate_n_locs_required(smld_work.n_frames;
            degree=degree, σ_loc=σ_loc, σ_target=σ_target,
            safety_factor=roi_safety_factor)

        # Only subsample if we have significantly more data than needed (2x threshold)
        if n_locs_total > 2 * n_locs_required
            roi = find_dense_roi(smld_work, n_locs_required)
            smld_roi = filter_emitters(smld_work, roi)
            # The fit applies each dataset's polynomial to all its localizations, so the region
            # must hold localizations of each dataset wherever in time it has any; elsewhere the
            # polynomial is extrapolated (a chunk seen by the region in 200 of its 2000 frames
            # put its other localizations 4.4 μm off). Otherwise fit all localizations.
            uncovered = _roi_frame_gaps(smld_work, smld_roi, frame_counts; min_frames = degree + 1)
            if isempty(uncovered)
                roi_indices = roi
                smld_estimation = smld_roi
                if verbose > 0
                    @info("SMLMDriftCorrection: auto_roi selected $(length(roi_indices)) of $n_locs_total locs for estimation")
                end
            else
                @warn("SMLMDriftCorrection: auto_roi not applied: its region leaves frames of dataset(s) " *
                      "$(uncovered) without localizations; fitting all $n_locs_total localizations")
            end
        elseif verbose > 1
            @info("SMLMDriftCorrection: auto_roi not applied (have $n_locs_total, need $n_locs_required)")
        end
    end

    # Create drift model (or use warm start)
    # Model is always created from full smld_work to preserve dataset structure
    if warm_start !== nothing
        warm_start.intra[1].ndims == nDims(smld_work) ||
            throw(ArgumentError("warm_start is $(warm_start.intra[1].ndims)D, the input $(nDims(smld_work))D"))
        driftmodel = _warm_model(warm_start, smld_work)
        if verbose > 0
            @info("SMLMDriftCorrection: using warm start from previous model")
        end
    else
        driftmodel = LegendrePolynomial(smld_work; degree=degree)
    end
    # Each dataset's polynomials span its own frames, so a chunk's end is its last frame, not
    # the longest chunk's. A warm start takes this input's frame counts (it may come from data
    # chunked or framed differently; its coefficients then only seed the fit, and a model from
    # a 300-frame run seeding a 600-frame one threw a DomainError past frame 300).
    _set_frame_counts!(driftmodel, frame_counts)
    driftmodel.n_frames = smld_work.n_frames

    # Preserve warm-started intra coefficients: findintra! otherwise starts them at zero
    skip_init = warm_start !== nothing

    # Dispatch to appropriate quality tier (using ROI-subsampled data for estimation)
    if quality == :fft
        result = _driftcorrect_fft!(driftmodel, smld_estimation, dataset_mode, verbose)
    elseif quality == :singlepass
        result = _driftcorrect_singlepass!(driftmodel, smld_estimation, dataset_mode, maxn, verbose, shift_scale; skip_init=skip_init)
    else  # :iterative
        result = _driftcorrect_iterative!(driftmodel, smld_estimation, dataset_mode, maxn,
                                          max_iterations, convergence_tol, verbose, shift_scale; skip_init=skip_init)
    end

    # (Registered inter alignment is now CC-primary inside the tier — cross-correlation
    # seeds + entropy refines + overlap arbiter — so the old post-hoc CC-rescue is no
    # longer needed; :fft keeps its own pass-3 outlier re-alignment.)

    # Apply corrections to get final SMLD
    smld_corrected = _apply_final_corrections(smld, smld_work, driftmodel, chunk_info, dataset_mode)

    # Compute final entropy
    final_entropy = _compute_entropy(smld_corrected, maxn)

    # Compute residual drift diagnostic (intra + inter)
    _K = min(20, max(1, length(smld_corrected.emitters) ÷ max(1, smld_corrected.n_datasets) - 1))
    _diag_intra = position_frame_correlation(smld_corrected; K=_K, mode=:intra)
    _diag_inter = position_frame_correlation(smld_corrected; K=_K, mode=:inter)
    residual_corr = (
        intra_summary = _diag_intra.summary,
        intra_per_dataset = [(dataset=e.dataset, n_locs=e.n_locs, corr_x=e.corr_x, corr_y=e.corr_y, corr_z=e.corr_z) for e in _diag_intra.per_dataset],
        inter = (corr_x=_diag_inter.corr_x, corr_y=_diag_inter.corr_y, corr_z=_diag_inter.corr_z),
    )

    elapsed_s = (time_ns() - t_start) / 1e9

    info = DriftInfo(;
        model = driftmodel,
        elapsed_s,
        backend = :cpu,
        iterations = result.iterations,
        converged = result.converged,
        entropy = final_entropy,
        history = result.history,
        roi_indices,
        residual_correlation = residual_corr,
        dataset_mode,
        chunk_frames = chunk_info === nothing ? 0 : chunk_frames,
        n_chunks = chunk_info === nothing ? 0 : n_chunks
    )

    return (smld_corrected, info)
end

"""
    driftcorrect(smld, info::DriftInfo; kwargs...) -> (corrected_smld, info)

Continue drift correction from a previous result using the model from `info`.
Pass the original, uncorrected `smld`. Continuation reuses the original run's
`dataset_mode` and chunking, including for chunked continuous results.
Corrections preserve the input's dataset and frame numbering.

# Keyword Arguments
- `dataset_mode=info.dataset_mode`: Dataset mode (`:registered` or `:continuous`)
- `chunk_frames=info.chunk_frames`: Frames per chunk for continuous mode
- `n_chunks=info.n_chunks`: Chunks per dataset for continuous mode
- `max_iterations=10`: Additional iterations to run
- `convergence_tol=0.001`: Convergence tolerance (μm)
- `maxn=100`: Maximum neighbors for entropy calculation
- `verbose=0`: Verbosity level

# Errors
A cross-correlation that fails in the FFT logs an `@error` line and stops the call
by rethrowing its original error. An input the cross-correlation refuses throws
its own error without an `@error` line. Continuation does not proceed without CC.
"""
function driftcorrect(smld::SMLD, info::DriftInfo;
    dataset_mode::Symbol = info.dataset_mode,
    chunk_frames::Int = info.chunk_frames,
    n_chunks::Int = info.n_chunks,
    max_iterations::Int = 10,
    convergence_tol::Float64 = 0.001,
    maxn::Int = 100,
    verbose::Int = 0)

    t_start = time_ns()

    maxn >= 1 || throw(ArgumentError("maxn must be at least 1 (neighbors per localization), got $maxn"))
    if dataset_mode ∉ (:registered, :continuous)
        throw(ArgumentError("Unknown dataset_mode: $dataset_mode. Use :registered or :continuous"))
    end
    if dataset_mode != :continuous && (chunk_frames > 0 || n_chunks > 0)
        throw(ArgumentError("Cannot continue a chunked model in $dataset_mode mode; chunking requires :continuous"))
    end

    # Deep copy to avoid modifying original
    smld_work = deepcopy(smld)
    model = deepcopy(info.model)

    chunk_info = nothing
    if dataset_mode == :continuous && (chunk_frames > 0 || n_chunks > 0)
        chunk_info = chunk_smld(smld_work; chunk_frames=chunk_frames, n_chunks=n_chunks)
        smld_work = chunk_info.smld
    end

    if !(model isa LegendrePolynomial)
        throw(ArgumentError("Cannot continue a $(typeof(model)) model; continuation requires LegendrePolynomial"))
    end
    if model.ndatasets != smld_work.n_datasets
        throw(ArgumentError("Cannot continue: input has $(smld_work.n_datasets) datasets after chunking, " *
                            "but the previous model has $(model.ndatasets); use the original dataset structure and chunking settings"))
    end
    if model.n_frames != smld_work.n_frames
        throw(ArgumentError("Cannot continue: input has $(smld_work.n_frames) frames per dataset after chunking, " *
                            "but the previous model uses $(model.n_frames); use the original frame structure and chunking settings"))
    end
    if model.intra[1].ndims != nDims(smld_work)
        throw(ArgumentError("Cannot continue: input and previous model have different spatial dimensions"))
    end
    # Each dataset's polynomials span its own frames. A model from before 0.2.11 has the longest
    # chunk's count on every chunk; its polynomials are re-expressed over each chunk's own frames
    # without changing the drift at any frame (reinterpreting the coefficients instead moved its
    # correction before any fit).
    _rebase_frame_counts!(model, chunk_info === nothing ? fill(smld_work.n_frames, smld_work.n_datasets) :
                                                          _chunk_frame_counts(chunk_info))

    # Continue with iterative refinement
    iter_result = _driftcorrect_iterate!(model, smld_work, dataset_mode, maxn, max_iterations,
                                          convergence_tol, verbose,
                                          info.iterations, copy(info.history);
                                          warned=fill(false, smld_work.n_datasets))

    # Apply corrections
    smld_corrected = _apply_final_corrections(smld, smld_work, model, chunk_info, dataset_mode)

    # Compute final entropy
    final_entropy = _compute_entropy(smld_corrected, maxn)

    # Compute residual drift diagnostic (intra + inter)
    _K = min(20, max(1, length(smld_corrected.emitters) ÷ max(1, smld_corrected.n_datasets) - 1))
    _diag_intra = position_frame_correlation(smld_corrected; K=_K, mode=:intra)
    _diag_inter = position_frame_correlation(smld_corrected; K=_K, mode=:inter)
    residual_corr = (
        intra_summary = _diag_intra.summary,
        intra_per_dataset = [(dataset=e.dataset, n_locs=e.n_locs, corr_x=e.corr_x, corr_y=e.corr_y, corr_z=e.corr_z) for e in _diag_intra.per_dataset],
        inter = (corr_x=_diag_inter.corr_x, corr_y=_diag_inter.corr_y, corr_z=_diag_inter.corr_z),
    )

    elapsed_s = (time_ns() - t_start) / 1e9

    new_info = DriftInfo(;
        model,
        elapsed_s,
        backend = :cpu,
        iterations = iter_result.iterations,
        converged = iter_result.converged,
        entropy = final_entropy,
        history = iter_result.history,
        roi_indices = nothing,  # continuation fits all localizations of the input it is given
        residual_correlation = residual_corr,
        dataset_mode,
        chunk_frames,
        n_chunks
    )

    return (smld_corrected, new_info)
end

# ============================================================================
# Internal implementation functions
# ============================================================================

"""
FFT quality tier - fast cross-correlation only, no entropy optimization.

Two-pass approach:
1. First pass: align each dataset to dataset 1 (rough alignment)
2. Second pass: align each dataset to all others (refinement)
Each CC is computed on bin-count-capped histograms (`maxcount=_CC_MAXCOUNT`) to limit
how much any heavily populated bin counts, so a single bright spot no longer captures
the peak (an aggregate spread over many bins still can), and each CC shift (and the
pass-3 outlier re-alignment) replaces the incumbent unless the incumbent overlaps the
reference strictly better
(`_accept_if_better_overlap!`; ties go to the CC). As in registered mode, a CC with a
component over 5 μm (`_CC_MAX_SHIFT`) is not applied; where it overlaps clearly better than
the shift the dataset ends with, one warning per dataset per call names it as a likely
collection failure (the stage moved between acquisitions; `_warn_dropped_cc!`).
`dataset_mode` is not read by this tier, so the same warning rule applies with `:continuous`.
"""
function _driftcorrect_fft!(model::LegendrePolynomial, smld_in::SMLD,
                            dataset_mode::Symbol, verbose::Int)
    if verbose > 0
        @info("SMLMDriftCorrection: FFT mode - two-pass cross-correlation alignment")
    end
    # The output applies the model's intra polynomials (a warm start's; zero otherwise), so the
    # shifts are measured on positions they have corrected. Before 0.2.11 they were measured on
    # raw positions and a warm start's drift was corrected twice.
    smld = _apply_intra_only(smld_in, model)

    n_dims = nDims(smld)
    n_datasets = smld.n_datasets

    if n_datasets < 2
        return (iterations=0, converged=true, history=Float64[])
    end

    # last CC shift dropped as absurd (> 5 μm) per dataset; checked against the final shift below
    dropped = Vector{Union{Nothing,Vector{Float64}}}(nothing, n_datasets)

    # Every CC shift below is overlap-guarded (`_accept_if_better_overlap!`): the
    # unnormalized histogram CC argmax can be captured by a hot spot present in some
    # datasets only and land microns away, so a CC shift replaces the incumbent only
    # where it puts more sites of the dataset near the reference (see `_cc_primary_inter!`).

    # Pass 1: Align each dataset to dataset 1 (rough alignment)
    # findshift(A, B) returns the shift of B relative to A
    # To correct B back to A's frame, correctdrift does: x - inter.dm
    # So inter.dm should equal the shift (positive)
    smld_ref = filter_by_dataset(smld, 1)
    tree_ref = _coord_tree(smld_ref, n_dims)
    for nn = 2:n_datasets
        smld_n = filter_by_dataset(smld, nn)
        (isempty(smld_ref.emitters) || isempty(smld_n.emitters)) && continue
        cc_shift = findshift(smld_ref, smld_n; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
        if _cc_too_far(cc_shift)
            dropped[nn] = Float64.(cc_shift[1:n_dims])
        else
            _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n, tree_ref, n_dims)
        end
    end

    if verbose > 0
        @info("SMLMDriftCorrection: FFT pass 1 complete (each vs DS1)")
    end

    # Pass 2: Refine by aligning each dataset to all others
    for nn = 2:n_datasets
        smld_n = filter_by_dataset(smld, nn)

        # Build merged reference from all other datasets (shifted)
        others = setdiff(1:n_datasets, nn)
        ref_emitters = eltype(smld.emitters)[]

        for other_ds in others
            smld_other = filter_by_dataset(smld, other_ds)
            for e in smld_other.emitters
                e_shifted = deepcopy(e)
                e_shifted.x -= model.inter[other_ds].dm[1]
                e_shifted.y -= model.inter[other_ds].dm[2]
                if n_dims == 3
                    e_shifted.z -= model.inter[other_ds].dm[3]
                end
                push!(ref_emitters, e_shifted)
            end
        end

        (isempty(ref_emitters) || isempty(smld_n.emitters)) && continue

        # Create reference SMLD from merged emitters
        smld_merged = typeof(smld)(
            ref_emitters,
            smld.camera,
            smld.n_frames,
            1,  # merged into single "dataset"
            copy(smld.metadata)
        )

        cc_shift = findshift(smld_merged, smld_n; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
        if _cc_too_far(cc_shift)
            dropped[nn] = Float64.(cc_shift[1:n_dims])
        else
            _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n,
                                       _coord_tree(smld_merged, n_dims), n_dims)
        end
    end

    if verbose > 0
        @info("SMLMDriftCorrection: FFT pass 2 complete (each vs all others)")
    end

    # Pass 3: Detect and fix outliers using Gaussian-damped re-alignment
    shifts = [sqrt(sum(model.inter[nn].dm.^2)) for nn in 2:n_datasets]
    if length(shifts) >= 3
        median_shift = median(shifts)
        mad_shift = median(abs.(shifts .- median_shift))  # median absolute deviation
        threshold = median_shift + 5 * max(mad_shift, 0.1)  # at least 100nm MAD

        outliers = Int[]
        for nn = 2:n_datasets
            if sqrt(sum(model.inter[nn].dm.^2)) > threshold
                push!(outliers, nn)
            end
        end

        if !isempty(outliers)
            if verbose > 0
                @info("SMLMDriftCorrection: FFT detected $(length(outliers)) outliers, re-aligning with Gaussian prior")
            end

            # Compute median shift vector from non-outliers
            good_datasets = setdiff(2:n_datasets, outliers)
            if !isempty(good_datasets)
                median_dm = [median([model.inter[nn].dm[d] for nn in good_datasets]) for d in 1:n_dims]
                prior_sigma = max(median_shift, 0.5)  # at least 500nm sigma

                for nn in outliers
                    isempty(smld_ref.emitters) && continue
                    smld_n = filter_by_dataset(smld, nn)
                    cc_shift = findshift_damped(smld_ref, smld_n;
                        histbinsize=0.05, maxcount=_CC_MAXCOUNT,
                        prior_shift=median_dm,
                        prior_sigma=prior_sigma)
                    if _cc_too_far(cc_shift)
                        dropped[nn] = Float64.(cc_shift[1:n_dims])
                    else
                        _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n, tree_ref, n_dims)
                    end
                    if verbose > 0
                        new_mag = sqrt(sum(model.inter[nn].dm.^2)) * 1000
                        @info("SMLMDriftCorrection: DS$nn re-aligned: $(round(new_mag, digits=1)) nm")
                    end
                end
            end
        end
    end

    _warn_dropped_cc!(model, smld, dropped, fill(false, n_datasets))

    return (iterations=0, converged=true, history=Float64[])
end

"""
Singlepass quality tier - entropy-based intra and inter correction.
Matches original algorithm: intra first, then inter vs DS1, then inter vs earlier.
"""
function _driftcorrect_singlepass!(model::LegendrePolynomial, smld::SMLD,
                                    dataset_mode::Symbol, maxn::Int, verbose::Int,
                                    shift_scale::Float64=1.0;
                                    skip_init::Bool=false,
                                    warned::Union{Nothing,Vector{Bool}}=nothing)
    if verbose > 0
        @info("SMLMDriftCorrection: singlepass mode")
    end

    # Step 1: Intra-dataset correction (same path for both modes)
    if model.intra[1].dm[1].degree > 0
        if verbose > 0
            @info("SMLMDriftCorrection: starting intra-dataset correction" *
                  (skip_init ? " (warm-started)" : ""))
        end
        Threads.@threads for nn = 1:smld.n_datasets
            findintra!(model.intra[nn], smld, nn, maxn; skip_init=skip_init)
        end
    else
        if verbose > 0
            @info("SMLMDriftCorrection: degree=0, skipping intra-dataset correction")
        end
    end

    # Step 2: Inter-dataset alignment
    # Step 2: Inter-dataset alignment — mode-specific.
    if dataset_mode == :registered
        # CC-primary: cross-correlation seeds each dataset (globally robust), entropy
        # refines (locally precise), and the overlap arbiter keeps the best of
        # {refined, CC, incumbent}. Subsumes
        # the old entropy-first pass1/pass2 + the post-hoc CC-rescue. Continuous keeps
        # endpoint-chaining below — CC-primary isn't built for temporal chunks whose
        # global consensus is smeared by across-chunk drift.
        if verbose > 0
            @info("SMLMDriftCorrection: CC-primary inter-dataset alignment")
        end
        _cc_primary_inter!(model, smld, maxn; n_passes=2, init=true, verbose=verbose,
                           warned=warned)
    else  # :continuous
        # CC-seeded inter shifts: measure each chunk boundary by cross-correlation
        # (endpoint-chaining kept only as a per-boundary fallback), then entropy-refine
        # and normalize so drift at (DS1, frame1)=0. See _ccseed_inter_continuous!.
        _ccseed_inter_continuous!(model, smld; verbose=verbose)
        reg_lambda = _estimate_continuous_lambda(model, verbose)
        warmstart_values = [copy(model.inter[nn].dm) for nn in 1:smld.n_datasets]
        precomputed = correctdrift(smld, model)
        # The refine starts at the measured shift (cc_init = false): a boundary measured as
        # exactly zero is kept as the seed, not replaced by a cross-correlation against chunk 1.
        Threads.@threads for nn = 2:smld.n_datasets
            findinter!(model, smld, nn, [1], maxn;
                precomputed_corrected = precomputed,
                regularization_target = warmstart_values[nn], regularization_lambda = reg_lambda,
                cc_init = false)
        end
        for nn = 2:smld.n_datasets
            findinter!(model, smld, nn, collect(1:(nn-1)), maxn;
                regularization_target = warmstart_values[nn], regularization_lambda = reg_lambda,
                cc_init = false)
        end
        _keep_seed_if_refine_loses_overlap!(model, smld, warmstart_values; verbose = verbose)
        _normalize_continuous!(model)
    end

    return (iterations=1, converged=true, history=Float64[])
end

# Relative entropy-improvement threshold for declaring iterative convergence, on the
# drift-dependent part of the entropy (`_entropy_progress`).
# The global merged-cloud entropy is nearly insensitive to a single dataset's inter
# shift (one dataset is ~1/N of the cloud). The inter parameters therefore sit in a
# near-flat cost basin: each iteration re-nudges them > convergence_tol while the entropy
# is unchanged, so a parameter-movement test never converges. Stop when the cost itself
# plateaus.
const _ENTROPY_REL_TOL = 1.0e-4

# Neighbor radius (μm) for the CC-primary overlap arbiter: per dataset, whichever of
# {entropy-refined, CC, incumbent} has the largest occupancy among the dataset's
# localizations within this distance of a consensus localization is kept. This makes
# each inter step never lower a dataset's consensus overlap even though the
# merged-cloud entropy is only ~1/N sensitive to one dataset's offset and so cannot
# reveal a wrong CC peak or a bad refine on its own.
const _CC_VERIFY_RADIUS = 0.030

# Histogram bin-count cap for the registered CC-primary, continuous chunk seed,
# and :fft cross-correlations
# (`findshift(...; maxcount)`): the CC then measures shared occupancy, so a bright
# aggregate localized thousands of times in one bin cannot capture the peak.
const _CC_MAXCOUNT = 4

# No tier applies a CC shift with a component over this (μm). Registered tiers and :fft
# warn only if a dropped CC overlaps clearly better than the kept shift (a likely
# collection failure); continuous mode uses endpoint chaining at that boundary without warning.
const _CC_MAX_SHIFT = 5.0
_cc_too_far(cc) = maximum(abs.(cc)) > _CC_MAX_SHIFT

"""
Iterative quality tier - full intra↔inter convergence loop.
"""
function _driftcorrect_iterative!(model::LegendrePolynomial, smld::SMLD,
                                   dataset_mode::Symbol, maxn::Int,
                                   max_iterations::Int, convergence_tol::Float64,
                                   verbose::Int, shift_scale::Float64=1.0;
                                   skip_init::Bool=false)
    if verbose > 0
        @info("SMLMDriftCorrection: iterative mode (max_iterations=$max_iterations, tol=$convergence_tol)")
    end

    # First run singlepass to initialize (preserves warm start when skip_init=true)
    # one stage-move warning per dataset across the singlepass init, iterations and retries
    warned = fill(false, smld.n_datasets)
    _driftcorrect_singlepass!(model, smld, dataset_mode, maxn, verbose, shift_scale;
                              skip_init=skip_init, warned=warned)

    # Continue with iterative refinement (its history starts with the entropy after the
    # singlepass start, computed inside)
    result = _driftcorrect_iterate!(model, smld, dataset_mode, maxn, max_iterations - 1,
                                     convergence_tol, verbose, 1, Float64[], shift_scale; warned=warned)

    # Automatic warm-start retry if not converged: the iterative loop can get
    # stuck in a local minimum where intra and inter fight each other. Restarting
    # from the current model often allows the loop to converge to a much better
    # optimum.
    max_retries = 3
    retry = 0
    while !result.converged && retry < max_retries
        retry += 1
        if verbose > 0
            @info("SMLMDriftCorrection: not converged after $(result.iterations) iterations — auto warm-start retry $retry/$max_retries")
        end
        result = _driftcorrect_iterate!(model, smld, dataset_mode, maxn, max_iterations,
                                         convergence_tol, verbose,
                                         result.iterations, copy(result.history), shift_scale;
                                         warned=warned)
    end

    return result
end

"""
Core iterative refinement loop - used by both :iterative and continuation.
"""
function _driftcorrect_iterate!(model::LegendrePolynomial, smld::SMLD,
                                 dataset_mode::Symbol, maxn::Int, max_iterations::Int,
                                 convergence_tol::Float64, verbose::Int,
                                 starting_iteration::Int, history::Vector{Float64},
                                 shift_scale::Float64=1.0;
                                 warned::Union{Nothing,Vector{Bool}}=nothing)

    n_datasets = smld.n_datasets
    n_dims = model.intra[1].ndims
    converged = false
    iteration = starting_iteration
    # The drift-independent part of the monitored entropy (see the plateau test below)
    entropy_constant = _entropy_constant(smld, maxn)
    # Each pass is compared with the entropy of the model it started from, on this call's data
    # and maxn: an incoming history can be empty (a :singlepass result continued) or computed on
    # other data or another maxn (a continuation). It starts an empty history; a history's
    # entries are each computed with the data and maxn of the call that made them.
    prev_entropy = _compute_entropy(correctdrift(smld, model), maxn)
    isempty(history) && push!(history, prev_entropy)

    for iter = 1:max_iterations
        iteration += 1

        # The model before this pass, kept if the pass raises the entropy
        intra_before = deepcopy(model.intra)
        inter_before = deepcopy(model.inter)

        # Snapshot BOTH inter-shifts and intra drift vectors at [1, mid, end]
        # before the pass. Convergence check below uses the max of their deltas,
        # because the merged-cloud intra can move intra materially and inter-only
        # convergence would declare convergence prematurely.
        inter_old = [copy(model.inter[n].dm) for n in 1:n_datasets]
        intra_old_vecs = [Matrix{Float64}(undef, n_dims, 3) for _ in 1:n_datasets]
        for n in 1:n_datasets
            drift_vecs!(intra_old_vecs[n], model.intra[n], _frame_count(model.intra[n]))
        end

        # Re-run intra with inter applied (shifted coordinates).
        # skip_init=true: model already has coefficients from previous iteration/singlepass;
        # starting again at zero would discard the progress being refined.
        #
        # Merged-cloud intra: in iteration 2+ the inter model is populated, so every
        # dataset has a fully-corrected snapshot available. Pass the other datasets'
        # corrected coords as `ref_coords` — intra now fits against the same structural
        # scaffold that findinter! uses, which breaks the intra ↔ inter limit cycle
        # that blocks convergence on data with small inter-shifts.
        #
        # Memory: we pass ONE set of full arrays (no per-dataset mask copies). Each
        # findintra! thread filters inline and allocates only the ref-filtered σ
        # arrays + data_combined it actually uses.
        smld_shifted = apply_inter_only(smld, model)
        smld_full = correctdrift(smld, model)
        x_all   = Float64[e.x   for e in smld_full.emitters]
        y_all   = Float64[e.y   for e in smld_full.emitters]
        σ_x_all = Float64[e.σ_x for e in smld_full.emitters]
        σ_y_all = Float64[e.σ_y for e in smld_full.emitters]
        ds_all  = Int[e.dataset for e in smld_full.emitters]
        z_all   = n_dims == 3 ? Float64[e.z   for e in smld_full.emitters] : Float64[]
        σ_z_all = n_dims == 3 ? Float64[e.σ_z for e in smld_full.emitters] : Float64[]

        # :continuous mode: compute soft endpoint prior for each chunk's intra fit.
        # Formulation is in TOTAL-DRIFT coordinates (matches findinter/warmstart
        # semantics). For chunk n, the total drift at frame f is `inter[n] + intra[n](f)`.
        # Continuity says drift at chunk n's first frame should equal drift at chunk
        # n-1's last frame. During the intra fit for chunk n, inter[n] is held at its
        # current value — so expressing the prior as "target for intra[n](1)" means
        # `target = total_end_{n-1} - inter[n]` where `total_end_{n-1} = inter[n-1] +
        # intra[n-1](N_frames)`. Analogous for the endpoint.
        #
        # λ = 1/σ² with σ from _estimate_continuous_lambda (typical boundary gap, floored at
        # 1 nm). findintra! weights it as a log-posterior against the per-localization mean
        # cost: λ/(2N_n) (the data term counts each of the chunk's N_n localizations once, the
        # Gaussian gap penalty is gap²/(2σ²)). With λ on the mean directly, the prior could
        # outweigh a data term the self term keeps bounded. On SMLMSim continuous data with a
        # middle chunk interrupted to a 200-frame window (dense), λ on the mean left 112-279
        # nm and λ/(2N_n) 0.7-0.8 nm.
        #
        # Without this prior, merged-cloud intra on sparse data can drift into
        # polynomials whose endpoints don't match the warmstart chain, producing
        # chunk-boundary blow-ups.
        boundary_priors = nothing
        if dataset_mode == :continuous
            λ_boundary = _estimate_continuous_lambda(model, verbose > 1 ? verbose : 0)
            start_targets = Vector{Union{Nothing, Vector{Float64}}}(undef, n_datasets)
            end_targets   = Vector{Union{Nothing, Vector{Float64}}}(undef, n_datasets)
            # The drift across an empty chunk is unknown, so no continuity prior crosses one:
            # an empty neighbor's placeholder model would otherwise pull this chunk's intra.
            has_locs = falses(n_datasets)
            for e in smld.emitters
                1 <= e.dataset <= n_datasets && (has_locs[e.dataset] = true)
            end
            for n in 1:n_datasets
                # Startpoint target: target value for intra[n](1).
                # Chunk 1 anchors origin — total drift at (DS=1, frame=1) = 0 after
                # normalization, so intra[1](1) ≈ -inter[1].
                if n == 1
                    start_targets[1] = [-model.inter[1].dm[d] for d in 1:n_dims]
                elseif !has_locs[n-1]
                    start_targets[n] = nothing
                else
                    # total_end_{n-1} = inter[n-1] + intra[n-1](N);  target for
                    # intra[n](1) is total_end_{n-1} - inter[n].
                    start_targets[n] = [model.inter[n-1].dm[d] +
                                        evaluate_at_frame(model.intra[n-1].dm[d], _frame_count(model.intra[n-1])) -
                                        model.inter[n].dm[d]
                                        for d in 1:n_dims]
                end
                # Endpoint target: target value for intra[n](N). No constraint for
                # the last chunk (nothing to chain into).
                if n == n_datasets || !has_locs[n+1]
                    end_targets[n] = nothing
                else
                    # total_start_{n+1} = inter[n+1] + intra[n+1](1);  target for
                    # intra[n](N) is total_start_{n+1} - inter[n].
                    end_targets[n] = [model.inter[n+1].dm[d] +
                                      evaluate_at_frame(model.intra[n+1].dm[d], 1) -
                                      model.inter[n].dm[d]
                                      for d in 1:n_dims]
                end
            end
            boundary_priors = (start_targets = start_targets,
                               end_targets = end_targets,
                               λ = λ_boundary)
        end

        Threads.@threads for nn = 1:n_datasets
            ref = if n_dims == 2
                (x_all = x_all, y_all = y_all,
                 σ_x_all = σ_x_all, σ_y_all = σ_y_all,
                 ds_all = ds_all, exclude_dataset = nn)
            else
                (x_all = x_all, y_all = y_all, z_all = z_all,
                 σ_x_all = σ_x_all, σ_y_all = σ_y_all, σ_z_all = σ_z_all,
                 ds_all = ds_all, exclude_dataset = nn)
            end
            prior = if boundary_priors === nothing
                nothing
            else
                (start_target = boundary_priors.start_targets[nn],
                 end_target   = boundary_priors.end_targets[nn],
                 λ            = boundary_priors.λ)
            end
            findintra!(model.intra[nn], smld_shifted, nn, maxn;
                       skip_init=true, ref_coords=ref, boundary_prior=prior)
        end

        # :continuous diagnostic: after the intra pass, report the residual
        # boundary gaps in nm — max across chunks and per-chunk list if verbose≥2.
        # A well-controlled run should show residuals of O(σ_endpoint) ≈ few nm.
        # Large sustained residuals on one boundary indicate the prior is being
        # overruled by the entropy cost.
        if dataset_mode == :continuous && verbose > 0
            max_gap_nm = 0.0
            worst_boundary = 0
            for n in 1:(n_datasets - 1)
                gap2 = 0.0
                for d in 1:n_dims
                    end_n = model.inter[n].dm[d] +
                            evaluate_at_frame(model.intra[n].dm[d], _frame_count(model.intra[n]))
                    start_np1 = model.inter[n+1].dm[d] +
                                evaluate_at_frame(model.intra[n+1].dm[d], 1)
                    gap2 += (start_np1 - end_n)^2
                end
                gap_nm = 1000 * sqrt(gap2)
                if gap_nm > max_gap_nm
                    max_gap_nm = gap_nm
                    worst_boundary = n
                end
                if verbose > 1
                    @info("SMLMDriftCorrection: boundary $(n)→$(n+1) gap = $(round(gap_nm, digits=2)) nm")
                end
            end
            @info("SMLMDriftCorrection: iter $iteration continuous-boundary max gap " *
                  "= $(round(max_gap_nm, digits=2)) nm at DS$(worst_boundary)→DS$(worst_boundary+1)")
        end

        # Update inter-shifts — mode-specific.
        if dataset_mode == :registered
            # CC-primary, one Jacobi pass per iteration (the loop provides the iteration):
            # CC seed + entropy refine + overlap arbiter, reference included + re-anchored.
            _cc_primary_inter!(model, smld, maxn; n_passes=1, init=false,
                               verbose = verbose > 1 ? verbose : 0, warned=warned)
        else  # :continuous
            # Endpoint-chained inter; do NOT re-chain from polynomial endpoints per
            # iteration (b463bd1) — refine continuously from the previous iteration;
            # continuity is enforced softly by the intra boundary prior in findintra!.
            reg_lambda = _estimate_continuous_lambda(model, verbose > 1 ? verbose : 0)
            warmstart_values = [copy(model.inter[nn].dm) for nn in 1:n_datasets]
            precomputed = correctdrift(smld, model)
            Threads.@threads for nn = 2:n_datasets
                findinter!(model, smld, nn, collect(setdiff(1:n_datasets, nn)), maxn;
                    precomputed_corrected = precomputed,
                    regularization_target = warmstart_values[nn], regularization_lambda = reg_lambda,
                    cc_init = false)
            end
            _keep_seed_if_refine_loses_overlap!(model, smld, warmstart_values; verbose = verbose)
            _normalize_continuous!(model)
        end

        # Compute entropy for this iteration
        smld_corrected = correctdrift(smld, model)
        current_entropy = _compute_entropy(smld_corrected, maxn)
        push!(history, current_entropy)

        # Entropy-plateau early-exit. The parameter-movement test below can fail to
        # settle in a flat entropy basin, so the loop runs to the iteration cap (and
        # through the warm-start retries, which only re-enter this same loop and so
        # cannot escape a flat basin) at ~0% cost gain. BOTH dataset modes can reach
        # such a basin:
        #   - registered: the global merged-cloud entropy is nearly insensitive to a
        #     single dataset's inter shift (one dataset is ~1/N of the cloud), so the
        #     inter parameters sit in a near-flat cost basin and intra wobbles as its
        #     scaffold follows.
        #   - continuous: the CC-seeded singlepass init already solves the alignment,
        #     so the iterate loop only wobbles params below the entropy scale yet above
        #     convergence_tol (a run can reach the converged run's exact
        #     entropy yet report converged=false at the iteration cap).
        # When the cost itself has stopped improving the optimization is done, so stop
        # on a relative-improvement plateau (both modes). The intra Legendre has no
        # P_0 term, so a flat-entropy param move is degenerate wobble, not a real
        # refinement being cut short.
        #
        # The improvement is relative to the drift-dependent part of the entropy, the mean
        # neighbor term (between 0 and log(k + 1) per localization). Before 0.2.11 the entropy
        # added the drift-independent entropy_HD, a sum over the localizations that dominated
        # it, and relative to the whole every pass looked like a plateau: the loop stopped
        # after its second pass.
        #
        # A pass that raises the entropy ends the loop. In continuous mode it is undone: the
        # model before it is kept, since the next pass would start from that same model. In
        # registered mode its inter shifts stand (the arbiter chose them) and its intra models
        # are kept only if they lower the entropy at those shifts. history ends with the
        # entropy of the model returned.
        begin
            rel_impr = _entropy_progress(prev_entropy, current_entropy, entropy_constant)
            prev_entropy = current_entropy
            if rel_impr < 0 && dataset_mode == :registered
                # Registered: the inter shifts are the overlap arbiter's choice, made because the
                # merged-cloud entropy is ~1/N blind to one dataset's offset (a bright spot made
                # it prefer a shift 20 nm off), so they stand. The intra pass is kept only if it
                # lowers the entropy at those shifts.
                intra_after = model.intra
                model.intra = intra_before
                entropy_intra_before = _compute_entropy(correctdrift(smld, model), maxn)
                if current_entropy <= entropy_intra_before
                    model.intra = intra_after
                else
                    history[end] = entropy_intra_before
                end
                converged = true
                if verbose > 0
                    @info("SMLMDriftCorrection: iteration $iteration raised the entropy " *
                          "(relative change $(round(-rel_impr, sigdigits=2))); kept its inter shifts and the " *
                          "intra model with the lower entropy, and stopped")
                end
                break
            elseif rel_impr < 0
                for n in 1:n_datasets
                    model.intra[n] = intra_before[n]
                    model.inter[n] = inter_before[n]
                end
                pop!(history)
                converged = true
                if verbose > 0
                    @info("SMLMDriftCorrection: iteration $iteration raised the entropy " *
                          "(relative change $(round(-rel_impr, sigdigits=2))); kept the model before it")
                end
                iteration -= 1  # info.iterations counts the kept passes, as info.history does
                break
            elseif rel_impr < _ENTROPY_REL_TOL
                converged = true
                if verbose > 0
                    @info("SMLMDriftCorrection: entropy plateau after $iteration iterations " *
                          "(relative improvement $(round(rel_impr, sigdigits=2)) < $_ENTROPY_REL_TOL)")
                end
                break
            end
        end

        # Convergence criterion now considers BOTH inter-shift movement and
        # intra drift-vector movement at test frames [1, mid, end]. Declaring
        # convergence on inter-only lets the merged-cloud intra sneak through
        # with material intra drift still in flight. Log the two components
        # separately so reports can show whether convergence is joint.
        inter_delta = _max_inter_change(inter_old, model.inter)
        intra_delta = 0.0
        scratch = Matrix{Float64}(undef, n_dims, 3)
        for n in 1:n_datasets
            drift_vecs!(scratch, model.intra[n], _frame_count(model.intra[n]))
            d = max_drift_vec_delta(scratch, intra_old_vecs[n])
            if d > intra_delta
                intra_delta = d
            end
        end
        max_change = max(inter_delta, intra_delta)

        if verbose > 0
            @info("SMLMDriftCorrection: iteration $iteration, entropy=$current_entropy, " *
                  "max_shift_change=$max_change (inter=$(round(inter_delta, sigdigits=3)) " *
                  "intra=$(round(intra_delta, sigdigits=3)))")
        end

        if max_change < convergence_tol
            converged = true
            if verbose > 0
                @info("SMLMDriftCorrection: converged after $iteration iterations " *
                      "(inter=$(round(inter_delta, sigdigits=3)), intra=$(round(intra_delta, sigdigits=3)))")
            end
            break
        end
    end

    return (iterations=iteration, converged=converged, history=history)
end

# ============================================================================
# Helper functions
# ============================================================================

"""
    _roi_frame_gaps(full, roi, frame_counts; nbins = 20, min_frames = 1) -> Vector{Int}

Datasets whose time the `auto_roi` region does not cover. Dataset `d` (frames
`1:frame_counts[d]`) is listed when, of its localizations in `full` and in `roi`:
- a part of its frames, split into `min(nbins, frame_counts[d])` equal parts, holds some in
  `full` but none in `roi`;
- the first or last frame it is observed in differs between `roi` and `full` by more than
  1% of its frames (at least one frame);
- `roi` observes it in fewer distinct frames than `min(min_frames, those in full)` (pass the
  fit's degree + 1: fewer cannot constrain the polynomial).
The fit applies a dataset's polynomial to all its localizations, so where the region has none
of them the correction is the polynomial extrapolated (a dataset with no localization in the
region keeps its starting model).
"""
function _roi_frame_gaps(full::SMLD, roi::SMLD, frame_counts::Vector{Int};
                         nbins::Int = 20, min_frames::Int = 1)
    n = length(frame_counts)
    nb = [clamp(min(nbins, frame_counts[d]), 1, nbins) for d in 1:n]
    part(d, f) = clamp(cld(f * nb[d], max(frame_counts[d], 1)), 1, nb[d])
    in_full = [falses(nb[d]) for d in 1:n]
    in_roi = [falses(nb[d]) for d in 1:n]
    frames_full = [Set{Int}() for _ in 1:n]
    frames_roi = [Set{Int}() for _ in 1:n]
    for e in full.emitters
        1 <= e.dataset <= n || continue
        in_full[e.dataset][part(e.dataset, e.frame)] = true
        push!(frames_full[e.dataset], e.frame)
    end
    for e in roi.emitters
        1 <= e.dataset <= n || continue
        in_roi[e.dataset][part(e.dataset, e.frame)] = true
        push!(frames_roi[e.dataset], e.frame)
    end
    function gap(d)
        isempty(frames_full[d]) && return false
        isempty(frames_roi[d]) && return true
        any(in_full[d] .& .!in_roi[d]) && return true
        tol = max(1, cld(frame_counts[d], 100))
        (minimum(frames_roi[d]) - minimum(frames_full[d]) > tol ||
         maximum(frames_full[d]) - maximum(frames_roi[d]) > tol) && return true
        return length(frames_roi[d]) < min(min_frames, length(frames_full[d]))
    end
    return [d for d in 1:n if gap(d)]
end

"""
A copy of `warm_start` to seed a fit of `smld`. A model for another number of datasets seeds
the datasets both have; the others start at zero, with the warm start's degree.
"""
function _warm_model(warm_start::LegendrePolynomial, smld::SMLD)
    warm_start.ndatasets == smld.n_datasets && return deepcopy(warm_start)
    model = LegendrePolynomial(smld; degree = warm_start.intra[1].dm[1].degree)
    for d in 1:min(warm_start.ndatasets, smld.n_datasets)
        model.intra[d] = deepcopy(warm_start.intra[d])
        model.inter[d] = deepcopy(warm_start.inter[d])
    end
    return model
end

"""
Copy of `smld` with each localization corrected by its dataset's intra polynomial only (`smld`
itself when every polynomial is zero).
"""
function _apply_intra_only(smld::SMLD, model::LegendrePolynomial)
    all(p -> all(iszero, p.coefficients), (p for intra in model.intra for p in intra.dm)) && return smld
    out = deepcopy(smld)
    n_dims = nDims(smld)
    for e in out.emitters
        dm = model.intra[e.dataset].dm
        e.x = correctdrift(e.x, e.frame, dm[1])
        e.y = correctdrift(e.y, e.frame, dm[2])
        n_dims == 3 && (e.z = correctdrift(e.z, e.frame, dm[3]))
    end
    return out
end

"""
Apply only inter-dataset shifts (not intra) - used for re-running intra in iterative mode.
"""
function apply_inter_only(smld::SMLD, model::LegendrePolynomial)
    smld_shifted = deepcopy(smld)
    n_dims = nDims(smld)

    for e in smld_shifted.emitters
        e.x -= model.inter[e.dataset].dm[1]
        e.y -= model.inter[e.dataset].dm[2]
        if n_dims == 3
            e.z -= model.inter[e.dataset].dm[3]
        end
    end

    return smld_shifted
end

"""
Fraction of a dataset's localizations (after applying `inter`) that fall within
`radius` (μm) of a consensus localization in `tree`. Used by the CC-primary
overlap arbiter as a model-free alignment-quality score.
"""
function _overlap_score(sd::SMLD, inter::Vector{Float64}, tree, radius::Float64, n_dims::Int)
    isempty(sd.emitters) && return 0.0
    cnt = 0
    pt = zeros(Float64, n_dims)
    for e in sd.emitters
        pt[1] = e.x - inter[1]
        pt[2] = e.y - inter[2]
        n_dims == 3 && (pt[3] = e.z - inter[3])
        _, dists = knn(tree, pt, 1)
        dists[1] < radius && (cnt += 1)
    end
    return cnt / length(sd.emitters)
end

"""
KDTree over an SMLD's localization coordinates (Float64), for `_overlap_score`.
"""
function _coord_tree(sd::SMLD, n_dims::Int)
    mat = if n_dims == 2
        permutedims([Float64[e.x for e in sd.emitters] Float64[e.y for e in sd.emitters]])
    else
        permutedims([Float64[e.x for e in sd.emitters] Float64[e.y for e in sd.emitters] Float64[e.z for e in sd.emitters]])
    end
    return KDTree(mat; leafsize=10)
end

"""
Overlap guard for a cross-correlation shift: overwrite `inter` with `cand` unless the
incumbent `inter` has a strictly larger occupancy (`_occupancy` of the localizations within
`_CC_VERIFY_RADIUS` of a reference localization in `tree`). Ties go to the CC: with the
CC computed on capped histograms, a tie (typically both zero, when a correct but
bin-quantized CC lands just past the radius on sparse precise data) carries no
evidence for the incumbent. Returns whether `cand` was accepted.
"""
function _accept_if_better_overlap!(inter::Vector{Float64}, cand, sd::SMLD, tree, n_dims::Int)
    c = Float64.(cand[1:n_dims])
    in_cand = _overlap_inliers(sd, c, tree, _CC_VERIFY_RADIUS, n_dims)
    in_inc  = _overlap_inliers(sd, inter, tree, _CC_VERIFY_RADIUS, n_dims)
    w = _occupancy_weights(sd, _disagreeing(in_cand, in_inc))
    _occ_gt(_occupancy(w, in_inc), _occupancy(w, in_cand)) && return false   # reject only on evidence: ties go to the CC
    inter .= c
    return true
end

"""
Return a copy of dataset `d` with ONLY its intra-drift removed (inter shift left in),
so cross-correlation/overlap against the consensus recovers the total inter shift.
"""
function _intra_only_corrected(smld::SMLD, model::LegendrePolynomial, d::Int)
    n_dims = nDims(smld)
    sd = deepcopy(filter_by_dataset(smld, d))
    for e in sd.emitters
        e.x = correctdrift(e.x, e.frame, model.intra[d].dm[1])
        e.y = correctdrift(e.y, e.frame, model.intra[d].dm[2])
        n_dims == 3 && (e.z = correctdrift(e.z, e.frame, model.intra[d].dm[3]))
    end
    return sd
end

"""
Warn, once per dataset per call (`warned`), where a CC shift dropped for a component over 5 μm
(`dropped[d]`, else `nothing`) would have overlapped clearly better (`_overlap_leads`) than
the shift the dataset ends with: a likely collection failure (the stage moved between
acquisitions). Used by registered `:singlepass` and `:iterative`, and by `:fft` regardless
of `dataset_mode`; continuous `:singlepass` and `:iterative` instead drop such a boundary
CC and fall back to endpoint chaining at that boundary without a warning. The dropped CC
was measured against an earlier consensus (DS1 for the cold start), so a fresh CC against
the final consensus is scored as well. The applied shift is not changed.
"""
function _warn_dropped_cc!(model::LegendrePolynomial, smld::SMLD,
                           dropped::Vector{Union{Nothing,Vector{Float64}}}, warned::Vector{Bool})
    n_dims = nDims(smld)
    n_datasets = smld.n_datasets
    any(!isnothing, dropped) || return
    snap = correctdrift(smld, model)
    for d in 1:n_datasets
        (dropped[d] === nothing || warned[d]) && continue
        ref = filter_by_dataset(snap, [x for x in 1:n_datasets if x != d])
        isempty(ref.emitters) && continue
        sd = _intra_only_corrected(smld, model, d)
        isempty(sd.emitters) && continue
        tree = _coord_tree(ref, n_dims)
        kept = copy(model.inter[d].dm)
        in_kept = _overlap_inliers(sd, kept, tree, _CC_VERIFY_RADIUS, n_dims)
        cands = [dropped[d]]
        fresh = findshift(ref, sd; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
        _cc_too_far(fresh) && push!(cands, Float64.(fresh[1:n_dims]))
        for c in cands
            in_c = _overlap_inliers(sd, c, tree, _CC_VERIFY_RADIUS, n_dims)
            _overlap_leads(in_c, in_kept) || continue
            warned[d] = true
            @warn("SMLMDriftCorrection: dataset $d: a cross-correlation shift of " *
                  "$(round.(c, digits=2)) μm (over 5 μm, not applied) puts " *
                  "$(round(100 * mean(in_c), digits=1))% of its localizations within " *
                  "$(round(1000 * _CC_VERIFY_RADIUS, digits=0)) nm of the other datasets, against " *
                  "$(round(100 * mean(in_kept), digits=1))% at the kept shift; the dataset was " *
                  "left at the kept shift (likely a collection failure: the stage moved between " *
                  "acquisitions; check the data)")
            break
        end
    end
    return
end

"""
Damping factor `(N-1)/N` for a registered pass over `N >= 3` datasets with
localizations, 1 for `N = 2`.

In a Jacobi pass every dataset with localizations (the reference included) is aligned
against one snapshot of the others while all of them move. A dataset's refine measures
its offset from the mean of the others, which move too, so applying the full measured step overcounts the relative
correction by `N/(N-1)`; scaling a small step by `(N-1)/N` removes that overcount (exact
in the small-offset regime). With two datasets that have localizations only the second
one moves (see `_cc_primary_inter!`), so nothing is overcounted.
"""
_jacobi_damping(n_datasets::Int) = n_datasets > 2 ? (n_datasets - 1) / n_datasets : 1.0

"""
CC-primary inter-dataset alignment (registered mode).

Cross-correlation is the *primary* per-dataset objective (globally robust — it finds
the right alignment basin even where the merged-cloud entropy is blind to a single
dataset's offset), and entropy is the *refinement* (locally precise). For each
dataset: cross-correlate against the corrected consensus of the others, seed from
the CC shift unless the incumbent shift overlaps strictly better,
entropy-refine from that seed (`findinter!`), then arbitrate {refined, CC, incumbent}
(`_arbitrate`): the largest occupancy (`_occupancy`: inliers, a site localized many times
counted once, by inverse local density weights) picks the basin, ties keeping the refined shift, and among
the candidates within `_CC_VERIFY_RADIUS` of that winner that it does not lead significantly at the
site level, the lowest entropy cost (the refine's objective) is kept; equal costs keep the incumbent. The overlap arbiter is
required because the merged-cloud entropy is only ~1/N sensitive to one dataset, so
neither a wrong CC peak nor a refine that drifted to a wrong local minimum shows up
in the entropy value. A raw-count histogram CC can be captured by a hot spot (a
bright aggregate localized thousands of times in one bin, present in some datasets
only): its peak then lands wherever the dataset's densest cluster lines up with the
hot spot, microns away. The CCs here are therefore computed on bin-count-capped
histograms (`findshift(...; maxcount=_CC_MAXCOUNT)`) to limit how much any heavily
populated bin counts, so a single bright spot no longer captures the peak (an
aggregate spread over many bins still can); the incumbent stays a
candidate as a backstop, so each step never lowers the dataset's consensus overlap
as scored. The refine starts from the chosen seed even when it is zero
(`findinter!(...; cc_init=false)`). A CC with a
component over 5 μm (`_CC_MAX_SHIFT`; `:fft` has the same rule) is not a candidate; if such
a dropped CC overlaps clearly better than the shift a dataset ends with (`_overlap_leads`),
one `@warn` names it as a likely collection failure (the stage moved between acquisitions),
once per dataset per call (`warned`; the iterative tier passes one vector across its
initialization, iterations, and retries). The warning does not change the applied shift.
The reference is included when at least three datasets have localizations, so a
misaligned reference is fixable; with two datasets that have localizations only
the second is aligned, against the first. The result is
re-anchored to inter[1]=0 (an image-invariant global shift). Where the arbiter's step for
a dataset moves it less than `_CC_VERIFY_RADIUS`, the step is damped by `_jacobi_damping`
using the number of datasets with localizations; a larger move (another basin) is
applied in full. `init=true` first does
a rough cross-correlation init against the first dataset with localizations (cold
start), accepted unless the incumbent (zero for registered data) overlaps it strictly
better. Jacobi: each pass uses one corrected snapshot. Subsumes the old post-hoc
CC-rescue.
"""
function _cc_primary_inter!(model::LegendrePolynomial, smld::SMLD, maxn::Int;
                             n_passes::Int=2, init::Bool=false, verbose::Int=0,
                             warned::Union{Nothing,Vector{Bool}}=nothing)
    n_dims = nDims(smld)
    n_datasets = smld.n_datasets
    counts = zeros(Int, n_datasets)
    for e in smld.emitters
        1 <= e.dataset <= n_datasets && (counts[e.dataset] += 1)
    end
    live = findall(>(0), counts)
    length(live) < 2 && return
    warned === nothing && (warned = fill(false, n_datasets))
    # last CC shift dropped as absurd (> 5 μm) per dataset; checked against the final shift below
    dropped = Vector{Union{Nothing,Vector{Float64}}}(nothing, n_datasets)

    # Cold start: align each live dataset to the first live one, kept unless the
    # incumbent overlaps the reference strictly better (ties go to the CC).
    if init
        r = live[1]
        ds1 = _intra_only_corrected(smld, model, r)
        if !isempty(ds1.emitters)
            tree1 = _coord_tree(ds1, n_dims)
            Threads.@threads for d in live[2:end]
                sd = _intra_only_corrected(smld, model, d)
                isempty(sd.emitters) && continue
                cc = findshift(ds1, sd; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
                if _cc_too_far(cc)
                    dropped[d] = Float64.(cc[1:n_dims])
                    continue
                end
                _accept_if_better_overlap!(model.inter[d].dm, cc, sd, tree1, n_dims)
            end
        end
    end

    # With two live datasets only their relative shift is defined: hold the first.
    aligned = length(live) == 2 ? live[2:2] : live
    damp = _jacobi_damping(length(live))
    for pass in 1:n_passes
        snap = correctdrift(smld, model)             # Jacobi snapshot (read-only across threads)
        Threads.@threads for d in aligned
            others = [x for x in 1:n_datasets if x != d]
            ref = filter_by_dataset(snap, others)
            isempty(ref.emitters) && continue
            sd = _intra_only_corrected(smld, model, d)
            isempty(sd.emitters) && continue

            tree = _coord_tree(ref, n_dims)
            inc = copy(model.inter[d].dm)
            in_inc = _overlap_inliers(sd, inc, tree, _CC_VERIFY_RADIUS, n_dims)

            # CC candidate; a CC with a component over 5 μm is not a candidate.
            cc = findshift(ref, sd; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
            cc_v = _cc_too_far(cc) ? nothing : Float64.(cc[1:n_dims])
            cc_v === nothing && (dropped[d] = Float64.(cc[1:n_dims]))
            in_cc = cc_v === nothing ? nothing : _overlap_inliers(sd, cc_v, tree, _CC_VERIFY_RADIUS, n_dims)

            # entropy-refine from the CC seed unless the incumbent overlaps strictly better (no L2 reg:
            # the seed is the anchor)
            seed = inc
            if cc_v !== nothing
                w = _occupancy_weights(sd, _disagreeing(in_cc, in_inc))
                seed = _occ_gt(_occupancy(w, in_inc), _occupancy(w, in_cc)) ? inc : cc_v
            end
            model.inter[d].dm .= seed
            findinter!(model, smld, d, others, maxn;
                       precomputed_corrected = snap, regularization_lambda = 0.0,
                       cc_init = false)
            refined = copy(model.inter[d].dm)
            in_ref = _overlap_inliers(sd, refined, tree, _CC_VERIFY_RADIUS, n_dims)

            # overlap arbiter over {refined, CC, incumbent}; near ties go to the lowest entropy cost
            w = _occupancy_weights(sd, cc_v === nothing ? _disagreeing(in_ref, in_inc) :
                                       _disagreeing(in_ref, in_cc, in_inc))
            best = _arbitrate(refined, in_ref, cc_v, in_cc, inc, in_inc;
                              score = f -> _occupancy(w, f), w = w,
                              cost = _arbiter_cost(model, smld, snap, d, others, maxn))
            step = best .- inc
            model.inter[d].dm .= sqrt(sum(abs2, step)) < _CC_VERIFY_RADIUS ? inc .+ damp .* step : best
        end
    end

    _warn_dropped_cc!(model, smld, dropped, warned)

    # Re-anchor to inter[1]=0 (global frame shift, image-invariant) if the reference moved.
    if any(abs.(model.inter[1].dm) .> 1e-12)
        δ = copy(model.inter[1].dm)
        for d in 1:n_datasets, k in 1:n_dims
            model.inter[d].dm[k] -= δ[k]
        end
    end
    return
end

"""
Check maximum change in inter-shifts between iterations.
"""
function _max_inter_change(inter_old::Vector{Vector{Float64}},
                            inter_new::Vector{InterShift})
    max_change = 0.0
    for n in eachindex(inter_old)
        for dim in 1:length(inter_old[n])
            Δ = abs(inter_new[n].dm[dim] - inter_old[n][dim])
            max_change = max(max_change, Δ)
        end
    end
    return max_change
end

"""
Seed continuous-mode inter-shifts by cross-correlating against the last chunk with
localizations (FFT), with a per-boundary endpoint-chaining fallback.
The CC histograms are capped at `_CC_MAXCOUNT` localizations per bin to limit how
much any heavily populated bin counts, so a single bright spot no longer captures
the peak (an aggregate spread over many bins still can).

Continuous chunks share structure (same FOV, consecutive in time), so the inter
shift across each boundary can be *measured* by cross-correlating the intra-
corrected chunk against the already-placed last chunk with localizations, rather than
*extrapolated* from the polynomial endpoints. Per boundary (n-1)→n, both
candidates are formed: the CC-measured shift, and the endpoint-chained shift
`inter[n-1] + endpoint(n-1) - startpoint(n)`. The CC is kept where it lies within
`_CC_VERIFY_RADIUS` of the endpoint candidate, or where its occupancy against the corrected
last chunk leads the endpoint candidate's (`_overlap_leads`, weighted, `_TIE_Z`) and beats
chance (`_beats_chance` against `_chance_occupancy`); otherwise the endpoint candidate is used.

A placement is measured where its occupancy beats chance, and anchored where a measurement ties
it to chunk 1: chunk 1 itself, and a chunk measured against an anchored previous chunk. A chunk
not anchored (unmeasured, or measured against a previous chunk that is not) is cross-correlated
against all anchored chunks together; that shift replaces the current placement where it leads
it and beats chance, and confirms it where it agrees within `_CC_VERIFY_RADIUS` and beats
chance. Either way the chunk is then anchored. A chunk whose placement is still unmeasured keeps
it, and one warning names every such chunk.

As in every tier, a CC whose step has a component over 5 μm is dropped: the step at the
boundary (its shift less the previous chunk's placement), and for the CC against the anchored
chunks, the step from the last anchored chunk.

Measuring avoids two endpoint-chaining failure modes: slow directional residual
accumulation, and a single bad boundary propagated down the cumulative chain when
a degree-d polynomial extrapolates poorly at t=±1.
"""
function _ccseed_inter_continuous!(model::LegendrePolynomial, smld::SMLD; verbose::Int=0)
    n_dims = nDims(smld)
    n_datasets = smld.n_datasets
    n_datasets < 2 && return
    model.inter[1].dm .= 0.0

    intra_only(d) = _intra_only_dataset(smld, model, d)

    n_cc = 0; n_ep = 0; n_union = 0
    unmeasured = Int[]   # chunks whose boundary shift no measurement significantly supported
    prev = intra_only(1)
    last = 1
    # A chunk is anchored when a measurement ties its placement to chunk 1: chunk 1 itself, a
    # chunk measured against an anchored previous chunk, or one measured against the anchored
    # chunks together. `placed` holds the anchored chunks in the corrected frame (the reference of
    # last resort) and `anchor` is the last of them.
    anchored = falses(n_datasets); anchored[1] = true
    anchor = 1
    placed = copy(prev.emitters)
    for nn in 2:n_datasets
        cur = intra_only(nn)
        # Reference = last chunk with localizations placed in the corrected frame.
        ref = deepcopy(prev)
        for e in ref.emitters
            e.x -= model.inter[last].dm[1]
            e.y -= model.inter[last].dm[2]
            n_dims == 3 && (e.z -= model.inter[last].dm[3])
        end

        # endpoint-chained candidate (always available, even where CC can't lock on)
        ep = endpoint_drift(model.intra[nn-1]) .- startpoint_drift(model.intra[nn])
        inter_ep = Float64[model.inter[nn-1].dm[k] + Float64(ep[k]) for k in 1:n_dims]

        if isempty(ref.emitters) || isempty(cur.emitters)
            model.inter[nn].dm .= inter_ep; n_ep += 1
            if !isempty(cur.emitters)
                prev = cur; last = nn
                # no chunk before has localizations: this one anchors the rest
                if isempty(placed)
                    anchored[nn] = true; anchor = nn
                    for e in cur.emitters
                        ec = deepcopy(e)
                        ec.x -= model.inter[nn].dm[1]; ec.y -= model.inter[nn].dm[2]
                        n_dims == 3 && (ec.z -= model.inter[nn].dm[3])
                        push!(placed, ec)
                    end
                end
            end
            continue
        end

        refmat = n_dims == 2 ?
            permutedims([Float64[e.x for e in ref.emitters] Float64[e.y for e in ref.emitters]]) :
            permutedims([Float64[e.x for e in ref.emitters] Float64[e.y for e in ref.emitters] Float64[e.z for e in ref.emitters]])
        tree = KDTree(refmat; leafsize=10)
        in_ep = _overlap_inliers(cur, inter_ep, tree, _CC_VERIFY_RADIUS, n_dims)

        # CC-measured candidate: rigid shift of cur onto the corrected ref = full inter[n].
        # Fine histogram (20 nm) — coarse bins lose the overlap contest to the smooth
        # endpoint prediction at clean boundaries even though CC is globally better.
        cc = findshift(ref, cur; histbinsize=0.02, maxcount=_CC_MAXCOUNT)
        # cc places cur against the already placed ref, so it is cumulative: the 5 μm limit
        # applies to the step at this boundary (before 0.2.11 it applied to the placement, and
        # chunks 3 μm apart each were stopped at the second boundary)
        used_ep = true
        measured = false   # the placement's overlap with what is already placed beats chance
        # A cross-correlation picks the best of many shifts, so it overlaps a few sites even
        # where the chunks share nothing; a placement counts as measured only where its
        # occupancy beats that chance level significantly (`_beats_chance`).
        w_all = _occupancy_weights(cur)
        chance = _chance_occupancy(cur, ref, w_all, n_dims)
        if !_cc_too_far(cc .- model.inter[last].dm)
            inter_cc = Float64[Float64(cc[k]) for k in 1:n_dims]
            in_cc = _overlap_inliers(cur, inter_cc, tree, _CC_VERIFY_RADIUS, n_dims)
            w = _occupancy_weights(cur, _disagreeing(in_cc, in_ep))
            verbose > 1 && @info("SMLMDriftCorrection: chunk $nn sites: CC $(round(_occupancy(w_all, in_cc); digits = 1)), " *
                                 "endpoint $(round(_occupancy(w_all, in_ep); digits = 1)), chance $(round(chance; digits = 1)) " *
                                 "of $(round(sum(w_all); digits = 1))")
            # The CC is taken where it agrees with the endpoint candidate (within the overlap
            # radius), or where it overlaps the previous chunk at significantly more sites than
            # the endpoint candidate and than chance. Before 0.2.11 it was taken unless it
            # overlapped clearly less, so where both overlapped only at chance (sparse chunks of
            # 1000 frames sharing 0-3% of their sites) a noise peak placed a chunk microns off.
            if norm(inter_cc .- inter_ep) <= _CC_VERIFY_RADIUS
                model.inter[nn].dm .= inter_cc; n_cc += 1; used_ep = false
                measured = _beats_chance(_occupancy(w_all, in_cc), chance)
            elseif _overlap_leads(in_cc, in_ep; z = _TIE_Z, w = w) && _beats_chance(_occupancy(w_all, in_cc), chance)
                model.inter[nn].dm .= inter_cc; n_cc += 1; used_ep = false; measured = true
            else
                model.inter[nn].dm .= inter_ep; n_ep += 1
                measured = _beats_chance(_occupancy(w_all, in_ep), chance)
            end
        else
            model.inter[nn].dm .= inter_ep; n_ep += 1
            measured = _beats_chance(_occupancy(w_all, in_ep), chance)
        end
        # Endpoint chaining extrapolates the previous chunk's polynomial, which is far off when
        # that chunk was observed in only part of its frames, and every later chunk follows it;
        # a chunk measured against a previous chunk that is itself misplaced follows it too.
        # Where the placement is not tied to chunk 1 (not anchored), cross-correlate against the
        # anchored chunks together. Where that overlaps them significantly better than the
        # current placement and than chance, it places this chunk; where it agrees with the
        # current placement and beats chance, it confirms it. The 5 μm limit applies to the step
        # from the last anchored chunk: from the misplaced chunk it refused the right placement (a
        # middle chunk seen in 200 of its 2000 frames put the next, fully observed chunk 4.2 μm
        # off; against chunk 1, a few nm).
        anchored_now = measured && anchored[last]
        if !anchored_now && !isempty(placed)
            placed_smld = typeof(smld)(placed, smld.camera, smld.n_frames, 1, copy(smld.metadata))
            cc_u = findshift(placed_smld, cur; histbinsize=0.02, maxcount=_CC_MAXCOUNT)
            if !_cc_too_far(cc_u .- model.inter[anchor].dm)
                inter_u = Float64[Float64(cc_u[k]) for k in 1:n_dims]
                inter_now = copy(model.inter[nn].dm)
                tree_u = _coord_tree(placed_smld, n_dims)
                in_u = _overlap_inliers(cur, inter_u, tree_u, _CC_VERIFY_RADIUS, n_dims)
                in_now_u = _overlap_inliers(cur, inter_now, tree_u, _CC_VERIFY_RADIUS, n_dims)
                chance_u = _chance_occupancy(cur, placed_smld, w_all, n_dims)
                beats_u = _beats_chance(_occupancy(w_all, in_u), chance_u)
                verbose > 1 && @info("SMLMDriftCorrection: chunk $nn against the anchored chunks: CC " *
                                     "$(round.(1000 .* inter_u; digits = 1)) nm, sites $(round(_occupancy(w_all, in_u); digits = 1)), " *
                                     "current placement $(round(_occupancy(w_all, in_now_u); digits = 1)), chance $(round(chance_u; digits = 1))")
                if norm(inter_u .- inter_now) <= _CC_VERIFY_RADIUS
                    beats_u && (measured = true; anchored_now = true)
                elseif beats_u && _overlap_leads(in_u, in_now_u; z = _TIE_Z,
                                                 w = _occupancy_weights(cur, _disagreeing(in_u, in_now_u)))
                    model.inter[nn].dm .= inter_u; n_union += 1
                    used_ep ? (n_ep -= 1) : (n_cc -= 1)
                    measured = true; anchored_now = true
                end
            end
        end
        measured || push!(unmeasured, nn)
        verbose > 1 && @info("SMLMDriftCorrection: chunk $nn placed at $(round.(1000 .* model.inter[nn].dm; digits = 1)) nm " *
                             "(endpoint candidate $(round.(1000 .* inter_ep; digits = 1)) nm; measured = $measured, " *
                             "anchored = $anchored_now)")
        if anchored_now
            anchored[nn] = true; anchor = nn
            for e in cur.emitters
                ec = deepcopy(e)
                ec.x -= model.inter[nn].dm[1]; ec.y -= model.inter[nn].dm[2]
                n_dims == 3 && (ec.z -= model.inter[nn].dm[3])
                push!(placed, ec)
            end
        end
        prev = cur; last = nn
    end
    verbose > 0 && @info("SMLMDriftCorrection: continuous CC-seed — $n_cc/$(n_datasets-1) " *
                         "boundaries from cross-correlation, $n_union against all earlier chunks, " *
                         "$n_ep from endpoint fallback")
    isempty(unmeasured) || @warn("SMLMDriftCorrection: continuous mode could not measure the shift into " *
        "chunk(s) $(unmeasured): too few localizations shared with the chunks before; it is " *
        "extrapolated from the drift polynomials. Longer chunks share more.")
    return
end

"""
Whether occupancy `occ` exceeds the chance level `chance` (`_chance_occupancy`) significantly:
by more than `_TIE_Z` standard deviations of a Poisson count with mean `chance` (plus one, so
that a single coincident site is not evidence where chance is near zero).
"""
_beats_chance(occ, chance) = occ - chance > _TIE_Z * sqrt(chance + 1)

"""
Occupancy (`_occupancy` with weights `w`) that `cur` reaches by chance at the best capped
cross-correlation shift against `ref`: the shift and overlap are taken against `ref`
point-reflected about the camera field's center, which keeps its density and shares no
structure with `cur`. The cross-correlation picks the best of many shifts, so its overlap
exceeds that at a fixed shift even where nothing is shared.
"""
function _chance_occupancy(cur::SMLD, ref::SMLD, w::Vector{Float64}, n_dims::Int)
    refl = deepcopy(ref)
    cx = (first(refl.camera.pixel_edges_x) + last(refl.camera.pixel_edges_x)) / 2
    cy = (first(refl.camera.pixel_edges_y) + last(refl.camera.pixel_edges_y)) / 2
    for e in refl.emitters
        e.x = 2cx - e.x
        e.y = 2cy - e.y
    end
    cc0 = findshift(refl, cur; histbinsize=0.02, maxcount=_CC_MAXCOUNT)
    in0 = _overlap_inliers(cur, Float64[Float64(cc0[k]) for k in 1:n_dims],
                           _coord_tree(refl, n_dims), _CC_VERIFY_RADIUS, n_dims)
    return _occupancy(w, in0)
end

"""
Chunk `d` of `smld` with its intra polynomial removed and no inter shift applied (a copy:
`filter_by_dataset` shares the emitters).
"""
function _intra_only_dataset(smld::SMLD, model::LegendrePolynomial, d::Int)
    sd = deepcopy(filter_by_dataset(smld, d))
    n_dims = nDims(smld)
    for e in sd.emitters
        e.x = correctdrift(e.x, e.frame, model.intra[d].dm[1])
        e.y = correctdrift(e.y, e.frame, model.intra[d].dm[2])
        n_dims == 3 && (e.z = correctdrift(e.z, e.frame, model.intra[d].dm[3]))
    end
    return sd
end

"""
After the continuous entropy refine, chunk by chunk in order: where the shift the refine started
from (`seeds[nn]`: the boundary measurement, or the previous iteration's shift) overlaps the
earlier chunks, as finally placed, at significantly more sites than the refined shift
(`_overlap_leads`, weighted, `_TIE_Z`, within `_CC_VERIFY_RADIUS`), keep the seed. The inter
cost's pull from unrelated neighbors is unbounded: on hand-built data the refine left a correct
60 nm measurement for 93 nm, with no site of the chunk left within 30 nm of the previous chunk,
and on simulated sparse data it moved a chunk measured against chunk 1 (66 shared sites) by
490 nm, pulled by a misplaced chunk between them. All earlier chunks are the reference, not
only the previous one, since a chunk may be placed by its overlap with chunks before that.
"""
function _keep_seed_if_refine_loses_overlap!(model::LegendrePolynomial, smld::SMLD,
                                             seeds::Vector{Vector{Float64}}; verbose::Int = 0)
    n_dims = nDims(smld)
    earlier = similar(smld.emitters, 0)   # the earlier chunks' localizations, as placed
    for nn in 1:smld.n_datasets
        cur = _intra_only_dataset(smld, model, nn)
        isempty(cur.emitters) && continue
        if !isempty(earlier) && model.inter[nn].dm != seeds[nn]
            ref = typeof(smld)(earlier, smld.camera, smld.n_frames, 1, copy(smld.metadata))
            tree = _coord_tree(ref, n_dims)
            in_refined = _overlap_inliers(cur, model.inter[nn].dm, tree, _CC_VERIFY_RADIUS, n_dims)
            in_seed = _overlap_inliers(cur, seeds[nn], tree, _CC_VERIFY_RADIUS, n_dims)
            lead = _overlap_leads(in_seed, in_refined; z = _TIE_Z,
                                  w = _occupancy_weights(cur, _disagreeing(in_seed, in_refined)))
            if verbose > 1
                w_all = _occupancy_weights(cur)
                @info("SMLMDriftCorrection: chunk $nn refine guard: seed $(round.(1000 .* seeds[nn]; digits = 1)) nm " *
                      "sites $(round(_occupancy(w_all, in_seed); digits = 1)), refined " *
                      "$(round.(1000 .* model.inter[nn].dm; digits = 1)) nm sites $(round(_occupancy(w_all, in_refined); digits = 1)), " *
                      "seed kept = $lead")
            end
            lead && (model.inter[nn].dm .= seeds[nn])
        end
        for e in cur.emitters
            e.x -= model.inter[nn].dm[1]; e.y -= model.inter[nn].dm[2]
            n_dims == 3 && (e.z -= model.inter[nn].dm[3])
            push!(earlier, e)
        end
    end
    return model
end

"""
Estimate endpoint uncertainty from boundary gaps between adjacent chunks.

After intra-dataset fits, the discontinuity at each boundary measures
how uncertain the polynomial endpoints are. Each gap has contributions
from both sides, so σ_endpoint ≈ mean(|gap|) / sqrt(2).

Returns regularization lambda = 1 / σ² for use with findinter!.
"""
function _estimate_continuous_lambda(model::LegendrePolynomial, verbose::Int)
    ndims = model.intra[1].ndims
    n_datasets = model.ndatasets

    if n_datasets < 2
        return 0.0
    end

    # Collect boundary gap magnitudes across all dimensions and boundaries
    gaps = Float64[]
    for nn = 2:n_datasets
        ep = endpoint_drift(model.intra[nn-1])
        sp = startpoint_drift(model.intra[nn])
        for dim in 1:ndims
            push!(gaps, abs(ep[dim] - sp[dim]))
        end
    end

    σ_endpoint = mean(gaps) / sqrt(2)

    # Floor to prevent extreme lambda from tiny gaps
    σ_endpoint = max(σ_endpoint, 0.001)  # at least 1nm

    λ = 1.0 / σ_endpoint^2

    if verbose > 0
        @info("SMLMDriftCorrection: continuous regularization σ_endpoint=$(round(σ_endpoint*1000, digits=1))nm, λ=$(round(λ, digits=1))")
    end

    return λ
end

"""
Normalize inter-shifts for continuous mode so drift at (DS=1, frame=1) = 0.
"""
function _normalize_continuous!(model::LegendrePolynomial)
    ndims = model.intra[1].ndims
    for dim in 1:ndims
        offset = evaluate_at_frame(model.intra[1].dm[dim], 1) + model.inter[1].dm[dim]
        for nn = 1:model.ndatasets
            model.inter[nn].dm[dim] -= offset
        end
    end
end

"""
Apply final corrections, handling chunking if applicable.
"""
function _apply_final_corrections(smld_original::SMLD, smld_work::SMLD,
                                   model::LegendrePolynomial,
                                   chunk_info, dataset_mode::Symbol)
    if chunk_info !== nothing && chunk_info.n_chunks > 1
        smld_work_corrected = correctdrift(smld_work, model)

        smld_corrected = deepcopy(smld_original)
        is_3d = nDims(smld_original) == 3
        for i in eachindex(smld_original.emitters)
            smld_corrected.emitters[i].x = smld_work_corrected.emitters[i].x
            smld_corrected.emitters[i].y = smld_work_corrected.emitters[i].y
            if is_3d
                smld_corrected.emitters[i].z = smld_work_corrected.emitters[i].z
            end
        end
        return smld_corrected
    else
        return correctdrift(smld_work, model)
    end
end

"""
Compute entropy of corrected SMLD.
"""
function _compute_entropy(smld::SMLD, maxn::Int)
    x = Float64[e.x for e in smld.emitters]
    y = Float64[e.y for e in smld.emitters]
    σ_x = Float64[e.σ_x for e in smld.emitters]
    σ_y = Float64[e.σ_y for e in smld.emitters]

    if nDims(smld) == 3
        z = Float64[e.z for e in smld.emitters]
        σ_z = Float64[e.σ_z for e in smld.emitters]
        return ub_entropy(x, y, z, σ_x, σ_y, σ_z; maxn=maxn)
    else
        return ub_entropy(x, y, σ_x, σ_y; maxn=maxn)
    end
end

"""
    _entropy_progress(prev, current, constant) -> Float64

Relative improvement from entropy `prev` to `current` (values of `_compute_entropy`) of
their drift-dependent part, the mean neighbor term: `(prev - current) / (prev - constant)`,
`constant` the drift-independent `_entropy_constant`. Negative when the entropy rose.
"""
function _entropy_progress(prev::Real, current::Real, constant::Real)
    return (prev - current) / max(abs(prev - constant), eps())
end

"""
The drift-independent part of `_compute_entropy(smld, maxn)`, its value were every
localization to coincide with its k = min(maxn, N - 1) nearest others: the mean entropy of the
localizations' Gaussians (`_component_entropy_mean`), which correction does not change, plus
log(N / (k + 1)). The entropy less this is the drift-dependent part,
log(k + 1) - mean log(1 + Σ_j exp(-KL_ij)), between 0 and log(k + 1).
"""
function _entropy_constant(smld::SMLD, maxn::Int)
    σ_x = Float64[e.σ_x for e in smld.emitters]
    σ_y = Float64[e.σ_y for e in smld.emitters]
    N = length(σ_x)
    k = min(maxn, N - 1)
    h = nDims(smld) == 3 ? _component_entropy_mean(σ_x, σ_y, Float64[e.σ_z for e in smld.emitters]) :
                           _component_entropy_mean(σ_x, σ_y)
    return h + log(N / (k + 1))
end
