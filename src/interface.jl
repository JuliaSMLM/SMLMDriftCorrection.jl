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
- `:iterative`: Iterates intra↔inter until both inter and intra parameter changes fall below `convergence_tol`, or the entropy cost plateaus (relative improvement of its drift-dependent part < 1e-4, both dataset modes); a pass that raises the entropy ends the loop (continuous mode undoes it; registered mode keeps its shifts between datasets, which the overlap check chose, and its intra models only if they lower the entropy)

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
        # the degree of the polynomials the fit uses: a warm start's (a degree-2 warm start with
        # degree = 1 was checked for two distinct frames and fit with three coefficients)
        fit_degree = warm_start === nothing ? degree : warm_start.intra[1].dm[1].degree
        n_locs_total = length(smld_work.emitters)
        n_locs_required = calculate_n_locs_required(smld_work.n_frames;
            degree=fit_degree, σ_loc=σ_loc, σ_target=σ_target,
            safety_factor=roi_safety_factor)

        # Only subsample if we have significantly more data than needed (2x threshold)
        if n_locs_total > 2 * n_locs_required
            roi = find_dense_roi(smld_work, n_locs_required)
            smld_roi = filter_emitters(smld_work, roi)
            # The fit applies each dataset's polynomial to all its localizations, so the region
            # must hold localizations of each dataset wherever in time it has any; elsewhere the
            # polynomial is extrapolated (a chunk seen by the region in 200 of its 2000 frames
            # put its other localizations 4.4 μm off). Otherwise fit all localizations.
            uncovered = _roi_frame_gaps(smld_work, smld_roi, frame_counts)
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

    # Continue with iterative refinement. The history and the iteration count describe this call:
    # they start at the model it was given, on this input and maxn, counted as the first entry as
    # a fresh run counts its singlepass start. Appending to the previous history mixed entropies
    # of other data or another maxn into one series (a maxn 1 -> 100 continuation showed a pass
    # that raised the entropy as a fall).
    iter_result = _driftcorrect_iterate!(model, smld_work, dataset_mode, maxn, max_iterations,
                                          convergence_tol, verbose,
                                          1, Float64[];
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
        cc_shift = _cc_shift(smld_ref, smld_n; histbinsize=0.05)
        if _cc_too_far(cc_shift)
            dropped[nn] = Float64.(cc_shift[1:n_dims])
        else
            _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n, tree_ref, n_dims; ref = smld_ref)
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

        cc_shift = _cc_shift(smld_merged, smld_n; histbinsize=0.05)
        if _cc_too_far(cc_shift)
            dropped[nn] = Float64.(cc_shift[1:n_dims])
        else
            _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n,
                                       _coord_tree(smld_merged, n_dims), n_dims; ref = smld_merged)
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
                        _accept_if_better_overlap!(model.inter[nn].dm, cc_shift, smld_n, tree_ref, n_dims; ref = smld_ref)
                    end
                    if verbose > 0
                        new_mag = sqrt(sum(model.inter[nn].dm.^2)) * 1000
                        @info("SMLMDriftCorrection: DS$nn re-aligned: $(round(new_mag, digits=1)) nm")
                    end
                end
            end
        end
    end

    # the helper applies the model's intra polynomials itself: pass the input, not `smld`, which
    # they have already corrected (with a warm start, a dropped 5.1 μm shift went unreported)
    _warn_dropped_cc!(model, smld_in, dropped, fill(false, n_datasets))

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
        unanchored = _ccseed_inter_continuous!(model, smld; verbose=verbose)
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
        # a chunk no measurement ties to chunk 1 is placed between the chunks that are
        _interpolate_unanchored!(model, smld, unanchored)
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
    # Each pass is compared with the entropy of the model it started from, computed here on this
    # call's data and maxn. It starts an empty history (a fresh :iterative run after its singlepass
    # start, and every continuation); a retry continues its own run's history, on the same data
    # and maxn.
    prev_entropy = _compute_entropy(correctdrift(smld, model), maxn)
    isempty(history) && push!(history, prev_entropy)
    # continuous chunks no measurement ties to chunk 1 are placed between the chunks that are,
    # after every pass (`_interpolate_unanchored!`)
    unanchored = dataset_mode == :continuous ? _unanchored_chunks(model, smld) : Int[]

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
            _interpolate_unanchored!(model, smld, unanchored)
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
    _roi_frame_gaps(full, roi, frame_counts; nbins = 20) -> Vector{Int}

Datasets whose time the `auto_roi` region does not cover. Over the frames dataset `d` is
observed in (`full`, from its first to its last, `span` frames), it is listed when:
- a part of that span, split into `min(nbins, span)` equal parts, holds localizations in
  `full` but none in `roi`;
- the first or last frame it is observed in differs between `roi` and `full` by more than
  1% of the span (at least one frame).
`roi`'s frames are among `full`'s, so covering every part that holds localizations takes at
least as many distinct frames as such parts, up to `nbins`: enough to constrain a polynomial of
degree below `nbins`. The fit applies a dataset's polynomial to all its localizations, so where the region has none
of them the correction is the polynomial extrapolated (a dataset with no localization in the
region keeps its starting model). The parts and the tolerance were fractions of the dataset's
frames before: a dataset observed in frames 901-940 of 2000 was covered by a region holding
frames 920 and 921, and a degree-1 fit left 78 nm between the frames outside it.
`frame_counts` gives the number of datasets.
"""
function _roi_frame_gaps(full::SMLD, roi::SMLD, frame_counts::Vector{Int}; nbins::Int = 20)
    n = length(frame_counts)
    frames_full = [Set{Int}() for _ in 1:n]
    frames_roi = [Set{Int}() for _ in 1:n]
    for e in full.emitters
        1 <= e.dataset <= n && push!(frames_full[e.dataset], e.frame)
    end
    for e in roi.emitters
        1 <= e.dataset <= n && push!(frames_roi[e.dataset], e.frame)
    end
    function gap(d)
        isempty(frames_full[d]) && return false
        isempty(frames_roi[d]) && return true
        f0, f1 = extrema(frames_full[d])
        span = f1 - f0 + 1
        nb = min(nbins, span)
        part(f) = clamp(cld((f - f0 + 1) * nb, span), 1, nb)
        in_full = falses(nb); in_roi = falses(nb)
        foreach(f -> in_full[part(f)] = true, frames_full[d])
        foreach(f -> in_roi[part(f)] = true, frames_roi[d])
        any(in_full .& .!in_roi) && return true
        tol = max(1, cld(span, 100))
        return minimum(frames_roi[d]) - f0 > tol || f1 - maximum(frames_roi[d]) > tol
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
KDTree over an SMLD's localization coordinates (Float64), for the overlap scores (`_overlap_inliers`).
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
evidence for the incumbent. Where the two lie within `_CC_VERIFY_RADIUS` of each other and
the reference localizations `ref` (those of `tree`) are given, occupancy cannot tell them
apart and the incumbent is kept only where it overlaps significantly more precisely
(`_soft_leads`): with sites flagged whole (`_overlap_inliers`), a hairline occupancy lead
kept a dataset of a randomized scenario at its starting zero, 10 nm from a CC within 0.5 nm
of the truth. Returns whether `cand` was accepted.
"""
function _accept_if_better_overlap!(inter::Vector{Float64}, cand, sd::SMLD, tree, n_dims::Int;
                                    ref::Union{Nothing,SMLD} = nothing)
    c = Float64.(cand[1:n_dims])
    if ref !== nothing && norm(c .- inter) <= _CC_VERIFY_RADIUS
        _soft_leads(sd, inter, c, ref, tree, n_dims) && return false
        inter .= c
        return true
    end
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
CC and fall back to endpoint chaining at that boundary, naming the chunk in their own warning
(`_ccseed_inter_continuous!`) where it is left unanchored. The dropped CC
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
        in_kept = _overlap_inliers(sd, kept, tree, _CC_VERIFY_RADIUS, n_dims; site = false)
        cands = [dropped[d]]
        fresh = findshift(ref, sd; histbinsize=0.05, maxcount=_CC_MAXCOUNT)
        _cc_too_far(fresh) && push!(cands, Float64.(fresh[1:n_dims]))
        for c in cands
            in_c = _overlap_inliers(sd, c, tree, _CC_VERIFY_RADIUS, n_dims; site = false)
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
                cc = _cc_shift(ds1, sd; histbinsize=0.05)
                if _cc_too_far(cc)
                    dropped[d] = Float64.(cc[1:n_dims])
                    continue
                end
                _accept_if_better_overlap!(model.inter[d].dm, cc, sd, tree1, n_dims; ref = ds1)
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
            cc = _cc_shift(ref, sd; histbinsize=0.05)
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
Seed continuous-mode inter-shifts by measuring each chunk's placement by cross-correlation
(FFT), with endpoint chaining as the fallback. The CC histograms are capped at
`_CC_MAXCOUNT` localizations per bin to limit how much any heavily populated bin counts, so
a single bright spot no longer captures the peak (an aggregate spread over many bins still
can).

Continuous chunks share structure (same FOV, consecutive in time), so the inter shift
across each boundary can be *measured* rather than *extrapolated* from the polynomial
endpoints. Per boundary into chunk n (from `last`, the last earlier chunk with
localizations), two candidates are formed: the CC-measured placement, `inter[last]` plus the
cross-correlation of the two intra-corrected chunks in their own coordinates, and the
endpoint-chained placement `inter[n-1] + endpoint(n-1) - startpoint(n)`. Both are scored
against chunk `last` as placed.
- Where they agree within `_CC_VERIFY_RADIUS`, the CC is kept unless the endpoint candidate
  leads it in precision-scaled occupancy (`_soft_leads`), as a localization-precision-scale
  difference the 30 nm overlap radius cannot see.
- Otherwise the CC is kept where its occupancy leads the endpoint candidate's
  (`_overlap_leads`, weighted, `_TIE_Z`) and beats chance (`_beats_chance` against
  `_chance_occupancy`); otherwise the endpoint candidate is used.
- A CC whose step (the cross-correlation itself) has a component over 5 μm is dropped,
  as in every tier.

A placement is measured where its occupancy beats chance, and anchored where measurements tie
it to chunk 1 (the first chunk with localizations): that chunk itself, or a chunk measured
against an anchored previous chunk. A chunk not anchored is cross-correlated against all
anchored chunks together; that shift replaces its placement where it leads it and beats
chance, and confirms it where it agrees within `_CC_VERIFY_RADIUS` and beats chance; either
way the chunk is then anchored. After the forward pass, chunks still not anchored are tried
again against all anchored chunks, later ones included, until none changes; a chunk placed
by this moves the chunks measured against it with it. The 5 μm limit for these
cross-correlations applies to the step from the nearest anchored chunk. One warning names
the chunks left unanchored, and those whose CC was refused over 5 μm although it overlapped
beyond chance.

Measuring avoids two endpoint-chaining failure modes: slow directional residual
accumulation, and a single bad boundary propagated down the cumulative chain when
a degree-d polynomial extrapolates poorly at t=±1.
"""
function _ccseed_inter_continuous!(model::LegendrePolynomial, smld::SMLD; verbose::Int=0)
    n_dims = nDims(smld)
    n_datasets = smld.n_datasets
    n_datasets < 2 && return Int[]
    model.inter[1].dm .= 0.0

    # intra-corrected chunks in their own coordinates (copies), and placed by a shift
    chunks = [_intra_only_corrected(smld, model, d) for d in 1:n_datasets]
    function placed_copy(d)
        sd = deepcopy(chunks[d])
        for e in sd.emitters
            e.x -= model.inter[d].dm[1]; e.y -= model.inter[d].dm[2]
            n_dims == 3 && (e.z -= model.inter[d].dm[3])
        end
        return sd
    end
    as_smld(ems) = typeof(smld)(ems, smld.camera, smld.n_frames, 1, copy(smld.metadata))

    n_cc = 0; n_ep = 0; n_union = 0
    anchored = falses(n_datasets)
    # A chunk not anchored is placed relative to another: the chunk its CC or endpoint
    # prediction used (`depends_on`), and whether that placement beat chance (`dep_measured`).
    depends_on = zeros(Int, n_datasets)
    dep_measured = falses(n_datasets)
    refused_far = Int[]                   # a CC over 5 μm that overlapped beyond chance was refused
    placed = similar(smld.emitters, 0)    # the anchored chunks, placed
    add_placed!(d) = append!(placed, placed_copy(d).emitters)
    w_all = [_occupancy_weights(c) for c in chunks]

    # Cross-correlate chunk d against the anchored chunks together (`placed`). Where that
    # overlaps them significantly better than the current placement and than chance, it
    # places d; where it agrees with the current placement and beats chance, it confirms it.
    # Returns whether d is now anchored. The 5 μm limit applies to the step from chunk `near`.
    function try_anchored!(d, near)
        isempty(placed) && return false
        ref = as_smld(placed)
        cc_u = _cc_shift(ref, chunks[d]; histbinsize=0.02)
        if _cc_too_far(cc_u .- model.inter[near].dm)
            verbose > 1 && @info("SMLMDriftCorrection: chunk $d against the anchored chunks: CC " *
                                 "$(round.(1000 .* cc_u; digits = 1)) nm refused (over 5 μm from chunk $near)")
            return false
        end
        inter_u = Float64[Float64(cc_u[k]) for k in 1:n_dims]
        inter_now = copy(model.inter[d].dm)
        tree_u = _coord_tree(ref, n_dims)
        in_u = _overlap_inliers(chunks[d], inter_u, tree_u, _CC_VERIFY_RADIUS, n_dims)
        in_now = _overlap_inliers(chunks[d], inter_now, tree_u, _CC_VERIFY_RADIUS, n_dims)
        chance_u = _chance_occupancy(chunks[d], ref, w_all[d], n_dims)
        beats_u = _beats_chance(_occupancy(w_all[d], in_u), chance_u)
        verbose > 1 && @info("SMLMDriftCorrection: chunk $d against the anchored chunks: CC " *
                             "$(round.(1000 .* inter_u; digits = 1)) nm, sites $(round(_occupancy(w_all[d], in_u); digits = 1)), " *
                             "current placement $(round(_occupancy(w_all[d], in_now); digits = 1)), chance $(round(chance_u; digits = 1))")
        beats_u || return false
        norm(inter_u .- inter_now) <= _CC_VERIFY_RADIUS && return true
        if _overlap_leads(in_u, in_now; z = _TIE_Z, w = _occupancy_weights(chunks[d], _disagreeing(in_u, in_now)))
            model.inter[d].dm .= inter_u
            n_union += 1
            return true
        end
        return false
    end

    # Move the chunks placed relative to chunk d by the change `delta` in its placement.
    function move!(d, delta)
        for j in 1:n_datasets
            if depends_on[j] == d && !anchored[j]
                model.inter[j].dm .+= delta
                move!(j, delta)
            end
        end
    end
    # Anchor chunk d at its current placement; the chunks placed relative to it move by the
    # change `delta` in its placement, and those measured against it are anchored in turn.
    function anchor!(d, delta)
        anchored[d] = true
        add_placed!(d)
        for j in 1:n_datasets
            if depends_on[j] == d && !anchored[j]
                model.inter[j].dm .+= delta
                dep_measured[j] && !isempty(chunks[j].emitters) ? anchor!(j, delta) : move!(j, delta)
            end
        end
    end

    first_ne = findfirst(c -> !isempty(c.emitters), chunks)
    first_ne === nothing && return Int[]
    # chunks before the first with localizations have none: chain their placements
    for nn in 2:first_ne
        ep = endpoint_drift(model.intra[nn-1]) .- startpoint_drift(model.intra[nn])
        model.inter[nn].dm .= model.inter[nn-1].dm .+ ep; n_ep += 1
    end
    anchor!(first_ne, zeros(n_dims))
    last = first_ne
    for nn in (first_ne + 1):n_datasets
        cur = chunks[nn]
        # endpoint-chained candidate (always available, even where CC can't lock on)
        ep = endpoint_drift(model.intra[nn-1]) .- startpoint_drift(model.intra[nn])
        inter_ep = Float64[model.inter[nn-1].dm[k] + Float64(ep[k]) for k in 1:n_dims]
        if isempty(cur.emitters)
            model.inter[nn].dm .= inter_ep; n_ep += 1
            depends_on[nn] = nn - 1
            continue
        end
        ref = placed_copy(last)   # the last chunk with localizations, placed
        tree = _coord_tree(ref, n_dims)
        in_ep = _overlap_inliers(cur, inter_ep, tree, _CC_VERIFY_RADIUS, n_dims)
        # The CC of the two chunks in their own coordinates is the step at this boundary; the
        # placement adds the previous chunk's. Cross-correlating against the placed chunk
        # dropped sites the placement moved outside the camera field (three chunks 3 μm apart:
        # chunk 3 left at 3 μm).
        step = _cc_shift(chunks[last], cur; histbinsize=0.02)
        measured = false   # the placement's overlap with the previous chunk beats chance
        # A cross-correlation picks the best of many shifts, so it overlaps a few sites even
        # where the chunks share nothing; a placement counts as measured only where its
        # occupancy beats that chance level significantly (`_beats_chance`).
        chance = _chance_occupancy(cur, ref, w_all[nn], n_dims)
        occ_ep = _occupancy(w_all[nn], in_ep)
        if !_cc_too_far(step)
            inter_cc = Float64[model.inter[last].dm[k] + Float64(step[k]) for k in 1:n_dims]
            in_cc = _overlap_inliers(cur, inter_cc, tree, _CC_VERIFY_RADIUS, n_dims)
            occ_cc = _occupancy(w_all[nn], in_cc)
            verbose > 1 && @info("SMLMDriftCorrection: chunk $nn sites: CC $(round(occ_cc; digits = 1)), " *
                                 "endpoint $(round(occ_ep; digits = 1)), chance $(round(chance; digits = 1)) " *
                                 "of $(round(sum(w_all[nn]); digits = 1))")
            if norm(inter_cc .- inter_ep) <= _CC_VERIFY_RADIUS
                # Agreeing within the overlap radius, the candidates differ on the scale of the
                # localization precision, which the radius cannot see: the endpoint candidate is
                # kept where it overlaps the previous chunk significantly more precisely (an
                # endpoint step of 16 nm that the CC put at 0, at 3 nm precision).
                if _soft_leads(cur, inter_ep, inter_cc, ref, tree, n_dims)
                    model.inter[nn].dm .= inter_ep; n_ep += 1
                    measured = _beats_chance(occ_ep, chance)
                else
                    model.inter[nn].dm .= inter_cc; n_cc += 1
                    measured = _beats_chance(occ_cc, chance)
                end
            elseif _overlap_leads(in_cc, in_ep; z = _TIE_Z, w = _occupancy_weights(cur, _disagreeing(in_cc, in_ep))) &&
                   _beats_chance(occ_cc, chance)
                # Before 0.2.11 the CC was taken unless it overlapped clearly less, so where both
                # overlapped only at chance (sparse chunks of 1000 frames sharing 0-3% of their
                # sites) a noise peak placed a chunk microns off.
                model.inter[nn].dm .= inter_cc; n_cc += 1; measured = true
            else
                model.inter[nn].dm .= inter_ep; n_ep += 1
                measured = _beats_chance(occ_ep, chance)
            end
        else
            model.inter[nn].dm .= inter_ep; n_ep += 1
            measured = _beats_chance(occ_ep, chance)
            # a refused CC that overlapped beyond chance points to a stage move, not to sparse data
            in_far = _overlap_inliers(cur, Float64[model.inter[last].dm[k] + Float64(step[k]) for k in 1:n_dims],
                                      tree, _CC_VERIFY_RADIUS, n_dims)
            _beats_chance(_occupancy(w_all[nn], in_far), chance) && push!(refused_far, nn)
        end
        # Endpoint chaining extrapolates the previous chunk's polynomial, which is far off when
        # that chunk was observed in only part of its frames, and every later chunk follows it;
        # a chunk measured against a previous chunk that is itself misplaced follows it too.
        # Where the placement is not tied to chunk 1, cross-correlate against the anchored
        # chunks together (a middle chunk seen in 200 of its 2000 frames put the next, fully
        # observed chunk 4.2 μm off; against chunk 1, a few nm).
        used_ep = model.inter[nn].dm == inter_ep
        inter_before = copy(model.inter[nn].dm)
        if measured && anchored[last]
            anchor!(nn, zeros(n_dims))
        elseif try_anchored!(nn, findlast(anchored))
            anchor!(nn, model.inter[nn].dm .- inter_before)
        else
            depends_on[nn] = used_ep ? nn - 1 : last
            dep_measured[nn] = measured
        end
        verbose > 1 && @info("SMLMDriftCorrection: chunk $nn placed at $(round.(1000 .* model.inter[nn].dm; digits = 1)) nm " *
                             "(endpoint candidate $(round.(1000 .* inter_ep; digits = 1)) nm; measured = $measured, " *
                             "anchored = $(anchored[nn]))")
        last = nn
    end
    # A chunk not tied to chunk 1 may share sites with a later anchored chunk: try again against
    # all anchored chunks (populations A, B, A and B in three chunks: chunk 2 is placed by chunk 3).
    changed = true
    while changed
        changed = false
        for nn in 2:n_datasets
            (anchored[nn] || isempty(chunks[nn].emitters)) && continue
            near = argmin(d -> anchored[d] ? abs(d - nn) : typemax(Int), 1:n_datasets)
            inter_before = copy(model.inter[nn].dm)
            if try_anchored!(nn, near)
                anchor!(nn, model.inter[nn].dm .- inter_before)
                changed = true
            end
        end
    end
    unanchored = [d for d in 1:n_datasets if !anchored[d] && !isempty(chunks[d].emitters)]
    verbose > 0 && @info("SMLMDriftCorrection: continuous CC-seed — $n_cc/$(n_datasets-1) " *
                         "boundaries from cross-correlation, $n_union against the chunks tied to chunk 1, " *
                         "$n_ep from endpoint fallback")
    if !isempty(unanchored)
        far = intersect(refused_far, unanchored)
        @warn("SMLMDriftCorrection: continuous mode could not tie the placement of chunk(s) $(unanchored): " *
              "no placement overlaps the chunks tied to chunk 1 beyond chance. A chunk between two tied chunks is " *
              "placed by interpolating their drift, one after the last tied chunk by holding its drift. Where the " *
              "data is sparse, longer chunks share more sites." *
              (isempty(far) ? "" : " For chunk(s) $(far) a cross-correlation shift over 5 μm that overlaps " *
                                   "beyond chance was refused: did the stage move?"))
    end
    return unanchored
end

"""
Whether occupancy `occ` exceeds the chance level `chance` (`_chance_occupancy`) significantly:
by more than `_TIE_Z` standard deviations of a Poisson count with mean `chance` (plus one, so
that a single coincident site is not evidence where chance is near zero).
"""
_beats_chance(occ, chance) = occ - chance > _TIE_Z * sqrt(chance + 1)

"""
Occupancy (`_occupancy` with weights `w`) that `cur` reaches by chance at the best capped
cross-correlation shift against `ref`. The cross-correlation picks the best of many shifts,
so its overlap exceeds that at a fixed shift even where nothing is shared. The shift and
overlap are taken against a copy of `ref` whose structure is destroyed and whose density and
multiplicity are kept: the localizations of each `_OCC_SEP` cell (a site) move together by a
step of 0.3 to 1 μm in a direction of their own (in x and y), drawn by a fixed hash of the
cell so the result is reproducible, and wrap around inside the camera field (which keeps the
histogram field, and the FFT, the size of the measurement's). A reflection of `ref` as the
control (0.2.11 development) matched a sample symmetric under it (40 sites and their point
reflections: a fully supported 400 nm shift was refused) and any lattice (a grid of sites 60 nm
apart between chunks stayed at 0).
"""
function _chance_occupancy(cur::SMLD, ref::SMLD, w::Vector{Float64}, n_dims::Int)
    x0, x1 = first(ref.camera.pixel_edges_x), last(ref.camera.pixel_edges_x)
    y0, y1 = first(ref.camera.pixel_edges_y), last(ref.camera.pixel_edges_y)
    wrap(v, lo, hi) = lo <= v <= hi ? v : lo + mod(v - lo, hi - lo)
    cell(e) = (floor(Int, e.x / _OCC_SEP), floor(Int, e.y / _OCC_SEP),
               n_dims == 3 ? floor(Int, e.z / _OCC_SEP) : 0)
    scr = deepcopy(ref)
    for e in scr.emitters
        h = _splitmix(UInt64(1))
        for c in cell(e)
            h = _splitmix(h ⊻ reinterpret(UInt64, Int64(c)))
        end
        r = 0.3 + 0.7 * _unit(h)
        θ = 2π * _unit(_splitmix(h))
        e.x = wrap(e.x + r * cos(θ), x0, x1)
        e.y = wrap(e.y + r * sin(θ), y0, y1)
    end
    cc0 = findshift(scr, cur; histbinsize=0.02, maxcount=_CC_MAXCOUNT)
    in0 = _overlap_inliers(cur, Float64[Float64(cc0[d]) for d in 1:n_dims],
                           _coord_tree(scr, n_dims), _CC_VERIFY_RADIUS, n_dims)
    return _occupancy(w, in0)
end

"SplitMix64 step: a fixed integer hash (deterministic across Julia versions)."
function _splitmix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

"A hash mapped to [0, 1)."
_unit(h::UInt64) = (h >> 11) * 2.0^-53

"""
After the continuous entropy refine, chunk by chunk in order: where the shift the refine started
from (`seeds[nn]`: the boundary measurement, or the previous iteration's shift) overlaps the
earlier chunks, as finally placed, at significantly more sites than the refined shift
(`_overlap_leads`, weighted, `_TIE_Z`, within `_CC_VERIFY_RADIUS`), or overlaps them
significantly more precisely (`_soft_leads`, on the scale of the localization precision), keep
the seed. The inter cost's pull from unrelated neighbors is unbounded: on hand-built data the
refine left a correct 60 nm measurement for 93 nm, with no site of the chunk left within 30 nm
of the previous chunk, and with the unrelated sites placed closer for 86.7 nm, every site still
within 30 nm (2 nm precision); on simulated sparse data it moved a chunk measured against chunk
1 (66 shared sites) by 490 nm, pulled by a misplaced chunk between them. All earlier chunks are
the reference, not only the previous one, since a chunk may be placed by its overlap with
chunks before that.
"""
function _keep_seed_if_refine_loses_overlap!(model::LegendrePolynomial, smld::SMLD,
                                             seeds::Vector{Vector{Float64}}; verbose::Int = 0)
    n_dims = nDims(smld)
    earlier = similar(smld.emitters, 0)   # the earlier chunks' localizations, as placed
    for nn in 1:smld.n_datasets
        cur = _intra_only_corrected(smld, model, nn)
        isempty(cur.emitters) && continue
        if !isempty(earlier) && model.inter[nn].dm != seeds[nn]
            ref = typeof(smld)(earlier, smld.camera, smld.n_frames, 1, copy(smld.metadata))
            tree = _coord_tree(ref, n_dims)
            in_refined = _overlap_inliers(cur, model.inter[nn].dm, tree, _CC_VERIFY_RADIUS, n_dims)
            in_seed = _overlap_inliers(cur, seeds[nn], tree, _CC_VERIFY_RADIUS, n_dims)
            lead = _overlap_leads(in_seed, in_refined; z = _TIE_Z,
                                  w = _occupancy_weights(cur, _disagreeing(in_seed, in_refined))) ||
                   _soft_leads(cur, seeds[nn], model.inter[nn].dm, ref, tree, n_dims)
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
    _unanchored_chunks(model, smld) -> Vector{Int}

Continuous chunks with localizations whose placement, as the model holds it, no overlap ties
to the first chunk with localizations: starting from that chunk, a chunk is tied where its
occupancy against the chunks tied so far (as placed) beats chance (`_beats_chance`,
`_chance_occupancy`), repeated until none is added. `_ccseed_inter_continuous!` finds the same
chunks while it places them; this recomputes them for a model it did not seed (the `:iterative`
loop, a continuation).
"""
function _unanchored_chunks(model::LegendrePolynomial, smld::SMLD)
    n_dims = nDims(smld)
    chunks = [_intra_only_corrected(smld, model, d) for d in 1:smld.n_datasets]
    has = [!isempty(c.emitters) for c in chunks]
    first_ne = findfirst(has)
    first_ne === nothing && return Int[]
    placed_copy(d) = [begin
            ec = deepcopy(e)
            ec.x -= model.inter[d].dm[1]; ec.y -= model.inter[d].dm[2]
            n_dims == 3 && (ec.z -= model.inter[d].dm[3])
            ec
        end for e in chunks[d].emitters]
    anchored = falses(smld.n_datasets); anchored[first_ne] = true
    placed = placed_copy(first_ne)
    changed = true
    while changed
        changed = false
        for d in 1:smld.n_datasets
            (anchored[d] || !has[d]) && continue
            ref = typeof(smld)(placed, smld.camera, smld.n_frames, 1, copy(smld.metadata))
            w = _occupancy_weights(chunks[d])
            occ = _occupancy(w, _overlap_inliers(chunks[d], model.inter[d].dm, _coord_tree(ref, n_dims),
                                                 _CC_VERIFY_RADIUS, n_dims))
            if _beats_chance(occ, _chance_occupancy(chunks[d], ref, w, n_dims))
                anchored[d] = true; changed = true
                append!(placed, placed_copy(d))
            end
        end
    end
    return [d for d in 1:smld.n_datasets if has[d] && !anchored[d]]
end

"""
    _interpolate_unanchored!(model, smld, unanchored) -> model

Place each chunk in `unanchored` (chunks with localizations that no measurement ties to the
first chunk) by the drift of the tied chunks around it: between two tied chunks, the total drift
(inter shift plus polynomial) runs linearly in time from the drift at the last frame of the
nearest tied chunk before to the drift at the first frame of the nearest tied chunk after; after
the last tied chunk, it holds that chunk's drift at its last frame. The chunk's polynomial
becomes that line (its higher coefficients zero; with degree 0, the drift at the mean frame of
its localizations). Time is the acquisition's frame: chunk `d` starts after the frames of chunks
1 to d-1.

Such a chunk shares no more sites with the others than chance, and its own polynomial is fitted
to few localizations, often in a short part of its frames: on simulated sparse data with a middle
chunk observed in 200 of its 2000 frames, its polynomial spanned 200-500 nm across those frames
and its placement extrapolated from it left it 1-24 μm off; interpolated, 2-15 nm (a nearly dark
chunk among dense ones: 235-248 nm, interpolated 2-3 nm). After the last tied chunk nothing in
the data bounds the drift; holding it is the least the data supports.
"""
function _interpolate_unanchored!(model::LegendrePolynomial, smld::SMLD, unanchored::Vector{Int})
    isempty(unanchored) && return model
    n_dims = model.intra[1].ndims
    N = model.ndatasets
    has = falses(N)
    for e in smld.emitters
        1 <= e.dataset <= N && (has[e.dataset] = true)
    end
    tied(d) = has[d] && !(d in unanchored)
    counts = [_frame_count(model.intra[d]) for d in 1:N]
    start = cumsum([0; counts[1:end-1]])          # frames before chunk d
    for c in unanchored
        p = findlast(d -> tied(d), 1:(c - 1))
        p === nothing && continue
        q = findfirst(d -> tied(d), (c + 1):N)
        g0 = start[p] + counts[p]; D0 = drift_at_frame(model, p, counts[p])
        if q === nothing
            slope = zeros(n_dims)                       # hold the last tied chunk's drift
        else
            q += c
            g1 = start[q] + 1; D1 = drift_at_frame(model, q, 1)
            slope = (D1 .- D0) ./ (g1 - g0)             # per frame
        end
        F = counts[c]
        deg = model.intra[c].dm[1].degree
        if deg == 0
            fr = [e.frame for e in smld.emitters if e.dataset == c]
            gm = start[c] + sum(fr) / length(fr)
            model.inter[c].dm .= D0 .+ slope .* (gm - g0)
        else
            gmid = start[c] + (F + 1) / 2
            model.inter[c].dm .= D0 .+ slope .* (gmid - g0)
            for k in 1:n_dims
                coef = zeros(deg)
                coef[1] = slope[k] * (F - 1) / 2         # P1(t) = t, t = 2(f - 1)/(F - 1) - 1
                model.intra[c].dm[k].coefficients = coef
            end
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
