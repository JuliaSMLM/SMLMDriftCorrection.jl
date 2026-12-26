"""
    filter_emitters(smld, keep) -> smld

Select the emitters indexed by `keep` from the SMLD structure, returning a new
SMLD with only those emitters. `keep` may be a single positive integer, a range,
a vector of integers, or a `BitVector` mask.

# Example
```julia
smld_sub = filter_emitters(smld, [1])
length(smld_sub.emitters)  # 1
```
"""
function filter_emitters(smld::SMLD, keep::Union{AbstractVector,AbstractRange})
    return typeof(smld)(
        smld.emitters[keep],
        smld.camera,
        smld.n_frames,
        smld.n_datasets,
        copy(smld.metadata)
    )
end

function filter_emitters(smld::SMLD, keep::Integer)
    return(filter_emitters(smld, [keep]))
end

"Whether localization `e` has finite uncertainties above zero."
_known(e, is_3d::Bool) = hasproperty(e, :σ_x) && 0 < e.σ_x < Inf && 0 < e.σ_y < Inf && (!is_3d || 0 < e.σ_z < Inf)

"""
    _usable(smld; uncertainties = true, name = "") -> BitVector

Which localizations a fit can use: those with a finite position and finite uncertainties above
zero. A fitter writes `Inf` for a fit that failed (GaussMLE does). One such localization makes the
entropy `NaN` at every drift, and the fit then left the drift in the data with
`converged = true`. A warning, begun with `name`, counts the localizations a fit leaves out.

Where no localization has such uncertainties, a fit that can do without them
(`uncertainties = false`) uses all finite positions; any other throws an `ArgumentError`.
"""
function _usable(smld::SMLD; uncertainties::Bool = true, name::String = "")
    emitters = smld.emitters
    isempty(emitters) && return trues(0)
    is_3d = nDims(smld) == 3
    placed(e) = isfinite(e.x) && isfinite(e.y) && (!is_3d || isfinite(e.z))
    usable = BitVector(placed(e) && _known(e, is_3d) for e in emitters)
    any(usable) || uncertainties || (usable = BitVector(placed(e) for e in emitters))
    any(usable) || throw(ArgumentError("$(name)none of the $(length(emitters)) localizations has a finite position " *
        (uncertainties ? "and finite uncertainties above 0, which the entropy needs" : "")))
    left_out = count(!, usable)
    if left_out > 0
        i = findfirst(!, usable)
        @warn("SMLMDriftCorrection: $(name)$left_out of $(length(emitters)) localizations are left out of the fit: their position " *
              "or uncertainty is not finite, or the uncertainty is not above 0, as after a failed localization fit (the first: " *
              "number $i, dataset $(emitters[i].dataset), frame $(emitters[i].frame)). The correction found is applied to them too")
    end
    return usable
end

"`smld` with the localizations `usable` marks: `smld` itself where that is all of them."
_only(smld::SMLD, usable::BitVector) = all(usable) ? smld : filter_emitters(smld, usable)

"""
Determines if the data is 2D or 3D by dispatching on the emitter type parameter.
Falls back to `hasfield` check for external emitter types (e.g. GaussMLE.Emitter2DFitSigma).
"""
nDims(::BasicSMLD{T, E}) where {T, E<:Union{Emitter2D,Emitter2DFit}} = 2
nDims(::BasicSMLD{T, E}) where {T, E<:Union{Emitter3D,Emitter3DFit}} = 3
nDims(smld::SMLD) = hasfield(typeof(first(smld.emitters)), :z) ? 3 : 2

"""
    compute_chunk_params(n_frames; chunk_frames=0, n_chunks=0)

Compute chunking parameters for continuous drift correction.
Returns (frames_per_chunk, n_chunks) where all chunks have equal size
except the last which absorbs any remainder.

# Arguments
- `n_frames`: total number of frames
- `chunk_frames`: desired frames per chunk (0 = no chunking)
- `n_chunks`: desired number of chunks (0 = no chunking)

If both are specified, `n_chunks` takes priority.
"""
function compute_chunk_params(n_frames::Int; chunk_frames::Int=0, n_chunks::Int=0)
    # Guards: absurd inputs (0-frame SMLDs, or n_chunks exceeding n_frames, or
    # chunk_frames larger than the whole acquisition) used to produce 0-sized
    # chunks and blow up downstream.
    if n_frames <= 1
        return (frames_per_chunk=max(n_frames, 1), n_chunks=1)
    end
    if n_chunks > 0
        # Cap n_chunks at n_frames; each chunk must have at least 1 frame
        n_chunks = min(n_chunks, n_frames)
        frames_per_chunk = n_frames ÷ n_chunks
        return (frames_per_chunk=frames_per_chunk, n_chunks=n_chunks)
    elseif chunk_frames > 0
        # Cap chunk_frames at n_frames, then derive n_chunks
        chunk_frames = min(chunk_frames, n_frames)
        n_chunks = max(1, round(Int, n_frames / chunk_frames))
        n_chunks = min(n_chunks, n_frames)
        frames_per_chunk = n_frames ÷ n_chunks
        return (frames_per_chunk=frames_per_chunk, n_chunks=n_chunks)
    else
        # No chunking
        return (frames_per_chunk=n_frames, n_chunks=1)
    end
end

"""
    chunk_smld(smld; chunk_frames=0, n_chunks=0)

Split an SMLD into chunks for finer-grained drift correction.
Returns a new SMLD where:
- Original dataset boundaries are preserved
- Within each dataset, frames are grouped into chunks
- New "dataset" number = (original_dataset - 1) * n_chunks + chunk_index
- Frame numbers are converted to per-chunk (1 to frames_per_chunk)

Also returns chunk metadata needed to reconstruct original structure.

# Returns
NamedTuple with:
- `smld`: chunked SMLD with reassigned dataset/frame numbers
- `n_chunks`: number of chunks per original dataset
- `frames_per_chunk`: frames in each chunk (last may have more)
- `original_n_datasets`: original number of datasets
- `original_n_frames`: original n_frames
"""
function chunk_smld(smld::SMLD; chunk_frames::Int=0, n_chunks::Int=0)
    params = compute_chunk_params(smld.n_frames; chunk_frames=chunk_frames, n_chunks=n_chunks)

    if params.n_chunks == 1
        # No chunking needed
        return (
            smld=smld,
            n_chunks=1,
            frames_per_chunk=smld.n_frames,
            original_n_datasets=smld.n_datasets,
            original_n_frames=smld.n_frames
        )
    end

    frames_per_chunk = params.frames_per_chunk
    n_chunks_per_dataset = params.n_chunks

    # Copy the emitters and relabel dataset and frame in place. Rebuilding them through a
    # constructor would accept only the emitter types that define it (GaussMLE's fit types
    # do not) and would drop fields the constructor does not take; a copy keeps every field
    # of any mutable emitter type (the package mutates x, y, z everywhere already).
    new_emitters = deepcopy(smld.emitters)

    for e in new_emitters
        # Compute which chunk this frame belongs to (1-indexed)
        # Last chunk absorbs remainder
        chunk_idx = min(n_chunks_per_dataset, ((e.frame - 1) ÷ frames_per_chunk) + 1)

        # New dataset = (original_dataset - 1) * n_chunks + chunk_idx
        new_dataset = (e.dataset - 1) * n_chunks_per_dataset + chunk_idx

        # New frame = frame within chunk
        chunk_start = (chunk_idx - 1) * frames_per_chunk + 1
        new_frame = e.frame - chunk_start + 1

        e.frame = new_frame
        e.dataset = new_dataset
    end

    # Compute frames in last chunk (absorbs remainder)
    last_chunk_frames = smld.n_frames - (n_chunks_per_dataset - 1) * frames_per_chunk

    new_n_datasets = smld.n_datasets * n_chunks_per_dataset

    chunked_smld = typeof(smld)(
        new_emitters,
        smld.camera,
        last_chunk_frames,  # Use last chunk size (>= standard) so all frames normalize to [-1,1]
        new_n_datasets,
        copy(smld.metadata)
    )

    return (
        smld=chunked_smld,
        n_chunks=n_chunks_per_dataset,
        frames_per_chunk=frames_per_chunk,
        last_chunk_frames=last_chunk_frames,
        original_n_datasets=smld.n_datasets,
        original_n_frames=smld.n_frames
    )
end

"""
    _chunk_frame_counts(chunk_info) -> Vector{Int}

Frames in each dataset of the SMLD `chunk_smld` returned with `chunk_info`: each chunk of
an original dataset has `frames_per_chunk` frames, and its last chunk also takes the
remainder (`last_chunk_frames`).
"""
function _chunk_frame_counts(chunk_info)
    nc = chunk_info.n_chunks
    nc == 1 && return fill(chunk_info.original_n_frames, chunk_info.original_n_datasets)
    return [mod1(n, nc) == nc ? chunk_info.last_chunk_frames : chunk_info.frames_per_chunk
            for n in 1:(chunk_info.original_n_datasets * nc)]
end

"""
    drift_trajectory(model; dataset=nothing, frames=nothing, cumulative=false)

Extract drift trajectory from a drift model for plotting.

# Arguments
- `model`: Polynomial or LegendrePolynomial drift model
- `dataset`: specific dataset to extract (default: all datasets)
- `frames`: frame range to evaluate within each dataset; frames past a dataset's own are left
  out (default: all of each dataset's frames; the chunks of a chunked continuous run can
  differ in length)
- `cumulative`: if true, chain datasets end-to-end by joining their polynomial endpoints,
  leaving out the inter shifts. Useful for registered acquisitions where you want to
  visualize what drift would look like without stage registration. In continuous mode
  it leaves out the shift measured at each chunk boundary; use the default there.
  Default: false.

At frames without localizations the trajectory is the fitted polynomial extrapolated.
With several datasets, `frames` are global: a dataset's frame `f` is `f` plus the frames
of all datasets before it, so a chunked acquisition is drawn on its original frame axis.
With `dataset` given, `frames` are that dataset's own frames.

With `cumulative=false` each point is the *total* drift of its dataset at that frame,
`inter[ds] + intra[ds](frame)`: the inter-dataset shift is included, so the extrema of
`x`/`y` mix the inter shift with the intra-dataset drift. For the intra-dataset drift
alone, subtract `model.inter[ds].dm` (or evaluate `model.intra[ds]`).

# Returns
NamedTuple with fields ready for plotting:
- `frames`: frame numbers (global unless `dataset` is given)
- `x`: x-drift values (μm)
- `y`: y-drift values (μm)
- `z`: z-drift values (μm) - only present for 3D models
- `dataset`: dataset index for each point (useful for coloring)

# Example
```julia
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:registered)
traj = drift_trajectory(info.model)  # Each dataset relative to ds1

# Cumulative view - chains datasets end-to-end
traj_cumul = drift_trajectory(info.model; cumulative=true)
plot(traj_cumul.frames, traj_cumul.x, label="X drift (cumulative)")
```
"""
function drift_trajectory(model::AbstractIntraInter;
                          dataset::Union{Int,Nothing}=nothing,
                          frames::Union{AbstractRange,Nothing}=nothing,
                          cumulative::Bool=false)
    ndims = model.intra[1].ndims

    # Each dataset's own frame count (the chunks of a chunked continuous run can differ in
    # length) and the global frame before its first: the frames of all earlier datasets.
    counts = [_frame_count(model.intra[ds]) for ds in 1:model.ndatasets]
    first_frame = cumsum([0; counts[1:end-1]])

    if dataset !== nothing
        # Single dataset requested: its own frames
        datasets_to_process = [dataset]
        first_frame = zeros(Int, model.ndatasets)
    else
        # All datasets
        datasets_to_process = 1:model.ndatasets
    end
    ds_frames(ds) = frames !== nothing ? filter(f -> 1 <= f <= counts[ds], frames) : 1:counts[ds]

    # Preallocate output arrays
    total_points = sum(ds -> length(ds_frames(ds)), datasets_to_process)
    all_frames = Vector{Int}(undef, total_points)
    all_x = Vector{Float64}(undef, total_points)
    all_y = Vector{Float64}(undef, total_points)
    all_z = ndims == 3 ? Vector{Float64}(undef, total_points) : Float64[]
    all_datasets = Vector{Int}(undef, total_points)

    idx = 1

    # Cumulative offset - chains endpoint of ds N to start of ds N+1
    cumulative_offset = zeros(ndims)

    for ds in datasets_to_process

        # For cumulative mode, compute offset to chain from previous dataset
        if cumulative && ds > first(datasets_to_process)
            # Start this dataset where the previous one ended
            # Previous endpoint is already in cumulative_offset from last iteration
            # Subtract this dataset's starting drift so it connects smoothly
            start_drift = evaluate_drift(model.intra[ds], 1)
            for dim in 1:ndims
                cumulative_offset[dim] -= start_drift[dim]
            end
        end

        for f in ds_frames(ds)
            # Evaluate intra-dataset drift at this frame
            drift = evaluate_drift(model.intra[ds], f)

            all_frames[idx] = first_frame[ds] + f

            if cumulative
                # Cumulative mode: offset + intra drift only (no inter)
                all_x[idx] = cumulative_offset[1] + drift[1]
                all_y[idx] = cumulative_offset[2] + drift[2]
                if ndims == 3
                    all_z[idx] = cumulative_offset[3] + drift[3]
                end
            else
                # Standard mode: inter-shift + intra-polynomial
                all_x[idx] = model.inter[ds].dm[1] + drift[1]
                all_y[idx] = model.inter[ds].dm[2] + drift[2]
                if ndims == 3
                    all_z[idx] = model.inter[ds].dm[3] + drift[3]
                end
            end
            all_datasets[idx] = ds

            idx += 1
        end

        # Update cumulative offset with endpoint of this dataset
        if cumulative
            end_drift = evaluate_drift(model.intra[ds], counts[ds])
            for dim in 1:ndims
                cumulative_offset[dim] += end_drift[dim]
            end
        end
    end

    if ndims == 3
        return (frames = all_frames, x = all_x, y = all_y, z = all_z, dataset = all_datasets)
    else
        return (frames = all_frames, x = all_x, y = all_y, dataset = all_datasets)
    end
end

"""
    drift_at_frame(model, dataset, frame)

Evaluate drift at a specific dataset and frame.
Returns vector [dx, dy] or [dx, dy, dz].

This is the low-level function for getting drift at arbitrary points.
For plotting trajectories, use `drift_trajectory()` instead.
"""
function drift_at_frame(model::AbstractIntraInter, dataset::Int, frame::Int)
    drift = evaluate_drift(model.intra[dataset], frame)
    ndims = model.intra[dataset].ndims

    result = zeros(ndims)
    for dim in 1:ndims
        result[dim] = model.inter[dataset].dm[dim] + drift[dim]
    end
    return result
end
