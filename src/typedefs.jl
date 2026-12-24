abstract type AbstractDriftModel end

abstract type AbstractIntraDrift1D end

abstract type AbstractIntraDrift end

abstract type AbstractIntraInter <: AbstractDriftModel end

"""
    AbstractAlignTransform

Abstract supertype for alignment transforms: [`ShiftTransform`](@ref),
[`AffineTransform2D`](@ref), and [`AffineTransform3D`](@ref).
"""
abstract type AbstractAlignTransform end

"""
    ShiftTransform <: AbstractAlignTransform

Pure translation alignment (current default behavior).
"""
struct ShiftTransform <: AbstractAlignTransform
    shift::Vector{Float64}
end

"""
    AffineTransform2D <: AbstractAlignTransform

2D similarity transform: rotation + uniform scale + translation.
Parameters: [θ_rot, scale, tx, ty]
Transform: [x'; y'] = s * R(θ) * [x; y] + [tx; ty]

From `align_smld`, `[x; y]` is a position in the reference and `[x'; y']` the same position in
the aligned SMLD's input. `tx`, `ty` are the translation of the coordinate origin, not the
displacement of the localizations (`info.shifts[i]`).

!!! note "align_smld(..., transform=:affine) stores an approximation"
    `align_smld` with `transform=:affine` applies a **general** 2D affine
    correction recovered from a grid of local CC shifts (independent x/y
    scale + shear is possible), and then reports a best-fit similarity in
    `info.transforms[i]`. The exact per-dataset 6-parameter affine that was
    applied is available in `info.diagnostic.affine_coeffs[i]` as
    `(a, b, c, d, e, f)`, representing the correction
    `Δx = a·x + b·y + c, Δy = d·x + e·y + f` on coordinates from which
    `info.diagnostic.global_shifts[i]` has first been subtracted.
"""
struct AffineTransform2D <: AbstractAlignTransform
    θ::Float64       # rotation angle (radians)
    scale::Float64   # uniform scale factor
    tx::Float64      # x translation
    ty::Float64      # y translation
end

"""
    AffineTransform3D <: AbstractAlignTransform

3D similarity transform: Euler rotation + uniform scale + translation.
Parameters: [θx, θy, θz, scale, tx, ty, tz]
"""
struct AffineTransform3D <: AbstractAlignTransform
    θx::Float64      # rotation around x-axis (radians)
    θy::Float64      # rotation around y-axis (radians)
    θz::Float64      # rotation around z-axis (radians)
    scale::Float64   # uniform scale factor
    tx::Float64      # x translation
    ty::Float64      # y translation
    tz::Float64      # z translation
end

mutable struct InterShift
    ndims::Int
    dm::Vector{Float64}
end

"""
    DriftConfig <: AbstractSMLMConfig

Configuration for drift correction, holding all algorithm parameters. Constructed with keyword
arguments; all fields have sensible defaults.

# Fields

| Field | Default | Description |
|:------|:--------|:------------|
| `quality` | `:singlepass` | Quality tier: `:fft`, `:singlepass`, or `:iterative` |
| `degree` | `2` | Legendre polynomial degree for intra-dataset drift |
| `dataset_mode` | `:registered` | Inter-dataset algorithm: `:registered` (CC-primary) or `:continuous` (consecutive-chunk CC); `quality=:fft` ignores it except that chunking needs `:continuous` |
| `chunk_frames` | `0` | Split datasets into chunks of about N frames (0 = no chunking): `round(n_frames / N)` equal chunks, the last taking the remainder. Only with `dataset_mode=:continuous`; registered mode ignores it with a warning |
| `n_chunks` | `0` | Alternative: number of chunks per dataset (0 = use chunk_frames); same restriction |
| `maxn` | `100` | Maximum neighbors for entropy calculation |
| `max_iterations` | `10` | Iterations per attempt for `:iterative` mode (a run that has not converged is retried from its current model up to 3 times) |
| `convergence_tol` | `0.001` | Convergence tolerance in μm for `:iterative` mode |
| `warm_start` | `nothing` | Previous `info.model` for warm starting optimization |
| `verbose` | `0` | Verbosity level: 0=quiet, 1=info, 2=debug |
| `auto_roi` | `false` | Use dense ROI subset for faster estimation |
| `σ_loc` | `0.010` | Typical localization precision (μm) for ROI sizing |
| `σ_target` | `0.001` | Target drift precision (μm) for ROI sizing |
| `roi_safety_factor` | `4.0` | Safety multiplier for required localizations |
| `shift_scale` | `1.0` | No effect: read by no dataset mode since 0.2.7 (kept for compatibility; a non-default value logs a warning) |

# Example
```jldoctest
julia> config = DriftConfig(quality=:iterative, degree=3);

julia> config.quality
:iterative

julia> config.degree
3

julia> config.convergence_tol
0.001
```
"""
@kwdef struct DriftConfig <: AbstractSMLMConfig
    quality::Symbol = :singlepass
    degree::Int = 2
    dataset_mode::Symbol = :registered
    chunk_frames::Int = 0
    n_chunks::Int = 0
    maxn::Int = 100
    max_iterations::Int = 10
    convergence_tol::Float64 = 0.001
    warm_start::Union{Nothing, AbstractIntraInter} = nothing
    verbose::Int = 0
    auto_roi::Bool = false
    σ_loc::Float64 = 0.010
    σ_target::Float64 = 0.001
    roi_safety_factor::Float64 = 4.0
    shift_scale::Float64 = 1.0
end

"""
    DriftInfo <: AbstractSMLMInfo

Metadata from drift correction, returned as second element of tuple.
Supports warm start via `info.model`.

# Fields
- `model::LegendrePolynomial`: Fitted drift model (intra + inter)
- `elapsed_s::Float64`: Wall time in seconds
- `backend::Symbol`: Computation backend (`:cpu`)
- `iterations::Int`: Number of iterations completed (0 for :fft, 1 for :singlepass, N for :iterative); a continuation (`driftcorrect(smld, info)`) counts the model it was given as 1 and adds its kept passes
- `converged::Bool`: Whether convergence criterion was met (always true for :fft/:singlepass, which have none); says nothing about how much drift is left
- `entropy::Float64`: Final entropy bound after correction, per localization, in nats (lower is sharper): the mean entropy of the localizations' Gaussians minus the mean neighbor term (see the theory page)
- `history::Vector{Float64}`: Entropy after the singlepass start and after each kept iteration, per localization in nats like `entropy` (`:iterative` only; empty for `:fft` and `:singlepass`), each on the data and `maxn` of the call (with `auto_roi`, on the region the fit used; `entropy` is on the corrected output); a continuation's history starts at the entropy of the model it was given; a continuous pass that raised the entropy is undone and not listed; a registered one ends with the entropy of the model returned (its shifts between datasets and the intra models with the lower entropy)
- `roi_indices::Union{Nothing, Vector{Int}}`: Indices used for ROI subsampling (nothing if not used, including when the region leaves frames of a dataset without localizations and all localizations are fit, and for every continuation)
- `dataset_mode::Symbol`: Dataset mode used for fitting (default `:registered`)
- `chunk_frames::Int`: Frames per chunk requested for continuous mode (default `0`)
- `n_chunks::Int`: Chunks per dataset requested for continuous mode (default `0`)
- `candidates::Vector`: `(config, entropy)` of every setting tried, when `driftcorrect` was given a vector of configs; empty otherwise
- `residual_correlation::NamedTuple`: Linear trend of local position with frame number (or dataset index) on corrected data.
  - `intra_summary`: `(mean_abs_corr_x, mean_abs_corr_y, mean_abs_corr_z)` — average over datasets
  - `intra_per_dataset`: vector of `(dataset, n_locs, corr_x, corr_y, corr_z)`
  - `inter`: `(corr_x, corr_y, corr_z)` against dataset index
  Not a measure of how good the correction is: see [`position_frame_correlation`](@ref). To judge a
  correction, compare `entropy` between settings on the same data (lower is better).

# Usage
```julia
(smld_corrected, info) = driftcorrect(smld)
info.entropy      # lower is better between settings on the same data
info.candidates   # every setting tried with its entropy (vector of configs only)
info.elapsed_s    # timing
info.history      # entropy after the singlepass start and each kept iteration (:iterative only; empty otherwise)
info.roi_indices  # ROI used for estimation (nothing if auto_roi=false, if its region is refused, and for every continuation)

# Warm start from previous result
(smld2, info2) = driftcorrect(smld2; warm_start=info.model)
```
"""
@kwdef struct DriftInfo{M<:AbstractIntraInter} <: AbstractSMLMInfo
    model::M
    elapsed_s::Float64
    backend::Symbol
    iterations::Int
    converged::Bool
    entropy::Float64
    history::Vector{Float64}
    roi_indices::Union{Nothing, Vector{Int}}
    residual_correlation::NamedTuple
    dataset_mode::Symbol = :registered
    chunk_frames::Int = 0
    n_chunks::Int = 0
    candidates::Vector{@NamedTuple{config::DriftConfig, entropy::Float64}} =
        @NamedTuple{config::DriftConfig, entropy::Float64}[]
end

# Preserve the original positional constructors with defaults for the new metadata.
function DriftInfo(model, elapsed_s, backend, iterations, converged, entropy, history,
                   roi_indices, residual_correlation, dataset_mode = :registered,
                   chunk_frames = 0, n_chunks = 0)
    return DriftInfo(; model, elapsed_s, backend, iterations, converged, entropy, history,
                       roi_indices, residual_correlation, dataset_mode, chunk_frames, n_chunks)
end

function DriftInfo{M}(model, elapsed_s, backend, iterations, converged, entropy, history,
                      roi_indices, residual_correlation, dataset_mode = :registered,
                      chunk_frames = 0, n_chunks = 0) where {M<:AbstractIntraInter}
    return DriftInfo{M}(; model, elapsed_s, backend, iterations, converged, entropy, history,
                          roi_indices, residual_correlation, dataset_mode, chunk_frames, n_chunks)
end

"""
    AlignConfig <: AbstractSMLMConfig

Configuration for rigid-shift alignment of independent SMLDs.

# Fields

| Field | Default | Description |
|:------|:--------|:------------|
| `method` | `:entropy` | Alignment method: `:entropy` (CC + entropy refinement) or `:fft` (CC only) |
| `transform` | `:shift` | Transform model: `:shift` (translation only) or `:affine` (rotation + scale + translation) |
| `maxn` | `100` | Maximum neighbors for entropy calculation |
| `histbinsize` | `0.05` | Histogram bin size (μm) for cross-correlation |
| `verbose` | `0` | Verbosity level: 0=quiet, 1=info |
"""
@kwdef struct AlignConfig <: AbstractSMLMConfig
    method::Symbol = :entropy
    transform::Symbol = :shift
    maxn::Int = 100
    histbinsize::Float64 = 0.05
    verbose::Int = 0
end

"""
    AlignInfo <: AbstractSMLMInfo

Result metadata from `align_smld`.

# Fields
- `shifts::Vector{Vector{Float64}}`: Recovered shift for each SMLD (shifts[1] = zeros)
- `transforms::Vector{<:AbstractAlignTransform}`: Full transform for each SMLD (ShiftTransform for :shift, AffineTransform2D/3D for :affine). For `transform=:affine` this is a **similarity-best-fit approximation** of the general affine that was actually applied — the exact coefficients live in `diagnostic`.
- `elapsed_s::Float64`: Wall time in seconds
- `method::Symbol`: Method used (`:entropy` or `:fft`)
- `transform::Symbol`: Transform model used (`:shift` or `:affine`)
- `backend::Symbol`: Computation backend (`:cpu`)
- `diagnostic::Union{Nothing, NamedTuple}`: Extra per-dataset information. `nothing` for pure shift alignment. For `transform=:affine`, a NamedTuple with:
    - `affine_coeffs::Vector{NTuple{6,Float64}}`: per-dataset `(a, b, c, d, e, f)` such that the applied correction was `x -> x - (a·x + b·y + c)`, `y -> y - (d·x + e·y + f)`, with `x` and `y` taken after the global shift is subtracted (the two refinement passes composed into one affine).
    - `global_shifts::Vector{Vector{Float64}}`: per-dataset global shift applied before the affine correction (summed over both passes).
"""
struct AlignInfo <: AbstractSMLMInfo
    shifts::Vector{Vector{Float64}}
    transforms::Vector{<:AbstractAlignTransform}
    elapsed_s::Float64
    method::Symbol
    transform::Symbol
    backend::Symbol
    diagnostic::Union{Nothing, NamedTuple}
end
