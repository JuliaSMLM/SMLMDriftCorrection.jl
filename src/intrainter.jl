# Intra+Inter drift correction functions

function InterShift(ndims::Int)
    return InterShift(ndims, zeros(ndims))
end

function inter2theta(s::InterShift)
    θ=s.dm
end

function theta2inter!(s::InterShift,θ)
    s.dm.=θ
end

"""
Apply drift to simulated data.
"""
function applydrift(x::AbstractFloat, s::InterShift, dim::Int)
    return x + s.dm[dim]
end

"""
Apply drift correction to drifted data.
"""
function correctdrift(x::AbstractFloat, s::InterShift, dim::Int)
    return x - s.dm[dim]
end

"""
Apply x-, y- and z-drift to the data in the smld structure.
"""
function applydrift!(smld::SMLD, dm::AbstractIntraInter)
    n_dims = nDims(smld)

    for nn in eachindex(smld.emitters)
        smld.emitters[nn].x = applydrift(smld.emitters[nn].x, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[1])
        smld.emitters[nn].x = applydrift(smld.emitters[nn].x, dm.inter[smld.emitters[nn].dataset], 1)

        smld.emitters[nn].y = applydrift(smld.emitters[nn].y, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[2])
        smld.emitters[nn].y = applydrift(smld.emitters[nn].y, dm.inter[smld.emitters[nn].dataset], 2)

        if n_dims == 3
            smld.emitters[nn].z = applydrift(smld.emitters[nn].z, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[3])
            smld.emitters[nn].z = applydrift(smld.emitters[nn].z, dm.inter[smld.emitters[nn].dataset], 3)
        end
    end
end

"""
applydrift(smld, driftmodel) -> smld

Applies a drift model to SMLM data (for simulation/testing).
"""
function applydrift(smld::SMLD, driftmodel::AbstractIntraInter)
    smld_shifted = deepcopy(smld)
    applydrift!(smld_shifted, driftmodel)
    return smld_shifted
end

function correctdrift!(smld::SMLD, dm::AbstractIntraInter)
    n_dims = nDims(smld)

    for nn in eachindex(smld.emitters)
        smld.emitters[nn].x = correctdrift(smld.emitters[nn].x, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[1])
        smld.emitters[nn].x = correctdrift(smld.emitters[nn].x, dm.inter[smld.emitters[nn].dataset], 1)

        smld.emitters[nn].y = correctdrift(smld.emitters[nn].y, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[2])
        smld.emitters[nn].y = correctdrift(smld.emitters[nn].y, dm.inter[smld.emitters[nn].dataset], 2)
        if n_dims == 3
            smld.emitters[nn].z = correctdrift(smld.emitters[nn].z, smld.emitters[nn].frame, dm.intra[smld.emitters[nn].dataset].dm[3])
            smld.emitters[nn].z = correctdrift(smld.emitters[nn].z, dm.inter[smld.emitters[nn].dataset], 3)
        end
    end
end

function correctdrift(smld::SMLD, driftmodel::AbstractIntraInter)
    smld_shifted = deepcopy(smld)
    correctdrift!(smld_shifted, driftmodel)
    return smld_shifted
end

function correctdrift!(smld::SMLD, shift::Vector{Float64})
    n_dims = nDims(smld)

    for nn in eachindex(smld.emitters)
        smld.emitters[nn].x -= shift[1]
        smld.emitters[nn].y -= shift[2]
        if n_dims == 3
            smld.emitters[nn].z -= shift[3]
        end
    end
end

# Widths (μm) added in quadrature to each localization's σ for the coarse stages of the
# per-dataset intra fit (findintra!). Measured on the dense simulated
# fixture of test/long/extended.jl: degree-2 drifts of 230-290 nm RMSD are captured from the
# zero start (the measured-σ fit alone left 100-210 nm).
const _INTRA_COARSE_SIGMAS = (0.16, 0.08, 0.04)

"""
Whether two fits ended at the same drift: coefficients (μm) within 0.1 nm of each other. The coefficients
are compared, not the drifts at a few frames, because two cubic drifts can agree at the first, middle
and last frames and differ between them.
"""
_same_fit(a, b) = norm(a .- b) <= 1.0e-4

"Positions and precisions (μm) of `emitters` as matrices, axes × localizations."
function _coordinates(emitters, n_dims::Int)
    x = Matrix{Float64}(undef, n_dims, length(emitters))
    σ = similar(x)
    for (i, e) in enumerate(emitters)
        x[1, i], x[2, i] = e.x, e.y
        σ[1, i], σ[2, i] = e.σ_x, e.σ_y
        if n_dims == 3
            x[3, i], σ[3, i] = e.z, e.σ_z
        end
    end
    return x, σ
end

"""
    findintra!(intra, smld, dataset, maxn; skip_init=false, ref_coords=nothing, boundary_prior=nothing)

Find intra-dataset drift by entropy minimization: BFGS with exact derivatives on the cost of
`NeighborSum`, which includes each localization's own term (`_logsumexp_self`).

Each minimization sees fixed neighbors, so its cost is one smooth function. Neighbors are found at the
start of each fit and at each end that is scored, and again within a fit when the drift has moved by
more than `_REBUILD_THRESHOLD` since they were found: the largest distance between the two drift
vectors at the first, middle and last frames, so a change of direction at the same magnitude counts.

Two modes:
- **Per-dataset** (default): Neighbors come from this dataset only. Correct for
  iteration 1 when inter is not yet populated. The measured-σ fit starts from the starting
  model and from the end of each of the coarse stages (σ widened in quadrature by
  `_INTRA_COARSE_SIGMAS`, widest first), and the end with the lowest measured-σ cost, with
  neighbors found at each, is kept.
- **Merged-cloud** (when `ref_coords` is passed): Neighbors come from the combined
  cloud of this dataset + all other (already-corrected) datasets. Used for
  iteration 2+ to anchor intra against the same structural scaffold that
  `findinter!` uses — stops intra ↔ inter from chasing each other in a limit
  cycle when drift is small.

# Keyword Arguments
- `skip_init=false`: keep the coefficients `intra` holds (warm-started externally) instead of starting at zero
- `ref_coords=nothing`: `(; x_all, σ_all, ds_all, exclude_dataset)`: positions and precisions of all
  localizations (axes × localizations, positions fully corrected in the common frame), the dataset of
  each, and the dataset to leave out of the reference (the one being fitted). One set of arrays serves
  all threads.
- `boundary_prior=nothing`: merged-cloud path only (continuous `:iterative`).
  `(; λ, start_target, end_target)`: a Gaussian prior on the gaps between the polynomial at
  the dataset's first and last frames and the targets (either may be `nothing`), weighted λ/(2N) on the
  mean cost (N = this dataset's localizations, λ = 1/σ²).
"""
function findintra!(intra::AbstractIntraDrift,
    smld::SMLD,
    dataset::Int,
    maxn::Int;
    skip_init::Bool = false,
    ref_coords::Union{Nothing, NamedTuple} = nothing,
    boundary_prior::Union{Nothing, NamedTuple} = nothing)

    # A cold start begins at zero drift (unless warm-started externally), also for a dataset too
    # small to fit, which keeps that zero. Before 0.2.11 it began at random coefficients of about
    # 10 nm, from which every fit below could land in a basin the zero start avoids (a
    # stationary hand-built sample, 70.6 nm on 1 of 40 starts).
    if !skip_init
        for p in intra.dm
            fill!(p.coefficients, 0.0)
        end
    end

    emitters = filter(e -> e.dataset == dataset, smld.emitters)
    N = length(emitters)

    # Guard against degenerate per-dataset subsets (empty, or too few points for KNN)
    N < 2 && return

    # Parameters per axis × axes. Degree 0: the intra model has no free parameters (no P_0 term),
    # so there is nothing to fit.
    θ = Matrix(reshape(intra2theta(intra), :, intra.ndims))
    isempty(θ) && return

    x, σ = _coordinates(emitters, intra.ndims)
    Φ = _legendre_basis(intra.dm[1], [e.frame for e in emitters])
    # This dataset's frames (a chunk can be shorter than the SMLD's n_frames, the longest
    # chunk); the prior's end target applies at its last frame.
    nframes = _frame_count(intra)
    Φ_test = _legendre_basis(intra.dm[1], (1, max(1, nframes ÷ 2), nframes))

    if ref_coords === nothing
        # -------- per-dataset path (iteration 1 / no ref) --------
        q = NeighborSum(x, σ, Φ, maxn; own = true, Φ_test)

        # On few localizations the cost has several minima, so the measured-σ fit is run from
        # several starts: the incoming model, and the end of each coarse stage, one after another
        # from the widest. A stage fits with every σ widened in quadrature by its width. The self
        # term bounds each localization's term, so a partner more than a few σ away (spread apart
        # by a large drift) adds almost no gradient at the measured σ; at a widened σ it still does.
        # The coarse stages can also merge different nearby sites that are active at different
        # times into a drift that is not there; the fit from the incoming model is kept when the
        # measured-σ cost prefers it, and not when the merge also lowers that cost.
        ends = [fit_drift(q, θ)]
        θ_coarse = θ
        for width in _INTRA_COARSE_SIGMAS
            widen!(q, width)
            find_neighbors!(q, θ_coarse)
            θ_coarse = minimize_cost(q, θ_coarse)
            widen!(q, 0.0)
            θ_end = fit_drift(q, θ_coarse)
            any(other -> _same_fit(θ_end, other), ends) || push!(ends, θ_end)
        end
        # Different ends are compared on the measured-σ cost with the neighbors found at each; a
        # tie keeps the first.
        best = length(ends) == 1 ? 1 : argmin([fresh_cost(q, t) for t in ends])
        theta2intra!(intra, ends[best])
        return
    end

    # ---------------- merged-cloud path (iteration 2+) ----------------
    others = findall(!=(ref_coords.exclude_dataset), ref_coords.ds_all)
    # No reference available — fall back to per-dataset.
    isempty(others) && return findintra!(intra, smld, dataset, maxn; skip_init=true)

    q = NeighborSum(x, σ, Φ, maxn; own = true, Φ_test,
                    x_ref = ref_coords.x_all[:, others], σ_ref = ref_coords.σ_all[:, others])

    # Soft boundary prior (only for :continuous mode — caller decides):
    # cost += λ/(2N) · (||intra(1) - start_target||² + ||intra(N) - end_target||²)
    # Pulls the polynomial endpoints toward values consistent with neighboring
    # chunks' current inter+intra, keeping the intra fit MAP-consistent with
    # what findinter/warmstart will apply next. Either target may be `nothing`
    # (no term) — chunk 1 has no left neighbour, chunk N has no right neighbour.
    # Without this prior on :continuous, merged-cloud intra can find polynomials
    # whose endpoints are far from the warmstart chain → a catastrophic
    # chunk-boundary blow-up on sparse data.
    # The entropy cost is a mean over the N localizations; as a log-posterior the data term is
    # N times it, and the Gaussian prior on an endpoint gap is gap^2 / (2σ^2) = (λ/2) gap^2
    # (λ = 1/σ^2). Dividing by N gives the weight relative to the mean: λ / (2N). With λ on
    # the mean directly, the prior outweighed a data term that the self term keeps bounded
    # (each localization's term varies by at most log(k + 1)).
    pulls = Pull[]
    if boundary_prior !== nothing
        for (target, column) in ((boundary_prior.start_target, 1), (boundary_prior.end_target, 3))
            target === nothing || push!(pulls, Pull(boundary_prior.λ / (2 * N), Φ_test[:, column], target))
        end
    end
    theta2intra!(intra, fit_drift(q, θ, pulls))
    return
end

"""
    filter_by_dataset(smld, datasets)

Filter SMLD to include only emitters from specified dataset(s).
"""
function filter_by_dataset(smld::SMLD, dataset::Int)
    idx = [e.dataset == dataset for e in smld.emitters]
    return filter_emitters(smld, idx)
end

function filter_by_dataset(smld::SMLD, datasets::Vector{Int})
    idx = [e.dataset in datasets for e in smld.emitters]
    return filter_emitters(smld, idx)
end

"""
The sum `findinter!` minimizes over a shift: dataset `dataset_n` (intra-corrected only) merged with the
already corrected `smld_corrected` datasets `ref_datasets`, with localization sigmas and `maxn`
neighbors. `nothing` when either side is empty.
"""
function _inter_sum(dm::AbstractIntraInter,
    smld_uncorrected::SMLD,
    smld_corrected::SMLD,
    dataset_n::Int,
    ref_datasets::Vector{Int},
    maxn::Int)

    n_dims = nDims(smld_uncorrected)
    emitters_n = filter(e -> e.dataset == dataset_n, smld_uncorrected.emitters)
    emitters_ref = filter(e -> e.dataset in ref_datasets, smld_corrected.emitters)
    # Guard against empty dataset_n or empty reference set (e.g., filtered-out
    # dataset, or a ref_datasets list with no surviving emitters). Without this
    # guard the KDTree build would throw on 0 points.
    (isempty(emitters_n) || isempty(emitters_ref)) && return nothing

    # Apply ONLY intra-drift correction (not inter) to dataset_n
    # This way the optimizer finds the TOTAL inter-shift needed.
    x, σ = _coordinates(emitters_n, n_dims)
    for (i, e) in enumerate(emitters_n), d in 1:n_dims
        x[d, i] = correctdrift(x[d, i], e.frame, dm.intra[dataset_n].dm[d])
    end
    return _shift_sum(x, σ, _coordinates(emitters_ref, n_dims)..., maxn)
end

"""
The sum over which a whole dataset at `x` is shifted onto the localizations at `x_ref`. It leaves the
own term out: the unbounded pull of the sum without it reaches a partner across the
cross-correlation seed's bin, which the bounded term does not on precise data (a 20 nm shift at 2 nm
precision was lost). The CC seed, the overlap arbiter and, in continuous mode, the penalty toward the
measured shift guard it (CLAUDE.md, "Entropy self term").
"""
_shift_sum(x, σ, x_ref, σ_ref, maxn) =
    NeighborSum(x, σ, ones(1, size(x, 2)), maxn; own = false, x_ref, σ_ref)

"""
    findinter!(dm, smld_uncorrected, dataset_n, ref_datasets, maxn; kwargs...)

Find and correct inter-dataset drift using entropy minimization.

Aligns `dataset_n` to the reference datasets by minimizing the entropy
of the combined point cloud. Uses capped cross-correlation for an initial guess
when needed, then refines with entropy optimization.

# Arguments
- `dm`: drift model (modified in place)
- `smld_uncorrected`: original SMLD data (not corrected)
- `dataset_n`: dataset index to shift/align
- `ref_datasets`: vector of reference dataset indices
- `maxn`: maximum neighbors for entropy calculation

# Keyword Arguments
- `precomputed_corrected`: pre-corrected SMLD (skips `correctdrift` call). Use when
  calling from threaded loops where `correctdrift` can be computed once outside the loop.
- `regularization_target`: target shift to regularize towards (default: nothing)
- `regularization_lambda`: regularization strength (default: 0.0)
  Cost becomes: entropy + λ*||shift - target||²
- `cc_init`: when the current shift is exactly zero, seed the optimizer from a
  capped cross-correlation instead (default: true). Pass `false` when the caller has
  already chosen the seed, zero included (`_cc_primary_inter!`).
"""
function findinter!(dm::AbstractIntraInter,
    smld_uncorrected::SMLD,
    dataset_n::Int,
    ref_datasets::Vector{Int},
    maxn::Int;
    precomputed_corrected::Union{Nothing, SMLD} = nothing,
    regularization_target::Union{Nothing, Vector{Float64}} = nothing,
    regularization_lambda::Float64 = 0.0,
    cc_init::Bool = true)

    n_dims = nDims(smld_uncorrected)
    inter = dm.inter[dataset_n]

    # Correct reference datasets fully (intra + inter) for comparison
    smld_corrected = precomputed_corrected !== nothing ? precomputed_corrected : correctdrift(smld_uncorrected, dm)

    q = _inter_sum(dm, smld_uncorrected, smld_corrected, dataset_n, ref_datasets, maxn)
    q === nothing && return

    # Initial guess: use current inter value if non-zero (or if the caller chose it,
    # cc_init=false), otherwise try CC. This allows the second pass to refine from the
    # first pass result.
    if !cc_init || any(abs.(inter.dm) .> 1e-10)
        # Use current inter as starting point (preserves first pass result)
        θ0 = Float64.(inter.dm)
    else
        # First pass: try cross-correlation for initial guess
        # Note: For CC we need both datasets in the same reference frame
        smld_ref = filter_by_dataset(smld_corrected, ref_datasets)

        # Create intra-only corrected SMLD for dataset_n (to match what optimizer uses)
        # This is a temporary copy for CC only
        smld_n_intra_only = deepcopy(filter_by_dataset(smld_uncorrected, dataset_n))
        for i in eachindex(smld_n_intra_only.emitters)
            e = smld_n_intra_only.emitters[i]
            smld_n_intra_only.emitters[i].x = correctdrift(e.x, e.frame, dm.intra[dataset_n].dm[1])
            smld_n_intra_only.emitters[i].y = correctdrift(e.y, e.frame, dm.intra[dataset_n].dm[2])
            if n_dims == 3
                smld_n_intra_only.emitters[i].z = correctdrift(e.z, e.frame, dm.intra[dataset_n].dm[3])
            end
        end

        θ0 = zeros(Float64, n_dims)
        cc_shift = findshift(smld_ref, smld_n_intra_only; histbinsize=0.05, maxcount=_CC_MAXCOUNT)  # 50nm bins
        # findshift(A, B) returns the shift of B relative to A
        # If B is shifted by +Δ relative to A, findshift returns +Δ
        # To correct B back to A, inter.dm = Δ (correctdrift subtracts it)
        # Reject a CC with a component over the shared limit.
        if !_cc_too_far(cc_shift)
            θ0 = Float64.(cc_shift)
        end
    end

    # Add regularization if specified: cost = entropy + λ*||θ - target||²
    pulls = Pull[]
    if regularization_target !== nothing && regularization_lambda > 0.0
        push!(pulls, Pull(regularization_lambda, [1.0], regularization_target))
    end
    theta2inter!(inter, vec(fit_drift(q, Matrix(θ0'), pulls)))
    return
end
