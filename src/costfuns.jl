# The entropy cost the fits minimize, with its exact derivatives, and the minimizer.
#
# Every fit moves the localizations of one dataset by a drift that is linear in its parameters: on
# each axis d, x_i(θ) = x_i - Σ_b Φ_bi θ_bd. Within a dataset the Φ_bi are the Legendre polynomials
# at the localization's frame; for the shift of a whole dataset there is one Φ, equal to 1. The
# localizations of other datasets stay where they are: their Φ is 0. One sum serves all fits.

"Drift change (μm) since the neighbors were found above which a fit finds them again."
const _REBUILD_THRESHOLD = 0.1

"Length (μm) of the last step below which a fit has converged."
const _FIT_STEP_TOL = 1.0e-6

"""
    NeighborSum(x, σ, Φ, maxn; own, x_ref, σ_ref, Φ_test)

The localizations of a fit and the neighbors its cost sums over. `x` and `σ` (axes × localizations)
and `Φ` (parameters per axis × localizations) describe the dataset being fitted, `x_ref` and `σ_ref`
the localizations that stay. Each localization of the dataset has its `maxn` nearest others from both
as neighbors, found by `find_neighbors!` and kept until it is called again, so a minimization sees
one fixed function. `own` adds each localization's own term (see `_logsumexp_self`). `Φ_test` holds
the Φ at the frames where `moved` compares two drifts.
"""
mutable struct NeighborSum
    const loc::Matrix{Float64}       # a column per localization, the dataset's first: position, 1/σ², Σ log(1/σ), Φ
    const x::Matrix{Float64}         # the dataset's positions, no drift taken off
    const σ::Matrix{Float64}
    const Φ_test::Matrix{Float64}
    const own::Bool
    const neighbors::Matrix{Int32}   # neighbors × the dataset's localizations, columns of `loc`
    found_at::Matrix{Float64}        # θ (parameters per axis × axes) the neighbors were found at
    const term::Vector{Float64}      # work space, one entry per neighbor
    const part::Vector{Float64}
    const slope::Matrix{Float64}
end

function NeighborSum(x::Matrix{Float64}, σ::Matrix{Float64}, Φ::Matrix{Float64}, maxn::Int;
                     own::Bool, x_ref::Matrix{Float64} = zeros(size(x, 1), 0),
                     σ_ref::Matrix{Float64} = zeros(size(x, 1), 0),
                     Φ_test::Matrix{Float64} = ones(size(Φ, 1), 1))
    (D, n), M, n_ref = size(x), size(Φ, 1), size(x_ref, 2)
    loc = zeros(2D + 1 + M, n + n_ref)
    loc[1:D, 1:n] = x
    loc[1:D, n+1:end] = x_ref
    loc[2D+2:end, 1:n] = Φ
    _set_precision!(loc, σ, D, 0)
    _set_precision!(loc, σ_ref, D, n)
    k = min(maxn, n + n_ref - 1)
    return NeighborSum(loc, x, σ, Φ_test, own, Matrix{Int32}(undef, k, n), fill(NaN, M, D),
                       zeros(k), zeros(k), zeros(k, D))
end

function _set_precision!(loc::Matrix{Float64}, σ::Matrix{Float64}, D::Int, before::Int, width::Float64 = 0.0)
    @inbounds for i in axes(σ, 2)
        c = 0.0
        for d in 1:D
            w = 1 / (σ[d, i]^2 + width^2)
            loc[D+d, before+i] = w
            c += log(w) / 2
        end
        loc[2D+1, before+i] = c
    end
    return
end

"Add `width` (μm) in quadrature to the σ of the dataset's localizations; 0 gives the measured σ."
widen!(q::NeighborSum, width::Float64) = _set_precision!(q.loc, q.σ, size(q.x, 1), 0, width)

"Take the drift `θ` off the dataset's localizations."
function _move!(q::NeighborSum, θ::AbstractMatrix{Float64})
    (; loc, x) = q
    (D, n), M = size(x), size(θ, 1)
    @inbounds for i in 1:n, d in 1:D
        shift = 0.0
        for b in 1:M
            shift += loc[2D+1+b, i] * θ[b, d]
        end
        loc[d, i] = x[d, i] - shift
    end
    return
end

"""
    _fill_others!(nbr, col, idx, self, k)

Write into column `col` of `nbr` the first `k` indices of `idx` that are not `self`. A KNN query
for `k + 1` neighbors of a point in the tree returns the point among them, but not necessarily
first: when localizations coincide (zero distance ties) another one can come first, and dropping
`idx[1]` would keep the query itself and lose a real neighbor. If more than `k + 1` points
coincide the query may be missing from `idx`; the first `k` others are kept either way.
"""
@inline function _fill_others!(nbr::AbstractMatrix{<:Integer}, col::Int, idx::AbstractVector{Int},
                               self::Int, k::Int)
    j = 0
    @inbounds for c in idx
        j == k && break
        c == self && continue
        j += 1
        nbr[j, col] = c
    end
    return nbr
end

"""
    find_neighbors!(q, θ)

Find each localization's nearest others, in the sum `q`, at the positions corrected by `θ`.
"""
function find_neighbors!(q::NeighborSum, θ::AbstractMatrix{Float64})
    θ == q.found_at && return
    _move!(q, θ)
    (D, n), k = size(q.x), size(q.neighbors, 1)
    points = q.loc[1:D, :]
    idxs, _ = knn(KDTree(points; leafsize = 10), points[:, 1:n], k + 1)  # k + 1: the query is among them
    for i in 1:n
        _fill_others!(q.neighbors, i, idxs[i], i, k)
    end
    q.found_at = Matrix(θ)
    return
end

"Largest distance (μm) between the drifts `a` and `b` at the frames of `q.Φ_test`."
moved(q::NeighborSum, a, b) = maximum(norm, eachcol((a .- b)' * q.Φ_test))

"exp(x) for x ≤ 0 in a form the compiler turns into vector instructions; relative error below 1e-15."
@inline function _exp_neg(x::Float64)
    x = ifelse(x > -700.0, x, -700.0)
    z = muladd(x, 1.4426950408889634, 6.755399441055744e15)  # x / log(2), rounded, in the low bits
    n = z - 6.755399441055744e15
    r = muladd(n, -1.9082149292705877e-10, muladd(n, -0.6931471803691238, x))
    p = evalpoly(r, (1.0, 1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720, 1 / 5040, 1 / 40320,
                     1 / 362880, 1 / 3628800, 1 / 39916800, 1 / 479001600))
    return reinterpret(Float64, reinterpret(Int64, p) + (reinterpret(Int64, z) << 52))
end

"""
Log of localization `i`'s neighbor sum, Σ_j exp(-KL(i ‖ j)), plus 1 with `q.own`. Leaves each
neighbor's share of the sum in `q.term` and (x_i - x_j)/σ_j² of each axis in `q.slope`.
"""
@inline function _neighbor_terms!(q::NeighborSum, i::Int)
    (; loc, neighbors, term, slope) = q
    D, k = size(slope, 2), size(neighbors, 1)
    @inbounds begin
        # -KL(i ‖ j) = D/2 + Σ_d log(σ_i/σ_j) - Σ_d (σ_i² + (x_i - x_j)²) / (2σ_j²)
        c = D / 2 - loc[2D+1, i]
        @simd ivdep for j in 1:k
            term[j] = c + loc[2D+1, neighbors[j, i]]
        end
        for d in 1:D
            xi, vi = loc[d, i], 1 / loc[D+d, i]
            @simd ivdep for j in 1:k
                p = neighbors[j, i]
                w, δ = loc[D+d, p], xi - loc[d, p]
                term[j] -= w * (δ * δ + vi) / 2
                slope[j, d] = w * δ
            end
        end
        # Without the own term the largest exponent is taken out: far neighbors must keep their pull.
        top = q.own ? 0.0 : -Inf
        if !q.own
            @simd for j in 1:k
                top = ifelse(term[j] > top, term[j], top)
            end
        end
        s = 0.0
        @simd ivdep for j in 1:k
            e = _exp_neg(term[j] - top)
            term[j] = e
            s += e
        end
        r = 1 / (s + q.own)
        @simd ivdep for j in 1:k
            term[j] *= r
        end
    end
    return q.own ? log1p(s) : top + log(s)
end

"""
    neighbor_cost!(G, q, θ) -> cost

Mean over the dataset's localizations of -log(neighbor sum / number of terms) at the drift `θ`, for
the neighbors last found. `G`, when not `nothing`, receives the derivative with respect to `θ`.
"""
function neighbor_cost!(G::Union{Nothing,AbstractMatrix{Float64}}, q::NeighborSum, θ::AbstractMatrix{Float64})
    _move!(q, θ)
    (; loc, neighbors, term, part, slope) = q
    (M, D), (k, n) = size(θ), size(neighbors)
    G === nothing || fill!(G, 0.0)
    total = 0.0
    @inbounds for i in 1:n
        total += _neighbor_terms!(q, i)
        G === nothing && continue
        for b in 1:M
            row = 2D + 1 + b
            φ = loc[row, i]
            @simd ivdep for j in 1:k
                part[j] = term[j] * (φ - loc[row, neighbors[j, i]])
            end
            for d in 1:D
                g = 0.0
                @simd for j in 1:k
                    g += part[j] * slope[j, d]
                end
                G[b, d] -= g / n
            end
        end
    end
    return log(k + q.own) - total / n
end

"""
    curvature(q, θ) -> H

For each axis d the matrix H[:, :, d] of a parabola that touches the cost at `θ` and lies on or above
it everywhere: the neighbors' shares of the sum are held at their values at `θ`. It sets the length of
a minimization's first step, which cannot raise the cost.
"""
function curvature(q::NeighborSum, θ::AbstractMatrix{Float64})
    _move!(q, θ)
    (; loc, neighbors, term) = q
    (M, D), (k, n) = size(θ), size(neighbors)
    H = zeros(M, M, D)
    @inbounds for i in 1:n
        _neighbor_terms!(q, i)
        for d in 1:D, b in 1:M, a in 1:b
            h = 0.0
            @simd for j in 1:k
                p = neighbors[j, i]
                h += term[j] * loc[D+d, p] * (loc[2D+1+a, i] - loc[2D+1+a, p]) * (loc[2D+1+b, i] - loc[2D+1+b, p])
            end
            H[a, b, d] += h / n
        end
    end
    for d in 1:D, b in 1:M, a in 1:b
        H[b, a, d] = H[a, b, d]
    end
    return H
end

"""
    Pull(weight, Φ, target)

A penalty `weight * Σ_d (Σ_b Φ_b θ_bd - target_d)²` added to a fit's cost: it pulls the drift at one
frame, whose Φ are given, toward `target`.
"""
struct Pull
    weight::Float64
    Φ::Vector{Float64}
    target::Vector{Float64}
end

"""
    minimize_cost(q, θ, pulls = Pull[]) -> θ

Minimize the neighbor cost plus the penalties from `θ` with the neighbors last found (BFGS with exact
derivatives, its first step scaled by `curvature`).
"""
function minimize_cost(q::NeighborSum, θ::Matrix{Float64}, pulls::Vector{Pull} = Pull[])
    M, D = size(θ)
    H = curvature(q, θ)
    for p in pulls, d in 1:D
        H[:, :, d] .+= 2 .* p.weight .* p.Φ .* p.Φ'
    end
    inverse = zeros(M * D, M * D)
    for d in 1:D
        h = H[:, :, d]
        # The mean curvature is added in every direction. Along a direction that few neighbor pairs
        # constrain, the bare parabola's first step went hundreds of nm on chunks of under 200
        # localizations (degree 3), into minima far from the start.
        floor = max(tr(h) / M, 1.0e-3)
        r = (d-1)*M+1:d*M
        inverse[r, r] = inv(Symmetric(h + floor * I))
    end
    function cost_and_gradient!(F, G, v)
        t = reshape(v, M, D)
        g = G === nothing ? nothing : reshape(G, M, D)
        cost = neighbor_cost!(g, q, t)
        for p in pulls, d in 1:D
            gap = dot(p.Φ, view(t, :, d)) - p.target[d]
            cost += p.weight * gap^2
            g === nothing || (g[:, d] .+= 2 * p.weight * gap .* p.Φ)
        end
        return cost
    end
    result = optimize(Optim.only_fg!(cost_and_gradient!), vec(θ), BFGS(; initial_invH = _ -> inverse),
                      Optim.Options(; x_abstol = _FIT_STEP_TOL))
    return Matrix(reshape(Optim.minimizer(result), M, D))
end

"""
    fit_drift(q, θ, pulls = Pull[]) -> θ

Minimize from `θ`, finding the neighbors there and again, at most twice, after a minimization that
moved the drift by `_REBUILD_THRESHOLD` or more since they were found.
"""
function fit_drift(q::NeighborSum, θ::Matrix{Float64}, pulls::Vector{Pull} = Pull[])
    for _ in 1:3
        find_neighbors!(q, θ)
        θ = minimize_cost(q, θ, pulls)
        moved(q, θ, q.found_at) < _REBUILD_THRESHOLD && break
    end
    return θ
end

"The neighbor cost at `θ` with the neighbors found there."
function fresh_cost(q::NeighborSum, θ::Matrix{Float64})
    find_neighbors!(q, θ)
    return neighbor_cost!(nothing, q, θ)
end

"""
    max_drift_magnitude(intra, nframes)

Compute maximum drift magnitude across test frames for current polynomial.
Kept for callers outside the cost-function hot path (e.g. findintra! outer
loop convergence checks) — rebuild gating itself uses vector deltas now.
"""
function max_drift_magnitude(intra::AbstractIntraDrift, nframes::Int)
    max_drift = 0.0
    for frame in (1, max(1, nframes ÷ 2), max(1, nframes))
        drift_sq = 0.0
        for dim in 1:intra.ndims
            d = evaluate_at_frame(intra.dm[dim], frame)
            drift_sq += d * d
        end
        max_drift = max(max_drift, sqrt(drift_sq))
    end
    return max_drift
end

"""
    drift_vecs!(buf, intra, nframes)

Fill `buf` (ndims × _DRIFT_TEST_FRAMES_N) with drift vectors at test frames
[1, ⌊nframes/2⌋, nframes]. Using vectors (not just magnitudes) means a
direction/sign change at the same magnitude is still picked up as a change.
"""
@inline function drift_vecs!(buf::AbstractMatrix, intra::AbstractIntraDrift, nframes::Int)
    f1 = 1
    f2 = max(1, nframes ÷ 2)
    f3 = max(1, nframes)
    @inbounds for dim in 1:intra.ndims
        buf[dim, 1] = evaluate_at_frame(intra.dm[dim], f1)
        buf[dim, 2] = evaluate_at_frame(intra.dm[dim], f2)
        buf[dim, 3] = evaluate_at_frame(intra.dm[dim], f3)
    end
    return buf
end

"""
    max_drift_vec_delta(current, last)

Max Euclidean norm of column-wise differences between two ndims × n_test_frames
drift-vector matrices. Triggers a rebuild if this exceeds rebuild_threshold
even when the scalar magnitude max_drift_magnitude is unchanged (e.g. rotation
of the drift vector at the midpoint frame).
"""
@inline function max_drift_vec_delta(current::AbstractMatrix{T}, last::AbstractMatrix{T}) where {T<:Real}
    max_delta = zero(T)
    n_dim, n_test = size(current)
    @inbounds for col in 1:n_test
        d2 = zero(T)
        for row in 1:n_dim
            d = current[row, col] - last[row, col]
            d2 += d * d
        end
        s = sqrt(d2)
        max_delta = s > max_delta ? s : max_delta
    end
    return max_delta
end
