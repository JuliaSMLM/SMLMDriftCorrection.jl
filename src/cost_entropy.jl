"""
Entropy based cost function.  See
"Drift correction in localization microscopy using entropy minimization",
Jelmer Cnossen, Tao Ju Cui, Chirlmin Joo, and Carlas Smith;
Optics Express, Volume 29, Issue 18, pp 27961-27974, 30 August 2021;
https://doi.org/10.1364/OE.426620

Optimized for minimal allocations - uses scalar operations in inner loops.
"""

# Zero-allocation logsumexp for pre-allocated buffers: log of the neighbor sum without the own
# term, as the inter refine uses it (see costfun_entropy_inter_2D_merged)
@inline function _logsumexp(x::AbstractVector{T}, n::Int) where T
    m = x[1]
    @inbounds for i in 2:n
        xi = x[i]
        m = ifelse(xi > m, xi, m)
    end
    s = zero(T)
    @inbounds for i in 1:n
        s += exp(x[i] - m)
    end
    return m + log(s)
end

"""
    _logsumexp_self(x, n) -> log(1 + Σ_{j ≤ n} exp(x[j]))

Log of a localization's neighbor sum with its own term included. In the entropy bound of
Cnossen et al. (2021) the sum over j runs over every component, j = i too, whose term is
exp(-KL(p_i || p_i)) = exp(0) = 1. `x[1:n]` holds -KL to the n nearest other
localizations. The self term bounds each localization's contribution from below by 0:
a localization with no partner nearby contributes about log(1) = 0 whatever the distance to
its nearest unrelated neighbor, instead of -KL to that neighbor, which grows with the
squared distance without limit and lets isolated localizations decide a drift fit.
"""
@inline function _logsumexp_self(x::AbstractVector{T}, n::Int) where T
    m = zero(T)  # the self term's exponent
    @inbounds for i in 1:n
        xi = x[i]
        m = ifelse(xi > m, xi, m)
    end
    s = zero(T)
    @inbounds for i in 1:n
        s += exp(x[i] - m)
    end
    # -KL <= 0, so m = 0 in use: log1p keeps neighbor mass far below 1 (adding it to the 1 of
    # the self term first would round it away)
    return m == 0 ? log1p(s) : m + log(exp(-m) + s)
end

# ============================================================================
# Entropy of localization uncertainties (H_i(D) base term)
# ============================================================================

"""
The drift-independent constant the fit costs carry: a sum over the localizations of
`0.5 log(2πe) + 0.5 log(σ_x σ_y)` (3D: `σ_x σ_y σ_z`). It is not the entropy of the mixture's
components (a K-dimensional Gaussian's is `(K/2) log(2πe) + Σ_k log σ_k`, see
`_component_entropy_mean`), and the costs add it to a per-localization mean, so it
dominates their value as N grows. It only offsets them: the fits' minima and the comparisons
between candidates do not depend on it. The overlap arbiter's tie tolerance (`_COST_RTOL`)
is relative to the cost and so scales with it.
"""
function entropy_HD(σ_x::Vector{T}, σ_y::Vector{T}) where {T<:Real}
    c = T(0.5) * log(T(2) * T(π) * T(ℯ))
    out = T(0)
    @inbounds for i in eachindex(σ_x)
        out += c + T(0.5) * log(σ_x[i] * σ_y[i])
    end
    return out
end

function entropy_HD(σ_x::Vector{T}, σ_y::Vector{T}, σ_z::Vector{T}) where {T<:Real}
    c = T(0.5) * log(T(2) * T(π) * T(ℯ))
    out = T(0)
    @inbounds for i in eachindex(σ_x)
        out += c + T(0.5) * log(σ_x[i] * σ_y[i] * σ_z[i])
    end
    return out
end

"""
    _component_entropy_mean(σ_x, σ_y[, σ_z]) -> T

Mean over the localizations of the differential entropy of each one's Gaussian,
`(K/2) log(2πe) + Σ_k log σ_k` for K axes: the first term of the entropy bound of
Cnossen et al. (2021), which `ub_entropy` reports per localization.
"""
function _component_entropy_mean(σ_x::Vector{T}, σ_y::Vector{T}) where {T<:Real}
    out = T(0)
    @inbounds for i in eachindex(σ_x)
        out += log(σ_x[i] * σ_y[i])
    end
    return log(T(2) * T(π) * T(ℯ)) + out / length(σ_x)
end

function _component_entropy_mean(σ_x::Vector{T}, σ_y::Vector{T}, σ_z::Vector{T}) where {T<:Real}
    out = T(0)
    @inbounds for i in eachindex(σ_x)
        out += log(σ_x[i] * σ_y[i] * σ_z[i])
    end
    return T(1.5) * log(T(2) * T(π) * T(ℯ)) + out / length(σ_x)
end

# ============================================================================
# Divergence functions - optimized scalar versions (no allocations)
# ============================================================================

"""
Kullback-Leibler divergence for 2D - scalar operations, zero allocations.
"""
@inline function divKL_2D(x1::T, y1::T, sx1::T, sy1::T,
                          x2::T, y2::T, sx2::T, sy2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    sj2_x = sx2^2
    sj2_y = sy2^2

    out = log(sj2_x / si2_x) + si2_x / sj2_x + (x1 - x2)^2 / sj2_x
    out += log(sj2_y / si2_y) + si2_y / sj2_y + (y1 - y2)^2 / sj2_y
    out -= T(2)
    out /= T(2)
    return out
end

"""
Kullback-Leibler divergence for 3D - scalar operations, zero allocations.
"""
@inline function divKL_3D(x1::T, y1::T, z1::T, sx1::T, sy1::T, sz1::T,
                          x2::T, y2::T, z2::T, sx2::T, sy2::T, sz2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    si2_z = sz1^2
    sj2_x = sx2^2
    sj2_y = sy2^2
    sj2_z = sz2^2

    out = log(sj2_x / si2_x) + si2_x / sj2_x + (x1 - x2)^2 / sj2_x
    out += log(sj2_y / si2_y) + si2_y / sj2_y + (y1 - y2)^2 / sj2_y
    out += log(sj2_z / si2_z) + si2_z / sj2_z + (z1 - z2)^2 / sj2_z
    out -= T(3)
    out /= T(2)
    return out
end

"""
Symmetric divergence for 2D using combined variance.
"""
@inline function divSymmetric_2D(x1::T, y1::T, sx1::T, sy1::T,
                                  x2::T, y2::T, sx2::T, sy2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    sj2_x = sx2^2
    sj2_y = sy2^2

    out = log(sj2_x / si2_x) + si2_x / sj2_x + (x1 - x2)^2 / (si2_x + sj2_x)
    out += log(sj2_y / si2_y) + si2_y / sj2_y + (y1 - y2)^2 / (si2_y + sj2_y)
    out -= T(2)
    out /= T(2)
    return out
end

"""
Symmetric divergence for 3D using combined variance.
"""
@inline function divSymmetric_3D(x1::T, y1::T, z1::T, sx1::T, sy1::T, sz1::T,
                                  x2::T, y2::T, z2::T, sx2::T, sy2::T, sz2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    si2_z = sz1^2
    sj2_x = sx2^2
    sj2_y = sy2^2
    sj2_z = sz2^2

    out = log(sj2_x / si2_x) + si2_x / sj2_x + (x1 - x2)^2 / (si2_x + sj2_x)
    out += log(sj2_y / si2_y) + si2_y / sj2_y + (y1 - y2)^2 / (si2_y + sj2_y)
    out += log(sj2_z / si2_z) + si2_z / sj2_z + (z1 - z2)^2 / (si2_z + sj2_z)
    out -= T(3)
    out /= T(2)
    return out
end

"""
Bhattacharyya distance for 2D.
"""
@inline function divBhattacharyya_2D(x1::T, y1::T, sx1::T, sy1::T,
                                      x2::T, y2::T, sx2::T, sy2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    sj2_x = sx2^2
    sj2_y = sy2^2

    out = T(0)
    # X dimension
    var_ratio_sum = si2_x / sj2_x + sj2_x / si2_x + T(2)
    out += T(0.25) * log(T(0.25) * var_ratio_sum)
    out += T(0.25) * (x1 - x2)^2 / (si2_x + sj2_x)
    # Y dimension
    var_ratio_sum = si2_y / sj2_y + sj2_y / si2_y + T(2)
    out += T(0.25) * log(T(0.25) * var_ratio_sum)
    out += T(0.25) * (y1 - y2)^2 / (si2_y + sj2_y)

    return out
end

"""
Bhattacharyya distance for 3D.
"""
@inline function divBhattacharyya_3D(x1::T, y1::T, z1::T, sx1::T, sy1::T, sz1::T,
                                      x2::T, y2::T, z2::T, sx2::T, sy2::T, sz2::T) where {T<:Real}
    si2_x = sx1^2
    si2_y = sy1^2
    si2_z = sz1^2
    sj2_x = sx2^2
    sj2_y = sy2^2
    sj2_z = sz2^2

    out = T(0)
    for (si2, sj2, d) in ((si2_x, sj2_x, x1-x2), (si2_y, sj2_y, y1-y2), (si2_z, sj2_z, z1-z2))
        var_ratio_sum = si2 / sj2 + sj2 / si2 + T(2)
        out += T(0.25) * log(T(0.25) * var_ratio_sum)
        out += T(0.25) * d^2 / (si2 + sj2)
    end
    return out
end

"""
Mahalanobis-like distance for 2D.
"""
@inline function divMahalanobis_2D(x1::T, y1::T, sx1::T, sy1::T,
                                    x2::T, y2::T, sx2::T, sy2::T) where {T<:Real}
    return (x1 - x2)^2 / (sx1^2 + sx2^2) + (y1 - y2)^2 / (sy1^2 + sy2^2)
end

"""
Mahalanobis-like distance for 3D.
"""
@inline function divMahalanobis_3D(x1::T, y1::T, z1::T, sx1::T, sy1::T, sz1::T,
                                    x2::T, y2::T, z2::T, sx2::T, sy2::T, sz2::T) where {T<:Real}
    return (x1 - x2)^2 / (sx1^2 + sx2^2) +
           (y1 - y2)^2 / (sy1^2 + sy2^2) +
           (z1 - z2)^2 / (sz1^2 + sz2^2)
end

# ============================================================================
# Entropy computation - threaded with per-thread buffers
# ============================================================================

"""
Select divergence function by name (2D).
"""
@inline function select_divfunc_2D(divmethod::String)
    if divmethod == "KL"
        return divKL_2D
    elseif divmethod == "Symmetric"
        return divSymmetric_2D
    elseif divmethod == "Bhattacharyya"
        return divBhattacharyya_2D
    elseif divmethod == "Mahalanobis"
        return divMahalanobis_2D
    else
        error("Unknown divmethod: $divmethod")
    end
end

"""
Select divergence function by name (3D).
"""
@inline function select_divfunc_3D(divmethod::String)
    if divmethod == "KL"
        return divKL_3D
    elseif divmethod == "Symmetric"
        return divSymmetric_3D
    elseif divmethod == "Bhattacharyya"
        return divBhattacharyya_3D
    elseif divmethod == "Mahalanobis"
        return divMahalanobis_3D
    else
        error("Unknown divmethod: $divmethod")
    end
end

"""
Entropy1 for 2D - sequential with minimal allocations.

# Arguments
- idxs: Vector of neighbor indices from KNN
- x, y: Localization positions
- σ_x, σ_y: Localization uncertainties
- divmethod: Divergence method ("KL", "Symmetric", "Bhattacharyya", "Mahalanobis")
- kldiv: Pre-allocated work buffer of length >= maxn (optional)
"""
function entropy1_2D(idxs::Vector{Vector{Int}},
                     x::Vector{T}, y::Vector{T},
                     σ_x::Vector{T}, σ_y::Vector{T};
                     divmethod::String="KL",
                     kldiv::Vector{T}=Vector{T}(undef, length(idxs[1]) - 1)) where {T<:Real}

    divfunc = select_divfunc_2D(divmethod)
    maxn = length(idxs[1]) - 1
    N = length(x)
    log_maxn = log(T(maxn + 1))  # maxn neighbors and the localization itself

    out = T(0)

    @inbounds for i in 1:N
        idx = idxs[i]
        xi, yi = x[i], y[i]
        sxi, syi = σ_x[i], σ_y[i]

        j = 0
        for jj in idx  # skip the query by identity (coincident points can come first)
            j == maxn && break
            jj == i && continue
            j += 1
            kldiv[j] = -divfunc(xi, yi, sxi, syi, x[jj], y[jj], σ_x[jj], σ_y[jj])
        end

        out += _logsumexp_self(kldiv, maxn) - log_maxn
    end

    # weight 1/N of the mixture: out sums log((1 + Σ)/(maxn + 1)), so add log(N/(maxn + 1))
    return _component_entropy_mean(σ_x, σ_y) - out / N + log(T(N) / T(maxn + 1))
end

"""
Entropy1 for 3D - sequential with minimal allocations.
"""
function entropy1_3D(idxs::Vector{Vector{Int}},
                     x::Vector{T}, y::Vector{T}, z::Vector{T},
                     σ_x::Vector{T}, σ_y::Vector{T}, σ_z::Vector{T};
                     divmethod::String="KL",
                     kldiv::Vector{T}=Vector{T}(undef, length(idxs[1]) - 1)) where {T<:Real}

    divfunc = select_divfunc_3D(divmethod)
    maxn = length(idxs[1]) - 1
    N = length(x)
    log_maxn = log(T(maxn + 1))  # maxn neighbors and the localization itself

    out = T(0)

    @inbounds for i in 1:N
        idx = idxs[i]
        xi, yi, zi = x[i], y[i], z[i]
        sxi, syi, szi = σ_x[i], σ_y[i], σ_z[i]

        j = 0
        for jj in idx  # skip the query by identity (coincident points can come first)
            j == maxn && break
            jj == i && continue
            j += 1
            kldiv[j] = -divfunc(xi, yi, zi, sxi, syi, szi,
                               x[jj], y[jj], z[jj], σ_x[jj], σ_y[jj], σ_z[jj])
        end

        out += _logsumexp_self(kldiv, maxn) - log_maxn
    end

    return _component_entropy_mean(σ_x, σ_y, σ_z) - out / N + log(T(N) / T(maxn + 1))
end

# ============================================================================
# Upper bound entropy - main entry points
# ============================================================================

"""
Entropy upper bound based on maxn nearest neighbors of each localization (2D).

Returns the bound per localization, in nats: the mean entropy of the localizations' Gaussians
(`_component_entropy_mean`) minus the mean over localizations i of
`log((1 + Σ_j exp(-D(p_i ‖ p_j))) / N)`, j over i's `maxn` nearest other localizations, the 1
being i's own term. This is the bound of Cnossen et al. (2021) with each localization's sum
cut to itself and its `maxn` nearest others; the terms left out are positive, so with the
default `divmethod = "KL"` the value stays an upper bound on the entropy of the mixture of the N
Gaussians. The bound holds for the KL divergence only: with another `divmethod` the value is
the same expression and need not bound the entropy (two 10 nm Gaussians 20 nm apart: -6.15
nats with "Bhattacharyya", the mixture -6.04). Before 0.2.12 it left
out the own term, normalized by `maxn` instead of N, and added the drift-independent
`entropy_HD` sum instead of the mean component entropy.

# Arguments
- x, y: Vectors of localization positions
- σ_x, σ_y: Vectors of localization uncertainties
- maxn: Maximum number of neighbors considered (default 200)
- divmethod: Divergence method ("KL", "Symmetric", "Bhattacharyya", "Mahalanobis")
"""
function ub_entropy(x::Vector{T}, y::Vector{T},
                    σ_x::Vector{T}, σ_y::Vector{T};
                    maxn::Int=200,
                    symmetric::Bool=false,
                    divmethod::String="") where {T<:Real}

    # Handle legacy symmetric parameter
    if isempty(divmethod)
        divmethod = symmetric ? "Symmetric" : "KL"
    end

    N = length(x)
    maxn = min(maxn, N - 1)

    # Build KDTree from 2×N matrix (dimensions as rows)
    data = Matrix{T}(undef, 2, N)
    @inbounds for i in 1:N
        data[1, i] = x[i]
        data[2, i] = y[i]
    end

    kdtree = KDTree(data; leafsize=10)
    idxs, _ = knn(kdtree, data, maxn + 1, true)

    kldiv = Vector{T}(undef, maxn)
    entropy1_2D(idxs, x, y, σ_x, σ_y; divmethod=divmethod, kldiv=kldiv)
end

"""
Entropy upper bound based on maxn nearest neighbors of each localization (3D).
"""
function ub_entropy(x::Vector{T}, y::Vector{T}, z::Vector{T},
                    σ_x::Vector{T}, σ_y::Vector{T}, σ_z::Vector{T};
                    maxn::Int=200,
                    symmetric::Bool=false,
                    divmethod::String="") where {T<:Real}

    if isempty(divmethod)
        divmethod = symmetric ? "Symmetric" : "KL"
    end

    N = length(x)
    maxn = min(maxn, N - 1)

    # Build KDTree from 3×N matrix
    data = Matrix{T}(undef, 3, N)
    @inbounds for i in 1:N
        data[1, i] = x[i]
        data[2, i] = y[i]
        data[3, i] = z[i]
    end

    kdtree = KDTree(data; leafsize=10)
    idxs, _ = knn(kdtree, data, maxn + 1, true)

    kldiv = Vector{T}(undef, maxn)
    entropy1_3D(idxs, x, y, z, σ_x, σ_y, σ_z; divmethod=divmethod, kldiv=kldiv)
end

"""
Matrix interface for ub_entropy - extracts vectors and calls optimized version.
Expects r and σ to be N×K matrices (points as rows, dimensions as columns).
"""
function ub_entropy(r::Matrix{T}, σ::Matrix{T};
                    maxn::Int=200,
                    symmetric::Bool=false,
                    divmethod::String="") where {T<:Real}
    K = size(r, 2)
    if K == 2
        x = r[:, 1]
        y = r[:, 2]
        σ_x = σ[:, 1]
        σ_y = σ[:, 2]
        ub_entropy(x, y, σ_x, σ_y; maxn=maxn, symmetric=symmetric, divmethod=divmethod)
    elseif K == 3
        x = r[:, 1]
        y = r[:, 2]
        z = r[:, 3]
        σ_x = σ[:, 1]
        σ_y = σ[:, 2]
        σ_z = σ[:, 3]
        ub_entropy(x, y, z, σ_x, σ_y, σ_z; maxn=maxn, symmetric=symmetric, divmethod=divmethod)
    else
        error("Only 2D and 3D supported, got K=$K")
    end
end
