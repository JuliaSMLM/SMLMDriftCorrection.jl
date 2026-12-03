# Legendre polynomial drift model implementation
# Uses orthogonal basis functions for better optimization conditioning

using LegendrePolynomials: Pl

"""
    LegendrePoly1D

Univariate Legendre polynomial drift model for a single spatial dimension.
Coefficients are for P_1(t), P_2(t), ..., P_degree(t) where t is normalized to [-1, 1].

Note: P_0 (constant) is NOT included because the inter-dataset shift already
handles global offsets. This matches the convention for standard Polynomial1D
which uses t^1, t^2, ... (no constant term).

The key advantage over standard polynomials: orthogonal basis functions mean
each coefficient captures independent variation, leading to better-conditioned
optimization.
"""
mutable struct LegendrePoly1D <: AbstractIntraDrift1D
    degree::Int
    coefficients::Vector{Float64}
    n_frames::Int  # needed for time normalization
end

function LegendrePoly1D(degree::Int, n_frames::Int)
    # degree coefficients for P_1 through P_degree (no P_0 constant term)
    return LegendrePoly1D(degree, zeros(degree), n_frames)
end

"""
Normalize frame number to [-1, 1] for Legendre polynomial evaluation.
Frame 1 maps to -1, frame n_frames maps to +1.

Degenerate n_frames=1 (a single-frame acquisition) maps to t=0 (interval midpoint)
since [-1, +1] collapses — without this guard the division by `n_frames - 1` would
throw. Polynomials degree>0 evaluate to 0 at t=0 for odd basis functions, and to
a constant for even ones, which is the sensible behaviour when no time axis exists.

Note: If frame is outside [1, n_frames] (and n_frames > 1), the Legendre polynomial
evaluation will throw a DomainError. This is intentional - it exposes bugs in frame
assignment rather than hiding them with defensive clamping.
"""
function normalize_frame(frame::Int, n_frames::Int)
    n_frames <= 1 && return 0.0
    return 2 * (frame - 1) / (n_frames - 1) - 1
end

"""
Apply drift to coordinate using Legendre polynomial model.
Uses P_1 through P_degree (no constant P_0 term).
"""
function applydrift(x::AbstractFloat, framenum::Int, p::LegendrePoly1D)
    t = normalize_frame(framenum, p.n_frames)
    for nn = 1:p.degree
        x += p.coefficients[nn] * Pl(t, nn)
    end
    return x
end

"""
Correct drift from coordinate using Legendre polynomial model.
Uses P_1 through P_degree (no constant P_0 term).
"""
function correctdrift(x::AbstractFloat, framenum::Int, p::LegendrePoly1D)
    t = normalize_frame(framenum, p.n_frames)
    for nn = 1:p.degree
        x -= p.coefficients[nn] * Pl(t, nn)
    end
    return x
end

"""
    IntraLegendre

Intra-dataset Legendre drift model - wraps one LegendrePoly1D per spatial dimension.
"""
mutable struct IntraLegendre <: AbstractIntraDrift
    ndims::Int
    dm::Vector{LegendrePoly1D}
end

function IntraLegendre(ndims::Int, n_frames::Int; degree::Int=2)
    dm = Vector{LegendrePoly1D}(undef, ndims)
    for ii = 1:ndims
        dm[ii] = LegendrePoly1D(degree, n_frames)
    end
    return IntraLegendre(ndims, dm)
end

"""
Convert Legendre intra-dataset polynomials to coefficient vector (θ).
Layout: [c1_x, c2_x, ..., c1_y, c2_y, ...]  (coefficients for P_1, P_2, ...)
"""
function intra2theta(p::IntraLegendre)
    n_coeffs = p.dm[1].degree  # degree coefficients (P_1 through P_degree)
    l = p.ndims * n_coeffs
    θ = zeros(Float64, l)
    for ii = 1:p.ndims, jj = 1:n_coeffs
        θ[jj + (ii - 1) * n_coeffs] = p.dm[ii].coefficients[jj]
    end
    return θ
end

"""
Convert coefficient vector (θ) to Legendre intra-dataset polynomials.
"""
function theta2intra!(p::IntraLegendre, θ::Vector{<:Real})
    n_coeffs = p.dm[1].degree
    for ii = 1:p.ndims, jj = 1:n_coeffs
        p.dm[ii].coefficients[jj] = θ[jj + (ii - 1) * n_coeffs]
    end
end

"""
Initialize Legendre coefficients with random values.
Called by findintra! before optimization.
"""
function initialize_random!(p::IntraLegendre, rscale::Real, nframes::Int)
    for jj = 1:p.ndims
        n_coeffs = p.dm[jj].degree
        # For Legendre, coefficients don't need frame-scaling
        # because basis functions are already normalized to [-1, 1]
        p.dm[jj].coefficients = rscale * randn(n_coeffs)
    end
end

"""
    LegendrePolynomial

Combined intra + inter Legendre drift model.
Contains one IntraLegendre per dataset plus inter-dataset shifts.
The n_frames field stores the valid frame range for drift evaluation.
"""
mutable struct LegendrePolynomial <: AbstractIntraInter
    ndatasets::Int
    n_frames::Int
    intra::Vector{IntraLegendre}
    inter::Vector{InterShift}
end

"""
Construct Legendre drift model.

# Arguments
- `ndims`: number of spatial dimensions (2 or 3)
- `ndatasets`: number of datasets
- `nframes`: frames per dataset
- `degree`: polynomial degree (default 2)
- `initialize`: "zeros" (default) or "random"
- `rscale`: scale for random initialization (default 0.01)
"""
function LegendrePolynomial(ndims::Int, ndatasets::Int, nframes::Int;
            degree=2, initialize::String="zeros", rscale=0.01)

    intra = Vector{IntraLegendre}(undef, ndatasets)
    inter = Vector{InterShift}(undef, ndatasets)

    for ii = 1:ndatasets
        intra[ii] = IntraLegendre(ndims, nframes; degree=degree)
        inter[ii] = InterShift(ndims)
    end

    if initialize == "random"
        for ii = 1:ndatasets, jj = 1:ndims
            inter[ii].dm[jj] = rscale * randn()
            # For Legendre polynomials, coefficients don't need frame-scaling
            # because basis functions are already normalized to [-1, 1]
            # Use 'degree' coefficients for P_1 through P_degree (no P_0)
            intra[ii].dm[jj].coefficients = rscale * randn(degree)
        end
    end

    return LegendrePolynomial(ndatasets, nframes, intra, inter)
end

# Constructor from any SMLD — uses nDims() for correct 2D/3D dispatch
function LegendrePolynomial(smld::SMLD; degree::Int=2, initialize::String="zeros", rscale=0.1)
    return LegendrePolynomial(nDims(smld), smld.n_datasets, smld.n_frames;
                              degree=degree, initialize=initialize, rscale=rscale)
end

"""
    evaluate_at_frame(p::LegendrePoly1D, frame::Int)

Evaluate Legendre polynomial drift at a specific frame number.
Returns the drift value (not the corrected coordinate).
"""
function evaluate_at_frame(p::LegendrePoly1D, frame::Int)
    t = normalize_frame(frame, p.n_frames)
    val = 0.0
    for nn in 1:p.degree
        val += p.coefficients[nn] * Pl(t, nn)
    end
    return val
end

"""
    evaluate_drift(intra::IntraLegendre, frame::Int)

Evaluate intra-dataset Legendre drift at a specific frame.
Returns vector of drift values [dx, dy] or [dx, dy, dz].
"""
function evaluate_drift(intra::IntraLegendre, frame::Int)
    drift = zeros(intra.ndims)
    for dim in 1:intra.ndims
        drift[dim] = evaluate_at_frame(intra.dm[dim], frame)
    end
    return drift
end

"""
    _frame_count(intra::IntraLegendre) -> Int

Frames of the dataset `intra` models: its polynomials map frames `1:_frame_count(intra)`
to [-1, 1]. Equal to the SMLD's `n_frames` except for the chunks of a chunked continuous
run, which each keep their own count (`_set_frame_counts!`).
"""
_frame_count(intra::IntraLegendre) = intra.dm[1].n_frames

"""
    _set_frame_counts!(model::LegendrePolynomial, counts::Vector{Int}) -> model

Normalize dataset `n`'s polynomials over its own frames, `1:counts[n]`. `chunk_smld` gives
every chunk of a dataset the same number of frames except the last, which takes the
remainder, so the chunks of one acquisition can differ in length.
"""
function _set_frame_counts!(model::LegendrePolynomial, counts::Vector{Int})
    length(counts) == model.ndatasets ||
        throw(DimensionMismatch("$(length(counts)) frame counts for $(model.ndatasets) datasets"))
    for n in 1:model.ndatasets, p in model.intra[n].dm
        p.n_frames = counts[n]
    end
    return model
end

"""
    _rebase_frame_counts!(model::LegendrePolynomial, counts::Vector{Int}) -> model

Re-express dataset `n`'s polynomials over frames `1:counts[n]` without changing the drift at
any frame. A polynomial in the old normalized time is a polynomial of the same degree in the
new one; its Legendre coefficients are solved exactly from `degree + 1` points, and the
constant term (which the intra model has no place for) moves into `inter[n]`, so
`inter[n] + intra[n](f)` is unchanged at every frame. Unlike `_set_frame_counts!`, which
reinterprets the coefficients (right for a warm start, which only seeds a fit), this keeps a
fitted model's correction.
"""
function _rebase_frame_counts!(model::LegendrePolynomial, counts::Vector{Int})
    length(counts) == model.ndatasets ||
        throw(DimensionMismatch("$(length(counts)) frame counts for $(model.ndatasets) datasets"))
    tnorm(f, n) = n <= 1 ? 0.0 : 2 * (f - 1) / (n - 1) - 1
    for n in 1:model.ndatasets, (d, p) in enumerate(model.intra[n].dm)
        new, old, deg = counts[n], p.n_frames, p.degree
        new == old && continue
        drift(f) = sum((p.coefficients[k] * Pl(tnorm(f, old), k) for k in 1:deg); init = 0.0)
        if deg == 0
            p.n_frames = new
        elseif new <= 1
            model.inter[n].dm[d] += drift(1.0)
            fill!(p.coefficients, 0.0)
            p.n_frames = new
        else
            ts = range(-1.0, 1.0; length = deg + 1)
            vals = [drift((t + 1) * (new - 1) / 2 + 1) for t in ts]
            c = [Pl(t, k) for t in ts, k in 0:deg] \ vals
            model.inter[n].dm[d] += c[1]
            p.coefficients = c[2:end]
            p.n_frames = new
        end
    end
    return model
end

"""
    endpoint_drift(intra::IntraLegendre[, n_frames::Int])

Evaluate Legendre drift at the endpoint of a dataset: by default its own last frame
(`_frame_count`), where t = +1 (t = 0 for a one-frame dataset).
"""
endpoint_drift(intra::IntraLegendre) = evaluate_drift(intra, _frame_count(intra))
endpoint_drift(intra::IntraLegendre, n_frames::Int) = evaluate_drift(intra, n_frames)

"""
    startpoint_drift(intra::IntraLegendre)

Evaluate Legendre drift at the startpoint (frame 1) of a dataset.
Note: For Legendre, this evaluates at t=-1, which is NOT zero.
"""
startpoint_drift(intra::IntraLegendre) = evaluate_drift(intra, 1)
