# Alignment of independent SMLDs (shift or affine transform)

"""
    align_smld(smlds; kwargs...) -> (Vector{<:SMLD}, AlignInfo)
    align_smld(smlds, config::AlignConfig) -> (Vector{<:SMLD}, AlignInfo)

Align a vector of independent SMLD structures to a common reference (the first).
Each SMLD is assumed to be an independent acquisition of the same FOV/structure.
All SMLDs must have the same concrete SMLD type. Their cameras may see different parts of the field
and have different pixel sizes, as long as the positions are in one coordinate system.
The shift is searched by three cross-correlations: of all localizations, of at most 4 per histogram bin,
and of one per bin. The first finds a few fiducial beads among thousands of molecules that each SMLD has of
its own; the others find shared molecules beside a bright spot that only one SMLD has. Of the three,
the shift whose matching sites exceed chance most is taken, over all sites or over those seen many times,
and `method=:entropy` refines it on those sites. A warning says when chance alone explains the matches:
the shift can then be wrong by micrometers.

# Arguments
- `smlds`: Vector of SMLD structures (>= 2 required)

# Keyword Arguments
- `method=:entropy`: `:entropy` (CC seed + entropy refine + registered overlap arbiter) or `:fft` (CC only)
- `transform=:shift`: `:shift` (translation only) or `:affine` (rotation + scale + translation)
- `maxn=100`: Maximum neighbors for entropy calculation
- `histbinsize=0.05`: Histogram bin size (μm) for cross-correlation
- `verbose=0`: Verbosity: 0=quiet, 1=info

`method=:entropy` keeps a refined shift only when registered mode's overlap arbiter
allows it. Occupancy chooses the basin; within 30 nm of the winner, lower entropy
decides among candidates without a significant site-level deficit. This guards
against refinement wandering to a wrong minimum. It does not apply a cross-correlation
shift with a component over 5 μm: an SMLD farther than that from the reference is left
unaligned, with a warning. `method=:fft` applies a shift of any size.

Localizations with a position or uncertainty that is not finite, or an uncertainty not above zero,
are left out of the fit; a warning counts them, and they are moved like the others. Without a single
usable uncertainty, `method=:entropy` returns the shift of the cross-correlation, with a warning.

`transform=:affine` is 2D only (3D data throws) and ignores `method`: it always runs the
shift-field cross-correlation method and needs about 200 localizations per tile
(`min_locs=200`).

# Returns
Tuple `(aligned_smlds, info::AlignInfo)` where:
- `aligned_smlds`: Vector of aligned SMLDs (first is unchanged)
- `info.shifts[i]`: shift of `smlds[i]` (`shifts[1]` = zeros); for `:affine`, the displacement at
  its centroid
- `info.transforms[i]`: diagnostic transform (ShiftTransform for `:shift`; a similarity
  fit `AffineTransform2D` for `:affine`, the forward transform from the reference to
  `smlds[i]`; its `tx`, `ty` are its translation at the coordinate origin, so they differ
  from `info.shifts[i]`, the displacement at the centroid).
- `info.diagnostic`: `nothing` for `:shift`; for `:affine` a NamedTuple with
  `affine_coeffs[i] = (a, b, c, d, e, f)` and `global_shifts[i]` — the **exact**
  per-dataset correction applied (the two internal passes composed): subtract
  `global_shifts[i]`, then `x -> x - (a·x + b·y + c)`, `y -> y - (d·x + e·y + f)`.
  Replaying it on the input reproduces the aligned positions to the rounding of the
  emitter coordinate type. `info.shifts[i]` is this correction's displacement of the
  input centroid (the mean displacement of the localizations). The similarity
  stored in `info.transforms[i]` is only a best-fit approximation of this general
  affine.

# Errors
A cross-correlation that fails in the FFT logs an `@error` line and stops the call
by rethrowing its original error. Neither method continues without it. An input
the cross-correlation refuses throws its own error without an `@error` line.
This also applies to `transform=:affine`.
On threaded paths, the original error arrives inside a `TaskFailedException` or
`CompositeException`.

# Example
```julia
# Shift-only (default)
(aligned, info) = align_smld(smlds)
info.shifts  # [zeros(2), [dx2, dy2], [dx3, dy3], ...]

# Affine (rotation + scale + translation)
(aligned, info) = align_smld(smlds; transform=:affine)
info.transforms[2]        # AffineTransform2D(θ, scale, tx, ty) — similarity approximation
info.diagnostic.affine_coeffs[2]  # (a, b, c, d, e, f) — actual correction applied
```
"""
function align_smld(smlds::Vector{<:SMLD}; kwargs...)
    config = AlignConfig(; kwargs...)
    return align_smld(smlds, config)
end

function align_smld(smlds::Vector{<:SMLD}, config::AlignConfig)
    t0 = time()

    N = length(smlds)
    N >= 2 || error("align_smld requires at least 2 SMLDs, got $N")
    config.maxn >= 1 ||
        throw(ArgumentError("maxn must be at least 1 (neighbors per localization), got $(config.maxn)"))

    # Validate all have emitters
    for i in 1:N
        isempty(smlds[i].emitters) && error("align_smld: smlds[$i] has no emitters")
    end

    # Validate consistent dimensionality
    ndims_ref = nDims(smlds[1])
    for i in 2:N
        nDims(smlds[i]) == ndims_ref || error("align_smld: inconsistent dimensionality between smlds[1] ($ndims_ref D) and smlds[$i] ($(nDims(smlds[i])) D)")
    end

    config.method in (:entropy, :fft) || error("align_smld: unknown method $(config.method), expected :entropy or :fft")
    config.transform in (:shift, :affine) || error("align_smld: unknown transform $(config.transform), expected :shift or :affine")

    # The fits see only localizations they can use; the alignment is applied to all of them
    usable = [_usable(smlds[i]; uncertainties = false, name = "align_smld: smlds[$i]: ") for i in 1:N]

    if config.transform == :shift
        return _align_shift(smlds, usable, N, ndims_ref, config, t0)
    else  # :affine — always uses shift-field FFT method
        return _align_affine_fft(smlds, usable, N, ndims_ref, config, t0)
    end
end

# ============================================================================
# Shift-only alignment (original behavior)
# ============================================================================

function _align_shift(smlds, usable, N, ndims_ref, config, t0)
    fitted = map(_only, smlds, usable)
    shifts = Vector{Vector{Float64}}(undef, N)
    shifts[1] = zeros(ndims_ref)

    if config.method == :fft
        _align_fft!(shifts, fitted, ndims_ref, config)
    else
        _align_entropy!(shifts, fitted, ndims_ref, config)
    end

    # Apply shifts
    aligned = Vector{typeof(smlds[1])}(undef, N)
    aligned[1] = smlds[1]
    for i in 2:N
        aligned[i] = deepcopy(smlds[i])
        correctdrift!(aligned[i], shifts[i])
    end

    elapsed = time() - t0
    if config.verbose >= 1
        println("align_smld: aligned $N SMLDs ($(config.method), shift) in $(round(elapsed; digits=2))s")
        for i in 2:N
            println("  smlds[$i]: shift = $(round.(shifts[i]; digits=4))")
        end
    end

    transforms = AbstractAlignTransform[ShiftTransform(s) for s in shifts]
    info = AlignInfo(shifts, transforms, elapsed, config.method, config.transform, :cpu, nothing)
    return (aligned, info)
end

# ============================================================================
# FFT affine: shift-field method (sub-region CC + affine fit)
# ============================================================================

function _align_affine_fft(smlds, usable, N, ndims_ref, config, t0)
    ndims_ref == 2 || error("align_smld: transform=:affine with method=:fft only supports 2D")
    fitted = map(_only, smlds, usable)

    shifts = Vector{Vector{Float64}}(undef, N)
    shifts[1] = zeros(ndims_ref)
    transforms = Vector{AbstractAlignTransform}(undef, N)
    transforms[1] = AffineTransform2D(0.0, 1.0, 0.0, 0.0)
    aligned = Vector{typeof(smlds[1])}(undef, N)
    aligned[1] = smlds[1]

    # Record the exact affine correction actually applied per dataset, so callers
    # can recover the full general affine (transforms[i] stores only a similarity fit).
    affine_coeffs = Vector{NTuple{6, Float64}}(undef, N)
    global_shifts = Vector{Vector{Float64}}(undef, N)
    affine_coeffs[1] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    global_shifts[1] = zeros(ndims_ref)

    for i in 2:N
        # Pass 1: global shift + affine from shift field
        result = find_affine_shift_field(fitted[1], fitted[i];
                    histbinsize=config.histbinsize, min_locs=200)
        a, b, c, d, e, f = result.a, result.b, result.c, result.d, result.e, result.f

        aligned[i] = deepcopy(smlds[i])
        correctdrift!(aligned[i], result.global_shift)
        for nn in eachindex(aligned[i].emitters)
            x = aligned[i].emitters[nn].x; y = aligned[i].emitters[nn].y
            aligned[i].emitters[nn].x = x - (a*x + b*y + c)
            aligned[i].emitters[nn].y = y - (d*x + e*y + f)
        end

        if config.verbose >= 1
            θ1 = atan((d - b) / 2)
            println("  smlds[$i] pass1: θ=$(round(rad2deg(θ1); digits=3))°, sx=$(round(1+a; digits=5)), sy=$(round(1+e; digits=5)), tiles=$(result.n_tiles), rms=$(round(result.rms_residual*1000; digits=1))nm")
        end

        # Pass 2: refine on corrected data (residual should be small)
        result2 = find_affine_shift_field(fitted[1], _only(aligned[i], usable[i]);
                    histbinsize=config.histbinsize, min_locs=200)
        a2, b2, c2, d2, e2, f2 = result2.a, result2.b, result2.c, result2.d, result2.e, result2.f

        # Apply global shift residual + affine residual
        correctdrift!(aligned[i], result2.global_shift)
        for nn in eachindex(aligned[i].emitters)
            x = aligned[i].emitters[nn].x; y = aligned[i].emitters[nn].y
            aligned[i].emitters[nn].x = x - (a2*x + b2*y + c2)
            aligned[i].emitters[nn].y = y - (d2*x + e2*y + f2)
        end

        if config.verbose >= 1
            println("  smlds[$i] pass2: rms=$(round(result2.rms_residual*1000; digits=1))nm")
        end

        # Record the exact correction applied: the two passes composed into one global
        # shift G followed by one affine (A, t), so that p - G, then p - (A*p + t),
        # reproduces the aligned positions. With pass k applying p -> (I - A_k)*(p - g_k) - t_k:
        #   G = g1 + g2,  A = A1 + A2 - A2*A1,  t = t2 + (I - A2)*(t1 + A1*g2).
        g2x, g2y = result2.global_shift[1], result2.global_shift[2]
        wx = c + a*g2x + b*g2y
        wy = f + d*g2x + e*g2y
        total_a = a + a2 - (a2*a + b2*d); total_b = b + b2 - (a2*b + b2*e)
        total_d = d + d2 - (d2*a + e2*d); total_e = e + e2 - (d2*b + e2*e)
        total_c = c2 + wx - (a2*wx + b2*wy)
        total_f = f2 + wy - (d2*wx + e2*wy)
        total_global = result.global_shift .+ result2.global_shift
        affine_coeffs[i] = (total_a, total_b, total_c, total_d, total_e, total_f)
        global_shifts[i] = collect(total_global)

        # Total shift at the input centroid under the composed correction, which is
        # also the mean displacement of the localizations: G + A*(centroid - G) + t.
        ux = mean(em.x for em in fitted[i].emitters) - total_global[1]
        uy = mean(em.y for em in fitted[i].emitters) - total_global[2]
        shifts[i] = [total_global[1] + total_a*ux + total_b*uy + total_c,
                     total_global[2] + total_d*ux + total_e*uy + total_f]

        centroid = [total_global[1] + ux, total_global[2] + uy]
        transforms[i] = _similarity_from_correction(total_a, total_b, total_d, total_e, centroid, shifts[i])
    end

    elapsed = time() - t0
    config.verbose >= 1 && println("align_smld: aligned $N SMLDs (fft, affine) in $(round(elapsed; digits=2))s")

    diag = (affine_coeffs = affine_coeffs, global_shifts = global_shifts)
    info = AlignInfo(shifts, transforms, elapsed, config.method, config.transform, :cpu, diag)
    return (aligned, info)
end

"""
    _similarity_from_correction(a, b, d, e, centroid, shift) -> AffineTransform2D

Similarity `x' = s R(θ) x + t` (reference to target, as `AffineTransform2D` documents) closest
to an affine correction (target to reference) with linear part `M = I - [a b; d e]`, which for
a pure similarity is `R(θ)' / s`. `θ` is the rotation nearest to `M'`, `s` the geometric mean
scale, and `t` makes the similarity agree with the correction at `centroid`, the target's
centroid, which the correction moves to `centroid - shift`. The translation of a similarity is its
displacement of the coordinate origin, not of the centroid: the two differ by
`(s R(θ) - I) * (centroid - shift)`, about 0.2 μm per degree of rotation 13 μm from the origin.
"""
function _similarity_from_correction(a, b, d, e, centroid, shift)
    m11, m12, m21, m22 = 1 - a, -b, -d, 1 - e
    θ = atan(m12 - m21, m11 + m22)
    s = 1 / sqrt(abs(m11 * m22 - m12 * m21))
    x, y = centroid .- shift               # where the correction puts the centroid
    tx = centroid[1] - s * (cos(θ) * x - sin(θ) * y)
    ty = centroid[2] - s * (sin(θ) * x + cos(θ) * y)
    return AffineTransform2D(θ, s, tx, ty)
end

# --- Which shift: how far the sites it brings together exceed chance ---

"""
Sites are compared all together and among those localized more than each of these numbers of times: a bead
is seen in every frame, and a few shared ones say more than thousands of molecules that each SMLD has of its own.
"""
const _SEEN_OVER = (0, 10, 30, 100, 300, 1000)

"Shifts as good that chance would give, above which a shift is in doubt (`_chance`)."
const _DOUBT = log(0.05)

"Shifts as good that chance would give, below which a shift is beyond doubt (`_shift_on_sites`)."
const _SURE = log(0.001)

"The sites of a reference and an SMLD seen more than a number of times, as `_chance` compares them."
struct _Sites{S<:SMLD,T}
    ref::S                      # localizations of the reference
    tree::T                     # the same as a k-d tree
    sd::S                       # localizations of the SMLD
    w::Vector{Float64}          # their weights: a site sums to about 1
    expected::Float64           # sites of `sd` on one of the reference by chance, were all spread evenly
    places::Float64             # shifts that differ, over the field
    precise::Bool               # few precise localizations (`_precise_sites`): chance is counted from their pairs
end

"Sites of `ref` and `sd` for `_chance`, one entry for each of `_SEEN_OVER` that both have; `w_ref` from `_site_weights(ref)`."
function _shared_sites(ref::SMLD, sd::SMLD, w_ref::Vector{Float64}, n_dims::Int)
    w_sd = _site_weights(sd)
    cells = _cells(ref, sd, n_dims)
    sites = _Sites[]
    for seen in _SEEN_OVER
        in_ref, in_sd = (seen == 0 ? eachindex(w) : findall(<(1 / seen), w) for w in (w_ref, w_sd))
        (isempty(in_ref) || isempty(in_sd)) && break
        !isempty(sites) && length(in_ref) == length(last(sites).ref.emitters) && length(in_sd) == length(last(sites).w) && continue    # the same ones
        (ref_seen, sd_seen) = seen == 0 ? (ref, sd) : (filter_emitters(ref, in_ref), filter_emitters(sd, in_sd))
        expected = sum(w_ref[in_ref]) * sum(w_sd[in_sd]) / cells
        push!(sites, _Sites(ref_seen, _coord_tree(ref_seen, n_dims), sd_seen, w_sd[in_sd], expected, 2^n_dims * cells, false))
    end
    return sites
end

"How many places of radius `_CC_VERIFY_RADIUS` the field of `ref` and `sd` has."
function _cells(ref::SMLD, sd::SMLD, n_dims::Int)
    r = _CC_VERIFY_RADIUS
    (x_min, x_max, y_min, y_max) = _shared_field(ref, sd)
    cells = (x_max - x_min) * (y_max - y_min) / (π * r^2)
    n_dims == 2 && return cells
    (low, high) = extrema(e.z for s in (ref, sd) for e in s.emitters)
    return cells * max(high - low, 4r / 3) / (4r / 3)
end

"Weight of each localization, so that a site sums to about 1 however often it was seen and however wide it is."
_site_weights(sd::SMLD) = _occupancy_weights(sd; sep = 2 * _CC_VERIFY_RADIUS)

"""
    _chance(sites, shift) -> (chance, k)

Logarithm of how many shifts of the field would by chance bring as many sites onto the reference as `shift` does,
for the entry `sites[k]` where that is smallest. The more negative, the better the shift; above
`_DOUBT` chance alone explains it.

A site is on the reference within `_CC_VERIFY_RADIUS`. The number expected by chance is the larger of the one for sites
spread evenly and the one found 200 nm beside `shift` (median of four sides): in a cell more sites meet at any shift. The
probability of `k` sites or more where `m` are expected is at most `exp(-(k log(k / m) - k + m))` (Chernoff, Poisson).
"""
function _chance(sites::Vector{_Sites}, shift::Vector{Float64})
    (least, entry) = (Inf, 1)
    for (j, s) in enumerate(sites)
        k = _matched(s, shift)
        _log_shifts(s.places, k, s.expected) < least || continue        # more expected beside the shift can only raise it
        value = _log_shifts(s.places, k, max(s.expected, _beside(s, shift)))
        value < least && ((least, entry) = (value, j))
    end
    return (least, entry)
end

"Logarithm of how many of `places` shifts bring `k` sites or more together where `m` are expected (Chernoff bound, Poisson)."
_log_shifts(places, k, m) = log(places) - (k > m ? k * log(k / m) - k + m : 0.0)

"Sites on the reference 200 nm beside `shift`, median of four sides, from about 10,000 localizations."
function _beside(s::_Sites, shift::Vector{Float64})
    s.precise && return _pairs_beside(s, shift)
    step = max(1, length(s.w) ÷ 10_000)
    return median(_matched(s, shift .+ 0.2 .* (axis .== eachindex(shift)) .* side; step) for axis in 1:2 for side in (-1, 1))
end

"""
Pairs of sites that chance brings within `_CC_VERIFY_RADIUS` at `shift`, from the pairs found up to 0.25, 0.5 and 1 μm beside
it, the largest of the three. For few sites: at four places beside the shift there would mostly be none, while bright spots
that lie in groups, as aggregates in one cell do, meet far more often than spots spread over the field. `n` pairs count as
`n - √n`: one or two are no group, and would hide three shared beads.
"""
function _pairs_beside(s::_Sites, shift::Vector{Float64})
    r = _CC_VERIFY_RADIUS
    within = (0.25, 0.5, 1.0)
    pairs = zeros(3)
    for (b, w_ref) in zip(s.ref.emitters, _site_weights(s.ref)), (a, w) in zip(s.sd.emitters, s.w)
        d = hypot(a.x - b.x - shift[1], a.y - b.y - shift[2])
        2r < d < 1.0 && (pairs .+= w * w_ref .* (d .< within))
    end
    pairs .-= sqrt.(pairs)
    return max(0.0, maximum(pairs .* r^2 ./ (within .^ 2 .- (2r)^2)))
end

"""
    _align_seed(ref, sd, sites, histbinsize; limit = Inf, also = []) -> (; shift, chance, k, far)

The shift of `sd` from `ref` that an alignment starts from: of the cross-correlations of all localizations, of at most
`_CC_MAXCOUNT` a bin and of one a bin, the shift whose sites on the reference exceed chance most, with what `_chance`
returns for it. The first finds a few beads among thousands of molecules that each SMLD has of its own, but a bright spot
that only one of them has captures it; the second and third find shared molecules beside such spots. Of those within twice
`_CC_VERIFY_RADIUS` of that shift, which bring the same sites together, the one that brings them closest is taken (`_apart`).

The shifts `also` are compared with those three. A shift with a component over `limit` is not taken, and with none left the shift is zero. `far` is `(shift, chance)` of the
best of those not taken, else `nothing`.
"""
function _align_seed(ref, sd, sites, histbinsize; limit::Real = Inf, also = Vector{Float64}[])
    found = unique(vcat([Float64.(findshift(ref, sd; histbinsize, maxcount)) for maxcount in (nothing, _CC_MAXCOUNT, 1)], also))
    best(shifts) = isempty(shifts) ? nothing : argmin(first, [(_chance(sites, shift)..., shift) for shift in shifts])
    near = [shift for shift in found if maximum(abs, shift) <= limit]
    isempty(near) && push!(near, zero(first(found)))
    (_, k, shift) = best(near)
    close = [other for other in near if norm(other - shift) <= 2 * _CC_VERIFY_RADIUS]
    length(close) > 1 && (shift = argmin(other -> _apart(sites[k], other), close))
    (chance, k) = _chance(sites, shift)
    far = best(setdiff(found, near))
    return (; shift, chance, k, far = far === nothing ? nothing : (last(far), first(far)))
end

"Sum over the localizations of an entry of `_shared_sites` of their weight times `f` of the distance (μm) from the nearest of the reference after `shift`; from every `step`-th one."
function _over_sites(f, s::_Sites, shift::Vector{Float64}; step::Int = 1)
    total, at = 0.0, similar(shift)
    for i in 1:step:length(s.w)
        e = s.sd.emitters[i]
        at[1] = e.x - shift[1]
        at[2] = e.y - shift[2]
        length(at) == 3 && (at[3] = e.z - shift[3])
        total += s.w[i] * f(nn(s.tree, at)[2])
    end
    return step * total
end

"Sites on the reference after `shift`."
_matched(s::_Sites, shift::Vector{Float64}; step::Int = 1) = _over_sites(d -> d < _CC_VERIFY_RADIUS ? 1.0 : 0.0, s, shift; step)

"Distance of the sites from the reference after `shift`, each counted up to `_CC_VERIFY_RADIUS`, summed."
_apart(s::_Sites, shift::Vector{Float64}) = _over_sites(d -> min(d, _CC_VERIFY_RADIUS), s, shift)

"Warn where chance explains the sites that the shift found for `smlds[i]` brings onto the reference (`_chance`)."
function _warn_doubt(i::Int, shift::Vector{Float64}, chance::Float64)
    chance > _DOUBT || return
    @warn("SMLMDriftCorrection: align_smld: smlds[$i]: the shift found, $(round.(shift, digits=3)) μm, brings no more of its sites " *
          "within $(round(Int, 1000 * _CC_VERIFY_RADIUS)) nm of those of smlds[1] than chance does: the shift can be wrong by micrometers")
    return
end

# --- Beads in data whose blinks were joined over frames: one localization each, far more precise than a molecule's ---

"Most pairs of precise localizations that `_precise_shift` compares: beads are few."
const _MOST_PAIRS = 250_000

"""
How many usual localizations of `smld` each one is worth: the median variance over its own. Where the localizations of a
blink are joined over frames (SMLMFrameConnection), a bead that is always on is a single one, worth as many as the frames
it was joined from, and more if it is brighter than a molecule. Zeros where uncertainties are missing.
"""
function _worth(smld::SMLD)
    all(e -> _known(e, false), smld.emitters) || return zeros(length(smld.emitters))
    variances = [abs2(Float64(e.σ_x)) + abs2(Float64(e.σ_y)) for e in smld.emitters]
    return median(variances) ./ variances
end

"""
The last frame of each localization of `smld`: its own, but for one worth more than `_SEEN_OVER[2]` usual ones (`worth`), as beads
whose frames were joined are. A joined localization has the mean position of its frames and the number of the first; how long it lasted
it does not say. It is taken to last until the next one at its place (150 nm) that is worth a quarter of it or more, or to the last
frame recorded in its dataset, of which `n_frames` were taken: right for a bead that stays on, also where lost frames cut it in two.
Its brightness would mislead: a bead can be as dim as a molecule or far brighter. With `begun` below 1 only one that was on within that
part of its dataset, or follows such a one at its place, is a bead: where most localizations are poor, good molecules are worth as much.
"""
function _last_frames(smld::SMLD, worth::Vector{Float64}, n_frames::Vector{Int}; begun::Float64 = 1.0)
    last_frames = Int[e.frame for e in smld.emitters]
    precise = findall(>(_SEEN_OVER[2]), worth)
    isempty(precise) && return last_frames
    (seen, first_seen, last_seen) = (zeros(Int, length(n_frames)), copy(n_frames), zeros(Int, length(n_frames)))
    for e in smld.emitters
        seen[e.dataset] += 1
        first_seen[e.dataset] = min(first_seen[e.dataset], e.frame)
        last_seen[e.dataset] = max(last_seen[e.dataset], e.frame)
    end
    places = KDTree(reduce(hcat, [[Float64(e.x), Float64(e.y)] for e in smld.emitters[precise]]))
    for i in precise
        e = smld.emitters[i]
        ending = seen[e.dataset] > 100 ? last_seen[e.dataset] : n_frames[e.dataset]
        near = precise[inrange(places, [Float64(e.x), Float64(e.y)], 0.15)]
        frames = [smld.emitters[j].frame for j in near if smld.emitters[j].dataset == e.dataset && worth[j] > worth[i] / 4]
        minimum(frames) - first_seen[e.dataset] <= begun * n_frames[e.dataset] || continue
        next = minimum((frame for frame in frames if frame > e.frame); init = ending + 1)
        last_frames[i] = max(e.frame, next - 1)
    end
    return last_frames
end

"""
The localizations `keep` of `smld`, whose drift within datasets `intra` has been taken off (`nothing`: there was none), with
the drift of all their frames (`_last_frames`) taken off instead of that of one.
"""
function _whole_span(smld::SMLD, keep::Vector{Int}, worth::Vector{Float64}, intra)
    some = deepcopy(filter_emitters(smld, keep))
    (intra === nothing || isempty(keep)) && return some
    last_frames = _last_frames(smld, worth, [_frame_count(drift) for drift in intra])[keep]
    for (e, last_frame) in zip(some.emitters, last_frames)
        drift = intra[e.dataset]
        span = unique(round.(Int, range(e.frame, last_frame; length = 20)))
        back = evaluate_drift(drift, e.frame) .- mean(evaluate_drift(drift, frame) for frame in span)
        e.x += back[1]
        e.y += back[2]
        length(back) == 3 && (e.z += back[3])
    end
    return some
end

"""
Sites of `ref` and `sd` as `_shared_sites` gives them, of the localizations worth more than each number of `_SEEN_OVER` but
the first (`_worth`), where they are few enough to be beads. `intra`: the drift within datasets that has been taken off.
"""
function _precise_sites(ref::SMLD, sd::SMLD, n_dims::Int; intra = nothing)
    (worth_ref, worth_sd) = (_worth(ref), _worth(sd))
    cells = _cells(ref, sd, n_dims)
    sites = _Sites[]
    for worth in _SEEN_OVER[2:end]
        (in_ref, in_sd) = (findall(>(worth), worth_ref), findall(>(worth), worth_sd))
        (isempty(in_ref) || isempty(in_sd)) && break
        length(in_ref) * length(in_sd) > _MOST_PAIRS && continue
        !isempty(sites) && length(in_ref) == length(last(sites).ref.emitters) && length(in_sd) == length(last(sites).w) && continue    # the same ones
        (a, b) = (_whole_span(ref, in_ref, worth_ref, intra), _whole_span(sd, in_sd, worth_sd, intra))
        w = _site_weights(b)
        push!(sites, _Sites(a, _coord_tree(a, n_dims), b, w, sum(_site_weights(a)) * sum(w) / cells, 2^n_dims * cells, true))
    end
    return sites
end

"""
    _precise_shift(sites, n_dims; limit = Inf) -> (; shift, chance)

The shift that brings the precise localizations of `_precise_sites` together, and what `_chance` returns for it (`Inf` where
there are none). A histogram would spread the few that match over several bins, so all differences between one of the SMLD
and one of the reference are compared: the shift is the mean of those within `_CC_VERIFY_RADIUS` of the place where most lie.
"""
function _precise_shift(sites::Vector{_Sites}, n_dims::Int; limit::Real = Inf)
    found = (; shift = zeros(n_dims), chance = Inf)
    for s in sites
        differences = [collect(Float64, a .- b) for a in _places(s.sd, n_dims) for b in _places(s.ref, n_dims)]
        filter!(d -> maximum(abs, d) <= limit, differences)
        isempty(differences) && continue
        d = reduce(hcat, differences)
        tree = KDTree(d; leafsize = 10)
        near = _count_within(_PopKDTree(d), _CC_VERIFY_RADIUS, axes(d, 2))
        for _ in 1:5                                        # the five places where most lie: a site seen several times counts once in `_chance`
            i = argmax(near)
            near[i] == 0 && break
            shift = d[:, i]
            for _ in 1:3
                shift = vec(mean(d[:, inrange(tree, shift, _CC_VERIFY_RADIUS)]; dims = 2))
            end
            near[inrange(tree, d[:, i], 2 * _CC_VERIFY_RADIUS)] .= 0
            maximum(abs, shift) <= limit || continue
            (chance, _) = _chance(_Sites[s], shift)
            chance < found.chance && (found = (; shift, chance))
        end
    end
    return found
end

"Coordinates of the localizations, as tuples."
_places(smld::SMLD, n_dims::Int) = n_dims == 2 ? [(e.x, e.y) for e in smld.emitters] : [(e.x, e.y, e.z) for e in smld.emitters]

"""
`sites` and `seed` (`_shared_sites`, `_align_seed`), or, where chance may explain that shift and precise localizations show
another, that one: `k = 0` then says that it is not to be fitted further.
"""
function _or_precise(ref::SMLD, sd::SMLD, n_dims::Int, sites, seed; limit::Real = Inf)
    seed.chance < _SURE && return sites, seed
    precise = _precise_sites(ref, sd, n_dims)
    (shift, chance) = _precise_shift(precise, n_dims; limit)
    chance < min(_DOUBT, 2 * seed.chance) || return sites, seed
    return vcat(sites, precise), (; shift, chance, k = 0, seed.far)
end

# --- FFT method: cross-correlation only ---

function _align_fft!(shifts, smlds, ndims_ref, config)
    N = length(smlds)
    w_ref = _site_weights(smlds[1])
    Threads.@threads for i in 2:N
        sites = _shared_sites(smlds[1], smlds[i], w_ref, ndims_ref)
        (_, seed) = _or_precise(smlds[1], smlds[i], ndims_ref, sites, _align_seed(smlds[1], smlds[i], sites, config.histbinsize))
        shifts[i] = seed.shift
        _warn_doubt(i, seed.shift, seed.chance)
    end
end

# --- Entropy method (shift): CC seed + regularized entropy refine + overlap arbiter ---

function _align_choose(sd, refined, θ_cc, tree, n_dims, cost)
    in_ref = _overlap_inliers(sd, refined, tree, _CC_VERIFY_RADIUS, n_dims)
    in_cc = _overlap_inliers(sd, θ_cc, tree, _CC_VERIFY_RADIUS, n_dims)
    w = _occupancy_weights(sd, _disagreeing(in_ref, in_cc))
    score = f -> _occupancy(w, f)
    # The CC is also the incumbent, so equal entropy costs keep the seed.
    return Float64.(_arbitrate(refined, in_ref, θ_cc, in_cc, θ_cc, in_cc;
                               score, cost, w))
end

"""
Entropy fit of the shift on the sites that show it, from `seed`: among thousands of molecules that each SMLD has of its
own, a few beads would not decide it. The overlap arbiter guards the basin, and departures from the seed are penalized as in
`findinter!`, with λ = 1: 0.5 μm away adds 0.25 to the cost, much beside usual entropy differences (0.1 to 1).
"""
function _refine_on(s::_Sites, seed::Vector{Float64}, maxn::Int)
    n_dims = length(seed)
    q = _shift_sum(_coordinates(s.sd.emitters, n_dims)..., _coordinates(s.ref.emitters, n_dims)..., maxn)
    refined = vec(fit_drift(q, Matrix(seed'), [Pull(1.0, [1.0], seed)]))
    return _align_choose(s.sd, refined, seed, s.tree, n_dims, θ -> _shift_cost(q, θ))
end

# --- Datasets of driftcorrect that share only a few sites seen many times ---

"""
Whether `shift` brings more sites of the dataset `sd` onto the others, `ref`, than chance does, beyond doubt, over all sites:
a quick test on about 2000 localizations of `sd` that ordinary data pass, without counting the sites of `ref`. As expected by
chance counts twice the number beside the shift and 3 more, or the number if each localization of `ref` were a site, if that is less.
"""
function _shown(ref::SMLD, sd::SMLD, tree, shift::Vector{Float64})
    n = length(sd.emitters)
    some = 1:max(1, n ÷ 2000):n
    need = falses(n)
    need[some] .= true
    w = _occupancy_weights(sd, need; sep = 2 * _CC_VERIFY_RADIUS)[some]
    cells = _cells(ref, sd, length(shift))
    s = _Sites(ref, tree, filter_emitters(sd, collect(some)), w, 0.0, 2^length(shift) * cells, false)
    beside = _beside(s, shift)
    expected = max(beside, min(2 * beside + 3, length(ref.emitters) * sum(w) / cells))
    return _log_shifts(s.places, _matched(s, shift), expected) < _SURE
end

"""
    _shift_on_sites(ref, sd, tree, kept, maxn; also = [], intra = nothing) -> shift

The shift of the dataset `sd` onto the others, `ref` (`tree`): `kept`, which the overlap of all localizations chose, unless
chance explains what it brings together and the sites seen many times show a shift beyond doubt. That is so where the
molecules of one dataset do not return in another and a few beads do: more molecules than beads meet by chance under some shift.
Then the shift is found and refined as in `align_smld` (`_align_seed`, `_refine_on`; without the fit where `maxn` is
0), from the cross-correlations and the shifts `also`. Where blinks were joined over frames, a bead is not seen many times but
is precise: then the shift is that of `_precise_shift`, with `intra` the drift within datasets that was taken off. To stay at
one of `also`, the shift the dataset has, less is asked than to move: a place found beyond doubt on one dataset is less sure on
all the others together, whose own bright spots add up. `_warn_apart` asks as much of it as of any other.
"""
function _shift_on_sites(ref::SMLD, sd::SMLD, tree, kept::Vector{Float64}, maxn::Int; also = Vector{Float64}[], intra = nothing)
    _shown(ref, sd, tree, kept) && return kept
    n_dims = length(kept)
    sites = _shared_sites(ref, sd, _site_weights(ref), n_dims)
    (chance, _) = _chance(sites[1:1], kept)
    chance < _SURE && return kept
    seed = _align_seed(ref, sd, sites, 0.05; limit = _CC_MAX_SHIFT, also)
    beyond_doubt = min(_SURE, 2 * chance)
    seed.k > 1 && seed.chance < beyond_doubt && return maxn == 0 ? seed.shift : _refine_on(sites[seed.k], seed.shift, maxn)
    precise = _precise_shift(_precise_sites(ref, sd, n_dims; intra), n_dims; limit = _CC_MAX_SHIFT)
    stays = any(has -> norm(precise.shift .- has) <= _CC_VERIFY_RADIUS, also)
    return precise.chance < (stays ? min(_DOUBT, chance) : beyond_doubt) ? precise.shift : kept
end

"""
Warn where chance explains what the shift of a dataset of the corrected data brings together with the other datasets:
nothing in the data then shows that the shift is right. Datasets that have been `warned` about already are left out. The limit is one shift as good by chance (`_chance` over 0). In simulated
movies in which one molecule in ten returned, right shifts came out between -6 and 0, and wrong ones where nothing returned
at 4 and more; only clusters that lay elsewhere in each dataset came below. Precise localizations (`_precise_sites`) lift the
doubt only beyond doubt, as they have to in `_shift_on_sites`: right shifts came out at -9 and less there, wrong ones at -5 and more.
"""
function _warn_apart(smld::SMLD, warned::Vector{Bool}, intra = nothing)
    n_dims = nDims(smld)
    here = sort!(unique(e.dataset for e in smld.emitters))
    length(here) < 2 && return
    doubt = fill(false, length(here))        # not a BitVector: the threads write its elements
    Threads.@threads for i in eachindex(here)
        warned[here[i]] && continue
        sd = filter_by_dataset(smld, here[i])
        ref = filter_by_dataset(smld, here[here .!= here[i]])
        tree = _coord_tree(ref, n_dims)
        _shown(ref, sd, tree, zeros(n_dims)) && continue
        first(_chance(_shared_sites(ref, sd, _site_weights(ref), n_dims), zeros(n_dims))) > 0 || continue
        doubt[i] = first(_chance(_precise_sites(ref, sd, n_dims; intra), zeros(n_dims))) > _SURE
    end
    any(doubt) || return
    @warn("SMLMDriftCorrection: $(count(doubt)) of $(length(here)) datasets (the first: dataset $(here[findfirst(doubt)])) bring no more of " *
          "their sites within $(round(Int, 1000 * _CC_VERIFY_RADIUS)) nm of the other datasets than chance does: their shifts can be wrong by " *
          "micrometers. Their molecules hardly return in the other datasets, or the stage was somewhere else")
    return
end

"""
Warn about the shift `kept` for `smlds[i]`: that a cross-correlation shift was not applied because a component is over
5 μm, where that one exceeds chance more (`seed.far`); else what `_warn_doubt` finds.
"""
function _warn_kept(i::Int, sites, seed, kept::Vector{Float64})
    (chance, _) = _chance(sites, kept)
    (seed.far === nothing || seed.far[2] >= min(chance, _DOUBT)) && return _warn_doubt(i, kept, chance)
    @warn("SMLMDriftCorrection: align_smld: smlds[$i]: the cross-correlation shift of " *
          "$(round.(seed.far[1], digits=2)) μm has a component over 5 μm, which method=:entropy does not apply. " *
          "It brings more sites onto those of smlds[1] than chance does, and exceeds chance more than the returned shift of " *
          "$(round.(kept, digits=2)) μm. method=:fft applies a shift of any size")
    return
end

function _align_entropy!(shifts, smlds, ndims_ref, config)
    N = length(smlds)
    w_ref = _site_weights(smlds[1])

    Threads.@threads for i in 2:N
        # CC initial guess
        sites = _shared_sites(smlds[1], smlds[i], w_ref, ndims_ref)
        seed = _align_seed(smlds[1], smlds[i], sites, config.histbinsize; limit=_CC_MAX_SHIFT)
        (sites, seed) = _or_precise(smlds[1], smlds[i], ndims_ref, sites, seed; limit=_CC_MAX_SHIFT)
        θ_cc = seed.shift

        # Of an SMLD, all localizations left have uncertainties or none has (`_usable`)
        if !all(s -> _known(first(s.emitters), ndims_ref == 3), (smlds[1], smlds[i]))
            @warn("SMLMDriftCorrection: align_smld: smlds[1] or smlds[$i] has no uncertainty that is finite and above 0, which " *
                  "the entropy needs: the shift of the cross-correlation is returned as it is")
            shifts[i] = θ_cc
            _warn_kept(i, sites, seed, θ_cc)
            continue
        end

        shifts[i] = seed.k == 0 ? θ_cc : _refine_on(sites[seed.k], θ_cc, config.maxn)
        _warn_kept(i, sites, seed, shifts[i])
    end
end
