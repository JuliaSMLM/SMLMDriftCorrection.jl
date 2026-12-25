# Alignment of independent SMLDs (shift or affine transform)

"""
    align_smld(smlds; kwargs...) -> (Vector{<:SMLD}, AlignInfo)
    align_smld(smlds, config::AlignConfig) -> (Vector{<:SMLD}, AlignInfo)

Align a vector of independent SMLD structures to a common reference (the first).
Each SMLD is assumed to be an independent acquisition of the same FOV/structure.
All SMLDs must have the same concrete SMLD type and share the same camera field
(the same x and y edge limits). Cross-correlation requires both for every method.
Cross-correlation histograms are capped at 4 localizations per bin to limit how much
any heavily populated bin counts, so a single bright spot no longer captures the
peak (an aggregate spread over many bins still can); affine tiles use uncapped
Gaussian-rendered images. For `transform=:shift`, the correlation with each occupied bin
counted once is tried too, and its shift is taken where it clearly puts more sites within 30 nm of
the reference. A warning says when fewer than 5 sites lie there, or when the two shifts differ and
neither is clearly better. Between SMLDs with many molecules of their own chance can bring enough
sites together: no warning is not a proof.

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

"Lead in sites (`_overlap_leads` z) by which one alignment shift counts as better than another (`_align_seed`)."
const _SEED_Z = 1.5

"Localizations within `_OCC_SEP` above which a site counts as much seen, as a bead is (`_align_seed`)."
const _MUCH_SEEN = 20

"Sites of an SMLD on the reference below which `align_smld` warns (`_warn_doubt`)."
const _FEW_SITES = 5

"Sites (`_occupancy`) of `sd` within `_CC_VERIFY_RADIUS` of the reference in `tree` after `shift`."
function _sites_on(sd::SMLD, shift::Vector{Float64}, tree, n_dims::Int)
    inside = _overlap_inliers(sd, shift, tree, _CC_VERIFY_RADIUS, n_dims)
    return _occupancy(_occupancy_weights(sd, inside), inside)
end

"""
    _align_seed(ref, sd, tree, n_dims, histbinsize; limit = Inf) -> (; shift, sites, rival, cc)

The shift of `sd` from `ref` that an alignment starts from, and the sites it puts on the reference
(`tree`). It is the capped cross-correlation's (`cc`; zero where that has a component over
`limit`), unless the correlation that counts every occupied bin once finds one more than
`_CC_VERIFY_RADIUS` away that clearly puts more sites there. With about 10 shared sites or fewer, a
bright spot that only one of the two has, filling several bins to the cap, can outweigh them in
`cc`. The capped shift stays where it clearly leads in much-seen sites: a few shared beads are few
sites, and among many molecules of their own chance brings as many together elsewhere.

`rival` is `(shift, sites)` of the shift not taken where neither clearly leads, else `nothing`.
"""
function _align_seed(ref, sd, tree, n_dims::Int, histbinsize; limit::Real = Inf)
    cc, once = (Float64.(findshift(ref, sd; histbinsize, maxcount)) for maxcount in (_CC_MAXCOUNT, 1))
    shift = maximum(abs, cc) <= limit ? cc : zeros(n_dims)
    if maximum(abs, once) > limit || norm(once .- shift) <= _CC_VERIFY_RADIUS
        return (; shift, sites = _sites_on(sd, shift, tree, n_dims), rival = nothing, cc)
    end
    on, on_once = (_overlap_inliers(sd, s, tree, _CC_VERIFY_RADIUS, n_dims) for s in (shift, once))
    w = _occupancy_weights(sd, on .| on_once)
    much_seen = w .* (w .< 1 / _MUCH_SEEN)
    leads(a, b, w) = _overlap_leads(a, b; z = _SEED_Z, w)
    beads = leads(on, on_once, much_seen)
    if leads(on_once, on, w) && !beads
        return (; shift = once, sites = _occupancy(w, on_once), rival = nothing, cc)
    end
    clear = beads || leads(on, on_once, w)
    return (; shift, sites = _occupancy(w, on), rival = clear ? nothing : (once, _occupancy(w, on_once)), cc)
end

"""
Warn where the shift found for `smlds[i]` can be wrong: it puts fewer than `_FEW_SITES` sites on the
reference, or the two correlations disagreed and neither clearly led (`rival`, `_align_seed`).
"""
function _warn_doubt(i::Int, shift::Vector{Float64}, sites::Float64, rival)
    found = "SMLMDriftCorrection: align_smld: smlds[$i]: the shift found, $(round.(shift, digits=3)) μm, puts about " *
            "$(round(sites, digits=1)) of its sites within $(round(Int, 1000 * _CC_VERIFY_RADIUS)) nm of smlds[1]. "
    if sites < _FEW_SITES
        @warn(found * "So few can agree by chance: the shift can be wrong by micrometers")
    elseif rival !== nothing
        @warn(found * "Another, $(round.(rival[1], digits=3)) μm, puts about $(round(rival[2], digits=1)) there: too " *
              "close to tell which is right")
    end
    return
end

# --- FFT method: cross-correlation only ---

function _align_fft!(shifts, smlds, ndims_ref, config)
    N = length(smlds)
    tree_ref = _coord_tree(smlds[1], ndims_ref)
    Threads.@threads for i in 2:N
        seed = _align_seed(smlds[1], smlds[i], tree_ref, ndims_ref, config.histbinsize)
        shifts[i] = seed.shift
        _warn_doubt(i, seed.shift, seed.sites, seed.rival)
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
Warn about the shift `kept` for `smlds[i]`: that the capped cross-correlation's (`seed.cc`) was not
applied because a component is over 5 μm, where that one puts more sites on the reference; else
what `_warn_doubt` finds.
"""
function _warn_kept(i::Int, sd::SMLD, seed, kept::Vector{Float64}, tree, n_dims::Int)
    sites = _sites_on(sd, kept, tree, n_dims)
    dropped = _cc_too_far(seed.cc) ? _sites_on(sd, seed.cc, tree, n_dims) : 0.0
    _occ_gt(dropped, sites) || return _warn_doubt(i, kept, sites, seed.rival)
    @warn("SMLMDriftCorrection: align_smld: smlds[$i]: the cross-correlation shift of " *
          "$(round.(seed.cc, digits=2)) μm has a component over 5 μm, which method=:entropy does not apply. " *
          "It puts about $(round(dropped, digits=1)) of its sites within $(round(Int, 1000 * _CC_VERIFY_RADIUS)) nm of " *
          "smlds[1]; the returned shift of $(round.(kept, digits=2)) μm puts about $(round(sites, digits=1)) there. " *
          "method=:fft applies a shift of any size")
    return
end

function _align_entropy!(shifts, smlds, ndims_ref, config)
    N = length(smlds)

    # Extract reference coords once (shared across threads, read-only)
    ref_emitters = smlds[1].emitters
    x_ref = Float64[e.x for e in ref_emitters]
    y_ref = Float64[e.y for e in ref_emitters]
    σ_x_ref = Float64[e.σ_x for e in ref_emitters]
    σ_y_ref = Float64[e.σ_y for e in ref_emitters]
    if ndims_ref == 3
        z_ref = Float64[e.z for e in ref_emitters]
        σ_z_ref = Float64[e.σ_z for e in ref_emitters]
    end
    N_ref = length(ref_emitters)
    tree_ref = _coord_tree(smlds[1], ndims_ref)

    Threads.@threads for i in 2:N
        # Extract target coords
        emitters_i = smlds[i].emitters
        x_i = Float64[e.x for e in emitters_i]
        y_i = Float64[e.y for e in emitters_i]
        σ_x_i = Float64[e.σ_x for e in emitters_i]
        σ_y_i = Float64[e.σ_y for e in emitters_i]
        N_i = length(emitters_i)

        if ndims_ref == 3
            z_i = Float64[e.z for e in emitters_i]
            σ_z_i = Float64[e.σ_z for e in emitters_i]
        end

        # CC initial guess
        seed = _align_seed(smlds[1], smlds[i], tree_ref, ndims_ref, config.histbinsize; limit=_CC_MAX_SHIFT)
        θ_cc = seed.shift

        # Of an SMLD, all localizations left have uncertainties or none has (`_usable`)
        if !all(s -> _known(first(s.emitters), ndims_ref == 3), (smlds[1], smlds[i]))
            @warn("SMLMDriftCorrection: align_smld: smlds[1] or smlds[$i] has no uncertainty that is finite and above 0, which " *
                  "the entropy needs: the shift of the cross-correlation is returned as it is")
            shifts[i] = θ_cc
            _warn_kept(i, smlds[i], seed, θ_cc, tree_ref, ndims_ref)
            continue
        end

        # Build entropy cost function (same pattern as findinter!)
        inter = InterShift(ndims_ref)
        x_work = similar(x_i)
        y_work = similar(y_i)
        k = min(config.maxn, N_i + N_ref - 1)
        rebuild_threshold = 0.1  # 100nm

        if ndims_ref == 2
            data_combined = Matrix{Float64}(undef, 2, N_i + N_ref)
            state = InterNeighborState(N_i, k, rebuild_threshold)
            entropy_cost = θ -> costfun_entropy_inter_2D_merged(θ,
                x_i, y_i, σ_x_i, σ_y_i,
                x_ref, y_ref, σ_x_ref, σ_y_ref,
                config.maxn, inter;
                x_work=x_work, y_work=y_work,
                data_combined=data_combined, state=state)
        else  # 3D
            z_work = similar(z_i)
            data_combined = Matrix{Float64}(undef, 3, N_i + N_ref)
            state = InterNeighborState3D(N_i, k, rebuild_threshold)
            entropy_cost = θ -> costfun_entropy_inter_3D_merged(θ,
                x_i, y_i, z_i, σ_x_i, σ_y_i, σ_z_i,
                x_ref, y_ref, z_ref, σ_x_ref, σ_y_ref, σ_z_ref,
                config.maxn, inter;
                x_work=x_work, y_work=y_work, z_work=z_work,
                data_combined=data_combined, state=state)
        end

        # Regularize toward CC result: cost = entropy + λ*||θ - θ_cc||²
        # Penalize departures from the CC seed; the overlap arbiter guards the basin.
        # Same pattern as findinter! regularization.
        # λ chosen so that a 0.5 μm deviation from CC adds ~0.25 to cost,
        # which is significant relative to typical entropy differences (~0.1-1.0).
        λ = 1.0
        myfun = θ -> entropy_cost(θ) + λ * sum((θ .- θ_cc).^2)

        opt = Optim.Options(iterations=10000, g_abstol=1e-8, show_trace=false)
        # Deterministic objective for BFGS: freeze state during optimize, drive
        # KDTree rebuilds from an outer loop (mirrors findinter!).
        state.allow_rebuild = true
        entropy_cost(θ_cc)
        state.allow_rebuild = false

        θ0 = copy(θ_cc)
        local res
        for _ in 1:3
            res = optimize(myfun, θ0, BFGS(), opt)
            θ0 = Float64.(res.minimizer)
            Δ2 = 0.0
            for dim in 1:ndims_ref
                Δ2 += (θ0[dim] - state.last_shift[dim])^2
            end
            sqrt(Δ2) < state.rebuild_threshold && break
            state.allow_rebuild = true
            entropy_cost(θ0)
            state.allow_rebuild = false
        end
        cost = θ -> begin
            state.needs_initial_build = true
            entropy_cost(θ)
        end
        shifts[i] = _align_choose(smlds[i], Float64.(res.minimizer), θ_cc,
                                  tree_ref, ndims_ref, cost)
        _warn_kept(i, smlds[i], seed, shifts[i], tree_ref, ndims_ref)
    end
end
