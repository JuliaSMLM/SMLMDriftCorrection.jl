# Check of a finished correction: each time slice of a dataset against all other localizations.

"Fewest localizations in a time slice of the check (`_slice_check`)."
const _SLICE_MIN_LOCS = 200

"Slice shift (μm) up to which the check does not warn (`_warn_slices`)."
const _SLICE_LIMIT = 0.015

"Distance (μm) along x and y within which the check looks for a slice's partners."
const _SLICE_RANGE = 1.0

"Bin (μm) of the check's histogram of pair differences."
const _SLICE_BIN = 0.010

"Pairs of localizations that are enough for one slice's shift (`_partner_shift`)."
const _SLICE_PAIRS = 1_000_000

"""
    _slice_check(smld; parts=1) -> (; largest, chance, slices)

Compare every time slice of a corrected `smld` with all other localizations, in x and y.
A slice holds at least `_SLICE_MIN_LOCS` localizations of one dataset, consecutive in time;
a dataset, or a chunk of one (`parts` per dataset), gives up to 8 slices, fewer (at least 2)
where that makes over 400 in all. A slice's shift is where the differences between its
localizations and all others pile up (`_partner_shift`): zero after a right correction. It is
the shift of the slice's larger part: one off by a small part of its frames does not show it.

- `largest`: the largest slice shift (μm)
- `chance`: the shift (μm) that arises without any drift: the same dataset is dealt into as
  many groups, each spread evenly over all of its frames, and this is the largest distance
  of a group's shift from the median of its dataset's groups
- `slices`: the slices (`TimeSlice`); one without any partner in range has shift `NaN`

`largest` and `chance` are `NaN` where the data hold too few localizations to judge.
"""
function _slice_check(smld::SMLD; parts::Int = 1)
    none = (largest = NaN, chance = NaN, slices = TimeSlice[])
    emitters = smld.emitters
    N = length(emitters)
    N >= 2 * _SLICE_MIN_LOCS || return none

    of_dataset = [Int[] for _ in 1:smld.n_datasets]
    for (i, e) in enumerate(emitters)
        push!(of_dataset[e.dataset], i)
    end
    datasets = Int[]                 # of each group; the slices first, then the mixed groups
    slices = Vector{Int}[]
    mixed = Vector{Int}[]
    mixed_datasets = Int[]
    most = parts * clamp(400 ÷ (smld.n_datasets * parts), 2, 8)
    for (d, I) in enumerate(of_dataset)
        length(I) >= _SLICE_MIN_LOCS || continue
        sort!(I; by = i -> emitters[i].frame)
        q = clamp(length(I) ÷ _SLICE_MIN_LOCS, 1, most)
        part(r, m) = cld(r * m, length(I))      # which of m equal parts in time holds the r-th
        for k in 1:q
            push!(slices, [I[r] for r in eachindex(I) if part(r, q) == k])
            push!(datasets, d)
        end
        q >= 2 || continue
        for k in 1:q
            push!(mixed, [I[r] for r in eachindex(I) if mod1(part(r, 10q), q) == k])
            push!(mixed_datasets, d)
        end
    end
    isempty(mixed) && return none

    density = 1 ./ _occupancy_weights(smld)     # localizations within _OCC_SEP of each
    partners = _Partners(emitters, density)
    shifts = Vector{NTuple{2, Float64}}(undef, length(slices) + length(mixed))
    for (before, groups) in ((0, slices), (length(slices), mixed))
        group_of = zeros(Int, N)
        for (g, I) in enumerate(groups)
            group_of[I] .= g
        end
        Threads.@threads for g in eachindex(groups)
            shifts[before + g] = _partner_shift(groups[g], g, group_of, emitters, density, partners)
        end
    end

    n = length(slices)
    found = [TimeSlice((datasets[k], emitters[slices[k][1]].frame:emitters[slices[k][end]].frame,
                        length(slices[k]), shifts[k]...)) for k in 1:n]
    chance = 0.0
    for d in unique(mixed_datasets)
        own = filter(s -> !isnan(s[1]), shifts[n .+ findall(==(d), mixed_datasets)])
        length(own) >= 2 || continue
        cx, cy = median(first.(own)), median(last.(own))
        scale = sqrt(length(own) / (length(own) - 1))
        chance = max(chance, scale * maximum(hypot(sx - cx, sy - cy) for (sx, sy) in own))
    end
    chance > 0 || return (; none..., slices = found)
    largest = maximum((hypot(s.x, s.y) for s in found if !isnan(s.x)); init = 0.0)
    return (largest = largest, chance = chance, slices = found)
end

"""
The localizations a slice is compared with, in strips `_SLICE_RANGE` wide along x and sorted
by y within a strip (`starts[k]:starts[k + 1] - 1` holds strip `k`; `x0` is the first strip's
edge; `id` is the index in the data). A site localized many times is thinned to about
`_CC_MAXCOUNT` of its localizations, evenly over the data: it then counts no more than in
the capped cross-correlations between datasets, and dense data cost no more pairs.
"""
struct _Partners
    x::Vector{Float64}
    y::Vector{Float64}
    id::Vector{Int}
    starts::Vector{Int}
    x0::Float64
end

function _Partners(emitters, density::Vector{Float64})
    # The golden ratio's multiples modulo 1 spread any run of indices evenly over [0, 1)
    keep = [i for i in eachindex(emitters) if mod(i * 0.6180339887498949, 1) * density[i] < _CC_MAXCOUNT]
    x0 = Float64(minimum(e.x for e in emitters))
    strip = [floor(Int, (emitters[i].x - x0) / _SLICE_RANGE) + 1 for i in keep]
    order = sortperm([(strip[k], emitters[keep[k]].y) for k in eachindex(keep)])
    counts = zeros(Int, maximum(strip; init = 0) + 1)
    counts[1] = 1
    for k in strip
        counts[k + 1] += 1
    end
    id = keep[order]
    return _Partners([emitters[i].x for i in id], [emitters[i].y for i in id], id, cumsum(counts), x0)
end

"""
    _partner_shift(group, g, group_of, emitters, density, partners) -> (x, y)

Shift (μm) of the localizations `group` from those outside it (`group_of` is not `g`): the
peak of the histogram of position differences up to `_SLICE_RANGE` along x and y, smoothed
by 20 nm. A site localized many times within the group counts as about `_CC_MAXCOUNT`
localizations, as among the `partners`, so neither one bright site nor scattered false
localizations decide the peak. The group's localizations are taken in up to five passes of
about 100, each spread evenly over it, until `_SLICE_PAIRS` pairs are counted: dense data
need no more. `NaN`s without any partner in range.
"""
function _partner_shift(group::Vector{Int}, g::Int, group_of::Vector{Int}, emitters,
                        density::Vector{Float64}, partners::_Partners)
    c = round(Int, _SLICE_RANGE / _SLICE_BIN) + 2       # the bin of a zero difference
    H = zeros(2c - 1, 2c - 1)
    share = length(group) / length(group_of)
    step = cld(length(group), 100)
    pairs = 0
    (; x, y, id, starts, x0) = partners
    for pass in 1:min(step, 5)
        for i in @view group[pass:step:end]
            w = min(1.0, _CC_MAXCOUNT / (density[i] * share))
            xi, yi = Float64(emitters[i].x), Float64(emitters[i].y)
            strip = floor(Int, (xi - x0) / _SLICE_RANGE) + 1
            for k in max(strip - 1, 1):min(strip + 1, length(starts) - 1)
                in_strip = starts[k]:(starts[k + 1] - 1)
                below = searchsortedfirst(view(y, in_strip), yi - _SLICE_RANGE) - 1
                for j in (starts[k] + below):last(in_strip)
                    y[j] > yi + _SLICE_RANGE && break
                    (abs(xi - x[j]) > _SLICE_RANGE || group_of[id[j]] == g) && continue
                    a = round(Int, (xi - x[j]) / _SLICE_BIN) + c
                    b = round(Int, (yi - y[j]) / _SLICE_BIN) + c
                    H[a, b] += w
                    pairs += 1
                end
            end
        end
        pairs >= _SLICE_PAIRS && break
    end
    kernel = [exp(-0.5 * (k * _SLICE_BIN / 0.020)^2) for k in -6:6]
    H = _smooth(_smooth(H, kernel)', kernel)'
    peak, at = findmax(@view H[2:(end - 1), 2:(end - 1)])
    peak > 0 || return (NaN, NaN)
    a, b = at[1] + 1, at[2] + 1
    return (_SLICE_BIN * (a - c + peak_offset_3pt(H[a - 1, b], H[a, b], H[a + 1, b])),
            _SLICE_BIN * (b - c + peak_offset_3pt(H[a, b - 1], H[a, b], H[a, b + 1])))
end

"Columns of `H` convolved with the odd-length `kernel`; beyond the edges `H` counts as zero."
function _smooth(H::AbstractMatrix{Float64}, kernel::Vector{Float64})
    out = zeros(size(H))
    h = length(kernel) ÷ 2
    for j in axes(H, 2), k in -h:h, i in max(1, 1 - k):min(size(H, 1), size(H, 1) - k)
        out[i, j] += kernel[k + h + 1] * H[i + k, j]
    end
    return out
end

"""
    _warn_slices(check)

Warn when the largest slice shift of a finished correction (`_slice_check`) is over
`_SLICE_LIMIT` and over twice what arises by chance: part of the data then lies beside the
rest, although the fit converged.
"""
function _warn_slices(check)
    limit = max(_SLICE_LIMIT, 2 * check.chance)
    check.largest > limit || return nothing       # false also for NaN
    off = [s for s in check.slices if hypot(s.x, s.y) > limit]
    worst = argmax(s -> hypot(s.x, s.y), off)
    nm(v) = round(Int, 1000 * v)
    @warn("SMLMDriftCorrection: after the correction, $(length(off)) of $(length(check.slices)) time slices lie " *
          "more than $(nm(limit)) nm from the rest of the data. The worst is dataset $(worst.dataset), frames $(worst.frames): " *
          "$(nm(check.largest)) nm (by chance: $(nm(check.chance)) nm). The drift is not one the fitted polynomials follow, " *
          "or the stage jumped. Fit one long movie in chunks, or in shorter ones (dataset_mode=:continuous with " *
          "chunk_frames or n_chunks); split the data at a jump. All slices: info.slices")
    return nothing
end
