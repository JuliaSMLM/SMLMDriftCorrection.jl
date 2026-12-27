# Check of a finished correction: each time slice of a dataset against all other localizations.

"Fewest localizations in a time slice of the check (`_slice_check`)."
const _SLICE_MIN_LOCS = 200

"Slice shift (μm) up to which the check does not warn (`_warn_slices`)."
const _SLICE_LIMIT = 0.015

"Distance (μm) along x and y within which the check looks for a slice's partners."
const _SLICE_RANGE = 1.0

"Bin (μm) of the check's histogram of pair differences."
const _SLICE_BIN = 0.010

"Its multiples modulo 1 spread any run of consecutive integers evenly over [0, 1)."
const _GOLDEN = (sqrt(5) - 1) / 2

"Height of a slice's peak above its background, in units of the noise, below which it does not count (`_clear_peak`)."
const _SLICE_PEAK = 6.0

"Distance (μm) from which a peak is separate from one at zero, both smoothed by 20 nm (`_clear_peak`)."
const _SLICE_APART = 0.050

"How far, in units of the noise, a peak over `_SLICE_APART` from zero must rise above the value at zero shift (`_clear_peak`)."
const _SLICE_LEAD = 5.0

"Fewest groups that give the chance level of the check (`_typical_largest`)."
const _CHANCE_GROUPS = 20

"Pairs of localizations that are enough for one slice's shift (`_partner_shift`)."
const _SLICE_PAIRS = 1_000_000

"""
    _slice_check(smld, parts) -> (; largest, chance, slices)

Compare every time slice of a corrected `smld` with all other localizations, in x and y.
`parts[i]` numbers the piece whose drift was fitted by itself (a dataset, or a chunk of one)
that holds localization `i`. A piece gives up to 8 slices, fewer (at least 2) where that makes
over 400 in all, each of at least `_SLICE_MIN_LOCS` localizations consecutive in time; a piece
with fewer localizations gives none (`_warn_unchecked`). A slice's shift is where the differences
between its localizations and all others pile up (`_partner_shift`): zero after a right
correction. It is the shift of the slice's larger part: one off by a small part of its frames
does not show it.

- `largest`: the largest slice shift (μm)
- `chance`: the shift (μm) that arises without any drift, as the largest of as many slices:
  from the distances from their median of the shifts of as many groups (at least
  `_CHANCE_GROUPS`, `_typical_largest`), each as large as the smallest slice and spread evenly
  over all the data. The shift found for each slice is taken off its localizations
  first, and they are compared, as the slice was, with those outside it: otherwise drift
  that is left in many datasets would smear the groups, and chance would come out as large
  as the error. Of two such distances, against the other localizations as they are and with
  the shifts of their slices taken off too, the smaller counts: drift left in the others
  blurs the one, errors of the shifts the other
- `slices`: the slices (`TimeSlice`); one that finds too few partners in range to tell has shift `NaN`

`largest` and `chance` are `NaN` where the data hold too few localizations for two slices, or
where fewer than half of the slices find partners: hardly any molecule is then seen again.
`chance` alone is `NaN` where the slices find partners and the groups do not.
"""
function _slice_check(smld::SMLD, parts::Vector{Int})
    emitters = smld.emitters
    pieces = [Int[] for _ in 1:maximum(parts; init = 0)]
    for (i, p) in enumerate(parts)
        push!(pieces[p], i)
    end
    most = clamp(400 ÷ max(1, length(pieces)), 2, 8)
    slices = Vector{Int}[]
    for I in pieces
        sort!(I; by = i -> emitters[i].frame)
        q = min(length(I) ÷ _SLICE_MIN_LOCS, most)
        for k in 1:q
            push!(slices, I[(1 + (k - 1) * length(I) ÷ q):(k * length(I) ÷ q)])
        end
    end
    m = length(slices)
    m >= 2 || return (largest = NaN, chance = NaN, slices = TimeSlice[])

    # The groups for the chance level: runs of localizations, so a blink stays in one group. Their number is a prime that does
    # not divide that of the pieces: ten runs would all fall at the same phase of 10 or 20 datasets, and drift that is the
    # same in every dataset, as where the stage settles at each start, would move the whole group and count as chance
    in_time = reduce(vcat, pieces)
    n_runs = first(r for r in (13, 11, 17) if length(pieces) % r != 0)      # 13 * 11 * 17 pieces would be too many for slices
    run = minimum(length, slices) ÷ n_runs
    start(g, t) = floor(Int, (t + mod(g * _GOLDEN, 1)) / n_runs * (length(in_time) - run))
    even(g) = reduce(vcat, [in_time[start(g, t) .+ (1:run)] for t in 0:(n_runs - 1)])

    density = 1 ./ _occupancy_weights(smld)     # localizations within _OCC_SEP of each
    x, y = [Float64(e.x) for e in emitters], [Float64(e.y) for e in emitters]
    partners = _Partners(x, y, density)
    slice_of = zeros(Int, length(emitters))
    for (k, I) in enumerate(slices)
        slice_of[I] .= k
    end
    shifts = _partner_shifts(slices, x, y, slice_of, density, partners)
    for (I, s) in zip(slices, shifts)
        isnan(s[1]) && continue
        x[I] .-= s[1]
        y[I] .-= s[2]
    end
    groups = [even(g) for g in 1:max(m, _CHANCE_GROUPS)]
    by_chance = [_typical_largest(_partner_shifts(groups, x, y, slice_of, density, others), m)
                 for others in (partners, _Partners(x, y, density))]

    found = [TimeSlice((emitters[I[1]].dataset, emitters[I[1]].frame:emitters[I[end]].frame, length(I), s...))
             for (I, s) in zip(slices, shifts)]
    judged = count(s -> !isnan(s.x), found)
    2 * judged >= m || return (largest = NaN, chance = NaN, slices = found)
    largest = maximum(hypot(s.x, s.y) for s in found if !isnan(s.x))
    known = filter(!isnan, by_chance)
    return (largest = largest, chance = isempty(known) ? NaN : minimum(known), slices = found)
end

"""
The largest distance from their median that `m` of the `shifts` typically have (the median over all choices of `m`; the
largest of all where there are no more than `m`), `NaN`s left out; `NaN` where fewer than two are left. With two or three
slices the largest shift of as many groups would be a matter of luck.
"""
function _typical_largest(shifts::Vector{NTuple{2, Float64}}, m::Int)
    seen = filter(s -> !isnan(s[1]), shifts)
    length(seen) >= 2 || return NaN
    cx, cy = median(first.(seen)), median(last.(seen))
    far = sort!([hypot(sx - cx, sy - cy) for (sx, sy) in seen])
    return far[ceil(Int, length(far) * 0.5^(1 / m))]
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

function _Partners(xs::Vector{Float64}, ys::Vector{Float64}, density::Vector{Float64})
    keep = [i for i in eachindex(xs) if mod(i * _GOLDEN, 1) * density[i] < _CC_MAXCOUNT]
    x0 = minimum(xs)
    strip = [floor(Int, (xs[i] - x0) / _SLICE_RANGE) + 1 for i in keep]
    order = sortperm([(strip[k], ys[keep[k]]) for k in eachindex(keep)])
    counts = zeros(Int, maximum(strip; init = 0) + 1)
    counts[1] = 1
    for k in strip
        counts[k + 1] += 1
    end
    id = keep[order]
    return _Partners(xs[id], ys[id], id, cumsum(counts), x0)
end

"The shift of each of `groups` (`_partner_shift`)."
function _partner_shifts(groups::Vector{Vector{Int}}, x, y, slice_of, density, partners::_Partners)
    shifts = Vector{NTuple{2, Float64}}(undef, length(groups))
    Threads.@threads for g in eachindex(groups)
        shifts[g] = _partner_shift(groups[g], x, y, slice_of, density, partners)
    end
    return shifts
end

"""
    _partner_shift(group, xs, ys, slice_of, density, partners) -> (x, y)

Shift (μm) of the localizations `group`, at `xs` and `ys`, from all others, each compared with those outside its own slice (`slice_of`): the peak of the histogram of
position differences up to `_SLICE_RANGE` along x and y, smoothed by 20 nm. A site localized many times within the group counts as about `_CC_MAXCOUNT`
localizations, as among the `partners`, so neither one bright site nor scattered false
localizations decide the peak. The group's localizations are taken in up to five passes of
about 100, each spread evenly over it, until `_SLICE_PAIRS` pairs are counted: dense data
need no more. `NaN`s where no peak stands out (`_clear_peak`): too few molecules of the group are
seen again in the others to tell, or only farther off.
"""
function _partner_shift(group::Vector{Int}, xs::Vector{Float64}, ys::Vector{Float64}, slice_of::Vector{Int}, density::Vector{Float64}, partners::_Partners)
    in_group = falses(length(xs))
    in_group[group] .= true
    c = round(Int, _SLICE_RANGE / _SLICE_BIN) + 2       # the bin of a zero difference
    H = zeros(2c - 1, 2c - 1)
    share = length(group) / length(xs)
    step = cld(length(group), 100)
    pairs = 0
    (; x, y, id, starts, x0) = partners
    for pass in 1:min(step, 5)
        for i in @view group[pass:step:end]
            w = min(1.0, _CC_MAXCOUNT / (density[i] * share))
            xi, yi = xs[i], ys[i]
            strip = floor(Int, (xi - x0) / _SLICE_RANGE) + 1
            for k in max(strip - 1, 1):min(strip + 1, length(starts) - 1)
                in_strip = starts[k]:(starts[k + 1] - 1)
                below = searchsortedfirst(view(y, in_strip), yi - _SLICE_RANGE) - 1
                for j in (starts[k] + below):last(in_strip)
                    y[j] > yi + _SLICE_RANGE && break
                    (abs(xi - x[j]) > _SLICE_RANGE || in_group[id[j]] || slice_of[id[j]] == slice_of[i]) && continue
                    a = round(Int, (xi - x[j]) / _SLICE_BIN) + c
                    b = round(Int, (yi - y[j]) / _SLICE_BIN) + c
                    H[a, b] += w
                    pairs += 1
                end
            end
        end
        pairs >= _SLICE_PAIRS && break
    end
    return _clear_peak(_blur(H, 2), c)
end

"""
    _clear_peak(H, c) -> (x, y)

Position (μm, from bin `c`, `c`) of the highest point of the histogram `H`, or `NaN`s where it
does not stand out: less than `_SLICE_PEAK` times the noise above `H` blurred by 100 nm. The
blurred `H` is the smooth background of a dense sample, whose own outline the differences
follow; the noise is the spread of what is left farther than 100 nm from the peak.

`NaN`s too where the peak lies over `_SLICE_APART` off and less than `_SLICE_LEAD` times the noise
above `H` at zero shift: no shift then explains the data about as well. Where molecules seldom
return, a few pairs of neighbors make such a peak after a right correction.
"""
function _clear_peak(H::Matrix{Float64}, c::Int)
    peak, at = findmax(@view H[2:(end - 1), 2:(end - 1)])
    peak > 0 || return (NaN, NaN)
    a, b = at[1] + 1, at[2] + 1
    rest = H .- _blur(H, 10)
    far = [rest[i, j] for j in axes(H, 2) for i in axes(H, 1) if hypot(i - a, j - b) > 10]
    noise = max(1.4826 * median(abs.(far)), std(far) / 3)       # few large bins raise only the second
    rest[a, b] >= _SLICE_PEAK * noise || return (NaN, NaN)
    shift = (_SLICE_BIN * (a - c + peak_offset_3pt(H[a - 1, b], H[a, b], H[a + 1, b])),
             _SLICE_BIN * (b - c + peak_offset_3pt(H[a, b - 1], H[a, b], H[a, b + 1])))
    hypot(shift...) <= _SLICE_APART || H[a, b] - H[c, c] >= _SLICE_LEAD * noise || return (NaN, NaN)
    return shift
end

"`H` averaged with Gaussian weights of standard deviation `sd` bins; the weights within `H` sum to 1."
function _blur(H::Matrix{Float64}, sd::Int)
    kernel = [exp(-0.5 * (k / sd)^2) for k in (-3 * sd):(3 * sd)]
    inside = vec(_smooth(ones(size(H, 1), 1), kernel))
    return permutedims(_smooth(permutedims(_smooth(H, kernel)), kernel)) ./ (inside .* inside')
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
    _warn_slices(check, quality)

Warn when the largest slice shift of a finished correction (`_slice_check`) is over
`_SLICE_LIMIT` and over twice what arises by chance (where that is known): part of the data then
lies beside the rest, although the fit converged.
"""
function _warn_slices(check, quality::Symbol)
    known = !isnan(check.chance)
    limit = known ? max(_SLICE_LIMIT, 2 * check.chance) : _SLICE_LIMIT
    check.largest > limit || return nothing       # false also for NaN
    off = [s for s in check.slices if hypot(s.x, s.y) > limit]
    worst = argmax(s -> hypot(s.x, s.y), off)
    nm(v) = round(Int, 1000 * v)
    why = quality == :fft ?
        "quality=:fft corrects no drift within a dataset; use :singlepass, :iterative or :joint for that" :
        "The drift is not one the fitted polynomials follow, or the stage jumped. Fit one long movie in " *
        "chunks, or in shorter ones (dataset_mode=:continuous with chunk_frames or n_chunks); split the data at a jump. " *
        "In a sample of clusters whose molecules seldom return, a shift of this size can also be chance"
    @warn("SMLMDriftCorrection: after the correction, $(length(off)) of $(length(check.slices)) time slices lie " *
          "more than $(nm(limit)) nm from the rest of the data. The worst is dataset $(worst.dataset), frames $(worst.frames): " *
          "$(nm(check.largest)) nm ($(known ? "by chance: $(nm(check.chance)) nm" : "too few molecules return to tell what arises by chance")). " *
          "$why. All slices: info.slices")
    return nothing
end

"""
    _warn_unchecked(counts, check)

Warn about what the check (`_slice_check`) cannot judge: pieces fitted by themselves (datasets,
or chunks; `counts` localizations each) with fewer than `_SLICE_MIN_LOCS`, on which a fit can
end micrometers off with `converged = true`, slices that find too few partners among the
other localizations, and data in which the farthest slice is over twice `_SLICE_LIMIT` off, but not
clearly farther than chance alone would put it. Pieces without localizations are not counted.
"""
function _warn_unchecked(counts::Vector{Int}, check)
    counts = filter(>(0), counts)
    isempty(counts) && return nothing
    few = count(<(_SLICE_MIN_LOCS), counts)
    if few > 0 || isempty(check.slices)
        @warn("SMLMDriftCorrection: too few localizations to check the correction: $few of $(length(counts)) datasets or " *
              "chunks hold fewer than $_SLICE_MIN_LOCS (the fewest $(minimum(counts)), in all $(sum(counts))). A drift fitted to so few " *
              "can be wrong by micrometers without another sign. Use fewer chunks (at least about 500 " *
              "localizations each) or a lower degree, and compare the result with the uncorrected data")
    end
    alone = count(s -> isnan(s.x), check.slices)
    if alone > 0
        first_alone = check.slices[findfirst(s -> isnan(s.x), check.slices)]
        @warn("SMLMDriftCorrection: $alone of $(length(check.slices)) time slices cannot be checked (the first: dataset " *
              "$(first_alone.dataset), frames $(first_alone.frames)): too few of their molecules are seen again within " *
              "$(round(Int, _SLICE_RANGE)) μm to tell whether they lie beside the rest. The correction can be right or wrong; the data " *
              "do not say. Or these slices lie farther off")
    end
    if 2 * _SLICE_LIMIT < check.largest <= 2 * check.chance
        @warn("SMLMDriftCorrection: the check of the correction cannot tell whether it is right: by chance alone, parts of these data come " *
              "out up to $(round(Int, 1000 * check.chance)) nm beside the rest, and no time slice lies clearly farther off (the farthest " *
              "$(round(Int, 1000 * check.largest)) nm). Too few molecules are seen again, or a dataset or chunk lies somewhere else")
    end
    return nothing
end
