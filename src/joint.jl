# One fit of the drift within all datasets and of the shifts between them (`quality = :joint`).
#
# What is maximized: over all localizations i, the sum of log(1 + sum over the others j of the overlap of i and j), less a pull
# on the drift within datasets. The 1 is what a localization without a partner has: such a one pulls at nothing.
# Two datasets that share no molecules are still tied through those that share some with both.

"""
Least size (μm) of the pull on the coefficients `c` of the drift within datasets, `log(1 + (c / size)^2)` each: the logarithm of a Cauchy
distribution. Drift that the data show is hardly held back, the noise of a dataset with few localizations is. See `_pull`.
"""
const _PULL = 0.003

"""
How closely (μm) the polynomials follow the drift, added to the uncertainty of every localization. Without it the fit of sparse data
climbs chance peaks: molecules left out of the fit then came together less well. It averages out over the frames of a joined bead, and is
none for one that lasts as long as its dataset, of which the shift takes the mean.
"""
const _MISFIT = 0.005

"""
Size (μm) of the pull between the end of the drift of a chunk and the start of that of the next, in one movie cut into chunks, of the same form as
that on the coefficients. The stage does not jump between them, but the polynomials follow it least well at their ends.
"""
const _GAP = 0.010

"No localization is taken as better known than this (μm)."
const _BEST_KNOWN = 0.001

"Most partners of a localization: of more, some are taken and each stands for several."
const _MOST_PARTNERS = 250

"The same where only the way has to be found."
const _FEW_PARTNERS = 40

"One stage of a climb: the width (μm) added to every distance, most steps, most partners of a localization, and the size of a step (μm) at which it ends."
const _Stage = @NamedTuple{wide::Float64, steps::Int, partners::Int, stop::Float64}

"From the shifts of the cross-correlations."
const _FIND = [_Stage((wide, 6, _FEW_PARTNERS, 5e-4)) for wide in (0.1, 0.05, 0.025, 0.012)]
const _NEAR = [_Stage((0.012, 6, _FEW_PARTNERS, 5e-4)), _Stage((0.0, 30, _FEW_PARTNERS, 5e-5))]
const _LAST = [_Stage((0.0, 200, _MOST_PARTNERS, 3e-6))]

"The localizations as the joint fit takes them: `D` dimensions, positions and variances in μm and μm²."
struct _Blinks{D}
    at::Vector{NTuple{D,Float64}}           # as measured
    variance::Vector{NTuple{D,Float64}}
    dataset::Vector{Int}
    basis::Matrix{Float64}                  # 1 and the polynomials P_1 ... at the frame of each, or their mean over the frames of a joined bead
    usual::NTuple{D,Float64}                # variance of the distance between two usual localizations of one molecule
    ends::Array{Float64,3}                  # 1 and the polynomials at the first and the last frame (coefficient, end, dataset), empty where no dataset goes on from another
    tied::Vector{Int}                       # the datasets from which the next one goes on
end

function _Blinks(smld::SMLD, model::LegendrePolynomial, tied::Vector{Int} = Int[])
    return nDims(smld) == 3 ?
        _Blinks([(Float64(e.x), Float64(e.y), Float64(e.z)) for e in smld.emitters], [abs2.(Float64.((e.σ_x, e.σ_y, e.σ_z))) for e in smld.emitters], smld, model, tied) :
        _Blinks([(Float64(e.x), Float64(e.y)) for e in smld.emitters], [abs2.(Float64.((e.σ_x, e.σ_y))) for e in smld.emitters], smld, model, tied)
end

function _Blinks(at::Vector{NTuple{D,Float64}}, variance::Vector{NTuple{D,Float64}}, smld::SMLD, model::LegendrePolynomial, tied::Vector{Int}) where {D}
    last_frames = _last_frames(smld, _worth(smld), [_frame_count(intra) for intra in model.intra]; begun = 0.05)
    variance = map(variance, smld.emitters, last_frames) do v, e, last_frame
        part = (last_frame - e.frame + 1) / _frame_count(model.intra[e.dataset])
        v .+ _BEST_KNOWN^2 .+ _MISFIT^2 * (1 - part) / (1 + 10 * part)
    end
    degree = model.intra[1].dm[1].degree
    # sums of the polynomials up to every frame, for each length that the datasets have
    sums = Dict(p.n_frames => cumsum([zeros(degree + 1) [ones(1, p.n_frames); _legendre_basis(p, 1:p.n_frames)]]; dims = 2)
                for p in (intra.dm[1] for intra in model.intra))
    basis = Matrix{Float64}(undef, degree + 1, length(at))
    for (i, e) in enumerate(smld.emitters)
        S = sums[_frame_count(model.intra[e.dataset])]
        basis[:, i] = (S[:, last_frames[i] + 1] .- S[:, e.frame]) ./ (last_frames[i] - e.frame + 1)
    end
    usual = ntuple(a -> 2 * median(v[a] for v in variance), D)
    ends = !isempty(tied) ? stack([[ones(1, 2); _legendre_basis(intra.dm[1], (1, _frame_count(intra)))] for intra in model.intra]) : zeros(0, 0, 0)
    return _Blinks{D}(at, variance, [e.dataset for e in smld.emitters], basis, usual, ends, tied)
end

"""
Sizes (μm, one for each axis) of the pull on the coefficients of the drift `within` datasets and of that on the shifts that take the datasets
`apart` from where they were measured. The least-squares step and the value take both from here; `Inf` is none.
"""
struct _Pull{D}
    within::NTuple{D,Float64}
    apart::NTuple{D,Float64}
end

"The size of the pull on coefficient `m` of dataset `d`. A chunk that goes on from another is held by that, not by where it was measured."
_size(b::_Blinks, pull::_Pull, m::Int, d::Int, a::Int) = m > 1 ? pull.within[a] : d - 1 in b.tied ? Inf : pull.apart[a]

"`f` of each of `items`, each in a task of its own: they take unequal time."
_in_tasks(f, items) = fetch.([Threads.@spawn f(item) for item in items])

"Positions without the drift of the coefficients `θ` (shift and polynomials × datasets × axes)."
function _placed(b::_Blinks{D}, θ::Array{Float64,3}) where {D}
    at = similar(b.at)
    Threads.@threads for i in eachindex(at)
        d = b.dataset[i]
        at[i] = ntuple(a -> b.at[i][a] - sum(b.basis[m, i] * θ[m, d, a] for m in axes(θ, 1)), Val(D))
    end
    return at
end

"The localizations near each localization, in parts that threads take in turn: the answer does not depend on how many there are."
struct _Near
    parts::Vector{UnitRange{Int}}
    first::Vector{Vector{Int}}              # in a part: where the partners of each localization begin
    partner::Vector{Vector{Int32}}
    stands::Vector{Float64}                 # how many localizations each stands for as a partner
end

"""
The localizations within three standard deviations of a usual distance, `wide` added, of each one. Where a localization has
more than `most`, only some of those at that place are taken as partners, spread evenly over the data and always the same,
and each stands for several.
"""
function _near(b::_Blinks{D}, at::Vector{NTuple{D,Float64}}, wide::Float64, most::Int, n_parts::Int) where {D}
    reach = 3 .* sqrt.(b.usual .+ wide^2)
    cell(p) = ntuple(a -> floor(Int32, p[a] / reach[a]), Val(D))
    beside = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    cells = Dict{NTuple{D,Int32},Vector{Int32}}()
    for i in eachindex(at)
        push!(get!(() -> Int32[], cells, cell(at[i])), i)
    end
    ball = (D == 2 ? π : 4π / 3) / 3^D                      # part of the neighboring cells that is in reach
    here(p) = sum(length(get(cells, cell(p) .+ Tuple(by), ())) for by in beside)
    expected = zeros(length(at))
    Threads.@threads for i in eachindex(at)
        expected[i] = ball * here(at[i])
    end
    stands = max.(1.0, expected ./ most)
    taken = Dict(key => filter(j -> mod(j * _GOLDEN, 1) * stands[j] < 1, list) for (key, list) in cells)
    parts = collect(Iterators.partition(eachindex(at), cld(length(at), n_parts)))
    found = _in_tasks(parts) do part
        (starts, list) = (sizehint!(Int[], length(part) + 1), sizehint!(Int32[], ceil(Int, 1.2 * sum(i -> min(expected[i], most), part))))
        for i in part
            push!(starts, length(list) + 1)
            for by in beside, j in get(taken, cell(at[i]) .+ Tuple(by), ())
                j != i && sum(abs2, (at[i] .- at[j]) ./ reach) < 1 && push!(list, j)
            end
        end
        push!(starts, length(list) + 1), list
    end
    return _Near(parts, first.(found), last.(found), stands)
end

"""
Adds up part `q` of what is maximized, and into `g` its gradient (as `θ`) and into `A` the matrix of the least-squares step
(coefficient, dataset, coefficient, dataset, axis), if that is not empty.

The overlap of two localizations is the normal distribution of their distance, 1 at its top for a usual pair and higher for a more
precise one: that two well-known places meet by chance is less likely. A bead whose frames were joined counts so for more than a molecule.
"""
function _add_part!(A::Array{Float64,5}, g::Array{Float64,3}, q::Int, near::_Near, b::_Blinks{D}, at::Vector{NTuple{D,Float64}}, wide::Float64) where {D}
    (K, value, overlaps, basis) = (size(g, 1), 0.0, Float64[], b.basis)
    top = prod(b.usual .+ wide^2)
    @inbounds for (n, i) in enumerate(near.parts[q])
        partners = near.first[q][n]:near.first[q][n+1]-1
        length(overlaps) < length(partners) && resize!(overlaps, length(partners))
        total = 1.0
        for (h, r) in enumerate(partners)
            j = near.partner[q][r]
            v = b.variance[i] .+ b.variance[j] .+ wide^2
            overlaps[h] = near.stands[j] * sqrt(top / prod(v)) * exp(-sum(abs2.(at[i] .- at[j]) ./ v) / 2)
            total += overlaps[h]
        end
        value += log(total)
        k = b.dataset[i]
        for (h, r) in enumerate(partners)
            j = near.partner[q][r]
            share = overlaps[h] / total
            share > 1e-6 || continue
            l = b.dataset[j]
            weight = share ./ (b.variance[i] .+ b.variance[j] .+ wide^2)
            apart = at[i] .- at[j]
            for a in 1:D, m in 1:K
                (u, v) = (weight[a] * basis[m, i], weight[a] * basis[m, j])
                g[m, k, a] += u * apart[a]
                g[m, l, a] -= v * apart[a]
                isempty(A) && continue
                for o in 1:K
                    A[o, k, m, k, a] += u * basis[o, i]
                    A[o, l, m, k, a] -= u * basis[o, j]
                    A[o, k, m, l, a] -= v * basis[o, i]
                    A[o, l, m, l, a] += v * basis[o, j]
                end
            end
        end
    end
    return value
end

"""
    _look(b, near, θ, wide, pull, full) -> (value, gradient, solvers)

What is maximized at `θ`, its gradient, and where `full` the factored matrices of the least-squares step: with the share of
every partner in the sum of its localization held, the best `θ` is that of a weighted linear least-squares problem over all
datasets. Its step never lowers the value.
"""
function _look(b::_Blinks{D}, near::_Near, θ::Array{Float64,3}, wide::Float64, pull::_Pull{D}, full::Bool) where {D}
    (K, N) = size(θ)
    at = _placed(b, θ)
    gradients = [zeros(K, N, D) for _ in near.parts]
    matrices = [full ? zeros(K, N, K, N, D) : zeros(0, 0, 0, 0, 0) for _ in near.parts]
    values = _in_tasks(q -> _add_part!(matrices[q], gradients[q], q, near, b, at, wide), eachindex(near.parts))
    held = [2 / (_size(b, pull, m, d, a)^2 + θ[m, d, a]^2) for m in 1:K, d in 1:N, a in 1:D]
    value = sum(values) - sum(log1p(abs2(θ[m, d, a] / _size(b, pull, m, d, a))) for m in 1:K, d in 1:N, a in 1:D)
    gradient = sum(gradients) .- held .* θ
    for d in b.tied, a in 1:D                               # from chunk to chunk
        (last_of, first_of) = (b.ends[:, 2, d], b.ends[:, 1, d+1])
        gap = dot(last_of, view(θ, :, d, a)) - dot(first_of, view(θ, :, d + 1, a))
        value -= log1p(abs2(gap / _GAP))
        weight = 2 / (_GAP^2 + gap^2)
        gradient[:, d, a] .-= weight * gap .* last_of
        gradient[:, d+1, a] .+= weight * gap .* first_of
        full || continue
        A = matrices[1]
        A[:, d, :, d, a] .+= weight .* last_of .* last_of'
        A[:, d+1, :, d+1, a] .+= weight .* first_of .* first_of'
        A[:, d+1, :, d, a] .-= weight .* first_of .* last_of'
        A[:, d, :, d+1, a] .-= weight .* last_of .* first_of'
    end
    full || return value, gradient, nothing
    solvers = map(1:D) do a
        M = reshape(sum(m -> view(m, :, :, :, :, a), matrices), K * N, K * N)
        cholesky!(Symmetric(M + Diagonal(vec(held[:, :, a]) .+ 1e-3 .+ 1e-7 * tr(M) / N)))      # a common shift of all changes nothing
    end
    return value, gradient, solvers
end

"""
    _climb(b, θ, stages, pull) -> θ

Climbs from the coefficients `θ` to the highest value near them, through `stages` of ever narrower distances. The steps are quasi-Newton
(L-BFGS over the last eight) on top of the least-squares step, which alone creeps where localizations have many partners.
"""
function _climb(b::_Blinks{D}, θ::Array{Float64,3}, stages::Vector{_Stage}, pull::_Pull{D}) where {D}
    n_parts = clamp(2^26 ÷ (length(view(θ, :, :, 1))^2 * D), 4, 32)        # each part has its own matrix: at most 0.5 GB in all
    for (wide, steps, most, stop) in stages
        near = _near(b, _placed(b, θ), wide, most, n_parts)
        all(isempty, near.partner) && continue
        least_squares(solvers, g) = stack([reshape(solvers[a] \ vec(g[:, :, a]), size(g)[1:2]) for a in 1:D])
        (value, g, solvers) = _look(b, near, θ, wide, pull, true)
        (moves, turns, age) = (Array{Float64,3}[], Array{Float64,3}[], 0)                      # the last steps, what each took off the gradient, and the age of `solvers`
        for _ in 1:steps
            step = _quasi_newton(g, moves, turns, x -> least_squares(solvers, x))
            maximum(abs, step) < stop && break
            dot(step, g) > 0 || (empty!(moves); empty!(turns); step = least_squares(solvers, g))
            part = 1.0
            higher = false
            for _ in 1:4
                (next_value, next_g, next_solvers) = _look(b, near, θ .+ part .* step, wide, pull, age >= 6)
                higher = next_value >= value + 1e-4 * part * dot(step, g)
                if higher
                    (move, turn) = (part .* step, g .- next_g)
                    dot(move, turn) > 1e-12 * norm(move) * norm(turn) && (push!(moves, move); push!(turns, turn))
                    length(moves) > 8 && (popfirst!(moves); popfirst!(turns))
                    (θ, value, g) = (θ .+ move, next_value, next_g)
                    (solvers, age) = next_solvers === nothing ? (solvers, age + 1) : (next_solvers, 0)
                    break
                end
                part /= 4
            end
            higher && continue
            isempty(moves) && age == 0 && break                                     # not even the least-squares step gains: at the top
            (empty!(moves); empty!(turns))
            (value, g, solvers) = _look(b, near, θ, wide, pull, true)
            age = 0
        end
    end
    return θ
end

"What `_climb` maximizes at `θ`."
function _height(b::_Blinks{D}, θ::Array{Float64,3}, pull::_Pull{D}) where {D}
    near = _near(b, _placed(b, θ), 0.0, _MOST_PARTNERS, 32)
    return first(_look(b, near, θ, 0.0, pull, false))
end

"""
    _higher(b, held, free, pull) -> θ

The higher of two climbs: `held`, with the pull from the start, which can hold real drift at zero, and `free`, without it at first, in which a dataset
with few localizations takes the drift that chance favors. Where `held` is the higher one, a dataset still takes the drift of `free` if that alone gains.
"""
function _higher(b::_Blinks{D}, held::Array{Float64,3}, free::Array{Float64,3}, pull::_Pull{D}) where {D}
    free = copy(free)
    free[1, :, :] .-= median(free[1, :, :] .- held[1, :, :]; dims = 1)              # a common shift of all changes nothing
    differ = [d for d in axes(held, 2) if maximum(abs, held[2:end, d, :] .- free[2:end, d, :]; init = 0.0) > _PULL]
    isempty(differ) && return held
    (θ, high) = (held, _height(b, held, pull))
    _height(b, free, pull) > high && return free
    for d in differ
        next = copy(θ)
        next[:, d, :] = free[:, d, :]
        value = _height(b, next, pull)
        value > high && ((θ, high) = (next, value))
    end
    return θ
end

"The higher of the two climbs from `θ` moved by `shifts` (`_higher`), and the one without the pull at first."
function _climb_from(b::_Blinks{D}, θ::Array{Float64,3}, shifts::Matrix{Float64}, pull::_Pull{D}) where {D}
    θ = copy(θ)
    θ[1, :, :] .+= shifts
    held = _climb(b, _climb(b, θ, _FIND, pull), _NEAR, pull)
    free = _climb(b, _climb(b, θ, _FIND, _Pull(ntuple(_ -> Inf, Val(D)), pull.apart)), _NEAR, pull)
    return copy(_higher(b, held, free, pull)), free
end

"""
    _climb_again(b, θ, free, group, start, datasets, pull) -> (θ, free, group)

Links the datasets again from the coefficients `start` and climbs from there. The more likely result is taken, and in it every one of `datasets` as
the other has it where that is more likely still (`_mixed`): a few localizations can be linked by chance to a place micrometers off. A link of either
result counts for the datasets that are in the end where it put them.
"""
function _climb_again(b::_Blinks{D}, θ::Array{Float64,3}, free::Array{Float64,3}, group::Vector{Int}, start::Array{Float64,3}, datasets::Vector{Int}, pull::_Pull{D}) where {D}
    (shifts, new_group) = _link_datasets(_placed(b, start), b.dataset, length(group))
    (new, new_free) = _climb_from(b, start, shifts, pull)
    by = median(new[1, :, :] .- θ[1, :, :]; dims = 1)       # a common shift of all changes nothing
    new[1, :, :] .-= by
    new_free[1, :, :] .-= by
    (best, _) = _mixed(b, θ, new, pull, datasets)
    best_free = best === θ ? free : best === new ? new_free : best
    linked = collect(eachindex(group))
    for (links, result) in ((group, θ), (new_group, new)), g in unique(links)
        there = [d for d in eachindex(links) if links[d] == g && maximum(abs, best[1, d, :] .- result[1, d, :]) < _LINK_BIN]
        isempty(there) || (linked[in(linked[there]).(linked)] .= minimum(linked[there]))
    end
    return best, best_free, linked
end

"""
The size of the pull along each axis that the coefficients `θ` ask for: half of them are smaller than the scale of a Cauchy distribution. Drift that
most datasets have widens the pull; that of a few does not, nor does noise as long as the pull starts at its least size.
"""
function _pull(θ::Array{Float64,3}, here::Vector{Int}, pull::_Pull{D}) where {D}
    within = ntuple(a -> size(θ, 1) == 1 ? pull.within[a] : max(pull.within[a], median(vec(abs.(θ[2:end, here, a])))), Val(D))
    return _Pull(within, _shift_size(θ, here, pull))
end

"The same for the pull on the shifts of the datasets `apart`."
_shift_size(θ::Array{Float64,3}, apart::Vector{Int}, pull::_Pull{D}) where {D} = ntuple(a -> max(pull.apart[a], median(abs.(θ[1, apart, a] .- median(θ[1, apart, a])))), Val(D))

"""
    _with_wide_pull(b, θ, free, pull, here) -> (θ, pull)

`θ` and `pull`, or a climb from `free` with a pull 3 or 10 times as wide where that is more likely: a wide distribution of the drift gives every coefficient of
the datasets `here` less probability, by the logarithm of its width, which large drift in most datasets makes up for and noise does not.
"""
function _with_wide_pull(b::_Blinks{D}, θ::Array{Float64,3}, free::Array{Float64,3}, pull::_Pull{D}, here::Vector{Int}) where {D}
    n = (size(θ, 1) - 1) * length(here) * D
    n == 0 && return θ, pull
    tries = [(_height(b, θ, pull), θ, pull)]
    for times in (3.0, 10.0)
        wide = _Pull(times .* pull.within, pull.apart)
        next = _climb(b, free, _NEAR, wide)
        push!(tries, (_height(b, next, wide) - n * log(times), next, wide))
    end
    (_, θ, pull) = argmax(first, tries)
    return θ, pull
end

"""
    _or_as_measured(b, θ, pull, here) -> (θ, pull)

Leaves the datasets `here` where they were measured, unless the data show another place: a few localizations that hardly return find
a chance match for every dataset, up to micrometers away. The shifts get a pull of their own (`pull.apart`, the least size) and are climbed
from `θ` and from no correction at all; of the two the higher is taken, and in it every dataset as the other has it where that is higher still.
The size of the pull is the most likely one, as in `_with_wide_pull`: wider by steps of about three as long as that is more likely.
"""
function _or_as_measured(b::_Blinks{D}, θ::Array{Float64,3}, pull::_Pull{D}, here::Vector{Int}) where {D}
    none = _Pull(pull.within, ntuple(_ -> Inf, Val(D)))
    length(here) > 1 || return θ, none
    apart = [d for d in here if !(d - 1 in b.tied)]         # a chunk that goes on from another is not free to be anywhere
    θ = copy(θ)
    θ[1, :, :] .-= median(θ[1, here, :]; dims = 1)
    (likely, found, still, taken) = (-Inf, θ, zero(θ), (θ, pull))
    for times in _WIDER
        wide = length(apart) > 1 ? _Pull(pull.within, times .* pull.apart) : none
        same = maximum(abs, found .- still) < 5e-4          # dense data: both have led to the same place, and one is enough
        found = _climb(b, found, _NEAR, wide)
        still = same ? found : _climb(b, still, _NEAR, wide)
        (best, high) = _mixed(b, found, still, wide, here)
        next = high - (length(apart) - 1) * D * log(times)
        next > likely || break
        (likely, taken) = (next, (best, wide))
        length(apart) > 1 || break
    end
    return taken
end

"How many times wider than its least size the pull on the shifts can be: up to 3 μm."
const _WIDER = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

"What the pulls take off at `θ`: on the coefficients, on the shifts, and between the ends of chunks."
function _pulled(b::_Blinks{D}, θ::Array{Float64,3}, pull::_Pull{D}) where {D}
    pulled = sum(log1p(abs2(θ[m, d, a] / _size(b, pull, m, d, a))) for m in axes(θ, 1), d in axes(θ, 2), a in 1:D)
    for d in b.tied, a in 1:D
        pulled += log1p(abs2((dot(view(b.ends, :, 2, d), view(θ, :, d, a)) - dot(view(b.ends, :, 1, d + 1), view(θ, :, d + 1, a))) / _GAP))
    end
    return pulled
end

"""
    _evidence(b, θ, pull) -> Float64

The logarithm of how much more likely the localizations are where `θ` puts them than spread as the density around each of them is, less the pulls. A share of them
(the most likely one) come from molecules seen again, each near the others of its molecule. Unlike `_height`, in which a pair counts at most log(4), a
pair counts for more the fewer localizations there are around it to meet by chance.
"""
function _evidence(b::_Blinks{D}, θ::Array{Float64,3}, pull::_Pull{D}) where {D}
    (matches, _) = _matches(b, θ)
    return maximum(share -> sum(m -> _likely(m, share), matches), _SHARES) - _pulled(b, θ, pull)
end

"The shares of localizations from molecules seen again that `_evidence` tries."
const _SHARES = 0.05:0.05:0.95

"What a localization brings to `_evidence`: of a molecule's localizations the first one is new, the others come with a density `times` that around them."
_likely((times, again), share) = again * log1p(share * (times - 1)) + (1 - again) * log1p(-share)

"The evidence of each dataset's localizations, those of the others where they are, and no pulls (`_evidence`)."
function _evidence_each(b::_Blinks, θ::Array{Float64,3})
    (matches, order) = _matches(b, θ)
    share = argmax(share -> sum(m -> _likely(m, share), matches), _SHARES)
    each = zeros(maximum(b.dataset))
    foreach((m, i) -> each[b.dataset[i]] += _likely(m, share), matches, order)
    return each
end

"For each localization (in the order of the second result): how much denser the others are at its place than around it, and how many times its molecule is seen again."
function _matches(b::_Blinks{D}, θ::Array{Float64,3}) where {D}
    at = _placed(b, θ)
    near = _near(b, at, 0.0, _MOST_PARTNERS, 32)
    around = _density(at)
    better = _in_tasks(eachindex(near.parts)) do q
        map(enumerate(near.parts[q])) do (n, i)
            (total, others) = (0.0, 0.0)
            for r in near.first[q][n]:near.first[q][n+1]-1
                j = near.partner[q][r]
                v = b.variance[i] .+ b.variance[j]
                close = near.stands[j] * exp(-sum(abs2.(at[i] .- at[j]) ./ v) / 2)
                total += close / sqrt((2π)^D * prod(v))
                others += close * 2^(D / 2)                 # one for each, in the mean
            end
            (total / around[i], others / (1 + others))
        end
    end
    return reduce(vcat, better), reduce(vcat, near.parts)
end

"Localizations per μm (squared, cubed) around each position: the higher of that within about 0.4 and that within about 0.8 μm."
function _density(at::Vector{NTuple{D,Float64}}) where {D}
    density = zeros(length(at))
    for side in (0.25, 0.5)
        cell(p) = ntuple(a -> floor(Int32, p[a] / side), Val(D))
        counts = Dict{NTuple{D,Int32},Int}()
        foreach(p -> counts[cell(p)] = get(counts, cell(p), 0) + 1, at)
        beside = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
        Threads.@threads for i in eachindex(at)
            others = sum(get(counts, cell(at[i]) .+ Tuple(by), 0) for by in beside) - 1
            density[i] = max(density[i], max(others, 1) / (3side)^D)
        end
    end
    return density
end

"""
    _mixed(b, x, y, pull, datasets) -> (θ, evidence)

The more likely of `x` and `y` (`_evidence`), with every one of `datasets` as the other has it where that is more likely still.
"""
function _mixed(b::_Blinks{D}, x::Array{Float64,3}, y::Array{Float64,3}, pull::_Pull{D}, datasets::Vector{Int}) where {D}
    evidence = _evidence(b, x, pull)
    x === y && return x, evidence
    of_other = _evidence(b, y, pull)
    (best, other) = (x, y)
    of_other > evidence && ((best, other, evidence) = (y, x, of_other))
    for d in _worth_a_try(b, best, other, pull, datasets)
        next = copy(best)
        next[:, d, :] = other[:, d, :]
        value = _evidence(b, next, pull)
        value > evidence && ((best, evidence) = (next, value))
    end
    return best, evidence
end

"""
Those of `datasets` that may be more likely where `other` has them, with the rest where `best` has it: judged by at most 1000 localizations of each and by a
usual share of returning molecules, and left out only where that says clearly no. Each of the others costs `_mixed` a look at all the data.
"""
function _worth_a_try(b::_Blinks{D}, best::Array{Float64,3}, other::Array{Float64,3}, pull::_Pull{D}, datasets::Vector{Int}) where {D}
    differ = [d for d in datasets if maximum(abs, best[:, d, :] .- other[:, d, :]) > _PULL]
    isempty(differ) && return differ
    (here, there) = (_placed(b, best), _placed(b, other))
    (around, tree, reach) = (_density(here), KDTree(reduce(hcat, collect.(here))), 3 * sqrt(maximum(b.usual)))
    members = [Int[] for _ in axes(best, 2)]
    foreach(i -> push!(members[b.dataset[i]], i), eachindex(b.dataset))
    function match(p, i)
        total = 0.0
        for j in inrange(tree, collect(p), reach)
            b.dataset[j] == b.dataset[i] && continue
            v = b.variance[i] .+ b.variance[j]
            total += exp(-sum(abs2.(p .- here[j]) ./ v) / 2) / sqrt((2π)^D * prod(v))
        end
        return log1p(0.3 * (total / around[i] - 1))
    end
    pulled(θ, d) = sum(log1p(abs2(θ[m, d, a] / _size(b, pull, m, d, a))) for m in axes(θ, 1), a in 1:D)
    tries = _in_tasks(differ) do d
        some = members[d][1:cld(length(members[d]), 1000):end]
        isempty(some) && return false
        gain = sum(match(there[i], i) - match(here[i], i) for i in some) * length(members[d]) / length(some)
        gain - pulled(other, d) + pulled(best, d) > -5
    end
    return differ[tries]
end

"The quasi-Newton step up the gradient `g` (the two loops of L-BFGS), with `first_step` in place of a multiple of the gradient."
function _quasi_newton(g, moves, turns, first_step)
    rest = copy(g)
    along = zeros(length(moves))
    for n in reverse(eachindex(moves))
        along[n] = dot(moves[n], rest) / dot(moves[n], turns[n])
        rest .-= along[n] .* turns[n]
    end
    step = first_step(rest)
    isempty(moves) && return step
    step .*= clamp(dot(moves[end], turns[end]) / dot(turns[end], first_step(turns[end])), 0.1, 100.0)
    for n in eachindex(moves)
        step .+= (along[n] - dot(turns[n], step) / dot(moves[n], turns[n])) .* moves[n]
    end
    return step
end

# --- Where the fit starts: the datasets linked to each other ---

"How many times higher than any other peak more than 0.4 μm from it a cross-correlation has to be to link two datasets."
const _CLEAR = 2.0

const _LINK_BIN, _LINK_MARGIN, _LINK_APART = 0.05, 2.0, 8     # μm, μm, bins

"Most bins of the images of all datasets together: 0.8 GB with their transforms."
const _LINK_BINS = 2^26

"Fewest bins along an axis of a field that is larger: 12.8 μm."
const _LINK_LEAST = 256

"""
    _link_datasets(at, dataset, N) -> (shifts, group)

Shifts (datasets × axes, μm) of the `N` datasets of the localizations at `at`, and the group of each: datasets that no clear
cross-correlation links are in different groups, each of which stays where it was measured, in the median.

Histograms of 50 nm are correlated, with what is wider than 400 nm taken out, as the outline of a cell is. A place counts once in the
dataset that is moved, and by the logarithm of its count in the image it is laid on: a few bright spots do not outvote many places.
The clearest pair comes first; then the dataset that correlates most clearly with one of those already linked or with all of them
together, or every one that is twice as clear as it has to be. Datasets that share molecules only with their neighbors in time need the first, datasets with few
localizations the second. When none left is clear, the rest begins a group of its own; groups that are clear against each other are joined in the end.
"""
function _link_datasets(at::Vector{NTuple{D,Float64}}, dataset::Vector{Int}, N::Int) where {D}
    (shifts, group) = (zeros(N, D), collect(1:N))
    here = sort!(unique(dataset))
    length(here) > 1 || return shifts, group
    (low, high) = (ntuple(a -> minimum(p[a] for p in at), 2), ntuple(a -> maximum(p[a] for p in at), 2))
    most = max(_LINK_LEAST, isqrt(_LINK_BINS ÷ length(here)))
    dims = ntuple(a -> nextprod((2, 3, 5), min(most, ceil(Int, (high[a] - low[a] + _LINK_MARGIN) / _LINK_BIN) + 1)), 2)
    images = Dict(d => zeros(Float32, dims) for d in here)
    for (p, d) in zip(at, dataset)                          # a larger field is wound around the image, which leaves the shift where it is
        bin = ntuple(a -> mod(floor(Int, (p[a] - low[a]) / _LINK_BIN), dims[a]) + 1, 2)
        images[d][bin...] += 1
    end
    band = _link_band(dims)
    places(image) = rfft(Float32.(image .> 0))
    counts(image) = band .* rfft(log1p.(image ./ max(mean(image), eps(Float32))))
    seen = Dict(d => places(images[d]) for d in here)
    back = plan_irfft(seen[here[1]], dims[1])               # one plan for all: making one waits for the others, with every image held meanwhile
    moved(image, by) = circshift(image, .-round.(Int, Tuple(by) ./ _LINK_BIN))
    if _link_to_sum!(shifts, here, images, seen, counts, moved, back)
        group[here] .= here[1]
        D == 3 && _link_depths!(shifts, group, at, dataset)
        shifts[here, :] .-= median(shifts[here, :]; dims = 1)
        return shifts, group
    end
    seen_on = Dict(d => counts(images[d]) for d in here)
    link = Dict{Tuple{Int,Int},Tuple{Float64,NTuple{2,Float64}}}()
    pairs = [(k, l) for k in here for l in here if k < l]
    found = _in_tasks(((k, l),) -> _clear_shift(seen_on[k], seen[l], back), pairs)
    for ((k, l), (clear, by)) in zip(pairs, found)
        (link[k, l], link[l, k]) = ((clear, by), (clear, .-by))
    end
    (left, sums) = (copy(here), Dict{Int,Matrix{Float32}}())
    while !isempty(left)
        start = length(left) == 1 ? left[1] : argmax(k -> maximum(first(link[k, l]) for l in left if l != k), left)
        members = [start]
        sums[start] = copy(images[start])
        filter!(!=(start), left)
        while !isempty(left)
            on_all = counts(sums[start])
            best = _in_tasks(left) do l
                k = argmax(k -> first(link[k, l]), members)
                (clear, by) = link[k, l]
                together = _clear_shift(on_all, seen[l], back)
                first(together) > clear ? together : (clear, (shifts[k, 1] + by[1], shifts[k, 2] + by[2]))
            end
            times = first.(best)
            maximum(times) < _CLEAR && break
            sure = maximum(times) < 2 * _CLEAR ? [argmax(times)] : findall(>=(2 * _CLEAR), times)
            for n in sure
                new = left[n]
                shifts[new, 1:2] .= last(best[n])
                group[new] = start
                sums[start] .+= moved(images[new], shifts[new, 1:2])
                push!(members, new)
            end
            deleteat!(left, sure)
        end
    end
    while true                                              # groups against each other
        many = [g for g in keys(sums) if count(==(g), group) > 1] |> sort!
        tries = [(_clear_shift(counts(sums[k]), places(sums[l]), back), k, l) for k in many for l in many if k < l]
        isempty(tries) && break
        ((clear, by), k, l) = argmax(try_ -> first(first(try_)), tries)
        clear < _CLEAR && break
        shifts[group.==l, 1:2] .+= collect(by)'
        sums[k] .+= moved(pop!(sums, l), by)
        group[group.==l] .= k
    end
    D == 3 && _link_depths!(shifts, group, at, dataset)
    for g in unique(group)
        shifts[group.==g, :] .-= median(shifts[group.==g, :]; dims = 1)
    end
    return shifts, group
end

"""
Links all datasets to the sum of those already linked, from the one with most places on, and returns whether every one of them was at least twice as
clear as it has to be: dense data need no more, and of 100 pieces of a movie not all 4950 pairs are correlated. Else `shifts` is zero again.
"""
function _link_to_sum!(shifts::Matrix{Float64}, here::Vector{Int}, images, seen, counts, moved, back)
    start = argmax(d -> count(>(0), images[d]), here)
    (left, sum_of) = (filter(!=(start), here), copy(images[start]))
    while !isempty(left)
        on_all = counts(sum_of)
        found = _in_tasks(l -> _clear_shift(on_all, seen[l], back), left)
        sure = findall(>=(2 * _CLEAR), first.(found))
        isempty(sure) && (shifts[here, 1:2] .= 0.0; return false)
        for n in sure
            shifts[left[n], 1:2] .= last(found[n])
            sum_of .+= moved(images[left[n]], last(found[n]))
        end
        deleteat!(left, sure)
    end
    return true
end

"Filter of the correlations, in frequency: smoothed by 0.6 bins, less the same smoothed by 8 bins (0.4 μm)."
function _link_band(dims::NTuple{2,Int})
    blur(f, sd) = exp(-2 * (π * sd)^2 * f)
    return Float32[(f = abs2((i - 1) / dims[1]) + abs2(min(j - 1, dims[2] - j + 1) / dims[2]); blur(f, 0.6) - blur(f, 8.0)) for i in 1:dims[1]÷2+1, j in 1:dims[2]]
end

"How many times higher the highest peak of the correlation is than any other, and the shift (μm) of the image `Q` from the image `P`, both transformed; `back` is the plan of the transform back."
function _clear_shift(P::Matrix{ComplexF32}, Q::Matrix{ComplexF32}, back)
    C = back * (conj.(P) .* Q)
    dims = size(C)
    peak = Tuple(argmax(C))
    around(i, a) = (away = abs(i - peak[a]); min(away, dims[a] - away) <= _LINK_APART)
    next = maximum(C[i, j] for j in axes(C, 2) for i in axes(C, 1) if !(around(i, 1) && around(j, 2)); init = -Inf32)
    next > 0 || return 0.0, (0.0, 0.0)
    by = ntuple(2) do a
        (below, top, above) = (C[ntuple(o -> o == a ? mod1(peak[o] + s, dims[o]) : peak[o], 2)...] for s in (-1, 0, 1))
        whole = peak[a] - 1 > dims[a] ÷ 2 ? peak[a] - 1 - dims[a] : peak[a] - 1
        _LINK_BIN * (whole + peak_offset_3pt(below, top, above))
    end
    return Float64(C[peak...] / next), by
end

"""
The shifts in z of datasets linked in x and y: one after another, the most common difference in depth between the localizations of a dataset
and those of its group within 75 nm in x and y, less what those 200 to 400 nm away show.
"""
function _link_depths!(shifts, group, at::Vector{NTuple{3,Float64}}, dataset::Vector{Int})
    (low, high) = extrema(p[3] for p in at)
    bins = ceil(Int, (high - low) / _LINK_BIN) + 3
    members = [findall(==(d), dataset) for d in axes(shifts, 1)]
    for g in unique(group)
        linked = sort!(findall(==(g), group); by = d -> -length(members[d]))
        for n in 2:length(linked)
            others = reduce(vcat, members[linked[1:n-1]])
            (isempty(others) || isempty(members[linked[n]])) && continue
            places = reduce(hcat, [[at[i][1] - shifts[dataset[i], 1], at[i][2] - shifts[dataset[i], 2]] for i in others])
            tree = KDTree(places)
            depths = [at[i][3] - shifts[dataset[i], 3] for i in others]
            (near, beside) = (zeros(2bins + 1), zeros(2bins + 1))
            for i in members[linked[n]]
                place = [at[i][1] - shifts[linked[n], 1], at[i][2] - shifts[linked[n], 2]]
                for j in inrange(tree, place, 0.4)
                    away = hypot(place[1] - places[1, j], place[2] - places[2, j])
                    bin = clamp(round(Int, (at[i][3] - depths[j]) / _LINK_BIN) + bins + 1, 1, 2bins + 1)
                    away < 0.075 ? (near[bin] += 1) : away > 0.2 && (beside[bin] += 0.075^2 / (0.4^2 - 0.2^2))
                end
            end
            excess = _smooth(reshape(near .- beside, :, 1), [1.0, 2.0, 3.0, 2.0, 1.0])
            shifts[linked[n], 3] = _LINK_BIN * (argmax(vec(excess)) - bins - 1)
        end
    end
    return shifts
end

"""
Links the groups of datasets that share only beads, as `_shift_on_sites` finds them: sites seen many times, or precise localizations of
beads whose frames were joined, beyond doubt. `at`: the positions without the drift within datasets. Returns more shifts and the groups.
"""
function _link_on_beads(smld::SMLD, at::Vector{NTuple{D,Float64}}, group::Vector{Int}) where {D}
    c = deepcopy(smld)
    for (e, p) in zip(c.emitters, at)
        (e.x, e.y) = p
        D == 3 && (e.z = p[3])
    end
    (more, group, tried) = (zeros(length(group), D), copy(group), Int[])
    n_locs = [count(e -> e.dataset == d, c.emitters) for d in eachindex(group)]
    size_of(g) = (count(==(g), group), sum(n_locs[group.==g]))
    with_data(gs) = [g for g in gs if last(size_of(g)) > 0]
    while true
        open = with_data(setdiff(group, tried))
        isempty(open) && break
        main = argmax(size_of, open)
        while true
            rest = with_data(setdiff(group, main))
            isempty(rest) && break
            ref = filter_by_dataset(c, findall(==(main), group))
            found = _in_tasks(g -> _shift_on_beads(ref, filter_by_dataset(c, findall(==(g), group)), D), rest)
            all(isnothing, found) && break
            for (g, by) in zip(rest, found)
                by === nothing && continue
                more[group.==g, :] .+= by'
                for e in c.emitters
                    group[e.dataset] == g || continue
                    (e.x, e.y) = (e.x - by[1], e.y - by[2])
                    D == 3 && (e.z -= by[3])
                end
                group[group.==g] .= main
            end
        end
        push!(tried, main)
    end
    return more, group
end

"The shift of `sd` from `ref` that sites seen many times, or precise localizations, show beyond doubt, else `nothing`."
function _shift_on_beads(ref::SMLD, sd::SMLD, n_dims::Int)
    sites = _shared_sites(ref, sd, _site_weights(ref), n_dims)
    # the correlations of the whole field only where both have enough sites seen many times for one shift to be beyond doubt
    if any(s -> _log_shifts(s.places, sum(s.w), s.expected) < _SURE, sites[2:end])
        seed = _align_seed(ref, sd, sites, 0.05; limit = _CC_MAX_SHIFT)
        seed.k > 1 && seed.chance < _SURE && return seed.shift
    end
    precise = _precise_shift(_precise_sites(ref, sd, n_dims), n_dims; limit = _CC_MAX_SHIFT)
    return precise.chance < _SURE ? precise.shift : nothing
end

"How much more likely every further coefficient has to make the localizations (`_evidence`) for shorter chunks to be taken."
const _EACH_COEFFICIENT = 2.5

"""
    _likeliest_fit(smld, usable, fit) -> what `fit` returns

The fit in chunks of the length that the data ask for. `fit(chunk_frames, n_chunks)` fits. Shorter chunks follow faster drift, and each has fewer
localizations to go by; how long they have to be depends on both. Datasets with fewer than 1000 localizations in 1000 frames are fitted whole first,
since a chunk of few localizations finds no link; others in chunks that hold 3000, of 1000 to 5000 frames. Then shorter ones are tried, and
taken where they make the corrected localizations more likely by `_EACH_COEFFICIENT` for every coefficient that they add; with many datasets the first length
that does not ends it, since many chunks without links take long. None is taken in which a dataset gets less likely. A stage that settles gains 3 and more, ordinary drift 2 at most.
"""
function _likeliest_fit(smld::SMLD, usable::AbstractVector{Bool}, fit)
    n_here = length(unique(e.dataset for e in smld.emitters))
    per_frame = count(usable) / max(1, smld.n_frames * n_here)
    first_length = per_frame < 1 ? smld.n_frames : clamp(3000 / per_frame, 1000, 5000)
    in_chunks(length_) = max(1, round(Int, smld.n_frames / length_))
    numbers = unique(in_chunks(l) for l in (first_length, 5000, 2000, 1000) if l <= first_length)
    filter!(n -> n == numbers[1] || count(usable) >= 20 * n * n_here, numbers)          # of fewer, hardly a chunk finds a link
    best = fit(0, numbers[1])
    length(numbers) == 1 && return best
    (best_value, best_each) = Base.invokelatest(_value, smld, usable, best, numbers[1] * n_here)::Tuple{Float64,Vector{Float64}}         # hidden from the compiler as the fit
    for n in numbers[2:end]
        fitted = fit(0, n)
        fitted.only_beads && break
        (value, each) = Base.invokelatest(_value, smld, usable, fitted, n * n_here)::Tuple{Float64,Vector{Float64}}
        # none may pay for the others: a dataset of few localizations can lose the place of a chunk. With all in place each gains.
        lost = any(((now, before),) -> before > 10 && now < 0.95 * before, zip(each, best_each))
        if value > best_value && !lost
            (best, best_value, best_each) = (fitted, value, each)
        elseif n * n_here > 20          # up to 20 chunks take about a second, and a length can miss a link that the next one finds
            break
        end
    end
    return best
end

"How likely the drift in `fitted` makes the localizations, less `_EACH_COEFFICIENT` for every coefficient of its `n` chunks, and the part of each dataset."
function _value(smld::SMLD, usable::AbstractVector{Bool}, fitted, n::Int)
    D = nDims(smld)
    corrected = _only(_apply_final_corrections(smld, fitted.smld_work, fitted.driftmodel, fitted.chunk_info, :registered), usable)
    each = _evidence_each(_Blinks(corrected, LegendrePolynomial(corrected; degree = 0)), zeros(1, corrected.n_datasets, D))
    return sum(each) - _EACH_COEFFICIENT * D * (fitted.driftmodel.intra[1].dm[1].degree + 1) * n, each
end

"""
Which localizations of `smld` last beyond the chunk of `chunk_info` that they are in: beads whose frames were joined over the dataset. Their position is
the mean over several chunks, and none of these can use it.
"""
function _beyond_chunk(smld::SMLD, chunk_info)
    last_frames = _last_frames(smld, _worth(smld), fill(smld.n_frames, smld.n_datasets); begun = 0.05)
    chunk(frame) = min(chunk_info.n_chunks, (frame - 1) ÷ chunk_info.frames_per_chunk + 1)
    return [chunk(last_frame) > chunk(e.frame) for (e, last_frame) in zip(smld.emitters, last_frames)]
end

"""
    _driftcorrect_joint!(model, smld, dataset_mode, verbose; chunks_each = 1) -> (; iterations, converged, history, apart)

Fits the polynomials of all datasets and the shifts between them together, and writes them into `model`: started from the shifts that link
the datasets (`_link_datasets`), climbed through ever narrower distances (`_higher`). A dataset that no link reaches can be smeared by its
own drift, from about 1 μm on: it is fitted by itself and linked again, and all is linked and climbed once more if one is still without a link
(`_climb_again`).
Datasets that share no molecules but a few beads are linked after that (`_link_on_beads`), with the drift within them taken off, and climbed
again. In the end the partners are looked up again, the pull takes the size that the drift found asks for (`_pull`), and the climb is
repeated until no coefficient moves by 0.03 nm.
"""
function _driftcorrect_joint!(model::LegendrePolynomial, smld::SMLD, dataset_mode::Symbol, verbose::Int; chunks_each::Int = 1)
    tied = [d for d in 1:model.ndatasets-1 if dataset_mode == :continuous || d % chunks_each != 0]
    result = _driftcorrect_joint!(model, smld, _Blinks(smld, model, tied), verbose)
    dataset_mode == :continuous && _normalize_continuous!(model)
    return result
end

function _driftcorrect_joint!(model::LegendrePolynomial, smld::SMLD, b::_Blinks{D}, verbose::Int) where {D}
    N = model.ndatasets
    θ = zeros(size(b.basis, 1), N, D)
    for d in 1:N, a in 1:D                                  # zero, or a warm start
        θ[1, d, a] = model.inter[d].dm[a]
        θ[2:end, d, a] = model.intra[d].dm[a].coefficients
    end
    here = sort!(unique(b.dataset))
    least = _PULL .* sqrt.(b.usual ./ minimum(b.usual))     # as many times larger as localizations are less precise along an axis, as in z
    pull = _Pull(least, ntuple(_ -> Inf, Val(D)))
    unlinked(group) = length(here) > 1 ? [d for d in here if count(==(group[d]), group) == 1] : Int[]
    (shifts, group) = _link_datasets(_placed(b, θ), b.dataset, N)
    start = θ
    (θ, free) = _climb_from(b, start, shifts, pull)
    alone = unlinked(group)
    if !isempty(alone) && size(θ, 1) > 1                    # smeared by their own drift, perhaps: each fitted by itself, and linked again
        own = copy(start)
        _in_tasks(d -> findintra!(model.intra[d], smld, d, 100; skip_init = true), alone)
        for d in alone, a in 1:D
            own[2:end, d, a] = model.intra[d].dm[a].coefficients
        end
        (θ, free, group) = _climb_again(b, θ, free, group, own, alone, pull)
    end
    if length(unique(group[here])) > 1                      # and once more without the drift that the climb has found
        (θ, free, group) = _climb_again(b, θ, free, group, θ, here, pull)
    end
    (θ, pull) = _with_wide_pull(b, θ, free, pull, here)
    (θ, pull) = _or_as_measured(b, θ, _Pull(pull.within, least), here)
    main = argmax(g -> count(==(g), group[here]), group[here])
    apart = filter(d -> group[d] != main, here)             # not linked by molecules
    if !isempty(apart)
        (more, group) = _link_on_beads(smld, _placed(b, θ), group)
        if !all(iszero, more)
            θ[1, :, :] .+= more                             # not judged by `_evidence`: a few beads are beyond doubt by a test of their own
            θ = _climb(b, θ, _NEAR[2:2], pull)              # from close by: with distances widened, thousands of molecules by chance outvote a few beads
        end
    end
    (rounds, converged) = (0, false)
    while !converged && rounds < 10
        pull = _pull(θ, here, pull)
        next = _climb(b, θ, _LAST, pull)
        moved = next .- θ
        moved[1, :, :] .-= median(moved[1, :, :]; dims = 1)
        (θ, rounds, converged) = (next, rounds + 1, maximum(abs, moved) < 3e-5)
    end
    for d in 1:N, a in 1:D
        model.inter[d].dm[a] = θ[1, d, a] - θ[1, 1, a]
        model.intra[d].dm[a].coefficients .= θ[2:end, d, a]
    end
    verbose > 0 && @info("SMLMDriftCorrection: joint fit of $N datasets in $(length(unique(group[here]))) linked group(s)")
    return (iterations = rounds, converged, history = Float64[], apart)
end
