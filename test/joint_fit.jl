# `quality = :joint`: the drift within all datasets and the shifts between them in one fit.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection
const (mean, median) = (DC.mean, DC.median)

"Simulated datasets with a shift and a drift of degree 2 each (μm, coefficients of P_1 and P_2), and the true positions."
function drifting(seed; ndims = 2, ndatasets = 5, nframes = 1000, density = 1.0, k_on = 0.1, shift = 0.1, travel = 0.03)
    Random.seed!(seed)
    (smld, _) = simulate(StaticSMLMConfig(; density, σ_psf = 0.13, minphotons = 50, ndatasets, nframes, framerate = 50.0, ndims, zrange = [-0.5, 0.5]);
        pattern = ndims == 3 ? Nmer3D(n = 6, d = 0.2) : Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(; photons = 5000.0, k_off = 50.0, k_on),
        camera = IdealCamera(1:64, 1:64, 0.1))
    axes_ = ndims == 3 ? (:x, :y, :z) : (:x, :y)
    truth = [[getproperty(e, a) for a in axes_] for e in smld.emitters]
    model = DC.LegendrePolynomial(smld; degree = 2)
    for d in 1:ndatasets
        model.inter[d].dm .= shift .* randn(ndims)
        foreach(p -> p.coefficients .= travel .* randn(2) .* (1, 0.5), model.intra[d].dm)
    end
    return DC.applydrift(smld, model), truth
end

"The first localization of every blink, with their true positions: what joining the blinks over frames leaves, but for the precision."
function first_of_blinks(smld, truth)
    seen = Set((e.track_id, e.dataset, e.frame) for e in smld.emitters)
    keep = [!((e.track_id, e.dataset, e.frame - 1) in seen) for e in smld.emitters]
    return DC.filter_emitters(smld, keep), truth[keep]
end

"Rms distance (μm) along each axis of the corrected localizations from the true positions, one common shift taken off."
function left(corrected, truth)
    off = reduce(hcat, [[getproperty(e, a) for a in (:x, :y, :z)[1:length(p)]] .- p for (e, p) in zip(corrected.emitters, truth)])
    return vec(sqrt.(mean(abs2, off .- median(off; dims = 2); dims = 2)))
end

@testset "Shifts and drift of many molecules" begin
    (smld, truth) = drifting(1)
    (corrected, info) = driftcorrect(smld; quality = :joint)
    @test maximum(left(smld, truth)) > 0.050
    @test maximum(left(corrected, truth)) < 0.003
    @test info.converged
    @test iszero(info.model.inter[1].dm)
    # the answer does not depend on a common shift of all localizations
    moved = deepcopy(smld)
    foreach(e -> (e.x += 0.5; e.y += 0.25), moved.emitters)
    (_, again) = driftcorrect(moved; quality = :joint)
    @test all(isapprox(a.dm, b.dm; atol = 1e-4) for (a, b) in zip(info.model.inter, again.model.inter))
end

@testset "The gradient is that of the value, $ndims dimensions, $mode" for ndims in (2, 3), mode in (:registered, :continuous)
    (smld, _) = drifting(6; ndims, ndatasets = 3, density = 0.3)
    b = DC._Blinks(smld, DC.LegendrePolynomial(smld; degree = 2), mode == :continuous ? [1, 2] : Int[])
    at = [0.004 * sin(7.0i) for i in CartesianIndices((3, 3, ndims)) .|> i -> i[1] + 3i[2] + 9i[3]]
    pull = DC._Pull(ntuple(_ -> 0.003, ndims), ntuple(_ -> 0.010, ndims))
    near = DC._near(b, DC._placed(b, at), 0.05, 250, 8)
    (_, gradient, solvers) = DC._look(b, near, at, 0.05, pull, true)
    value(θ) = first(DC._look(b, near, θ, 0.05, pull, false))
    for i in eachindex(at)
        step = zeros(size(at))
        step[i] = 1e-6
        @test isapprox((value(at .+ step) - value(at .- step)) / 2e-6, gradient[i]; rtol = 1e-3, atol = 1e-2 * maximum(abs, gradient) / 100)
    end
    # the least-squares step never lowers the value
    step = stack([reshape(solvers[a] \ vec(gradient[:, :, a]), 3, 3) for a in 1:ndims])
    @test value(at .+ step) > value(at)
end

@testset "Datasets are linked the same way every time" begin
    # all links are found in parallel; 20 datasets of 300 localizations at fixed places, every molecule in each of them
    scattered(n) = 1 .+ 10.8 .* (mod(43758.5453 * sin(12.9898n), 1), mod(24634.6345 * sin(78.233n), 1))
    offset(d) = 0.4 .* (sin(3.0d), cos(5.0d))
    at = [scattered(n) .+ offset(d) for d in 1:20 for n in 1:300]
    dataset = repeat(1:20; inner = 300)
    for _ in 1:20
        (shifts, group) = DC._link_datasets(at, dataset, 20)
        @test length(unique(group)) == 1
        @test maximum(d -> hypot((shifts[d, :] .- shifts[1, :] .- collect(offset(d) .- offset(1)))...), 1:20) < 0.030
    end
end

@testset "Ten datasets of about 200 localizations" begin
    # a fit of every dataset by itself first leaves 10 to 23 nm here
    for seed in 1:4
        (smld, truth) = drifting(seed; ndatasets = 10, k_on = 0.04)
        @test length(smld.emitters) < 2500
        (corrected, _) = driftcorrect(smld; quality = :joint)
        @test maximum(left(corrected, truth)) < 0.006
    end
end

@testset "Three dimensions, shifts of 0.3 μm" begin
    (smld, truth) = drifting(2; ndims = 3, shift = 0.3)
    (corrected, _) = driftcorrect(smld; quality = :joint)
    (x, y, z) = left(corrected, truth)
    @test max(x, y) < 0.003
    @test z < 0.009                 # localizations are three times less precise in z
end

@testset "One dataset, and one movie in chunks" begin
    (smld, truth) = drifting(3; ndatasets = 1, nframes = 4000)
    @test maximum(left(driftcorrect(smld; quality = :joint)[1], truth)) < 0.002
    (corrected, info) = driftcorrect(smld; quality = :joint, dataset_mode = :continuous, n_chunks = 4)
    @test maximum(left(corrected, truth)) < 0.003
    @test info.model.ndatasets == 4
    # the model corrects other localizations cut in the same way
    by_hand = DC.correctdrift(DC.chunk_smld(smld; n_chunks = 4).smld, info.model)
    @test all(hypot(a.x - b.x, a.y - b.y) < 1e-9 for (a, b) in zip(by_hand.emitters, corrected.emitters))
end

@testset "Chunks of a sparse movie go on from each other" begin
    # about 140 localizations in each of 10 chunks. Without the pull between chunks 2 to 3 nm are left and the ends lie up to 20 nm apart
    Random.seed!(307)
    (smld, _) = simulate(StaticSMLMConfig(; density = 0.2, σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 10_000, framerate = 50.0);
        pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(; photons = 5000.0, k_off = 50.0, k_on = 0.1), camera = IdealCamera(1:100, 1:100, 0.1))
    truth = [[e.x, e.y] for e in smld.emitters]
    foreach(e -> (u = e.frame / 10_000; e.x += 0.2 * sin(5u) + 0.05 * sin(16u); e.y += 0.15 * cos(7u)), smld.emitters)
    (corrected, info) = driftcorrect(smld; quality = :joint, dataset_mode = :continuous, n_chunks = 10)
    @test maximum(left(corrected, truth)) < 0.004
    (intra, inter) = (info.model.intra, info.model.inter)
    gap(d) = hypot((DC.endpoint_drift(intra[d]) .+ inter[d].dm .- DC.startpoint_drift(intra[d+1]) .- inter[d+1].dm)...)
    @test maximum(gap, 1:9) < 0.012
    @test maximum(abs, DC.startpoint_drift(intra[1]) .+ inter[1].dm) < 1e-9
end

@testset "Drift is not invented where few localizations show it" begin
    # about 40 localizations in each of 5 datasets, without drift within them: the pull holds the polynomials at zero
    for seed in 1:3
        (smld, _) = drifting(seed; density = 0.3, k_on = 0.02, travel = 0.0)
        @test length(smld.emitters) < 600
        (_, info) = driftcorrect(smld; quality = :joint)
        @test maximum(abs, reduce(vcat, [p.coefficients for d in info.model.intra for p in d.dm])) < 0.015
    end
end

@testset "Drift of 300 nm within a dataset is found" begin
    (smld, truth) = drifting(4; ndatasets = 2, travel = 0.0)
    for (e, p) in zip(smld.emitters, truth)
        e.x += 0.3 * e.frame / 1000
    end
    (corrected, info) = driftcorrect(smld; quality = :joint)
    @test maximum(left(corrected, truth)) < 0.002
    @test all(d -> isapprox(d.dm[1].coefficients[1], 0.15; atol = 0.003), info.model.intra)
end

@testset "A joined bead has the mean drift of its frames" begin
    # three beads, always on: one localization a dataset at the mean of the drift, with the number of the first frame. Nothing else is shared
    Random.seed!(5)
    places = [(2.0, 3.0), (5.0, 1.5), (3.5, 5.0)]
    offsets = [(0.0, 0.0), (0.12, -0.07), (-0.05, 0.16)]
    localization(x, y, σ, frame, dataset) = Emitter2DFit{Float64}(x, y, 1000.0, 0.0, σ, σ, 1.0, 0.0; σ_xy = 0.0, frame, dataset)
    emitters = Emitter2DFit{Float64}[]
    for (d, (u, v)) in enumerate(offsets)
        append!(emitters, [localization(x + u, y + v, 0.0003, 1, d) for (x, y) in places])
        for _ in 1:80                  # molecules of this dataset alone, each seen three times
            (x, y) = 1 .+ 4.4 .* (rand(), rand())
            append!(emitters, [localization(x + u + 0.1 * (f / 1000 - 0.5) + 0.01 * randn(), y + v + 0.01 * randn(), 0.01, f, d) for f in rand(1:1000, 3)])
        end
    end
    (_, info) = driftcorrect(BasicSMLD(emitters, IdealCamera(1:64, 1:64, 0.1), 1000, 3, Dict{String,Any}()); quality = :joint, degree = 1)
    @test all(d -> hypot((info.model.inter[d].dm .- offsets[d])...) < 0.004, 1:3)
    @test all(d -> isapprox(d.dm[1].coefficients[1], 0.05; atol = 0.006), info.model.intra)
end

@testset "A piece that drifts more than the others is linked too" begin
    # a stage that settles by 2 μm, 1.3 μm of them in the first of 5 pieces: smeared, that piece correlates with no other
    for seed in 1:2
        (smld, truth) = drifting(seed; ndatasets = 1, nframes = 10_000, density = 0.4, k_on = 0.04, shift = 0.0, travel = 0.0)
        settled(frame) = 2.0 * (1 - exp(-frame / 2000))
        foreach(e -> (e.x += 0.8 * settled(e.frame); e.y -= 0.6 * settled(e.frame)), smld.emitters)
        (corrected, _) = driftcorrect(smld; quality = :joint, dataset_mode = :continuous, n_chunks = 5)
        off = [(e.x - p[1], e.y - p[2]) for (e, p) in zip(corrected.emitters, truth)]
        middle(piece, a) = median([o[a] for (e, o) in zip(smld.emitters, off) if (e.frame - 1) ÷ 2000 + 1 == piece])
        @test maximum(piece -> hypot(middle(piece, 1) - middle(5, 1), middle(piece, 2) - middle(5, 2)), 1:4) < 0.010
    end
end

@testset "A few localizations are not linked by chance" begin
    # about 25 localizations in each of 40 pieces: a fit of such a piece by itself invents drift, with which chance can link it micrometers off
    for seed in (1, 5, 9)
        Random.seed!(seed)
        (smld, _) = simulate(StaticSMLMConfig(; density = 0.1, σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 20_000, framerate = 50.0);
            pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(; photons = 5000.0, k_off = 50.0, k_on = 0.05), camera = IdealCamera(1:100, 1:100, 0.1))
        truth = [[e.x, e.y] for e in smld.emitters]
        foreach(e -> (u = e.frame / 20_000; e.x += 0.2 * sin(5u) + 0.05 * sin(16u); e.y += 0.15 * cos(7u)), smld.emitters)
        (corrected, _) = driftcorrect(smld; quality = :joint, dataset_mode = :continuous, n_chunks = 40)
        @test maximum(left(corrected, truth)) < 0.008
    end
end

@testset "Datasets found where they are count as linked" begin
    # else they are moved later on, onto beads that went dark early
    (smld, _) = drifting(1)
    (_, info) = driftcorrect(smld; quality = :joint)
    b = DC._Blinks(smld, info.model)
    θ = [k == 1 ? info.model.inter[d].dm[a] : info.model.intra[d].dm[a].coefficients[k-1] for k in 1:3, d in 1:5, a in 1:2]
    (again, _, group) = DC._climb_again(b, θ, θ, collect(1:5), θ, collect(1:5), DC._Pull((0.003, 0.003), (Inf, Inf)))
    @test length(unique(group)) == 1
    @test maximum(abs, again .- θ) < 0.005         # with the least pull; the fit had widened it
end

@testset "Precise molecules among poor localizations are no beads" begin
    # three poor localizations, anywhere, for every two of a molecule: the molecules are worth far more than the usual localization
    localization(x, y, σ, frame) = Emitter2DFit{Float64}(x, y, 1000.0, 0.0, σ, σ, 1.0, 0.0; σ_xy = 0.0, frame, dataset = 1)
    bead = [localization(2.0, 2.0, 0.001, 3), localization(2.001, 2.0, 0.001, 400)]                  # joined over frames, lost for one of them
    molecules = [localization(4.0 + 0.2i, 3.0, 0.004, 100i) for i in 1:8]
    poor = [localization(0.5i, 5.0, 0.016, 50i) for i in 1:20]
    smld = BasicSMLD([bead; molecules; poor], IdealCamera(1:128, 1:64, 0.1), 1000, 1, Dict{String,Any}())
    last_frames(; how...) = DC._last_frames(smld, DC._worth(smld), [1000]; how...)
    @test last_frames(; begun = 0.05) == [399; 1000; [e.frame for e in [molecules; poor]]]
    @test last_frames()[1:3] == [399, 1000, 1000]
    # the fit, among localizations of 60 nm
    for seed in (1, 4)
        (smld, truth) = drifting(seed; ndatasets = 10, density = 3.0, k_on = 0.02, travel = 0.06)
        poor = [localization(6.4 * rand(), 6.4 * rand(), 0.06, rand(1:1000)) for _ in 1:(3 * length(truth) ÷ 2)]
        foreach(e -> e.dataset = rand(1:10), poor)
        among = typeof(smld)([smld.emitters; poor], smld.camera, smld.n_frames, smld.n_datasets, smld.metadata)
        (corrected, _) = driftcorrect(among; quality = :joint)
        @test maximum(left(corrected, truth)) < 0.005         # of the molecules, which come first
    end
end

@testset "Linking in depth takes memory in proportion to the localizations" begin
    function memory(n)
        side = sqrt(n / 50)                                   # as many localizations per area
        at = [(side * rand(), side * rand(), rand()) for _ in 1:n]
        return @allocated DC._link_depths!(zeros(4, 3), ones(Int, 4), at, rand(1:4, n))
    end
    memory(100)
    @test memory(20_000) < 15 * memory(2_000)
end

@testset "No search for beads where nothing can be one" begin
    # the correlations of a field of 40 μm take 100 MB for each pair of datasets; 1200 pairs of sparse datasets took minutes
    molecules(d) = BasicSMLD([Emitter2DFit{Float64}(40 * rand(), 40 * rand(), 1000.0, 0.0, 0.01, 0.01, 1.0, 0.0; σ_xy = 0.0, frame, dataset = d) for frame in 1:100],
        IdealCamera(1:400, 1:400, 0.1), 100, 2, Dict{String,Any}())
    (one, other) = (molecules(1), molecules(2))
    @test DC._shift_on_beads(one, other, 2) === nothing
    @test (@allocated DC._shift_on_beads(one, other, 2)) < 10_000_000
end

@testset "Datasets stay where they were where the data show no other place" begin
    # the stage was put back to about 7 nm, and 40 localizations a dataset hardly return: each finds a chance match up to micrometers away
    for seed in 1:3
        (smld, truth) = first_of_blinks(drifting(seed; ndatasets = 20, density = 12.0, k_on = 0.0008, shift = 0.007, travel = 0.005)...)
        (corrected, info) = driftcorrect(smld; quality = :joint)
        @test maximum(left(corrected, truth)) < 1.1 * maximum(left(smld, truth))
        @test maximum(d -> hypot((d.dm .- info.model.inter[1].dm)...), info.model.inter) < 0.060
    end
    # and where they show it, jumps of 100 nm are found
    (smld, truth) = drifting(4; ndatasets = 10, k_on = 0.04, shift = 0.1)
    @test maximum(left(driftcorrect(smld; quality = :joint)[1], truth)) < 0.006
end

@testset "Chunks of the length that the data ask for" begin
    # a stage that settles by 1 μm: chunks, although 400 localizations in 1000 frames are few
    (smld, truth) = first_of_blinks(drifting(5; ndatasets = 1, nframes = 10_000, density = 2.0, k_on = 0.04, shift = 0.0, travel = 0.0)...)
    foreach(e -> (e.x += 0.8 * (1 - exp(-e.frame / 2000)); e.y -= 0.6 * (1 - exp(-e.frame / 2000))), smld.emitters)
    (corrected, info) = driftcorrect(smld; quality = :joint, dataset_mode = :continuous)
    @test info.chunk_frames in (1000, 2000)
    @test info.n_chunks == 0
    @test info.model.ndatasets == 10_000 ÷ info.chunk_frames
    @test maximum(left(corrected, truth)) < 0.003
    # the drift found corrects other localizations, whole datasets as they are
    @test all(hypot(a.x - b.x, a.y - b.y) < 1e-9 && a.frame == b.frame && a.dataset == b.dataset
              for (a, b) in zip(DC.correctdrift(smld, info).emitters, corrected.emitters))
    short = typeof(smld)(smld.emitters[1:10], smld.camera, 1000, 1, smld.metadata)
    @test_throws "these localizations have" DC.correctdrift(short, info)

    # chunks of fewer localizations than a time slice needs are checked all the same
    (few, truth) = first_of_blinks(drifting(5; ndatasets = 1, nframes = 10_000, density = 0.5, k_on = 0.04, shift = 0.0, travel = 0.0)...)
    foreach(e -> (e.x += 0.8 * (1 - exp(-e.frame / 2000)); e.y -= 0.6 * (1 - exp(-e.frame / 2000))), few.emitters)
    (corrected, info) = @test_logs min_level = Base.CoreLogging.Warn driftcorrect(few; quality = :joint, dataset_mode = :continuous)
    @test length(few.emitters) < 200 * info.model.ndatasets
    @test length(info.slices) >= 2
    @test maximum(left(corrected, truth)) < 0.006

    # long datasets 300 nm apart with few localizations: hardly a chunk of them would find its place
    (smld, truth) = first_of_blinks(drifting(6; ndatasets = 10, nframes = 20_000, density = 16.0, k_on = 0.0005, shift = 0.3, travel = 0.02)...)
    (corrected, info) = @test_logs min_level = Base.CoreLogging.Warn driftcorrect(smld; quality = :joint)
    @test (info.chunk_frames, info.n_chunks, info.model.ndatasets) == (0, 0, 10)
    @test maximum(left(corrected, truth)) < 0.005
    # so its result can be continued, one in chunks not
    (again, _) = driftcorrect(smld, info; max_iterations = 1)
    @test length(again.emitters) == length(smld.emitters)
    (_, cut) = driftcorrect(smld; quality = :joint, n_chunks = 2)
    @test (cut.chunk_frames, cut.n_chunks, cut.model.ndatasets) == (0, 2, 20)
    @test_throws "warm_start=info.model" driftcorrect(smld, cut)

    # a stage that settles at the start of each dataset, and one dataset of few localizations; one precise localization can pass for a bead
    (smld, _) = first_of_blinks(drifting(7; ndatasets = 4, nframes = 6000, density = 1.5, k_on = 0.04)...)
    foreach(e -> e.x += 0.5 * (1 - exp(-e.frame / 1000)), smld.emitters)
    seen = findall(e -> e.dataset == 3, smld.emitters)
    smld = DC.filter_emitters(smld, setdiff(eachindex(smld.emitters), setdiff(seen, seen[round.(Int, range(1, length(seen), 60))])))
    push!(smld.emitters, Emitter2DFit{Float64}(0.5, 0.5, 1000.0, 0.0, 0.0005, 0.0005, 1.0, 0.0; σ_xy = 0.0, frame = 3, dataset = 1))
    fit(_, n) = DC._fit_drift(smld, DriftConfig(quality = :joint), trues(length(smld.emitters)), 0, n)
    @test !fit(0, 3).only_beads
    @test DC._likeliest_fit(smld, trues(length(smld.emitters)), fit).n_chunks in (3, 6)
    # but no length in which that dataset loses its place, though all others gain
    lose(_, n) = (f = fit(0, n); n > 1 && foreach(c -> f.driftmodel.inter[c].dm[1] += 0.4, 2n+1:3n); f)
    @test DC._likeliest_fit(smld, trues(length(smld.emitters)), lose).n_chunks == 0

    # many localizations: chunks of 1000 frames at once
    many = BasicSMLD([Emitter2DFit{Float64}(1.0, 1.0, 1.0, 0.0, 0.01, 0.01, 1.0, 0.0; σ_xy = 0.0, frame = f, dataset = 1) for f in repeat(1:5000, 4)],
        IdealCamera(1:64, 1:64, 0.1), 5000, 1, Dict{String,Any}())
    tried = Int[]
    DC._likeliest_fit(many, trues(20_000), (_, n) -> push!(tried, n))
    @test tried == [5]
end

@testset "Beads joined over a whole dataset are not cut, $dataset_mode" for dataset_mode in (:registered, :continuous)
    # datasets of 8000 frames that share only three such beads, which have one place for all chunks of a dataset
    Random.seed!(6)
    offsets = dataset_mode == :registered ? [(0.0, 0.0), (0.12, -0.07), (-0.05, 0.16)] : [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]
    emitters = Emitter2DFit{Float64}[]
    for (d, (u, v)) in enumerate(offsets)
        append!(emitters, [Emitter2DFit{Float64}(x + u, y + v, 1000.0, 0.0, 0.0003, 0.0003, 1.0, 0.0; σ_xy = 0.0, frame = 1, dataset = d) for (x, y) in [(2.0, 3.0), (5.0, 1.5), (3.5, 5.0)]])
        for _ in 1:300                 # molecules of this dataset alone, each seen three times
            (x, y) = 1 .+ 4.4 .* (rand(), rand())
            append!(emitters, [Emitter2DFit{Float64}(x + u + 0.1 * (f / 8000 - 0.5) + 0.01 * randn(), y + v + 0.01 * randn(), 1000.0, 0.0, 0.01, 0.01, 1.0, 0.0; σ_xy = 0.0, frame = f, dataset = d) for f in rand(1:8000, 3)])
        end
    end
    smld = BasicSMLD(emitters, IdealCamera(1:64, 1:64, 0.1), 8000, 3, Dict{String,Any}())
    placed(info) = info.model.ndatasets == 3 && all(d -> hypot((info.model.inter[d].dm .- info.model.inter[1].dm .- offsets[d])...) < 0.004, 1:3)
    (_, info) = driftcorrect(smld; quality = :joint, dataset_mode)
    @test placed(info)
    # also where chunks were asked for, and the user is told
    (_, info) = @test_logs (:warn, r"fitted whole, not in chunks") match_mode = :any driftcorrect(smld; quality = :joint, dataset_mode, chunk_frames = 2000)
    @test placed(info)
end

"A caller of which the compiler knows neither the type of the data nor the keywords, as a wrapper that reads files."
several(makes; qualities = (:joint,), kw...) = [(smld = make(); map(quality -> driftcorrect(smld; quality, kw...), qualities)) for make in makes]

@testset "The compiler is soon done" begin
    (smld, _) = drifting(1; ndatasets = 2)
    @test Base.return_types(driftcorrect, (typeof(smld), DriftConfig)) == [Tuple{typeof(smld), DriftInfo{DC.LegendrePolynomial}}]
    # it looked into the joint fit for all types of data that there could be, for many minutes; now 5 s
    @test (@elapsed precompile(several, (Vector{Function},))) < 60
end

@testset "Settings" begin
    (smld, truth) = drifting(1; ndatasets = 3)
    (_, first_fit) = driftcorrect(smld; quality = :joint)
    (warm, _) = driftcorrect(smld; quality = :joint, warm_start = first_fit.model)
    @test maximum(left(warm, truth)) < 0.003
    (_, shifts_only) = driftcorrect(smld; quality = :joint, degree = 0)
    @test all(d -> all(p -> isempty(p.coefficients), d.dm), shifts_only.model.intra)
    @test_throws "Use :fft, :singlepass, :iterative, or :joint" driftcorrect(smld; quality = :together)
    one = DC.filter_emitters(smld, 1:1)
    (alone, _) = @test_logs min_level = Base.CoreLogging.Error driftcorrect(one; quality = :joint)
    @test alone.emitters[1].x ≈ one.emitters[1].x
end
