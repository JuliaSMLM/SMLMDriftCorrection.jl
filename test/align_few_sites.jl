# align_smld on channels that share few sites, and bright spots only one of them has: a bright spot fills several bins to
# the cap of 4, and with 10 shared sites or fewer its correlation could outweigh theirs (micrometers off, without a word).
# And on channels that share a few beads and have many molecules of their own, where counting sites alone misleads.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection

include("points_smld.jl")

const CAMERA = IdealCamera(1:128, 1:128, 0.1)

# Two channels of `shared` sites seen about five times each and `beads` seen about 300 times; each has `spots` bright spots,
# as bright as a bead, and `own` sites of its own; the second is moved by `offset`
function channels(seed; shared = 0, beads = 0, spots = 0, own = 0, offset = (0.06, -0.04))
    Random.seed!(seed)
    place() = (1 + 10.8 * rand(), 1 + 10.8 * rand())
    common = vcat([place() for _ in 1:shared], [p for _ in 1:beads for p in fill(place(), 60)])
    function image(shift)
        places = vcat(common, [place() for _ in 1:own], [p for _ in 1:spots for p in fill(place(), 60)])
        fluorophores = [Emitter2DFit{Float64}(p..., 1.0, 0.0, 0.0, 0.0, 0.0, 0.0; σ_xy = 0.0, track_id = i) for (i, p) in enumerate(places)]
        (s, _) = simulate(StaticSMLMConfig(σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 500, framerate = 50.0);
            starting_conditions = fluorophores, molecule = GenericFluor(photons = 5000.0, k_off = 50.0, k_on = 0.5), camera = CAMERA)
        for e in s.emitters
            e.x += shift[1]
            e.y += shift[2]
        end
        return s
    end
    return [image((0.0, 0.0)), image(offset)]
end

function found(smlds, method)
    logger = Test.TestLogger(; min_level = Logging.Warn)
    (_, info) = with_logger(() -> align_smld(smlds; method), logger)
    return info.shifts[2], [string(l.message) for l in logger.logs]
end
right(shift, offset = (0.06, -0.04)) = hypot((shift .- offset)...) < 0.030

@testset "Ten shared sites and a bright spot in each channel, $method" for method in (:entropy, :fft)
    results = [(found(channels(seed; shared = 10, spots = 1, offset), method)..., offset) for seed in 1:12, offset in ((0.06, -0.04), (0.4, 0.3))]
    @test count(right(shift, offset) for (shift, _, offset) in results) >= 22        # of 24; 5 before
    @test all(right(shift, offset) || length(warnings) == 1 for (shift, warnings, offset) in results)
    @test count(right(shift, offset) && !isempty(warnings) for (shift, warnings, offset) in results) <= 2
end

@testset "Too few shared sites to tell: right, or a warning, $method" for method in (:entropy, :fft)
    for seed in 1:12
        (shift, warnings) = found(channels(seed; shared = 4, spots = 1), method)
        @test right(shift) || length(warnings) == 1
        # no site in common
        @test length(found(channels(seed; own = 10), method)[2]) == 1
    end
end

@testset "A few shared beads among many molecules of each channel's own" begin
    # By chance another shift brings more sites together than the beads are; the beads decide
    for seed in 1:12
        @test right(found(channels(seed; beads = 5, own = 1000, offset = (0.4, 0.3)), :fft)[1], (0.4, 0.3))
    end
    @test right(found(channels(1; beads = 5, own = 500), :entropy)[1])
end

@testset "Precise beads, seen in every frame, among molecules of each channel's own" begin
    # A bead fills few bins when it is precise, so a cap on the bins makes it weigh no more than a molecule
    camera = IdealCamera(1:256, 1:256, 0.1)
    bead = GenericFluor(photons = 53000.0, k_off = 1e-3, k_on = 1e3)        # 4 nm in each frame
    place() = (1 + 23.6 * rand(), 1 + 23.6 * rand())
    function image(places, molecule, nframes)
        fluorophores = [Emitter2DFit{Float64}(p..., 1.0, 0.0, 0.0, 0.0, 0.0, 0.0; σ_xy = 0.0, track_id = i) for (i, p) in enumerate(places)]
        config = StaticSMLMConfig(σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = nframes, framerate = 50.0)
        return simulate(config; starting_conditions = fluorophores, molecule, camera)[1].emitters
    end
    function pair(seed; beads, own, spots = 0, offset = (0.11, -0.08))
        Random.seed!(seed)
        common = [place() for _ in 1:beads]
        (a, b) = [vcat(image(vcat(common, [place() for _ in 1:spots]), bead, 500),
                       image([place() for _ in 1:own], GenericFluor(photons = 5000.0, k_off = 50.0, k_on = 0.5), 500)) for _ in 1:2]
        for e in b
            e.x += offset[1]
            e.y += offset[2]
        end
        return [BasicSMLD(e, camera, 500, 1, Dict{String,Any}()) for e in (a, b)]
    end
    near(result) = right(result[1], (0.11, -0.08))
    for method in (:fft, :entropy), (beads, own, spots, pairs) in ((3, 1000, 0, 4), (5, 2000, 0, 4), (5, 2000, 2, 4), (10, 5000, 0, 2))
        results = [found(pair(seed; beads, own, spots), method) for seed in 1:pairs]
        @test all(near, results)
        @test all(isempty(last(result)) for result in results)
    end
    # one bead is found, but nothing in the data tells it from two spots that are not the same: a warning
    single = found(pair(1; beads = 1, own = 500), :fft)
    @test near(single)
    @test length(single[2]) == 1
end

@testset "Many molecules and none in common" begin
    for seed in 1:6
        @test occursin("than chance does", only(found(channels(seed; own = 200), :fft)[2]))
    end
end

@testset "An offset over 5 μm is reported only where it puts more sites on the reference" begin
    # the two bright spots, more than 5 μm apart, win the capped correlation; the ten shared sites decide
    seeds = filter(1:60) do seed
        (a, b) = channels(seed; shared = 10, spots = 1)
        seed_shift = DC._align_seed(a, b, DC._shared_sites(a, b, DC._site_weights(a), 2), 0.05; limit = 5.0)
        maximum(abs, DC.findshift(a, b; histbinsize = 0.05, maxcount = 4)) > 5 && right(seed_shift.shift)
    end
    @test length(seeds) >= 3
    for seed in first(seeds, 3)
        (shift, warnings) = found(channels(seed; shared = 10, spots = 1), :entropy)
        @test right(shift)
        @test isempty(warnings)
    end
end

@testset "Six shared sites, seen twice in the second channel, and a spot in each" begin
    shared = [(3.6 + 0.1i, 1 + 0.1i^2) for i in 0:5]
    first_channel = points_smld([vcat(shared, fill((0.8, 5.3), 4))]; σ = 0.010)
    second_channel = points_smld([vcat(shared, shared, fill((3.8, 5.3), 4))]; σ = 0.010)
    for method in (:entropy, :fft)
        @test found([first_channel, second_channel], method)[1] ≈ [0.0, 0.0] atol = 0.005
    end
end
