# Registered datasets that share only a few beads, seen in every frame, while the molecules of one do not return in another:
# chance brings more molecules together under some shift than there are beads, so the overlap of all localizations misleads.
# And datasets that share nothing: no shift can be right, and a warning says so.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const CAMERA = IdealCamera(1:128, 1:128, 0.1)
const OFFSETS = [(0.0, 0.0), (0.12, -0.07), (-0.05, 0.16), (0.30, 0.22)]

function datasets(seed; beads, own)
    Random.seed!(seed)
    place() = (1 + 10.8 * rand(), 1 + 10.8 * rand())
    function image(places, molecule)
        isempty(places) && return Emitter2DFit{Float64}[]
        fluorophores = [Emitter2DFit{Float64}(p..., 1.0, 0.0, 0.0, 0.0, 0.0, 0.0; σ_xy = 0.0, track_id = i) for (i, p) in enumerate(places)]
        config = StaticSMLMConfig(σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 500, framerate = 50.0)
        return simulate(config; starting_conditions = fluorophores, molecule, camera = CAMERA)[1].emitters
    end
    common = [place() for _ in 1:beads]
    emitters = Emitter2DFit{Float64}[]
    for (dataset, offset) in enumerate(OFFSETS)
        here = vcat(image(common, GenericFluor(photons = 53000.0, k_off = 1e-3, k_on = 1e3)),
                    image([place() for _ in 1:own], GenericFluor(photons = 5000.0, k_off = 50.0, k_on = 0.5)))
        for e in here
            e.dataset = dataset
            e.x += offset[1]
            e.y += offset[2]
        end
        append!(emitters, here)
    end
    return BasicSMLD(emitters, CAMERA, 500, length(OFFSETS), Dict{String,Any}())
end

function corrected(smld; kw...)
    logger = Test.TestLogger(; min_level = Logging.Warn)
    (_, info) = with_logger(() -> driftcorrect(smld; degree = 1, kw...), logger)
    shifts = [d.dm .- info.model.inter[1].dm for d in info.model.inter]
    worst = maximum(hypot((shift .- offset)...) for (shift, offset) in zip(shifts, OFFSETS))
    return worst, count(l -> occursin("of the other datasets than chance does", string(l.message)), logger.logs)
end

@testset "Datasets that share only beads, $quality" for quality in (:singlepass, :iterative, :fft, :joint)
    for (seed, beads) in ((1, 3), (2, 5), (3, 10))
        (worst, warnings) = corrected(datasets(seed; beads, own = 500); quality)
        @test worst < 0.030                  # hundreds of nm before
        @test warnings == 0
    end
end

@testset "Datasets that share nothing" begin
    for quality in (:singlepass, :fft, :joint)
        @test corrected(datasets(4; beads = 0, own = 300); quality)[2] == 1
    end
end

@testset "The warning names every dataset in doubt, each time" begin
    # The threads each write the answer for one dataset; of the writes to a BitVector some were lost. Small datasets end
    # together, so with 4 threads that showed in about one of 100 calls
    Random.seed!(1)
    emitters = [Emitter2DFit{Float64}(1 + 10.8 * rand(), 1 + 10.8 * rand(), 1000.0, 0.0, 0.01, 0.01, 0.0, 0.0; σ_xy = 0.0, dataset = d) for d in 1:12 for _ in 1:30]
    smld = BasicSMLD(emitters, CAMERA, 500, 12, Dict{String,Any}())
    function names_all()
        logger = Test.TestLogger(; min_level = Logging.Warn)
        with_logger(() -> SMLMDriftCorrection._warn_apart(smld, fill(false, 12)), logger)
        return length(logger.logs) == 1 && occursin("12 of 12 datasets (the first: dataset 1)", string(logger.logs[1].message))
    end
    @test count(names_all() for _ in 1:3000) == 3000
end
