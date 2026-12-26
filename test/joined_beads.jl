# Data whose blinks were joined over frames before the drift correction or the alignment, as SMLMFrameConnection does it: a
# bead that is always on is then one localization in a dataset or channel, no brighter in a histogram than a molecule, and
# has the number of its first frame. Its small uncertainty still tells it from a molecule.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection
const CAMERA = IdealCamera(1:128, 1:128, 0.1)
const BEAD = GenericFluor(photons = 53000.0, k_off = 1e-3, k_on = 1e3)
const MOLECULE = GenericFluor(photons = 5000.0, k_off = 50.0, k_on = 0.5)
const OFFSETS = [(0.0, 0.0), (0.12, -0.07), (-0.05, 0.16), (0.30, 0.22)]
const DRIFTS = [(0.03, 0.0), (-0.04, 0.02), (0.0, -0.05), (0.02, 0.04)]        # μm over a dataset

place() = (1 + 10.8 * rand(), 1 + 10.8 * rand())

"The localizations of each blink of `emitters` (one molecule, at most 5 frames missed) as one, with the frame of the first."
function joined(emitters)
    blinks = Vector{eltype(emitters)}[]
    for e in sort(emitters; by = e -> (e.track_id, e.frame))
        if !isempty(blinks) && last(last(blinks)).track_id == e.track_id && e.frame - last(last(blinks)).frame <= 6
            push!(last(blinks), e)
        else
            push!(blinks, [e])
        end
    end
    return map(blinks) do blink
        (one, wx, wy) = (deepcopy(first(blink)), [1 / e.σ_x^2 for e in blink], [1 / e.σ_y^2 for e in blink])
        one.x = sum(wx .* [e.x for e in blink]) / sum(wx)
        one.y = sum(wy .* [e.y for e in blink]) / sum(wy)
        one.σ_x = 1 / sqrt(sum(wx))
        one.σ_y = 1 / sqrt(sum(wy))
        return one
    end
end

"One dataset: molecules of its own and `beads`, moved by `offset` and by `drift` over its 500 frames; blinks joined."
function image(beads, molecules; offset = (0.0, 0.0), drift = (0.0, 0.0), dataset = 1)
    emitters = Emitter2DFit{Float64}[]
    for (places, molecule) in ((beads, BEAD), (molecules, MOLECULE))
        isempty(places) && continue
        fluorophores = [Emitter2DFit{Float64}(p..., 1.0, 0.0, 0.0, 0.0, 0.0, 0.0; σ_xy = 0.0, track_id = i) for (i, p) in enumerate(places)]
        config = StaticSMLMConfig(σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 500, framerate = 50.0)
        found = simulate(config; starting_conditions = fluorophores, molecule, camera = CAMERA)[1].emitters
        for e in found
            e.dataset = dataset
            e.x += offset[1] + drift[1] * (e.frame / 500 - 0.5)
            e.y += offset[2] + drift[2] * (e.frame / 500 - 0.5)
        end
        append!(emitters, joined(found))
    end
    return emitters
end

function datasets(seed; beads = 0, own = 0, spots = 0, shared = 0)
    Random.seed!(seed)
    (common, returning) = ([place() for _ in 1:beads], [place() for _ in 1:shared])
    emitters = reduce(vcat, [image(vcat(common, [place() for _ in 1:spots]), vcat(returning, [place() for _ in 1:own]);
                                   offset = OFFSETS[d], drift = DRIFTS[d], dataset = d) for d in 1:4])
    return BasicSMLD(emitters, CAMERA, 500, 4, Dict{String,Any}())
end

function corrected(smld; kw...)
    logger = Test.TestLogger(; min_level = Logging.Warn)
    (_, info) = with_logger(() -> driftcorrect(smld; degree = 1, kw...), logger)
    shifts = [d.dm .- info.model.inter[1].dm for d in info.model.inter]
    worst = maximum(hypot((shift .- offset)...) for (shift, offset) in zip(shifts, OFFSETS))
    return worst, count(l -> occursin("of the other datasets than chance does", string(l.message)), logger.logs)
end

@testset "Datasets that share only joined beads, $quality" for quality in (:singlepass, :iterative, :fft)
    for (seed, beads) in ((1, 3), (2, 5), (3, 10))
        (worst, warnings) = corrected(datasets(seed; beads, own = 500); quality)
        @test worst < 0.010                  # hundreds of nm before, with a warning
        @test warnings == 0
    end
end

@testset "Joined blinks: a warning where nothing is shared, none where molecules return" begin
    for quality in (:singlepass, :fft)
        @test corrected(datasets(4; own = 300, spots = 5); quality)[2] == 1        # bright spots of each dataset's own are no evidence
        (worst, warnings) = corrected(datasets(5; shared = 300, own = 100, spots = 2); quality)
        @test worst < 0.030
        @test warnings == 0
    end
end

@testset "Channels that share only joined beads, $method" for method in (:entropy, :fft)
    offset = (0.11, -0.08)
    function shift_and_warnings(; beads, spots = 0)
        common = [place() for _ in 1:beads]
        (a, b) = [BasicSMLD(image(vcat(common, [place() for _ in 1:spots]), [place() for _ in 1:1000]; offset = o), CAMERA, 500, 1, Dict{String,Any}())
                  for o in ((0.0, 0.0), offset)]
        logger = Test.TestLogger(; min_level = Logging.Warn)
        (_, info) = with_logger(() -> align_smld([a, b]; method), logger)
        return hypot((info.shifts[2] .- offset)...), length(logger.logs)
    end
    Random.seed!(1)
    for beads in (3, 5, 10), spots in (0, 2)
        (off, warnings) = shift_and_warnings(; beads, spots)
        @test off < 0.015
        @test warnings == 0
    end
    @test shift_and_warnings(; beads = 0, spots = 5)[2] == 1
end

@testset "A joined bead is corrected for the drift of all its frames" begin
    e = Emitter2DFit{Float64}(5.0, 5.0, 1.0, 0.0, 0.001, 0.001, 1.0, 0.0; σ_xy = 0.0, frame = 1, dataset = 1)
    smld = BasicSMLD([e], CAMERA, 101, 1, Dict{String,Any}())
    model = DC.LegendrePolynomial(smld; degree = 1)
    model.intra[1].dm[1].coefficients[1] = 0.05                    # from -50 to 50 nm
    at(worth) = only(DC._whole_span(smld, [1], [worth], model.intra).emitters).x
    @test at(1.0) ≈ 5.0
    @test at(1000.0) ≈ 5.0 - 0.05 atol = 1e-6                      # on in every frame: the mean drift is zero, that of frame 1 was added
    @test 5.0 - 0.05 < at(50.0) < 5.0
    @test DC._whole_span(smld, [1], [1000.0], nothing).emitters[1].x == 5.0
    @test e.x == 5.0
end
