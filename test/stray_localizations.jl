# Localizations with no real neighbor (false detections, molecules seen once) among sites seen many
# times. Before 0.2.11 the fit within a dataset left out each localization's own term, so such a
# localization pulled the drift toward the nearest site, the harder the farther away it was, and the
# lowest cost was at a wrong drift.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

# 2,000 frames of 10 × 10 μm: about ten sites visited about 60 times each, and molecules seen about
# once, most of them in a single frame, all with the same straight drift.
function sites_and_strays(seed; drift = (0.13, -0.10))
    Random.seed!(seed)
    camera = IdealCamera(1:100, 1:100, 0.1)
    config(density) = StaticSMLMConfig(; density, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
        nframes = 2000, framerate = 50.0, ndims = 2)
    single = Nmer2D(n = 1, d = 0.0)
    (sites, _) = simulate(config(0.1); pattern = single, camera,
        molecule = GenericFluor(photons = 1.0e5, k_on = 1.5, k_off = 200.0))
    (strays, _) = simulate(config(0.5); pattern = single, camera,
        molecule = GenericFluor(photons = 1.0e5, k_on = 0.025, k_off = 200.0))
    s = BasicSMLD(vcat(sites.emitters, strays.emitters), camera, 2000, 1, Dict{String, Any}())
    truth = DC.LegendrePolynomial(s; degree = 1)
    for d in 1:2
        truth.intra[1].dm[d].coefficients .= drift[d] / 2
    end
    return DC.applydrift(s, truth), truth
end

@testset "Straight drift among sites seen many times and stray localizations" begin
    for seed in 1:6
        s, truth = sites_and_strays(seed)
        (_, info) = driftcorrect(s; degree = 1)
        span(m) = [2 * m.intra[1].dm[d].coefficients[1] for d in 1:2]
        @test span(info.model) ≈ span(truth) atol = 0.006
    end
end

@testset "The same input gives the same answer" begin
    s, _ = sites_and_strays(1)
    for kw in ((; degree = 1), (; dataset_mode = :continuous, chunk_frames = 1000, quality = :iterative))
        ((a, i), (b, j)) = [driftcorrect(s; kw...) for _ in 1:2]
        @test all(e.x === f.x && e.y === f.y for (e, f) in zip(a.emitters, b.emitters))
        @test i.entropy === j.entropy
    end
end
