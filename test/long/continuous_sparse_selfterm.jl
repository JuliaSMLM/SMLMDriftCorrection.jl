# Continuous chunked :iterative on sparse one-burst data, end to end (moved from Core; the Core
# test "Merged-cloud intra cost equals the self-inclusive sum" pins the merged-cloud loops).
using Test, SMLMDriftCorrection, SMLMSim, Random

@testset "Continuous chunked :iterative on sparse one-burst data" begin
    # Three chunks of 2000 frames and a smooth known drift through driftcorrect, which runs the
    # merged-cloud intra fit (the per-chunk fits of the Core tests do not). Without the self term the
    # residual was 618 nm.
    Random.seed!(1001)
    (s0, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
            nframes = 6000, framerate = 50.0, ndims = 2, zrange = [-0.4, 0.4]);
        pattern = Nmer2D(n = 1, d = 0.0),
        molecule = GenericFluor(; photons = 3000.0, k_on = 0.01, k_off = 10.0),
        camera = IdealCamera(1:128, 1:128, 0.125))
    s = deepcopy(s0)
    nf = s.n_frames
    for e in s.emitters
        t = (e.frame - 1) / (nf - 1)
        e.x += 0.10 * t + 0.03 * sin(2π * 0.7 * t)
        e.y += -0.06 * t + 0.04 * t^2 + 0.02 * sin(2π * 1.1 * t)
    end
    (sc, _) = driftcorrect(s; dataset_mode = :continuous, chunk_frames = 2000, quality = :iterative, degree = 2)
    rx = [sc.emitters[i].x - s0.emitters[i].x for i in eachindex(s0.emitters)]
    ry = [sc.emitters[i].y - s0.emitters[i].y for i in eachindex(s0.emitters)]
    avg(v) = sum(v) / length(v)
    rx .-= avg(rx)
    ry .-= avg(ry)
    @test sqrt(avg(rx .^ 2 .+ ry .^ 2)) < 0.015
end
