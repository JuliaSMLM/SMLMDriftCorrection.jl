# align_smld on channels whose cameras differ: the second sees a part of the field of the first, or has another pixel size.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

@testset "Channels on two cameras" begin
    Random.seed!(3)
    full = IdealCamera(1:128, 1:128, 0.1)
    config = StaticSMLMConfig(density = 10.0, σ_psf = 0.13, minphotons = 50, ndatasets = 2, nframes = 500, framerate = 50.0)
    (movie, _) = simulate(config; pattern = Nmer2D(n = 1, d = 0.0), camera = full,
        molecule = GenericFluor(photons = 5000.0, k_off = 50.0, k_on = 0.5))
    function channel(dataset, camera, shift)
        (x, y) = (camera.pixel_edges_x, camera.pixel_edges_y)
        emitters = [deepcopy(e) for e in movie.emitters if e.dataset == dataset]
        for e in emitters
            e.dataset = 1
            e.x += shift[1]
            e.y += shift[2]
        end
        filter!(e -> x[1] < e.x < x[end] && y[1] < e.y < y[end], emitters)
        return BasicSMLD(emitters, camera, 500, 1, Dict{String,Any}())
    end
    part = IdealCamera(collect(3.2:0.1:9.6), collect(3.2:0.1:9.6))
    beside = IdealCamera(collect(6.4:0.1:19.2), collect(0.0:0.1:12.8))
    calibrated = IdealCamera(1:128, 1:128, 0.1005)
    for (one, other) in ((full, part), (part, full), (full, beside), (full, calibrated)), shift in ((0.08, -0.05), (0.6, 0.4))
        pair = [channel(1, one, (0.0, 0.0)), channel(2, other, shift)]
        for kw in ((method = :fft,), (method = :entropy,), (transform = :affine,))
            (_, info) = @test_logs min_level = Logging.Warn align_smld(pair; kw...)
            @test hypot((info.shifts[2] .- shift)...) < 0.005
        end
    end
end
