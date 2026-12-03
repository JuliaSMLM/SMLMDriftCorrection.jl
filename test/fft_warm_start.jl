# :fft with a warm start: the shifts are measured on positions the warm start's intra polynomials
# have corrected, as the output applies them, and the stage-move diagnostic reads the input.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

em(x, y, f, d; σ = 0.010) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
smld_of(em, nf, nd) = BasicSMLD(em, IdealCamera(1:128, 1:128, 0.1), nf, nd, Dict{String, Any}())

@testset ":fft with a warm start measures the shifts on intra-corrected positions" begin
    # 40 sites seen at frame 1 in dataset 1 and frame 100 in dataset 2, displaced by a linear drift
    # of -0.1 and +0.1 μm there (x coefficient 0.1 μm on P1 in both datasets). A warm model holding
    # that drift aligns them; :fft measured the 0.2 μm on raw positions as a shift and applied the
    # drift too, leaving the datasets 0.2 μm apart.
    rng = MersenneTwister(4)
    sites = [(0.5 + 4rand(rng), 0.5 + 4rand(rng)) for _ in 1:40]
    s = smld_of([[em(x - 0.1, y, 1, 1) for (x, y) in sites]; [em(x + 0.1, y, 100, 2) for (x, y) in sites]], 100, 2)
    w = DC.LegendrePolynomial(s; degree = 1)
    for d in 1:2
        w.intra[d].dm[1].coefficients .= [0.1]
    end
    (c, info) = driftcorrect(s; quality = :fft, warm_start = w)
    @test abs(info.model.inter[2].dm[1] - info.model.inter[1].dm[1]) < 0.01
    xs(d) = sort([e.x for e in c.emitters if e.dataset == d])
    @test maximum(abs.(xs(2) .- xs(1))) < 0.02
end

@testset ":fft with a warm start reports a dropped shift over 5 μm" begin
    # The same 40 sites in two datasets 5.3 μm apart (a stage move), seen at frame 1 and frame 100
    # under a linear x drift of -0.3 and +0.3 μm there, which a warm model holds. The 5.3 μm
    # cross-correlation is dropped and must be reported. The diagnostic applies the intra
    # polynomials itself, so it reads the input: given the positions :fft had already corrected,
    # it corrected them twice, the datasets lay 4.7 μm apart, and nothing was reported.
    rng = MersenneTwister(8)
    sites = [(0.5 + 4rand(rng), 0.5 + 4rand(rng)) for _ in 1:40]
    s = smld_of([[em(x - 0.3, y, 1, 1) for (x, y) in sites]; [em(x + 5.3 + 0.3, y, 100, 2) for (x, y) in sites]], 100, 2)
    w = DC.LegendrePolynomial(s; degree = 1)
    for d in 1:2
        w.intra[d].dm[1].coefficients .= [0.3]
    end
    (_, info) = @test_logs (:warn, r"dataset 2: a cross-correlation shift") match_mode = :any driftcorrect(s;
        quality = :fft, warm_start = w)
    @test abs(info.model.inter[2].dm[1] - info.model.inter[1].dm[1]) < 5.0
end

@testset ":fft with a continuous-mode warm model measures against dataset 1's corrected positions" begin
    # A continuous-mode model has a nonzero first inter shift (`_normalize_continuous!` sets it to
    # -intra[1](1)). Every :fft pass measures against dataset 1 without that shift, while the
    # output subtracts it from dataset 1, so chunk 1 ended that far from the rest. One simulated
    # acquisition of 4000 frames in four chunks, the warm model fitted on another with 0.77 times
    # its drift: the largest per-chunk offset from truth (global mean removed) must stay small.
    function acquisition(seed, amp)
        Random.seed!(seed)
        (s0, _) = simulate(StaticSMLMConfig(; density = 2.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
                nframes = 4000, framerate = 50.0, ndims = 2, zrange = [-0.4, 0.4]);
            pattern = Nmer2D(n = 1, d = 0.0), molecule = GenericFluor(; photons = 3000.0, k_on = 0.2, k_off = 10.0),
            camera = IdealCamera(1:64, 1:64, 0.125))
        s = deepcopy(s0)
        for e in s.emitters
            t = (e.frame - 1) / 3999
            e.x += amp * (0.10 * t + 0.03 * sin(2π * 0.7 * t))
            e.y += amp * (-0.06 * t + 0.04 * t^2 + 0.02 * sin(2π * 1.1 * t))
        end
        return s0, s
    end
    kw = (; dataset_mode = :continuous, chunk_frames = 1000)
    (_, sa) = acquisition(1, 1.0)
    (s0b, sb) = acquisition(101, 1.3)
    (_, ia) = driftcorrect(sa; kw..., degree = 2)
    @test hypot(ia.model.inter[1].dm...) > 0.01
    (c, _) = driftcorrect(sb; kw..., quality = :fft, warm_start = ia.model)
    rx = [c.emitters[i].x - s0b.emitters[i].x for i in eachindex(c.emitters)]
    ry = [c.emitters[i].y - s0b.emitters[i].y for i in eachindex(c.emitters)]
    mean(v) = sum(v) / length(v)
    rx .-= mean(rx); ry .-= mean(ry)
    chunk = [(e.frame - 1) ÷ 1000 + 1 for e in sb.emitters]
    worst = maximum(hypot(mean(rx[chunk .== k]), mean(ry[chunk .== k])) for k in 1:4)
    @test worst < 0.003
end
