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
