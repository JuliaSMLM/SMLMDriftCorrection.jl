# The entropy's own term (see intra_self_term.jl) in the inter refine and in the reported entropy
# (`ub_entropy`: info.entropy, info.history, the :iterative stopping test), and the continuous
# inter penalty weighted against the bounded cost. Before 0.2.11 both left the own term out.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

kl(C, σC, i, j) = size(C, 1) == 2 ?
    DC.divKL_2D(C[1, i], C[2, i], σC[1, i], σC[2, i], C[1, j], C[2, j], σC[1, j], σC[2, j]) :
    DC.divKL_3D(C[1, i], C[2, i], C[3, i], σC[1, i], σC[2, i], σC[3, i],
                C[1, j], C[2, j], C[3, j], σC[1, j], σC[2, j], σC[3, j])

# log((1 + sum over the k nearest other points j of exp(-KL(i || j))) / (k + 1))
function own_term_log(C, σC, i, k)
    d2 = [j == i ? Inf : sum(abs2, C[:, i] .- C[:, j]) for j in axes(C, 2)]
    return log((1 + sum(exp(-kl(C, σC, i, j)) for j in sortperm(d2)[1:k])) / (k + 1))
end

hd(σ) = size(σ, 1) == 2 ? DC.entropy_HD(σ[1, :], σ[2, :]) : DC.entropy_HD(σ[1, :], σ[2, :], σ[3, :])

@testset "Inter cost and ub_entropy equal the self-inclusive sum (2D and 3D)" begin
    rng = MersenneTwister(12)
    for nd in (2, 3)
        Np, Nr, k = 30, 40, 5
        P = rand(rng, nd, Np); R = rand(rng, nd, Nr)
        σP = 0.005 .+ 0.015 .* rand(rng, nd, Np); σR = 0.005 .+ 0.015 .* rand(rng, nd, Nr)
        θ = nd == 2 ? [0.003, -0.002] : [0.003, -0.002, 0.001]
        C = hcat(P .- θ, R); σC = hcat(σP, σR)   # the probe shifted by θ, then the reference

        # inter cost: the probe's terms, neighbors among probe and reference
        expected = hd(σP) - sum(own_term_log(C, σC, i, k) for i in 1:Np) / Np
        rows(A) = [A[d, :] for d in 1:nd]
        got = nd == 2 ?
            DC.costfun_entropy_inter_2D_merged(θ, rows(P)..., rows(σP)..., rows(R)..., rows(σR)..., k,
                                               DC.InterShift(nd)) :
            DC.costfun_entropy_inter_3D_merged(θ, rows(P)..., rows(σP)..., rows(R)..., rows(σR)..., k,
                                               DC.InterShift(nd))
        @test got ≈ expected rtol = 1e-12

        # ub_entropy: every point's term
        expected_ub = hd(σC) - sum(own_term_log(C, σC, i, k) for i in axes(C, 2)) / size(C, 2)
        @test DC.ub_entropy(rows(C)..., rows(σC)...; maxn = k) ≈ expected_ub rtol = 1e-12
    end
end

@testset "Continuous inter refine: the boundary penalty is weighted against the mean cost" begin
    # Two datasets of the same 60 sites, each localized 3 times per dataset with 10 nm precision;
    # dataset 2 is offset by 20 nm in x. The continuous inter refine adds a Gaussian prior on the
    # shift, here centred on 0 with σ = 5 nm (λ = 1/σ² = 4e4 μm⁻²). Counted once against the
    # dataset's 180 localizations (λ/(2N) on the mean cost) it pulls the shift 2.9 nm from the
    # fit to the data alone (18.5 nm, to 15.6 nm); with λ on the mean cost the shift stayed at
    # 0.2 nm.
    rng = MersenneTwister(5)
    sites = [(0.3 + 2.4 * rand(rng), 0.3 + 2.4 * rand(rng)) for _ in 1:60]
    em = [Emitter2DFit{Float64}(x + (d == 2 ? 0.020 : 0.0) + 0.010 * randn(rng), y + 0.010 * randn(rng),
                                1000.0, 10.0, 0.010, 0.010, 0.0, 0.0; σ_xy = 0.0, frame = 1, dataset = d)
          for d in 1:2 for (x, y) in sites for _ in 1:3]
    s = BasicSMLD(em, IdealCamera(1:32, 1:32, 0.1), 10, 2, Dict{String, Any}())
    data_only = DC.LegendrePolynomial(s; degree = 1)
    DC.findinter!(data_only, s, 2, [1], 100; cc_init = false)
    model = DC.LegendrePolynomial(s; degree = 1)
    DC.findinter!(model, s, 2, [1], 100; regularization_target = [0.0, 0.0],
                  regularization_lambda = 4e4, cc_init = false)
    @test data_only.inter[2].dm[1] ≈ 0.020 atol = 0.003
    @test model.inter[2].dm[1] > 0.012
    @test abs(model.inter[2].dm[1] - data_only.inter[2].dm[1]) < 0.004
end

@testset ":iterative progress is measured on the drift-dependent entropy" begin
    # entropy_HD summed over 1e5 localizations of 10 nm precision is about -3e5 nats; the mean
    # neighbor term is between 0 and log(k + 1). Relative to the whole entropy a pass that lowers
    # the neighbor term by 0.5% looked like 3e-8 (a plateau), so :iterative stopped after its
    # second pass.
    c = -3.0e5
    @test DC._entropy_progress(c + 2.0, c + 1.99, c) ≈ 0.005
    @test DC._entropy_progress(c + 2.0, c + 2.01, c) < 0
end

@testset ":iterative runs while passes lower the entropy, and keeps only those" begin
    # Three registered datasets. Sparse (about 140 localizations): the first pass raised the
    # entropy, and before 0.2.11 that pass was kept and reported as converged. Denser (about 1600):
    # the second pass still lowers the drift-dependent entropy by 1e-3 of itself, and before 0.2.11
    # the loop stopped after the first pass whatever the improvement.
    for (k_on, min_history) in ((0.05, 1), (0.5, 3))
        Random.seed!(21)
        (truth, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 3,
                nframes = 300, framerate = 50.0, ndims = 2, zrange = [0.0, 1.0]);
            pattern = Nmer2D(n = 4, d = 0.2),
            molecule = GenericFluor(; photons = 5000.0, k_on, k_off = 50.0),
            camera = IdealCamera(1:32, 1:32, 0.1))
        drift = DC.LegendrePolynomial(truth; degree = 2, initialize = "random", rscale = 0.05)
        s = DC.applydrift(truth, drift)
        (_, info) = driftcorrect(s; quality = :iterative)
        @test info.converged
        @test length(info.history) >= min_history
        @test issorted(info.history; rev = true)
    end
end
