# Intra entropy self term. The entropy bound the intra fit minimizes sums exp(-KL) over every
# component, the localization itself included (a term of 1). Without that term a localization with
# no partner nearby contributes -KL to its nearest unrelated neighbor, which grows with the squared
# distance without limit; on sparse data where most molecules are localized in a single burst those
# terms decided the fit, reporting drift that is not there and missing drift that is.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

@testset "_logsumexp_self: log(1 + sum(exp(x)))" begin
    x = [-0.3, -2.0, -7.5, -0.01]
    @test DC._logsumexp_self(x, 4) ≈ log(1 + sum(exp, x))
    @test DC._logsumexp_self(x, 2) ≈ log(1 + exp(-0.3) + exp(-2.0))
    # far neighbors only: the self term bounds the contribution at log(1) = 0
    @test DC._logsumexp_self(fill(-1.0e4, 5), 5) == 0.0
    # neighbor mass far below 1 is kept, not rounded away against the self term's 1
    @test DC._logsumexp_self(fill(-38.0, 100), 100) ≈ log1p(100exp(-38.0))
    @test DC._logsumexp_self(fill(-38.0, 100), 100) > 0
    # positive exponents (not produced by KL, which is >= 0) stay finite and exact
    @test DC._logsumexp_self([800.0, 0.0], 2) ≈ 800.0 + log(1 + 2exp(-800.0))
end

@testset "Neighbor lists exclude the query by identity (coincident localizations)" begin
    # Two localizations at the same position: KNN can return the other one first, so dropping the
    # first result kept the query itself and lost its only neighbor.
    x = [0.0, 0.0, 1.0]; y = [0.0, 0.0, 1.0]
    st = DC.NeighborState(3, 1, 0.1, 2)
    DC.build_neighbors!(st, x, y)
    @test st.neighbor_indices[1, 1] == 2
    @test st.neighbor_indices[1, 2] == 1
    z = [0.0, 0.0, 1.0]
    st3 = DC.NeighborState(3, 1, 0.1, 3)
    DC.build_neighbors!(st3, x, y, z)
    @test st3.neighbor_indices[1, 1] == 2
    @test st3.neighbor_indices[1, 2] == 1
    nbr = zeros(Int, 2, 1)
    DC._fill_others!(nbr, 1, [5, 3, 7], 3, 2)
    @test nbr[:, 1] == [5, 7]
end

# Sparse 3D/2D emitters on a 16 um field, 2000 frames, molecules that mostly blink in one burst
# (k_on 0.02 /s, k_off 10 /s), about 18 localizations per um^2, 17 nm lateral precision.
function sparse_one_burst(nd, seed)
    Random.seed!(seed)
    (s, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
            nframes = 2000, framerate = 50.0, ndims = nd, zrange = [-0.4, 0.4]);
        pattern = nd == 2 ? Nmer2D(n = 1, d = 0.0) : Nmer3D(n = 1, d = 0.0),
        molecule = GenericFluor(; photons = 3000.0, k_on = 0.02, k_off = 10.0),
        camera = IdealCamera(1:128, 1:128, 0.125))
    return s
end

# end-to-end span of each axis of an intra model, in um
span(p::DC.IntraLegendre, nf) = [DC.evaluate_at_frame(p.dm[d], nf) - DC.evaluate_at_frame(p.dm[d], 1)
                                 for d in 1:p.ndims]

@testset "Intra fit on sparse one-burst data: no drift reported where there is none" begin
    # Without the self term these two seeds reported a y span of 38 and 45 nm.
    for seed in (104, 108)
        s = sparse_one_burst(3, seed)
        fit = DC.IntraLegendre(3, s.n_frames; degree = 1)
        DC.findintra!(fit, s, 1, 100)
        @test maximum(abs, span(fit, s.n_frames)) < 0.012
    end
end

@testset "Intra fit on sparse one-burst data: a known drift is recovered" begin
    # Without the self term these two seeds ended 121 and 270 nm RMS from the true drift.
    for seed in (403, 405)
        s = sparse_one_burst(2, seed)
        rng = MersenneTwister(seed + 100)
        truth = DC.IntraLegendre(2, s.n_frames; degree = 1)
        for d in 1:2
            truth.dm[d].coefficients .= 0.06 .* (2 .* rand(rng, 1) .- 1)
        end
        for e in s.emitters
            e.x += DC.evaluate_at_frame(truth.dm[1], e.frame)
            e.y += DC.evaluate_at_frame(truth.dm[2], e.frame)
        end
        fit = DC.IntraLegendre(2, s.n_frames; degree = 1)
        DC.findintra!(fit, s, 1, 100)
        frames = 1:10:s.n_frames
        dev(p, f) = [DC.evaluate_at_frame(p.dm[d], f) - DC.evaluate_at_frame(p.dm[d], 1) for d in 1:2]
        rms_err = sqrt(sum(f -> sum(abs2, dev(fit, f) .- dev(truth, f)), frames) / length(frames))
        @test rms_err < 0.010
    end
end

@testset "Merged-cloud intra cost equals the self-inclusive sum (2D and 3D)" begin
    # A fixed probe (the dataset being fitted) and reference (the other datasets): the merged
    # cost must be entropy_HD(probe σ) minus the mean over probe localizations of
    # log((1 + sum over the k nearest others of exp(-KL)) / (k + 1)).
    rng = MersenneTwister(11)
    nf = 10
    for nd in (2, 3)
        Np, Nr, k = 30, 40, 5
        P = rand(rng, nd, Np); R = rand(rng, nd, Nr)
        σP = 0.005 .+ 0.015 .* rand(rng, nd, Np); σR = 0.005 .+ 0.015 .* rand(rng, nd, Nr)
        fr = rand(rng, 1:nf, Np)
        intra = DC.IntraLegendre(nd, nf; degree = 1)
        θ = nd == 2 ? [0.003, -0.002] : [0.003, -0.002, 0.001]
        DC.theta2intra!(intra, θ)
        corr = [DC.correctdrift(P[d, i], fr[i], intra.dm[d]) for d in 1:nd, i in 1:Np]
        C = hcat(corr, R); σC = hcat(σP, σR)
        expected_terms = map(1:Np) do i
            d2 = [j == i ? Inf : sum(abs2, C[:, i] .- C[:, j]) for j in 1:(Np + Nr)]
            nb = sortperm(d2)[1:k]
            kl = map(nb) do j
                nd == 2 ? DC.divKL_2D(C[1, i], C[2, i], σC[1, i], σC[2, i], C[1, j], C[2, j], σC[1, j], σC[2, j]) :
                          DC.divKL_3D(C[1, i], C[2, i], C[3, i], σC[1, i], σC[2, i], σC[3, i],
                                      C[1, j], C[2, j], C[3, j], σC[1, j], σC[2, j], σC[3, j])
            end
            log((1 + sum(exp.(-kl))) / (k + 1))
        end
        hd = nd == 2 ? DC.entropy_HD(σP[1, :], σP[2, :]) : DC.entropy_HD(σP[1, :], σP[2, :], σP[3, :])
        expected = hd - sum(expected_terms) / Np
        data_combined = hcat(zeros(nd, Np), R)
        state = DC.NeighborState(Np, k, 0.1, nd)
        got = if nd == 2
            DC.costfun_entropy_intra_2D_merged(θ, P[1, :], P[2, :], σP[1, :], σP[2, :], fr,
                σR[1, :], σR[2, :], k, intra, nf, data_combined, state)
        else
            DC.costfun_entropy_intra_3D_merged(θ, P[1, :], P[2, :], P[3, :], σP[1, :], σP[2, :], σP[3, :], fr,
                σR[1, :], σR[2, :], σR[3, :], k, intra, nf, data_combined, state)
        end
        @test got ≈ expected rtol = 1e-12
    end
end

# Hand-placed localizations (from the Codex review of this change): positions, frame and precision.
function placed(sets; nf = 100)
    em = [Emitter2DFit{Float64}(x, y, 1000.0, 10.0, σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
          for (d, xs) in enumerate(sets) for (x, y, f, σ) in xs]
    return BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), nf, length(sets), Dict{String, Any}())
end

@testset "Intra fit reaches a drift between two observation times (coarse-to-fine candidate)" begin
    # Eight sites, each localized at frames 1 and 100 with 8 nm precision, the second 80 nm to the
    # left. At the measured σ the partners are 10 σ apart and add no gradient from the zero start;
    # the coarse-to-fine candidate reaches them (without it the fit stayed at 0).
    s = placed([[(0.5 + 0.55i + (f == 1 ? 0.0 : -0.08), 0.6 + 0.25 * mod(i, 2), f, 0.008)
                 for i in 0:7 for f in (1, 100)]])
    (_, info) = driftcorrect(s; degree = 1, warm_start = DC.LegendrePolynomial(s; degree = 1))
    @test 2 * info.model.intra[1].dm[1].coefficients[1] ≈ -0.080 atol = 0.003
end

@testset "Continuous :iterative keeps a slope the boundary CC cannot see (prior weighting)" begin
    # Two chunks of 13 sites, a true +16 nm linear drift through both, localized at each chunk's
    # first and last frame with 3 nm precision; the chunk CC rounds the 16 nm boundary step to 0.
    # With the boundary prior on the mean cost the :iterative pass bent the slopes to -0.5 and -16 nm.
    D = 0.016
    pts = [(0.40 + 0.40i + 0.011, 0.32 + 0.14 * mod(i^2 + 2i, 7)) for i in 0:12]
    τ(f) = f == 1 ? -1.0 : 1.0
    s = placed([[(x + (d - 1) * D + D / 2 * τ(f), y + (iseven(i) ? -1 : 1) * 0.0004 * τ(f), f, 0.003)
                 for (i, (x, y)) in enumerate(pts) for f in (1, 100)] for d in 1:2])
    warm = DC.LegendrePolynomial(s; degree = 1)
    (_, info) = driftcorrect(s; dataset_mode = :continuous, quality = :iterative, degree = 1, maxn = 3,
                             warm_start = warm)
    for d in 1:2
        @test 2 * info.model.intra[d].dm[1].coefficients[1] ≈ D atol = 0.002
    end
end

@testset "Intra fit keeps the measured-σ candidate when the coarse one merges different sites" begin
    # A stationary sample: five sites seen early and late, six whose late localizations come from a
    # different site 70-145 nm away. The coarse stages merge those into a drift that is not there;
    # the measured-σ cost prefers no drift, and the comparison keeps it (keeping the coarse
    # candidate gave a 70.6 nm span).
    offsets = [zeros(5); 0.070; 0.085; 0.100; 0.115; 0.130; 0.145]
    s = placed([[(0.35 + 0.45i + (f > 50 ? dx : 0.0), 0.8 + 0.4 * mod(i, 2) + 0.0003r, f, 0.003)
                 for (i, dx) in enumerate(offsets) for phase in (0, 1) for r in 0:1
                 for f in (phase == 0 ? 1 + r : 100 - r,)]])
    (_, info) = driftcorrect(s; degree = 1, warm_start = DC.LegendrePolynomial(s; degree = 1))
    @test abs(2 * info.model.intra[1].dm[1].coefficients[1]) < 0.005
    # A cold start begins at zero drift too. Before 0.2.11 it began at random coefficients, and
    # from the start drawn after Random.seed!(5) both candidates landed on the 70.6 nm span.
    for seed in (5, 1, 2, 3)
        Random.seed!(seed)
        (_, cold) = driftcorrect(s; degree = 1)
        @test abs(2 * cold.model.intra[1].dm[1].coefficients[1]) < 0.005
    end
end

@testset "findintra! starts a cold fit at zero also for a dataset too small to fit" begin
    # One localization in dataset 1 (nothing to fit): the coefficients a caller left in the model
    # are reset by the default cold start and kept with skip_init = true.
    s = placed([[(0.5, 0.6, 10, 0.01)]])
    fit = DC.LegendrePolynomial(s; degree = 1).intra[1]
    fit.dm[1].coefficients .= 0.75
    DC.findintra!(fit, s, 1, 10)
    @test fit.dm[1].coefficients == [0.0]
    fit.dm[1].coefficients .= 0.75
    DC.findintra!(fit, s, 1, 10; skip_init = true)
    @test fit.dm[1].coefficients == [0.75]
end

@testset "maxn below 1 is refused" begin
    s = placed([[(0.5 + 0.3i, 0.6, f, 0.01) for i in 0:5 for f in (1, 100)]])
    @test_throws ArgumentError driftcorrect(s; maxn = 0)
    @test_throws ArgumentError driftcorrect(s; maxn = -1)
    (_, info) = driftcorrect(s; degree = 0)
    @test_throws ArgumentError driftcorrect(s, info; maxn = 0)
    @test_throws ArgumentError driftcorrect(s, info; maxn = -1)
    @test_throws ArgumentError align_smld([s, deepcopy(s)]; maxn = 0)
    @test_throws ArgumentError align_smld([s, deepcopy(s)]; maxn = -1)
    @test_throws ArgumentError align_smld([s, deepcopy(s)]; method = :fft, maxn = -1)
end
