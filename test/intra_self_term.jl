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
    # positive exponents (not produced by KL, which is >= 0) stay finite and exact
    @test DC._logsumexp_self([800.0, 0.0], 2) ≈ 800.0 + log(1 + 2exp(-800.0))
end

# Sparse 3D/2D emitters on a 16 um field, 2000 frames, molecules that mostly blink in one burst
# (k_on 0.02 /s, k_off 10 /s), about 18 localizations per um^2, 17 nm lateral precision.
function sparse_one_burst(nd, seed)
    Random.seed!(seed)
    (s, _) = simulate(StaticSMLMConfig(5.0, 0.13, 50, 1, 2000, 50.0, nd, [-0.4, 0.4]);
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
