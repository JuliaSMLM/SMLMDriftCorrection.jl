# A :fft result continued with driftcorrect(smld, info). :fft fits no drift within the datasets, and the
# iterations alone fit it from the current model only, which on sparse data with a drift of hundreds of
# nm ended tens of nm off, mostly with converged = true. The :singlepass fits come first.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

# Four datasets of 1,000 frames, about 300 localizations each, with a quadratic drift of up to about
# 0.3 μm for each term and shifts of up to 0.15 μm between datasets.
function sparse_registered(seed)
    Random.seed!(seed)
    (truth, _) = simulate(StaticSMLMConfig(; density = 0.3, σ_psf = 0.13, minphotons = 50, ndatasets = 4,
            nframes = 1000, framerate = 50.0, ndims = 2);
        pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(photons = 2.0e4, k_on = 0.05, k_off = 50.0),
        camera = IdealCamera(1:100, 1:100, 0.1))
    rng = MersenneTwister(seed)
    drift = DC.LegendrePolynomial(truth; degree = 2)
    for d in 1:4, k in 1:2
        a, b, c = 0.3 .* (2 .* rand(rng, 3) .- 1)
        # a t + b t² for t from 0 to 1 over the dataset, up to a constant that joins the shift
        drift.intra[d].dm[k].coefficients .= [(a + b) / 2, b / 6]
        drift.inter[d].dm[k] = d == 1 ? 0.0 : c / 2
    end
    return truth, DC.applydrift(truth, drift)
end

# RMS distance (nm) from the undrifted positions after the best common shift
function error_nm(corrected, truth)
    δ = [getfield(c, a) - getfield(t, a) for (c, t) in zip(corrected.emitters, truth.emitters), a in (:x, :y)]
    return 1000 * sqrt(sum(abs2, δ .- sum(δ; dims = 1) ./ size(δ, 1)) / size(δ, 1))
end

@testset "A continued :fft result finds the drift within the datasets" begin
    for seed in (3, 4, 6)
        truth, s = sparse_registered(seed)
        (_, start) = driftcorrect(s; quality = :fft)
        (corrected, info) = driftcorrect(s, start)
        @test error_nm(corrected, truth) < 8
        @test info.iterations == length(info.history)
    end
end
