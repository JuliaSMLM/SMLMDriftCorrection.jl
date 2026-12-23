# Settings that were dropped or missized without a sign: chunking in registered mode, and the
# auto_roi region for more than one dataset.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection

Random.seed!(3)
const SETTINGS_SMLD = simulate(StaticSMLMConfig(4.0, 0.13, 50, 4, 1000, 50.0, 2, [0.0, 1.0]);
    pattern = Nmer2D(n = 6, d = 0.2),
    molecule = GenericFluor(; photons = 5000.0, k_on = 0.1, k_off = 50.0),
    camera = IdealCamera(1:64, 1:64, 0.1))[1]

@testset "Chunking outside continuous mode warns" begin
    for kw in ((chunk_frames = 250,), (n_chunks = 4,))
        (_, info) = @test_logs (:warn, r"ignored: chunking requires dataset_mode=:continuous") match_mode = :any driftcorrect(
            SETTINGS_SMLD; quality = :fft, kw...)
        @test info.model.ndatasets == 4
    end
    (_, info) = @test_logs min_level = Logging.Warn driftcorrect(SETTINGS_SMLD; quality = :fft,
        dataset_mode = :continuous, n_chunks = 2)
    @test info.model.ndatasets == 8
end

@testset "auto_roi holds the localizations every dataset needs" begin
    per_dataset = DC.calculate_n_locs_required(1000; degree = 2, safety_factor = 0.5)
    (_, info) = driftcorrect(SETTINGS_SMLD; quality = :fft, auto_roi = true, roi_safety_factor = 0.5)
    @test info.roi_indices !== nothing
    @test length(info.roi_indices) >= 4 * per_dataset
end
