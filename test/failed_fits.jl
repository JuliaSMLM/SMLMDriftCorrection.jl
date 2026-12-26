# Localizations a fit cannot use (a position or uncertainty that is not finite, or an uncertainty of 0, as a fitter
# writes for a fit that failed). One among hundreds left the drift in the data with converged = true, or stopped the call.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection

# Hexamers in a field of 6.4 × 6.4 μm, and a copy with 180 nm of drift in every dataset
function drifting(seed; ndatasets = 1, nframes = 2000)
    Random.seed!(seed)
    (truth, _) = simulate(StaticSMLMConfig(; density = 1.0, σ_psf = 0.13, minphotons = 50, ndatasets, nframes, framerate = 50.0);
        pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(photons = 5000.0, k_on = 0.1, k_off = 50.0),
        camera = IdealCamera(1:64, 1:64, 0.1))
    moving = deepcopy(truth)
    for e in moving.emitters
        t = (e.frame - 1) / (nframes - 1)
        e.x += 0.15t
        e.y -= 0.10t
    end
    return truth, moving
end

# RMS error over the localizations `of`, a common shift taken out
function rms_nm(corrected, truth, of = eachindex(truth.emitters))
    δ = [getfield(corrected.emitters[i], a) - getfield(truth.emitters[i], a) for i in of, a in (:x, :y)]
    return 1000 * sqrt(sum(abs2, δ .- sum(δ; dims = 1) ./ size(δ, 1)) / size(δ, 1))
end

spoiled(s, i; kw...) = (o = deepcopy(s); foreach(j -> foreach(p -> setproperty!(o.emitters[j], p...), pairs(kw)), i); o)

@testset "One failed fit does not keep the drift from being corrected" begin
    (truth, moving) = drifting(4)
    N = length(moving.emitters)
    @test rms_nm(moving, truth) > 45
    by_all = rms_nm(driftcorrect(moving)[1], truth)
    @test by_all < 2
    for bad in ((; σ_x = Inf, σ_y = Inf), (; σ_y = NaN), (; σ_x = 0.0))
        (corrected, info) = @test_logs (:warn, Regex("1 of $N localizations are left out of the fit")) match_mode = :any driftcorrect(
            spoiled(moving, 7; bad...))
        @test rms_nm(corrected, truth) < by_all + 0.5       # the failed one is corrected like the others
        @test isfinite(info.entropy)
        @test length(corrected.emitters) == N
    end
    (corrected, _) = @test_logs (:warn, r"number 7, dataset 1") match_mode = :any driftcorrect(spoiled(moving, 7; x = NaN))
    @test rms_nm(corrected, truth, setdiff(1:N, 7)) < by_all + 0.5
    @test isnan(corrected.emitters[7].x)
end

@testset "Failed fits in several datasets, chunks and a continuation" begin
    (truth, moving) = drifting(4; ndatasets = 4, nframes = 1000)
    bad = 1:25:length(moving.emitters)
    failed = spoiled(moving, bad; σ_x = Inf, σ_y = Inf)
    quiet(f) = with_logger(f, NullLogger())
    (corrected, info) = quiet(() -> driftcorrect(failed))
    @test rms_nm(corrected, truth) < 5
    @test isfinite(info.entropy)
    # the same fit as of the data without them
    without = quiet(() -> driftcorrect(filter_emitters(moving, setdiff(1:length(moving.emitters), bad))))[2]
    @test info.entropy ≈ without.entropy
    @test info.slice_error ≈ without.slice_error nans = true
    @test all(a.dm == b.dm for (a, b) in zip(info.model.inter, without.model.inter))
    (_, continued) = quiet(() -> driftcorrect(failed, info; max_iterations = 1))
    @test isfinite(continued.entropy)
    (chunked, _) = quiet(() -> driftcorrect(failed; dataset_mode = :continuous, n_chunks = 2, degree = 1))
    @test [e.frame for e in chunked.emitters] == [e.frame for e in moving.emitters]
    @test rms_nm(chunked, truth) < 20
end

@testset "auto_roi numbers its region as the input does" begin
    (_, moving) = drifting(5)
    failed = spoiled(moving, 1:3; σ_x = Inf)
    (_, info) = with_logger(() -> driftcorrect(failed; auto_roi = true, degree = 1, σ_target = 0.008), NullLogger())
    @test info.roi_indices !== nothing
    @test isempty(intersect(1:3, info.roi_indices))
    x = [moving.emitters[i].x for i in info.roi_indices]
    y = [moving.emitters[i].y for i in info.roi_indices]
    (x0, x1), (y0, y1) = extrema(x), extrema(y)
    inside = [i for (i, e) in enumerate(moving.emitters) if x0 <= e.x <= x1 && y0 <= e.y <= y1 && i > 3]
    @test sort(info.roi_indices) == inside
end

@testset "No usable uncertainty at all" begin
    (_, moving) = drifting(4; ndatasets = 2, nframes = 1000)
    none = spoiled(moving, 1:length(moving.emitters); σ_x = 0.0, σ_y = 0.0)       # true positions of a simulation
    @test_throws ArgumentError driftcorrect(none)
    @test_throws r"none of the 0 localizations" driftcorrect(filter_emitters(moving, Int[]))
    # cross-correlation alone reads none
    (_, by_fft) = with_logger(() -> driftcorrect(none; quality = :fft), NullLogger())
    (_, known) = with_logger(() -> driftcorrect(moving; quality = :fft), NullLogger())
    @test by_fft.model.inter[2].dm == known.model.inter[2].dm
end

@testset "align_smld leaves failed fits out of the fit and moves them" begin
    (s, _) = drifting(6)
    target = deepcopy(s)
    foreach(e -> (e.x += 0.08; e.y -= 0.05), target.emitters)
    failed = spoiled(target, 3; σ_x = Inf, σ_y = Inf)
    for method in (:entropy, :fft)
        (aligned, info) = @test_logs (:warn, r"smlds\[2\]: 1 of") align_smld([s, failed]; method)
        @test info.shifts[2] ≈ [0.08, -0.05] atol = 0.01
        @test aligned[2].emitters[3].x ≈ failed.emitters[3].x - info.shifts[2][1]
    end
    lost = spoiled(target, 3; x = NaN)
    (_, info) = with_logger(() -> align_smld([s, lost]; transform = :shift), NullLogger())
    @test info.shifts[2] ≈ [0.08, -0.05] atol = 0.01
    # without a single usable uncertainty the shift of the cross-correlation is returned
    none = spoiled(target, 1:length(s.emitters); σ_x = 0.0)
    (_, by_fft) = @test_logs min_level = Logging.Warn align_smld([s, none]; method = :fft)
    @test by_fft.shifts[2] ≈ [0.08, -0.05] atol = 0.01
    (_, unrefined) = @test_logs (:warn, r"smlds\[2\] has no uncertainty") align_smld([s, none]; method = :entropy)
    @test unrefined.shifts[2] == by_fft.shifts[2]
end
