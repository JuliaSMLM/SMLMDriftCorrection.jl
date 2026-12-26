# The check of a finished correction (src/slice_check.jl): every time slice of the corrected data against all
# other localizations. Where the drift is not one the fitted polynomials follow, the fit can be right for part
# of a movie and far off for the rest, with converged = true and nothing else to show it.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection

# Hexamers 0.2 μm across in a field of 10 × 10 μm
function hexamers(seed; density = 0.6, ndatasets = 1, nframes = 4000)
    Random.seed!(seed)
    (s, _) = simulate(StaticSMLMConfig(; density, σ_psf = 0.13, minphotons = 50, ndatasets, nframes,
            framerate = 50.0, ndims = 2);
        pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(photons = 2.0e4, k_on = 0.05, k_off = 50.0),
        camera = IdealCamera(1:100, 1:100, 0.1))
    return s
end

# A copy with `drift(dataset, t)`, (x, y) in μm, added; t runs from 0 to 1 over a dataset's frames
function moved(s, drift)
    out = deepcopy(s)
    for e in out.emitters
        dx, dy = drift(e.dataset, (e.frame - 1) / (s.n_frames - 1))
        e.x += dx
        e.y += dy
    end
    return out
end

function rms_nm(corrected, truth)
    δ = [getfield(c, a) - getfield(t, a) for (c, t) in zip(corrected.emitters, truth.emitters), a in (:x, :y)]
    return 1000 * sqrt(sum(abs2, δ .- sum(δ; dims = 1) ./ size(δ, 1)) / size(δ, 1))
end

shift(slice) = hypot(slice.x, slice.y)
check_of(s) = DC._slice_check(s, [e.dataset for e in s.emitters])
warns(check) = (logger = Test.TestLogger(); with_logger(() -> DC._warn_slices(check, :singlepass), logger); length(logger.logs) == 1)

@testset "Slices of data without drift agree; a part that lies beside the rest is found" begin
    for seed in 1:3
        s = hexamers(seed)
        still = check_of(s)
        @test still.largest < 0.008
        @test 0 < still.chance < 0.008
        @test !warns(still)
        @test sum(q.n_locs for q in still.slices) == length(s.emitters)

        late = check_of(moved(s, (d, t) -> t > 0.7 ? (0.03, -0.03) : (0.0, 0.0)))
        @test late.largest ≈ 0.042 atol = 0.008
        @test warns(late)
        @test all(first(q.frames) > 2000 for q in late.slices if shift(q) > 0.03)
        worst = argmax(shift, late.slices)
        @test worst.x > 0.02 && worst.y < -0.02
    end
end

@testset "One dataset of four beside the others" begin
    s = moved(hexamers(4; density = 1.0, ndatasets = 4, nframes = 1000), (d, t) -> d == 3 ? (0.05, 0.0) : (0.0, 0.0))
    check = check_of(s)
    @test warns(check)
    @test all((shift(q) > 0.03) == (q.dataset == 3) for q in check.slices)
end

@testset "Drift left in each of 20 datasets does not count as chance" begin
    # The groups for the chance level are gathered from all datasets; the drift left smeared them, and chance came out as
    # large as the error: no warning in any of these six. Now 61 of 64 such movies are found
    lines, curves = (d, t) -> (0.1t, 0.0), (d, t) -> (0.04 * sin(2π * t), 0.0)
    movies = [hexamers(seed; density = 1.0, ndatasets = 20, nframes = 2000) for seed in 1:3]
    @test !any(warns ∘ check_of, movies)
    left = [check_of(moved(s, drift)) for s in movies, drift in (lines, curves)]
    @test all(check -> check.largest > 0.035, left)
    @test count(warns, left) >= 4
end

@testset "Drift that is the same in every dataset does not count as chance, $ndatasets datasets" for ndatasets in (10, 13, 20)
    # The stage settles, or steps, at each start: where the parts of a group all lie at the same phase of a dataset, the group
    # is as far off as the drift. With ten parts the step was missed in 10 and 20 datasets, with 13 in 13
    s = hexamers(1; density = 1.0, ndatasets, nframes = 2000)
    for left in ((d, t) -> (t < 0.3 ? 0.08 : 0.0, 0.0), (d, t) -> (0.25 * exp(-t / 0.12), 0.0))
        check = check_of(moved(s, left))
        @test check.chance < 0.25 * check.largest
        @test warns(check)
    end
end

@testset "Where chance alone moves the groups far, the check says that it cannot tell" begin
    slices = [DC.TimeSlice((1, 1:100, 200, 0.3, 0.0)), DC.TimeSlice((1, 101:200, 200, 0.0, 0.0))]
    said(largest, chance) = (logger = Test.TestLogger(); with_logger(() -> DC._warn_unchecked([400], (; largest, chance, slices)), logger); [string(l.message) for l in logger.logs])
    @test occursin("cannot tell whether it is right", only(said(0.3, 0.2)))
    @test isempty(said(0.3, 0.1))          # clearly over chance: `_warn_slices` names the slice
    @test occursin("cannot tell whether it is right", only(said(0.04, 0.03)))
    @test isempty(said(0.03, 0.02))        # not over twice the limit of a warning
    @test isempty(said(0.3, NaN))
end

@testset "The largest shift of a few slices by chance, from more groups" begin
    shifts = [(Float64(k), 0.0) for k in -10:10]                 # 0 to 10 from the median, all but 0 twice
    @test DC._typical_largest(shifts, 1000) == 10.0
    @test DC._typical_largest(shifts, 1) == 5.0                  # the median distance
    @test 7.0 <= DC._typical_largest(shifts, 3) <= 9.0
    @test DC._typical_largest(vcat(shifts, [(NaN, NaN)]), 1000) == 10.0
    @test isnan(DC._typical_largest([(NaN, NaN), (1.0, 0.0)], 2))
end

@testset "Too few localizations to judge" begin
    s = hexamers(5; density = 0.05, nframes = 2000)
    @test length(s.emitters) < 400
    check = check_of(s)
    @test isnan(check.largest) && isnan(check.chance) && isempty(check.slices)
    @test !warns(check)
end

@testset "Chunks with too few localizations are named" begin
    # About 500 localizations in 8 chunks: a fit on some 60 can land a chunk micrometers off
    s = hexamers(7; density = 0.2, nframes = 4000)
    @test 400 < length(s.emitters) < 1000
    @test_logs (:warn, r"too few localizations to check the correction: 8 of 8") match_mode = :any driftcorrect(s;
        dataset_mode = :continuous, n_chunks = 8, degree = 1)
    judged = check_of(hexamers(1))
    @test_logs min_level = Logging.Warn DC._warn_unchecked([0, 200, 300], judged)
    @test_logs (:warn, r"1 of 2 datasets or chunks hold fewer than 200") DC._warn_unchecked([0, 199, 300], judged)
    @test_logs (:warn, r"too few localizations") DC._warn_unchecked([300], (largest = NaN, chance = NaN, slices = DC.TimeSlice[]))
end

@testset "Slices end where chunks end" begin
    s = hexamers(8)
    parts = [cld(4 * e.frame, s.n_frames) for e in s.emitters]
    check = DC._slice_check(moved(s, (d, t) -> 0.25 < t <= 0.5 ? (0.0, 0.06) : (0.0, 0.0)), parts)
    @test all(cld(4 * first(q.frames), s.n_frames) == cld(4 * last(q.frames), s.n_frames) for q in check.slices)
    @test all((shift(q) > 0.03) == (1000 < first(q.frames) <= 2000) for q in check.slices)
end

@testset "Molecules seen in one event only: no shift is made up" begin
    # No molecule is in two slices, so nothing can be compared and no slice may be called shifted
    for seed in 1:3
        Random.seed!(seed)
        (s, _) = simulate(StaticSMLMConfig(; density = 20.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
                nframes = 4000, framerate = 50.0, ndims = 2);
            pattern = Nmer2D(n = 1, d = 0.0), molecule = GenericFluor(photons = 2.0e4, k_on = 0.02, k_off = 5.0),
            camera = IdealCamera(1:100, 1:100, 0.1))
        sort!(s.emitters; by = e -> e.frame)
        last_frame = Dict{Int, Int}()
        filter!(s.emitters) do e
            first_event = get(last_frame, e.track_id, e.frame - 1) == e.frame - 1
            first_event && (last_frame[e.track_id] = e.frame)
            return first_event
        end
        check = check_of(s)
        @test isnan(check.largest) && !isempty(check.slices)
        @test !warns(check)
        @test_logs (:warn, r"time slices cannot be checked") DC._warn_unchecked([length(s.emitters)], check)
    end
end

@testset "quality=:fft: the warning names the tier, not the polynomials" begin
    s = moved(hexamers(9; density = 1.0, ndatasets = 2, nframes = 2000), (d, t) -> (0.08 * t, 0.0))
    (_, info) = @test_logs (:warn, r":fft corrects no drift within a dataset") match_mode = :any driftcorrect(s; quality = :fft)
    @test info.slice_error > 0.015
    (_, info) = @test_logs min_level = Logging.Warn driftcorrect(s)
    @test info.slice_error < 0.015
end

@testset "driftcorrect warns when the polynomial cannot follow the movie, and not in chunks" begin
    truth = hexamers(1)
    s = moved(truth, (d, t) -> (0.15 * t + 0.08 * sin(2π * t), 0.08 * cos(2π * 1.1 * t)))
    (whole, info) = @test_logs (:warn, r"time slices lie more than") match_mode = :any driftcorrect(s)
    @test info.slice_error > 0.015
    @test rms_nm(whole, truth) > 15
    (chunked, info4) = @test_logs min_level = Logging.Warn driftcorrect(s; dataset_mode = :continuous, n_chunks = 4)
    @test info4.slice_error < 0.015
    @test rms_nm(chunked, truth) < 8
end

@testset "driftcorrect warns of a stage jump, and a continuation is checked too" begin
    s = moved(hexamers(6), (d, t) -> t > 0.5 ? (0.3, 0.1) : (0.0, 0.0))
    (_, info) = @test_logs (:warn, r"time slices lie more than") match_mode = :any driftcorrect(s)
    (_, info2) = @test_logs (:warn, r"time slices lie more than") match_mode = :any driftcorrect(s, info)
    @test info2.slice_error > 0.015 && info2.slice_error_chance > 0 && !isempty(info2.slices)
end

@testset "Slices that lie beside each other, where chance cannot be told, warn" begin
    # 392 molecules 2 μm apart, seen once; the first 8 seen again at the end, 100 nm off
    once = [(1.0 + 2 * ((k - 1) % 20), 1.0 + 2 * ((k - 1) ÷ 20)) for k in 1:392]
    seen = vcat(once, [(x + 0.1, y) for (x, y) in once[1:8]])
    s = BasicSMLD([Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.01, 0.01, 0.0, 0.0; σ_xy = 0.0, frame = k, dataset = 1)
                   for (k, (x, y)) in enumerate(seen)], IdealCamera(1:640, 1:640, 0.1), 400, 1, Dict{String,Any}())
    (_, info) = @test_logs (:warn, r"100 nm \(by chance: 0 nm") match_mode = :any driftcorrect(s; quality = :fft)
    @test info.slice_error ≈ 0.1 atol = 0.005
    check = (largest = 0.1, chance = NaN, slices = info.slices)
    @test_logs (:warn, r"100 nm \(too few molecules return to tell") DC._warn_slices(check, :fft)
end

@testset "Molecules that seldom return: too little data is not called a shift" begin
    # About 650 localizations, a molecule returns 0.4 times on average. Pairs of neighbors in a hexamer then make
    # peaks some 100 nm from zero that looked like a shift in 8 of 20 movies without drift
    function said(seed, jump)
        Random.seed!(seed)
        (s, _) = simulate(StaticSMLMConfig(; density = 7.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1, nframes = 2000, framerate = 50.0);
            pattern = Nmer2D(n = 6, d = 0.2), molecule = GenericFluor(photons = 5000.0, k_on = 0.01, k_off = 50.0),
            camera = IdealCamera(1:64, 1:64, 0.1))
        foreach(e -> e.frame > 1000 && (e.x += jump), s.emitters)
        logger = Test.TestLogger()
        with_logger(logger) do
            check = check_of(s)
            DC._warn_slices(check, :singlepass)
            DC._warn_unchecked([length(s.emitters)], check)
        end
        messages = [string(l.message) for l in logger.logs]
        return (shifted = any(contains("time slices lie more"), messages), cannot_tell = any(m -> contains(m, "cannot be checked") || contains(m, "cannot tell whether"), messages))
    end
    still = [said(seed, 0.0) for seed in 1:20]
    @test count(r -> r.shifted, still) <= 3
    jumped = [said(seed, 0.1) for seed in 1:20]
    @test count(r -> r.shifted, jumped) >= 3                    # 75 of 200
    @test all(r -> r.shifted || r.cannot_tell, jumped)          # never without a word
end
