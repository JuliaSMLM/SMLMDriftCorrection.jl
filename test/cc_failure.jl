# Fail one CC at a time, including damped histograms and floating-point affine tiles.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection
const DARK_INTER_TOL = 0.010  # μm
const DARK_FFT_INTER_TOL = 0.025  # μm

function with_broken_cc(body; fail_at = 0, err = MethodError(DC.FourierTools.ccorr, ()))
    cc = (calls = Threads.Atomic{Int}(0), fail_at = Threads.Atomic{Int}(fail_at),
          err = Ref{Any}(err))
    @eval function DC.FourierTools.ccorr(a::Array{<:Real,N}, b::Array{<:Real,N}, args...; kw...) where {N}
        cc = $cc
        k = Threads.atomic_add!(cc.calls, 1) + 1
        k == cc.fail_at[] && throw(cc.err[])
        # Supply default dimensions explicitly: the original two-argument wrapper
        # would dispatch back here and count the same CC twice.
        pos = isempty(args) ? (ntuple(identity, N),) : args
        types = Tuple{AbstractArray{eltype(a),N},AbstractArray{eltype(b),N},map(typeof, pos)...}
        return invoke(DC.FourierTools.ccorr, types, a, b, pos...; kw...)
    end
    method = which(DC.FourierTools.ccorr, Tuple{Matrix{Float64},Matrix{Float64}})
    kwmethod = which(Core.kwcall,
        Tuple{typeof((centered = true,)),typeof(DC.FourierTools.ccorr),Matrix{Float64},Matrix{Float64}})
    try
        return Base.invokelatest(body, cc)
    finally
        Base.delete_method(kwmethod)
        Base.delete_method(method)
    end
end

function root_cause(e)
    e isa TaskFailedException && return root_cause(e.task.exception)
    e isa CompositeException && return root_cause(first(e.exceptions))
    return e
end

function failure_root(body)
    try
        body()
        return nothing
    catch e
        return root_cause(e)
    end
end

function reset_cc!(cc, fail_at)
    cc.calls[] = 0
    cc.fail_at[] = fail_at
    Random.seed!(42)
end

function check_cc_sites(body, cc; sample = false)
    reset_cc!(cc, 0)
    body()
    n = cc.calls[]
    @test n > 0
    sites = sample ? unique([1, 2, n]) : (1:n)
    lost = Int[]
    for k in sites
        reset_cc!(cc, k)
        logger = Test.TestLogger(; min_level = Logging.Error)
        cause = with_logger(logger) do
            failure_root(body)
        end
        errors = filter(log -> log.level == Logging.Error, logger.logs)
        logged_once = length(errors) == 1 &&
            occursin(r"cross-correlation failed", string(only(errors).message))
        (cause === cc.err[] && logged_once) || push!(lost, k)
    end
    @test isempty(lost)
    return n
end

# Identical, separated sites make entropy refinement stationary. Positive-degree
# fits use zero warm starts and midpoint frames, with no random intra initialization.
function cc_fixture(points, shifts; camera = IdealCamera(1:12, 1:12, 0.1),
                    frames = (2,), n_frames = 3)
    nd = length(first(points))
    em = [nd == 2 ?
        Emitter2DFit{Float64}(p[1] + s[1], p[2] + s[2], 1000.0, 10.0,
            0.01, 0.01, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d) :
        Emitter3DFit{Float64}(p[1] + s[1], p[2] + s[2], p[3] + s[3],
            1000.0, 10.0, 0.01, 0.01, 0.01, 0.0, 0.0; frame = f, dataset = d)
        for (d, s) in enumerate(shifts) for f in frames for p in points]
    return BasicSMLD(em, camera, n_frames, length(shifts), Dict{String,Any}())
end

points = [(0.15, 0.15), (0.25, 0.55), (0.40, 0.25), (0.55, 0.85),
          (0.75, 0.45), (0.85, 0.95), (0.95, 0.65), (0.35, 0.95)]
smld = cc_fixture(points, fill((0.0, 0.0), 3))
pair = cc_fixture(points, fill((0.0, 0.0), 2))
smlds = [DC.filter_by_dataset(pair, d) for d in 1:2]
points3 = [(p..., 0.15 + 0.05 * mod(i, 3)) for (i, p) in enumerate(points)]
smld3 = cc_fixture(points3, fill((0.0, 0.0, 0.0), 2))
chunked = cc_fixture(points, [(0.0, 0.0)]; frames = (2, 5), n_frames = 6)
zero_intra = DC.LegendrePolynomial(smld; degree = 1)
warm = DC.LegendrePolynomial(smld; degree = 0)
_, info = driftcorrect(smld; quality = :fft, degree = 1, maxn = 3)

# Three ordinary datasets and one 2 μm outlier force the damped third FFT pass.
outlier = cc_fixture(points, [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (2.0, 0.0)];
    camera = IdealCamera(1:32, 1:12, 0.1))
# A narrow camera field still contains the dataset moved 10 μm and keeps FFTs small.
moved = cc_fixture(points, [(0.0, 0.0), (0.0, 0.0), (10.0, 0.0)];
    camera = IdealCamera(1:112, 1:12, 0.1), frames = (1, 2))
# The grid reduces to 2 by 2 tiles, with at least 225 localizations in every tile
# even after the upper field boundary is excluded. Both affine passes must succeed.
dense = [(0.2 + 0.02 * i, 0.2 + 0.02 * j) for i in 0:31 for j in 0:31]
affine = cc_fixture(dense, fill((0.0, 0.0), 2))
affine_smlds = [DC.filter_by_dataset(affine, d) for d in 1:2]

# Install once for the sweep to avoid repeated method invalidation and compilation.
with_broken_cc() do cc
    with_logger(NullLogger()) do
        paths = [
            "registered singlepass, three datasets" => (() -> driftcorrect(smld;
                degree = 0, maxn = 3)),
            "registered singlepass, two datasets" => (() -> driftcorrect(pair;
                degree = 0, maxn = 3)),
            "registered iterative" => (() -> driftcorrect(smld; quality = :iterative,
                warm_start = zero_intra, max_iterations = 2, maxn = 3)),
            "continuous singlepass" => (() -> driftcorrect(smld; dataset_mode = :continuous,
                degree = 0, maxn = 3)),
            "continuous iterative" => (() -> driftcorrect(smld; dataset_mode = :continuous,
                quality = :iterative, warm_start = zero_intra, max_iterations = 2, maxn = 3)),
            "continuous chunk_frames" => (() -> driftcorrect(chunked; dataset_mode = :continuous,
                chunk_frames = 3, degree = 0, maxn = 3)),
            "registered warm_start" => (() -> driftcorrect(smld; warm_start = warm, maxn = 3)),
            "registered 3D singlepass" => (() -> driftcorrect(smld3; degree = 0, maxn = 3)),
            "continuation" => (() -> driftcorrect(smld, info; max_iterations = 1, maxn = 3)),
            "findinter! zero seed" => (() -> DC.findinter!(
                DC.LegendrePolynomial(smld; degree = 0), smld, 2, [1], 3)),
            "align entropy" => (() -> align_smld(smlds; method = :entropy, maxn = 3)),
            "align fft" => (() -> align_smld(smlds; method = :fft)),
        ]
        for (name, body) in paths
            @testset "$name" begin
                check_cc_sites(body, cc)
            end
        end
        @testset "FFT including damped pass 3" begin
            n = check_cc_sites(() -> driftcorrect(outlier; quality = :fft, maxn = 3), cc)
            @test n > 2 * (outlier.n_datasets - 1)
        end
        @testset "Dropped CC including fresh warning CC" begin
            n = check_cc_sites(() -> driftcorrect(moved; degree = 0, maxn = 3), cc)
            @test n > (moved.n_datasets - 1) + 2 * moved.n_datasets
        end
        @testset "Affine global and tile CCs" begin
            n = check_cc_sites(() -> align_smld(affine_smlds; transform = :affine), cc;
                sample = true)
            @test n >= 10  # two global CCs and at least four tiles per pass
        end
    end

    @testset "Each failed CC logs an error, including repeated calls under one logger" begin
        @test_logs (:error, r"cross-correlation failed") min_level = Logging.Error begin
            reset_cc!(cc, 1)
            @test failure_root(() -> driftcorrect(smld; degree = 0, maxn = 3)) === cc.err[]
        end
        @test_logs (:error, r"cross-correlation failed") (:error, r"cross-correlation failed") min_level = Logging.Error begin
            for _ in 1:2
                reset_cc!(cc, 1)
                @test failure_root(() -> driftcorrect(smld; degree = 0, maxn = 3)) === cc.err[]
            end
        end
    end

    @testset "Interrupts reach the caller without an error record" begin
        cc.err[] = InterruptException()
        @test_logs min_level = Logging.Error begin
            reset_cc!(cc, 1)
            @test failure_root(() -> DC.findinter!(
                DC.LegendrePolynomial(smld; degree = 0), smld, 2, [1], 3)) === cc.err[]
        end
        @test_logs min_level = Logging.Error begin
            reset_cc!(cc, 1)
            @test failure_root(() -> align_smld(smlds; method = :entropy, maxn = 3)) === cc.err[]
        end
    end
end

@testset "3D shared ROI with negative camera x edges" begin
    camera = IdealCamera(collect(-0.2:0.1:1.4), collect(0.0:0.1:1.2))
    truth = (0.20, -0.10, 0.05)
    negative = cc_fixture(points3, [(0.0, 0.0, 0.0), truth]; camera)
    shift = DC.findshift(DC.filter_by_dataset(negative, 1), DC.filter_by_dataset(negative, 2);
        histbinsize = 0.05)
    @test maximum(abs.(shift .- collect(truth))) <= 0.05
end

# Each site localized six times with 10 nm scatter, as real sites are. One localization per site
# on 50 nm grid points sits exactly on half-bins of the 20 nm continuous CC, which splits the
# true peak and lets a chance coincidence win; that is the fixture, not the method.
function jitter_fixture(points, shifts; nloc = 6, σ = 0.010, seed = 5)
    rng = MersenneTwister(seed)
    em = [Emitter2DFit{Float64}(p[1] + s[1] + σ * randn(rng), p[2] + s[2] + σ * randn(rng), 1000.0, 10.0,
              σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
          for (d, s) in enumerate(shifts) for p in points for f in 1:nloc]
    return BasicSMLD(em, IdealCamera(1:12, 1:12, 0.1), nloc, length(shifts), Dict{String,Any}())
end

@testset "A dark dataset runs on every tier" begin
    true_shifts = [(0.0, 0.0), (0.12, -0.08), (-0.10, 0.15)]
    full = jitter_fixture(points, true_shifts)
    @test all(full.camera.pixel_edges_x[1] < e.x < full.camera.pixel_edges_x[end] &&
              full.camera.pixel_edges_y[1] < e.y < full.camera.pixel_edges_y[end]
              for e in full.emitters)
    for dark in 1:3, quality in (:singlepass, :iterative, :fft), mode in (:registered, :continuous)
        @testset "dark=$dark quality=$quality mode=$mode" begin
            s = BasicSMLD([e for e in full.emitters if e.dataset != dark], full.camera,
                          full.n_frames, 3, Dict{String,Any}())
            # Iteration needs a nonempty intra model; its zero warm start is deterministic.
            warm_start = quality == :iterative ? DC.LegendrePolynomial(s; degree = 1) : nothing
            _, info = @test_logs min_level = Logging.Error driftcorrect(s; quality, dataset_mode = mode,
                degree = 0, maxn = 3, warm_start, max_iterations = 2)
            inter = info.model.inter
            i, j = [d for d in 1:3 if d != dark]
            recovered = inter[j].dm - inter[i].dm
            expected = collect(true_shifts[j]) - collect(true_shifts[i])
            tol = quality == :fft ? DARK_FFT_INTER_TOL : DARK_INTER_TOL
            @test maximum(abs.(recovered - expected)) <= tol
        end
    end
    @testset "dark=1 quality=fft mode=registered outlier" begin
        # Pass 2 sets the frame when DS1 is dark; only relative shifts are defined.
        no_ref = BasicSMLD([e for e in outlier.emitters if e.dataset != 1], outlier.camera,
                           outlier.n_frames, 4, Dict{String,Any}())
        _, info = @test_logs min_level = Logging.Error driftcorrect(no_ref;
            quality = :fft, degree = 0, maxn = 3)
        inter = info.model.inter
        @test maximum(abs.(inter[3].dm - inter[2].dm)) <= DARK_FFT_INTER_TOL
        # findshift reports the target's displacement; correctdrift subtracts inter.
        @test maximum(abs.((inter[4].dm - inter[2].dm) - [2.0, 0.0])) <= DARK_FFT_INTER_TOL
    end
end

# Corrected positions, not only inter shifts: in continuous :iterative the chunk after an empty
# chunk took its continuity prior from the empty chunk's placeholder model, which bent its intra
# (123 nm off with its inter shift right). Each live chunk must land on the true sites.
# Five chunks under :iterative are left out: on this 6-frame fixture the iterative tier is 26-86 nm
# off with no chunk empty at all (the same before and after this fix), so it cannot tell a gap apart.
@testset "Continuous: chunks after an empty chunk land on the true sites" begin
    three = [(0.0, 0.0), (0.12, -0.08), (-0.10, 0.15)]
    five = [(0.0, 0.0), (0.05, -0.04), (0.12, -0.08), (-0.10, 0.15), (-0.05, 0.10)]
    for (shifts, dark, quality) in ((three, 2, :singlepass), (three, 2, :iterative), (five, 3, :singlepass))
        @testset "$(length(shifts)) chunks, chunk $dark empty, $quality" begin
            full = jitter_fixture(points, shifts)
            truth = [(p[1], p[2]) for (d, s) in enumerate(shifts) for p in points for f in 1:full.n_frames]
            keep = findall(e -> e.dataset != dark, full.emitters)
            s = BasicSMLD(full.emitters[keep], full.camera, full.n_frames, length(shifts), Dict{String,Any}())
            warm_start = quality == :iterative ? DC.LegendrePolynomial(s; degree = 1) : nothing
            c, _ = @test_logs min_level = Logging.Error driftcorrect(s; quality, dataset_mode = :continuous,
                degree = 0, maxn = 3, warm_start, max_iterations = 2)
            ex = [e.x - truth[keep[i]][1] for (i, e) in enumerate(c.emitters)]
            ey = [e.y - truth[keep[i]][2] for (i, e) in enumerate(c.emitters)]
            ex .-= sort(ex)[cld(length(ex), 2)]; ey .-= sort(ey)[cld(length(ey), 2)]
            for d in unique(e.dataset for e in s.emitters)
                m = [e.dataset == d for e in s.emitters]
                # the fixture scatters each localization by 10 nm per axis
                @test sqrt(sum(ex[m] .^ 2 .+ ey[m] .^ 2) / count(m)) <= 0.025
            end
        end
    end
end

# auto_roi applies each dataset's polynomial to all its localizations, so its region must hold
# localizations of every dataset wherever in time it has any; otherwise the fit uses all of them.
# Before 0.2.11 a dataset with none in the region kept its starting model (with a warning), and
# one the region saw only in part of its frames was corrected by an extrapolated polynomial.
@testset "auto_roi fits all localizations when its region leaves a dataset's frames out" begin
    near = jitter_fixture(points, [(0.0, 0.0)])
    far = jitter_fixture(points, [(2.5, 2.5)])
    em = vcat(near.emitters, [Emitter2DFit{Float64}(e.x, e.y, e.photons, e.bg, e.σ_x, e.σ_y, e.σ_photons, e.σ_bg;
        σ_xy = 0.0, frame = e.frame, dataset = 2) for e in far.emitters])
    s = BasicSMLD(em, IdealCamera(1:40, 1:40, 0.1), near.n_frames, 2, Dict{String,Any}())
    (_, info) = driftcorrect(s; auto_roi = true, degree = 0, maxn = 3)
    @test info.roi_indices === nothing

    sub(f) = BasicSMLD(filter(f, s.emitters), s.camera, s.n_frames, 2, Dict{String,Any}())
    @test DC._roi_frame_gaps(s, s, 2) == Int[]
    @test DC._roi_frame_gaps(s, sub(e -> e.dataset == 1), 2) == [2]
    # dataset 1 seen only in the first half of its frames, dataset 2 throughout
    @test DC._roi_frame_gaps(s, sub(e -> e.dataset == 2 || 2e.frame <= s.n_frames), 2) == [1]

    # The parts are fractions of the frames a dataset is observed in, not of all its frames. Codex
    # review round 6: in 2000 frames, localizations at frames 901, 950 and 1000 (all in one
    # twentieth of the frames), the region holding only those at frame 950 (a degree-1 fit left
    # 79 nm between the frames outside the region). Round 7: observed in frames 901-940, the
    # region holding frames 920 and 921 (78 nm). Both passed when the parts were twentieths of
    # the 2000 frames.
    em1(f) = Emitter2DFit{Float64}(1.0, 1.0, 1000.0, 10.0, 0.01, 0.01, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = 1)
    seen(fs) = BasicSMLD([em1(f) for f in fs for _ in 1:4], s.camera, 2000, 1, Dict{String,Any}())
    @test DC._roi_frame_gaps(seen((901, 950, 1000)), seen((950,)), 1) == [1]
    @test DC._roi_frame_gaps(seen((901, 950, 1000)), seen((901, 950, 1000)), 1) == Int[]
    @test DC._roi_frame_gaps(seen(901:940), seen((920, 921)), 1) == [1]
    # observed in frames 1-1000, the region missing frames 400-600 (parts 9-12 of 20): refused;
    # the region's first and last observed frames are the full data's, so only the parts see it
    @test DC._roi_frame_gaps(seen(1:1000), seen([1:399; 601:1000]), 1) == [1]
    # a region starting 30 frames in still covers every part
    @test DC._roi_frame_gaps(seen(1:1000), seen(31:1000), 1) == Int[]
end

# auto_roi sizes its region for the degree of the polynomials the fit uses, a warm start's.
@testset "auto_roi sizes its region with a warm start's degree" begin
    # Ten sites along x, one per 1 μm density bin, each localized at 21 frames spread over 100.
    # These settings ask for 21 localizations (one site) at degree 1 and 42 (two sites) at
    # degree 3. A degree-3 warm start with degree = 1 was sized for degree 1.
    rng = MersenneTwister(31)
    ems = [Emitter2DFit{Float64}(i == 0 ? 0.5 : 1.0 + i, 1.0 + 0.002randn(rng), 1000.0, 10.0, 0.01, 0.01, 0.0, 0.0;
                                 σ_xy = 0.0, frame = f, dataset = 1) for i in 0:9 for f in [1:5:96; 100]]
    s = BasicSMLD(ems, IdealCamera(1:40, 1:40, 0.1), 100, 1, Dict{String,Any}())
    kw = (; auto_roi = true, σ_loc = 0.010, σ_target = 0.001, roi_safety_factor = 0.0236, maxn = 3)
    (_, i1) = driftcorrect(s; degree = 1, kw...)
    (_, i3) = driftcorrect(s; degree = 3, kw...)
    (_, iw) = driftcorrect(s; degree = 1, warm_start = DC.LegendrePolynomial(s; degree = 3), kw...)
    @test length(i1.roi_indices) == 21 && length(i3.roi_indices) == 42
    @test iw.roi_indices == i3.roi_indices
end

@testset "A refused camera field throws without an error record" begin
    other = cc_fixture(points, [(0.0, 0.0)]; camera = IdealCamera(1:13, 1:12, 0.1))
    @test_logs min_level = Logging.Error begin
        cause = failure_root(() -> align_smld([smlds[1], other]; method = :entropy, maxn = 3))
        @test cause isa ErrorException && occursin("Images must have the same size", cause.msg)
    end
end

@testset "Healthy CC after injected methods are removed" begin
    @test_logs min_level = Logging.Error driftcorrect(smld; degree = 0, maxn = 3)
    @test_logs min_level = Logging.Error align_smld(smlds; method = :entropy, maxn = 3)
end
