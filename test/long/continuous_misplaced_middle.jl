# Continuous mode, sparse data, three 2000-frame chunks with the middle one observed only in
# frames 2900-3100 (Codex review round 6). The middle chunk shares no more sites with the others
# than chance, so a warning names it and it is placed by interpolation; the last chunk, fully
# observed, shares its sites with chunk 1 and must be placed against it. Before 0.2.11 it
# followed the misplaced middle chunk: 0.4-4.2 μm off on these seeds (7.6 μm in the review),
# against 1-12 nm now. The middle chunk is placed by interpolating the drift between chunks 1
# and 3 (Claude review round 7: extrapolated from its own polynomial it was 1-24 μm off; now
# 2-14 nm on seeds 201-205).
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

function sparse_three_chunks(seed)
    Random.seed!(seed)
    (s0, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
            nframes = 6000, framerate = 50.0, ndims = 2, zrange = [-0.4, 0.4]);
        pattern = Nmer2D(n = 1, d = 0.0), molecule = GenericFluor(; photons = 3000.0, k_on = 0.01, k_off = 10.0),
        camera = IdealCamera(1:96, 1:96, 0.125))
    truth = [e for e in s0.emitters if !(2001 <= e.frame <= 4000) || 2900 <= e.frame <= 3100]
    drifted = deepcopy(truth)
    for e in drifted
        t = (e.frame - 1) / 5999
        e.x += 0.10t + 0.03sin(2π * 0.7t)
        e.y += -0.06t + 0.04t^2 + 0.02sin(2π * 1.1t)
    end
    return truth, BasicSMLD(drifted, s0.camera, 6000, 1, Dict{String, Any}())
end

@testset "Continuous: the last chunk is placed against chunk 1 past a misplaced middle chunk" begin
    for seed in (201, 202), quality in (:singlepass, :iterative)
        (truth, s) = sparse_three_chunks(seed)
        (c, info) = @test_logs (:warn, r"chunk\(s\) \[2\]:") match_mode = :any driftcorrect(s;
            dataset_mode = :continuous, chunk_frames = 2000, degree = 2, quality = quality)
        chunk = [(e.frame - 1) ÷ 2000 + 1 for e in truth]
        dx = [c.emitters[i].x - truth[i].x for i in eachindex(truth)]
        dy = [c.emitters[i].y - truth[i].y for i in eachindex(truth)]
        avg(v) = sum(v) / length(v)
        off(k) = 1000 * hypot(avg(dx[chunk .== k]) - avg(dx[chunk .== 1]), avg(dy[chunk .== k]) - avg(dy[chunk .== 1]))
        @test off(3) < 30
        # the middle chunk itself, placed between chunks 1 and 3 (before: 1-24 μm off)
        @test off(2) < 30
    end
end
