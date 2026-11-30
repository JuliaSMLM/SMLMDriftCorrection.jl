# Chunks of one acquisition can differ in length: chunk_smld gives each chunk frames_per_chunk
# frames and the last chunk also the remainder. Each chunk's polynomials span its own frames, so
# a chunk's end is its last frame and drift_trajectory draws the chunks on the acquisition's
# frame axis. Before 0.2.11 every chunk used the longest chunk's frame count: here the trajectory
# had 1005 points for 1001 frames, chunk 2 started at frame 336 instead of 334, and the drift at
# the end of chunks 1 and 2 was evaluated 2 frames past their last frame.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

@testset "Chunks of unequal length: each chunk spans its own frames" begin
    Random.seed!(11)
    (truth, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 1,
            nframes = 1001, framerate = 50.0, ndims = 2, zrange = [0.0, 1.0]);
        pattern = Nmer2D(n = 4, d = 0.2),
        molecule = GenericFluor(; photons = 5000.0, k_on = 0.5, k_off = 50.0),
        camera = IdealCamera(1:32, 1:32, 0.1))
    drift = DC.LegendrePolynomial(truth; degree = 2, initialize = "random", rscale = 0.1)
    smld = DC.applydrift(truth, drift)

    # 1001 frames in 3 chunks: 333, 333 and 335 frames
    @test DC._chunk_frame_counts(DC.chunk_smld(smld; n_chunks = 3)) == [333, 333, 335]

    (_, info) = driftcorrect(smld; dataset_mode = :continuous, n_chunks = 3)
    m = info.model
    @test [DC._frame_count(m.intra[n]) for n in 1:3] == [333, 333, 335]
    # a chunk's end is its own last frame
    @test DC.endpoint_drift(m.intra[1]) == DC.evaluate_drift(m.intra[1], 333)

    # the trajectory covers the acquisition's frames once, in order
    traj = drift_trajectory(m)
    @test traj.frames == 1:1001
    @test traj.dataset == [fill(1, 333); fill(2, 333); fill(3, 335)]
    # global frame g of a chunk is its own frame plus the frames of the chunks before it
    for (g, n, f) in ((333, 1, 333), (334, 2, 1), (667, 3, 1), (1001, 3, 335))
        @test traj.dataset[g] == n
        @test [traj.x[g], traj.y[g]] ≈ DC.drift_at_frame(m, n, f)
    end
    # one chunk alone: its own frames
    @test drift_trajectory(m; dataset = 2).frames == 1:333
    # cumulative: each chunk starts where the previous one ended, at that chunk's last frame
    tc = drift_trajectory(m; cumulative = true)
    @test [tc.x[334], tc.y[334]] ≈ [tc.x[333], tc.y[333]]
    @test [tc.x[667], tc.y[667]] ≈ [tc.x[666], tc.y[666]]
    # a frame range is clipped to each chunk's own frames
    @test drift_trajectory(m; frames = 331:335).frames == [331:333; 664:666; 997:1001]

    # A model from before 0.2.11 has the longest chunk's count on every chunk. Continuation
    # re-expresses its polynomials over each chunk's own frames without changing the drift at any
    # frame (resetting the counts moved its correction before any fit; keeping them left the
    # trajectory 1005 frames long and the chunk ends past the chunks).
    old = deepcopy(info)
    DC._set_frame_counts!(old.model, fill(335, 3))
    (_, i0) = driftcorrect(smld, old; max_iterations = 0)
    @test [DC._frame_count(i0.model.intra[n]) for n in 1:3] == [333, 333, 335]
    @test all(DC.drift_at_frame(i0.model, n, f) ≈ DC.drift_at_frame(old.model, n, f)
              for n in 1:3 for f in (1, 100, 333))
    @test length(drift_trajectory(i0.model).frames) == 1001

    # A warm start takes the input's frame counts. This model seeding three registered datasets
    # of 335 frames threw a DomainError at frame 334 of the first.
    s3 = DC.chunk_smld(smld; n_chunks = 3).smld
    for e in s3.emitters
        e.dataset < 3 && (e.frame += 2)
    end
    (_, iw) = driftcorrect(s3; warm_start = m, quality = :fft)
    @test [DC._frame_count(iw.model.intra[n]) for n in 1:3] == fill(335, 3)
    # the README's workflow: a model from a shorter acquisition seeds a longer one (it threw a
    # DomainError past frame 500), and the result can be continued
    short = BasicSMLD(filter(e -> e.frame <= 500, smld.emitters), smld.camera, 500, 1, Dict{String,Any}())
    (_, is) = driftcorrect(short)
    (_, il) = driftcorrect(smld; warm_start = is.model)
    @test DC._frame_count(il.model.intra[1]) == 1001 && il.model.n_frames == 1001
    @test driftcorrect(smld, il; max_iterations = 1)[2] isa DriftInfo
    # a warm start for another number of datasets seeds the datasets both have
    (_, i3) = driftcorrect(smld; warm_start = m, quality = :fft)
    @test i3.model.ndatasets == 1 && DC._frame_count(i3.model.intra[1]) == 1001
    @test i3.model.intra[1].dm[1].coefficients == m.intra[1].dm[1].coefficients
    # one of other spatial dimensions is refused
    @test_throws ArgumentError driftcorrect(smld; warm_start = DC.LegendrePolynomial(3, 1, 1001))
end
