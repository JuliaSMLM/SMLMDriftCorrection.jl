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
end
