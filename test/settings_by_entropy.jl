# Several settings on one long simulated acquisition whose drift is known: the setting kept must
# be the one with the smallest true error, and the plotted curve must be the drift subtracted.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

Random.seed!(3)
nf = 10000
(smld_true, _) = simulate(
    StaticSMLMConfig(density = 0.5, σ_psf = 0.13, minphotons = 300, ndatasets = 1,
                     nframes = nf, framerate = 10.0);
    pattern = Nanoruler2D(n = 3, spacing = 0.04),
    molecule = GenericFluor(photons = 1.4e4, k_off = 2.5, k_on = 0.02),
    camera = IdealCamera(64, 64, 0.1))
t = (0:nf-1) ./ (nf - 1)
dx = 0.32 .* t .+ 0.04 .* sin.(3π .* t)               # μm: a line with a slow wave
dy = -0.21 .* t .+ 0.03 .* (cos.(2.4π .* t) .- 1)
smld_drifted = deepcopy(smld_true)
for e in smld_drifted.emitters
    e.x += dx[e.frame]
    e.y += dy[e.frame]
end
frames = [e.frame for e in smld_drifted.emitters]
subtracted(c, f) = [getfield(a, f) - getfield(b, f) for (a, b) in zip(smld_drifted.emitters, c.emitters)]
spread(v) = sqrt(sum(abs2, v .- sum(v) / length(v)) / length(v))   # a constant offset is no error
rms_error(c) = 1000 * hypot(spread(subtracted(c, :x) .- dx[frames]), spread(subtracted(c, :y) .- dy[frames]))

configs = [DriftConfig(; dataset_mode = :continuous, degree, chunk_frames)
           for (degree, chunk_frames) in [(3, 2500), (2, 0), (2, 4000)]]
single = [driftcorrect(smld_drifted, c) for c in configs]

@testset "several settings: the lowest entropy is the smallest true error" begin
    err = [rms_error(c) for (c, _) in single]
    entropy = [info.entropy for (_, info) in single]
    @test err[1] < 1 < 5 < err[3] < err[2]          # nm: the settings do differ
    @test sortperm(entropy) == sortperm(err)
    @test isempty(single[1][2].candidates)

    (c, info) = driftcorrect(smld_drifted, configs[[2, 1]])
    @test rms_error(c) < 1
    @test [x.config for x in info.candidates] == configs[[2, 1]]
    @test [x.entropy for x in info.candidates] ≈ entropy[[2, 1]]
    @test info.entropy == info.candidates[2].entropy
    @test info.model.ndatasets == 4                  # the kept model, 2500-frame chunks

    @test_throws ArgumentError driftcorrect(smld_drifted, DriftConfig[])
    @test_throws ArgumentError driftcorrect(smld_drifted, [DriftConfig(maxn = 50), DriftConfig(maxn = 100)])
end

# Rings seen about twice per fluorophore, 926 localizations in 10000 frames: a chunk laid microns away
# on other rings had a lower entropy than the setting that is 9 nm off, and was returned (2254 nm).
@testset "several settings: a drift that jumps by microns between chunks is not chosen" begin
    Random.seed!(74)
    (sparse, _) = simulate(
        StaticSMLMConfig(density = 0.5, σ_psf = 0.13, minphotons = 100, ndatasets = 1,
                         nframes = nf, framerate = 10.0);
        pattern = Nmer2D(n = 8, d = 0.1),
        molecule = GenericFluor(photons = 3000.0, k_off = 2.5, k_on = 0.002),
        camera = IdealCamera(64, 64, 0.1))
    wx = 0.3 .* t .+ 0.04 .* sin.(3π .* t)
    wy = -0.2 .* t .+ 0.03 .* (cos.(2.4π .* t) .- 1)
    for e in sparse.emitters
        e.x += wx[e.frame]
        e.y += wy[e.frame]
    end
    (c, info) = driftcorrect(sparse, [DriftConfig(; dataset_mode = :continuous, degree, chunk_frames)
                                      for (degree, chunk_frames) in [(3, 2500), (2, 5000)]])
    off(f, w) = spread([getfield(a, f) - getfield(b, f) - w[a.frame] for (a, b) in zip(sparse.emitters, c.emitters)])
    @test 1000 * hypot(off(:x, wx), off(:y, wy)) < 50
    @test length(info.candidates) == 2               # the one left out is listed too

    # the step from the end of one chunk to the start of the next, shifts included
    model = DC.LegendrePolynomial(2, 3, 100; degree = 1)
    model.intra[1].dm[1].coefficients .= 0.1         # chunk 1 runs from -0.1 to 0.1 μm in x
    model.inter[2].dm .= [0.1, 0.0]
    model.inter[3].dm .= [0.1, 1.5]
    @test DC._boundary_jump(model) ≈ 1.5
end

@testset "drift_trajectory: the curve against the drift subtracted" begin
    for (c, info) in single
        applied = subtracted(c, :x)
        traj = drift_trajectory(info.model)
        @test maximum(abs, applied .- traj.x[frames]) < 1e-9
        chained = drift_trajectory(info.model; cumulative = true)
        @test chained.x[1] ≈ traj.x[1] atol = 1e-9   # both start at the drift of frame 1
        @test chained.y[1] ≈ traj.y[1] atol = 1e-9
    end
    # one dataset has no later shift to leave out: the curves are the same
    model = single[2][2].model
    @test drift_trajectory(model; cumulative = true).x ≈ drift_trajectory(model).x atol = 1e-9
    # a later dataset requested alone: its polynomial without its shift
    model = single[1][2].model
    alone = drift_trajectory(model; dataset = 2, cumulative = true)
    @test alone.x ≈ drift_trajectory(model; dataset = 2).x .- model.inter[2].dm[1] atol = 1e-9
end
