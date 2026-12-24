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

    (c, info) = driftcorrect(smld_drifted, configs)
    @test rms_error(c) < 1
    @test [x.config for x in info.candidates] == configs
    @test argmin([x.entropy for x in info.candidates]) == 1
    @test info.entropy == minimum(x.entropy for x in info.candidates)
    @test info.model.ndatasets == 4                  # the kept model, 2500-frame chunks

    # the order in which settings are given does not matter
    (c2, info2) = driftcorrect(smld_drifted, configs[[2, 1]])
    @test rms_error(c2) < 1
    @test argmin([x.entropy for x in info2.candidates]) == 2

    @test isempty(single[1][2].candidates)
    @test_throws ArgumentError driftcorrect(smld_drifted, DriftConfig[])
    @test_throws ArgumentError driftcorrect(smld_drifted, [DriftConfig(maxn = 50), DriftConfig(maxn = 100)])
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
end
