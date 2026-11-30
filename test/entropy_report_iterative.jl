# The reported entropy (`ub_entropy`: info.entropy, info.history, the :iterative stopping test)
# with each localization's own term and the components' entropy per localization; the inter
# refine, which keeps the neighbor sum without the own term; and the :iterative stopping test.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

kl(C, σC, i, j) = size(C, 1) == 2 ?
    DC.divKL_2D(C[1, i], C[2, i], σC[1, i], σC[2, i], C[1, j], C[2, j], σC[1, j], σC[2, j]) :
    DC.divKL_3D(C[1, i], C[2, i], C[3, i], σC[1, i], σC[2, i], σC[3, i],
                C[1, j], C[2, j], C[3, j], σC[1, j], σC[2, j], σC[3, j])

# the k nearest other points of point i
nearest(C, i, k) = sortperm([j == i ? Inf : sum(abs2, C[:, i] .- C[:, j]) for j in axes(C, 2)])[1:k]
rows(A) = [A[d, :] for d in axes(A, 1)]

@testset "ub_entropy: own term and mean component entropy (2D and 3D)" begin
    rng = MersenneTwister(12)
    for nd in (2, 3)
        N, k = 70, 5
        C = rand(rng, nd, N); σC = 0.005 .+ 0.015 .* rand(rng, nd, N)
        # mean over i of the K-dimensional Gaussian entropy, minus the mean of
        # log((1 + sum over the k nearest others of exp(-KL)) / N)
        h = sum((nd / 2) * log(2π * ℯ) + sum(log.(σC[:, i])) for i in 1:N) / N
        t = sum(log((1 + sum(exp(-kl(C, σC, i, j)) for j in nearest(C, i, k))) / N) for i in 1:N) / N
        @test DC.ub_entropy(rows(C)..., rows(σC)...; maxn = k) ≈ h - t rtol = 1e-12
    end
    # three coincident identical Gaussians: the mixture is one Gaussian, entropy log(2πe σ²) in 2D
    # (before 0.2.11 the value was -9.56, below the mixture's -6.37)
    σ = fill(0.01, 3); z = zeros(3)
    @test DC.ub_entropy(z, z, σ, σ; maxn = 2) ≈ log(2π * ℯ * 0.01^2) rtol = 1e-12
    # 101 coincident Gaussians at each of two centers 1 μm apart, maxn = 100 (each localization's
    # neighbors all at its own center): the mixture's entropy is log(2πe σ²) + log 2, and the
    # truncated bound with the mixture weight 1/N gives it (with 1/(k + 1) it gave log(2πe σ²))
    σ = fill(0.01, 202); x = [fill(0.0, 101); fill(1.0, 101)]; y = zeros(202)
    @test DC.ub_entropy(x, y, σ, σ; maxn = 100) ≈ log(2π * ℯ * 0.01^2) + log(2) rtol = 1e-12
end

@testset "The inter refine keeps the neighbor sum without the own term" begin
    rng = MersenneTwister(13)
    Np, Nr, k = 30, 40, 5
    P = rand(rng, 2, Np); R = rand(rng, 2, Nr)
    σP = 0.005 .+ 0.015 .* rand(rng, 2, Np); σR = 0.005 .+ 0.015 .* rand(rng, 2, Nr)
    θ = [0.003, -0.002]
    C = hcat(P .- θ, R); σC = hcat(σP, σR)
    expected = DC.entropy_HD(σP[1, :], σP[2, :]) -
               sum(log(sum(exp(-kl(C, σC, i, j)) for j in nearest(C, i, k)) / k) for i in 1:Np) / Np
    got = DC.costfun_entropy_inter_2D_merged(θ, rows(P)..., rows(σP)..., rows(R)..., rows(σR)..., k,
                                             DC.InterShift(2))
    @test got ≈ expected rtol = 1e-12

    # Why: its pull reaches a partner across the cross-correlation seed's 50 nm bin. Ten points at
    # 2 nm precision, the second acquisition 20 nm to the right: the seed is 0, and with the own
    # term (exp(-50) at 10 σ) the refine stayed there and both paths returned 0 nm.
    pts = [(0.5i - 0.012, 1.0) for i in 1:10]
    em(x, y, d) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.002, 0.002, 0.0, 0.0; σ_xy = 0.0, frame = 1, dataset = d)
    cam = IdealCamera(1:64, 1:64, 0.1)
    s1 = BasicSMLD([em(x, y, 1) for (x, y) in pts], cam, 1, 1, Dict{String, Any}())
    s2 = BasicSMLD([em(x + 0.020, y, 1) for (x, y) in pts], cam, 1, 1, Dict{String, Any}())
    (_, ia) = align_smld([s1, s2]; method = :entropy)
    @test ia.shifts[2][1] ≈ 0.020 atol = 0.001
    s12 = BasicSMLD([[em(x, y, 1) for (x, y) in pts]; [em(x + 0.020, y, 2) for (x, y) in pts]], cam, 1, 2,
                    Dict{String, Any}())
    (_, id) = driftcorrect(s12; degree = 0)
    @test id.model.inter[2].dm[1] - id.model.inter[1].dm[1] ≈ 0.020 atol = 0.001
end

@testset ":iterative progress is measured on the drift-dependent entropy" begin
    # The entropy is the mean component entropy (the constant, here -6) plus the mean neighbor
    # term. A pass that lowers the neighbor term by 0.5% must not count as a plateau; before
    # 0.2.11 the test divided by an entropy dominated by an N-scaled sum (about -3e5 for 1e5
    # localizations), and that pass looked like 3e-8.
    c = -6.0
    @test DC._entropy_progress(c + 2.0, c + 1.99, c) ≈ 0.005
    @test DC._entropy_progress(c + 2.0, c + 2.01, c) < 0
end

function three_datasets(k_on)
    Random.seed!(21)
    (truth, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 3,
            nframes = 300, framerate = 50.0, ndims = 2, zrange = [0.0, 1.0]);
        pattern = Nmer2D(n = 4, d = 0.2),
        molecule = GenericFluor(; photons = 5000.0, k_on, k_off = 50.0),
        camera = IdealCamera(1:32, 1:32, 0.1))
    drift = DC.LegendrePolynomial(truth; degree = 2, initialize = "random", rscale = 0.05)
    return DC.applydrift(truth, drift)
end

@testset ":iterative runs while passes lower the entropy" begin
    # Three datasets. Sparse (about 140 localizations): the first pass raised the entropy, and
    # before 0.2.11 that pass was kept whole and reported as converged. Denser (about 1600),
    # registered: the second pass still lowers the drift-dependent entropy by 1e-3 of itself, and
    # before 0.2.11 the loop stopped after the first pass whatever the improvement.
    for mode in (:registered, :continuous), k_on in (0.05, 0.5)
        min_history = mode == :registered && k_on == 0.5 ? 3 : 1
        s = three_datasets(k_on)
        (_, info) = driftcorrect(s; quality = :iterative, dataset_mode = mode)
        @test info.converged
        @test length(info.history) >= min_history
        # continuous: a pass that raises the entropy is undone. Registered: the arbiter's
        # shifts stand, so only the history before the last entry must fall.
        @test issorted(mode == :continuous ? info.history : info.history[1:end-1]; rev = true)
        # the returned model is the one whose entropy the history ends with
        @test info.entropy ≈ info.history[end] rtol = 1e-12
        # iterations counts the singlepass start and the kept passes, as the history does
        @test info.iterations == length(info.history)
    end
end

@testset "Registered :iterative keeps the arbiter's shift when the entropy prefers another" begin
    # 40 sites on a 500 nm grid at 2 nm precision, the second dataset 20 nm to the right inside the
    # same 50 nm bins, plus one spot localized 60 times per dataset at the same place. The
    # merged-cloud entropy (dominated by the spot) rates 0 nm better than the 20 nm the arbiter
    # finds. Continuing a model at 0 nm (the :fft result before its shifts were resolved below the
    # histogram bin) undid the 20 nm pass (Codex review round 6).
    em = Emitter2DFit{Float64}[]
    for d in 1:2, i in 0:7, j in 0:4
        push!(em, Emitter2DFit{Float64}(0.6 + 0.5i + (d == 2 ? 0.020 : 0.0), 0.6 + 0.5j, 1000.0, 10.0,
                                        0.002, 0.002, 0.0, 0.0; σ_xy = 0.0, frame = 1, dataset = d))
    end
    for d in 1:2, r in 1:60
        push!(em, Emitter2DFit{Float64}(2.3, 2.9, 1000.0, 10.0, 0.002, 0.002, 0.0, 0.0;
                                        σ_xy = 0.0, frame = r, dataset = d))
    end
    s = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 60, 2, Dict{String, Any}())
    (_, ifft) = driftcorrect(s; quality = :fft, degree = 0)
    (_, isp) = driftcorrect(s; degree = 0)
    shift(i) = 1000 * (i.model.inter[2].dm[1] - i.model.inter[1].dm[1])
    # the cross-correlation resolved below its 50 nm bin (before 0.2.11, 0 nm)
    @test shift(ifft) ≈ 20 atol = 0.5
    @test shift(isp) ≈ 20 atol = 0.5
    ifft.model.inter[2].dm .= ifft.model.inter[1].dm   # a model at 0 nm, continued
    (_, icont) = driftcorrect(s, ifft; max_iterations = 2)
    @test shift(icont) ≈ 20 atol = 0.5
end

@testset "Continuation compares each pass with its own starting entropy" begin
    s = three_datasets(0.05)
    # a :singlepass result has no history: the first continued pass is compared with the
    # starting model's entropy (before 0.2.11 a rise was kept)
    (_, i1) = driftcorrect(s; degree = 2, dataset_mode = :continuous)
    (_, i2) = driftcorrect(s, i1; max_iterations = 2)
    @test i2.history[1] ≈ i1.entropy rtol = 1e-12
    @test issorted(i2.history; rev = true)
    @test i2.entropy ≈ i2.history[end] rtol = 1e-12
    # a result fit with another maxn: its history is not comparable, the baseline is recomputed
    # (before, a real improvement was rejected against the old maxn's value)
    (_, i3) = driftcorrect(s; quality = :iterative, maxn = 1)
    (_, i4) = driftcorrect(s, i3; maxn = 100, max_iterations = 2)
    @test i4.iterations == length(i4.history)
    # a continuation's history is its own, from the model it was given on its data and maxn
    # (appending to i3's maxn-1 history showed a pass that raised the entropy as a fall)
    @test i4.history[1] ≈ DC._compute_entropy(DC.correctdrift(s, i3.model), 100) rtol = 1e-12
    @test issorted(i4.history[1:end-1]; rev = true)   # registered: the last pass may stand
    (_, i5) = driftcorrect(s, i3; maxn = 1, max_iterations = 0)
    @test i5.iterations == 1 && length(i5.history) == 1
end
