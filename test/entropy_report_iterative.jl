# The reported entropy (`ub_entropy`: info.entropy, info.history, the :iterative stopping test)
# with each localization's own term and the components' entropy per localization, and the
# :iterative stopping test.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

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

@testset "The drift-independent part of the reported entropy" begin
    # ub_entropy less _entropy_constant (mean component entropy + log(N/(k+1))) is the neighbor
    # term, between 0 (all k neighbors coincide and share the precision) and log(k+1) (none overlaps)
    em(x, y; σ = 0.005) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = 1, dataset = 1)
    smld_of(e) = BasicSMLD(e, IdealCamera(1:128, 1:128, 0.1), 1, 1, Dict{String, Any}())
    k = 5
    far = smld_of([em(1.0 + 0.5i, 1.0) for i in 1:12])
    same = smld_of([em(1.0, 1.0) for _ in 1:12])
    ub(sd) = DC._compute_entropy(sd, k)
    @test ub(far) - DC._entropy_constant(far, k) ≈ log(k + 1) atol = 1e-9
    @test ub(same) - DC._entropy_constant(same, k) ≈ 0 atol = 1e-9
    # coincident positions with unequal precisions do not reach the constant
    mixed = smld_of([em(1.0, 1.0; σ = iseven(i) ? 0.005 : 0.010) for i in 1:12])
    @test ub(mixed) - DC._entropy_constant(mixed, k) > 0.01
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
    # before 0.2.11 that improvement was measured against the whole entropy and fell below the
    # plateau threshold, which ended the loop at its first test.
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
    # 40 sites on a 500 nm grid at 2 nm precision, the second dataset 200 nm to the right, plus one
    # spot localized 60 times per dataset at the same place. The merged-cloud entropy (dominated
    # by the spot) rates 0 nm better than the 200 nm the cross-correlation and the overlap arbiter
    # find. A registered pass that moves a model at 0 nm to 200 nm raises the entropy; undoing
    # it whole, as continuous mode does, would discard the arbiter's shift.
    em = Emitter2DFit{Float64}[]
    for d in 1:2, i in 0:7, j in 0:4
        push!(em, Emitter2DFit{Float64}(0.625 + 0.5i + (d == 2 ? 0.200 : 0.0), 0.625 + 0.5j, 1000.0, 10.0,
                                        0.002, 0.002, 0.0, 0.0; σ_xy = 0.0, frame = 1, dataset = d))
    end
    for d in 1:2, r in 1:60
        push!(em, Emitter2DFit{Float64}(2.3, 2.9, 1000.0, 10.0, 0.002, 0.002, 0.0, 0.0;
                                        σ_xy = 0.0, frame = r, dataset = d))
    end
    s = BasicSMLD(em, IdealCamera(1:64, 1:64, 0.1), 60, 2, Dict{String, Any}())
    shift(m) = 1000 * (m.inter[2].dm[1] - m.inter[1].dm[1])
    (_, ifft) = driftcorrect(s; quality = :fft, degree = 0)
    @test shift(ifft.model) ≈ 200 atol = 0.5
    at0 = deepcopy(ifft.model)
    at0.inter[2].dm .= at0.inter[1].dm
    # the premise: the entropy prefers 0 nm
    @test DC._compute_entropy(DC.correctdrift(s, at0), 100) <
          DC._compute_entropy(DC.correctdrift(s, ifft.model), 100)
    ifft.model.inter[2].dm .= ifft.model.inter[1].dm   # a model at 0 nm, continued
    (_, icont) = driftcorrect(s, ifft; max_iterations = 2)
    @test shift(icont.model) ≈ 200 atol = 0.5
    @test icont.converged
end

@testset "Registered :iterative keeps the intra models with the lower entropy when a pass raises it" begin
    # Simulated inputs of three 500-frame datasets with few localizations and a degree-2 drift. The
    # :singlepass result is continued one pass at a time (convergence_tol = Inf) until a pass raises
    # the entropy. That pass's inter shifts stand, and of the intra models before it and its own the
    # ones with the lower entropy at those shifts are kept. The degree-0 test above never reaches
    # this choice, since its two intra models are equal.
    raised = 0
    for seed in (1, 3, 5)
        Random.seed!(seed)
        (truth, _) = simulate(StaticSMLMConfig(; density = 5.0, σ_psf = 0.13, minphotons = 50, ndatasets = 3,
                nframes = 500, framerate = 50.0, ndims = 2, zrange = [0.0, 1.0]);
            pattern = Nmer2D(n = 4, d = 0.2),
            molecule = GenericFluor(photons = 5000.0, k_on = 0.08, k_off = 50.0),
            camera = IdealCamera(1:32, 1:32, 0.1))
        Random.seed!(seed + 100)
        s = DC.applydrift(truth, DC.LegendrePolynomial(truth; degree = 2, initialize = "random", rscale = 0.035))
        (_, info) = driftcorrect(s; maxn = 30)
        before = info.model
        found = false
        for _ in 1:8
            before = deepcopy(info.model)
            log = IOBuffer()
            (_, info) = with_logger(ConsoleLogger(log)) do
                driftcorrect(s, info; max_iterations = 1, convergence_tol = Inf, maxn = 30, verbose = 1)
            end
            found = occursin("raised the entropy", String(take!(log)))
            found && break
        end
        found || continue
        raised += 1
        # the intra models of that pass, made as the pass makes them
        after = deepcopy(before)
        full = DC.correctdrift(s, before)
        x_all, σ_all = DC._coordinates(full.emitters, 2)
        for n in 1:3
            DC.findintra!(after.intra[n], DC.apply_inter_only(s, before), n, 30; skip_init = true,
                ref_coords = (; x_all, σ_all, ds_all = [e.dataset for e in full.emitters], exclude_dataset = n))
        end
        entropies = map((before, after)) do m
            for n in 1:3
                m.inter[n].dm .= info.model.inter[n].dm
            end
            DC._compute_entropy(DC.correctdrift(s, m), 30)
        end
        kept = entropies[1] < entropies[2] ? before : after
        @test info.converged
        @test info.entropy ≈ minimum(entropies) rtol = 1e-9
        @test all(info.model.intra[n].dm[d].coefficients ≈ kept.intra[n].dm[d].coefficients for n in 1:3, d in 1:2)
    end
    @test raised > 0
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

@testset "A continued :fft result counts its own history" begin
    rng = MersenneTwister(10)
    em(x, y, f, d) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, 0.005, 0.005, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
    S = [(1.0 + 10rand(rng), 1.0 + 10rand(rng)) for _ in 1:60]
    s = BasicSMLD([em(x + 0.005randn(rng) + (d - 1) * 0.03, y + 0.005randn(rng), r, d) for d in 1:2 for (x, y) in S for r in 1:3],
                  IdealCamera(1:128, 1:128, 0.1), 3, 2, Dict{String, Any}())
    (_, f) = driftcorrect(s; quality = :fft, degree = 0)
    (_, c) = driftcorrect(s, f; max_iterations = 2)
    @test c.iterations == length(c.history)
end

@testset "A continuation fits all localizations and reports no region" begin
    # Before 0.2.11 a continuation copied the region indices of the result it was given,
    # although it fits every localization of its input.
    s = three_datasets(0.05)
    (_, i1) = driftcorrect(s; degree = 1)
    with_roi = DC.DriftInfo(; model = i1.model, elapsed_s = i1.elapsed_s, backend = i1.backend,
        iterations = i1.iterations, converged = i1.converged, entropy = i1.entropy, history = i1.history,
        roi_indices = collect(1:10), residual_correlation = i1.residual_correlation)
    (_, i2) = driftcorrect(s, with_roi; max_iterations = 0)
    @test i2.roi_indices === nothing
end
