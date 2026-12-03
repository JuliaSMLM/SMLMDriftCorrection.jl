# The reported entropy (`ub_entropy`: info.entropy, info.history, the :iterative stopping test)
# with each localization's own term and the components' entropy per localization, and the
# :iterative stopping test.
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
    # (before 0.2.12 the value was -9.56, below the mixture's -6.37)
    σ = fill(0.01, 3); z = zeros(3)
    @test DC.ub_entropy(z, z, σ, σ; maxn = 2) ≈ log(2π * ℯ * 0.01^2) rtol = 1e-12
    # 101 coincident Gaussians at each of two centers 1 μm apart, maxn = 100 (each localization's
    # neighbors all at its own center): the mixture's entropy is log(2πe σ²) + log 2, and the
    # truncated bound with the mixture weight 1/N gives it (with 1/(k + 1) it gave log(2πe σ²))
    σ = fill(0.01, 202); x = [fill(0.0, 101); fill(1.0, 101)]; y = zeros(202)
    @test DC.ub_entropy(x, y, σ, σ; maxn = 100) ≈ log(2π * ℯ * 0.01^2) + log(2) rtol = 1e-12
end
