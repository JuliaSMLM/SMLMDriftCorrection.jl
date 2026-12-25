# The sum all entropy fits minimize (`NeighborSum`), against its definition: value, derivative, the
# parabola that scales the first step, and what the fit does with them.
using Test, SMLMDriftCorrection, Random

const DC = SMLMDriftCorrection

# A dataset of n localizations with random positions, precisions and Φ, and n_ref others that stay.
function random_sum(rng, nd; n = 60, n_ref = 40, parameters = 2, k = 8, own = true)
    x, x_ref = 0.1 .* rand(rng, nd, n), 0.1 .* rand(rng, nd, n_ref)
    σ, σ_ref = 0.005 .+ 0.015 .* rand(rng, nd, n), 0.005 .+ 0.015 .* rand(rng, nd, n_ref)
    Φ = 2 .* rand(rng, parameters, n) .- 1
    return DC.NeighborSum(x, σ, Φ, k; own, x_ref, σ_ref), (; x, σ, Φ, x_ref, σ_ref, k, own)
end

# The cost from its definition: the mean over the dataset's localizations i of
# -log(Σ_j exp(-KL(i ‖ j)) / terms), j over the k nearest others at θ, plus i itself with `own`.
function cost_by_definition(d, θ)
    x = hcat(d.x .- θ' * d.Φ, d.x_ref); σ = hcat(d.σ, d.σ_ref); n = size(d.x, 2)
    kl(i, j) = sum(log(σ[a, j] / σ[a, i]) + (σ[a, i]^2 + (x[a, i] - x[a, j])^2) / (2 * σ[a, j]^2) - 0.5
                   for a in axes(x, 1))
    return -sum(1:n) do i
        others = sort(setdiff(axes(x, 2), i); by = j -> sum(abs2, x[:, i] .- x[:, j]))[1:d.k]
        log((d.own + sum(j -> exp(-kl(i, j)), others)) / (d.k + d.own))
    end / n
end

@testset "Neighbor cost, its derivative and its upper parabola: $(nd)D, own term $own" for nd in (2, 3), own in (true, false)
    rng = MersenneTwister(11)
    q, d = random_sum(rng, nd; own)
    θ = 0.003 .* randn(rng, 2, nd)
    DC.find_neighbors!(q, θ)
    G = zeros(2, nd)
    c = DC.neighbor_cost!(G, q, θ)
    @test c ≈ cost_by_definition(d, θ) rtol = 1e-12
    @test DC.neighbor_cost!(nothing, q, θ) == c
    cost(δ) = DC.neighbor_cost!(nothing, q, θ .+ δ)
    for i in eachindex(θ)
        step = zeros(2, nd)
        step[i] = 1e-6
        @test G[i] ≈ (cost(step) - cost(-step)) / 2e-6 atol = 1e-6
    end
    H = DC.curvature(q, θ)
    above = map(1:200) do _
        δ = exp10(rand(rng) * 4 - 5) .* randn(rng, 2, nd)
        c + sum(G .* δ) + sum(δ[:, a]' * H[:, :, a] * δ[:, a] for a in 1:nd) / 2 - cost(δ)
    end
    @test minimum(above) > -1e-10
end

@testset "The exponential used in the sum" begin
    x = -exp10.(range(-8, log10(699), 20000))
    @test maximum(abs.(DC._exp_neg.(x) ./ exp.(x) .- 1)) < 1e-15
    @test DC._exp_neg(0.0) == 1.0
    @test 0 <= DC._exp_neg(-1.0e6) < 1e-300
end

@testset "Without the own term a far partner keeps its pull" begin
    # One localization 60 σ from its only possible partner: exp(-1800) is 0 in double precision,
    # and the sum's logarithm and derivative must still be those of the distance.
    σ = 0.002
    q = DC._shift_sum([0.12; 0.0;;], fill(σ, 2, 1), zeros(2, 1), fill(σ, 2, 1), 1)
    DC.find_neighbors!(q, zeros(1, 2))
    G = zeros(1, 2)
    @test DC.neighbor_cost!(G, q, zeros(1, 2)) ≈ 0.12^2 / (2σ^2) rtol = 1e-12
    @test G ≈ [-0.12/σ^2 0.0] rtol = 1e-12
    @test DC.fit_drift(q, zeros(1, 2)) ≈ [0.12 0.0] atol = 1e-6
end

@testset "A fit ends where the derivative, penalties included, is zero" begin
    rng = MersenneTwister(4)
    q, _ = random_sum(rng, 2; n = 300, n_ref = 200, k = 30)
    pull = DC.Pull(50.0, [1.0, -0.5], [0.004, -0.002])
    DC.find_neighbors!(q, zeros(2, 2))
    θ = DC.minimize_cost(q, zeros(2, 2), [pull])
    G = zeros(2, 2)
    DC.neighbor_cost!(G, q, θ)
    G .+= 2 * pull.weight .* pull.Φ .* (θ' * pull.Φ .- pull.target)'
    @test maximum(abs, G) < 1e-2
    penalized(t) = DC.neighbor_cost!(nothing, q, t) + pull.weight * sum(abs2, t' * pull.Φ .- pull.target)
    @test penalized(θ) < penalized(zeros(2, 2))
end

@testset "Cubic drifts that agree at the first, middle and last frames are not one drift" begin
    # P_1 - P_3 is 0 at t = -1, 0 and 1 and reaches 0.96 between: `moved` cannot see it.
    n = 40
    t = range(-1, 1; length = n)
    basis(t) = [t (3t^2 - 1) / 2 (5t^3 - 3t) / 2]'
    q = DC.NeighborSum(rand(MersenneTwister(1), 2, n), fill(0.01, 2, n), reduce(hcat, basis.(t)), 10; own = true,
                       Φ_test = reduce(hcat, basis.((-1.0, 0.0, 1.0))))
    a, b = zeros(3, 2), [0.1 0.0; 0.0 0.0; -0.1 0.0]
    @test DC.moved(q, a, b) < 1e-12
    @test DC._same_fit(a, zeros(3, 2))
    @test !DC._same_fit(a, b)
end
