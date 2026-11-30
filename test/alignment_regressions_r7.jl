# Alignment bugs found in review round 7 (Codex), fixed in 0.2.11.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

em(x, y, f, d; σ = 0.005) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
smld_of(em, nf, nd) = BasicSMLD(em, IdealCamera(1:128, 1:128, 0.1), nf, nd, Dict{String, Any}())
rel(info, d) = 1000 .* (info.model.inter[d].dm .- info.model.inter[1].dm)
function separated(rng, n, sep; lo = 1.0, hi = 11.0)
    S = Tuple{Float64,Float64}[]
    while length(S) < n
        p = (lo + (hi - lo) * rand(rng), lo + (hi - lo) * rand(rng))
        all(q -> hypot(p[1] - q[1], p[2] - q[2]) > sep, S) && push!(S, p)
    end
    return S
end

@testset "Continuous: a symmetric sample does not fool the chance control" begin
    # 40 sites and their point reflections about the field center, the second chunk 400 nm right
    # and 100 nm up. Against the previous chunk point-reflected (the one chance control before),
    # the sample matched itself, chance equaled the full overlap, and the shift was refused.
    rng = MersenneTwister(1)
    S = [(6.4 + 8(rand(rng) - 0.5), 6.4 + 8(rand(rng) - 0.5)) for _ in 1:40]
    S = [S; [(12.8 - x, 12.8 - y) for (x, y) in S]]
    s = smld_of([[em(x + 0.003randn(rng), y + 0.003randn(rng), r, 1) for (x, y) in S for r in 1:2];
                 [em(x + 0.4 + 0.003randn(rng), y + 0.1 + 0.003randn(rng), r, 2) for (x, y) in S for r in 1:2]], 2, 2)
    (_, info) = driftcorrect(s; dataset_mode = :continuous, degree = 0)
    @test rel(info, 2) ≈ [400, 100] atol = 5
    # a lattice matches any reflection of itself: 72 sites on a 0.9 μm grid, the second chunk
    # 60 nm right, stayed at 0 against a reflected control
    L = [(1.0 + 0.9i, 1.0 + 0.9j) for i in 0:8 for j in 0:7]
    g = smld_of([[em(x + 0.003randn(rng), y + 0.003randn(rng), r, 1) for (x, y) in L for r in 1:2];
                 [em(x + 0.06 + 0.003randn(rng), y + 0.003randn(rng), r, 2) for (x, y) in L for r in 1:2]], 2, 2)
    (_, ig) = driftcorrect(g; dataset_mode = :continuous, degree = 0)
    @test rel(ig, 2) ≈ [60, 0] atol = 3
end

@testset "Continuous: placed coordinates outside the field are cross-correlated" begin
    # Chunks 0, 3 and 6 μm right; population A in chunks 1-2, B in chunks 2-3, B entering the field
    # in chunk 2. Placing chunk 2 moved B outside the camera field, where the histogram dropped it,
    # and chunk 3 was left at 3 μm.
    rng = MersenneTwister(2)
    A = [(1.0 + 5rand(rng), 1.0 + 10rand(rng)) for _ in 1:60]
    B = [(-2.5 + 2rand(rng), 1.0 + 10rand(rng)) for _ in 1:65]
    s = smld_of([[em(x, y, r, 1) for (x, y) in A for r in 1:2];
                 [em(x + 3.0, y, r, 2) for (x, y) in [A; B] for r in 1:2];
                 [em(x + 6.0, y, r, 3) for (x, y) in B for r in 1:2]], 2, 3)
    (_, info) = driftcorrect(s; dataset_mode = :continuous, degree = 0)
    @test rel(info, 2) ≈ [3000, 0] atol = 5
    @test rel(info, 3) ≈ [6000, 0] atol = 5
end

@testset "Continuous: a later chunk places an earlier one" begin
    # Populations A, B, and both, 0, 600 and 120 nm right: chunk 2 shares nothing with chunk 1
    # but everything with chunk 3, which shares A with chunk 1. Chunk 2 was left at 0.
    rng = MersenneTwister(3)
    A = [(1.0 + 10rand(rng), 1.0 + 10rand(rng)) for _ in 1:100]
    B = [(1.0 + 10rand(rng), 1.0 + 10rand(rng)) for _ in 1:45]
    s = smld_of([[em(x, y, r, 1) for (x, y) in A for r in 1:2];
                 [em(x + 0.6, y, r, 2) for (x, y) in B for r in 1:2];
                 [em(x + 0.12, y, r, 3) for (x, y) in [A; B] for r in 1:2]], 2, 3)
    for quality in (:singlepass, :iterative)
        (_, info) = @test_logs min_level = Base.CoreLogging.Warn driftcorrect(s; dataset_mode = :continuous,
                                                                              degree = 0, quality)
        @test rel(info, 2) ≈ [600, 0] atol = 5
        @test rel(info, 3) ≈ [120, 0] atol = 5
    end
end

@testset "Continuous: the refine guard sees a loss of precision inside the overlap radius" begin
    # 72 sites at 2 nm precision measured 60 nm apart; a refine pulled to 86.7 nm by unrelated
    # sites keeps every site within the 30 nm radius, and the guard kept it.
    rng = MersenneTwister(4)
    S = separated(rng, 72, 0.3)
    s = smld_of([[em(x + 0.002randn(rng), y + 0.002randn(rng), r, 1; σ = 0.002) for (x, y) in S for r in 1:2];
                 [em(x + 0.060 + 0.002randn(rng), y + 0.002randn(rng), r, 2; σ = 0.002) for (x, y) in S for r in 1:2]], 2, 2)
    m = DC.LegendrePolynomial(s; degree = 0)
    m.inter[2].dm .= [0.0867, 0.0]
    DC._keep_seed_if_refine_loses_overlap!(m, s, [[0.0, 0.0], [0.060, 0.0]])
    @test m.inter[2].dm == [0.060, 0.0]
end

@testset "Cross-correlation shifts are resolved below the histogram bin" begin
    # 40 sites localized 102 times each at 2 nm precision, the second set 20 nm right. The 50 nm
    # histogram bins quantize the cross-correlation, and with maxn = 100 every entropy neighbor of
    # a localization is in its own set, so the refine cannot move it either.
    rng = MersenneTwister(5)
    S = separated(rng, 40, 0.3)
    a = [em(x + 0.002randn(rng), y + 0.002randn(rng), 1, 1; σ = 0.002) for (x, y) in S for _ in 1:102]
    b = [em(x + 0.020 + 0.002randn(rng), y + 0.002randn(rng), 1, 2; σ = 0.002) for (x, y) in S for _ in 1:102]
    (_, info) = driftcorrect(smld_of([a; b], 1, 2); degree = 0)
    @test rel(info, 2)[1] ≈ 20 atol = 1
    s1 = smld_of(a, 1, 1)
    s2 = smld_of([em(e.x, e.y, 1, 1; σ = 0.002) for e in b], 1, 1)
    for method in (:entropy, :fft)
        (_, ia) = align_smld([s1, s2]; method)
        @test ia.shifts[2][1] ≈ 0.020 atol = 0.001
    end
    # ten localizations, 40 nm (the 50 nm bin measured 0 or 50 nm)
    T = separated(rng, 10, 0.5)
    t1 = smld_of([em(x, y, 1, 1; σ = 0.002) for (x, y) in T], 1, 1)
    t2 = smld_of([em(x + 0.040 + 0.002randn(rng), y + 0.002randn(rng), 1, 1; σ = 0.002) for (x, y) in T], 1, 1)
    (_, it) = align_smld([t1, t2]; method = :entropy)
    @test it.shifts[2][1] ≈ 0.040 atol = 0.004
end

@testset "Occupancy counts a covered site whole" begin
    # 20 sites matched by the zero shift, each one localization 25 nm from the reference and
    # seven more of its own 50 nm from it (within 30 nm of the first, beyond 30 nm of the
    # reference); eight isolated sites matched by a 3 μm shift. Flagging each localization alone,
    # the 20 sites scored 2.5 and the 3 μm shift 8.
    rng = MersenneTwister(6)
    M = separated(rng, 20, 0.5; lo = 1.0, hi = 5.0)
    Dd = separated(rng, 8, 0.5; lo = 6.0, hi = 9.0)
    ref = smld_of([[em(x, y, 1, 1) for (x, y) in M]; [em(x, y, 1, 1) for (x, y) in Dd]], 1, 1)
    sd = smld_of([[em(x + 0.025, y, 1, 1) for (x, y) in M];
                  [em(x + 0.050 + 0.002randn(rng), y + 0.002randn(rng), 1, 1) for (x, y) in M for _ in 1:7];
                  [em(x + 3.0, y, 1, 1) for (x, y) in Dd]], 1, 1)
    tree = DC._coord_tree(ref, 2)
    w = DC._occupancy_weights(sd)
    occ(shift; site = true) = DC._occupancy(w, DC._overlap_inliers(sd, shift, tree, DC._CC_VERIFY_RADIUS, 2; site))
    @test occ([0.0, 0.0]; site = false) ≈ 2.5 atol = 0.01   # the dilution
    @test occ([0.0, 0.0]) ≈ 20 atol = 0.01
    @test occ([3.0, 0.0]) ≈ 8 atol = 0.01
end
