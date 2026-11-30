# Alignment bugs found in review rounds 6 and 7 (Codex), older than 0.2.11, fixed in it.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

em(x, y, f, d; σ = 0.010) = Emitter2DFit{Float64}(x, y, 1000.0, 10.0, σ, σ, 0.0, 0.0; σ_xy = 0.0, frame = f, dataset = d)
smld_of(em, nf, nd) = BasicSMLD(em, IdealCamera(1:128, 1:128, 0.1), nf, nd, Dict{String, Any}())

@testset "Continuous: the 5 μm limit applies to the step at a boundary" begin
    # The same 45 sites in three chunks 3 μm apart each. Each chunk's cross-correlation is taken
    # against the previous chunk already placed, so it returns the placement (0, 3, 6 μm); the
    # limit was applied to that, and chunk 3 was left at 3 μm.
    rng = MersenneTwister(3)
    sites = [(0.5 + 3.0rand(rng), 0.5 + 3.0rand(rng)) for _ in 1:45]
    s = smld_of([em(x + 3.0(d - 1) + 0.005randn(rng), y + 0.005randn(rng), r, d)
                 for d in 1:3 for (x, y) in sites for r in 1:3], 3, 3)
    (_, info) = driftcorrect(s; dataset_mode = :continuous, degree = 0)
    @test [info.model.inter[d].dm[1] - info.model.inter[1].dm[1] for d in 1:3] ≈ [0.0, 3.0, 6.0] atol = 0.01
end

@testset "Continuous: the refine keeps the measured shift where it would lose the overlap" begin
    # Codex review round 6: the entropy refine, pulled by unrelated neighbors, left a correct
    # 60 nm boundary measurement for 93 nm, with no site of the chunk within 30 nm of the
    # previous one. The guard keeps the seed where the refined shift loses the overlap.
    rng = MersenneTwister(7)
    sites = [(0.5 + 0.4i, 0.5 + 0.4j) for i in 0:7 for j in 0:5]
    s = smld_of([[em(x + 0.002randn(rng), y + 0.002randn(rng), r, 1; σ = 0.002) for (x, y) in sites for r in 1:2];
                 [em(x + 0.060 + 0.002randn(rng), y + 0.002randn(rng), r, 2; σ = 0.002) for (x, y) in sites for r in 1:2]], 2, 2)
    m = DC.LegendrePolynomial(s; degree = 0)
    m.inter[2].dm .= [0.093, 0.0]                      # a refine that lost the overlap
    DC._keep_seed_if_refine_loses_overlap!(m, s, [[0.0, 0.0], [0.060, 0.0]])
    @test m.inter[2].dm == [0.060, 0.0]
    m.inter[2].dm .= [0.0605, 0.0]                     # a refine within the overlap stays
    DC._keep_seed_if_refine_loses_overlap!(m, s, [[0.0, 0.0], [0.060, 0.0]])
    @test m.inter[2].dm == [0.0605, 0.0]
end

@testset "Continuous: a chunk is placed against chunk 1 past a misplaced chunk" begin
    # Codex review round 6: a middle chunk seen in a few of its frames was placed microns off by
    # its extrapolated polynomial, and the next chunk, which shares its sites with chunk 1,
    # followed it: the cross-correlation against chunk 1 was refused as a step over 5 μm from the
    # misplaced chunk. Here chunk 2 holds 5 localizations of its own at its middle frame and a
    # polynomial rising 12 μm over its frames, which places it 6 μm off and chunk 3's endpoint
    # prediction 12 μm off; chunk 3 is chunk 1's 60 sites, 100 nm to the right.
    rng = MersenneTwister(11)
    sites = [(1.0 + 4rand(rng), 1.0 + 4rand(rng)) for _ in 1:60]
    e = [[em(x + 0.005randn(rng), y + 0.005randn(rng), r, 1) for (x, y) in sites for r in 1:3];
         [em(6.0 + 2rand(rng), 6.0 + 2rand(rng), 51, 2) for _ in 1:5];
         [em(x + 0.100 + 0.005randn(rng), y + 0.005randn(rng), r, 3) for (x, y) in sites for r in 1:3]]
    s = smld_of(e, 101, 3)
    m = DC.LegendrePolynomial(s; degree = 1)
    m.intra[2].dm[1].coefficients .= [6.0]
    @test_logs (:warn, r"chunk\(s\) \[2\]:") match_mode = :any DC._ccseed_inter_continuous!(m, s)
    @test m.inter[3].dm ≈ [0.100, 0.0] atol = 0.02
end

@testset "Continuous: the refine guard compares with all earlier chunks" begin
    # The same arrangement through driftcorrect on simulated sparse data: the chunk placed against
    # chunk 1 was moved 490 nm by the refine, pulled by the misplaced chunk 2, and the guard,
    # which compared with chunk 2 only (no overlap either way), kept the move.
    rng = MersenneTwister(12)
    sites = [(1.0 + 4rand(rng), 1.0 + 4rand(rng)) for _ in 1:60]
    e = [[em(x + 0.005randn(rng), y + 0.005randn(rng), 1, 1) for (x, y) in sites for _ in 1:3];
         [em(8.0 + 2rand(rng), 8.0 + 2rand(rng), 1, 2) for _ in 1:5];
         [em(x + 0.100 + 0.005randn(rng), y + 0.005randn(rng), 1, 3) for (x, y) in sites for _ in 1:3]]
    s = smld_of(e, 1, 3)
    m = DC.LegendrePolynomial(s; degree = 0)
    m.inter[3].dm .= [0.590, -0.300]
    DC._keep_seed_if_refine_loses_overlap!(m, s, [[0.0, 0.0], [0.0, 0.0], [0.100, 0.0]])
    @test m.inter[3].dm == [0.100, 0.0]
    # a few shared sites suffice when the refine loses them all: 6 of chunk 3's 60 sites are
    # chunk 1's (under 5% of all its localizations, the threshold before)
    e2 = [[em(x + 0.005randn(rng), y + 0.005randn(rng), 1, 1) for (x, y) in sites[1:6] for _ in 1:3];
          [em(x + 0.100 + 0.005randn(rng), y + 0.005randn(rng), 1, 2) for (x, y) in sites for _ in 1:3];
          [em(0.5 + 11rand(rng), 6.0 + 5rand(rng), 1, 2) for _ in 1:300]]
    s2 = smld_of(e2, 1, 2)
    m2 = DC.LegendrePolynomial(s2; degree = 0)
    m2.inter[2].dm .= [0.300, 0.0]
    DC._keep_seed_if_refine_loses_overlap!(m2, s2, [[0.0, 0.0], [0.100, 0.0]])
    @test m2.inter[2].dm == [0.100, 0.0]
end

@testset "Continuous: the refine's penalty keeps a correct boundary measurement" begin
    # Codex's round-5 case, as rebuilt by Claude's round-6 review: 200 sites (40 nm precision)
    # shifted 60 nm between two chunks, and 80 sites localized 64 times (20 nm) shifted another
    # 40 nm. The cross-correlation measures 60 nm. The refine's penalty toward it, λ = 1/σ² on the
    # mean cost, keeps it; weighted λ/(2N) (tried in this release's development) it moved to
    # 89-102 nm.
    rng = MersenneTwister(103)
    A = [(0.5 + 11rand(rng), 0.4 + 4rand(rng)) for _ in 1:200]
    B = [(0.5 + 11rand(rng), 6.3 + 4rand(rng)) for _ in 1:80]
    e = [[em(x + (d - 1) * 0.06, y, 1, d; σ = 0.04) for d in 1:2 for (x, y) in A for _ in 1:4];
         [em(x + (d - 1) * 0.10, y, 1, d; σ = 0.02) for d in 1:2 for (x, y) in B for _ in 1:64]]
    (_, info) = driftcorrect(smld_of(e, 100, 2); dataset_mode = :continuous, degree = 0)
    @test 1000 * (info.model.inter[2].dm[1] - info.model.inter[1].dm[1]) ≈ 60 atol = 3
end

@testset ":fft with a warm start measures the shifts on intra-corrected positions" begin
    # 40 sites seen at frame 1 in dataset 1 and frame 100 in dataset 2, displaced by a linear drift
    # of -0.1 and +0.1 μm there (x coefficient 0.1 μm on P1 in both datasets). A warm model holding
    # that drift aligns them; :fft measured the 0.2 μm on raw positions as a shift and applied the
    # drift too, leaving the datasets 0.2 μm apart.
    rng = MersenneTwister(4)
    sites = [(0.5 + 4rand(rng), 0.5 + 4rand(rng)) for _ in 1:40]
    s = smld_of([[em(x - 0.1, y, 1, 1) for (x, y) in sites]; [em(x + 0.1, y, 100, 2) for (x, y) in sites]], 100, 2)
    w = DC.LegendrePolynomial(s; degree = 1)
    for d in 1:2
        w.intra[d].dm[1].coefficients .= [0.1]
    end
    (c, info) = driftcorrect(s; quality = :fft, warm_start = w)
    @test abs(info.model.inter[2].dm[1] - info.model.inter[1].dm[1]) < 0.01
    xs(d) = sort([e.x for e in c.emitters if e.dataset == d])
    @test maximum(abs.(xs(2) .- xs(1))) < 0.02
end

@testset "Arbiter ties are judged on the shift-dependent cost" begin
    # The arbiter's tie tolerance is relative to the cost it compares. The inter cost adds a
    # σ-only term summed over the dataset's localizations, which widened the tie window with their
    # number (Codex review round 6: at 25,000 sites a 20 nm better shift tied with 0); the arbiter
    # compares the cost less that term.
    rng = MersenneTwister(6)
    sites = [(0.5 + 4rand(rng), 0.5 + 4rand(rng)) for _ in 1:60]
    s = smld_of([em(x + (d == 2 ? 0.02 : 0.0) + 0.01randn(rng), y + 0.01randn(rng), r, d)
                 for d in 1:2 for (x, y) in sites for r in 1:3], 3, 2)
    m = DC.LegendrePolynomial(s; degree = 0)
    snap = DC.correctdrift(s, m)
    f = DC._arbiter_cost(m, s, snap, 2, [1], 10)
    (cost, st, _) = DC._inter_entropy_cost(m, s, snap, 2, [1], 10, DC.InterShift(2, zeros(2)))
    σx = [e.σ_x for e in s.emitters if e.dataset == 2]; σy = [e.σ_y for e in s.emitters if e.dataset == 2]
    for θ in ([0.0, 0.0], [0.02, 0.0])
        st.needs_initial_build = true   # neighbors found at θ, as the arbiter does
        @test f(θ) ≈ cost(θ) - DC.entropy_HD(σx, σy) rtol = 1e-12
    end
    # a candidate better by 1e-5 per localization is not a tie
    @test DC._arbitrate([0.0, 0.0], trues(4), [0.02, 0.0], trues(4), [0.0, 0.0], trues(4);
                        cost = θ -> θ[1] > 0.01 ? -1.0 - 1e-5 : -1.0) == [0.02, 0.0]
end
