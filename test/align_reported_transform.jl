# align_smld: info.transforms follows AffineTransform2D's documented formula, and an offset
# method=:entropy does not correct is reported.
using Test, SMLMDriftCorrection, SMLMSim, Random, Logging

const DC = SMLMDriftCorrection

function sparse_sites(; field = 128, density = 12.0, seed = 11)
    Random.seed!(seed)
    cfg = StaticSMLMConfig(density, 0.13, 50, 1, 300, 50.0, 2, [0.0, 1.0])
    (s, _) = simulate(cfg; pattern = Nmer2D(n = 1, d = 0.0),
                      molecule = GenericFluor(; photons = 5000.0, k_on = 0.5, k_off = 50.0),
                      camera = IdealCamera(1:field, 1:field, 0.1))
    return s
end

@testset "align_smld affine: info.transforms maps the reference onto the input" begin
    reference = sparse_sites()
    for (θ, s) in ((deg2rad(1.0), 1.01), (deg2rad(-3.0), 1.0))
        # x' = s R(θ) x + t, exactly as AffineTransform2D documents it
        t = (0.30, -0.40)
        about = [6.4, 6.4] .- s .* [cos(θ) * 6.4 - sin(θ) * 6.4, sin(θ) * 6.4 + cos(θ) * 6.4]
        tx, ty = about .+ t
        target = deepcopy(reference)
        for e in target.emitters
            e.x, e.y = s * (cos(θ) * e.x - sin(θ) * e.y) + tx, s * (sin(θ) * e.x + cos(θ) * e.y) + ty
        end
        (_, info) = align_smld([reference, target]; transform = :affine)
        T = info.transforms[2]
        @test abs(T.θ - θ) < deg2rad(0.02)
        @test abs(T.scale - s) < 5.0e-4
        worst = maximum(zip(reference.emitters, target.emitters)) do (r, e)
            hypot(T.scale * (cos(T.θ) * r.x - sin(T.θ) * r.y) + T.tx - e.x,
                  T.scale * (sin(T.θ) * r.x + cos(T.θ) * r.y) + T.ty - e.y)
        end
        @test worst < 0.010   # μm; with the centroid displacement as t it is over 0.1
    end
end

@testset "Similarity from an exact correction" begin
    θ, s, t = 0.3, 1.2, [0.7, -1.1]
    R = [cos(θ) -sin(θ); sin(θ) cos(θ)]
    A = [1.0 0.0; 0.0 1.0] .- R' ./ s
    centroid = [9.0, 4.0]
    shift = centroid .- R' * (centroid .- t) ./ s
    T = DC._similarity_from_correction(A[1, 1], A[1, 2], A[2, 1], A[2, 2], centroid, shift)
    @test [T.θ, T.scale, T.tx, T.ty] ≈ [θ, s, t...]
end

@testset "align_smld :entropy reports an offset over 5 μm" begin
    s = sparse_sites()
    moved(dx) = (o = deepcopy(s); foreach(e -> e.x += dx, o.emitters); o)
    far = moved(6.0)
    (_, by_fft) = align_smld([s, far]; method = :fft)
    @test abs(by_fft.shifts[2][1] - 6.0) < 0.025
    logger = Test.TestLogger(; min_level = Logging.Warn)
    (_, by_entropy) = with_logger(() -> align_smld([s, far]; method = :entropy), logger)
    @test abs(by_entropy.shifts[2][1]) < 5.0             # the rule itself is unchanged
    @test count(l -> occursin("over 5 μm, which method=:entropy does not apply", string(l.message)), logger.logs) == 1
    @test_logs min_level = Logging.Warn align_smld([s, moved(0.2)]; method = :entropy)
end
