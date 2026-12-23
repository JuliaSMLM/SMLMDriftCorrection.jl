# The 3D cross-correlation's grid and memory, and two helpers of the documented internal API.
using Test, SMLMDriftCorrection, SMLMSim, Random

const DC = SMLMDriftCorrection

@testset "3D cross-correlation: grid no deeper than the data" begin
    Random.seed!(7)
    (s, _) = simulate(StaticSMLMConfig(4.0, 0.13, 50, 1, 500, 50.0, 3, [-0.4, 0.4]);
        pattern = Nmer3D(n = 6, d = 0.2),
        molecule = GenericFluor(; photons = 5000.0, k_on = 0.1, k_off = 50.0),
        camera = IdealCamera(1:32, 1:32, 0.1))
    truth = [0.11, -0.07, 0.05]
    t = deepcopy(s)
    foreach(e -> (e.x += truth[1]; e.y += truth[2]; e.z += truth[3]), t.emitters)
    zs = [e.z for q in (s, t) for e in q.emitters]
    bin = 0.02
    ROI = DC._shared_cc_roi(s, t, 3, Float64, bin)
    @test ROI[5] < minimum(zs) && ROI[6] > maximum(zs)
    @test ROI[6] - ROI[5] <= maximum(zs) - minimum(zs) + 9 * bin
    # bin edges counted from the whole μm, whatever the bin size and the depth of the data
    from_whole = (DC._shared_cc_roi(s, t, 3, Float64, 0.03)[5] - floor(minimum(zs))) / 0.03
    @test from_whole ≈ round(from_whole) atol = 1.0e-6

    DC.findshift(s, t; histbinsize = 0.1, maxcount = 4)     # compile
    found = Ref{Vector{Float64}}()
    bytes = @allocated (found[] = DC.findshift(s, t; histbinsize = bin, maxcount = 4))
    @test maximum(abs.(found[] .- truth)) < bin
    @test DC.findshift(s, s; histbinsize = bin, maxcount = 4) == zeros(3)   # no rounding noise
    # padded voxels of a grid fitted to the data; double precision took over 80 bytes for each
    voxels = 8 * (3.2 / bin)^2 * ((maximum(zs) - minimum(zs)) / bin + 9)
    @test bytes < 60 * voxels
end

@testset "histimage2D takes matrices, as histimage3D does" begin
    x = [1.0 2.0; 3.0 4.0]
    @test DC.histimage2D(x, x) == DC.histimage2D(vec(x), vec(x))
    @test DC.histimage2D(Float32.(x), Float32.(x)) == DC.histimage2D(x, x)
end

@testset "find_affine_fft: rotation" begin
    Random.seed!(11)
    (r, _) = simulate(StaticSMLMConfig(12.0, 0.13, 50, 1, 300, 50.0, 2, [0.0, 1.0]);
        pattern = Nmer2D(n = 1, d = 0.0),
        molecule = GenericFluor(; photons = 5000.0, k_on = 0.5, k_off = 50.0),
        camera = IdealCamera(1:128, 1:128, 0.1))
    half = BasicSMLD(filter(e -> e.y < 6.4, r.emitters),
        IdealCamera(collect(0.0:0.1:12.8), collect(0.0:0.1:6.4)), r.n_frames, 1, Dict{String, Any}())
    for (field, yc) in ((r, 6.4), (half, 3.2)), (deg, limit) in ((2.0, 10.0), (-3.0, 10.0), (5.0, 10.0), (2.0, 2.0))
        θ = deg2rad(deg)
        f = deepcopy(field)
        for e in f.emitters
            x, y = e.x - 6.4, e.y - yc
            e.x = 6.4 + cos(θ) * x - sin(θ) * y
            e.y = yc + sin(θ) * x + cos(θ) * y
        end
        @test abs(rad2deg(DC.find_affine_fft(field, f; max_rotation = limit).θ) - deg) < 0.3
    end
end
