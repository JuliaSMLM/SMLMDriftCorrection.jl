# The same input gives the same answer, to the last bit, whatever the number of threads. The number of
# threads is fixed when Julia starts, so each count runs in a process of its own.
using Test, SMLMDriftCorrection

const FITS = """
using SMLMDriftCorrection, SMLMSim, Random, Logging
function data(ndatasets, nframes, seed)
    Random.seed!(seed)
    (s, _) = simulate(StaticSMLMConfig(; density = 3.0, σ_psf = 0.13, minphotons = 50, ndatasets, nframes,
            framerate = 50.0, ndims = 2);
        pattern = Nmer2D(n = 8, d = 0.1), molecule = GenericFluor(photons = 1.0e4, k_on = 0.05, k_off = 20.0),
        camera = IdealCamera(1:32, 1:32, 0.1))
    return s
end
blocks, movie = data(4, 1000, 1), data(1, 4000, 2)
for (s, kw) in ((blocks, (;)), (blocks, (; quality = :iterative)), (blocks, (; quality = :fft)), (blocks, (; quality = :joint)),
                (movie, (; dataset_mode = :continuous, chunk_frames = 1000)),
                (movie, (; dataset_mode = :continuous, chunk_frames = 1000, quality = :iterative)))
    (out, info) = with_logger(() -> driftcorrect(s; kw...), NullLogger())
    bits = [reinterpret(UInt64, v) for e in out.emitters for v in (e.x, e.y)]
    println("answer ", Threads.nthreads(), " ", hash(bits, reinterpret(UInt64, info.entropy)))
end
"""

@testset "The same answer at every number of threads" begin
    answers = map((1, 2, 4)) do n
        cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$n --project=$(Base.active_project()) -e $FITS`
        lines = split.(filter(startswith("answer"), readlines(cmd)))
        @test length(lines) == 6
        @test all(l -> l[2] == string(n), lines)     # it ran with that number of threads
        last.(lines)
    end
    @test answers[1] == answers[2] == answers[3]
end
