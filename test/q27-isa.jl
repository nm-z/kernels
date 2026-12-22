# q27-isa.jl OUT.s [OTHER.jl]: the persistent kernel of qwen3.8-27b.jl compiled for the V340 dies (gfx900), without a card,
# with the settings of its @roc (maxthreads = 256, waves_per_eu = KWPE). It fails when the kernel does not compile. With
# another version of the engine's file it also says whether both give the same instructions.
#   julia --project=env/amd test/q27-isa.jl build/programs/q27-gfx900.s build/master/qwen3.8-27b.jl
using AMDGPU
const G = AMDGPU.GPUCompiler
function asm(engine)
    M = Module(); Core.eval(M, :(include(f) = Base.include($M, f))); Core.eval(M, :(eval(x) = Core.eval($M, x)))
    Base.invokelatest(Base.include, M, engine); f, A, w = Base.invokelatest(() -> (M.k_req!, M.KA, M.KWPE[]))
    # (as AMDGPU.Compiler.compiler_config, which asks a device for these)
    target = G.GCNCompilerTarget(; dev_isa = "gfx900", features = "-wavefrontsize32,+wavefrontsize64", minthreads = nothing, maxthreads = 256)
    cfg = G.CompilerConfig(target, AMDGPU.Compiler.HIPCompilerParams(true, true, true, w); kernel = true, name = "k_req", always_inline = true)
    s = Base.invokelatest() do
        job = G.CompilerJob(G.methodinstance(typeof(f), Tuple{A}), cfg)
        String(G.JuliaContext(_ -> first(G.compile(:asm, job))))
    end
    s, [strip(first(split(l, ';'))) for l in split(s, '\n') if occursin(r"^\s+[a-z]+_\w+", l)]     # the instructions alone
end
number(s, name) = (m = match(Regex("\\.$name:?\\s+(\\d+)"), s); m === nothing ? "?" : m[1])
t = time(); s, ins = asm(abspath("qwen3.8-27b.jl")); mkpath(dirname(ARGS[1])); write(ARGS[1], s)
println("gfx900: $(length(ins)) instructions, $(number(s, "vgpr_count")) VGPRs, $(number(s, "sgpr_count")) SGPRs, $(number(s, "group_segment_fixed_size")) bytes shared, $(number(s, "private_segment_fixed_size")) bytes spilled, $(round(Int, time() - t)) s")
if length(ARGS) > 1
    _, old = asm(abspath(ARGS[2]))
    println(ins == old ? "the same instructions as $(ARGS[2])" : "not the instructions of $(ARGS[2]): $(length(old)) there, $(count(ins[i] != old[i] for i in 1:min(length(ins), length(old)))) of the first $(min(length(ins), length(old))) differ")
end
