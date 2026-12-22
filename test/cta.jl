# cta.jl: runs kernels of flashnext.jl on a processor, from the file as it stands: no card, no CUDA.jl.
#   include("cta.jl"); Engine.take_from("flashnext.jl", (:k_idx_score!,))     # the kernels wanted; what they name comes along
#   Engine.launch(() -> Engine.k_idx_score!(...); threads = 256, blocks = 3)  # blocks: a number, or (x, y)
# A CTA is one task per thread, switched only where the kernel synchronises; the CTAs run one after the other. Pointers
# are Ptr. +, *, /, fma and sqrt round as on the card; exp is Julia's own and may differ in the last bits.
module Engine
# no huge pages (prctl PR_SET_THP_DISABLE): each task here has a stack of a few KB in use, which would take 2 MB of memory
ccall(:prctl, Cint, (Cint, Culong, Culong, Culong, Culong), 41, 1, 0, 0, 0)
unsafe_load(p, i = 1, ::Val = Val(1)) = Base.unsafe_load(p, i)
unsafe_store!(p, v, i = 1, ::Val = Val(1)) = Base.unsafe_store!(p, v, i)
mutable struct CTA
    block::NTuple{2,Int32}; blocks::NTuple{2,Int32}; threads::Int32; tid::Int   # tid: the running thread, 1-based
    host::Task
    at::Vector{Symbol}                                       # where each thread stopped: :run, :warp, :cta, :done
    word::Matrix{UInt32}; turn::Vector{Int}                  # the shuffles' values, two generations; which is next
    shared::Vector{Any}; nshared::Vector{Int}
end
const C = Ref{CTA}()
struct Dim; x::Int32; y::Int32; end
blockIdx() = Dim(C[].block...); threadIdx() = Dim(C[].tid % Int32, 1); blockDim() = Dim(C[].threads, 1); gridDim() = Dim(C[].blocks...)
stop!(why) = (c = C[]; c.at[c.tid] = why; yieldto(c.host); nothing)
sync_threads() = stop!(:cta)
# lane l gets the value of lane src of its warp (its own where there is none, as the hardware's shuffles do)
function shuffle(v::T, src) where {T}
    c = C[]; t = c.tid; g = c.turn[t]; c.turn[t] = 3 - g
    c.word[t, g] = reinterpret(UInt32, v)
    stop!(:warp)
    l = (t - 1) % 32; s = src(l); s = 0 <= s < 32 ? s : l
    reinterpret(T, c.word[t-l+s, g])
end
shfl_xor_sync(_, v, o) = shuffle(v, l -> xor(l, Int(o)))
shfl_up_sync(_, v, o) = shuffle(v, l -> l - Int(o))
shfl_down_sync(_, v, o) = shuffle(v, l -> l + Int(o))
# the n-th array a thread asks for is the CTA's n-th
CuStaticSharedArray(T, n::Integer) = CuStaticSharedArray(T, (n,))
function CuStaticSharedArray(::Type{T}, n::NTuple{N,Integer}) where {T,N}
    c = C[]; k = c.nshared[c.tid] += 1
    k > length(c.shared) && push!(c.shared, zeros(T, n))
    c.shared[k]::Array{T,N}
end
# body() on every thread of every CTA of the grid, or of those in xs
function launch(body; threads, blocks, xs = 1:first(blocks))
    grid = blocks isa Tuple ? blocks : (blocks, 1)
    for y in 1:grid[2], x in xs
        c = C[] = CTA((x, y), grid, threads, 1, current_task(), fill(:run, threads), zeros(UInt32, threads, 2), ones(Int, threads), Any[], zeros(Int, threads))
        failure = nothing          # (a thread that throws hands over first, or the launch would wait for an ended task)
        ts = [Task(() -> (try body() catch e; failure = CapturedException(e, catch_backtrace()) end; stop!(:done))) for _ in 1:threads]
        while !all(==(:done), c.at)
            for t in 1:threads
                c.at[t] == :run && (c.tid = t; yieldto(ts[t]); failure === nothing || throw(failure))
            end
            warps = [w for w in Iterators.partition(1:threads, 32) if all(t -> c.at[t] == :warp, w)]
            for w in warps, t in w
                c.at[t] = :run
            end
            isempty(warps) && all(==(:cta), c.at) && fill!(c.at, :run)
            any(==(:run), c.at) || all(==(:done), c.at) || error("threads wait at different places: $(unique(c.at))")
        end
    end
end
# a launch's arrays start anew when one body runs a kernel several times
again() = (sync_threads(); c = C[]; c.nshared[c.tid] = 0; nothing)

defname(x) = x isa Symbol ? x : !(x isa Expr) ? nothing : x.head == :macrocall ? defname(x.args[end]) : x.head == :struct ? defname(x.args[2]) :
    x.head in (:function, :(=), :const, :call, :where, :(::), :curly, :(<:)) ? defname(x.args[1]) : nothing
defnames(x) = !(x isa Expr) ? Any[] : x.head == :toplevel || x.head == :(;) ? mapreduce(defnames, vcat, x.args; init = Any[]) :
    x.head == :const ? defnames(x.args[1]) : x.head == :(=) && x.args[1] isa Expr && x.args[1].head == :tuple ? x.args[1].args : Any[defname(x)]
symbols!(s, x) = (x isa Symbol ? push!(s, x) : x isa Expr ? foreach(a -> symbols!(s, a), x.args) : nothing; s)
# the names a definition binds itself: arguments, assigned variables and those of loops
plain!(s, x) = (x isa Symbol ? push!(s, x) : x isa Expr && x.head in (:tuple, :parameters, :(::), :kw, :(...)) ?
    foreach(a -> plain!(s, a), x.head in (:(::), :kw, :(...)) ? x.args[1:1] : x.args) : nothing; s)
signature(x) = x isa Expr && x.head in (:where, :(::)) ? signature(x.args[1]) : x
function bound!(s, x)
    x isa Expr || return s
    if x.head in (:(=), :function, :(->)) && !isempty(x.args)
        c = signature(x.args[1])
        c isa Expr && c.head == :call ? foreach(a -> plain!(s, a), c.args[2:end]) : plain!(s, c)
    end
    foreach(a -> bound!(s, a), x.args)
    s
end
names_used(x) = setdiff(symbols!(Set{Symbol}(), x), bound!(Set{Symbol}(), x))
device_ptr(x) = x   # Core.LLVMPtr{T,1}: a processor's Ptr{T}
device_ptr(x::Expr) = x.head == :curly && x.args[1] == :(Core.LLVMPtr) ? :(Ptr{$(x.args[2])}) : Expr(x.head, map(device_ptr, x.args)...)
# the definitions of roots and of everything they name, in the file's order. The names above stay ours
function take_from(path, roots)
    defs = [(defnames(x), x) for x in Meta.parseall(read(path, String); filename = path).args if x isa Expr]
    missing_ = filter(r -> !any(d -> r in d[1], defs), collect(Symbol, roots))
    isempty(missing_) || error("$path defines no $(join(missing_, ", "))")
    ours = names(Engine; all = true); need = Set{Symbol}(); todo = collect(Symbol, roots)
    while !isempty(todo)
        n = pop!(todo)
        (n in need || n in ours) && continue
        push!(need, n)
        for (ns, x) in defs
            n in ns && append!(todo, names_used(x))
        end
    end
    for (ns, x) in defs
        any(in(need), ns) && Core.eval(Engine, device_ptr(x))
    end
end
end
