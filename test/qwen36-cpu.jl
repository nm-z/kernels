# Runs qwen3.6-35b-a3b.jl on the processor, without a GPU and without AMDGPU.jl. The file's own k_request! runs
# with every lane of every workgroup as a task, and the barriers and shuffles of the card between them.
#   julia -t auto test/qwen36-cpu.jl --model GGUF [--spec none|mtp|dflash2] [--draft GGUF] [--prompt TEXT] [--tokens N]
#       [--ctx N] [--layers N] [--save FILE] [--against FILE] [--reference JSON] [--groups N] [--force] [--reverse] [--own]
#   --save       writes the tokens, the steps and the logits of every token; --against compares with such a file, bit for bit
#   --reference  an answer of llama-server to /completion with n_probs and return_tokens: compares tokens and log probabilities
#   --groups N   workgroups of the grid, 27 as on an RX 7700 XT when left out
#   --force      replaces the drafts by the tokens of --against with a wrong one after 0 to 7 right ones, in turn, so that
#                every number of accepted tokens and the way back from it are run
#   --reverse    runs the lanes and the workgroups in the opposite order: a missing barrier changes the result
#   --own        the file's own matrix loop, lane by lane, instead of the threaded one below, which has to give the same bits
# It ends with an error when lanes disagree about a barrier or a shuffle, when an access is outside of every buffer, when a
# lane throws, and when a comparison fails.
module AMDGPU
export ROCArray, workitemIdx, workgroupIdx, workgroupDim, gridGroupDim, gridItemDim, sync_workgroup
const ROCArray=Array
const GROUPS=Ref(27)
const BACKWARD=Ref(false)
functional()=true
zeros(T,n)=Base.zeros(T,n)
stream()=nothing
device()=nothing
synchronize(;blocking=false)=nothing
module HIP
    const hipMemcpyHostToDevice=0
    properties(_)=(multiProcessorCount=parentmodule(@__MODULE__).GROUPS[],)
    hipHostMalloc(p,n,_)=(p[]=Libc.malloc(n);nothing)
    hipHostFree(p)=Libc.free(p)
    hipMemcpyAsync(dst,src,n,_,_)=(unsafe_copyto!(Ptr{UInt8}(dst),src,n);nothing)
    hipStreamSynchronize(_)=nothing
end

# Every load and store is checked against the buffers of the request.
const LOW=UInt[]; const HIGH=UInt[]; const HIT=ones(Int,4096)
function buffers!(ranges)
    r=sort!(unique(ranges)); empty!(LOW); empty!(HIGH); fill!(HIT,1)
    for (a,b) in r
        if !isempty(HIGH) && a<=HIGH[end]; HIGH[end]=max(HIGH[end],b); else; push!(LOW,a); push!(HIGH,b); end
    end
end
@noinline function find(q,n,slot)
    k=searchsortedlast(LOW,q)
    k>=1 && q+n<=HIGH[k] || error("access to $n bytes at $(repr(q)), outside of every buffer")
    HIT[slot]=k; nothing
end
@inline function check(q::UInt,n)
    slot=Int((q>>16)&0xfff)+1
    @inbounds k=HIT[slot]
    @inbounds LOW[k]<=q && q+n<=HIGH[k] || find(q,n,slot)
    nothing
end
Core.LLVMPtr{T,A}(x::Union{Int,UInt,Ptr}) where {T,A}=reinterpret(Core.LLVMPtr{T,A},x)
Base.UInt(x::Core.LLVMPtr)=reinterpret(UInt,x)
@inline function address(p::Core.LLVMPtr{T},i) where T
    q=UInt(p)+(Int(i)-1)*sizeof(T); check(q,sizeof(T)); Ptr{T}(q)
end
@inline Base.unsafe_load(p::Core.LLVMPtr{T,1},i::Integer=1) where T=unsafe_load(address(p,i))
@inline Base.unsafe_store!(p::Core.LLVMPtr{T,1},v,i::Integer=1) where T=(unsafe_store!(address(p,i),convert(T,v));p)
struct ROCDeviceArray{T,N,A} <: AbstractArray{T,N}
    dims::NTuple{N,Int}
    ptr::Core.LLVMPtr{T,A}
end
Base.size(a::ROCDeviceArray)=a.dims
Base.length(a::ROCDeviceArray)=prod(a.dims)
Base.pointer(a::ROCDeviceArray)=a.ptr
@inline Base.getindex(a::ROCDeviceArray{T,1,1},i::Integer) where T=unsafe_load(a.ptr,i)
@inline Base.setindex!(a::ROCDeviceArray{T,1,1},v,i::Integer) where T=(unsafe_store!(a.ptr,v,i);v)
@noinline outside(i,n)=error("index $i of $n in the workgroup's memory")
@inline function Base.getindex(a::ROCDeviceArray{T,1,3},i::Integer) where T
    1<=i<=a.dims[1] || outside(i,a.dims[1]); unsafe_load(Ptr{T}(UInt(a.ptr)),i)
end
@inline function Base.setindex!(a::ROCDeviceArray{T,1,3},v,i::Integer) where T
    1<=i<=a.dims[1] || outside(i,a.dims[1]); unsafe_store!(Ptr{T}(UInt(a.ptr)),convert(T,v),i); v
end

# A lane runs until it waits: for the 32 lanes of its subgroup, the 256 of its workgroup, the grid, or the host.
@enum Wait::UInt8 READY SUBGROUP WORKGROUP GRID HOST DONE
mutable struct Item
    const group::Int32
    const lane::Int32
    wait::Wait
    op::Int32                      # 0 the sum of the subgroup, 1 to 31 the lane that far down, 64+l lane l
    x::Float32
    task::Task
    Item(g,l)=new(g,l,READY,0,0.0f0)
end
const CURRENT=Ref{Item}(); const MASTER=Ref{Task}(); const WORK=Ref{Any}(nothing); const FAILED=Ref{Any}(nothing)
const LDS=zeros(UInt64,0)          # 1040 words for each workgroup
@noinline function wait!(w::Wait)
    CURRENT[].wait=w; yieldto(MASTER[]); nothing
end
@noinline function subgroup(x::Float32,op::Int32)
    it=CURRENT[]; it.x=x; it.op=op; it.wait=SUBGROUP; yieldto(MASTER[]); it.x
end
onhost(f)=(WORK[]=f;wait!(HOST))
@inline workitemIdx()=(x=UInt32(CURRENT[].lane+1),y=UInt32(1),z=UInt32(1))
@inline workgroupIdx()=(x=UInt32(CURRENT[].group+1),y=UInt32(1),z=UInt32(1))
@inline workgroupDim()=(x=UInt32(256),y=UInt32(1),z=UInt32(1))
@inline gridGroupDim()=(x=UInt32(GROUPS[]),y=UInt32(1),z=UInt32(1))
@inline gridItemDim()=(x=UInt32(256GROUPS[]),y=UInt32(1),z=UInt32(1))
sync_workgroup()=wait!(WORKGROUP)
module Device
    import ..subgroup, ..wait!, ..GRID
    shfl_down(x::Float32,d::Int32,::UInt32)=subgroup(x,d)
    shfl(x::Float32,l::Int32,::UInt32)=subgroup(x,Int32(64)+l)
    sync_grid()=wait!(GRID)
end
function resume(it)
    CURRENT[]=it; yieldto(it.task)
    while it.wait==HOST; WORK[](); CURRENT[]=it; yieldto(it.task); end
    FAILED[]===nothing || throw(FAILED[])
end
function shuffle!(lanes)
    op=lanes[1].op; all(it->it.op==op,lanes) || error("the lanes of a subgroup are in different shuffles")
    v=ntuple(l->lanes[l].x,Val(32))
    if op==0
        # the shuffles of sum32, in its order
        for d in (16,8,4,2,1); v=let w=v; ntuple(l->l+d<=32 ? w[l]+w[l+d] : w[l]+w[l],Val(32)); end; end
        for l in 1:32; lanes[l].x=v[l]; end
    elseif op<64
        for l in 1:32; l+op<=32 && (lanes[l].x=v[l+op]); end
    else
        for l in 1:32; lanes[l].x=v[op-63]; end
    end
    for it in lanes; it.wait=READY; end
end
function run_group(items)
    order=BACKWARD[] ? (8:-1:1) : (1:8)
    while true
        for s in order
            lanes=view(items,32s-31:32s)
            while true
                for l in (BACKWARD[] ? (32:-1:1) : (1:32)); lanes[l].wait==READY && resume(lanes[l]); end
                n=count(it->it.wait==SUBGROUP,lanes); n==0 && break
                n==32 || error("$n of 32 lanes reached a shuffle")
                shuffle!(lanes)
            end
        end
        n=count(it->it.wait==WORKGROUP,items); n==0 && return
        n==256 || error("$n of 256 lanes of workgroup $(items[1].group) reached its barrier")
        for it in items; it.wait=READY; end
    end
end
# Returns how many grid barriers the kernel passed.
function launch(f,args,groups)
    MASTER[]=current_task(); FAILED[]=nothing
    resize!(LDS,520groups); fill!(LDS,typemax(UInt64)) # NaN in every float
    precompile(f,map(typeof,args)) # here, and not on the stack of the first lane
    items=[Item(g,l) for l in 0:255, g in 0:groups-1]
    for it in items
        it.task=Task() do
            try f(args...) catch e; FAILED[]=CapturedException(e,catch_backtrace()); end
            wait!(DONE)
        end
    end
    barriers=0
    while true
        for g in (BACKWARD[] ? (groups:-1:1) : (1:groups)); run_group(view(items,:,g)); end
        n=count(it->it.wait==DONE,items); n==length(items) && return barriers
        n==0 || error("$n lanes left the kernel while the others wait at the grid barrier")
        for it in items; it.wait=READY; end
        barriers+=1
    end
end
end

# The matrix product of p_mul_t! with a row for each step instead of a subgroup, on all threads. Each of the 32 sums
# takes its products in the order in which the lane takes them, so the bits are the same.
module Product
@inline scale(W,o)=Float32(unsafe_load(Ptr{Float16}(W+o)))
@inline function decode!(w,W,row,k,K,::Val{142})
    o=row*(K÷128*34)+(k÷128)*34; s=scale(W,o); at=W+o+2+((k&127)>>2)
    @inbounds for l in 0:31; w[l+1]=s*Float32(Int32((unsafe_load(at+(l>>2))>>(2*(l&3)))&0x03)-Int32(1)); end
end
@inline function decode!(w,W,row,k,K,::Val{144})
    o=row*(K÷32*18)+(k÷32)*18; s=scale(W,o)
    @inbounds for l in 0:31; w[l+1]=s*Float32(Int32((unsafe_load(W+o+2+(l>>1))>>(4*(l&1)))&0x0f)-Int32(8)); end
end
@inline function decode!(w,W,row,k,K,::Val{8})
    o=row*(K÷32*34)+(k÷32)*34; s=scale(W,o); at=Ptr{Int8}(W+o+2)
    @inbounds @simd for l in 1:32; w[l]=s*Float32(unsafe_load(at,l)); end
end
@inline function decode!(w,W,row,k,K,::Val{30})
    at=Ptr{UInt16}(W+2*(row*K+k))
    @inbounds @simd for l in 1:32; w[l]=reinterpret(Float32,UInt32(unsafe_load(at,l))<<16); end
end
@inline function decode!(w,W,row,k,K,::Val{0})
    at=Ptr{Float32}(W+4*(row*K+k)); @inbounds @simd for l in 1:32; w[l]=unsafe_load(at,l); end
end
function dot!(w,a,W,row,K,x,n,xs,T)
    fill!(a,0.0f0)
    for k in 0:32:K-1
        decode!(w,W,row,k,K,T)
        for p in 0:n-1
            at=x+4*(p*xs+k)
            @inbounds @simd for l in 1:32; a[l,p+1]=fma(w[l],unsafe_load(at,l),a[l,p+1]); end
        end
    end
    for p in 1:n, d in (16,8,4,2,1), l in 1:d; @inbounds a[l,p]+=a[l+d,p]; end
end
function product!(y,W,x,ids,rows,K,mode,n,xs,ys,T)
    total=mode==0 ? rows : n*8*(mode==1 ? 512 : 2048); parts=min(total,4Threads.nthreads())
    Threads.@threads for part in 0:parts-1
        w=Vector{Float32}(undef,32); a=Matrix{Float32}(undef,32,mode==0 ? n : 1)
        for r in total*part÷parts:total*(part+1)÷parts-1
            if mode==0
                dot!(w,a,W,r,K,x,n,xs,T)
                for p in 0:n-1; unsafe_store!(y,a[1,p+1],p*ys+r+1); end
            else
                rpe=mode==1 ? 512 : 2048; p,rr=divrem(r,8rpe); slot,sub=divrem(rr,rpe)
                dot!(w,a,W,Int(unsafe_load(ids,8p+slot+1))*rpe+sub,K,x+4*(p*xs+(mode==2 ? slot*K : 0)),1,xs,T)
                unsafe_store!(y,a[1,1],p*ys+rr+1)
            end
        end
    end
end
end

module Kernel
using Mmap, Main.AMDGPU, Main.Product
Base.Experimental.@optlevel 1      # as for the card: -O2 takes a time quadratic in the size of the request loop
# The same source, with `using AMDGPU` for the module above, and with four functions under other names, to look at what
# the target predicted and how many tokens of a draft it accepted, and to force drafts.
defines(e,name)=e isa Expr && (e.head in (:function,:(=)) ? called(e.args[1])==name : e.head==:macrocall && defines(e.args[end],name))
called(e)=e isa Expr && e.head in (:call,:where) ? called(e.args[1]) : e
renamed(e,a,b)=e===a ? b : e isa Expr ? Expr(e.head,(renamed(x,a,b) for x in e.args)...) : e
function seen(e)
    e==:(using AMDGPU) && return nothing
    for name in (:p_argmax!,:p_append!,:p_mpropose!,:p_dpropose!); defines(e,name) && return renamed(e,name,Symbol(:own_,name)); end
    e
end
include(seen,joinpath(@__DIR__,"..","qwen3.6-35b-a3b.jl"))

const PREDICTED=Matrix{Float32}[]; const STEPS=NamedTuple[]
@inline function p_argmax!(logits,part,ix,out,n::Int32,active::Int32,off::Int32=Int32(0))
    if gid0()==0 && off==0
        AMDGPU.onhost(()->push!(PREDICTED,copy(unsafe_wrap(Array,Ptr{Float32}(UInt(pointer(logits))),(Int(n),Int(active))))))
    end
    own_p_argmax!(logits,part,ix,out,n,active,off)
end
@inline function p_append!(s,b,emb,input,off::Int32,pos::Int32,n::Int32,ctx::Int32,ei,mode::Val,prefill::Bool)
    if gid0()==0
        AMDGPU.onhost(()->push!(STEPS,(;prefill,pos=Int(pos),kept=Int(n),proposal=[Int(input[off+p]) for p in 1:n],
            draft=[Int(s.proposal[p]) for p in 1:8])))
    end
    own_p_append!(s,b,emb,input,off,pos,n,ctx,ei,mode,prefill)
end
const FORCED=Int32[]; const PROMPT=Ref(0); const TURN=Ref(0)
@inline function force!(s,pos::Int32,vocab::Int32)
    isempty(FORCED) && return
    gid0()==0 && AMDGPU.onhost() do
        right=TURN[]%8; TURN[]+=1
        for j in 2:8
            i=pos-PROMPT[]+j; id=i<=length(FORCED) ? FORCED[i] : Int32(0)
            s.proposal[j]=j-1<=right ? id : (id+Int32(1))%vocab
        end
    end
    p_sync()
end
@inline function p_mpropose!(s,head,emb,pos::Int32,ctx::Int32,ei,part,ix)
    own_p_mpropose!(s,head,emb,pos,ctx,ei,part,ix); force!(s,pos,head.rows)
end
@inline function p_dpropose!(s,head,emb,pos::Int32,ei,part,ix)
    own_p_dpropose!(s,head,emb,pos,ei,part,ix); force!(s,pos,head.rows)
end
@inline clockgpu()=time_ns()
@inline function scratch(::Type{T},n::Integer,offset::Integer=0) where T
    AMDGPU.ROCDeviceArray{T,1,3}((Int(n),),Core.LLVMPtr{T,3}(UInt(pointer(AMDGPU.LDS))+UInt(4160)*UInt(AMDGPU.CURRENT[].group)+UInt(offset*sizeof(T))))
end
# Weights stay in their files. A tensor that several names share is packed once.
const FILES=Any[]; const PACKED=Dict{Tuple{String,Int},Vector{UInt8}}()
function DMat(g,name;draft=false)
    t=g.tensors[name]; push!(FILES,g)
    q4=draft && draft_quantized(name,t)
    W=q4 || t.typ==42 ? get!(()->Mmap.mmap(q4 ? packdraft(g,name) : packedweight(g,name)),PACKED,(g.identity,t.off)) :
        unsafe_wrap(Array,pointer(g.map)+t.off,t.nbytes)
    DMat(W,q4 ? 144 : t.typ==42 ? 142 : t.typ,t.dims[1],prod(t.dims[2:end]))
end
function request_kernel(E,np,nt)
    ranges=Tuple{UInt,UInt}[]; done=IdDict{Any,Nothing}()
    function add(a)
        if a isa Array && isbitstype(eltype(a)); isempty(a) || push!(ranges,(UInt(pointer(a)),UInt(pointer(a))+sizeof(a)))
        elseif a isa DMat; add(a.W)
        elseif (a isa NamedTuple || a isa Tuple || a isa Vector{Any}) && !haskey(done,a); done[a]=nothing; foreach(add,a)
        end
    end
    GC.@preserve E begin
        for f in fieldnames(Engine); add(getfield(E,f)); end
        AMDGPU.buffers!(ranges)
        AMDGPU.launch(k_request!,request_args(E,np,nt),E.groups)
    end
end

at(a)=UInt(pointer(a))
const THREADED=quote
    @inline sum32(x::Float32)=AMDGPU.subgroup(x,Int32(0))
    @noinline function p_mul_t!(y,m,x,ids,mode::Int32,n::Int32,::Val{P},::Val{T}) where {P,T}
        gid0()==0 && AMDGPU.onhost(()->Product.product!(Ptr{Float32}(at(y)),Ptr{UInt8}(m.ptr),Ptr{Float32}(at(x)),Ptr{Int32}(at(ids)),
            Int(m.rows),Int(m.K),Int(mode),Int(n),length(x)÷8,length(y)÷8,Val(T)))
        return
    end
end
end

using Serialization
# The few fields of an answer that the comparison needs, out of `jq` on the command line.
answer(file,filter)=[parse.(Float64,split(l)) for l in eachline(`jq -r $filter $file`)]
logsum(v)=(m=maximum(v); m+log(sum(x->exp(Float64(x)-m),v)))
function main(args)
    opts=Dict{String,String}(); flags=Set{String}(); i=1
    while i<=length(args)
        if args[i] in ("--own","--reverse","--force"); push!(flags,args[i]); i+=1; else; opts[args[i]]=args[i+1]; i+=2; end
    end
    AMDGPU.GROUPS[]=parse(Int,get(opts,"--groups","27")); AMDGPU.BACKWARD[]="--reverse" in flags
    "--own" in flags || Core.eval(Kernel,Kernel.THREADED)
    "--force" in flags && append!(Kernel.FORCED,deserialize(opts["--against"]).out)
    Base.invokelatest(check,opts)
end
function check(opts)
    spec=get(opts,"--spec","none"); mode=findfirst(==(spec),("none","mtp","dflash2"))-1
    ctx=parse(Int,get(opts,"--ctx","128")); nt=parse(Int,get(opts,"--tokens","8"))
    t0=time()
    E=Kernel.Engine(Kernel.gguf(opts["--model"]),ctx;mode,draftpath=get(opts,"--draft",""))
    haskey(opts,"--layers") && (E.blocks=E.blocks[1:parse(Int,opts["--layers"])])
    ids=Kernel.encode(E.tk,get(opts,"--prompt","1, 2, 3, 4,")); t1=time()
    length(ids)+nt<=ctx || error("context too small")
    Kernel.PROMPT[]=length(ids); copyto!(E.hostio.ids,1,ids,1,length(ids)); barriers=Kernel.request_kernel(E,length(ids),nt); t2=time()
    out=E.hostio.output[1:E.hostio.control[2]]
    steps=filter(s->!s.prefill,Kernel.STEPS)
    # The logits behind each token: the first from the prefill, then those of the kept positions of every step.
    logits=Kernel.PREDICTED[1][:,1:1]
    for (s,p) in zip(steps,Kernel.PREDICTED[2:end]); logits=hcat(logits,p[:,1:s.kept]); end
    logits=logits[:,1:length(out)]
    println("spec $spec, ",length(E.blocks)," layers, ",AMDGPU.GROUPS[]," workgroups: load ",round(t1-t0;digits=1)," s, run ",round(t2-t1;digits=1)," s, ",barriers," grid barriers")
    println("prompt ",Int.(ids)); println("tokens ",Int.(out))
    println("text ",repr(String(reduce(vcat,(Kernel.piece(E.tk,t) for t in out);init=UInt8[]))))
    println("steps after the prefill ",length(steps),", tokens a step ",[s.kept for s in steps])
    all(isfinite,logits) || error("a logit is not finite")
    all(t->argmax(view(logits,:,t))-1==out[t],eachindex(out)) || error("a token is not the best of its logits")
    haskey(opts,"--save") && serialize(opts["--save"],(;ids,out,logits))
    failed=false
    if haskey(opts,"--against")
        r=deserialize(opts["--against"]); n=min(length(r.out),length(out)); same=r.out[1:n]==out[1:n]
        far=maximum(abs,view(r.logits,:,1:n)-view(logits,:,1:n)); bits=reinterpret(UInt32,r.logits[:,1:n])==reinterpret(UInt32,logits[:,1:n])
        println("against ",basename(opts["--against"]),": $n tokens ",same ? "equal" : "DIFFERENT",", logits ",bits ? "equal in every bit" : "off by up to $far")
        failed|=!same || !bits
    end
    if haskey(opts,"--reference")
        f=opts["--reference"]; ref=[Int(v[1]) for v in answer(f,".tokens[]")]
        n=min(length(ref),length(out)); k=something(findfirst(t->ref[t]!=out[t],1:n),n+1)
        println("reference ",ref); println("equal tokens ",k-1," of ",n)
        # llama.cpp rounds the activations to 8 bits before it multiplies, so the numbers differ a little; most in the
        # logarithms of tokens that have next to no probability.
        best=0.0; likely=0.0; far=(0.0,0.0); lost=zeros(n)
        for v in answer(f,raw".completion_probabilities | to_entries[] | .key as $t | .value.top_logprobs[] | \"\($t) \(.id) \(.logprob)\"")
            t=Int(v[1])+1; t<=min(k,n) || continue
            l=view(logits,:,t); d=v[3]-(l[Int(v[2])+1]-logsum(l)); far=max(far,(abs(d),v[3]))
            Int(v[2])==ref[t] && (best=max(best,abs(d)))
            v[3]>=log(0.01) && (likely=max(likely,abs(d)))
            lost[t]+=exp(v[3])*d
        end
        r4(x)=round(x;digits=4)
        println("log probabilities against the reference, its 10 best of each token up to the first other one: the chosen token off by up to ",
            r4(best),", tokens of 1 percent and more by up to ",r4(likely),", any by up to ",r4(far[1])," where the reference has ",r4(far[2]))
        println("divergence from the reference over these 10: mean ",r4(sum(lost)/n),", largest ",r4(maximum(lost)))
        failed|=k<=n
    end
    failed && error("the comparison failed")
end
main(ARGS)
