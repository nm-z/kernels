# Qwen3.6-35B-A3B GSQ, text inference on engi's RX 7700 XT (gfx1101, 12 GiB).
# Native Julia/AMDGPU kernels; no llama.cpp, Python, CUDA, or external tokenizer at runtime.
# One-time dependency setup:
#   julia --project=env/amd -e 'using Pkg; Pkg.instantiate()'
# Run:
#   julia --project=env/amd qwen3.6-35b-a3b.jl --prompt 'What is 2+2?' --tokens 32
#   ... --download                 fetch the pinned 11.38-GiB text GGUF
#   ... --prepare                  losslessly pack repeated GSQ scales once
#   ... --spec mtp|dflash2          exact greedy speculative decoding
#   ... --compile --spec dflash2    compile/cache a mode without loading weights
#   QWEN36_COMPILE_GFX1101=1 ... --compile  compile for this card on any machine; needs no GPU
#   ... --model FILE --raw         complete an untemplated prompt
# Source checkpoint: https://huggingface.co/ISTA-DASLab/Qwen3.6-35B-A3B-2Bit-GSQ
# GGUF: https://huggingface.co/chtisgit/Qwen3.6-35B-A3B-2Bit-GSQ-hybrid-GGUF
# The converter preserves GSQ assignments; BF16->FP16 block scales incur the errors in its model card.
# Weights are allocated once; one cooperative persistent dispatch executes a request.
# The BF16 input embedding is losslessly packed and resident on the GPU.
# Draft matrices are cached in four bits to fit alongside the resident target.
# Draft approximation affects acceptance only; target verification decides every token.
using Mmap, Printf, Downloads, SHA, TOML, Libdl
# Register the SDK before HIP initializes. Wrapping its documented configure/init
# callbacks retains the client finalizer, so traces are flushed while HIP is alive
# instead of relying on the ordering of two libraries' process-exit handlers.
struct ProfileClientID
    size::Csize_t
    name::Ptr{UInt8}
    handle::UInt32
end
struct ProfileConfig
    size::Csize_t
    initialize::Ptr{Cvoid}
    finalize::Ptr{Cvoid}
    data::Ptr{Cvoid}
end
const PROFILE_ID=Ref(ProfileClientID(24,C_NULL,0))
const PROFILE_CONFIG=Ref(ProfileConfig(32,C_NULL,C_NULL,C_NULL))
const PROFILE_TOOL_CONFIG=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_TOOL_INIT=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_TOOL_FINI=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_TOOL_DATA=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_WRAPPER_INIT=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_FINISH=Ref{Ptr{Cvoid}}(C_NULL)
const PROFILE_HANDLES=Ptr{Cvoid}[]
const PROFILE_DIR=Ref("")
const PROFILE_SIGNALS=Tuple{Int,Vector{UInt8}}[]
const PROFILE_POWER=Pair{String,String}[]
function set_power(path,value)
    open(`sudo -n tee $path`,"w",devnull) do io
        write(io,value,"\n")
    end
end
function restore_power()
    for (path,value) in PROFILE_POWER; set_power(path,value); end
    empty!(PROFILE_POWER)
end
function restore_profile_signals()
    for (sig,act) in PROFILE_SIGNALS
        ccall(:sigaction,Cint,(Cint,Ptr{Cvoid},Ptr{Cvoid}),sig,act,C_NULL)
    end
end
function profile_initialize(finalizer::Ptr{Cvoid},data::Ptr{Cvoid})::Cint
    PROFILE_FINISH[]=finalizer
    ccall(PROFILE_TOOL_INIT[],Cint,(Ptr{Cvoid},Ptr{Cvoid}),finalizer,data)
end
function profile_configure(version::UInt32,runtime::Ptr{UInt8},priority::UInt32,id::Ptr{ProfileClientID})::Ptr{ProfileConfig}
    # Load the client after SDK client discovery. Loading it before discovery
    # registers its exported configure function as a second, duplicate client.
    tool=Libdl.dlopen("/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so",Libdl.RTLD_LAZY|Libdl.RTLD_LOCAL)
    push!(PROFILE_HANDLES,tool); PROFILE_TOOL_CONFIG[]=Libdl.dlsym(tool,:rocprofiler_configure)
    p=ccall(PROFILE_TOOL_CONFIG[],Ptr{ProfileConfig},(UInt32,Ptr{UInt8},UInt32,Ptr{ProfileClientID}),version,runtime,priority,id)
    restore_profile_signals()
    cfg=unsafe_load(p); PROFILE_ID[]=unsafe_load(id); PROFILE_TOOL_INIT[]=cfg.initialize
    PROFILE_TOOL_FINI[]=cfg.finalize; PROFILE_TOOL_DATA[]=cfg.data
    PROFILE_CONFIG[]=ProfileConfig(cfg.size,PROFILE_WRAPPER_INIT[],cfg.finalize,cfg.data)
    Base.unsafe_convert(Ptr{ProfileConfig},PROFILE_CONFIG)
end
function profile_start()
    dir=mktempdir(;prefix="qwen36-profile-",cleanup=false); PROFILE_DIR[]=dir
    atexit(restore_power)
    # RDNA3 gates some perfmon clocks in AUTO. ROCm requires STABLE_STD for
    # meaningful PMC data. Preserve the user's setting and restore it on exit.
    # https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html#setting-gpu-performance-level-for-pmc-profiling
    for card in readdir("/sys/class/drm";join=true)
        occursin(r"^card[0-9]+$",basename(card)) || continue
        path=joinpath(card,"device","power_dpm_force_performance_level")
        isfile(path) || continue
        old=strip(read(path,String))
        old=="profile_standard" && continue
        open(io->println(io,path,'\t',old),joinpath(dir,"power-backup.tsv"),"a")
        push!(PROFILE_POWER,path=>old); set_power(path,"profile_standard")
    end
    # Julia uses SIGSEGV for GC safepoints. The tool's glog failure handler must
    # not replace Julia's handler when a profiler is loaded into a running Julia.
    empty!(PROFILE_SIGNALS)
    for sig in (2,4,6,7,8,10,11,12,15)
        act=zeros(UInt8,256); ccall(:sigaction,Cint,(Cint,Ptr{Cvoid},Ptr{Cvoid}),sig,C_NULL,act)
        push!(PROFILE_SIGNALS,(sig,act))
    end
    PROFILE_WRAPPER_INIT[]=@cfunction(profile_initialize,Cint,(Ptr{Cvoid},Ptr{Cvoid}))
    configure=@cfunction(profile_configure,Ptr{ProfileConfig},(UInt32,Ptr{UInt8},UInt32,Ptr{ProfileClientID}))
    for (k,v) in ("ROCPROF_OUTPUT_PATH"=>dir,"ROCPROF_OUTPUT_FILE_NAME"=>"qwen36","ROCPROF_OUTPUT_FORMAT"=>"csv",
                  "ROCPROF_KERNEL_TRACE"=>"1","ROCPROF_MEMORY_COPY_TRACE"=>"1","ROCPROF_MARKER_API_TRACE"=>"1",
                  "ROCPROF_COUNTER_COLLECTION"=>"1","ROCPROF_COUNTERS"=>"pmc: GPUBusy GRBM_COUNT GRBM_GUI_ACTIVE",
                  "ROCPROF_SELECTED_REGIONS"=>"1","GLOG_minloglevel"=>"3",
                  "ROCPROF_SIGNAL_HANDLERS"=>"0",
                  "ROCPROF_KERNEL_FILTER_INCLUDE_REGEX"=>".*k_request.*","ROCPROF_LOG_LEVEL"=>"error",
                  "ROCPROFILER_LOG_LEVEL"=>"error","ROCTX_LOG_LEVEL"=>"error")
        ENV[k]=v
    end
    status=ccall((:rocprofiler_force_configure,"/opt/rocm/lib/librocprofiler-sdk.so"),Cint,(Ptr{Cvoid},),configure)
    restore_profile_signals()
    status==0 || error("profiler configuration failed: $status")
    dir
end
function profile_finish()
    f=PROFILE_TOOL_FINI[]; f==C_NULL && error("profiler did not initialize")
    # The tool stops its contexts and flushes its buffers. SDK retains its HSA
    # interception state until normal process shutdown, after HIP destroys queues.
    ccall(f,Cvoid,(Ptr{Cvoid},),PROFILE_TOOL_DATA[]); PROFILE_TOOL_FINI[]=C_NULL
    restore_power()
end
if abspath(PROGRAM_FILE)==@__FILE__() && !any(a->a in ("--help","--compile","--download","--prepare"),ARGS)
    profile_start()
end
using AMDGPU
const SOURCE_DIGEST=let source=read(@__FILE__,String)
    clip(a,b)=source[first(findfirst(a,source)):first(findfirst(b,source))-1]
    bytes2hex(sha256(clip(r"(?m)^# Device primitives",r"(?m)^struct DMat")*
                    clip(r"(?m)^function k_norm!",r"(?m)^# Tokenizer follows")*
                    clip(r"(?m)^struct PMat",r"(?m)^mutable struct Engine")*
                    clip(r"(?m)^function buffers",r"(?m)^const DRAFT_FILE")*
                    clip(r"(?m)^crosscompile",r"(?m)^function request!")*
                    match(r"(?m)^bf32\(.*$",source).match))
end

const MODEL_REV = "34a912bde355affe80eb1af654475a6fe9feff5f"
const MODEL_FILE = "Qwen3.6-35B-A3B-GSQ-hybrid.gguf"
const MODEL_URL = "https://huggingface.co/chtisgit/Qwen3.6-35B-A3B-2Bit-GSQ-hybrid-GGUF/resolve/$MODEL_REV/$MODEL_FILE"
const MODEL_SHA = "8e50912f5d0703401ca21b09deb2ee8a84d03536ade6fb44815fcb40a0b03596"
const MODEL_BYTES = 12_217_776_832
const DEFAULT_MODEL = joinpath(homedir(), "models-cache", "qwen3.6-gsq", MODEL_FILE)
const TYPES = Dict(0=>(1,4), 1=>(1,2), 8=>(32,34), 30=>(1,2), 42=>(64,18))

struct Tensor
    typ::Int
    dims::Vector{Int}                 # GGML order: contiguous input, output, expert
    off::Int
    nbytes::Int
end
struct GModel
    kv::Dict{String,Any}
    tensors::Dict{String,Tensor}
    map::Vector{UInt8}
    identity::String
end
rowbytes(t::Tensor) = t.dims[1] ÷ TYPES[t.typ][1] * TYPES[t.typ][2]
function gguf(path)
    open(path) do io
        String(read(io, 4)) == "GGUF" || error("$path: not GGUF")
        read(io, UInt32) == 3 || error("GGUF v3 required")
        nt, nk = Int(read(io, UInt64)), Int(read(io, UInt64))
        rdstr() = String(read(io, Int(read(io, UInt64))))
        scalar = Dict(0=>UInt8, 1=>Int8, 2=>UInt16, 3=>Int16, 4=>UInt32, 5=>Int32,
                      6=>Float32, 7=>Bool, 10=>UInt64, 11=>Int64, 12=>Float64)
        function val(t)
            t == 8 && return rdstr()
            if t == 9
                et, n = Int(read(io, UInt32)), Int(read(io, UInt64))
                return et == 8 ? [rdstr() for _ in 1:n] : [read(io, scalar[et]) for _ in 1:n]
            end
            read(io, scalar[t])
        end
        kv = Dict{String,Any}()
        for _ in 1:nk
            k = rdstr(); kv[k] = val(Int(read(io, UInt32)))
        end
        raw = Tuple{String,Int,Vector{Int},Int}[]
        for _ in 1:nt
            n = rdstr(); nd = Int(read(io, UInt32)); dims = [Int(read(io, UInt64)) for _ in 1:nd]
            typ, off = Int(read(io, UInt32)), Int(read(io, UInt64))
            haskey(TYPES, typ) || error("$n: unsupported GGML type $typ; use the GSQ hybrid GGUF")
            push!(raw, (n, typ, dims, off))
        end
        align = Int(get(kv, "general.alignment", 32)); base = cld(position(io), align) * align
        tensors = Dict{String,Tensor}()
        for (n, typ, dims, off) in raw
            block, bytes = TYPES[typ]; prod(dims) % block == 0 || error("$n: invalid block shape")
            nb = prod(dims) ÷ block * bytes
            base + off + nb <= filesize(path) || error("$path: incomplete download ($n is past EOF)")
            tensors[n] = Tensor(typ, dims, base + off, nb)
        end
        identity=bytes2hex(sha256(string(realpath(path),':',stat(path).mtime,':',filesize(path))))
        GModel(kv, tensors, Mmap.mmap(path),identity)
    end
end
bytes(g, t::Tensor) = view(g.map, t.off+1:t.off+t.nbytes)
bf32(u::UInt16) = reinterpret(Float32, UInt32(u) << 16)
function tensor_f32(g, name)
    t = g.tensors[name]; b = bytes(g, t)
    t.typ == 0 && return copy(reinterpret(Float32, b))
    t.typ == 1 && return Float32.(reinterpret(Float16, b))
    t.typ == 30 && return bf32.(reinterpret(UInt16, b))
    error("$name: expected unquantized tensor")
end
function embedding(g, id)
    t = g.tensors["token_embd.weight"]; 0 <= id < t.dims[2] || error("invalid token $id")
    t.typ == 30 || error("expected BF16 embedding")
    o = t.off + id * rowbytes(t)
    bf32.(reinterpret(UInt16, view(g.map, o+1:o+rowbytes(t))))
end

# Device primitives use 32-lane subgroups, valid on both wave32 and wave64 AMD targets.
@inline tid0() = Int32(workitemIdx().x) - Int32(1)
@inline gid0() = (Int32(workgroupIdx().x)-Int32(1))*Int32(workgroupDim().x)+tid0()
@inline function sum32(x)
    for d in (16, 8, 4, 2, 1)
        x += AMDGPU.Device.shfl_down(x, Int32(d), UInt32(32))
    end
    x
end
@inline sigm(x) = 1.0f0 / (1.0f0 + exp(-x))
@inline clockgpu() = ccall("extern __ockl_steadyctr_u64", llvmcall, UInt64, ())
# Phases are serialized. Reuse one workgroup workspace rather than reserving
# separate LDS allocations for every inlined normalization/reduction callsite.
@inline function scratch(::Type{T},n::Integer,offset::Integer=0) where T
    p=Base.llvmcall(("""
    @qwen36_workgroup_scratch = linkonce_odr addrspace(3) global [1040 x i32] undef, align 16
    define ptr addrspace(3) @entry() alwaysinline {
      %p = getelementptr [1040 x i32], ptr addrspace(3) @qwen36_workgroup_scratch, i32 0, i32 0
      ret ptr addrspace(3) %p
    }
    ""","entry"),Core.LLVMPtr{UInt32,3},Tuple{})
    AMDGPU.ROCDeviceArray{T,1,3}((Int(n),),reinterpret(Core.LLVMPtr{T,3},p)+offset*sizeof(T))
end
@inline silu(x) = x * sigm(x)
@inline softplus(x) = max(x, 0.0f0) + log1p(exp(-abs(x)))
@inline function u16(W, o)
    @inbounds UInt16(W[o+1]) | UInt16(W[o+2]) << 8
end
@inline half(W, o) = Float32(reinterpret(Float16, u16(W, o)))
@inline function embvalue(W,i::Int64)
    block=i>>6; j=Int32(i&63); a=Int32(4block)
    o=@inbounds Int32(UInt32(W[a+1])|UInt32(W[a+2])<<8|UInt32(W[a+3])<<16|UInt32(W[a+4])<<24)
    base=@inbounds W[o+1]
    if base==0xff
        return bf32(u16(W,o+Int32(1)+Int32(2)*j))
    end
    lo=@inbounds W[o+j+2]; packed=@inbounds W[o+Int32(66)+(j>>1)]
    e=(packed>>(Int32(4)*(j&Int32(1))))&0x0f
    exponent=e==0x0f ? UInt16(0) : UInt16(base)+UInt16(e)
    bf32((UInt16(lo&0x7f))|(UInt16(lo&0x80)<<8)|(exponent<<7))
end
@inline function weight(W, row, k, K, ::Val{T}) where T
    if T == 42 || T == 142
        block=T==42 ? Int32(64) : Int32(128); bs=T==42 ? Int32(18) : Int32(34)
        o = row * (K ÷ block * bs) + (k ÷ block) * bs
        j = k & (block-Int32(1))
        q = @inbounds W[o+Int32(3)+(j>>Int32(2))]
        return half(W, o) * Float32(Int32((q >> (Int32(2)*(j&Int32(3)))) & 0x03)-Int32(1))
    elseif T == 8
        o = row * (K ÷ Int32(32) * Int32(34)) + (k ÷ Int32(32)) * Int32(34)
        q = @inbounds W[o+Int32(3)+(k&Int32(31))]
        return half(W, o) * Float32(reinterpret(Int8, q))
    elseif T == 144
        o=row*(K÷Int32(32)*Int32(18))+(k÷Int32(32))*Int32(18)
        q=@inbounds W[o+Int32(3)+((k&Int32(31))>>Int32(1))]
        return half(W,o)*Float32(Int32((q>>(Int32(4)*(k&Int32(1))))&0x0f)-Int32(8))
    elseif T == 30
        return bf32(u16(W, Int32(2)*(row*K+k)))
    elseif T == 1
        return half(W, Int32(2)*(row*K+k))
    else
        o = Int32(4)*(row*K+k)
        u = @inbounds UInt32(W[o+1]) | UInt32(W[o+2]) << 8 | UInt32(W[o+3]) << 16 | UInt32(W[o+4]) << 24
        return reinterpret(Float32, u)
    end
end
struct DMat
    W::AbstractVector{UInt8}
    typ::Int
    K::Int
    rows::Int
end
const UPLOAD_PTR=Ref{Ptr{Cvoid}}(C_NULL)
const UPLOAD_BYTES=32*1024*1024
function upload!(W,src::Ptr{UInt8},nb::Int)
    if UPLOAD_PTR[]==C_NULL
        AMDGPU.HIP.hipHostMalloc(UPLOAD_PTR,UPLOAD_BYTES,0)
    end
    host=Ptr{UInt8}(UPLOAD_PTR[]); stm=AMDGPU.stream()
    GC.@preserve W begin
        for off in 0:UPLOAD_BYTES:nb-1
            n=min(UPLOAD_BYTES,nb-off); unsafe_copyto!(host,src+off,n)
            AMDGPU.HIP.hipMemcpyAsync(pointer(W)+off,host,n,AMDGPU.HIP.hipMemcpyHostToDevice,stm)
            AMDGPU.HIP.hipStreamSynchronize(stm)
        end
    end
    W
end
function free_upload!()
    if UPLOAD_PTR[]!=C_NULL
        AMDGPU.HIP.hipHostFree(UPLOAD_PTR[]); UPLOAD_PTR[]=C_NULL
    end
end
draft_quantized(name,t)=t.typ==8 && !(name in ("selector_predecessor.weight","selector_successor.weight"))
function DMat(g, name;draft=false)
    t = g.tensors[name]
    if draft && draft_quantized(name,t)
        packed=Mmap.mmap(packdraft(g,name)); W=ROCArray{UInt8}(undef,length(packed))
        GC.@preserve packed upload!(W,pointer(packed),length(packed))
        releasepages(packed,0,length(packed))
        return DMat(W,144,t.dims[1],prod(t.dims[2:end]))
    end
    if t.typ==42
        # The source repeats each group-of-128 scale in two 64-value blocks.
        # Remove the identical copy, preserving every weight bit and scale bit.
        t.dims[1]%128==0 || error("Q2_0 row is not a multiple of 128")
        packed=Mmap.mmap(packedweight(g,name))
        W=ROCArray{UInt8}(undef,length(packed))
        GC.@preserve packed upload!(W,pointer(packed),length(packed))
        releasepages(packed,0,length(packed))
        return DMat(W,142,t.dims[1],prod(t.dims[2:end]))
    end
    W=ROCArray{UInt8}(undef,t.nbytes)
    GC.@preserve g upload!(W,pointer(g.map)+t.off,t.nbytes)
    releasepages(g,t)
    DMat(W,t.typ,t.dims[1],prod(t.dims[2:end]))
end
function releasepages(g,t)
    # Uploaded tensors need no second host copy; avoid paging out live desktop apps.
    releasepages(g.map,t.off,t.nbytes)
end
function releasepages(data,off,nb)
    GC.@preserve data begin
        a=UInt(pointer(data))+UInt(off); lo=cld(a,UInt(4096))*UInt(4096)
        hi=fld(a+UInt(nb),UInt(4096))*UInt(4096)
        hi>lo && ccall(:madvise,Cint,(Ptr{Cvoid},Csize_t,Cint),Ptr{Cvoid}(lo),hi-lo,4)
    end
    nothing
end
function packedweight(g,name)
    t=g.tensors[name]; nb=t.nbytes÷36
    p=joinpath(homedir(),".cache","qwen36","weights-"*g.identity,name*".q2")
    isfile(p) && filesize(p)==34nb && return p
    mkpath(dirname(p)); tmp=p*".part"
    open(tmp,"w+") do io
        truncate(io,34nb); packed=Mmap.mmap(io,Vector{UInt8},(34nb,))
        GC.@preserve g packed begin
            src=pointer(g.map)+t.off; dst=pointer(packed)
            for j in 0:nb-1
                a=unsafe_load(Ptr{UInt16}(src+36j)); b=unsafe_load(Ptr{UInt16}(src+36j+18))
                a==b || error("$name: unequal scale pair; cannot losslessly compact")
                unsafe_store!(Ptr{UInt16}(dst+34j),a)
                unsafe_copyto!(dst+34j+2,src+36j+2,16)
                unsafe_copyto!(dst+34j+18,src+36j+20,16)
            end
        end
        Mmap.sync!(packed); releasepages(packed,0,length(packed)); releasepages(g,t)
    end
    mv(tmp,p;force=true); phase("packed $name"); p
end
function packedembedding(g)
    t=g.tensors["token_embd.weight"]; t.typ==30 || error("expected BF16 embedding")
    p=joinpath(homedir(),".cache","qwen36","weights-"*g.identity,"embedding.b12")
    isfile(p) && return p
    mkpath(dirname(p)); tmp=p*".part"; blocks=prod(t.dims)÷64; used=4blocks
    open(tmp,"w+") do io
        truncate(io,4blocks+129blocks)
        packed=Mmap.mmap(io,Vector{UInt8},(4blocks+129blocks,))
        GC.@preserve g packed begin
            src=Ptr{UInt16}(pointer(g.map)+t.off); dst=pointer(packed)
            for b in 0:blocks-1
                low=255; high=0
                for j in 1:64
                    v=unsafe_load(src,64b+j); e=Int((v>>7)&0xff)
                    if e!=0; low=min(low,e); high=max(high,e); end
                end
                low==255 && (low=0)
                unsafe_store!(Ptr{UInt32}(dst+4b),UInt32(used))
                if high-low>14
                    packed[used+1]=0xff
                    unsafe_copyto!(dst+used+1,Ptr{UInt8}(src+128b),128)
                    used+=129
                else
                    packed[used+1]=UInt8(low)
                    for j in 0:2:62
                        v=unsafe_load(src,64b+j+1); w=unsafe_load(src,64b+j+2)
                        ev=Int((v>>7)&0xff); ew=Int((w>>7)&0xff)
                        cv=ev==0 ? 15 : ev-low; cw=ew==0 ? 15 : ew-low
                        packed[used+j+2]=UInt8((v&0x7f)|((v>>8)&0x80))
                        packed[used+j+3]=UInt8((w&0x7f)|((w>>8)&0x80))
                        packed[used+66+j÷2]=UInt8(cv|(cw<<4))
                    end
                    used+=97
                end
            end
        end
        Mmap.sync!(packed); releasepages(packed,0,length(packed)); releasepages(g,t)
    end
    open(io->truncate(io,used),tmp,"r+")
    mv(tmp,p;force=true); phase("packed embedding"); p
end
function prepare(g)
    packedembedding(g)
    for (name,t) in sort!(collect(g.tensors);by=x->last(x).off)
        t.typ==42 && packedweight(g,name)
    end
end
function packdraft(g,name)
    t=g.tensors[name]; nb=t.nbytes÷34
    p=joinpath(homedir(),".cache","qwen36","draft-"*g.identity,name*".q4")
    isfile(p) && filesize(p)==18nb && return p
    mkpath(dirname(p)); tmp=p*".part"
    open(tmp,"w+") do io
        truncate(io,18nb); packed=Mmap.mmap(io,Vector{UInt8},(18nb,))
        GC.@preserve g packed begin
            src=pointer(g.map)+t.off; dst=pointer(packed)
            for b in 0:nb-1
                a=src+34b; d=dst+18b; mx=Int32(0)
                for j in 0:31; mx=max(mx,abs(Int32(unsafe_load(Ptr{Int8}(a+2+j))))); end
                old=Float32(unsafe_load(Ptr{Float16}(a)))
                scale=Float16(old*Float32(mx)/7.0f0); unsafe_store!(Ptr{Float16}(d),scale)
                factor=scale==0 ? 0.0f0 : old/Float32(scale)
                for j in 0:15
                    lo=clamp(round(Int32,Float32(unsafe_load(Ptr{Int8}(a+2+2j)))*factor),-8,7)+8
                    hi=clamp(round(Int32,Float32(unsafe_load(Ptr{Int8}(a+3+2j)))*factor),-8,7)+8
                    unsafe_store!(d+2+j,UInt8(lo|(hi<<4)))
                end
            end
        end
        Mmap.sync!(packed); releasepages(packed,0,length(packed)); releasepages(g,t)
    end
    mv(tmp,p;force=true); phase("packed draft $name"); p
end
function k_norm!(y, x, w, n::Int32, eps::Float32)
    ti = tid0(); s = scratch(Float32,256)
    a = 0.0f0
    for i in ti:Int32(256):n-Int32(1)
        @inbounds a = fma(x[i+1], x[i+1], a)
    end
    s[ti+1] = a; sync_workgroup()
    for d in (128,64,32,16,8,4,2,1)
        ti < d && (@inbounds s[ti+1] += s[ti+d+1]); sync_workgroup()
    end
    scale = 1.0f0 / sqrt(s[1]/Float32(n)+eps)
    for i in ti:Int32(256):n-Int32(1)
        @inbounds y[i+1] = x[i+1]*scale*w[i+1]
    end
    sync_workgroup()
    return
end
function k_add!(x,y,n::Int32)
    for i in gid0():Int32(workgroupDim().x)*Int32(gridGroupDim().x):n-Int32(1)
        @inbounds x[i+1]+=y[i+1]
    end
    return
end
function k_swiglu!(h,g,u,n::Int32)
    for i in gid0():Int32(workgroupDim().x)*Int32(gridGroupDim().x):n-Int32(1)
        @inbounds h[i+1]=silu(g[i+1])*u[i+1]
    end
    return
end

# DeltaNet: causal depthwise convolution; unit-length q/k; gated delta recurrence;
# per-value-head RMS norm followed by SiLU(z). GGUF value heads are in tiled order.
function k_conv!(u,x,st,w,t::Int32,n::Int32)
    for c in gid0():Int32(workgroupDim().x)*Int32(gridGroupDim().x):n-Int32(1)
        @inbounds begin
            a=w[4c+1]*st[((t+1)&3)*n+c+1]
            a=fma(w[4c+2],st[((t+2)&3)*n+c+1],a)
            a=fma(w[4c+3],st[((t+3)&3)*n+c+1],a)
            a=fma(w[4c+4],x[c+1],a)
            u[c+1]=silu(a); st[(t&3)*n+c+1]=x[c+1]
        end
    end
    return
end
function k_qknorm!(q,k,u,nk::Int32,eps::Float32,h::Int32)
    d=tid0()
    sq=scratch(Float32,256); sk=scratch(Float32,256,256)
    @inbounds begin
        qv=d<128 ? u[128h+d+1] : 0.0f0; kv=d<128 ? u[128nk+128h+d+1] : 0.0f0
        sq[d+1]=qv*qv; sk[d+1]=kv*kv; sync_workgroup()
        for s in (128,64,32,16,8,4,2,1)
            if d<s; sq[d+1]+=sq[d+s+1]; sk[d+1]+=sk[d+s+1]; end
            sync_workgroup()
        end
        if d<128
            q[128h+d+1]=qv/max(sqrt(sq[1]),eps)*0.08838834764831845f0
            k[128h+d+1]=kv/max(sqrt(sk[1]),eps)
        end
    end
    sync_workgroup()
    return
end
function k_delta!(o,state,q,k,u,a,b,dt,aa,nk::Int32,bh::Int32)
    # Eight value rows per workgroup, one wave per row and four keys per lane.
    h=bh÷Int32(16); ti=tid0(); lane=ti&Int32(31)
    c=(bh&Int32(15))*Int32(8)+(ti>>Int32(5)); d=Int32(4)*lane
    @inbounds begin
        kh=h%nk
        decay=exp(aa[h+1]*softplus(a[h+1]+dt[h+1])); beta=sigm(b[h+1])
        base=Int32(16384)*h+Int32(128)*c+d
        sv=ntuple(j->state[base+j]*decay,Val(4))
        kv=ntuple(j->k[Int32(128)*kh+d+j],Val(4))
        qv=ntuple(j->q[Int32(128)*kh+d+j],Val(4))
        r=0.0f0
        for j in 1:4; r=fma(sv[j],kv[j],r); end
        r=AMDGPU.Device.shfl(sum32(r),Int32(0),UInt32(32))
        delta=beta*(u[Int32(256)*nk+Int32(128)*h+c+1]-r)
        nv=ntuple(j->fma(kv[j],delta,sv[j]),Val(4)); v=0.0f0
        for j in 1:4
            state[base+j]=nv[j]; v=fma(nv[j],qv[j],v)
        end
        v=sum32(v); lane==0 && (o[Int32(128)*h+c+1]=v)
    end
    return
end
function k_gatednorm!(o,raw,z,w,eps::Float32,h::Int32)
    d=tid0()
    sh=scratch(Float32,256)
    @inbounds begin
        x=d<128 ? raw[128h+d+1] : 0.0f0; sh[d+1]=x*x; sync_workgroup()
        for s in (128,64,32,16,8,4,2,1)
            d<s && (sh[d+1]+=sh[d+s+1]); sync_workgroup()
        end
        d<128 && (o[128h+d+1]=x/sqrt(sh[1]/128.0f0+eps)*w[d+1]*silu(z[128h+d+1]))
    end
    sync_workgroup()
    return
end

# Gated grouped-query attention. FP32 KV cache; partial NeoX RoPE (64 of 256 dims).
# Text positions are equal on all IMRoPE axes, so the multimodal sections coincide here.
function k_attnprep!(q,kc,vc,qg,k,v,qn,kn,t::Int32,nq::Int32,nkv::Int32,theta::Float32,eps::Float32,h::Int32,ropepos::Int32=t)
    d=tid0()
    sh=scratch(Float32,256); ss=scratch(Float32,256,256)
    isq=h<nq; hh=isq ? h : h-nq
    @inbounds begin
        x=isq ? qg[512hh+d+1] : k[256hh+d+1]
        ss[d+1]=x*x; sync_workgroup()
        for s in (128,64,32,16,8,4,2,1)
            d<s && (ss[d+1]+=ss[d+s+1]); sync_workgroup()
        end
        w=isq ? qn[d+1] : kn[d+1]
        sh[d+1]=x/sqrt(ss[1]/256.0f0+eps)*w; sync_workgroup()
        y=sh[d+1]
        if d<64
            p=d%Int32(32); angle=Float32(ropepos)*theta^(-Float32(p)/32.0f0)
            sn,cs=sincos(angle)
            y=d<32 ? fma(-sh[d+33],sn,sh[d+1]*cs) : fma(sh[d-31],sn,sh[d+1]*cs)
        end
        if isq
            q[256hh+d+1]=y
        else
            ix=(t*nkv+hh)*256+d+1; kc[ix]=y; vc[ix]=v[256hh+d+1]
        end
    end
    sync_workgroup()
    return
end
function k_attnscore!(scores,q,kc,t::Int32,nq::Int32,nkv::Int32,ctx::Int32,h::Int32,chunk::Int32)
    ti=tid0(); lane=ti&Int32(31)
    p=chunk*Int32(8)+(ti>>Int32(5))
    if p<=t
        kh=h÷(nq÷nkv); a=0.0f0
        for d in lane:Int32(32):Int32(255)
            @inbounds a=fma(q[256h+d+1],kc[(p*nkv+kh)*256+d+1],a)
        end
        a=sum32(a)*0.0625f0
        lane==0 && (@inbounds scores[h*ctx+p+1]=a)
    end
    return
end
function k_softmax!(p,t::Int32,ctx::Int32,h::Int32)
    d=tid0(); sh=scratch(Float32,256)
    m=-Inf32
    for i in d:Int32(256):t; @inbounds m=max(m,p[h*ctx+i+1]); end
    sh[d+1]=m; sync_workgroup()
    for s in (128,64,32,16,8,4,2,1)
        d<s && (sh[d+1]=max(sh[d+1],sh[d+s+1])); sync_workgroup()
    end
    m=sh[1]; sync_workgroup(); total=0.0f0
    for i in d:Int32(256):t
        @inbounds v=exp(p[h*ctx+i+1]-m); p[h*ctx+i+1]=v; total+=v
    end
    sh[d+1]=total; sync_workgroup()
    for s in (128,64,32,16,8,4,2,1)
        d<s && (sh[d+1]+=sh[d+s+1]); sync_workgroup()
    end
    den=sh[1]
    for i in d:Int32(256):t; @inbounds p[h*ctx+i+1]/=den; end
    sync_workgroup()
    return
end
function k_attnout!(o,p,vc,qg,t::Int32,nq::Int32,nkv::Int32,ctx::Int32,h::Int32)
    d=tid0(); kh=h÷(nq÷nkv); a=0.0f0
    for i in Int32(0):t
        @inbounds a=fma(p[h*ctx+i+1],vc[(i*nkv+kh)*256+d+1],a)
    end
    @inbounds o[256h+d+1]=a*sigm(qg[512h+256+d+1])
    return
end

# Selected experts are read directly from resident, packed GPU weights.
function k_moemix!(x,down,weights,shared,sg,n::Int32,ns::Int32)
    for i in gid0():Int32(workgroupDim().x)*Int32(gridGroupDim().x):n-Int32(1)
        @inbounds begin
            a=shared[i+1]*sigm(sg[1])
            for e in Int32(0):ns-Int32(1); a=fma(down[e*n+i+1],weights[e+1],a); end
            x[i+1]+=a
        end
    end
    return
end

# Tokenizer follows the existing flashnext.jl byte BPE and qwen35 Unicode pre-split.
const F_UNDEF, F_NUMBER, F_LETTER, F_SEP, F_MARK, F_PUNCT, F_SYM, F_CTRL, F_WS = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x100
const WS_CPTS = Set{UInt32}([0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005,
    0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000])
function cflags(c::UInt32)
    c >= 0x110000 && return 0
    cat = Base.Unicode.category_code(Char(c))
    f = cat == 0 ? F_UNDEF : cat <= 5 ? F_LETTER : cat <= 8 ? F_MARK : cat <= 11 ? F_NUMBER : cat <= 18 ? F_PUNCT :
        cat <= 22 ? F_SYM : cat <= 25 ? F_SEP : F_CTRL
    c in WS_CPTS ? f | F_WS : f
end

struct Tok
    text::Vector{String}
    typ::Vector{Int32}
    ids::Dict{String,Int32}
    ranks::Dict{String,Int32}
    special::Vector{Int32}          # control / user-defined / unknown ids, longest text first
    byte2u::Vector{String}          # byte -> its byte-level character (UTF-8)
    u2byte::Dict{Char,UInt8}
    eos::Int32
end
function Tok(g::GModel)
    kv = g.kv
    kv["tokenizer.ggml.model"] == "gpt2" || error("tokenizer model is not gpt2")
    kv["tokenizer.ggml.pre"] == "qwen35" || error("tokenizer pre is $(kv["tokenizer.ggml.pre"]), only qwen35 is implemented")
    text = kv["tokenizer.ggml.tokens"]::Vector{String}
    typ = Int32.(kv["tokenizer.ggml.token_type"])
    ids = Dict{String,Int32}()
    for (i, s) in enumerate(text)
        haskey(ids, s) || (ids[s] = i - 1)
    end
    ranks = Dict{String,Int32}()
    for (i, s) in enumerate(kv["tokenizer.ggml.merges"]::Vector{String})
        haskey(ranks, s) || (ranks[s] = i - 1)
    end
    special = Int32[i - 1 for i in eachindex(typ) if typ[i] in (2, 3, 4)]
    sort!(special; by = i -> (-ncodeunits(text[i+1]), i))
    byte2u = Vector{String}(undef, 256); u2byte = Dict{Char,UInt8}()
    extra = 0
    for b in 0:255
        keep = (0x21 <= b <= 0x7e) || (0xa1 <= b <= 0xac) || (0xae <= b <= 0xff)
        c = keep ? Char(b) : Char(256 + extra)
        keep || (extra += 1)
        byte2u[b+1] = string(c); u2byte[c] = UInt8(b)
    end
    Tok(text, typ, ids, ranks, special, byte2u, u2byte, Int32(kv["tokenizer.ggml.eos_token_id"]))
end

# llama.cpp cpts_from_utf8: an invalid sequence yields U+FFFD and consumes one byte
function cpts(s::Vector{UInt8})
    out = UInt32[]; i = 1; n = length(s)
    while i <= n
        b = s[i]
        if b < 0x80
            push!(out, b); i += 1; continue
        end
        ok = false
        if (b & 0x40) != 0
            if (b & 0x20) == 0
                if i + 1 <= n && (s[i+1] & 0xc0) == 0x80
                    r = (UInt32(b & 0x1f) << 6) | (s[i+1] & 0x3f)
                    r >= 0x80 && (push!(out, r); i += 2; ok = true)
                end
            elseif (b & 0x10) == 0
                if i + 2 <= n && (s[i+1] & 0xc0) == 0x80 && (s[i+2] & 0xc0) == 0x80
                    r = (UInt32(b & 0x0f) << 12) | (UInt32(s[i+1] & 0x3f) << 6) | (s[i+2] & 0x3f)
                    r >= 0x800 && (push!(out, r); i += 3; ok = true)
                end
            elseif (b & 0x08) == 0
                if i + 3 <= n && (s[i+1] & 0xc0) == 0x80 && (s[i+2] & 0xc0) == 0x80 && (s[i+3] & 0xc0) == 0x80
                    r = (UInt32(b & 0x07) << 18) | (UInt32(s[i+1] & 0x3f) << 12) | (UInt32(s[i+2] & 0x3f) << 6) | (s[i+3] & 0x3f)
                    0x10000 <= r <= 0x10ffff && (push!(out, r); i += 4; ok = true)
                end
            end
        end
        ok || (push!(out, 0xfffd); i += 1)
    end
    out
end

# unicode_regex_split_custom_qwen35 over cp: word lengths in codepoints
function split_qwen35(cp::Vector{UInt32})
    n = length(cp); OUT = 0xffffffff
    C(p) = p < n ? cp[p+1] : OUT
    FL(p) = p < n ? cflags(cp[p+1]) : 0
    lower(c) = (0x41 <= c <= 0x5a) ? c + 0x20 : c
    lens = Int[]; prev = 0
    add(e) = (e > prev && push!(lens, e - prev); prev = e)
    pos = 0
    while pos < n
        c = C(pos); f = FL(pos)
        if c == UInt32('\'') && pos + 1 < n
            c1 = lower(C(pos + 1))
            if c1 in (UInt32('s'), UInt32('t'), UInt32('m'), UInt32('d'))
                add(pos + 2); pos += 2; continue
            end
            if pos + 2 < n
                c2 = lower(C(pos + 2))
                if (c1 == UInt32('r') && c2 == UInt32('e')) || (c1 == UInt32('v') && c2 == UInt32('e')) || (c1 == UInt32('l') && c2 == UInt32('l'))
                    add(pos + 3); pos += 3; continue
                end
            end
        end
        if !(c == 0x0d || c == 0x0a || (f & F_NUMBER) != 0)
            if (f & (F_LETTER | F_MARK)) != 0 || (FL(pos + 1) & (F_LETTER | F_MARK)) != 0
                pos += 1
                while (FL(pos) & (F_LETTER | F_MARK)) != 0
                    pos += 1
                end
                add(pos); continue
            end
        end
        if (f & F_NUMBER) != 0
            pos += 1; add(pos); continue
        end
        f2 = c == 0x20 ? FL(pos + 1) : f
        if (f2 & (F_WS | F_LETTER | F_MARK | F_NUMBER)) == 0 && f != 0
            pos += (c == 0x20)
            while (f2 & (F_WS | F_LETTER | F_MARK | F_NUMBER)) == 0 && f2 != 0
                pos += 1; f2 = FL(pos)
            end
            c2 = C(pos)
            while c2 == 0x0d || c2 == 0x0a
                pos += 1; c2 = C(pos)
            end
            add(pos); continue
        end
        nws = 0; last_rn = 0
        while (FL(pos + nws) & F_WS) != 0
            c2 = C(pos + nws)
            (c2 == 0x0d || c2 == 0x0a) && (last_rn = pos + nws + 1)
            nws += 1
        end
        if last_rn > 0
            pos = last_rn; add(pos); continue
        end
        if nws > 1 && C(pos + nws) != OUT
            pos += nws - 1; add(pos); continue
        end
        if nws > 0
            pos += nws; add(pos); continue
        end
        pos += 1; add(pos)
    end
    lens
end

# BPE of one byte-level word (llm_tokenizer_bpe_session::tokenize)
function bpe_word!(out::Vector{Int32}, tk::Tok, w::String)
    syms = String[]                         # symbol texts (UTF-8 characters of the byte-level word)
    for c in w
        push!(syms, string(c))
    end
    n = length(syms)
    prv = collect(-1:n-2); nxt = [i == n - 1 ? -1 : i + 1 for i in 0:n-1]
    heap = Tuple{Int32,Int,Int,Int}[]       # (rank, left, right, combined length)
    function addb(l, r)
        (l < 0 || r < 0) && return
        rk = get(tk.ranks, syms[l+1] * " " * syms[r+1], Int32(-1))
        rk < 0 && return
        hpush!(heap, (rk, l, r, ncodeunits(syms[l+1]) + ncodeunits(syms[r+1])))
    end
    for i in 1:n-1
        addb(i - 1, i)
    end
    while !isempty(heap)
        rk, l, r, len = hpop!(heap)
        (isempty(syms[l+1]) || isempty(syms[r+1]) || ncodeunits(syms[l+1]) + ncodeunits(syms[r+1]) != len || nxt[l+1] != r) && continue
        syms[l+1] = syms[l+1] * syms[r+1]; syms[r+1] = ""
        nxt[l+1] = nxt[r+1]
        nxt[r+1] >= 0 && (prv[nxt[r+1]+1] = l)
        addb(prv[l+1], l); addb(l, nxt[l+1])
    end
    i = n == 0 ? -1 : 0
    while i != -1
        s = syms[i+1]
        if !isempty(s)
            id = get(tk.ids, s, Int32(-1))
            if id >= 0
                push!(out, id)
            else
                for b in codeunits(s)
                    b1 = get(tk.ids, String([b]), Int32(-1))
                    b1 >= 0 && push!(out, b1)
                end
            end
        end
        i = nxt[i+1]
    end
    out
end
hless(a, b) = a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])
function hpush!(h, x)
    push!(h, x); i = length(h)
    while i > 1
        p = i ÷ 2
        hless(h[i], h[p]) || break
        h[i], h[p] = h[p], h[i]; i = p
    end
end
function hpop!(h)
    top = h[1]; last = pop!(h)
    if !isempty(h)
        h[1] = last; i = 1; n = length(h)
        while true
            l = 2i; r = l + 1; m = i
            l <= n && hless(h[l], h[m]) && (m = l)
            r <= n && hless(h[r], h[m]) && (m = r)
            m == i && break
            h[i], h[m] = h[m], h[i]; i = m
        end
    end
    top
end

function encode_raw!(out::Vector{Int32}, tk::Tok, s::Vector{UInt8})
    isempty(s) && return out
    cp = cpts(s)
    at = 0
    for wl in split_qwen35(cp)
        io = IOBuffer()
        for i in at+1:at+wl
            for b in codeunits(string(Char(cp[i])))
                write(io, tk.byte2u[b+1])
            end
        end
        at += wl
        bpe_word!(out, tk, String(take!(io)))
    end
    out
end
# text -> ids; special tokens written as text become their ids (longest first, left to right)
function encode(tk::Tok, text::AbstractString; parse_special = true)
    frags = Any[Vector{UInt8}(codeunits(text))]
    for id in tk.special
        (!parse_special && tk.typ[id+1] in (2, 3)) && continue
        st = Vector{UInt8}(codeunits(tk.text[id+1]))
        isempty(st) && continue
        nf = Any[]
        for f in frags
            if f isa Int32
                push!(nf, f); continue
            end
            rest = f
            while true
                r = findfirst(st, rest)
                if r === nothing
                    isempty(rest) || push!(nf, rest)
                    break
                end
                first(r) > 1 && push!(nf, rest[1:first(r)-1])
                push!(nf, id)
                rest = rest[last(r)+1:end]
            end
        end
        frags = nf
    end
    out = Int32[]
    for f in frags
        f isa Int32 ? push!(out, f) : encode_raw!(out, tk, f)
    end
    out
end
function piece(tk::Tok, id)
    t = tk.text[id+1]
    tk.typ[id+1] != 1 && return Vector{UInt8}(codeunits(t))
    out = UInt8[]
    for c in t
        b = get(tk.u2byte, c, nothing)
        b === nothing ? append!(out, codeunits(string(c))) : push!(out, b)
    end
    out
end
hidden(tk::Tok, id) = tk.typ[id+1] in (2, 3)
chat_prompt(user) = "<|im_start|>user\n" * user * "<|im_end|>\n<|im_start|>assistant\n<think>\n"

struct Config
    hidden::Int
    layers::Int
    experts::Int
    used::Int
    ff::Int
    nq::Int
    nkv::Int
    nkh::Int
    nvh::Int
    eps::Float32
    theta::Float32
end
function Config(g)
    get(g.kv,"general.architecture","") == "qwen35moe" || error("expected qwen35moe architecture")
    v(k)=Int(g.kv["qwen35moe."*k])
    c=Config(v("embedding_length"),v("block_count"),v("expert_count"),v("expert_used_count"),
             g.tensors["blk.0.ffn_gate_exps.weight"].dims[2],v("attention.head_count"),v("attention.head_count_kv"),
             v("ssm.group_count"),v("ssm.time_step_rank"),Float32(g.kv["qwen35moe.attention.layer_norm_rms_epsilon"]),
             Float32(g.kv["qwen35moe.rope.freq_base"]))
    (c.hidden,c.layers,c.experts,c.used,c.ff,c.nq,c.nkv,c.nkh,c.nvh)==(2048,40,256,8,512,16,2,16,32) ||
        error("this kernel targets Qwen3.6-35B-A3B; unexpected configuration $c")
    Int(g.kv["qwen35moe.rope.dimension_count"])==64 || error("expected 64 rotary dimensions")
    c
end

# The only inference path is one HIP cooperative dispatch for the whole request.
# Descriptors point to weights allocated once at load time.
struct PMat
    ptr::UInt64
    K::Int16
    typ::Int16
    rows::Int32
end
const MNAMES=("attn_qkv.weight","attn_gate.weight","ssm_alpha.weight","ssm_beta.weight","ssm_out.weight",
              "attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ffn_gate_inp.weight",
              "ffn_gate_inp_shexp.weight","ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",
              "ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight")
const VNAMES=("attn_norm.weight","post_attention_norm.weight","ssm_a","ssm_dt.bias",
              "ssm_conv1d.weight","ssm_norm.weight","attn_q_norm.weight","attn_k_norm.weight")
struct PBlock
    mat::NTuple{17,PMat}
    vec::NTuple{8,UInt64}
    state::UInt64
    conv::UInt64
    kc::UInt64
    vc::UInt64
    ss::UInt64
    cs::UInt64
    linear::Bool
end
PMat(m::DMat)=PMat(UInt(pointer(m.W)),Int16(m.K),Int16(m.typ),Int32(m.rows))
# Load descriptor fields when used. Copying a complete 392-byte block descriptor
# into the persistent loop keeps every matrix pointer live across every phase
# and spills scalar registers into per-thread scratch memory.
struct BlockRef{T}
    ptr::UInt64
end
struct FieldRef{T,N}
    ptr::UInt64
end
@inline Base.getindex(a::FieldRef{T,N},i::Integer) where {T,N}=
    unsafe_load(Core.LLVMPtr{T,1}(getfield(a,:ptr)),i)
@inline blockref(a,i::Integer)=BlockRef{eltype(a)}(UInt64(pointer(a))+UInt64(i-1)*UInt64(sizeof(eltype(a))))
@inline Base.getproperty(b::BlockRef,s::Symbol)=blockfield(b,Val(s))
@generated function blockfield(b::BlockRef{T},::Val{S}) where {T,S}
    i=Base.fieldindex(T,S); F=fieldtype(T,i); off=fieldoffset(T,i)
    address=:(getfield(b,:ptr)+UInt64($off))
    if F<:Tuple
        return :(FieldRef{$(fieldtype(F,1)),$(fieldcount(F))}($address))
    end
    :(unsafe_load(Core.LLVMPtr{$F,1}($address)))
end
# Sizes are type parameters: the persistent loop carries one pointer per buffer,
# instead of retaining 36 four-word array descriptors in scarce scalar registers.
struct PBuf{T,N}
    ptr::UInt64
end
@inline Base.length(::PBuf{T,N}) where {T,N}=N
@inline Base.eltype(::PBuf{T,N}) where {T,N}=T
@inline Base.pointer(b::PBuf{T,N}) where {T,N}=Core.LLVMPtr{T,1}(b.ptr)
@inline Base.getindex(b::PBuf,i::Integer)=unsafe_load(pointer(b),i)
@inline Base.setindex!(b::PBuf,v,i::Integer)=(unsafe_store!(pointer(b),v,i);v)
pbuf(a)=PBuf{eltype(a),length(a)}(UInt(pointer(a)))
struct Activations{T}
    ptr::UInt64
end
@inline Base.getproperty(b::Activations,s::Symbol)=activation(b,Val(s))
@generated function activation(b::Activations{T},::Val{S}) where {T,S}
    i=Base.fieldindex(T,S); F=fieldtype(T,i)
    :($F(unsafe_load(Core.LLVMPtr{UInt64,1}(getfield(b,:ptr)),$i)))
end
activations(b,table)=Activations{typeof(map(pbuf,b))}(UInt64(pointer(table)))
rocdesc(a::AbstractArray)=pbuf(a)
rocdesc(a)=a
@inline av(::Type{T},p::UInt64,n::Integer) where T =
    AMDGPU.ROCDeviceArray{T,1,1}((Int(n),),Core.LLVMPtr{T,1}(p))
@inline fv(p::UInt64,n::Integer=16384)=av(Float32,p,n)
# HIP reserves the complete grid before any block enters a grid barrier.
# Occupancy alone cannot guarantee residency for an ordinary dispatch.
@inline function p_sync()
    AMDGPU.Device.sync_grid()
    return
end
# All activation arrays have eight position slots. Val(P) changes the number of
# accumulators, without introducing a second implementation of any target layer.
@inline pv(a,p::Int32) = av(eltype(a),UInt64(pointer(a))+UInt64(4p)*UInt64(length(a)÷8),length(a))
@inline function p_copy!(y,x,n::Int32)
    for j in gid0():Int32(gridItemDim().x):n-Int32(1); @inbounds y[j+1]=x[j+1]; end
    p_sync(); return
end
@inline function p_norm!(y,x,w,n::Int32,active::Int32)
    for p in Int32(workgroupIdx().x)-Int32(1):Int32(gridGroupDim().x):active-Int32(1)
        k_norm!(pv(y,p),pv(x,p),w,n,1.0f-6)
    end
    p_sync(); return
end
@inline function p_embed!(x,emb,ids,off::Int32,n::Int32)
    for j in gid0():Int32(gridItemDim().x):n*Int32(2048)-Int32(1)
        p=j÷Int32(2048); c=j%Int32(2048)
        @inbounds x[j+1]=embvalue(emb,Int64(ids[off+p+1])*Int64(2048)+c)
    end
    p_sync(); return
end
# Keep the matrix loop as a device function. Inlining five weight formats at
# every projection expands the persistent kernel enough to dominate codegen.
@noinline function p_mul_t!(y,m,x,ids,mode::Int32,n::Int32,::Val{P},::Val{T}) where {P,T}
    ti=tid0(); lane=ti&Int32(31); bid=Int32(workgroupIdx().x)-Int32(1)
    ng=Int32(gridGroupDim().x); K=Int32(m.K); xs=Int32(length(x)÷8); ys=Int32(length(y)÷8)
    W=av(UInt8,m.ptr,Int64(typemax(Int32)))
    if mode==0
        for row in bid*Int32(8)+(ti>>Int32(5)):ng*Int32(8):m.rows-Int32(1)
            a0=0.0f0; a1=0.0f0; a2=0.0f0; a3=0.0f0
            a4=0.0f0; a5=0.0f0; a6=0.0f0; a7=0.0f0
            for k in lane:Int32(32):K-Int32(1)
                w=weight(W,row,k,K,Val(T))
                @inbounds begin
                    a0=fma(w,x[k+1],a0)
                    n>1 && (a1=fma(w,x[xs+k+1],a1))
                    n>2 && (a2=fma(w,x[2xs+k+1],a2))
                    n>3 && (a3=fma(w,x[3xs+k+1],a3))
                    n>4 && (a4=fma(w,x[4xs+k+1],a4))
                    n>5 && (a5=fma(w,x[5xs+k+1],a5))
                    n>6 && (a6=fma(w,x[6xs+k+1],a6))
                    n>7 && (a7=fma(w,x[7xs+k+1],a7))
                end
            end
            p_store!(y,a0,Int32(0),row,ys,n,lane); p_store!(y,a1,Int32(1),row,ys,n,lane)
            p_store!(y,a2,Int32(2),row,ys,n,lane); p_store!(y,a3,Int32(3),row,ys,n,lane)
            p_store!(y,a4,Int32(4),row,ys,n,lane); p_store!(y,a5,Int32(5),row,ys,n,lane)
            p_store!(y,a6,Int32(6),row,ys,n,lane); p_store!(y,a7,Int32(7),row,ys,n,lane)
        end
    else
        rpe=mode==1 ? Int32(512) : Int32(2048); R=Int32(8)*rpe
        for r in bid*Int32(8)+(ti>>Int32(5)):ng*Int32(8):n*R-Int32(1)
            p=r÷R; rr=r%R; slot=rr÷rpe
            row=(@inbounds ids[8p+slot+1])*rpe+rr%rpe
            xo=p*xs+(mode==2 ? slot*K : Int32(0)); a=0.0f0
            for k in lane:Int32(32):K-Int32(1)
                @inbounds a=fma(weight(W,row,k,K,Val(T)),x[xo+k+1],a)
            end
            a=sum32(a); lane==0 && (@inbounds y[p*ys+rr+1]=a)
        end
    end
    return
end
@inline function p_store!(y,a,p::Int32,row::Int32,ys::Int32,n::Int32,lane::Int32)
    if p<n
        v=sum32(a); lane==0 && (@inbounds y[p*ys+row+1]=v)
    end
    return
end
@inline function p_mul!(y,m,x,ids,n::Int32,P::Val,mode::Int32=Int32(0))
    if m.typ==142; p_mul_t!(y,m,x,ids,mode,n,P,Val(142))
    elseif m.typ==144; p_mul_t!(y,m,x,ids,mode,n,P,Val(144))
    elseif m.typ==8; p_mul_t!(y,m,x,ids,mode,n,P,Val(8))
    elseif m.typ==30; p_mul_t!(y,m,x,ids,mode,n,P,Val(30))
    else; p_mul_t!(y,m,x,ids,mode,n,P,Val(0))
    end
    p_sync(); return
end
@inline function p_route!(ids,w,r,n::Int32)
    if gid0()==0
        @inbounds for p in Int32(0):n-Int32(1)
            for s in Int32(0):Int32(7)
                best=-Inf32; ix=Int32(0)
                for e in Int32(0):Int32(255)
                    selected=false
                    for j in Int32(0):s-Int32(1); selected|=ids[8p+j+1]==e; end
                    if !selected && r[256p+e+1]>best; best=r[256p+e+1]; ix=e; end
                end
                ids[8p+s+1]=ix; w[8p+s+1]=best
            end
            den=0.0f0; mx=w[8p+1]
            for s in 1:8; w[8p+s]=exp(w[8p+s]-mx); den+=w[8p+s]; end
            for s in 1:8; w[8p+s]/=den; end
        end
    end
    p_sync(); return
end
@inline function p_argmax!(logits,part,ix,out,n::Int32,active::Int32,off::Int32=Int32(0))
    bid=Int32(workgroupIdx().x)-Int32(1); ti=tid0(); ng=Int32(gridGroupDim().x)
    sh=scratch(Float32,256); si=scratch(Int32,256,256)
    @inbounds for p in Int32(0):active-Int32(1)
        best=-Inf32; id=typemax(Int32)
        for j in gid0():Int32(gridItemDim().x):n-Int32(1)
            v=logits[p*n+j+1]
            if v>best || (v==best && j<id); best=v; id=j; end
        end
        sh[ti+1]=best; si[ti+1]=id; sync_workgroup()
        for s in (128,64,32,16,8,4,2,1)
            if ti<s
                v=sh[ti+s+1]; j=si[ti+s+1]
                if v>sh[ti+1] || (v==sh[ti+1] && j<si[ti+1]); sh[ti+1]=v; si[ti+1]=j; end
            end
            sync_workgroup()
        end
        if ti==0; part[p*ng+bid+1]=sh[1]; ix[p*ng+bid+1]=si[1]; end
    end
    p_sync()
    if gid0()==0
        @inbounds for p in Int32(0):active-Int32(1)
            best=part[p*ng+1]; id=ix[p*ng+1]
            for j in Int32(2):ng
                v=part[p*ng+j]; i=ix[p*ng+j]
                if v>best || (v==best && i<id); best=v; id=i; end
            end
            out[off+p+1]=id
        end
    end
    p_sync(); return
end
@inline replay(B,off::Int32,n::Int32)=fv(B.cs+UInt64(4)*UInt64(off),n)
@inline function p_restore!(blocks,k::Int32,b,pos::Int32)
    @inbounds for l in Int32(1):Int32(length(blocks))
        B=blockref(blocks,l)
        if B.linear
            p_copy!(fv(B.state,524288),fv(B.ss,524288),Int32(524288))
            p_copy!(fv(B.conv,32768),replay(B,Int32(0),Int32(32768)),Int32(32768))
            for p in Int32(0):k-Int32(1)
                k_conv!(b.u,pv(replay(B,Int32(32768),Int32(65536)),p),fv(B.conv,32768),fv(B.vec[5],32768),pos+p,Int32(8192))
                p_sync()
                for task in Int32(workgroupIdx().x)-Int32(1):Int32(gridGroupDim().x):Int32(511)
                    k_delta!(b.rawdn,fv(B.state,524288),pv(replay(B,Int32(163840),Int32(16384)),p),
                             pv(replay(B,Int32(180224),Int32(16384)),p),pv(replay(B,Int32(98304),Int32(65536)),p),
                             pv(replay(B,Int32(196608),Int32(256)),p),pv(replay(B,Int32(196864),Int32(256)),p),
                             fv(B.vec[4]),fv(B.vec[3]),Int32(16),task)
                end
                p_sync()
            end
        end
    end
    return
end
@inline function p_blocks!(blocks,normout,b,expertids,pos::Int32,n::Int32,P::Val,ctx::Int32,
                          snapshot::Bool=false,capture::Bool=false,ropeoff::Int32=Int32(0))
    bid=Int32(workgroupIdx().x)-Int32(1); ng=Int32(gridGroupDim().x)
    @inbounds for l in Int32(1):Int32(length(blocks))
        B=blockref(blocks,l); M=B.mat; V=B.vec
        p_norm!(b.xn,b.x,fv(V[1]),Int32(2048),n)
        if B.linear
            p_mul!(b.qkv,M[1],b.xn,expertids,n,P); p_mul!(b.z,M[2],b.xn,expertids,n,P)
            p_mul!(b.alpha,M[3],b.xn,expertids,n,P); p_mul!(b.beta,M[4],b.xn,expertids,n,P)
            if snapshot
                p_copy!(fv(B.ss,524288),fv(B.state,524288),Int32(524288))
                p_copy!(replay(B,Int32(0),Int32(32768)),fv(B.conv,32768),Int32(32768))
                p_copy!(replay(B,Int32(32768),Int32(65536)),b.qkv,n*Int32(8192))
            end
            for p in Int32(0):n-Int32(1)
                k_conv!(pv(b.u,p),pv(b.qkv,p),fv(B.conv,32768),fv(V[5],32768),pos+p,Int32(8192))
                p_sync()
            end
            for task in bid:ng:n*Int32(16)-Int32(1)
                p=task÷Int32(16); k_qknorm!(pv(b.qdn,p),pv(b.kdn,p),pv(b.u,p),Int32(16),1.0f-6,task%Int32(16))
            end
            p_sync()
            if snapshot
                p_copy!(replay(B,Int32(98304),Int32(65536)),b.u,n*Int32(8192))
                p_copy!(replay(B,Int32(163840),Int32(16384)),b.qdn,n*Int32(2048))
                p_copy!(replay(B,Int32(180224),Int32(16384)),b.kdn,n*Int32(2048))
                p_copy!(replay(B,Int32(196608),Int32(256)),b.alpha,n*Int32(32))
                p_copy!(replay(B,Int32(196864),Int32(256)),b.beta,n*Int32(32))
            end
            for p in Int32(0):n-Int32(1)
                for task in bid:ng:Int32(511)
                    k_delta!(pv(b.rawdn,p),fv(B.state,524288),pv(b.qdn,p),pv(b.kdn,p),pv(b.u,p),pv(b.alpha,p),pv(b.beta,p),fv(V[4]),fv(V[3]),Int32(16),task)
                end
                p_sync()
            end
            for task in bid:ng:n*Int32(32)-Int32(1)
                p=task÷Int32(32); k_gatednorm!(pv(b.on,p),pv(b.rawdn,p),pv(b.z,p),fv(V[6]),1.0f-6,task%Int32(32))
            end
            p_sync(); p_mul!(b.y,M[5],b.on,expertids,n,P)
        else
            p_mul!(b.qg,M[6],b.xn,expertids,n,P); p_mul!(b.k,M[7],b.xn,expertids,n,P); p_mul!(b.v,M[8],b.xn,expertids,n,P)
            for task in bid:ng:n*Int32(18)-Int32(1)
                p=task÷Int32(18)
                k_attnprep!(pv(b.q,p),fv(B.kc,512ctx),fv(B.vc,512ctx),pv(b.qg,p),pv(b.k,p),pv(b.v,p),fv(V[7]),fv(V[8]),pos+p,Int32(16),Int32(2),1.0f7,1.0f-6,task%Int32(18),pos+p+ropeoff)
            end
            p_sync()
            for p in Int32(0):n-Int32(1)
                nch=cld(pos+p+Int32(1),Int32(8))
                for task in bid:ng:Int32(16)*nch-Int32(1)
                    k_attnscore!(pv(b.scores,p),pv(b.q,p),fv(B.kc,512ctx),pos+p,Int32(16),Int32(2),ctx,task%Int32(16),task÷Int32(16))
                end
            end
            p_sync()
            for task in bid:ng:n*Int32(16)-Int32(1)
                p=task÷Int32(16); k_softmax!(pv(b.scores,p),pos+p,ctx,task%Int32(16))
            end
            p_sync()
            for task in bid:ng:n*Int32(16)-Int32(1)
                p=task÷Int32(16); k_attnout!(pv(b.on,p),pv(b.scores,p),fv(B.vc,512ctx),pv(b.qg,p),pos+p,Int32(16),Int32(2),ctx,task%Int32(16))
            end
            p_sync(); p_mul!(b.y,M[9],b.on,expertids,n,P)
        end
        k_add!(b.x,b.y,n*Int32(2048)); p_sync()
        p_norm!(b.xn,b.x,fv(V[2]),Int32(2048),n)
        p_mul!(b.route,M[10],b.xn,expertids,n,P); p_mul!(b.sg,M[11],b.xn,expertids,n,P)
        p_mul!(b.shg,M[12],b.xn,expertids,n,P); p_mul!(b.shu,M[13],b.xn,expertids,n,P)
        k_swiglu!(b.shh,b.shg,b.shu,n*Int32(512)); p_sync()
        p_mul!(b.shout,M[14],b.shh,expertids,n,P); p_route!(expertids,b.weights,b.route,n)
        p_mul!(b.eg,M[15],b.xn,expertids,n,P,Int32(1)); p_mul!(b.eu,M[16],b.xn,expertids,n,P,Int32(1))
        k_swiglu!(b.eh,b.eg,b.eu,n*Int32(4096)); p_sync()
        p_mul!(b.ed,M[17],b.eh,expertids,n,P,Int32(2))
        for p in Int32(0):n-Int32(1)
            k_moemix!(pv(b.x,p),pv(b.ed,p),pv(b.weights,p),pv(b.shout,p),pv(b.sg,p),Int32(2048),Int32(8))
        end
        p_sync()
        tap=l==2 ? Int32(0) : l==7 ? Int32(1) : l==12 ? Int32(2) : l==17 ? Int32(3) : l==23 ? Int32(4) : l==28 ? Int32(5) : l==33 ? Int32(6) : l==38 ? Int32(7) : Int32(-1)
        if capture && tap>=0
            for j in gid0():Int32(gridItemDim().x):n*Int32(2048)-Int32(1)
                p=j÷Int32(2048); c=j%Int32(2048); b.feat[p*Int32(16384)+tap*Int32(2048)+c+1]=b.x[j+1]
            end
            p_sync()
        end
    end
    p_norm!(b.xn,b.x,normout,Int32(2048),n); return
end

# DFlash2 is the matching six-layer draft, including its dynamic convolutions,
# noncausal eight-token attention, and low-rank predecessor/successor selector.
struct DPBlock
    mat::NTuple{9,PMat}
    vec::NTuple{6,UInt64}
    kc::UInt64
    vc::UInt64
end
@inline function p_drope!(x,heads::Int32,pos::Int32,n::Int32)
    for i in gid0():Int32(gridItemDim().x):n*heads*Int32(64)-Int32(1)
        j=i&Int32(63); h=(i÷Int32(64))%heads; p=i÷(heads*Int32(64)); o=(p*heads+h)*Int32(128)
        sn,cs=sincos(Float32(pos+p)*1.0f7^(-Float32(j)/64.0f0))
        @inbounds a=x[o+j+1]; v=x[o+j+65]; x[o+j+1]=fma(-v,sn,a*cs); x[o+j+65]=fma(a,sn,v*cs)
    end
    p_sync(); return
end
@inline function p_dhnorm!(x,w,heads::Int32,n::Int32)
    for t in Int32(workgroupIdx().x)-Int32(1):Int32(gridGroupDim().x):heads*n-Int32(1)
        a=av(Float32,UInt64(pointer(x))+UInt64(512t),128); k_norm!(a,a,w,Int32(128),1.0f-6)
    end
    p_sync(); return
end
@inline function p_dconv!(y,x,coef,base,side::Int32,n::Int32)
    w=fv(base,8192)
    for i in gid0():Int32(gridItemDim().x):n*Int32(2048)-Int32(1)
        p=i÷Int32(2048); c=i%Int32(2048); o=p*Int32(512)+side*Int32(256)+c÷Int32(16)
        @inbounds a=w[side*Int32(4096)+c+1]+coef[o+1]; v=w[side*Int32(4096)+Int32(2048)+c+1]+coef[o+129]
        @inbounds y[i+1]=p>0 ? fma(a,x[i+1],v*x[i-2047]) : a*x[i+1]
    end
    p_sync(); return
end
@inline function p_dattn!(out,q,ks,vs,kp::UInt64,vp::UInt64,context::Int32,n::Int32,task::Int32)
    p=task÷Int32(32); h=task%Int32(32); kh=h÷Int32(4)
    ti=tid0(); lane=ti&Int32(31); warp=ti>>Int32(5)
    kc=av(Float16,kp,2048*1024); vc=av(Float16,vp,2048*1024)
    qv=ntuple(j->(@inbounds q[p*Int32(4096)+h*Int32(128)+lane+32*(j-1)+1]),Val(4))
    lo=max(context+p+Int32(1)-Int32(2048),Int32(0)); mx=-Inf32; den=0.0f0; acc=ntuple(_->0.0f0,Val(4))
    @inbounds for pos in lo+warp:Int32(8):context+n-Int32(1)
        o=((pos&Int32(2047))*Int32(8)+kh)*Int32(128)+lane
        no=((pos-context)*Int32(8)+kh)*Int32(128)+lane
        kk=ntuple(j->pos<context ? Float32(kc[o+32*(j-1)+1]) : Float32(Float16(ks[no+32*(j-1)+1])),Val(4))
        vv=ntuple(j->pos<context ? Float32(vc[o+32*(j-1)+1]) : Float32(Float16(vs[no+32*(j-1)+1])),Val(4))
        v=0.0f0
        for j in 1:4; v=fma(qv[j],kk[j],v); end
        v=AMDGPU.Device.shfl(sum32(v),Int32(0),UInt32(32))*0.08838834764831845f0
        nm=max(mx,v); os=exp(mx-nm); ns=exp(v-nm)
        den=fma(den,os,ns); mx=nm
        acc=let previous=acc; ntuple(j->fma(previous[j],os,vv[j]*ns),Val(4)); end
    end
    sh=scratch(Float32,1040)
    @inbounds begin
        lane==0 && (sh[warp*130+1]=mx; sh[warp*130+2]=den)
        for j in 1:4; sh[warp*130+3+lane+32*(j-1)]=acc[j]; end
        sync_workgroup()
        if warp==0
            m=-Inf32
            for w in Int32(0):Int32(7); m=max(m,sh[w*130+1]); end
            d=0.0f0; a=ntuple(_->0.0f0,Val(4))
            for w in Int32(0):Int32(7)
                f=sh[w*130+1]==-Inf32 ? 0.0f0 : exp(sh[w*130+1]-m)
                d=fma(sh[w*130+2],f,d)
                a=let previous=a; ntuple(j->fma(sh[w*130+3+lane+32*(j-1)],f,previous[j]),Val(4)); end
            end
            for j in 1:4; out[p*4096+h*128+lane+32*(j-1)+1]=a[j]/d; end
        end
        sync_workgroup()
    end
    return
end
@inline function p_dappend!(s,b,pos::Int32,n::Int32,ei)
    d=s.db
    p_mul!(d.ctxh,s.fc,b.feat,ei,n,Val(8)); p_norm!(d.ctxh,d.ctxh,fv(s.dnorm[1]),Int32(2048),n)
    @inbounds for l in Int32(1):Int32(6)
        B=blockref(s.dblocks,l); p_mul!(d.k,B.mat[3],d.ctxh,ei,n,Val(8)); p_mul!(d.v,B.mat[4],d.ctxh,ei,n,Val(8))
        p_dhnorm!(d.k,fv(B.vec[4]),Int32(8),n); p_drope!(d.k,Int32(8),pos,n)
        kc=av(Float16,B.kc,2048*1024); vc=av(Float16,B.vc,2048*1024)
        for i in gid0():Int32(gridItemDim().x):n*Int32(1024)-Int32(1)
            p=i÷Int32(1024); c=i%Int32(1024); dest=((pos+p)&Int32(2047))*Int32(1024)+c+1
            kc[dest]=Float16(d.k[i+1]); vc[dest]=Float16(d.v[i+1])
        end
        p_sync()
    end
    return
end
@inline function p_dselect!(s,part,ix,ei)
    d=s.db; bid=Int32(workgroupIdx().x)-Int32(1); ng=Int32(gridGroupDim().x); ti=tid0(); vocab=Int32(length(d.logits)÷8)
    sh=scratch(Float32,256); si=scratch(Int32,256,256)
    @inbounds for p in Int32(1):Int32(7)
        prev=Inf32; previ=Int32(-1)
        for rank in Int32(0):Int32(15)
            best=-Inf32; id=typemax(Int32)
            for j in gid0():Int32(gridItemDim().x):vocab-Int32(1)
                v=d.logits[p*vocab+j+1]
                if (v<prev || (v==prev && j>previ)) && (v>best || (v==best && j<id)); best=v; id=j; end
            end
            sh[ti+1]=best; si[ti+1]=id; sync_workgroup()
            for step in (128,64,32,16,8,4,2,1)
                if ti<step
                    v=sh[ti+step+1]; j=si[ti+step+1]
                    if v>sh[ti+1] || (v==sh[ti+1] && j<si[ti+1]); sh[ti+1]=v; si[ti+1]=j; end
                end
                sync_workgroup()
            end
            if ti==0; s.topv[(p*ng+bid)*16+rank+1]=sh[1]; s.topi[(p*ng+bid)*16+rank+1]=si[1]; end
            prev=sh[1]; previ=si[1]; sync_workgroup()
        end
    end
    p_sync()
    if gid0()==0
        wp=av(UInt8,s.pred.ptr,typemax(Int32)); ws=av(UInt8,s.succ.ptr,typemax(Int32))
        @inbounds for p in Int32(1):Int32(7)
            previous=s.proposal[p]; threshold=Inf32; thresholdid=Int32(-1); best=-Inf32; chosen=Int32(0)
            for rank in Int32(0):Int32(15)
                v=-Inf32; id=typemax(Int32)
                for j in Int32(0):ng*Int32(16)-Int32(1)
                    a=s.topv[p*ng*16+j+1]; k=s.topi[p*ng*16+j+1]
                    if (a<threshold || (a==threshold && k>thresholdid)) && (a>v || (a==v && k<id)); v=a; id=k; end
                end
                threshold=v; thresholdid=id; score=v
                for r in Int32(0):Int32(255)
                    score=fma(weight(wp,previous,r,Int32(256),Val(8))*d.sel[p*256+r+1],weight(ws,id,r,Int32(256),Val(8)),score)
                end
                if score>best || (score==best && id<chosen); best=score; chosen=id; end
            end
            s.proposal[p+1]=chosen
        end
    end
    p_sync(); return
end
@inline function p_dpropose!(s,head,emb,pos::Int32,ei,part,ix)
    d=s.db; bid=Int32(workgroupIdx().x)-Int32(1); ng=Int32(gridGroupDim().x)
    if gid0()==0; @inbounds for p in 2:8; s.proposal[p]=s.mask; end; end
    p_sync(); p_embed!(d.x,emb,s.proposal,Int32(0),Int32(8))
    @inbounds for l in Int32(1):Int32(6)
        B=blockref(s.dblocks,l); M=B.mat; V=B.vec
        p_norm!(d.xn,d.x,fv(V[1]),Int32(2048),Int32(8)); p_mul!(d.coeff,M[1],d.xn,ei,Int32(8),Val(8))
        p_dconv!(d.inp,d.xn,d.coeff,V[2],Int32(0),Int32(8))
        p_mul!(d.q,M[2],d.inp,ei,Int32(8),Val(8)); p_mul!(d.k,M[3],d.inp,ei,Int32(8),Val(8)); p_mul!(d.v,M[4],d.inp,ei,Int32(8),Val(8))
        p_dhnorm!(d.q,fv(V[3]),Int32(32),Int32(8)); p_dhnorm!(d.k,fv(V[4]),Int32(8),Int32(8))
        p_drope!(d.q,Int32(32),pos,Int32(8)); p_drope!(d.k,Int32(8),pos,Int32(8))
        for task in bid:ng:Int32(255); p_dattn!(d.on,d.q,d.k,d.v,B.kc,B.vc,pos,Int32(8),task); end
        p_sync(); p_mul!(d.y,M[5],d.on,ei,Int32(8),Val(8))
        p_dconv!(d.tmp,d.y,d.coeff,V[2],Int32(1),Int32(8)); k_add!(d.x,d.tmp,Int32(16384)); p_sync()
        p_norm!(d.xn,d.x,fv(V[5]),Int32(2048),Int32(8)); p_mul!(d.coeff,M[6],d.xn,ei,Int32(8),Val(8))
        p_dconv!(d.inp,d.xn,d.coeff,V[6],Int32(0),Int32(8))
        p_mul!(d.shg,M[7],d.inp,ei,Int32(8),Val(8)); p_mul!(d.shu,M[8],d.inp,ei,Int32(8),Val(8))
        k_swiglu!(d.shh,d.shg,d.shu,Int32(49152)); p_sync(); p_mul!(d.y,M[9],d.shh,ei,Int32(8),Val(8))
        p_dconv!(d.tmp,d.y,d.coeff,V[6],Int32(1),Int32(8)); k_add!(d.x,d.tmp,Int32(16384)); p_sync()
    end
    p_norm!(d.xn,d.x,fv(s.dnorm[2]),Int32(2048),Int32(8)); p_mul!(d.sel,s.selector,d.xn,ei,Int32(8),Val(8))
    p_mul!(d.logits,head,d.xn,ei,Int32(8),Val(8)); p_dselect!(s,part,ix,ei); return
end

@inline function p_mprepare!(s,emb,id::Int32,prior,ei)
    m=s.mb
    for c in gid0():Int32(gridItemDim().x):Int32(2047); @inbounds m.x[c+1]=embvalue(emb,Int64(id)*2048+c); end
    p_sync()
    if workgroupIdx().x==1
        k_norm!(m.concat,m.x,fv(s.mnorm[1]),Int32(2048),1.0f-6)
        k_norm!(av(Float32,UInt64(pointer(m.concat))+UInt64(8192),2048),prior,fv(s.mnorm[2]),Int32(2048),1.0f-6)
    end
    p_sync(); p_mul!(m.x,s.eh,m.concat,ei,Int32(1),Val(8)); return
end
@inline function p_mcache!(s,emb,id::Int32,prior,t::Int32,ctx::Int32,ei)
    p_mprepare!(s,emb,id,prior,ei); m=s.mb; B=blockref(s.mblocks,1)
    p_norm!(m.xn,m.x,fv(B.vec[1]),Int32(2048),Int32(1))
    p_mul!(m.k,B.mat[7],m.xn,ei,Int32(1),Val(8)); p_mul!(m.v,B.mat[8],m.xn,ei,Int32(1),Val(8))
    for h in Int32(workgroupIdx().x)-Int32(1):Int32(gridGroupDim().x):Int32(1)
        k_attnprep!(m.q,fv(B.kc,512ctx),fv(B.vc,512ctx),m.qg,m.k,m.v,fv(B.vec[7]),fv(B.vec[8]),t-Int32(1),Int32(16),Int32(2),1.0f7,1.0f-6,h+Int32(16),t)
    end
    p_sync(); return
end
@inline function p_mpropose!(s,head,emb,pos::Int32,ctx::Int32,ei,part,ix)
    p_mprepare!(s,emb,(@inbounds s.proposal[1]),s.last,ei)
    p_blocks!(s.mblocks,fv(s.mnorm[3]),s.mb,ei,pos-Int32(1),Int32(1),Val(8),ctx,false,false,Int32(1))
    p_mul!(s.mb.logits,head,s.mb.xn,ei,Int32(1),Val(8))
    p_argmax!(s.mb.logits,part,ix,s.proposal,head.rows,Int32(1),Int32(1)); return
end
@inline function p_append!(s,b,emb,input,off::Int32,pos::Int32,n::Int32,ctx::Int32,ei,::Val{MODE},prefill::Bool) where MODE
    if MODE==2
        p_dappend!(s,b,pos,n,ei)
    elseif MODE==1
        for p in Int32(0):n-Int32(1)
            if pos+p>0 && (prefill || p>0)
                prior=p==0 ? s.last : pv(b.xn,p-Int32(1))
                p_mcache!(s,emb,(@inbounds input[off+p+1]),prior,pos+p,ctx,ei)
            end
        end
    end
    p_copy!(s.last,pv(b.xn,n-Int32(1)),Int32(2048)); return
end

function k_request!(blocks,head,normout,embedding,b,s,ids,output,control,ticks,part,ix,expertids,
                    np::Int32,nt::Int32,ctx::Int32,eos::Int32,imend::Int32,::Val{MODE}) where MODE
    if gid0()==0; @inbounds ticks[1]=clockgpu(); control[1]=Int32(0); control[2]=Int32(0); end
    p_sync(); pos=Int32(0)
    width=MODE==2 ? Int32(8) : MODE==1 ? Int32(2) : Int32(1)
    while pos<np || (@inbounds control[2]<nt && control[1]==0)
        prefill=pos<np
        n=prefill ? min(Int32(8),np-pos) : min(width,nt-(@inbounds control[2]))
        if prefill
            p_embed!(b.x,embedding,ids,pos,n)
        else
            if gid0()==0; @inbounds s.proposal[1]=control[3]; end
            p_sync()
            if MODE==2 && n>1; p_dpropose!(s,head,embedding,pos,expertids,part,ix)
            elseif MODE==1 && n>1; p_mpropose!(s,head,embedding,pos,ctx,expertids,part,ix)
            end
            p_embed!(b.x,embedding,s.proposal,Int32(0),n)
        end
        p_blocks!(blocks,normout,b,expertids,pos,n,Val(8),ctx,!prefill && MODE!=0 && n>1,MODE==2)
        if prefill
            p_append!(s,b,embedding,ids,pos,pos,n,ctx,expertids,Val(MODE),true)
            pos+=n
            pos<np && continue
        end
        headn=prefill ? Int32(1) : n
        p_mul!(b.logits,head,pv(b.xn,prefill ? n-Int32(1) : Int32(0)),expertids,headn,Val(8))
        p_argmax!(b.logits,part,ix,s.prediction,head.rows,headn)
        if prefill
            if gid0()==0
                @inbounds id=s.prediction[1]; output[1]=id; control[2]=Int32(1); control[3]=id
                control[1]=(id==eos || id==imend) ? Int32(1) : Int32(0); ticks[2]=clockgpu()
            end
            p_sync()
        else
            if gid0()==0
                @inbounds begin
                    k=Int32(1)
                    while k<n && s.prediction[k]==s.proposal[k+1]; k+=Int32(1); end
                    control[4]=k
                    for p in Int32(0):k-Int32(1)
                        id=s.prediction[p+1]; output[control[2]+1]=id; control[2]+=Int32(1); control[3]=id
                        if id==eos || id==imend; control[1]=Int32(1); break; end
                    end
                end
            end
            p_sync(); k=@inbounds control[4]
            MODE!=0 && k<n && p_restore!(blocks,k,b,pos)
            p_append!(s,b,embedding,s.proposal,Int32(0),pos,k,ctx,expertids,Val(MODE),false)
            pos+=k
        end
    end
    if gid0()==0; @inbounds ticks[3]=clockgpu(); end
    return
end

mutable struct Engine
    g::GModel
    tk::Tok
    cfg::Config
    keep::Vector{Any}
    states::Vector{Any}
    blocks::AbstractVector{PBlock}
    head::PMat
    output_norm::AbstractVector{Float32}
    embedding::AbstractVector{UInt8}
    b::NamedTuple
    spec::NamedTuple
    ids::AbstractVector{Int32}
    output::AbstractVector{Int32}
    control::AbstractVector{Int32}
    ticks::AbstractVector{UInt64}
    part::AbstractVector{Float32}
    ix::AbstractVector{Int32}
    expertids::AbstractVector{Int32}
    hostio::NamedTuple
    descriptors::NTuple{3,AbstractVector{UInt64}}
    ctx::Int
    groups::Int
    mode::Int
    kernel::Any
end
# Compilation only needs the types and lengths of the arrays. They stay on the host
# then, so that no other kernel is compiled before the request, for whatever GPU
# this machine has.
zeroed(T,n,host)=host ? zeros(T,n) : AMDGPU.zeros(T,n)
placed(a,host)=host ? a : ROCArray(a)
function phase(s)
    p=get(ENV,"QWEN36_PHASES",""); isempty(p) || open(io->println(io,time_ns()," ",s),p,"a")
end
function memorystats(label)
    path=get(ENV,"QWEN36_MEMORY",""); isempty(path) && return
    pool=AMDGPU.HIP.memory_pool(AMDGPU.device())
    open(path,"a") do io
      println(io,label," pool_used ",AMDGPU.HIP.used_memory(pool)," pool_reserved ",AMDGPU.HIP.reserved_memory(pool))
    for card in readdir("/sys/class/drm";join=true)
        p=joinpath(card,"device","mem_info_vram_total"); isfile(p) || continue
        for kind in ("vram_total","vram_used","gtt_used")
            println(io,kind," ",strip(read(joinpath(card,"device","mem_info_"*kind),String)))
        end
    end
    end
end
function buffers(vocab,ctx,host;draft=false)
    sizes=(:x=>2048,:xn=>2048,:y=>2048,:qkv=>8192,:u=>8192,:z=>4096,:alpha=>32,:beta=>32,:qdn=>2048,:kdn=>2048,
           :rawdn=>4096,:on=>4096,:qg=>8192,:q=>4096,:k=>(draft ? 1024 : 512),:v=>(draft ? 1024 : 512),:scores=>16ctx,:route=>256,:sg=>1,
           :shg=>(draft ? 6144 : 512),:shu=>(draft ? 6144 : 512),:shh=>(draft ? 6144 : 512),:shout=>2048,
           :eg=>4096,:eu=>4096,:eh=>4096,:ed=>16384,:weights=>8,:logits=>vocab,
           :concat=>4096,:feat=>16384,:ctxh=>2048,:inp=>2048,:coeff=>512,:tmp=>2048,:sel=>256)
    NamedTuple{Tuple(first.(sizes))}(Tuple(zeroed(Float32,8last(s),host) for s in sizes))
end
const DRAFT_FILE="Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf"
const DRAFT_URL="https://huggingface.co/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/resolve/1e26e3499d865b9d2fc55e019d65b3f0e8ab6846/$DRAFT_FILE"
const MTP_URL="https://huggingface.co/tomngdev/MTP-Qwen3.6-35B-A3B-GGUF/resolve/180800540ccfee763ff15f4150dfa446237d203b/mtp-Q8_0.gguf"
function Engine(g,ctx;compileonly=false,mode=0,draftpath=joinpath(dirname(DEFAULT_MODEL),"draft",mode==2 ? DRAFT_FILE : "mtp-Q8_0.gguf"))
    compileonly && crosscompile() || AMDGPU.functional() || error("AMDGPU is not functional")
    zs(T,n)=zeroed(T,n,compileonly); z(n)=zs(Float32,n); up(a)=placed(a,compileonly)
    c=Config(g); tk=Tok(g); keep=Any[]; states=Any[]; target=g
    retain(v)=(push!(keep,v);v)
    function mat(g,n)
        t=g.tensors[n]
        typ=t.typ==42 ? 142 : g!==target && draft_quantized(n,t) ? 144 : t.typ
        m=compileonly ? DMat(zs(UInt8,1),typ,t.dims[1],prod(t.dims[2:end])) : DMat(g,n;draft=g!==target)
        m.typ in (0,8,30,142,144) || error("$n: unexpected matrix type $(m.typ)")
        retain(m); PMat(m)
    end
    vec(g,n)=UInt(pointer(retain(compileonly ? z(1) : up(tensor_f32(g,n)))))
    function state(n;half=false)
        a=retain(zs(half ? Float16 : Float32,compileonly ? 1 : n)); push!(states,a); UInt(pointer(a))
    end
    function block(g,l;snap=0)
        p="blk.$l."; linear=haskey(g.tensors,p*"ssm_a")
        ms=ntuple(i->haskey(g.tensors,p*MNAMES[i]) ? mat(g,p*MNAMES[i]) : PMat(0,0,0,0),17)
        vs=ntuple(i->haskey(g.tensors,p*VNAMES[i]) ? vec(g,p*VNAMES[i]) : UInt64(0),8)
        st=state(linear ? 524288 : 0); cv=state(linear ? 32768 : 0)
        kc=state(linear ? 0 : 512ctx); vc=state(linear ? 0 : 512ctx)
        ss=UInt(pointer(retain(z(compileonly ? 1 : linear && snap>0 ? 524288 : 0))))
        cs=UInt(pointer(retain(z(compileonly ? 1 : linear && snap>0 ? 197120 : 0))))
        phase("loaded block $l")
        PBlock(ms,vs,st,cv,kc,vc,ss,cs,linear)
    end
    bs=[block(g,l;snap=mode==2 ? 8 : mode==1 ? 2 : 0) for l in 0:39]
    head=mat(g,"output.weight"); norm=retain(up(tensor_f32(g,"output_norm.weight")))
    emb=if compileonly
        retain(zs(UInt8,1))
    else
        packed=Mmap.mmap(packedembedding(g)); a=retain(ROCArray{UInt8}(undef,length(packed)))
        GC.@preserve packed upload!(a,pointer(packed),length(packed))
        releasepages(packed,0,length(packed)); a
    end
    vocab=length(tk.text)
    groups=compileonly && crosscompile() ? 27 : Int(AMDGPU.HIP.properties(AMDGPU.device()).multiProcessorCount)
    b=buffers(vocab,ctx,compileonly); dummy=PMat(0,0,0,0); eh=dummy; fc=dummy; selector=dummy; pred=dummy; succ=dummy
    mn=(UInt64(0),UInt64(0),UInt64(0)); dn=(UInt64(0),UInt64(0)); mbs=PBlock[]; dbs=DPBlock[]
    mb=mode==1 ? buffers(vocab,ctx,compileonly) : b; db=mode==2 ? buffers(vocab,ctx,compileonly;draft=true) : b
    mask=Int32(248077)
    if mode!=0
        isfile(draftpath) || error("missing draft $draftpath; use --download --spec $(mode==2 ? "dflash2" : "mtp")")
        dg=gguf(draftpath)
        if mode==1
            push!(mbs,block(dg,40)); eh=mat(dg,"blk.40.nextn.eh_proj.weight")
            mn=ntuple(i->vec(dg,"blk.40.nextn."*("enorm.weight","hnorm.weight","shared_head_norm.weight")[i]),3)
        else
            get(dg.kv,"general.architecture","")=="dflash" || error("expected DFlash2 draft")
            Int(dg.kv["dflash.block_size"])==8 || error("expected eight-position draft")
            fc=mat(dg,"fc.weight"); selector=mat(dg,"selector_hidden.weight")
            pred=mat(dg,"selector_predecessor.weight"); succ=mat(dg,"selector_successor.weight")
            dn=(vec(dg,"enc.output_norm.weight"),vec(dg,"output_norm.weight"))
            mask=Int32(dg.kv["tokenizer.ggml.mask_token_id"])
            names=("attn_conv_proj.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight",
                   "ffn_conv_proj.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight")
            vn=("attn_norm.weight","attn_conv_base","attn_q_norm.weight","attn_k_norm.weight","ffn_norm.weight","ffn_conv_base")
            for l in 0:5
                p="blk.$l."; ms=ntuple(i->mat(dg,p*names[i]),9); vs=ntuple(i->vec(dg,p*vn[i]),6)
                push!(dbs,DPBlock(ms,vs,state(2048*1024;half=true),state(2048*1024;half=true)))
            end
        end
    end
    spec=(mb=mb,db=db,mblocks=retain(up(mbs)),dblocks=retain(up(dbs)),eh=eh,fc=fc,selector=selector,pred=pred,succ=succ,
          mnorm=mn,dnorm=dn,last=z(2048),proposal=zs(Int32,8),prediction=zs(Int32,8),mask=mask,
          topv=z(8groups*16),topi=zs(Int32,8groups*16))
    phase("loaded engine")
    free_upload!()
    hostio=(ids=zeros(Int32,ctx),output=zeros(Int32,ctx),control=zeros(Int32,4),ticks=zeros(UInt64,3))
    mapped(a)=compileonly ? a : GC.@preserve a unsafe_wrap(ROCArray,pointer(a),(length(a),))
    descriptor(a)=retain(up(UInt64[UInt64(pointer(v)) for v in values(a)]))
    descriptors=(descriptor(b),descriptor(mb),descriptor(db))
    Engine(g,tk,c,keep,states,up(bs),head,norm,emb,b,spec,
           mapped(hostio.ids),mapped(hostio.output),mapped(hostio.control),mapped(hostio.ticks),
           z(8groups),zs(Int32,8groups),zs(Int32,64),hostio,descriptors,ctx,groups,mode,nothing)
end
function reset!(E)
    for a in E.states; fill!(a,zero(eltype(a))); end
    fill!(E.spec.last,0.0f0); AMDGPU.synchronize(;blocking=true); E
end
crosscompile()=get(ENV,"QWEN36_COMPILE_GFX1101","")=="1"
# ROCm's grid barrier takes two forms. Up to gfx10 it is a hardware barrier that HIP
# initializes before a cooperative launch. From gfx11 on it is a counter in memory,
# which HIP passes as the hidden argument below, and HIP leaves the hardware barrier
# alone. An object linked with another GPU's device libraries has the wrong form: its
# grid barrier waits on hardware nobody initialized, so it must not be launched.
# https://github.com/ROCm/llvm-project/blob/rocm-7.2.0/amd/device-libs/ockl/src/cg.cl
function checked_barrier(obj,arch)
    generation=parse(Int,match(r"^gfx([0-9]+)[0-9a-f]{2}",arch)[1])
    generation<11 || findfirst(codeunits("hidden_multigrid_sync_arg"),obj)!==nothing ||
        error("the kernel for $arch lacks the grid barrier of its GPU and must not be launched")
    obj
end
function request_args(E,np,nt)
    sb=merge(map(rocdesc,E.spec),(mb=activations(E.spec.mb,E.descriptors[2]),db=activations(E.spec.db,E.descriptors[3])))
    emb=PBuf{UInt8,typemax(Int32)}(UInt64(pointer(E.embedding)))
    (pbuf(E.blocks),E.head,pbuf(E.output_norm),emb,activations(E.b,E.descriptors[1]),sb,
     pbuf(E.ids),pbuf(E.output),pbuf(E.control),pbuf(E.ticks),pbuf(E.part),pbuf(E.ix),pbuf(E.expertids),
     Int32(np),Int32(nt),Int32(E.ctx),E.tk.eos,get(E.tk.ids,"<|im_end|>",E.tk.eos),Val(E.mode))
end
function request_kernel(E,np,nt;compile=false)
    args=request_args(E,np,nt)
    if E.kernel===nothing
        # O1 avoids LLVM's quadratic IRCE pass over the persistent request loop.
        # This is a per-kernel configuration; AMDGPU's global compiler is unchanged.
        tt=AMDGPU.Runtime.argument_types(map(AMDGPU.rocconvert,args)); cross=crosscompile()
        cross && !compile && error("cross compilation cannot launch a request")
        cfg=if cross
            target=AMDGPU.GPUCompiler.GCNCompilerTarget(;dev_isa="gfx1101",features="+wavefrontsize32,-wavefrontsize64",maxthreads=256)
            params=AMDGPU.Compiler.HIPCompilerParams(false,true,true,0) # what compiler_config gives a wave32 GPU
            AMDGPU.GPUCompiler.CompilerConfig(target,params;always_inline=true,opt_level=1)
        else
            AMDGPU.GPUCompiler.CompilerConfig(AMDGPU.compiler_config(AMDGPU.device();maxthreads=256);opt_level=1)
        end
        source=AMDGPU.methodinstance(typeof(k_request!),tt)
        job=AMDGPU.GPUCompiler.CompilerJob(source,cfg)
        arch=cross ? "gfx1101" : replace(AMDGPU.HIP.gcn_arch(AMDGPU.device()),r"[^A-Za-z0-9_-]"=>"_")
        # The barrier and HIP share a memory layout: a new device library makes a new object.
        library=bytes2hex(open(sha256,AMDGPU.Compiler.locate_lib("ockl")))
        key=SOURCE_DIGEST*"-$VERSION-$(pkgversion(AMDGPU))-$arch-$(E.mode)-$(E.ctx)-"*bytes2hex(sha256(string(tt,library)))
        cache=joinpath(get(ENV,"QWEN36_CACHE",joinpath(homedir(),".cache","qwen36")),key)
        mkpath(dirname(cache))
        if isfile(cache*".hsaco") && isfile(cache*".entry")
            cross && return cache
            mod=AMDGPU.HIP.HIPModule(checked_barrier(read(cache*".hsaco"),arch))
            fun=AMDGPU.HIP.HIPFunction(mod,read(cache*".entry",String),Symbol[])
        else
            res=AMDGPU.Compiler.compile_or_lookup(job)
            isempty(res.global_hostcalls) && isempty(res.relocations) || error("persistent kernel unexpectedly requires host pointers")
            write(cache*".hsaco.part",checked_barrier(res.obj,arch)); mv(cache*".hsaco.part",cache*".hsaco";force=true)
            write(cache*".entry.part",res.entry); mv(cache*".entry.part",cache*".entry";force=true)
            cross && (phase("compiled request"); return cache)
            fun=AMDGPU.Compiler.hiplink(job,res.obj,res.entry,res.global_hostcalls,res.relocations)
        end
        E.kernel=AMDGPU.Runtime.HIPKernel{typeof(k_request!),tt}(k_request!,fun)
        phase("compiled request")
    end
    if !compile
        resident=Ref{Cint}()
        AMDGPU.HIP.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(resident,E.kernel.fun,256,0)
        resident[]>=1 || error("the cooperative grid cannot be resident")
        E.groups=min(E.groups,Int(AMDGPU.HIP.properties(AMDGPU.device()).multiProcessorCount)*Int(resident[]))
        E.kernel(args...;groupsize=256,gridsize=E.groups,cooperative=true)
    end
    E.kernel
end
function request!(E,ids,nt)
    length(ids)+nt<=E.ctx || error("context too small")
    copyto!(E.hostio.ids,1,ids,1,length(ids)); request_kernel(E,length(ids),nt); AMDGPU.synchronize(;blocking=true)
    ctl=copy(E.hostio.control); out=E.hostio.output[1:ctl[2]]; ticks=copy(E.hostio.ticks)
    out,ticks,ctl
end
function close_host!(E)
    seen=IdDict{Any,Nothing}()
    function release(a)
        haskey(seen,a) && return
        seen[a]=nothing
        if a isa ROCArray
            AMDGPU.unsafe_free!(a)
        elseif a isa DMat
            release(a.W)
        elseif a isa NamedTuple || a isa Tuple || a isa Vector{Any}
            foreach(release,a)
        end
    end
    GC.@preserve E begin
        for f in fieldnames(Engine); release(getfield(E,f)); end
        E.kernel===nothing || finalize(E.kernel.fun.mod)
        AMDGPU.HIP.hipStreamSynchronize(AMDGPU.stream())
        AMDGPU.reclaim()
    end
end

function download_model(path)
    mkpath(dirname(abspath(path))); tmp=path*".part"; Downloads.download(MODEL_URL,tmp)
    filesize(tmp)==MODEL_BYTES || error("incomplete download")
    bytes2hex(open(sha256,tmp))==MODEL_SHA || error("SHA-256 mismatch")
    mv(tmp,path;force=true)
end
# The profiler's GUI-active counter defines instruction handling: an active
# graphics/compute command includes its memory instructions and their stalls.
# DMA intervals outside instruction handling are transfer; everything else in
# the CPU request range is idle. Each request has exactly one compute dispatch,
# and all DMA copies are ordered before/after it, so aggregate active-cycle
# counters suffice without guessing the placement of inactive cycles.
function csvfields(s)
    fields=String[]; io=IOBuffer(); quoted=false; i=firstindex(s)
    while i<=lastindex(s)
        c=s[i]; j=nextind(s,i)
        if c=='"'
            if quoted && j<=lastindex(s) && s[j]=='"'; write(io,'"'); i=nextind(s,j); continue; end
            quoted=!quoted
        elseif c==',' && !quoted
            push!(fields,String(take!(io)))
        else; write(io,c)
        end
        i=j
    end
    push!(fields,String(take!(io))); fields
end
function csvrows(path)
    lines=readlines(path); isempty(lines) && return Dict{String,String}[]
    head=csvfields(lines[1]); [Dict(zip(head,csvfields(s))) for s in lines[2:end] if !isempty(s)]
end
function column(r,names...)
    for n in names; haskey(r,n) && return r[n]; end
    error("profiler column $(join(names,"/")) missing from $(collect(keys(r)))")
end
interval(r)=(parse(Float64,column(r,"Start_Timestamp","Start_Timestamp_ns")),parse(Float64,column(r,"End_Timestamp","End_Timestamp_ns")))
function unionlength(intervals)
    isempty(intervals) && return 0.0
    s=sort(intervals); a,b=s[1]; total=0.0
    for (c,d) in s[2:end]
        if c<=b; b=max(b,d); else; total+=b-a; a,b=c,d; end
    end
    total+b-a
end
function accounting(dir)
    files=String[]
    for (root,_,names) in walkdir(dir), n in names; endswith(n,".csv") && push!(files,joinpath(root,n)); end
    markers=reduce(vcat,(csvrows(p) for p in files if occursin("marker",basename(p)));init=Dict{String,String}[])
    ranges=filter(r->get(r,"Marker_Message",get(r,"Message",get(r,"Function","")))=="qwen36/request",markers)
    length(ranges)==1 || error("expected one complete request marker, found $(length(ranges)); traces in $dir")
    a,b=interval(only(ranges)); total=b-a; total>0 || error("empty request range")
    kernels=reduce(vcat,(csvrows(p) for p in files if occursin("kernel_trace",basename(p)));init=Dict{String,String}[])
    kernels=filter(r->begin c,d=interval(r); d>a && c<b end,kernels)
    length(kernels)==1 || error("a request must contain one cooperative kernel, found $(length(kernels))")
    k=only(kernels); c,d=interval(k); c=max(a,c); d=min(b,d)
    counters=reduce(vcat,(csvrows(p) for p in files if occursin("counter",basename(p)) || occursin("pmc",basename(p)));init=Dict{String,String}[])
    dispatch=column(k,"Dispatch_Id")
    busy=filter(r->get(r,"Dispatch_Id","")==dispatch && get(r,"Counter_Name","")=="GPUBusy",counters)
    length(busy)==1 || error("missing unambiguous GPUBusy measurement for request dispatch $dispatch")
    fraction=clamp(parse(Float64,column(only(busy),"Counter_Value"))/100,0,1)
    instruction=(d-c)*fraction
    copies=reduce(vcat,(csvrows(p) for p in files if occursin("memory_copy",basename(p)));init=Dict{String,String}[])
    spans=Tuple{Float64,Float64}[]
    for r in copies
        e,f=interval(r); e=max(a,e); f=min(b,f); f<=e && continue
        # Instruction wins any overlap. Serial HIP copies should have none;
        # reject it rather than infer where counter-inactive cycles occurred.
        max(e,c)<min(f,d) && error("DMA overlaps compute; aggregate counters cannot resolve this request")
        push!(spans,(e,f))
    end
    transfer=unionlength(spans); idle=max(total-instruction-transfer,0.0)
    abs(total-instruction-transfer-idle)<=max(1.0,total*1e-12) || error("request accounting does not close")
    Dict("total_ns"=>total,"instruction_ns"=>instruction,"transfer_ns"=>transfer,"idle_ns"=>idle,
         "instruction_percent"=>100instruction/total,"transfer_percent"=>100transfer/total,"idle_percent"=>100idle/total,
         "gpu_busy_percent"=>100fraction,"trace_directory"=>dir)
end
function main(args)
    if "--help" in args
        println("julia --project=env/amd qwen3.6-35b-a3b.jl [--model FILE] [--spec none|mtp|dflash2] [--draft-file FILE] [--prompt TEXT] [--tokens N] [--ctx N] [--raw] [--think] [--download] [--prepare] [--compile]")
        return
    end
    opts=Dict{String,String}(); flags=Set{String}(); i=1
    valued=Set(["--model","--prompt","--prompt-file","--tokens","--ctx","--spec","--draft-file"])
    while i<=length(args)
        a=args[i]
        if a in valued
            i<length(args) || error("$a needs a value"); opts[a]=args[i+1]; i+=2
        elseif a in ("--raw","--think","--download","--prepare","--compile")
            push!(flags,a); i+=1
        else; error("unknown option $a")
        end
    end
    spec=get(opts,"--spec","none"); spec in ("none","mtp","dflash2") || error("--spec must be none, mtp or dflash2")
    mode=spec=="dflash2" ? 2 : spec=="mtp" ? 1 : 0
    path=expanduser(get(opts,"--model",DEFAULT_MODEL))
    draftpath=expanduser(get(opts,"--draft-file",joinpath(dirname(path),"draft",mode==2 ? DRAFT_FILE : "mtp-Q8_0.gguf")))
    if "--download" in flags
        isfile(path) || download_model(path)
        if mode!=0 && !isfile(draftpath)
            mkpath(dirname(draftpath)); Downloads.download(mode==2 ? DRAFT_URL : MTP_URL,draftpath*".part")
            filesize(draftpath*".part")==(mode==2 ? 570468544 : 1990649728) || error("incomplete draft download")
            mv(draftpath*".part",draftpath)
        end
        return
    end
    if "--prepare" in flags
        prepare(gguf(path))
        if mode!=0
            dg=gguf(draftpath)
            for (name,t) in sort!(collect(dg.tensors);by=x->last(x).off)
                draft_quantized(name,t) && (mode==2 || startswith(name,"blk.40.")) && packdraft(dg,name)
            end
        end
        return
    end
    isfile(path) || error("missing model; run with --download")
    isfile(path*".aria2") && error("model download is still running")
    get(ENV,"QWEN36_COMPILE_GFX1101","")=="1" && !("--compile" in flags) && error("QWEN36_COMPILE_GFX1101 requires --compile")
    nt=parse(Int,get(opts,"--tokens","32")); ctx=parse(Int,get(opts,"--ctx","2048"))
    nt>0 && ctx>0 || error("token/context counts must be positive")
    prompt=haskey(opts,"--prompt-file") ? read(opts["--prompt-file"],String) : get(opts,"--prompt","What is 2+2? Answer briefly.")
    E=Engine(gguf(path),ctx;compileonly="--compile" in flags,mode=mode,draftpath=draftpath)
    tm=@elapsed request_kernel(E,1,1;compile=true)
    tm<=120 || error("compile time exceeds two minutes: $tm s")
    "--compile" in flags && return
    text="--raw" in flags ? prompt : chat_prompt(prompt)*("--think" in flags ? "" : "\n</think>\n\n")
    encode(E.tk,text); piece(E.tk,Int32(0)) # compile tokenizer/decoder before accepting a request
    get(ENV,"QWEN36_OUTPUT","")=="" || write(ENV["QWEN36_OUTPUT"],UInt8[])
    request!(E,Int32[0],1); reset!(E); phase("warmed engine"); memorystats("warmed")
    rate=Ref{Cint}()
    AMDGPU.HIP.hipDeviceGetAttribute(rate,AMDGPU.HIP.hipDeviceAttributeWallClockRate,AMDGPU.HIP.device_id(AMDGPU.device()))
    frequency=Float64(rate[])*1000; frequency>0 || error("no GPU steady clock frequency")
    # A marker covers tokenization, copies, dispatch, synchronization and decoding.
    # rocprofv3 records the same monotonic CPU time domain for all these activities.
    ccall((:roctxProfilerResume,"/opt/rocm/lib/librocprofiler-sdk-roctx.so"),Cint,(Cint,),0)
    ccall((:roctxRangePushA,"/opt/rocm/lib/librocprofiler-sdk-roctx.so"),Cint,(Cstring,),"qwen36/request")
    ids=encode(E.tk,text); isempty(ids) && error("empty prompt")
    out,ticks,ctl=request!(E,ids,nt)
    decoded=UInt8[]
    for id in out
        id in (E.tk.eos,get(E.tk.ids,"<|im_end|>",E.tk.eos)) && break
        append!(decoded,piece(E.tk,id))
    end
    get(ENV,"QWEN36_OUTPUT","")=="" || write(ENV["QWEN36_OUTPUT"],decoded)
    ccall((:roctxRangePop,"/opt/rocm/lib/librocprofiler-sdk-roctx.so"),Cint,())
    ccall((:roctxProfilerPause,"/opt/rocm/lib/librocprofiler-sdk-roctx.so"),Cint,(Cint,),0)
    pre=Float64(ticks[2]-ticks[1])/frequency
    dec=max(Float64(ticks[3]-ticks[2])/frequency,eps(Float64)); steps=max(ctl[2]-1,0)
    m=Dict{String,Any}("prefill_tps"=>length(ids)/pre,"decode_tps"=>steps/dec,"prompt_tokens"=>length(ids),"output_tokens"=>length(out),"token_ids"=>out)
    dest=get(ENV,"QWEN36_METRICS",""); isempty(dest) || open(io->TOML.print(io,m),dest,"w")
    memorystats("completed"); close_host!(E); profile_finish(); merge!(m,accounting(PROFILE_DIR[]))
    open(io->TOML.print(io,m),joinpath(PROFILE_DIR[],"accounting.toml"),"w")
    dest=get(ENV,"QWEN36_ACCOUNTING",""); isempty(dest) || open(io->TOML.print(io,m),dest,"w")
    @printf("prefill tps: %.2f\ndecode tps: %.2f\nidle time %%: %.4f\n",m["prefill_tps"],m["decode_tps"],m["idle_percent"])
end
if abspath(PROGRAM_FILE)==@__FILE__()
    main(ARGS)
    if !isempty(PROFILE_DIR[])
        # Buffers, trace files, mapped memory and the power setting are already
        # closed above. ROCm 7.2's dispatch-counter interceptor leaves HIP's
        # cooperative-queue destructor with a stale HSA allocation. End this
        # standalone process after explicit cleanup, before C++ exit handlers.
        flush(stdout); flush(stderr)
        ccall(:_exit,Cvoid,(Cint,),0)
    end
end
