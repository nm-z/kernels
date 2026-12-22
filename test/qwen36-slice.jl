# Makes the small weights of test/qwen36-cpu.jl: julia test/qwen36-slice.jl DIR writes target.gguf, mtp.gguf and dflash2.gguf.
# They are rows of the pinned files that qwen3.6-35b-a3b.jl loads, 460 MB over the network. The first 4096 tokens are kept.
# Every layer of the target takes the numbers of layer 0, or of layer 3 where it has attention, and all take the experts of
# layer 0; every layer of DFlash2 takes those of its layer 0. In MTP's three expert tensors, which share one place, the first
# 8 MB are real and the rest is zero. So the text means nothing, and every path of the kernel gets numbers of the real size.
const VOCAB=4096; const WHOLE=248320
const MASK=248077                  # DFlash2's mask token: its embedding moves to the last row that is kept
const HEAD=11*2^20                 # more than the longest of the three headers
const FILES=(
    ("target","chtisgit/Qwen3.6-35B-A3B-2Bit-GSQ-hybrid-GGUF/resolve/34a912bde355affe80eb1af654475a6fe9feff5f/Qwen3.6-35B-A3B-GSQ-hybrid.gguf"),
    ("mtp","tomngdev/MTP-Qwen3.6-35B-A3B-GGUF/resolve/180800540ccfee763ff15f4150dfa446237d203b/mtp-Q8_0.gguf"),
    ("dflash2","aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/resolve/1e26e3499d865b9d2fc55e019d65b3f0e8ab6846/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf"))
const SCALAR=Dict(0=>UInt8,1=>Int8,2=>UInt16,3=>Int16,4=>UInt32,5=>Int32,6=>Float32,7=>Bool,10=>UInt64,11=>Int64,12=>Float64)
const BLOCK=Dict(0=>(1,4),1=>(1,2),8=>(32,34),30=>(1,2),42=>(64,18))
fetch_range(url,a,n)=(b=read(`curl -sfL --retry 5 --retry-all-errors -m 240 -r $a-$(a+n-1) $url`); length(b)==n || error("$url: short answer"); b)

function origin(kind,name)
    m=match(r"^blk\.(\d+)\.(.*)$",name); m===nothing && return name
    layer=parse(Int,m[1]); rest=m[2]
    kind=="dflash2" && return "blk.0.$rest"
    experts=occursin("_exps",rest)
    kind=="mtp" && return experts ? "blk.40.ffn_gate_exps.weight" : name
    experts ? "blk.0.$rest" : "blk.$(layer%4==3 ? 3 : 0).$rest"
end
function slice(kind,url,path)
    io=IOBuffer(fetch_range(url,0,HEAD)); out=IOBuffer()
    word()=String(read(io,Int(read(io,UInt64)))); put(s::String)=write(out,UInt64(ncodeunits(s)),s)
    read(io,8); nt,nk=Int(read(io,UInt64)),Int(read(io,UInt64)); write(out,"GGUF",UInt32(3),UInt64(nt),UInt64(nk))
    for _ in 1:nk
        key=word(); t=Int(read(io,UInt32)); put(key); write(out,UInt32(t))
        if t==8; put(word())
        elseif t==9
            et,n=Int(read(io,UInt32)),Int(read(io,UInt64)); v=[et==8 ? word() : read(io,SCALAR[et]) for _ in 1:n]
            key in ("tokenizer.ggml.tokens","tokenizer.ggml.token_type") && (v=v[1:VOCAB])
            write(out,UInt32(et),UInt64(length(v))); foreach(x->et==8 ? put(x) : write(out,x),v)
        else
            v=read(io,SCALAR[t]); write(out,key=="tokenizer.ggml.mask_token_id" ? typeof(v)(VOCAB-1) : v)
        end
    end
    tensors=map(1:nt) do _
        name=word(); dims=[Int(read(io,UInt64)) for _ in 1:Int(read(io,UInt32))]
        (;name,dims,typ=Int(read(io,UInt32)),off=Int(read(io,UInt64)))
    end
    base=cld(position(io),32)*32; source=Dict(t.name=>t for t in tensors)
    kept(d)=length(d)>1 && d[end]==WHOLE ? [d[1:end-1];VOCAB] : d
    place=Dict{String,Int}(); size=0; pieces=NTuple{3,Int}[] # from, to, bytes
    for t in tensors
        kind=="mtp" && t.name in ("output.weight","token_embd.weight") && continue # the kernel takes the target's
        name=origin(kind,t.name); haskey(place,name) && continue
        s=source[name]; n,b=BLOCK[s.typ]; nb=prod(kept(s.dims))÷n*b; place[name]=size
        push!(pieces,(s.off,size,kind=="mtp" && occursin("_exps",name) ? 8*2^20 : nb))
        name=="token_embd.weight" && push!(pieces,(s.off+MASK*4096,size+(VOCAB-1)*4096,4096))
        size=cld(size+nb,32)*32
    end
    for t in tensors
        d=kept(t.dims); put(t.name); write(out,UInt32(length(d)),UInt64.(d),UInt32(t.typ),UInt64(get(place,origin(kind,t.name),0)))
    end
    header=take!(out); start=cld(length(header),32)*32
    open(io->(write(io,header);truncate(io,start+size)),path,"w")
    # Neighbours come in one request.
    runs=Vector{NTuple{3,Int}}[]
    for p in sort!(pieces;by=first)
        !isempty(runs) && p[1]-(runs[end][end][1]+runs[end][end][3])<2^20 ? push!(runs[end],p) : push!(runs,[p])
    end
    asyncmap(runs;ntasks=6) do r
        a=r[1][1]; data=fetch_range(url,base+a,maximum(p->p[1]+p[3],r)-a)
        open(path,"r+") do f
            for (from,to,n) in r; seek(f,start+to); write(f,view(data,from-a+1:from-a+n)); end
        end
    end
    println(path,": ",sum(last,pieces)÷2^20," MB of ",filesize(path)÷2^20," MB are real")
end
mkpath(ARGS[1])
asyncmap(((kind,url),)->slice(kind,"https://huggingface.co/"*url,joinpath(ARGS[1],kind*".gguf")),FILES)
