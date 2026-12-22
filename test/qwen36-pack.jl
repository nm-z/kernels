# julia test/qwen36-pack.jl GGUF packs the target of qwen3.6-35b-a3b.jl as --prepare does, tensor by tensor, and gives the space
# of each packed tensor in the GGUF back. The GGUF cannot be used afterwards: only the packed weights below HOME hold them.
# Its time stays, because the name of the folder with the packed weights contains it.
module Kernel
module AMDGPU; const ROCArray=Array; struct ROCDeviceArray{T,N,A} end; end
include(e->e==:(using AMDGPU) ? nothing : e,joinpath(@__DIR__,"..","qwen3.6-35b-a3b.jl"))
end
path=ARGS[1]; time=tempname(); run(`touch -r $path $time`)
g=Kernel.gguf(path); Kernel.packedembedding(g)
for (name,t) in sort!(collect(g.tensors);by=x->last(x).off)
    t.typ==42 || continue
    Kernel.packedweight(g,name)
    a=cld(t.off,4096)*4096; b=(t.off+t.nbytes)÷4096*4096
    run(`fallocate -p -o $a -l $(b-a) $path`)
end
run(`touch -r $time $path`)
