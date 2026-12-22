# flashnext-layer.jl: an attention layer of flashnext.jl's stage a around its budget of 512 completed blocks, against its
# reference in Float64. It runs the layer's kernels as block_fwd! launches them, from the raw projections on: the caches
# and pooled keys of every position, then the scores, the selection and the attention of the positions compared. It needs
# no card, no CUDA.jl and no model.
#   julia test/flashnext-layer.jl                   random projections, positions 2,046 to 2,060
#   julia test/flashnext-layer.jl DIR [LAYER...]    those of a real text: the folder attention/ that flashnext-text.jl
#                                                   writes, and its result to compare the reference here with
# The reference is Transformers 8498ed4, modeling_qwen4_exp.py (blob 946f5fd), Qwen4ExpTextQSAIndexer and
# Qwen4ExpTextAttention. It is computed twice: from the engine's own cache (keys and values in INT8 with an FP16 scale for
# each 32, pooled keys in FP16), where only Float32 arithmetic may differ, and without any rounding, which shows what the
# cache costs. The cache itself is compared with the reference's values rounded the same way: a value that lies between
# two steps may fall to either side.
using Printf
include("cta.jl")
Engine.take_from(joinpath(@__DIR__, "..", "flashnext.jl"), (:k_attn_prep!, :k_idx_prep!, :k_idx_score!, :k_idx_select!, :k_attn_part!, :k_attn_merge!,
    :rope_table, :EPS, :CK))

# raw projections of the positions 0 .. : k, v (512) and ik, the indexer's key (128); q and gate qg (12288) and the
# indexer's query iq (512) of the positions `at` only. norms: of q, k, and the indexer's q and k
struct Layer; k; v; ik; qg; iq; at::Vector{Int}; norms; out; sel; end
function random_layer()
    s = UInt32(2463534242); r(n, m) = (x = Matrix{Float32}(undef, n, m); for i in eachindex(x); s ⊻= s << 13; s ⊻= s >> 17; s ⊻= s << 5; x[i] = Float32(s / 2^32 - 0.5); end; x)
    at = collect(2046:2060)
    Layer(r(512, 2061), r(512, 2061), r(128, 2061), r(12288, length(at)), r(512, length(at)), at, [vec(r(n, 1)) .+ 1 for n in (256, 256, 128, 128)], nothing, nothing)
end
function read_layer(dir, l)
    f(name, T, n) = reshape(collect(reinterpret(T, read(joinpath(dir, @sprintf("%02d-%s", l, name))))), n, :)
    w = vec(f("norms", Float32, 1)); at = Int.(collect(reinterpret(Int32, read(joinpath(dir, "positions")))))
    Layer(f("k", Float32, 512), f("v", Float32, 512), f("ik", Float32, 128), f("qg", Float32, 12288), f("iq", Float32, 512), at,
        [w[1:256], w[257:512], w[513:640], w[641:768]], f("out", Float32, 6144), f("sel", Int32, 512))
end

# ---- the kernels ----
# at each position of y.at the selected blocks (none up to 512 completed) and the gated output of the 24 heads
function engine(y::Layer)
    T = maximum(y.at) + 1; n = length(y.at); w = map(x -> Float32.(x), y.norms); rope = Engine.rope_table(T)
    ix = zeros(Float32, 640, T); ix[513:640, :] = y.ik[:, 1:T]; ix[1:512, y.at.+1] = y.iq
    qo = zeros(Float32, 6144, n); iq = zeros(Float32, 512, n); kq = zeros(UInt8, 512T); ks = zeros(UInt8, 32T); vq = zeros(UInt8, 512T); vs = zeros(UInt8, 32T)
    pool = zeros(UInt8, 256 * (T ÷ 4 + 1)); ring = zeros(Float32, 512); score = zeros(Float32, T ÷ 4 + 1); sel = zeros(Int32, 512)
    pm, pd, po, ao = zeros(Float32, 24 * 16), zeros(Float32, 24 * 16), zeros(Float32, 24 * 16 * 256), zeros(Float32, 6144)
    result = Tuple{Vector{Int},Vector{Float32}}[]; cache = nothing
    GC.@preserve y w rope ix qo iq kq ks vq vs pool ring score sel pm pd po ao begin
        p(x) = pointer(x); cs(t) = p(rope) + 256t
        prep(c, t) = Engine.k_attn_prep!(p(qo) + 24576 * (c - 1), p(kq), p(ks), p(vq), p(vs), p(y.qg) + 49152 * (c - 1), p(y.k) + 2048t, p(y.v) + 2048t, p(w[1]), p(w[2]),
            cs(t), Int32(t), Engine.EPS, Int32(24), Int32(2))
        index(c, t) = Engine.k_idx_prep!(p(iq) + 2048 * (c - 1), p(ring), p(pool), p(ix) + 2560t, p(w[3]), p(w[4]), cs(t), cs(max(t - 3, 0)), Int32(t), Engine.EPS)
        # one CTA for each head and all its positions: the keys at every position, the queries where one is compared
        every(f) = for t in 0:T-1; f(1, t); Engine.again(); end
        compared(f) = for (c, t) in enumerate(y.at); f(c, t); Engine.again(); end
        Engine.launch(() -> compared(prep); threads = 256, blocks = 26, xs = 1:24); Engine.launch(() -> every(prep); threads = 256, blocks = 26, xs = 25:26)
        Engine.launch(() -> compared(index); threads = 128, blocks = 5, xs = 1:4); Engine.launch(() -> every(index); threads = 128, blocks = 5, xs = 5:5)
        for (c, t) in enumerate(y.at)
            nv = (t + 1) ÷ 4; tail = (t + 1) % 4; nsel, nkeys, tailb = -1, t + 1, 0
            if nv > 512
                Engine.launch(() -> Engine.k_idx_score!(p(score), p(iq) + 2048 * (c - 1), p(pool), Int32(nv)); threads = 256, blocks = cld(nv, 256))
                Engine.launch(() -> Engine.k_idx_select!(p(sel), p(score), Int32(nv), Int32(512)); threads = 1024, blocks = 1)
                nsel, nkeys, tailb = 512, 4 * 512 + tail, nv
            end
            nch = cld(nkeys, Engine.CK)
            Engine.launch(() -> Engine.k_attn_part!(p(pm), p(pd), p(po), p(qo) + 24576 * (c - 1), p(kq), p(ks), p(vq), p(vs), p(sel), Int32(nsel), Int32(nkeys), Int32(tailb),
                Int32(Engine.CK), Int32(2)); threads = 256, blocks = (nch, 24))
            Engine.launch(() -> Engine.k_attn_merge!(p(ao), p(pm), p(pd), p(po), p(y.qg) + 49152 * (c - 1), Int32(nch)); threads = 256, blocks = 24)
            push!(result, (nsel < 0 ? Int[] : Int.(sel), copy(ao)))
        end
        value(q, s) = Float64.(reshape(reinterpret(Int8, q), 32, :)) .* Float64.(reinterpret(Float16, s))'
        cache = (K = reshape(value(kq, ks), 256, 2, T), V = reshape(value(vq, vs), 256, 2, T), pool = Float64.(reshape(reinterpret(Float16, pool), 128, :)[:, 1:T÷4]),
            step = Float64.(repeat(reinterpret(Float16, ks); inner = 32)))
    end
    result, cache
end

# ---- the reference ----
unit(x, w) = (y = Float64.(x); y ./ sqrt(sum(abs2, y) / length(y) + 1e-6) .* w)
turn(x, t) = (y = copy(x); for p in 0:31; a = t * 1e7^(-2p / 64); y[p+1] = x[p+1] * cos(a) - x[p+33] * sin(a); y[p+33] = x[p+33] * cos(a) + x[p+1] * sin(a); end; y)
int8(x) = reduce(vcat, [(m = Float32(maximum(abs, g)); round.(Float32.(g) .* (127 / m)) .* Float64(Float16(m / 127))) for g in Iterators.partition(x, 32)])
# K, V and the pooled keys of every position, unrounded
function exact(y::Layer)
    T = maximum(y.at) + 1
    (K = reshape(reduce(hcat, [turn(unit(y.k[256j+1:256j+256, t+1], y.norms[2]), t) for t in 0:T-1 for j in 0:1]), 256, 2, T), V = reshape(Float64.(y.v[:, 1:T]), 256, 2, T),
        pool = reduce(hcat, [turn(unit(sum(Float64.(y.ik[:, 4b+i]) for i in 1:4) ./ 4, y.norms[4]), 4b) for b in 0:T÷4-1]))
end
function reference(y::Layer, x)
    map(enumerate(y.at)) do (c, t)
        nv = (t + 1) ÷ 4; sel = Int[]; keys = collect(1:t+1)
        if nv > 512
            q = [turn(unit(y.iq[128h+1:128h+128, c], y.norms[3]), t) for h in 0:3]
            s = [sum(max(0.0, sum(a .* view(x.pool, :, b))) for a in q) for b in 1:nv]
            sel = sort(sortperm(s; rev = true)[1:512]) .- 1; keys = [[4b + i for b in sel for i in 1:4]; 4nv+1:t+1]
        end
        out = zeros(6144)
        for h in 0:23
            q = turn(unit(y.qg[512h+1:512h+256, c], y.norms[1]), t); j = h ÷ 12 + 1
            a = [sum(q .* view(x.K, :, j, k)) / 16 for k in keys]; a = exp.(a .- maximum(a)); a ./= sum(a)
            out[256h+1:256h+256] = sum(a[i] .* view(x.V, :, j, k) for (i, k) in enumerate(keys)) ./ (1 .+ exp.(-Float64.(y.qg[512h+257:512h+512, c])))
        end
        sel, out
    end
end

failed = 0
check(what, ok) = (global failed += !ok; println(ok ? "ok     " : "WRONG  ", what); flush(stdout))
off(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))
function compare(name, y::Layer)
    got, cache = engine(y); x = exact(y); near = reference(y, cache); far = reference(y, x)
    r = int8(vec(x.K)); d = abs.(vec(cache.K) .- r) ./ cache.step; moved = count(>(0.5), d)
    check(@sprintf("%s cache: V as rounded by the reference, K too but for %d of %d values, by at most %.2f steps", name, moved, length(r), maximum(d)),
        vec(cache.V) == int8(vec(x.V)) && maximum(d) < 1.01 && moved < 1e-4 * length(r))
    # (a rotation can leave a small difference of two values near 1, whose Float32 error is large beside it: hence absolute)
    d = maximum(abs.(cache.pool .- x.pool) .- max.(abs.(x.pool) ./ 2048, 2.0^-25))
    check(@sprintf("%s pooled keys: at most %.1e further from the reference than half a step of FP16", name, max(d, 0)), d < 1e-6)
    differ = length(setdiff([(c, b) for (c, x) in enumerate(near) for b in x[1]], [(c, b) for (c, x) in enumerate(far) for b in x[1]]))
    for (c, t) in enumerate(y.at)
        e = off(got[c][2], near[c][2])
        check(@sprintf("%s position %d: %s, output off by %.1e from the same cache and by %.1e of the unrounded reference", name, t,
            isempty(got[c][1]) ? "every position" : "$(length(setdiff(got[c][1], near[c][1]))) of 512 blocks not the reference's", e, off(got[c][2], far[c][2])), got[c][1] == near[c][1] && e < 1e-5)
        y.out === nothing || check(@sprintf("%s position %d: flashnext-text.jl agrees with this reference (%.1e)", name, t, off(y.out[:, c], far[c][2])),
            off(y.out[:, c], far[c][2]) < 1e-5 && (isempty(far[c][1]) ? all(==(-1), y.sel[:, c]) : far[c][1] == y.sel[:, c]))
    end
    @printf("%s: largest difference from the same cache %.2e, of the unrounded reference %.2e; FP16 pooled keys choose %d of %d blocks otherwise\n", name,
        maximum(off(g[2], x[2]) for (g, x) in zip(got, near)), maximum(off(g[2], x[2]) for (g, x) in zip(got, far)), differ, 512 * count(t -> t >= 2051, y.at))
end
if isempty(ARGS)
    Base.invokelatest(compare, "random", random_layer())
else
    for l in (length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : 3:4:47); Base.invokelatest(compare, "layer $l", read_layer(ARGS[1], l)); end
end
exit(failed == 0 ? 0 : 1)
