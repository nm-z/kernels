# flashnext-text.jl: how well Qwen3.8-Flash-Next reads a text longer than the 2,048 positions its sparse attention keeps.
# It computes the whole model as its reference does (Transformers 8498ed4, modeling_qwen4_exp.py, blob 946f5fd), in
# Float32 on a processor. The weights come from the public files a piece at a time, so it needs no card, no copy of the
# model and about 10 GB of memory.
#   julia -t auto test/flashnext-text.jl gguf|original OUT [LAYERS]
#   julia -t auto test/flashnext-text.jl parts             (checks the attention alone, without weights)
#   julia test/flashnext-text.jl versus OUT1 OUT2          (compares two runs position by position)
# gguf: the 2-bit GGUF that flashnext.jl runs. original: the BF16 checkpoint it was made from. OUT gets positions.tsv
# (each position's loss and choice), layers.tsv (each attention layer on equal inputs), summary.json and, for the GGUF,
# attention/ (inputs and results of each attention layer, to run an engine's kernels on). LAYERS below 48 leaves out
# the later layers, to try a change of this file. FLASHNEXT_GGUF=/FOLDER reads the GGUF's two files there instead.
#
# Every text runs with its attention computed in up to three ways:
#   native  the model's: from 513 completed blocks of 4 positions on, the 512 blocks the indexer scores highest and the
#           unfinished block
#   cache   native with what an engine keeps in small types: keys and values in INT8 with an FP16 scale for each 32, the
#           indexer's pooled keys in FP16
#   every   every earlier position, as an engine without the selection would
using LinearAlgebra, Printf, SHA

const HF = "https://huggingface.co"
const GGUF = [get(ENV, "FLASHNEXT_GGUF", "$HF/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/Q2_0") *
    "/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000$i-of-00002.gguf" for i in 1:2]
const ORIGINAL = "$HF/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540"
const KERNELS = "https://raw.githubusercontent.com/nm-z/kernels"

# ---- the text: two notes of this repository, written after the model was published, then questions about them ----
const NOTES = [("$KERNELS/e109e49/FLASH-SASS.md", "9545e9bdabb75010746c898329d2747fc6978ec048c576a02b2db141de8bc603"),
               ("$KERNELS/e109e49/PLAN.md", "d1615099100cabaffd0ad98d9cb8c710f2a3a52623cddce15dd701e246ddbcc9")]
const QUESTIONS = [
    ("By how much did the one-CTA spot check add to steady delivery time?", "17.14%"),
    ("And the sixteen-CTA spot check?", "20.86%"),
    ("By which number do the router and the shared expert multiply the token number?", "98"),
    ("Which stride let a shared completion satisfy the following token's router wait?", "49"),
    ("To how many tokens/s did throughput fall when eight stages were replicated?", "30.16"),
    ("In how many seconds did the four chats match all four serial answers together?", "1.85"),
    ("How many positions of context did each of the other three sequences have?", "16,384"),
    ("After how many passing requests did paired reuse change the recurrent and logit hashes?", "14"),
    ("How many completed positions of the scalar B512 run came from die 0?", "1,057"),
    ("What was the maximum absolute error of the four-position logit comparison?", "1.808"),
    ("Which block do the capture and the FP64 replay exclude in the layer 3 fixture?", "364"),
    ("From how many ms/token did the largest hyper-connection phase sum fall?", "9.0819"),
    ("How many GB/s do on-board pairs of dies reach?", "10.4"),
    ("How many µs does the 8-die LL all-gather of 384 floats take?", "77"),
    ("How many of the 338 drafted tokens did llama.cpp accept?", "28"),
    ("How many GB of the holder's PLE table were resident after locking?", "26.80"),
    ("How many seconds did the juliac build from ba0ed38 take?", "255"),
    ("At how many tok/s does the juliac executable's one cold request generate?", "24.3")]

# Two recorded runs of other programs on the same GGUF, to check this one. llama.cpp's logits of the ids 10 to 13:
const LLAMA = "$KERNELS/767c351/validation/issue22/archy-llama-7182ef7/logits.f32.gz"
# and 16 ids that two engines with block selection chose on Tesla M60 cards after this prompt, repeated 64 times. The
# second of them without selection went on with 5243 104692 from the third id.
const PROMPT64 = Int32[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472, 279, 3274, 11,
    9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046,
    198, 248045, 846, 198, 9930, 1503, 11679, 28052, 9561, 30, 79091, 25899, 303, 17248, 3992, 13, 248046, 198, 248045, 74455,
    198, 248068, 198]
const CHOSEN = Int32[760, 1156, 16561, 264, 4145, 17248, 15673, 13, 14235, 4087, 25899, 13, 14235, 1534, 61446, 13]

# ---- flashnext.jl's GGUF reader, weight formats, tokenizer and n-gram rows, as they stand there ----
include("cta.jl")
Engine.take_from(joinpath(@__DIR__, "..", "flashnext.jl"), (:gguf_open, :dequant_row!, :Tok, :encode, :ple_rows))

# ---- bytes of public files ----
const TMP = mktempdir(isdir("/dev/shm") ? "/dev/shm" : tempdir())
const FETCHED = Threads.Atomic{Int}(0)
function bytes(url, off, n; part = 1 << 26)
    startswith(url, "/") && return open(io -> (seek(io, off); b = read(io, n); length(b) == n || error("$url ends early"); b), url)
    out = Vector{UInt8}(undef, n)
    todo = [(o, min(part, n - o)) for o in 0:part:n-1]
    for k in 1:8
        dir = mktempdir(TMP); args = String[]
        for (o, m) in todo
            isempty(args) || push!(args, "--next")
            append!(args, ["-sSfL", "--connect-timeout", "20", "--speed-time", "30", "--speed-limit", "100000", "-r", "$(off + o)-$(off + o + m - 1)", "-o", "$dir/$o", url])
        end
        run(ignorestatus(`curl --parallel --parallel-max 8 $args`))
        filter!(todo) do (o, m)
            f = "$dir/$o"
            isfile(f) && filesize(f) == m || return true
            open(io -> GC.@preserve(out, unsafe_read(io, pointer(out) + o, m)), f); rm(f)
            false
        end
        rm(dir; recursive = true)
        isempty(todo) && (Threads.atomic_add!(FETCHED, n); return out)
        sleep(10k)
    end
    error("$url: $(length(todo)) parts from byte $(off + todo[1][1]) on did not come")
end
text(url) = read(`curl -sfL --retry 20 --retry-delay 1 --retry-all-errors $url`)

# a tensor: R rows of K values each, stored one row after the other from byte off of url on
struct Tensor; url::String; off::Int; typ::Int; K::Int; R::Int; end
rowsize(t) = (b = Engine.GGT[t.typ]; t.K ÷ b[2] * b[3])
abstract type Model end
struct Gguf <: Model; g::Any; end
struct Original <: Model; t::Dict{String,Tensor}; end
function Gguf()
    # the metadata and the tensor tables; every offset in them is one of the whole file
    heads = map(GGUF, (12_000_000, 4096)) do url, n
        f = joinpath(TMP, "head-$(length(url))-$n"); write(f, bytes(url, 0, n)); f
    end
    Gguf(Engine.gguf_open(heads; header_only = true))
end
function Original()
    index = String(text("$ORIGINAL/model.safetensors.index.json"))
    files = unique(m[1] for m in eachmatch(r"\"(model-\d+-of-\d+\.safetensors)\"", index))
    t = Dict{String,Tensor}(); lk = ReentrantLock()
    asyncmap(files; ntasks = 8) do f
        n = Int(reinterpret(UInt64, bytes("$ORIGINAL/$f", 0, 8))[1])
        head = String(bytes("$ORIGINAL/$f", 8, n))
        for m in eachmatch(r"\"([^\"]+)\":\{\"dtype\":\"(\w+)\",\"shape\":\[([\d, ]*)\],\"data_offsets\":\[(\d+), ?(\d+)\]", head)
            m[2] == "BF16" || continue
            s = parse.(Int, split(m[3], ','; keepempty = false)); K = length(s) == 1 ? s[1] : s[end]
            lock(() -> t[m[1]] = Tensor("$ORIGINAL/$f", 8 + n + parse(Int, m[4]), Engine.T_BF16, K, prod(s) ÷ K), lk)
        end
    end
    Original(t)
end
# each weight's name in the GGUF and in the checkpoint
const NAMES = Dict(
    :a_norm => ("hc_attn_norm", "attn_hyper_connection.hc_norm"), :a_down => ("hc_attn_down", "attn_hyper_connection.input_mix_weight_down"),
    :a_up => ("hc_attn_up", "attn_hyper_connection.input_mix_weight_up"), :a_inj => ("hc_attn_inject", "attn_hyper_connection.block_inject_weight"),
    :f_norm => ("hc_ffn_norm", "mlp_hyper_connection.hc_norm"), :f_down => ("hc_ffn_down", "mlp_hyper_connection.input_mix_weight_down"),
    :f_up => ("hc_ffn_up", "mlp_hyper_connection.input_mix_weight_up"), :f_inj => ("hc_ffn_inject", "mlp_hyper_connection.block_inject_weight"),
    :router => ("ffn_gate_inp", "mlp.gate"), :s_gate => ("ffn_gate_inp_shexp", "mlp.shared_expert_gate"),
    :s_g => ("ffn_gate_shexp", "mlp.shared_expert.gate_proj"), :s_u => ("ffn_up_shexp", "mlp.shared_expert.up_proj"),
    :s_d => ("ffn_down_shexp", "mlp.shared_expert.down_proj"),
    :q => ("attn_q", "self_attn.q_proj"), :k => ("attn_k", "self_attn.k_proj"), :v => ("attn_v", "self_attn.v_proj"),
    :o => ("attn_output", "self_attn.o_proj"), :q_norm => ("attn_q_norm", "self_attn.q_norm"), :k_norm => ("attn_k_norm", "self_attn.k_norm"),
    :iq_norm => ("indexer.q_norm", "self_attn.indexer.q_layernorm"), :ik_norm => ("indexer.k_norm", "self_attn.indexer.k_layernorm"),
    :qkv => ("attn_qkv", "linear_attn.in_proj_qkv"), :gate => ("attn_gate", "linear_attn.in_proj_z"), :a => ("ssm_alpha", "linear_attn.in_proj_a"),
    :b => ("ssm_beta", "linear_attn.in_proj_b"), :conv => ("ssm_conv1d", "linear_attn.conv1d"), :d_norm => ("ssm_norm", "linear_attn.norm"),
    :d_out => ("ssm_out", "linear_attn.out_proj"),
    :p_key => ("ple_key", "ple.key_proj"), :p_value => ("ple_value", "ple.value_proj"), :p_nk => ("ple_norm_key", "ple.norm_key"),
    :p_nq => ("ple_norm_query", "ple.norm_query"), :p_nc => ("ple_norm_conv", "ple.norm_conv"), :p_conv => ("ple_conv1d", "ple.conv1d"))
const HC = (:a_norm, :a_down, :a_up, :a_inj, :f_norm, :f_down, :f_up, :f_inj, :router, :s_gate, :s_g, :s_u, :s_d)
const ATTENTION = (:q, :k, :v, :o, :q_norm, :k_norm, :iq_norm, :ik_norm, :index)
const RECURRENT = (:qkv, :gate, :a, :b, :conv, :d_norm, :d_out, :ssm_a, :dt)
const NGRAM = (:p_key, :p_value, :p_nk, :p_nq, :p_nc, :p_conv)
# the checkpoint keeps these norms' weights as an offset from 1, the GGUF as they are used
const FROM_ONE = (:a_norm, :f_norm, :q_norm, :k_norm, :iq_norm, :ik_norm, :p_nk, :p_nq, :p_nc, :hc_norm)
is_attention(l) = l % 4 == 3
function tensor(m::Gguf, name)
    t = m.g.tensors[name]; Tensor(GGUF[t.shard], t.off, t.typ, t.dims[1], prod(t.dims) ÷ t.dims[1])
end
tensor(m::Original, name) = m.t["model.language_model." * name]
function tensors(m::Gguf, l, k)
    k == :index ? [tensor(m, "blk.$l.indexer.$(x)_proj.weight") for x in "qk"] : k == :ssm_a ? [tensor(m, "blk.$l.ssm_a")] :
    k == :dt ? [tensor(m, "blk.$l.ssm_dt.bias")] : [tensor(m, "blk.$l.$(NAMES[k][1]).weight")]
end
function tensors(m::Original, l, k)
    [tensor(m, "layers.$l." * (k == :index ? "self_attn.indexer.index_qk_proj.weight" : k == :ssm_a ? "linear_attn.A_log" :
                               k == :dt ? "linear_attn.dt_bias" : NAMES[k][2] * ".weight"))]
end
# an expert's gate, up and down rows: (tensor, its rows an expert, the first of them)
experts(m::Gguf, l) = [(tensor(m, "blk.$l.ffn_$(x)_exps.weight"), r, 0, r) for (x, r) in (("gate", 640), ("up", 640), ("down", 2560))]
experts(m::Original, l) = (gu = tensor(m, "layers.$l.mlp.experts.gate_up_proj"); d = tensor(m, "layers.$l.mlp.experts.down_proj");
    [(gu, 1280, 0, 640), (gu, 1280, 640, 640), (d, 2560, 0, 2560)])
top(m::Gguf, k) = tensor(m, Dict(:embed => "token_embd", :hc_norm => "output_hc_norm", :hc_down => "output_hc_down", :hc_up => "output_hc_up", :head => "output")[k] * ".weight")
top(m::Original, k) = k == :head ? m.t["lm_head.weight"] :
    tensor(m, Dict(:embed => "embed_tokens", :hc_norm => "hyper_connection_mixer.hc_norm", :hc_down => "hyper_connection_mixer.input_mix_weight_down", :hc_up => "hyper_connection_mixer.input_mix_weight_up")[k] * ".weight")
# the n-gram table: (tensor, the first of its rows in the whole table)
table(m::Gguf) = [(tensor(m, "per_layer_token_embd.weight"), 0)]
table(m::Original) = (ts = [m.t["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_$i.weight"] for i in 0:127];
    collect(zip(ts, cumsum([0; [t.R for t in ts[1:end-1]]]))))

function decode_row!(y, typ, p::Ptr{UInt8}, K)
    if typ == Engine.T_BF16
        q = Ptr{UInt16}(p)
        @inbounds @simd for k in 1:K
            y[k] = reinterpret(Float32, UInt32(unsafe_load(q, k)) << 16)
        end
    else
        Engine.dequant_row!(y, typ, p, K)
    end
    y
end
# rows r0 .. r0 + R - 1 of t as the columns of a matrix; b holds t's bytes from row 0 on
function decode(t, b, r0 = 0, R = t.R; threads = true)
    W = Matrix{Float32}(undef, t.K, R); n = rowsize(t)
    row(r) = decode_row!(view(W, :, r), t.typ, pointer(b) + (r0 + r - 1) * n, t.K)
    GC.@preserve b if threads
        Threads.@threads for r in 1:R; row(r); end
    else
        foreach(row, 1:R)
    end
    W
end
fetch_rows(t, r0 = 0, R = t.R) = bytes(t.url, t.off + r0 * rowsize(t), R * rowsize(t))
# a layer's weights but the routed experts
function weights(m, l)
    ks = [HC...; is_attention(l) ? [ATTENTION...] : [RECURRENT...]; l == 1 ? [NGRAM...] : []]
    W = Dict{Symbol,Matrix{Float32}}(); lk = ReentrantLock()
    asyncmap(ks; ntasks = 6) do k
        ts = tensors(m, l, k); bs = map(fetch_rows, ts)
        w = reduce(hcat, [decode(t, b) for (t, b) in zip(ts, bs)])
        m isa Original && k in FROM_ONE && (w .+= 1)
        m isa Original && k == :ssm_a && (w .= .-exp.(w))
        lock(() -> W[k] = w, lk)
    end
    W
end

# ---- the model ----
sig(x) = 1 / (1 + exp(-x))
silu(x) = x * sig(x)
softplus(x) = x > 20 ? x : log1p(exp(x))
blas(f, n) = (o = BLAS.get_num_threads(); BLAS.set_num_threads(n); try f() finally BLAS.set_num_threads(o) end)
# x (columns) over its root mean square in groups of n, times w
function norm!(x, w, n)
    Threads.@threads for j in axes(x, 2)
        @inbounds for g in 0:n:size(x, 1)-1
            s = 0.0f0
            @simd for i in g+1:g+n; s += x[i, j]^2; end
            r = 1 / sqrt(s / n + 1.0f-6)
            @simd for i in g+1:g+n; x[i, j] *= r * w[i <= length(w) ? i : (i - 1) % n + 1]; end
        end
    end
    x
end
# x's heads of n values rotated at position pos(j): NeoX pairs (p, p + 32) of the first 64
function rotate!(x, n, pos)
    f = [1.0e7^(-2.0 * p / 64) for p in 0:31]
    Threads.@threads for j in axes(x, 2)
        c = [Float32(cos(pos(j) * a)) for a in f]; s = [Float32(sin(pos(j) * a)) for a in f]
        @inbounds for g in 0:n:size(x, 1)-1, p in 1:32
            a, b = x[g+p, j], x[g+p+32, j]
            x[g+p, j] = a * c[p] - b * s[p]; x[g+p+32, j] = b * c[p] + a * s[p]
        end
    end
    x
end
# four streams into one, and what the block adds to each
function mix(S, norm, down, up, inj)
    M = size(S, 2); z = Matrix{Float32}(undef, 2560, M); g = Matrix{Float32}(undef, 4, M)
    for J in Iterators.partition(1:M, 1024)
        x = norm!(S[:, J], norm, 2560)
        d = down' * x; d .= silu.(d ./ 4); u = up' * d
        Threads.@threads for i in eachindex(J)
            @inbounds for c in 1:2560
                a = 0.0f0
                for l in 0:3; a += sig(u[2560l+c, i]) * x[2560l+c, i]; end
                z[c, J[i]] = a / 4
            end
        end
        inj === nothing || (g[:, J] = 2 .* sig.((inj' * x) ./ 4))
    end
    z, g
end
function add!(S, y, g)
    Threads.@threads for j in axes(S, 2)
        @inbounds for l in 0:3
            a = g[l+1, j]
            @simd for c in 1:2560; S[2560l+c, j] += a * y[c, j]; end
        end
    end
end
# the n-gram layer: E the 16 rows of each position; positions of one text
function ngram!(S, E, W)
    N = size(S, 2)
    K = norm!(W[:p_key]' * E, W[:p_nk], 2560); V = W[:p_value]' * E; Q = norm!(copy(S), W[:p_nq], 2560)
    G = Matrix{Float32}(undef, 10240, N)
    Threads.@threads for j in 1:N
        @inbounds for l in 0:3
            r = 2560l+1:2560l+2560
            s = dot(view(K, r, j), view(Q, r, j)) / sqrt(2560.0f0)
            a = sig(sign(s) * sqrt(max(abs(s), 1.0f-6)))
            @simd for c in 1:2560; G[2560l+c, j] = a * V[c, j]; end
        end
    end
    X = norm!(copy(G), W[:p_nc], 2560); w = W[:p_conv]
    Threads.@threads for j in 1:N
        @inbounds for c in 1:10240
            y = 0.0f0
            for k in 0:3
                i = j - 3 * (3 - k); i >= 1 && (y += w[k+1, c] * X[c, i])
            end
            S[c, j] += G[c, j] + silu(y)
        end
    end
end
# the recurrent layer over one text. Value head h reads key head h mod 16 in the GGUF, h / 3 in the checkpoint
function recurrent(z, W, keyhead)
    N = size(z, 2)
    x = W[:qkv]' * z; gate = W[:gate]' * z
    al = W[:a]' * z .+ vec(W[:dt]); be = sig.(W[:b]' * z)
    al .= exp.(vec(W[:ssm_a]) .* softplus.(al))
    w = W[:conv]; u = similar(x)
    Threads.@threads for j in 1:N
        @inbounds for c in 1:10240
            y = 0.0f0
            for k in max(0, 4 - j):3; y += w[k+1, c] * x[c, j-3+k]; end
            u[c, j] = silu(y)
        end
        @inbounds for h in 0:31             # queries and keys: unit length
            r = view(u, 128h+1:128h+128, j); r ./= sqrt(sum(abs2, r) + 1.0f-6)
        end
    end
    out = Matrix{Float32}(undef, 6144, N); nw = W[:d_norm]
    Threads.@threads :dynamic for h in 0:47
        s = zeros(Float32, 128, 128); m = zeros(Float32, 128); o = zeros(Float32, 128); kh = keyhead(h)
        @inbounds for j in 1:N
            a = al[h+1, j]; b = be[h+1, j]; fill!(m, 0); fill!(o, 0)
            for i in 1:128
                k = u[2048+128kh+i, j]
                @simd for c in 1:128; m[c] += s[c, i] * k; end
            end
            @simd for c in 1:128; m[c] = b * (u[4096+128h+c, j] - a * m[c]); end
            for i in 1:128
                k = u[2048+128kh+i, j]; q = u[128kh+i, j]
                @simd for c in 1:128
                    t = a * s[c, i] + k * m[c]; s[c, i] = t; o[c] += t * q
                end
            end
            ss = 0.0f0
            @simd for c in 1:128; ss += o[c]^2; end
            r = 1 / sqrt(ss / 128 / 128 + 1.0f-6) / sqrt(128.0f0)
            @simd for c in 1:128; out[128h+c, j] = o[c] * r * nw[c] * sig(gate[128h+c, j]); end
        end
    end
    W[:d_out]' * out
end
# x's groups of 32 through INT8 with an FP16 scale
function int8!(x)
    Threads.@threads for j in axes(x, 2)
        @inbounds for g in 0:32:size(x, 1)-1
            r = view(x, g+1:g+32, j); m = max(maximum(abs, r), 7.888609f-31); s = Float32(Float16(m / 127))
            for i in 1:32; r[i] = clamp(round(r[i] * (127 / m)), -127.0f0, 127.0f0) * s; end
        end
    end
    x
end
# the blocks each position attends to: 512 of them by score, the lower first among equals; nothing up to 512 completed
function select(ix, iqn, ikn, fp16)
    N = size(ix, 2); nb = N ÷ 4
    sel = Vector{Union{Nothing,Vector{Int32}}}(nothing, N)
    nb > 512 || return sel
    p = [(ix[512+d, 4b+1] + ix[512+d, 4b+2] + ix[512+d, 4b+3] + ix[512+d, 4b+4]) / 4 for d in 1:128, b in 0:nb-1]
    rotate!(norm!(p, ikn, 128), 128, b -> 4 * (b - 1)); fp16 && (p .= Float32.(Float16.(p)))
    q = rotate!(norm!(ix[1:512, :], iqn, 128), 128, j -> j - 1)
    for J in Iterators.partition(2052:N, 1024)
        s = zeros(Float32, nb, length(J))
        for h in 0:3; s .+= max.(p' * q[128h+1:128h+128, J], 0); end
        Threads.@threads for i in eachindex(J)
            n = J[i] ÷ 4; c = view(s, 1:n, i)
            t = partialsort(c, 512; rev = true); above = findall(>(t), c); equal = findall(==(t), c)
            sel[J[i]] = sort!(Int32.([above; equal[1:512-length(above)]])) .- Int32(1)
        end
    end
    sel
end
# column i of P: the softmax of A's over keys, divided by the root of a head's 256 values
function softmax!(P, A, i, keys)
    m = -Inf32; s = 0.0f0
    @inbounds for x in keys; m = max(m, A[x, i]); end
    @inbounds for x in keys; e = exp((A[x, i] - m) / 16); P[x, i] = e; s += e; end
    @inbounds for x in keys; P[x, i] /= s; end
end
# the attention of 24 query heads over one text, before the output projection
function attend(qg, k, v, W, sel, cache)
    N = size(qg, 2)
    q = Matrix{Float32}(undef, 6144, N)
    for h in 0:23; q[256h+1:256h+256, :] = view(qg, 512h+1:512h+256, :); end
    rotate!(norm!(q, W[:q_norm], 256), 256, j -> j - 1)
    K = rotate!(norm!(copy(k), W[:k_norm], 256), 256, j -> j - 1); V = copy(v)
    cache && (int8!(K); int8!(V))
    out = Matrix{Float32}(undef, 6144, N)
    jobs = [(h, J) for h in 0:23 for J in Iterators.partition(1:N, 512)]
    blas(1) do
        Threads.@threads :dynamic for (h, J) in jobs
            kv = h ÷ 12; n = last(J); r = 256kv+1:256kv+256
            A = view(K, r, 1:n)' * view(q, 256h+1:256h+256, J); P = zeros(Float32, n, length(J))
            for (i, j) in enumerate(J)
                b = sel[j]
                b === nothing ? softmax!(P, A, i, 1:j) : softmax!(P, A, i, [Int[4x + y for x in b for y in 1:4]; 4 * (j ÷ 4)+1:j])
            end
            O = view(V, r, 1:n) * P
            @inbounds for (i, j) in enumerate(J), d in 1:256
                out[256h+d, j] = O[d, i] * sig(qg[512h+256+d, j])
            end
        end
    end
    out
end
function spread!(y, o, h)
    @inbounds for (i, (j, w)) in enumerate(h)
        @simd for c in 1:2560; y[c, j] += w * o[c, i]; end
    end
end
function moe(m, l, z, W, slices)
    M = size(z, 2)
    r = W[:router]' * z; hits = [Tuple{Int,Float32}[] for _ in 1:512]
    for j in 1:M
        c = view(r, :, j); t = partialsortperm(c, 1:10; rev = true); e = exp.(c[t] .- c[t[1]]); e ./= sum(e)
        for i in 1:10; push!(hits[t[i]], (j, e[i])); end
    end
    y = W[:s_d]' * (silu.(W[:s_g]' * z) .* (W[:s_u]' * z)) .* sig.(W[:s_gate]' * z)
    lk = ReentrantLock(); ex = experts(m, l)
    for _ in 1:8
        e0, bs = take!(slices)
        blas(1) do
            Threads.@threads :dynamic for e in e0:e0+63
                h = hits[e+1]; isempty(h) && continue
                g, u, d = (decode(t, b, (e - e0) * n + o, R; threads = false) for ((t, n, o, R), b) in zip(ex, bs))
                x = z[:, first.(h)]; o = d' * (silu.(g' * x) .* (u' * x))
                lock(() -> spread!(y, o, h), lk)
            end
        end
    end
    y
end

# ---- the texts ----
struct Pass; name::String; way::Symbol; ids::Vector{Int32}; at::UnitRange{Int}; end
rms(x) = sqrt(sum(abs2, x) / length(x))
relative(a, b) = [sqrt(sum(abs2, view(a, :, j) .- view(b, :, j)) / sum(abs2, view(b, :, j))) for j in axes(a, 2)]
quantile_(v, p) = sort(v)[clamp(ceil(Int, p * length(v)), 1, length(v))]
mean_(v) = isempty(v) ? NaN : sum(v) / length(v)

# the positions J of a text from the logits L of each way: the next id's loss, the choice, the divergence from the first way
function compare!(loss, choice, kl, margin, L::Vector{Matrix{Float32}}, ids, J)
    Threads.@threads for i in eachindex(J)
        j = J[i]; lse = zeros(Float32, length(L)); a = view(L[1], :, i)
        for w in eachindex(L)
            x = view(L[w], :, i); m, c = findmax(x); s = 0.0
            @inbounds @simd for q in eachindex(x); s += exp(x[q] - m); end
            lse[w] = m + log(s); choice[j, w] = c - 1
            j < length(ids) && (loss[j, w] = lse[w] - x[ids[j+1]+1])
        end
        margin[j] = maximum(a) - partialsort(a, 2; rev = true)
        for w in 2:length(L)
            b = view(L[w], :, i); s = 0.0; d = lse[1] - lse[w]
            @inbounds @simd for q in eachindex(a); s += exp(a[q] - lse[1]) * (a[q] - b[q] - d); end
            kl[j, w] = s
        end
    end
end

function main(which, out, nl)
    BLAS.set_num_threads(Threads.nthreads()); mkpath(out); t0 = time()
    say(s...) = (println(@sprintf("%6.0f s  ", time() - t0), s..., @sprintf("  (%.1f GB fetched, %.1f GB resident at most)", FETCHED[] / 1e9, Sys.maxrss() / 1e9)); flush(stdout))
    gg = Gguf(); m = which == "gguf" ? gg : Original(); kv = gg.g.kv; tk = Engine.Tok(gg.g)
    notes = join(map(NOTES) do (url, sum)
        b = text(url); bytes2hex(sha256(b)) == sum || error("$url is not the text of the earlier runs"); String(b)
    end, "\n")
    doc = notes * "\n# Questions about these notes\n"; spans = UnitRange{Int}[]
    for (q, a) in QUESTIONS
        occursin(a, notes) || error("the notes do not say $a")
        doc *= "\nQ: $q\nA: "; n = length(Engine.encode(tk, doc)); doc *= a; push!(spans, n+1:length(Engine.encode(tk, doc))); doc *= "\n"
    end
    ids = Engine.encode(tk, doc)
    say(which, ": the text has ", length(ids), " ids, the questions begin at ", first(spans[1]))
    texts = Pass[]; add(name, way, x) = (a = isempty(texts) ? 0 : last(texts[end].at); push!(texts, Pass(name, way, x, a+1:a+length(x))))
    if which == "gguf"
        add("llama", :native, Int32[10, 11, 12, 13])
        for w in (:native, :every); add("prompt64", w, [repeat(PROMPT64, 64); CHOSEN[1:end-1]]); end
    end
    for w in (which == "gguf" ? (:native, :cache, :every) : (:native, :every)); add("notes", w, ids); end
    M = last(texts[end].at)

    # weights ahead of the layer that needs them: its own, then its experts in 8 slices
    layers = Channel{Any}(1); slices = Channel{Any}(2)
    ahead = [Threads.@spawn(for l in 0:nl-1; put!(layers, weights(m, l)); end),
             Threads.@spawn(for l in 0:nl-1, e0 in 0:64:511
                 got = Dict{Tensor,Vector{UInt8}}()          # (the checkpoint has the gate and up rows in one tensor)
                 put!(slices, (e0, [get!(() -> fetch_rows(t, e0 * n, 64n), got, t) for (t, n, _, _) in experts(m, l)]))
             end)]
    bind(layers, ahead[1]); bind(slices, ahead[2])

    # the embeddings, and the n-gram rows of every position
    e = top(m, :embed); eb = fetch_rows(e); S = Matrix{Float32}(undef, 10240, M)
    for t in texts, (j, id) in zip(t.at, t.ids); S[:, j] = repeat(vec(decode(e, eb, Int(id), 1; threads = false)), 4); end
    P = Engine.PLE(UInt64.(kv["qwen4exp.ple.layer_multipliers"]), UInt64.(kv["qwen4exp.ple.head_offsets"]), UInt64.(kv["qwen4exp.ple.head_vocab_sizes"]),
        UInt64(kv["qwen4exp.ple.eos_token_id"]), Ptr{UInt8}(0))
    need = Dict{Int,Vector{Tuple{Int,Int}}}(); E = zeros(Float32, nl > 1 ? 2560 : 0, M)
    if nl > 1
        for t in texts, (p, j) in enumerate(t.at), (h, r) in enumerate(Engine.ple_rows(P, t.ids, p - 1)); push!(get!(need, Int(r), []), (h, j)); end
        rows = sort!(collect(keys(need))); found = 0
        for (t, first_) in table(m)
            mine = rows[searchsortedfirst(rows, first_):searchsortedlast(rows, first_ + t.R - 1)] .- first_
            for J in Iterators.partition(0:t.R-1, 8 << 20)
                w = mine[searchsortedfirst(mine, first(J)):searchsortedlast(mine, last(J))]; isempty(w) && continue
                b = fetch_rows(t, first(J), length(J))
                for r in w
                    x = vec(decode(t, b, r - first(J), 1; threads = false)); found += 1
                    for (h, j) in need[r+first_]; E[160(h-1)+1:160h, j] = x; end
                end
            end
        end
        found == length(rows) || error("$found of $(length(rows)) n-gram rows")
        say("n-gram rows: ", found)
    end

    keep = joinpath(out, "attention"); stats = open(joinpath(out, "layers.tsv"), "w")
    println(stats, join(["layer", "positions", "blocks chosen otherwise with FP16 keys", "of", "relative error of INT8 keys and values: median", "99%", "largest",
        "of FP16 indexer keys as well: median", "99%", "largest", "of attending to every position: median", "99%", "largest"], '\t'))
    for l in 0:nl-1
        W = take!(layers)
        l == 1 && for t in texts; ngram!(view(S, :, t.at), E[:, t.at], W); end
        z, g = mix(S, W[:a_norm], W[:a_down], W[:a_up], W[:a_inj]); y = Matrix{Float32}(undef, 2560, M)
        for t in texts
            zt = z[:, t.at]
            if !is_attention(l)
                y[:, t.at] = recurrent(zt, W, m isa Original ? (h -> h ÷ 3) : (h -> h % 16)); continue
            end
            qg = W[:q]' * zt; k = W[:k]' * zt; v = W[:v]' * zt; ix = W[:index]' * zt
            none = Vector{Nothing}(nothing, length(t.at))
            sel = t.way == :every ? none : select(ix, W[:iq_norm], W[:ik_norm], t.way == :cache)
            a = attend(qg, k, v, W, sel, t.way == :cache)
            if t.name == "notes" && t.way == :native        # the same inputs in the other ways
                J = 2052:length(t.at); s16 = select(ix, W[:iq_norm], W[:ik_norm], true)
                other = sum(length(setdiff(s16[j], sel[j])) for j in J)
                row = Any[l, length(J), other, 512length(J)]
                for b in (attend(qg, k, v, W, sel, true), attend(qg, k, v, W, s16, true), attend(qg, k, v, W, none, false))
                    r = relative(view(b, :, J), view(a, :, J)); append!(row, [@sprintf("%.3e", x) for x in (quantile_(r, 0.5), quantile_(r, 0.99), maximum(r))])
                end
                println(stats, join(row, '\t')); flush(stats)
                if which == "gguf"
                    mkpath(keep); at = [2046:2061; 2304]; n = 1:2304
                    for (nm, x) in (("k", k[:, n]), ("v", v[:, n]), ("ik", ix[513:640, n]), ("qg", qg[:, at]), ("iq", ix[1:512, at]), ("out", a[:, at]),
                                    ("sel", reduce(hcat, [sel[j] === nothing ? fill(Int32(-1), 512) : sel[j] for j in at])),
                                    ("norms", vcat(vec.(W[x] for x in (:q_norm, :k_norm, :iq_norm, :ik_norm))...)))
                        write(joinpath(keep, @sprintf("%02d-%s", l, nm)), x)
                    end
                    write(joinpath(keep, "positions"), Int32.(at .- 1))
                end
            end
            y[:, t.at] = W[:o]' * a
        end
        add!(S, y, g)
        z, g = mix(S, W[:f_norm], W[:f_down], W[:f_up], W[:f_inj])
        add!(S, moe(m, l, z, W, slices), g)
        all(isfinite, S) || error("layer $l: a value that is not finite")
        say("layer ", l, @sprintf(": rms %.4f", rms(S)))
    end
    close(stats); foreach(wait, ahead)

    # the logits, each text's ways side by side
    Z, _ = mix(S, [decode(t, fetch_rows(t)) .+ (m isa Original && k == :hc_norm) for (k, t) in ((k, top(m, k)) for k in (:hc_norm, :hc_down, :hc_up))]..., nothing)
    S = nothing; GC.gc()
    h = top(m, :head); H = decode(h, fetch_rows(h)); say("output matrix")
    result = Any["model" => which, "layers" => nl, "ids" => length(ids)]
    if which == "gguf"
        rec = reshape(collect(reinterpret(Float32, read(pipeline(IOBuffer(text(LLAMA)), `gzip -dc`)))), 248320, 4)
        L = H' * Z[:, texts[1].at]
        append!(result, ["llama.cpp's 4 x 248320 logits: largest difference" => maximum(abs, L .- rec), "llama.cpp's logits: rms difference" => rms(L .- rec),
            "llama.cpp's logits: rms" => rms(rec), "llama.cpp's choices, equal of 4" => count(j -> argmax(L[:, j]) == argmax(rec[:, j]), 1:4)])
        for t in texts[2:3]
            L = H' * Z[:, t.at[4096:4111]]; c = [argmax(view(L, :, j)) - 1 for j in 1:16]
            append!(result, ["prompt64 $(t.way): choices" => c, "prompt64 $(t.way): equal to the 16 of the cards" => count(c .== CHOSEN)])
        end
    end
    ways = filter(t -> t.name == "notes", texts); N = length(ids); nw = length(ways)
    loss = zeros(N, nw); choice = zeros(Int32, N, nw); kl = zeros(N, nw); margin = zeros(N)
    for J in Iterators.partition(1:N, 128)
        L = [H' * Z[:, t.at[J]] for t in ways]
        compare!(loss, choice, kl, margin, L, ids, J)
    end
    open(joinpath(out, "positions.tsv"), "w") do io
        println(io, join(["position"; "next id"; "margin"; ["$c $(t.way)" for t in ways for c in ("loss", "choice", "kl from native")]], '\t'))
        for j in 1:N-1
            println(io, join([j - 1, ids[j+1], @sprintf("%.4f", margin[j]), (x for w in 1:nw for x in (@sprintf("%.5f", loss[j, w]), choice[j, w], @sprintf("%.3e", kl[j, w])))...], '\t'))
        end
    end
    for (nm, J) in (("positions 0 to 2050", 1:2051), ("positions 2051 on", 2052:N-1), ("positions 2051 on, the notes alone", 2052:length(Engine.encode(tk, notes))))
        push!(result, "$nm: count" => length(J))
        for (w, t) in enumerate(ways)
            append!(result, ["$nm: loss, $(t.way)" => mean_(loss[J, w]), "$nm: next id chosen, $(t.way)" => count(j -> choice[j, w] == ids[j+1], J)])
            w == 1 && continue
            d = loss[J, w] .- loss[J, 1]
            append!(result, ["$nm: loss, $(t.way) - native" => mean_(d), "$nm: its standard error" => sqrt(sum(abs2, d .- mean_(d)) / (length(d) - 1) / length(d)),
                "$nm: same choice as native, $(t.way)" => count(choice[J, w] .== choice[J, 1]), "$nm: KL from native, $(t.way)" => mean_(kl[J, w])])
        end
    end
    for (w, t) in enumerate(ways)
        ok = [all(choice[s.-1, w] .== ids[s]) for s in spans]
        append!(result, ["answers right of $(length(spans)), $(t.way)" => count(ok), "answers wrong, $(t.way)" => [QUESTIONS[i][2] for i in findall(!, ok)]])
    end
    js(x::AbstractString) = "\"" * escape_string(x) * "\""; js(x::Real) = string(x); js(x::AbstractVector) = "[" * join(js.(x), ", ") * "]"
    open(io -> println(io, "{\n", join(["\t$(js(k)): $(js(v))" for (k, v) in result], ",\n"), "\n}"), joinpath(out, "summary.json"), "w")
    print(read(joinpath(out, "summary.json"), String)); say("done")
end
# the attention's parts without weights: the block dropped at the budget on two inputs recorded from the reference, and
# the selected and unselected attention of random values against the formulas in Float64
function parts()
    failed = 0
    check(what, ok) = (failed += !ok; println(ok ? "ok     " : "WRONG  ", what))
    # full-chain-cutoff-0 and -1 (nm-z/kernels 77e0c2a, validation/issue11/goldens): raw keys are 1 in dim 64, block 511's
    # also in dim a, block 512's in dim b; the query of head 0 has 1, 1e-9 and 0.38 in dims 64, 65 and 67
    for (a, b, dropped) in ((66, 65, 511), (65, 66, 512))
        ix = zeros(Float32, 640, 2052); ix[513+64, :] .= 1; ix[513+a, 4*511+1:4*511+4] .= 1; ix[513+b, 4*512+1:4*512+4] .= 1
        ix[[65, 66, 68], 2052] = Float32[1, 1.0f-9, 0.38f0]
        qn = ones(Float32, 128); qn[65] = 0.0234375f0
        s = select(ix, qn, ones(Float32, 128), false)
        check("the reference drops block $dropped: $(setdiff(0:512, s[2052]))", setdiff(0:512, s[2052]) == [dropped] && s[2051] === nothing)
    end
    unit(x) = Float64.(x) ./ sqrt(sum(abs2, Float64.(x)) / length(x) + 1e-6)
    turn(x, t) = (y = copy(x); for p in 0:31; a = t * 1e7^(-2p / 64); y[p+1] = x[p+1] * cos(a) - x[p+33] * sin(a); y[p+33] = x[p+33] * cos(a) + x[p+1] * sin(a); end; y)
    N = 2060; r(n, k) = (x = Vector{Float32}(undef, n * k); u = UInt32(2463534242 + n); for i in eachindex(x); u ⊻= u << 13; u ⊻= u >> 17; u ⊻= u << 5; x[i] = Float32(u / 2^32 - 0.5); end; reshape(x, n, k))
    ix = r(640, N); qg = r(12288, N); k = r(512, N); v = r(512, N); w = 1 .+ vec(r(256, 1))
    W = Dict(:q_norm => reshape(w, :, 1), :k_norm => reshape(reverse(w), :, 1)); one = ones(Float32, 128)
    sel = select(ix, one, one, false); none = Vector{Nothing}(nothing, N)
    keys_ = [turn(unit(k[257:512, i]) .* reverse(w), i - 1) for i in 1:N]
    pool = [turn(unit(sum(Float64.(ix[513:640, 4b+i]) for i in 1:4) ./ 4), 4b) for b in 0:N÷4-1]
    out = (attend(qg, k, v, W, sel, false), attend(qg, k, v, W, none, false)); h = 13
    for j in (3, 2051, 2052, 2053, 2055, 2060)
        n = j ÷ 4
        score = [sum(max(0, dot(turn(unit(ix[128i+1:128i+128, j]), j - 1), pool[b])) for i in 0:3) for b in 1:n]
        best = n > 512 ? sort(partialsortperm(score, 1:512; rev = true)) .- 1 : nothing
        check("position $(j - 1): the blocks", sel[j] == best)
        q = turn(unit(qg[512h+1:512h+256, j]) .* w, j - 1)
        for (o, ks) in zip(out, (best === nothing ? (1:j) : [[4b + i for b in best for i in 1:4]; 4n+1:j], 1:j))
            p = [dot(q, keys_[i]) / 16 for i in ks]; p = exp.(p .- maximum(p)); p ./= sum(p)
            e = sum(p[i] .* v[257:512, ks[i]] for i in eachindex(ks)) ./ (1 .+ exp.(-Float64.(qg[512h+257:512h+512, j])))
            d = maximum(abs, o[256h+1:256h+256, j] .- e) / maximum(abs, e)
            check(@sprintf("position %d, %d keys: largest difference %.1e of the largest value", j - 1, length(ks), d), d < 1e-5)
        end
    end
    exit(failed == 0 ? 0 : 1)
end
# two runs over the same text, position by position: OUT of the first against OUT of the second
function versus(a, b)
    read_(d) = (L = split.(readlines(joinpath(d, "positions.tsv")), '\t'); Dict(h => parse.(Float64, getindex.(L[2:end], i)) for (i, h) in enumerate(L[1])))
    A, B = read_(a), read_(b); A["next id"] == B["next id"] || error("the runs read different texts")
    n = length(A["next id"]); println("| Positions | Count | Loss, first | Loss, second | Difference | Its standard error | Same choice |\n|---|---|---|---|---|---|---|")
    for (nm, J) in (("0 to 2,050", 1:2051), ("2,051 on", 2052:n)), w in ("native", "every")
        x, y = A["loss $w"][J], B["loss $w"][J]; d = x .- y; m = mean_(d)
        @printf("| %s, %s | %d | %.4f | %.4f | %.4f | %.4f | %.1f%% |\n", nm, w, length(J), mean_(x), mean_(y), m, sqrt(sum(abs2, d .- m) / (length(d) - 1) / length(d)),
            100 * count(A["choice $w"][J] .== B["choice $w"][J]) / length(J))
    end
end
ARGS == ["parts"] ? parts() : ARGS[1] == "versus" ? versus(ARGS[2], ARGS[3]) : main(ARGS[1], ARGS[2], length(ARGS) > 2 ? parse(Int, ARGS[3]) : 48)
