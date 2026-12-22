# flashnext-cutoff.jl: which block flashnext.jl drops when 513 completed blocks compete for the 512 places, on the two
# recorded inputs whose last two scores are neighbouring Float32 values. It takes the indexer kernels out of
# flashnext.jl as they stand and runs them on the processor: no card, no CUDA.jl, no model.
#   julia test/flashnext-cutoff.jl [flashnext.jl]
# The inputs and the reference's choice are full-chain-cutoff-0.npz and -1.npz of
#   https://github.com/nm-z/kernels/tree/77e0c2a/validation/issue11/goldens
# (sha256 3ffb7e25.. and 8e8edda1..), made with modeling_qwen4_exp.py of Transformers 8498ed4 (blob 946f5fd) and
# PyTorch 2.10.0. That file divides the score by sqrt(128) before topk, and torch.topk promises no order among equal
# values. The engine does not divide: a positive factor cannot reorder scores, but its rounding can make two equal.

include("cta.jl")

# ---- the recorded inputs ----
const D, NT, NV = 128, 2052, 513
# raw keys: dim 64 is 1 at every position; block 511 also has dim a, block 512 dim b. The query: head 0 has 1 at dim 64,
# 1e-9 at dim 65 and 0.38 at dim 67, so the block with dim 65 is better by one Float32 step.
rawkey(d, t, a, b) = Float32(d == 64 || (d == a && t ÷ 4 == 511) || (d == b && t ÷ 4 == 512))
query(d) = d == 64 ? 1.0f0 : d == 65 ? 1.0f-9 : d == 67 ? 0.38f0 : 0.0f0
const QNORM = Float32[d == 64 ? 0.0234375 : 1 for d in 0:D-1]
const KNORM = ones(Float32, D)

function scores(a, b)
    iq, ring, score = zeros(Float32, 4D), zeros(Float32, 4D), zeros(Float32, NV)
    pool = zeros(UInt8, 2D * NV)
    ix = [d < 4D ? (d < D ? query(d) : 0.0f0) : rawkey(d - 4D, t, a, b) for d in 0:5D-1, t in 0:NT-1]
    rope = Engine.rope_table(NT)
    GC.@preserve iq ring score pool ix rope begin
        p = map(pointer, (; iq, ring, score, pool, ix, rope))
        prep(t) = Engine.k_idx_prep!(p.iq, p.ring, p.pool, p.ix + 20D * t, pointer(QNORM), pointer(KNORM), p.rope + 256t,
                                     p.rope + 256max(t - 3, 0), Int32(t), Engine.EPS)
        # CTA 5 keeps and pools the key of every position; CTAs 1 .. 4, the query heads, matter at the last one only
        Engine.launch(threads = D, blocks = 5) do
            for t in (Engine.blockIdx().x == 5 ? (0:NT-1) : (NT-1:NT-1))
                prep(t); Engine.again()
            end
        end
        Engine.launch(() -> Engine.k_idx_score!(p.score, p.iq, p.pool, Int32(NV)); threads = 256, blocks = cld(NV, 256))
    end
    score, reinterpret(Float16, pool)
end
function dropped(score)
    sel = fill(Int32(-1), 512); n = length(score)
    GC.@preserve sel score Engine.launch(() -> Engine.k_idx_select!(pointer(sel), pointer(score), Int32(n), Int32(512)); threads = 1024, blocks = 1)
    allunique(sel) && issorted(sel) && sel[1] >= 0 && sel[end] < n || error("the selection is not 512 of the $n blocks in ascending order")
    setdiff(0:n-1, sel)
end

failed = 0
function check(what, got, want)
    global failed += got != want
    println(got == want ? "ok    " : "WRONG ", what, ": ", got, got == want ? "" : ", expected $want")
end
bits(x) = string(reinterpret(UInt32, x); base = 16)

Engine.take_from(isempty(ARGS) ? joinpath(@__DIR__, "..", "flashnext.jl") : ARGS[1],
    (:k_idx_prep!, :k_idx_score!, :k_idx_select!, :rope_table, :EPS))
# (block 511's and 512's extra dim, their recorded unscaled scores, the block the reference dropped)
for (i, a, b, s511, s512, ref) in ((0, 66, 65, "3ffdce81", "3ffdce82", 511), (1, 65, 66, "3ffdce82", "3ffdce81", 512))
    s, pool = Base.invokelatest(scores, a, b)
    f = "full-chain-cutoff-$i"
    check("$f scores of blocks 511 and 512", bits.(s[512:513]), [s511, s512])
    check("$f pooled keys at dim 64 of blocks 510 to 512", pool[64 .+ D .* (510:512) .+ 1], Float16[11.31, 8, 8])
    check("$f blocks scored above both", count(>(max(s[512], s[513])), s), 511)
    check("$f block dropped, as the reference does", Base.invokelatest(dropped, s), [ref])
    # what dividing would do to these scores: a tie, which the lower block wins whichever is better
    check("$f block dropped after a division by sqrt(128)", Base.invokelatest(dropped, s ./ sqrt(128.0f0)), [512])
end
check("517 equal scores, blocks dropped", Base.invokelatest(dropped, fill(sqrt(2.0f0), 517)), 512:516)
exit(failed == 0 ? 0 : 1)
