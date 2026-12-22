# q27-weights.jl: the weights of qwen3.8-27b.jl outlive the engine: mux keeps them, and the next engine maps them.
# On a processor: the loader is the engine's own, taken out of qwen3.8-27b.jl as it stands, its two dies are host
# memory (HostDie, a memfd where a card has a dma-buf), and mux is the real one.
#   make q27-weights, or julia -t 4 test/q27-weights.jl MUX HEADER.gguf [DIR]
# MUX: the mux binary. HEADER.gguf: the start of the served file, its metadata and tensor table (the Makefile gets it).
# DIR gets a sparse file of the model's size with made-up contents for two layers, the MTP layer and the vocabulary
# rows of two dies, 2 GB, and is removed.
module Engine
using Libdl, Mmap, Printf, SHA
struct HIPDevice end; struct ROCArray{T,N} end             # (named in the loader's methods for a card)
include(joinpath(@__DIR__, "..", "codex", "julia", "Mux.jl"))
const NAMES = Set([:GF32, :GBLK, :GT, :GGUF, :rowbytes, :nrows, :gguf, :rowview, :NCH, :DMat, :repack!, :NE, :DK, :ND, :QKVD, :MTPL, :isrec,
    :NR, :NFU, :KVROW, :NWG, :MAXCTX, :Seg, :place!, :part, :f32s!, :whole, :DLayer, :ffnunits, :load_layer, :DRest, :load_rest, :HostDie, :diename,
    :usedie, :freemem, :newmem, :mapmem, :words, :fill_words!, :checksum, :Plan, :contentid, :put_segment, :Die, :balr, :plans, :load_engine, :cards])
defname(x) = x isa Symbol ? x : !(x isa Expr) ? nothing : x.head == :macrocall ? defname(x.args[end]) : x.head == :struct ? defname(x.args[2]) :
    x.head in (:function, :(=), :const, :call, :where, :(::), :tuple) && !isempty(x.args) ? defname(x.args[1]) : nothing
let path = joinpath(@__DIR__, "..", "qwen3.8-27b.jl"), found = Set{Symbol}()
    for x in Meta.parseall(read(path, String); filename = path).args
        n = defname(x); n in NAMES && (push!(found, n); Core.eval(@__MODULE__, x))
    end
    found == NAMES || error("$path defines no $(join(setdiff(NAMES, found), ", "))")
end
const LAYERS = (0, 3)                                      # one DeltaNet layer, one attention layer
const DIES = [HostDie(0), HostDie(1)]
end

# ---- the engine mux starts: load, compare every segment with the file, register ----
if get(ARGS, 1, "") == "engine"
    dir, path = ENV["Q27_DIR"], ENV["Q27_MODEL"]
    # the free memory of a die, as a card reports it: what mux keeps is not free
    total = parse(Int, read("$dir/memory", String))
    H = Engine.Mux.weights(); on = [(h.on, h.bytes) for h in values(H.held)]; close(H)
    @eval Engine freemem(dv::HostDie) = $total - sum((b for (o, b) in $on if o == diename(dv)); init = 0)
    t = @elapsed (dies, g) = Base.invokelatest(Engine.load_engine, path, Engine.DIES; layers = Engine.LAYERS)
    P = Engine.plans(g, Engine.contentid(path), Engine.DIES, Engine.LAYERS, dies[1].R)
    bad = 0
    for (D, Q) in zip(dies, P), (i, p) in enumerate(Q)
        base = i <= length(D.L) ? D.L[i].gate.W : D.rest.mtp.gate.W                # what lies first in the segment
        S = Engine.Seg(0, p.n); p.lay(S)
        global bad += S.buf != unsafe_wrap(Array, Ptr{UInt8}(base), p.n)
    end
    open(io -> println(io, "R ", dies[1].R, " bad ", bad, " seconds ", round(t, digits = 2)), "$dir/loads", "a")
    Engine.Mux.serve(r -> Engine.Mux.fail!(r, "no kernels here"); positions = 1000, max_new = 1)
    exit()
end

# ---- the test ----
using Printf
const MUX, HEADER = abspath(ARGS[1]), ARGS[2]
const DIR = mktempdir(length(ARGS) > 2 ? ARGS[3] : tempdir())
const MODEL = "$DIR/model.gguf"
function makemodel()
    cp(HEADER, MODEL); chmod(MODEL, 0o644)
    full = 0
    open(MODEL, "r+") do io                                # (gguf maps the file: its size first)
        truncate(io, 20 * 10^9)
    end
    g = Engine.gguf(MODEL); noise = UInt8[(x = i * 0x9e3779b97f4a7c15; (x ⊻ (x >> 29)) >> 32 & 0xff) for i in UInt64(1):UInt64(7340033)]
    open(MODEL, "r+") do io
        for (name, t) in g.t
            full = max(full, t.off + Engine.nrows(t) * Engine.rowbytes(t))
            any(l -> startswith(name, "blk.$l."), (Engine.LAYERS..., 64)) || !startswith(name, "blk.") || continue
            n = Engine.rowbytes(t) * (Engine.nrows(t) == Engine.NV ? Engine.VPD * length(Engine.DIES) : Engine.nrows(t))
            seek(io, t.off); k = t.off % length(noise)
            while n > 0
                m = min(n, length(noise) - k); write(io, view(noise, k+1:k+m)); n -= m; k = 0
            end
        end
        truncate(io, full)
    end
end
mux(args...) = read(`$MUX $args -f $DIR/mux.yaml`, String)
service() = Engine.Mux.jparse(mux("ps", "-local", "-json"))["data"][1]
kept() = (w = get(service(), "weights", nothing); w === nothing ? 0 : w["segments"])
function until(f, what, secs = 90)
    t0 = time()
    while !f(); time() - t0 < secs || error("no $what within $secs s; the engine's log:\n", read("$DIR/state/mux/w.log", String)); sleep(0.05); end
end
loads() = isfile("$DIR/loads") ? countlines("$DIR/loads") : 0
memfds(pid) = [f for f in readdir("/proc/$pid/fd"; join = true) if islink(f) && startswith(try readlink(f) catch; "" end, "/memfd:weights")]
failed = 0
# the load after `what`: how many of its segments mux had kept, and whether each segment is what the file says
function check(what, n0, want)
    until(() -> loads() == n0 + 1 && service()["state"] == "up", what)
    l = split(readlines("$DIR/loads")[end])
    log = filter(startswith("weights resident"), readlines("$DIR/state/mux/w.log"))[end]
    m = match(r"\((\d+) of (\d+) segments kept", log); got = (R = parse(Int, l[2]), kept = parse(Int, m[1]), of = parse(Int, m[2]))
    ok = got == want && l[4] == "0" && kept() == want.of && length(memfds(PID)) == want.of
    global failed += !ok
    println(ok ? "ok    " : "WRONG ", what, ": ", got, ", ", l[4], " segments unlike the file, ", l[6], " s", ok ? "" : ", expected $want; mux keeps $(kept()), $(length(memfds(PID))) descriptors")
end

makemodel()
# The free memory a die that makes the engine's own reckoning (balr) go where this test wants it, whatever the slots and
# buffers take by now: TOTAL for 3 units; CLOSE below it, where 2 or fewer would be the choice anew and 3 still fit with
# half the spare memory; and FEW, where 3 do not fit any more.
const G = Engine.gguf(MODEL); const FREE = Ref(0)
Core.eval(Engine, :(freemem(::HostDie) = $FREE[]))
units(total, spare) = (FREE[] = total; Engine.balr(G, Engine.DIES, Dict{String,Engine.Mux.Segment}(), spare << 20))
const TOTAL = first(t for t in (6<<30):(32<<20):(16<<30) if units(t, 512) == 3)
const CLOSE = first(t for t in TOTAL:-(32<<20):0 if units(t, 512) < 3 && units(t, 256) == 3)
const FEW = first(t for t in CLOSE:-(32<<20):0 if units(t, 256) < 3); const R = units(FEW, 512)
memory(b) = write("$DIR/memory", string(b)); memory(TOTAL)
mkpath("$DIR/services/w")
port = let s = Engine.Mux.Sockets.listen(Engine.Mux.Sockets.localhost, 0); p = Engine.Mux.Sockets.getsockname(s)[2]; close(s); Int(p); end
write("$DIR/mux.yaml", "listen: 127.0.0.1:$port\nsocket: $DIR/s.sock\nservices_dir: $DIR/services\nservices:\n  w: {up: true}\n")
write("$DIR/services/w/service.yaml", """
kind: engine
gguf: $MODEL
ctx: 1000
command: [$(joinpath(Sys.BINDIR, "julia")), --startup-file=no, -t, "$(Threads.nthreads())", $(abspath(@__FILE__)), engine]
env: {Q27_DIR: $DIR, Q27_MODEL: $MODEL}
""")
const P = run(pipeline(addenv(`$MUX serve -f $DIR/mux.yaml`, "MUX_SUPERVISOR" => "plain", "XDG_STATE_HOME" => "$DIR/state"), stdout = "$DIR/mux.log", stderr = "$DIR/mux.log"), wait = false)
const PID = getpid(P)
crash() = (pid = service()["pid"]; ccall(:kill, Cint, (Cint, Cint), pid, 9); pid)
const N = (length(Engine.LAYERS) + 1) * length(Engine.DIES)
try
    until(() -> Engine.Mux.jparse(mux("ps", "-local", "-json"))["data"] !== nothing, "mux")
    until(() -> kept() >= 2, "kept segment")
    pid = crash(); until(() -> service()["pid"] != pid, "end of the engine"); k = kept()
    0 < k < N || error("the engine was to end halfway: $k of $N segments")
    check("an engine killed after $k segments, the next", 0, (R = 3, kept = k, of = N))
    crash(); check("an engine killed after its load, the next", 1, (R = 3, kept = N, of = N))
    mux("restart", "w"); check("mux restart", 2, (R = 3, kept = N, of = N))
    memory(CLOSE); mux("restart", "w")
    check("less memory a die, where $(units(CLOSE, 512)) units would be the choice anew", 3, (R = 3, kept = N, of = N))
    memory(FEW); mux("restart", "w")
    check("a changed layout: only its layers are read again", 4, (R = R, kept = length(Engine.DIES), of = N))
    f = memfds(PID)[1]; open(io -> (seek(io, 4096); write(io, zeros(UInt8, 4096))), f, "r+")
    mux("restart", "w"); check("a kept segment with other contents, as after a card's reset", 5, (R = R, kept = N - 1, of = N))
    touch(MODEL); mux("restart", "w"); check("a changed file", 6, (R = R, kept = 0, of = N))
    mux("down", "w"); until(() -> service()["state"] == "down", "down")
    n = length(memfds(PID)); global failed += n != 0 || kept() != 0
    println(n == 0 ? "ok    " : "WRONG ", "mux down: ", n, " descriptors left")
    mux("up", "w"); check("mux up after it", 7, (R = R, kept = 0, of = N))
finally
    kill(P); wait(P); rm(DIR; recursive = true)
end
exit(failed == 0 ? 0 : 1)
