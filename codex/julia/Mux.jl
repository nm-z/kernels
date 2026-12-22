# Mux.jl: a Julia engine's side of the mux protocol (../PROTOCOL.md). The engine registers with
# the mux on this host and runs what it is sent; this module does the socket, the JSON lines and the
# live numbers, so an engine only turns token ids into token ids:
#
#   include("Mux.jl"); using .Mux
#   Mux.serve(positions = 262144, max_new = 8192, slots = 1) do r     # r::Mux.Run, in its own task
#       ... run r.ids (stop at r.stop, at most r.max_new new tokens) ...
#       Mux.cached!(r, n)                # the prompt's first n positions are already in the state (not run)
#       Mux.prefill!(r, done)            # prompt positions run so far (rate-limited here)
#       Mux.tokens!(r, ids)              # new token ids, as they are made
#       Mux.idle!(r, pct)                # the idle % of the run so far, measured by the engine
#       Mux.cancelled(r) && ...          # the client went: stop early
#       Mux.done!(r; prefill_tps, decode_tps, idle_pct, stopped)   # the engine's measured values
#   end
#
# The live prefill and decode tok/s mux streams while a run goes are measured here from when the
# engine reports progress and tokens; the final ones are the engine's own. serve returns when mux
# closes the connection (it stops the service's process then anyway).
module Mux
using Sockets, Printf

# ---- JSON: the flat objects of the protocol (numbers, strings, bools, null, arrays, objects) ----
jstr(s) = (io = IOBuffer(); print(io, '"'); for c in s
    c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") : c == '\n' ? print(io, "\\n") :
    c < ' ' ? @printf(io, "\\u%04x", UInt32(c)) : print(io, c)
end; print(io, '"'); String(take!(io)))
jval(v::AbstractString) = jstr(v)
jval(v::Bool) = v ? "true" : "false"
jval(v::Integer) = string(v)
jval(v::AbstractFloat) = isfinite(v) ? @sprintf("%.6g", v) : "null"
jval(::Nothing) = "null"
jval(v::AbstractVector) = "[" * join(jval.(v), ",") * "]"
jobj(ps::Pair...) = "{" * join((jstr(String(k)) * ":" * jval(v) for (k, v) in ps), ",") * "}"

function jparse(s::AbstractString)
    i = Ref(firstindex(s))
    ws() = while i[] <= ncodeunits(s) && s[i[]] in (' ', '\t', '\n', '\r'); i[] = nextind(s, i[]); end
    function val()
        ws(); c = s[i[]]
        if c == '{'
            d = Dict{String,Any}(); i[] += 1; ws()
            s[i[]] == '}' && (i[] += 1; return d)
            while true
                ws(); k = val(); ws(); s[i[]] == ':' || error("json: ':' expected"); i[] += 1
                d[k] = val(); ws()
                s[i[]] == ',' ? (i[] += 1) : s[i[]] == '}' ? (i[] += 1; return d) : error("json: ',' or '}' expected")
            end
        elseif c == '['
            a = Any[]; i[] += 1; ws()
            s[i[]] == ']' && (i[] += 1; return a)
            while true
                push!(a, val()); ws()
                s[i[]] == ',' ? (i[] += 1) : s[i[]] == ']' ? (i[] += 1; return a) : error("json: ',' or ']' expected")
            end
        elseif c == '"'
            io = IOBuffer(); i[] += 1
            while (c = s[i[]]) != '"'
                if c == '\\'
                    i[] += 1; e = s[i[]]
                    if e == 'u'
                        print(io, Char(parse(UInt16, s[i[]+1:i[]+4]; base = 16))); i[] += 4
                    else
                        print(io, e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e)
                    end
                else
                    print(io, c)
                end
                i[] = nextind(s, i[])
            end
            i[] += 1; return String(take!(io))
        elseif startswith(SubString(s, i[]), "true"); i[] += 4; return true
        elseif startswith(SubString(s, i[]), "false"); i[] += 5; return false
        elseif startswith(SubString(s, i[]), "null"); i[] += 4; return nothing
        else
            j = i[]; while i[] <= ncodeunits(s) && s[i[]] in "+-0123456789.eE"; i[] += 1; end
            t = s[j:i[]-1]; return occursin(r"[.eE]", t) ? parse(Float64, t) : parse(Int, t)
        end
    end
    val()
end

# ---- a run ----
mutable struct Run
    id::String
    ids::Vector{Int}               # the prompt
    max_new::Int
    stop::Vector{Int}
    images::Vector{Any}            # [{img, at}]
    conn::Any
    t0::Float64                    # when the run arrived
    tpre::Float64                  # when the last prompt position ran (0: not yet)
    tfirst::Float64                # when the first token came
    prefilled::Int
    ntok::Int
    tsent::Float64                 # when stats last went out
    stopflag::Threads.Atomic{Bool}
    finished::Bool
    idle::Float64                  # the engine's live idle % of the run so far (NaN: not measured yet)
    cached::Int                    # prompt positions the engine already holds (not run: prefill's total leaves them out)
end
ptotal(r::Run) = length(r.ids) - r.cached
struct Conn
    io::IO
    lk::ReentrantLock
end
send(c::Conn, line) = lock(c.lk) do
    write(c.io, line, '\n'); flush(c.io)
end
send(r::Run, line) = send(r.conn, line)
const CONN = Ref{Any}(nothing)                             # this process's connection, once registered

"""
    emit(event, data::Pair...)

Publish a change observers should see (mux streams it as `service.event` on /v1/events and `mux events`): e.g.
`Mux.emit("govern", :die => 2, :temp => 79.5, :paused => true)`. Before the service registers it is dropped.
"""
function emit(event::AbstractString, data::Pair...)
    c = CONN[]; c === nothing && return
    try send(c, "{\"op\":\"event\",\"event\":" * jstr(event) * ",\"data\":" * jobj(data...) * "}") catch end
    nothing
end

"The prompt's first `n` positions are already in the engine's state (call before `prefill!`); mux reports them as cached."
cached!(r::Run, n::Integer) = (r.cached = clamp(n, 0, length(r.ids)); nothing)
"Prompt positions run so far (`done` of the run's `length(r.ids)` less those cached)."
function prefill!(r::Run, done::Integer)
    now = time(); total = ptotal(r); done = min(done, total)
    done <= r.prefilled && return
    r.prefilled = done
    done == total && (r.tpre = now)
    if done == total || now - r.tsent >= 0.25
        send(r, jobj(:op => "prefill", :id => r.id, :done => done, :total => total)); stats!(r, now)
    end
end
"New token ids, as the engine makes them."
function tokens!(r::Run, ids)
    isempty(ids) && return
    now = time()
    r.prefilled < ptotal(r) && prefill!(r, ptotal(r))
    r.ntok == 0 && (r.tfirst = now)
    r.ntok += length(ids)
    send(r, jobj(:op => "tokens", :id => r.id, :ids => collect(Int, ids)))
    now - r.tsent >= 0.25 && stats!(r, now)
end
function stats!(r::Run, now = time())
    tp = r.tpre > 0 ? r.tpre : now
    ptps = r.prefilled / max(tp - r.t0, 1e-6)
    dtps = r.ntok > 1 ? (r.ntok - 1) / max(now - r.tfirst, 1e-6) : 0.0
    send(r, jobj(:op => "stats", :id => r.id, :prefill_tps => ptps, :decode_tps => dtps, :idle_pct => r.idle)); r.tsent = now
end
"Whether the client went (stop early, then call done!)."
cancelled(r::Run) = r.stopflag[]
"The engine's idle % of the run so far (goes out with the next stats line)."
idle!(r::Run, pct::Real) = (r.idle = Float64(pct); nothing)
"The run's end, with the engine's measured values."
function done!(r::Run; prefill_tps, decode_tps, idle_pct, stopped::Bool)
    r.finished && return
    r.prefilled < ptotal(r) && prefill!(r, ptotal(r))
    stats!(r)
    send(r, jobj(:op => "done", :id => r.id, :prompt => length(r.ids), :generated => r.ntok,
        :prefill_tps => Float64(prefill_tps), :decode_tps => Float64(decode_tps), :idle_pct => Float64(idle_pct), :stopped => stopped))
    r.finished = true
end
fail!(r::Run, msg) = (r.finished || send(r, jobj(:op => "error", :id => r.id, :message => msg)); r.finished = true)

# ---- the cards' power states (PROTOCOL.md, "Request power measurements") ----
# A card is its PCI address ("0000:04:00.0"); the files are amdgpu's (docs.kernel.org/gpu/amdgpu/thermal.html).
const PCI = Ref("/sys/bus/pci/devices")
levelfile(card) = joinpath(PCI[], card, "power_dpm_force_performance_level")
"Set the cards' performance level, `auto` or `high`. A card that does not take it shows in what `power` reads back."
level!(cards, level) = foreach(c -> try write(levelfile(c), level) catch end, cards)
"""
    power(card)

The level the driver reports, the graphics clock's active state and its highest one. State 0 is the lowest; a clock in
deep sleep, which the driver lists as `S:`, counts as 0.
"""
function power(card)
	force = String(strip(read(levelfile(card), String))); state = -1; top = -1
	for line in eachline(joinpath(PCI[], card, "pp_dpm_sclk"))
		m = match(r"^\s*(S|\d+):[^*]*(\*?)", line); m === nothing && continue
		n = m[1] == "S" ? 0 : parse(Int, m[1]); top = max(top, n)
		m[2] == "*" && (state = n)
	end
	state < 0 && error("$card: pp_dpm_sclk marks no active state")
	(; force, state, top)
end
const SETTLE = Ref(5.0)                                    # s a clock gets to reach its state (an RX 550: 0.3 s up, 1.2 s down)
"""
    powered(f, cards, run = nothing; high = true)

`f(at)` with the cards forced high, and back at auto however it ends (`high = false` leaves the level alone). `f` calls
`at(:launch)` right before it submits its first kernel and `at(:running)` once all are submitted. With `KERNEL_DPM_TRACE=1`
in the environment and a mux run's id, the cards' readings go out as that run's `dpm` events.
"""
function powered(f, cards, run = nothing; high::Bool = true)
	trace = run !== nothing && get(ENV, "KERNEL_DPM_TRACE", "") == "1"
	over = Threads.Atomic{Bool}(false); watch = nothing
	function reading(phase, reached = p -> true)          # what the cards read once each has reached its state, or when the time for it is up
		try
			t = time(); ps = power.(cards)
			while !all(reached, ps) && time() - t < SETTLE[] && !(phase == :running && over[])
				sleep(0.05); ps = power.(cards)
			end
			emit("dpm", :run => run, :phase => String(phase), :dies => collect(cards), :force => [p.force for p in ps],
				:sclk => [p.state for p in ps], :top => [p.top for p in ps])
		catch e
			emit("dpm", :run => run, :phase => String(phase), :error => sprint(showerror, e))
		end
	end
	function at(phase)
		trace || return
		phase == :running || return reading(phase)
		watch = Threads.@spawn begin
			reading(:running, p -> p.state == p.top)
			while !over[]
				sleep(0.2); over[] || reading(:running)
			end
		end
		nothing
	end
	trace && reading(:before)
	try
		high && level!(cards, "high")
		f(at)
	finally
		over[] = true
		try
			watch === nothing || wait(watch)
		finally
			high && level!(cards, "auto")
		end
		trace && reading(:after, p -> p.force == "auto" && p.state == 0)
	end
end

"""
    serve(f; positions, max_new, slots = 1, vision = false, encode = nothing)

Connect to `ENV["MUX_SOCK"]` as service `ENV["MUX_SERVICE"]`, register, and run `f(r::Run)` for
each run (at most `slots` at once). `encode(img, bytes) -> positions` handles image encoding when
`vision`. Returns mux's configured context window when the connection closes.
"""
function serve(f; positions::Integer, max_new::Integer, slots::Integer = 1, vision::Bool = false, encode = nothing)
    sock = ENV["MUX_SOCK"]; ep = ENV["MUX_SERVICE"]
    c = Conn(connect(sock), ReentrantLock()); CONN[] = c
    send(c, jobj(:op => "register", :service => ep, :kind => "engine", :positions => positions, :max_new => max_new, :slots => slots, :vision => vision))
    ctx = 0; runs = Dict{String,Run}(); free = Base.Semaphore(slots)
    while !eof(c.io)
        m = jparse(readline(c.io)); op = m["op"]
        if op == "registered"
            ctx = m["ctx"]; @info "mux: registered as $ep, context $ctx"
        elseif op == "run"
            r = Run(m["id"], Int.(m["ids"]), m["max_new"], Int.(m["stop"]), get(m, "images", Any[]), c,
                    time(), 0.0, 0.0, 0, 0, 0.0, Threads.Atomic{Bool}(false), false, NaN, 0)
            runs[r.id] = r
            Threads.@spawn begin
                Base.acquire(free)
                try
                    f(r)
                    r.finished || fail!(r, "the engine ended the run without done")
                catch e
                    fail!(r, sprint(showerror, e))
                finally
                    Base.release(free); delete!(runs, r.id)
                end
            end
        elseif op == "cancel"
            r = get(runs, m["id"], nothing); r === nothing || (r.stopflag[] = true)
        elseif op == "image"
            vision && encode !== nothing || error("mux sent an image to an engine without vision")
            n = encode(m["img"], base64decode_(m["bytes"]))
            send(c, jobj(:op => "image", :img => m["img"], :tokens => n))
        end
    end
    ctx
end
"""
    serve_embed(f; dims, max_batch, device, slots = 1)

An embed service's side: register, then answer each run's `texts` with `f(texts)`, one vector of `dims`
numbers a text, in order. Up to `slots` runs go at once, each in its own task (so `f` must be safe to call
from several at once; a service with slots > 1 orders the work itself).
"""
function serve_embed(f; dims::Integer, max_batch::Integer, device::AbstractString, slots::Integer = 1)
    c = Conn(connect(ENV["MUX_SOCK"]), ReentrantLock()); ep = ENV["MUX_SERVICE"]; CONN[] = c
    send(c, jobj(:op => "register", :service => ep, :kind => "embed", :dims => dims, :max_batch => max_batch, :device => device, :slots => slots))
    while !eof(c.io)
        m = jparse(readline(c.io)); op = m["op"]
        if op == "registered"
            @info "mux: registered as $ep, $dims numbers a vector, $slots runs at once"
        elseif op == "error"
            error("mux refused $ep: ", get(m, "message", ""))
        elseif op == "run"
            id = m["id"]; texts = String.(m["texts"])
            Threads.@spawn try
                vs = f(texts); io = IOBuffer()
                print(io, "{\"op\":\"vectors\",\"id\":", jstr(id), ",\"vectors\":[")
                for (i, v) in enumerate(vs)
                    i > 1 && print(io, ','); print(io, '[')
                    for (j, x) in enumerate(v)
                        j > 1 && print(io, ','); print(io, isfinite(x) ? x : 0.0f0)
                    end
                    print(io, ']')
                end
                print(io, "]}"); send(c, String(take!(io)))
            catch e
                send(c, jobj(:op => "error", :id => id, :message => sprint(showerror, e)))
            end
        end
    end
end
# ---- weights that outlive the engine (PROTOCOL.md): mux keeps a descriptor of each piece of memory they lie in ----
# A raw blocking socket: a descriptor travels beside its line (SCM_RIGHTS), which a libuv stream can't send.
struct Segment
    on::String; bytes::Int; sum::String                    # where it lies, its size, the engine's checksum of its contents
end
struct Weights
    s::Cint; lk::ReentrantLock
    held::Dict{String,Segment}                             # what mux keeps for this service, by key
end
syserr(what) = error(what, ": ", Libc.strerror(Libc.errno()))
function sendline(s, line, fd)
    b = Vector{UInt8}(line * "\n"); o = 0
    while o < length(b)
        iov = UInt64[UInt64(pointer(b, o + 1)), length(b) - o]; ctl = UInt64[20, 1 | UInt64(1) << 32, fd % UInt32]   # cmsghdr: length, SOL_SOCKET, SCM_RIGHTS
        n = GC.@preserve b iov ctl begin
            h = UInt64[0, 0, UInt64(pointer(iov)), 1, fd < 0 ? 0 : UInt64(pointer(ctl)), fd < 0 ? 0 : 24, 0]          # msghdr
            ccall(:sendmsg, Cssize_t, (Cint, Ptr{UInt64}, Cint), s, h, 0x4000)                                       # MSG_NOSIGNAL
        end
        n < 0 && Libc.errno() == Libc.EINTR && continue
        n < 0 && syserr("mux: weights")
        o += n; fd = -1
    end
end
function readline_fd(s)
    line = UInt8[]; b = Vector{UInt8}(undef, 1 << 16); fd = -1
    while isempty(line) || line[end] != UInt8('\n')
        iov = UInt64[UInt64(pointer(b)), length(b)]; ctl = zeros(UInt64, 3)
        n = GC.@preserve b iov ctl begin
            h = UInt64[0, 0, UInt64(pointer(iov)), 1, UInt64(pointer(ctl)), 24, 0]
            ccall(:recvmsg, Cssize_t, (Cint, Ptr{UInt64}, Cint), s, h, 0x40000000)                                   # MSG_CMSG_CLOEXEC
        end
        n < 0 && Libc.errno() == Libc.EINTR && continue
        n < 0 && syserr("mux: weights")
        ctl[1] == 20 && (fd = Int(ctl[3] % Int32))
        n == 0 && error("mux: weights: the connection closed")
        append!(line, view(b, 1:n))
    end
    jparse(String(line)), fd
end
function ask(w::Weights, line, fd = -1)
    lock(w.lk) do
        sendline(w.s, line, fd); m, d = readline_fd(w.s)
        m["op"] == "error" && error("mux: weights: ", m["message"])
        m, d
    end
end
function held!(w::Weights, m)
    empty!(w.held)
    for g in m["segments"]; w.held[g["key"]] = Segment(g["on"], g["bytes"], g["sum"]); end
    w
end
"""
    weights() -> Weights, or nothing

What mux keeps of this service's weights from its process before this one (`.held`, by key). Nothing without a mux,
or with one that keeps none: the engine loads into its own memory then. Close it once the weights are placed.
"""
function weights()
    haskey(ENV, "MUX_SOCK") && haskey(ENV, "MUX_SERVICE") || return nothing
    s = ccall(:socket, Cint, (Cint, Cint, Cint), 1, 1 | 0x80000, 0); s < 0 && syserr("mux: socket")
    a = zeros(UInt8, 110); a[1] = 1; p = codeunits(ENV["MUX_SOCK"]); length(p) < 108 || error("MUX_SOCK: more than 107 bytes"); copyto!(a, 3, p)
    ccall(:connect, Cint, (Cint, Ptr{UInt8}, Cuint), s, a, length(a)) == 0 || syserr("mux: $(ENV["MUX_SOCK"])")
    w = Weights(s, ReentrantLock(), Dict{String,Segment}())
    sendline(s, jobj(:op => "weights", :service => ENV["MUX_SERVICE"]), -1)
    m, _ = readline_fd(s)
    m["op"] == "weights" && return held!(w, m)
    @warn "mux keeps no weights: $(get(m, "message", ""))"; close(w)
end
"Let mux drop every segment whose key is not in `keys`; `w.held` is then what it still keeps."
keep!(w::Weights, keys) = (held!(w, ask(w, jobj(:op => "keep", :keys => collect(String, keys)))[1]))
"A descriptor of the segment `key` (the caller closes it, once mapped)."
function segment(w::Weights, key)
    _, fd = ask(w, jobj(:op => "segment", :key => key)); fd < 0 && error("mux: weights: no descriptor came for $key"); fd
end
"Give mux a descriptor of the filled segment `key` to keep (the caller still closes its own)."
put!(w::Weights, key, fd; on, sum) = (ask(w, jobj(:op => "put", :key => key, :on => on, :sum => sum), fd); nothing)
Base.close(w::Weights) = (closefd(w.s); nothing)
closefd(fd) = ccall(:close, Cint, (Cint,), fd)

function base64decode_(s)
    v(c) = c in 'A':'Z' ? c - 'A' : c in 'a':'z' ? c - 'a' + 26 : c in '0':'9' ? c - '0' + 52 : c in "+-" ? 62 : 63
    out = UInt8[]; acc = UInt32(0); bits = 0
    for c in s
        c in "=\n\r " && continue
        acc = (acc << 6) | UInt32(v(c)); bits += 6
        bits >= 8 && (bits -= 8; push!(out, UInt8((acc >> bits) & 0xff)))
    end
    out
end

end
