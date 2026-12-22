# Mux.jl against a fake mux (a Unix socket in this process): register, a run with progress, tokens, stats
# and done, a cancel, the JSON round trip, and the cards' power states against files like the driver's. Under ten seconds.
include(joinpath(@__DIR__, "..", "Mux.jl")); using .Mux, Sockets, Test
sock = tempname() * ".sock"; srv = listen(sock)
ENV["MUX_SOCK"] = sock; ENV["MUX_SERVICE"] = "fake"
engine = Threads.@spawn Mux.serve(positions = 1000, max_new = 50, slots = 1) do r
    r.id == "r3" && Mux.cached!(r, 100)
    for p in (256, 512, length(r.ids)); Mux.idle!(r, 12.5); Mux.prefill!(r, p); sleep(0.3); end
    for t in 1:10
        Mux.cancelled(r) && break
        Mux.tokens!(r, [100 + t]); sleep(0.06)
    end
    Mux.done!(r; prefill_tps = 123.4, decode_tps = 45.6, idle_pct = 7.8, stopped = false)
end
c = accept(srv)
reg = Mux.jparse(readline(c))
@test reg["op"] == "register" && reg["service"] == "fake" && reg["kind"] == "engine" && reg["positions"] == 1000 && reg["max_new"] == 50
println(c, """{"op":"registered","ctx":900}""")
println(c, """{"op":"run","id":"r1","ids":[$(join(1:600, ','))],"max_new":10,"stop":[7],"images":[]}""")
lines = Dict{String,Any}[]
while true
    m = Mux.jparse(readline(c)); push!(lines, m)
    m["op"] == "done" && break
end
ops = [m["op"] for m in lines]
@test count(==("prefill"), ops) >= 2 && "stats" in ops
@test [m["done"] for m in lines if m["op"] == "prefill"][end] == 600
toks = reduce(vcat, [m["ids"] for m in lines if m["op"] == "tokens"])
@test toks == collect(101:110)
d = lines[end]
@test d["prompt"] == 600 && d["generated"] == 10 && d["prefill_tps"] ≈ 123.4 && d["idle_pct"] ≈ 7.8 && d["stopped"] == false
@test all(m -> m["decode_tps"] >= 0 && m["idle_pct"] == 12.5, filter(m -> m["op"] == "stats", lines))
# a cancel stops the run early
println(c, """{"op":"run","id":"r2","ids":[1,2,3],"max_new":10,"stop":[],"images":[]}""")
sleep(1.2); println(c, """{"op":"cancel","id":"r2"}""")
ncancel = let n = 0
    while true
        m = Mux.jparse(readline(c)); m["op"] == "tokens" && (n += length(m["ids"])); m["op"] == "done" && break
    end
    n
end
@test ncancel < 10
# a run whose first 100 prompt positions the engine holds: its prefill counts the other 500
println(c, """{"op":"run","id":"r3","ids":[$(join(1:600, ','))],"max_new":10,"stop":[],"images":[]}""")
held = Dict{String,Any}[]
while true
    m = Mux.jparse(readline(c)); push!(held, m); m["op"] == "done" && break
end
pre = filter(m -> m["op"] == "prefill", held)
@test all(m -> m["total"] == 500, pre) && pre[end]["done"] == 500 && held[end]["prompt"] == 600
@test Mux.jparse(Mux.jobj(:a => "x\"\n\\", :b => [1, 2], :c => 1.5, :d => nothing, :e => true)) ==
      Dict("a" => "x\"\n\\", "b" => [1, 2], "c" => 1.5, "d" => nothing, "e" => true)
# a mux that keeps no weights: the engine loads without it (another process: weights() blocks its thread for the answer)
w = open(`$(Base.julia_cmd()) --startup-file=no -e "include(\"$(joinpath(@__DIR__, "..", "Mux.jl"))\"); print(Mux.weights())"`)
c2 = accept(srv)
@test Mux.jparse(readline(c2)) == Dict("op" => "weights", "service" => "fake")
println(c2, """{"op":"error","message":"register refused: the first line must be a register"}"""); close(c2)
@test read(w, String) == "nothing"
# the cards' power states: a folder stands in for sysfs, and this test for the driver that moves the clocks
Mux.PCI[] = mktempdir(); card(id) = (mkpath(joinpath(Mux.PCI[], id)); id)
table(id, s) = (p = joinpath(Mux.PCI[], card(id), "pp_dpm_sclk"); write(p * ".new", s); mv(p * ".new", p; force = true))   # (whole at every read, as sysfs is)
const RX550 = [214, 551, 734, 1000, 1046, 1098, 1124, 1183]    # an RX 550's states, MHz
at(n) = join(("$(i-1): $(f)Mhz $(i - 1 == n ? "*" : "")\n" for (i, f) in enumerate(RX550)))
A, B, C = "0000:04:00.0", "0000:05:00.0", "0000:06:00.0"
Mux.level!([card(A)], "auto\n"); table(A, at(0)); @test Mux.power(A) == (force = "auto", state = 0, top = 7)
Mux.level!([A], "high\n"); table(A, at(7)); @test Mux.power(A) == (force = "high", state = 7, top = 7)
table(A, at(3)); @test Mux.power(A).state == 3                 # (forced high, and still on its way there)
table(A, "S: 19Mhz *\n0: 615Mhz\n1: 800Mhz\n2: 888Mhz\n3: 1000Mhz\n"); @test Mux.power(A) == (force = "high", state = 0, top = 3)   # deep sleep, as the driver's documentation shows it
table(A, "0: 214Mhz \n1: 551Mhz \n"); @test_throws ErrorException Mux.power(A)
next() = Mux.jparse(readline(c))["data"]                       # the run's next `dpm` event
levels(cards) = [read(Mux.levelfile(x), String) for x in cards]
idle(cards) = (Mux.level!(cards, "auto"); foreach(x -> table(x, at(0)), cards))
"Once the cards are back at auto, their clocks fall."
fall(cards) = Threads.@spawn begin
    while levels(cards) != fill("auto", length(cards)); sleep(0.01); end
    sleep(0.1); foreach(x -> table(x, at(0)), cards)
end
ENV["KERNEL_DPM_TRACE"] = "1"; Mux.SETTLE[] = 30.0; two = card.([A, B]); idle(two)
r = Mux.powered(two, "r9") do at_
    e = next(); @test e["phase"] == "before" && e["force"] == ["auto", "auto"] && e["sclk"] == [0, 0]
    at_(:launch); e = next(); @test e["phase"] == "launch" && e["force"] == ["high", "high"] && e["sclk"] == [0, 0]
    at_(:running); table(A, at(3)); sleep(0.2); foreach(x -> table(x, at(7)), two)     # (on its way up: nothing goes out until both are there)
    for _ in 1:3
        e = next(); @test e["phase"] == "running" && e["force"] == ["high", "high"] && e["sclk"] == [7, 7]
        @test e["run"] == "r9" && e["dies"] == two && e["top"] == [7, 7]
    end
    fall(two); 42
end
while (e = next(); e["phase"] == "running"); end
@test r == 42 && e["phase"] == "after" && e["force"] == ["auto", "auto"] && e["sclk"] == [0, 0]
Mux.SETTLE[] = 0.2; idle(two)                                  # a card that does not follow shows, and a run that fails leaves none forced high
@test_throws ErrorException Mux.powered(two, "r9") do at_
    next(); at_(:launch); next(); table(A, at(7)); at_(:running); e = next()
    @test e["phase"] == "running" && e["sclk"] == [7, 0]; error("kernel fault")
end
while (e = next(); e["phase"] == "running"); end
@test levels(two) == ["auto", "auto"] && e["phase"] == "after" && e["sclk"] == [7, 0]
rm(joinpath(Mux.PCI[], A, "pp_dpm_sclk")); Mux.powered(at_ -> nothing, [A], "r9"); @test haskey(next(), "error") && haskey(next(), "error")
ENV["KERNEL_DPM_TRACE"] = ""; Mux.powered(at_ -> (at_(:launch); at_(:running)), two, "r9"); Mux.emit("last"); @test next() == Dict()   # not asked for: no readings
close(c); wait(engine); rm(sock)
