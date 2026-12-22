# card.jl: an engine of mux with no model, to try codex/cmd/dpm on any amdgpu card. It takes the real card through a request's
# power states with Mux.powered, as an engine does, but submits no kernel: it reports a prompt of PREFILL s (8) and
# answers for 6 s with token ids out of the middle of the prompt. A service.yaml for it needs a tokenizer (gguf), KERNEL_DPM_TRACE=1 in env, and
#   command: [julia, codex/julia/test/card.jl, "0000:04:00.0"]        (the cards' PCI addresses)
include(joinpath(@__DIR__, "..", "Mux.jl")); using .Mux
const PREFILL = parse(Float64, get(ENV, "PREFILL", "8"))
Mux.level!(ARGS, "auto")
Mux.serve(positions = 262144, max_new = 200, slots = 1) do r
    Mux.idle!(r, 100.0); P = length(r.ids); n = 0
    Mux.powered(ARGS, r.id) do at
        at(:launch); at(:running)
        t = time(); while (s = time() - t) < PREFILL && !Mux.cancelled(r); Mux.prefill!(r, floor(Int, P * s / PREFILL)); sleep(0.05); end
        while n < r.max_new && !Mux.cancelled(r); sleep(0.03); Mux.tokens!(r, [r.ids[P÷2+n%30]]); n += 1; end
    end
    Mux.done!(r; prefill_tps = P / PREFILL, decode_tps = 33.0, idle_pct = 100.0, stopped = false)
end
