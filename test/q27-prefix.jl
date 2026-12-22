# q27-prefix.jl: which prefix a prompt reuses, and what a slot holds after a run (qwen3.8-27b.jl, plan and settle!). The
# section is taken out of the engine's file, so this needs no card and no package.
#   julia test/q27-prefix.jl
using Test
src = read(joinpath(@__DIR__, "..", "qwen3.8-27b.jl"), String)
include_string(Main, src[findfirst("# ---- prefix reuse", src)[1]:findfirst("# ---- requests ----", src)[1]-1])
const IMS = 1                                              # the token that starts a message
HIST[] = [Hist(Int[], [Int[], Int[]])]; h = HIST[][1]
# a run as the engine does it: the state ends one position before the last token out, which was never run
function run(ids, out; nfed = length(ids) + length(out) - 1, pdone = nothing)
    u = plan(1, ids, IMS); settle!(1, ids, out, u, nfed, something(pdone, length(ids) - u.a0)); u
end
sys = [IMS, 10, 11]; user1 = [IMS, 20, 21]; think = [30, 31]; ans1 = [40, 41]; tool = [IMS, 50]; user2 = [IMS, 60]

@testset "a conversation" begin
    p1 = [sys; user1]; u = run(p1, [think; ans1])
    @test (u.a0, u.from) == (0, -1) && u.ck == 3 && u.cb == 1             # nothing held: from zero, a checkpoint before user1
    @test h.live == [p1; think; 40] && h.ck[1] == sys                     # (41, the last token out, is not in the state)
    p2 = [p1; think; ans1; tool]; u = run(p2, [42, 43])                   # the tool's answer goes on where the run ended
    @test (u.a0, u.from) == (length(p1) + 3, 0) && u.ck == length(p2) - 2 && u.cb == 2
    p3 = [p2; 42; 43; tool]; u = run(p3, [44])                            # and once more
    @test (u.a0, u.from) == (length(p2) + 1, 0) && h.ck[1] == sys
    p4 = [sys; user1; ans1; user2]; u = run(p4, [45, 46])                 # a new turn without the old thoughts: back to checkpoint 1
    @test (u.a0, u.from) == (3, 1) && h.ck[2] == Int[]                    # (checkpoint 2 was behind the thoughts)
end
@testset "what must not be reused" begin
    p = [sys; user1]; forget!(1:1); run(p, [40, 41])
    @test plan(1, [p; 40], IMS).from == 1                                 # as long as the state: a position has to run, so the checkpoint
    @test plan(1, [IMS, 10, 12, 13, 14, 15, 16], IMS).from == -1          # another system prompt
    u = run([IMS, 10, 12, 13], [40]; nfed = 0, pdone = 0)                 # stopped before its first forward was done
    @test isempty(h.live) && all(isempty, h.ck)
    run(p, [40, 41]); u = run([p; 40; tool; 51], Int[]; nfed = 0, pdone = 0)      # the same behind a run: its checkpoint stays
    @test isempty(h.live) && h.ck[1] == sys && plan(1, [p; 40; tool; 51], IMS).from == 1
    forget!(1:1); @test plan(1, p, IMS).from == -1
end
