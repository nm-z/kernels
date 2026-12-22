# the kernel of qwen3.8-27b.jl compiles for the V340 dies, and whether its instructions are those of master
JOBS += q27-isa
q27-isa:
	mkdir -p $(B)/master/codex/julia
	git fetch -q --depth 1 origin master
	git show FETCH_HEAD:qwen3.8-27b.jl > $(B)/master/qwen3.8-27b.jl
	git show FETCH_HEAD:codex/julia/Mux.jl > $(B)/master/codex/julia/Mux.jl
	julia --project=env/amd -e 'using Pkg; Pkg.instantiate()'
	$(JULIA) --project=env/amd test/q27-isa.jl $(PROGRAMS)/q27-gfx900.s $(B)/master/qwen3.8-27b.jl
