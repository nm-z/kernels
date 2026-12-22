# The loader of qwen3.8-27b.jl under the real mux, host memory in place of the cards: 2 GB of disk and of memory.
JOBS += q27-weights
q27-weights: mux $(B)/qwen3.8-27b.gguf
	$(JULIA) -t 4 test/q27-weights.jl $(PROGRAMS)/mux $(B)/qwen3.8-27b.gguf
