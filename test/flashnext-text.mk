# the attention of flashnext-text.jl alone, and an attention layer of flashnext.jl against its reference; no weights
TESTS += flashnext-text-parts flashnext-layer
flashnext-text-parts:
	$(JULIA) -t auto test/flashnext-text.jl parts
flashnext-layer:
	$(JULIA) test/flashnext-layer.jl

# the whole model on a long text: streams 66 and 360 GB of public weights
MEASURES += flashnext-text-gguf flashnext-text-original
flashnext-text-gguf flashnext-text-original: flashnext-text-%:
	$(JULIA) -t auto test/flashnext-text.jl $* $(OUT)

# four layers of the GGUF to the last step, before a change of flashnext-text.jl takes the hours of a whole run
MEASURES += flashnext-text-trial
flashnext-text-trial:
	$(JULIA) -t auto test/flashnext-text.jl gguf $(OUT) 4
