# Every test that needs no card: make check. Each push runs it on GitHub, with one job for each word of JOBS.
# A new test is a file test/NAME.mk with the line TESTS += NAME and the rule of NAME. With JOBS += NAME in its place, for
# a test that takes minutes, it gets a job of its own. So no two branches change the same line. New Go tests need nothing.
# It takes go, julia 1.13, curl, jq, a C compiler and a systemd user session.
JOBS = go race tests
TESTS = mux mux-jl flashnext-cutoff gpuq-cuda
# Runs of hours that are started by hand (MEASURES += NAME) and write their results into $(OUT), the artifact of the run:
#   gh workflow run measure.yml -R nm-z/kernels --ref BRANCH -f target=NAME
MEASURES =

B = build
# What lies here after a run is kept for a week, as the artifact programs-JOB.
PROGRAMS = $(B)/programs
OUT = $(B)/out
JULIA = julia --startup-file=no
GET = curl -fsSL --retry 5 --max-time 300
HF = https://huggingface.co

.DEFAULT_GOAL = check
include $(sort $(wildcard test/*.mk))

.PHONY: check jobs measures $(JOBS) $(TESTS) $(MEASURES)
.DELETE_ON_ERROR:
check: $(JOBS)
tests: $(TESTS)
jobs:
	@printf '%s\n' $(JOBS) | jq -Rnc '[inputs]'
measures:
	@printf '%s\n' $(MEASURES)

# ---- the tests ----
# go test counts a test that skips itself as passed; here it fails the target.
race: FLAGS = -race
go race: $(B)/qwen3.8-27b.gguf $(B)/lfm3-1.7b.gguf
	@log='$(abspath $(B)/$@.log)'; cd codex; \
	export MUX_TEST_GGUF='$(abspath $(B)/qwen3.8-27b.gguf)' MUX_TEST_LFM3_GGUF='$(abspath $(B)/lfm3-1.7b.gguf)'; \
	go test -count=1 -timeout 8m -v $(FLAGS) ./... > "$$log" 2>&1 || { cat "$$log"; exit 1; }; \
	grep '^ok ' "$$log"; echo "$$(grep -c '^--- PASS' "$$log") tests passed"; \
	if grep -A3 -E '^ *--- SKIP' "$$log"; then echo 'These tests did not run.'; exit 1; fi

# mux as the machines install it. go version -m PROGRAM shows the commit it was built from.
mux:
	@mkdir -p $(PROGRAMS)
	cd codex && go build -buildvcs=true -o '$(abspath $(PROGRAMS))/mux' ./cmd/mux
	go version -m $(PROGRAMS)/mux | grep 'vcs\.'

# Mux.jl against a fake mux
mux-jl:
	$(JULIA) codex/julia/test/runtests.jl

# the indexer kernels of flashnext.jl on a processor
flashnext-cutoff:
	$(JULIA) test/flashnext-cutoff.jl

# the program that the job on a card runs
gpuq-cuda: $(PROGRAMS)/gpuq-cuda

# ---- what the tests are run with ----
CUDART = cuda_cudart-linux-x86_64-12.9.79-archive
$(PROGRAMS)/gpuq-cuda: test/gpuq-cuda.c $(B)/get/$(CUDART).tar.xz
	$(call sum,1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99,$(word 2,$^))
	@mkdir -p $(@D)
	tar -xf $(B)/get/$(CUDART).tar.xz -C $(B)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(B)/$(CUDART)/include $< -L$(B)/$(CUDART)/lib/stubs -lcuda -o $@

# The metadata and the tensor table of the served GGUF, without its 19.5 GB of tensors.
$(B)/qwen3.8-27b.gguf: $(B)/get/qwen3.8-27b-860659a.gguf
	$(call sum,742e921a2e44cdd931f42ab0bcf282a5b3adc9a1512ee2dfc0b879b8b4989d68,$<)
	cp $< $@
# The LFM3 tokenizer, made from the vendor's files as the served one is.
$(B)/lfm3-1.7b.gguf: test/lfm3-gguf.jl $(B)/get/lfm3-f72dfe9/tokenizer.json $(B)/get/lfm3-f72dfe9/chat_template.jinja
	$(call sum,7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701,$(word 2,$^))
	$(call sum,9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094,$(word 3,$^))
	$(JULIA) $< $(B)/get/lfm3-f72dfe9 $@

# ---- downloads ----
# GitHub keeps $(B)/get between runs, and a file that is there is not fetched again: a new version needs a new name.
# The rule that uses a download checks its sum, so one from an earlier run is checked too: $(call sum,SHA-256,FILE)
sum = @echo '$(1)  $(2)' | sha256sum -c
# $(call fetch,URL,more words for curl)
define fetch
@mkdir -p $(@D)
$(GET) $(2) -o $@ '$(1)'
endef
$(B)/get/$(CUDART).tar.xz:
	$(call fetch,https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/$(@F))
$(B)/get/qwen3.8-27b-860659a.gguf:
	$(call fetch,$(HF)/mradermacher/Qwen3.8-27B-GGUF/resolve/860659a596e879987cee91b4c43ae605796f3ef8/Qwen3.8-27B.Q5_K_M.gguf,-r 0-10995422)
LFM3 = $(HF)/LiquidAI/LFM3-1.7B/resolve/f72dfe953f534820b0cbbbff63b003fd2d43ced5
$(B)/get/lfm3-f72dfe9/tokenizer.json:
	$(call fetch,$(LFM3)/$(@F))
$(B)/get/lfm3-f72dfe9/chat_template.jinja:
	$(call fetch,$(LFM3)/$(@F))
