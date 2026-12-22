# The checks of qwen3.6-35b-a3b.jl without a card.
#   make qwen36            the kernel on a processor, on small weights: plain, MTP and DFlash2 against each other
#   make qwen36-gfx1101    compiles the three modes for the RX 7700 XT and looks at their grid barrier
#   make qwen36-whole-1    the whole model on a processor against llama.cpp, and qwen36-whole-2 with another prompt:
#                          15 GB over the network, 17 GB on the disk. Not for each push: measure.yml starts them.
JOBS += qwen36 qwen36-gfx1101
MEASURES += qwen36-whole-1 qwen36-whole-2
Q36 = $(B)/qwen36
Q36GET = $(B)/get/qwen36-1
Q36SRC = test/qwen36-cpu.jl qwen3.6-35b-a3b.jl
Q36TARGET = $(HF)/chtisgit/Qwen3.6-35B-A3B-2Bit-GSQ-hybrid-GGUF/resolve/34a912bde355affe80eb1af654475a6fe9feff5f/Qwen3.6-35B-A3B-GSQ-hybrid.gguf
Q36MTP = $(HF)/tomngdev/MTP-Qwen3.6-35B-A3B-GGUF/resolve/180800540ccfee763ff15f4150dfa446237d203b/mtp-Q8_0.gguf
Q36DFLASH2 = $(HF)/aminya/Qwen3.6-35B-A3B-DFlash2-GGUF/resolve/1e26e3499d865b9d2fc55e019d65b3f0e8ab6846/Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf

# $(call q36run,WEIGHTS,THREADS): one run of the check. What it prints goes to the log of the job in both cases. The kernel
# file packs weights below HOME.
define q36run
@mkdir -p $(@D); s=$$(date +%s); HOME='$(abspath $(@D))/home' timeout 1500 $(JULIA) -t $(2) test/qwen36-cpu.jl --model $(1)/target.gguf $(ARGS) \
	> $(@:.ok=.txt) 2>&1; r=$$?; echo "$(@F:.ok=): exit $$r after $$(( $$(date +%s) - s )) s"; cat $(@:.ok=.txt); [ $$r = 0 ] && touch $@
endef

# ---- small weights ----
Q36CHECKS = plain reverse one-group own mtp mtp-forced mtp-reverse mtp-own dflash2 dflash2-forced dflash2-reverse dflash2-own
qwen36: $(Q36CHECKS:%=$(Q36)/%.ok)
$(Q36GET)/weights.ok: test/qwen36-slice.jl
	$(JULIA) $< $(@D)
	touch $@
$(Q36CHECKS:%=$(Q36)/%.ok): $(Q36GET)/weights.ok $(Q36SRC)
	$(call q36run,$(Q36GET),2)
# The first run of each file packs its weights, and the others find them.
$(filter-out $(Q36)/plain.ok,$(Q36CHECKS:%=$(Q36)/%.ok)): $(Q36)/plain.ok
$(Q36)/mtp-forced.ok $(Q36)/mtp-reverse.ok $(Q36)/mtp-own.ok: $(Q36)/mtp.ok
$(Q36)/dflash2-forced.ok $(Q36)/dflash2-reverse.ok $(Q36)/dflash2-own.ok: $(Q36)/dflash2.ok

# 40 tokens take the forced drafts through every number of accepted tokens, 1 to 8.
Q36SAME = --layers 4 --against $(Q36)/plain.tokens
Q36M = --spec mtp --draft $(Q36GET)/mtp.gguf $(Q36SAME)
Q36D = --spec dflash2 --draft $(Q36GET)/dflash2.gguf $(Q36SAME)
$(Q36)/plain.ok: ARGS = --layers 4 --tokens 40 --save $(Q36)/plain.tokens
$(Q36)/reverse.ok: ARGS = $(Q36SAME) --tokens 40 --reverse
$(Q36)/one-group.ok: ARGS = $(Q36SAME) --tokens 40 --groups 1
$(Q36)/own.ok: ARGS = $(Q36SAME) --tokens 3 --own
$(Q36)/mtp.ok: ARGS = $(Q36M) --tokens 12
$(Q36)/mtp-forced.ok: ARGS = $(Q36M) --tokens 40 --force
$(Q36)/mtp-reverse.ok: ARGS = $(Q36M) --tokens 40 --force --reverse
$(Q36)/mtp-own.ok: ARGS = $(Q36M) --tokens 3 --own
$(Q36)/dflash2.ok: ARGS = $(Q36D) --tokens 12
$(Q36)/dflash2-forced.ok: ARGS = $(Q36D) --tokens 40 --force
$(Q36)/dflash2-reverse.ok: ARGS = $(Q36D) --tokens 40 --force --reverse
$(Q36)/dflash2-own.ok: ARGS = $(Q36D) --tokens 4 --own

# ---- the object for the card ----
# The headers of the three files are real and the weights are holes: compilation reads names, types and sizes.
Q36X = $(B)/qwen36-gfx1101
OBJDUMP = $(firstword $(wildcard /opt/rocm/llvm/bin/llvm-objdump /usr/bin/llvm-objdump-2* /usr/bin/llvm-objdump-1[89]) llvm-objdump)
qwen36-gfx1101: $(Q36X)/none.ok $(Q36X)/mtp.ok $(Q36X)/dflash2.ok
$(Q36X)/target.gguf: SIZE = 12217776832
$(Q36X)/target.gguf: URL = $(Q36TARGET)
$(Q36X)/mtp.gguf $(Q36X)/none.gguf: SIZE = 1990649728
$(Q36X)/mtp.gguf $(Q36X)/none.gguf: URL = $(Q36MTP)
$(Q36X)/dflash2.gguf: SIZE = 570468544
$(Q36X)/dflash2.gguf: URL = $(Q36DFLASH2)
$(Q36X)/target.gguf $(Q36X)/mtp.gguf $(Q36X)/none.gguf $(Q36X)/dflash2.gguf:
	@mkdir -p $(@D)
	$(GET) -r 0-11534335 -o $@ $(URL)
	truncate -s $(SIZE) $@
$(Q36X)/packages.ok: env/amd/Project.toml env/amd/Manifest.toml
	@mkdir -p $(@D)
	$(JULIA) --project=env/amd -e 'using Pkg; Pkg.instantiate(); using AMDGPU'
	touch $@
$(Q36X)/%.ok: $(Q36X)/target.gguf $(Q36X)/%.gguf $(Q36X)/packages.ok qwen3.6-35b-a3b.jl
	QWEN36_COMPILE_GFX1101=1 QWEN36_CACHE=$(@D)/$* $(JULIA) --project=env/amd qwen3.6-35b-a3b.jl --compile --ctx 128 \
		--spec $* --model $(@D)/target.gguf --draft-file $(@D)/$*.gguf
	$(OBJDUMP) -d --mcpu=gfx1101 $(@D)/$*/*.hsaco > $(@D)/$*.s
	@echo "$*: $$(cat $(@D)/$*/*.hsaco | wc -c) bytes, ds_gws_barrier $$(grep -c ds_gws_barrier $(@D)/$*.s)," \
		"hidden_multigrid_sync_arg $$(grep -c -a hidden_multigrid_sync_arg $(@D)/$*/*.hsaco), s_sleep $$(grep -c s_sleep $(@D)/$*.s)," \
		"global_atomic_add $$(grep -c global_atomic_add $(@D)/$*.s)"
	! grep -q ds_gws $(@D)/$*.s
	grep -q -a hidden_multigrid_sync_arg $(@D)/$*/*.hsaco
	touch $@

# ---- the whole model ----
Q36W = $(B)/qwen36-whole
LLAMA = https://github.com/ggml-org/llama.cpp/releases/download/b11390/llama-b11390-bin-ubuntu-x64.tar.gz
qwen36-whole-1: PROMPT = 1, 2, 3, 4,
qwen36-whole-2: PROMPT = The three primary colors are red, yellow and
qwen36-whole-1 qwen36-whole-2: $(Q36W)/mtp.ok $(Q36W)/dflash2.ok
	@mkdir -p $(OUT); cp $(Q36W)/*.txt $(Q36W)/*.json $(Q36W)/*.json.log $(OUT); df -h $(Q36W); free -m | head -2

# A runner of GitHub has 40 GB of tools that nothing here uses.
$(Q36W)/room.ok:
	@mkdir -p $(@D)
	@[ -z "$$GITHUB_ACTIONS" ] || sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc; df -h $(@D); free -m | head -2; nproc
	@touch $@
$(Q36W)/target.gguf: URL = $(Q36TARGET)
$(Q36W)/mtp.gguf: URL = $(Q36MTP)
$(Q36W)/dflash2.gguf: URL = $(Q36DFLASH2)
$(Q36W)/target.gguf $(Q36W)/mtp.gguf $(Q36W)/dflash2.gguf: $(Q36W)/room.ok
	$(GET) --retry-all-errors --max-time 1200 -C - -o $@ $(URL)
$(Q36W)/llama/ok:
	@mkdir -p $(@D)
	$(GET) $(LLAMA) | tar xz --strip-components=1 -C $(@D)
	touch $@

# The answers of llama.cpp, one server after the other; those with a draft say how many of its tokens were accepted.
define q36ask
@$(Q36W)/llama/llama-server -m $(Q36W)/target.gguf -c 512 -np 1 --no-warmup --host 127.0.0.1 --port 8099 $(1) > $@.log 2>&1 & pid=$$!; \
	for i in $$(seq 300); do curl -sf http://127.0.0.1:8099/health > /dev/null && break; kill -0 $$pid 2> /dev/null || break; sleep 1; done; \
	jq -n --arg p '$(PROMPT)' '{prompt:$$p,n_predict:32,temperature:0,n_probs:10,return_tokens:true,cache_prompt:false}' \
		| curl -sf -m 600 http://127.0.0.1:8099/completion -d @- > $@; r=$$?; kill $$pid; wait $$pid; \
	[ $$r = 0 ] && jq -c '{answer:"$(@F)",tokens,timings}' $@ || { echo "$(@F): no answer"; tail -20 $@.log; exit 1; }
endef
$(Q36W)/plain.json: $(Q36W)/target.gguf $(Q36W)/llama/ok
	$(call q36ask,)
$(Q36W)/mtp.json: $(Q36W)/plain.json $(Q36W)/mtp.gguf
	-$(call q36ask,-md $(Q36W)/mtp.gguf --spec-type draft-mtp --spec-draft-n-max 1)
$(Q36W)/dflash2.json: $(Q36W)/mtp.json $(Q36W)/dflash2.gguf
	-$(call q36ask,-md $(Q36W)/dflash2.gguf --spec-type draft-dflash --spec-draft-n-max 7)

# Packing gives the space of each source tensor back, so it comes after llama.cpp.
$(Q36W)/packed.ok: test/qwen36-pack.jl $(Q36W)/dflash2.json
	HOME='$(abspath $(@D))/home' $(JULIA) $< $(Q36W)/target.gguf
	@touch $@; df -h $(@D)
$(Q36W)/plain.ok $(Q36W)/mtp.ok $(Q36W)/dflash2.ok: $(Q36W)/packed.ok $(Q36SRC)
	$(call q36run,$(Q36W),2)
$(Q36W)/mtp.ok $(Q36W)/dflash2.ok: $(Q36W)/plain.ok
$(Q36W)/plain.ok: ARGS = --prompt '$(PROMPT)' --tokens 32 --save $(Q36W)/plain.tokens --reference $(Q36W)/plain.json
$(Q36W)/mtp.ok: ARGS = --prompt '$(PROMPT)' --tokens 32 --spec mtp --draft $(Q36W)/mtp.gguf --against $(Q36W)/plain.tokens
$(Q36W)/dflash2.ok: ARGS = --prompt '$(PROMPT)' --tokens 32 --spec dflash2 --draft $(Q36W)/dflash2.gguf --against $(Q36W)/plain.tokens
