# Flash-SASS measurements

[FlashNext replaced the C and SASS engine](https://github.com/nm-z/kernels/commit/d6b4bf1631fa02afdecebdf5f1398b0561e598c0)
on October 25, 2026. Use the linked revisions to recover the tools and raw
records for the six-die runs. Their timing, layouts and numeric results apply
to those images only.

## Per-token timing

The [schema 2 trace format](https://github.com/nm-z/kernels/blob/dbd465d/docs/phase-trace.md)
splits the device timeline into dispatch, operation bodies, exchange and PLE
waits, barriers and publication. Phase zero is recorded. Host callbacks and
staging have their own clock. Start with a single die and position in a
reconciliation report, then use the causal bounds to compare dies.
Summing their overlapping intervals overstates latency.

The [six-die capture set](https://github.com/nm-z/kernels/tree/dbd465d/validation/issue13/schema2-c250e88)
has commands, manifests, raw samples and a checksum file. Run `sha256sum -c SHA256SUMS`
inside that directory. The one-CTA and sixteen-CTA spot checks added 17.14%
and 20.86% respectively to steady delivery time. Both layouts reproduced the
ordinary image's output tokens. The [lifecycle index](https://github.com/nm-z/kernels/blob/dbd465d/validation/issue13/schema2-c250e88/reconciliation-lifecycle-current/index.json)
distinguishes the eight trace-producing cases from two rejected inputs.

## Readiness across tokens and reloads

The [router](https://github.com/nm-z/kernels/blob/00e0981/kern/phase/router.lua#L26-L32)
and [shared expert](https://github.com/nm-z/kernels/blob/00e0981/kern/phase/shared.lua#L28-L34)
both multiply the token number by 98 with full-width shifts and additions.
The [phase plan](https://github.com/nm-z/kernels/blob/00e0981/kern/phase/plan.h#L229)
puts router layers in slots 1–48 and shared layers in 50–97. A stride of 49
let a shared completion satisfy the following token's router wait.

The [PLE table](https://github.com/nm-z/kernels/blob/00e0981/kern/engine.c#L1075-L1085)
outlives a library reload. Before launching readers, the host counts collisions,
clears the ready words from the resume position to the end and issues a release
fence. A fresh request ID alone could match the previous library's first request.

The [v39 comparisons](https://github.com/nm-z/kernels/blob/00e0981/validation/astra-2026-10-21/exchange-determinism/completion-audit.md)
cover the combined repairs. The [per-die trace](https://github.com/nm-z/kernels/blob/00e0981/validation/astra-2026-10-21/exchange-determinism/v39-exchanges/exchange-summary.md)
separates producer skew from publication and polling. Replicating eight stages
cut peer acquires from 354 to 338 per token per die, but throughput fell from
31.49 to 30.16 tokens/s on the matched 64-input, 128-output run.

## Concurrent requests

The current [FlashNext scheduler](https://github.com/nm-z/flashnext/blob/44af5c1/flashnext.jl#L12373-L12464)
gives each decoding chat a slot, then gives unused positions in a round to
a prompt. Snapshots and recurrent state belong to the selected sequence.
Set `FLASHNEXT_NSEQ` on the engine and [`FLASHD_CONCURRENT`](https://github.com/nm-z/kernels/blob/27c62b2/kern/flashd.c#L148-L158)
on the frontend to match. Both limits matter.

The [four-chat run](https://github.com/nm-z/flashnext/blob/44af5c1/PLAN.md#L1096-L1112)
matched all four serial answers in 1.85 seconds together versus 2.48 seconds
serially. Only sequence zero had the full 262,144-position context. The other
three had 16,384 positions each. The [older C slot design](https://github.com/nm-z/kernels/blob/d47a059/SEQUENCES.md)
divided one position budget and used a different scheduler.

## Disk-backed PLE failures

In the [disk reader](https://github.com/nm-z/kernels/blob/3b4a12a/kern/ple_io.h),
positive short reads advance the offset and an interrupt retries the read.
EOF or another error leaves the unread tail untouched. The
[engine](https://github.com/nm-z/kernels/blob/3b4a12a/kern/engine.c#L489-L520)
publishes a failure sentinel for a failed row. The [error protocol](https://github.com/nm-z/kernels/blob/3b4a12a/PLE_IO.md)
describes the corresponding device and request states.

FlashNext [checks tensor extents](https://github.com/nm-z/flashnext/blob/44af5c1/flashnext.jl#L98-L133)
when loading a full model and [addresses the mapped PLE rows](https://github.com/nm-z/flashnext/blob/44af5c1/flashnext.jl#L1796-L1847)
directly. The old zero-fill path was specific to `FLASH_PLE_DISK`.

## Sparse attention and request reuse

The old [whole-model acceptance map](https://github.com/nm-z/kernels/blob/6144f41/validation/issue9/ACCEPTANCE.md)
distinguishes a nine-position run with a one-block budget from the 512-block
experiment. The former exercised all 48 layers and both KV placements.
The large-depth component captures used synthetic history. The full
2,055-position scalar reference reached a durable checkpoint at position 1,248.

Two independent failures in this engine matter when interpreting the runs.

- [Paired reuse](https://github.com/nm-z/kernels/blob/6144f41/validation/issue9/whole-model-3902787/README.md#L122-L129)
  changed recurrent and logit hashes after 14 passing requests. Scalar mode
  passed 16 in that run. One later clean matrix could not establish repeatability.
- [The scalar B512 run](https://github.com/nm-z/kernels/blob/6144f41/validation/issue9/whole-model-e2ff58f/README.md#L154-L191)
  faulted on die 4. The 1,057 completed positions came from die 0. The
  [bounded phase recorder](https://github.com/nm-z/kernels/blob/6144f41/validation/issue110/README.md)
  preserves the last observed dispatch, which can precede a fault.

The [FlashNext production runs](https://github.com/nm-z/flashnext/blob/44af5c1/PLAN.md#L1127-L1142)
selected 512 of 544 blocks on all dies at 2,176 tokens. At 4,096 input tokens
the 16 output IDs matched the sparse reference. Dense attention diverged
on the third output. This comparison does not measure checkpoint quality.

## Reproducing the cutoff tie

The [pinned external fixtures](https://github.com/nm-z/kernels/tree/77e0c2a/validation/issue11/goldens)
exercise the [scalar reference](https://github.com/nm-z/kernels/blob/77e0c2a/kern/qsa_oracle.c#L1167-L1208).
In `full-chain-cutoff-0.npz`, IDs 511 and 512 have adjacent FP32 scores
1.9828645 and 1.9828646. Division by the FP32 representation of √128 rounds
both to 0.17526212. The selected final ID changes from 512 to 511 under
the lower-ID tie rule. Reversing the scores in the second fixture keeps 511.
Positive scaling preserves exact order but can introduce floating-point ties.

The `flashnext.jl` in this repository does not divide.
`julia test/flashnext-cutoff.jl` runs its indexer kernels on the processor
with both inputs. The scores have the recorded bits, and the dropped block is
511 in the first and 512 in the second, as in the pinned reference. The kept block has the larger score in exact arithmetic,
by 8.5e-8. Dividing would drop 512 in both.

The reference's own scores do not tie on these inputs. It ran with FP32 keys
and got 0.17525652 and 0.17525654. Where a merge happens also depends on the
backend: PyTorch 2.10.0 [divides on a processor](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp#L188-L200)
and [multiplies by the reciprocal on CUDA](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu#L36-L53).

For equal scores `torch.topk` [guarantees no order](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/_torch_docs.py#L11450-L11452).
Its [CUDA kernel](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/TensorTopK.cu#L134-L172)
takes the lower index first, as `flashnext.jl` does. Its [processor code](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/TopKImpl.h#L64-L69)
uses `nth_element`. In the pinned `index-2052.npz`, 42 of 513 blocks score
zero, and the reference dropped block 149 where the lower-ID rule drops 512.

`flashnext.jl` averages, normalizes and rotates a block's keys in FP32 and
stores them as FP16. The reference casts the average back to the type of the raw keys
before the norm. In the [layer 3 replay](https://github.com/nm-z/kernels/blob/767c351/validation/issue22/review-20261021-original-layer3/indexer-cutoff-n2053/replay/n2053-indexer-replay.json)
the largest error of a scaled score against FP64 was 2.7e-5 with an FP16 store
and 3.0e-4 with the reference's casts to BF16. Every variant chose the same
512 blocks.

The [four-position logit comparison](https://github.com/nm-z/kernels/blob/77e0c2a/validation/issue11/independent/comparison/versus-historical-candidate.json)
failed the declared limits. Maximum absolute error was 1.808 against 0.10
and normalized RMS was 0.0928 against 0.01. The reference used the same
quantized model. Its [capture provenance](https://github.com/nm-z/kernels/blob/77e0c2a/validation/issue11/independent/README.md)
does not establish original-checkpoint equivalence.

## Checking the 512-block boundary

The [layer 3 fixture](https://github.com/nm-z/kernels/tree/767c351/validation/issue22/review-20261021-original-layer3/indexer-cutoff-n2053)
uses original BF16 indexer weights and synthetic hidden vectors. Its 2,053
positions form 513 complete blocks and one trailing token. Both the capture
and the independent FP64 replay exclude block 364 and keep token 2052.
Compare the sets of selected IDs, since one file stores them in block order
and the other in score order.

To replay the frozen inputs from revision `767c351`, build `make -C kern qsa_quality`
and pass `--replay CAPTURE_DIR 2053 2053 512 1e-6 OUTPUT_JSON`. Use the
fixture's `indexer-capture` directory and a new output filename. The reference
ID stream has SHA-256 `34e5dd03799e0bcb44d6495d1f95f1cd31e7a57295d1154131a4ef694de63153`.
This check isolates the indexer. The [full-model protocol](https://github.com/nm-z/kernels/blob/767c351/MODEL_QUALITY.md)
also needs teacher-forced logits and held-out inputs.

## An attention layer past the budget

In the `flashnext.jl` of this repository, stages `a` and `b` [select blocks](https://github.com/nm-z/kernels/blob/3715325d1b91d2477219749c5baf7e624806032c/flashnext.jl#L2126-L2142)
from position 2,051 on. The persistent kernels of stage `b1`, which `--serve`
uses, [attend to every position](https://github.com/nm-z/kernels/blob/3715325d1b91d2477219749c5baf7e624806032c/flashnext.jl#L4555-L4590)
at any length, and nothing refuses a longer context. The Float64 reference
behind `--check` does the same.

`julia test/flashnext-layer.jl` runs a whole attention layer of stage `a` on a
processor, from the raw projections on, and compares it with the pinned
reference in Float64. On random projections at positions 2,046 to 2,060:

| Compared | Result |
| --- | --- |
| Blocks selected at the ten positions from 2,051 on | all 5,120 the reference's |
| Output, with the engine's cache given to the reference | off by at most 2.4e-7 |
| Output, against the reference without INT8 and FP16 | off by at most 6.8e-3 |
| Cached keys against the reference's, rounded the same way | 2 of 1,055,232 one step apart |

On a real text's projections of layer 3, at positions 2,045 to 2,060 and 2,303,
all 5,632 blocks are the reference's as well. The output is off by at most
1.9e-7 with the same cache and 4.4e-3 without.

Those two keys lie on the boundary between two INT8 steps. Give the reference
the engine's cache when you compare outputs, or they add 1e-5 to 7e-5.

The indexer weights of the Q2_0 GGUF are the original checkpoint's: at
revisions `ed59f92` and `de4b8e4` the projections are equal bit for bit in all
12 attention layers, and the norms equal the checkpoint's 1 + w. The
conversion changes a selection only through the activations.

## Decode depth

The original 36, 28 and 19 tokens/s note lacks a reproducible executable
identity. Its implied increase from 3,100 to 8,000 tokens was 16.92 ms/token.
The [matched runs](https://github.com/nm-z/kernels/blob/39a6f2b/DECODE_INVESTIGATION.md)
did not reproduce it.

| KV placement | 3,100 tokens | 8,000 tokens | Increase |
| --- | ---: | ---: | ---: |
| Host | 35.011 ms | 35.350 ms | 0.340 ms |
| VRAM | 31.924 ms | 32.330 ms | 0.406 ms |

Each value is the median of five per-run means for 128 steady decode
intervals, with tracing enabled. The untraced series had different clocks.
At revision `39a6f2b`, run these commands inside `validation/issue10` to
verify the archive and recalculate each median from the raw intervals.

```sh
jq -r 'to_entries[] | .value.sha256 + "  " + .key' IDENTITIES.json | sha256sum --strict --quiet -c -
gzip -dc traced.json.gz | jq -c '
	.runs | group_by(.placement,.depth)[]
	| [.[0].placement, .[0].depth, (map(.intervals_ns | add / length / 1000000) | sort | .[2])]'
```

The [inventory](https://github.com/nm-z/kernels/blob/39a6f2b/validation/issue10/acceptance.json)
records capacity skips at 65,000 and 262,000 tokens and the remaining
provenance gaps. Component counters cannot attribute a full-model slowdown.

## Matching two engine runs

The [two-core runner](https://github.com/nm-z/kernels/blob/0f99c0a/BENCHMARK.md)
takes separate host-KV and VRAM-KV sockets. Record the loaded executable,
library, cubin, model shards, exact token IDs, output reference and launch
settings for each. Join the trace to the same request ID. A missing host
clock boundary carries zero as a sentinel, so exclude it from elapsed-time
calculations. Collect hardware counters separately from throughput.

The [integration record](https://github.com/nm-z/kernels/tree/0f99c0a/validation/issue14/20261018-resume)
covers request metadata and trace parsing. The older depth series predates
this runner and cannot validate its missing GPU campaign.

## Hyper-connection phases

The [16-work-unit proposal](https://github.com/nm-z/kernels/blob/0bd36c5/validation/issue53/README.md)
kept all 90 generated IDs on the four fixed prompts. In the
[recorded comparison](https://github.com/nm-z/kernels/blob/0bd36c5/validation/issue53/gates/live-summary.json)
the largest phase sum fell from 9.0819 to 8.4960 ms/token. Every candidate
sample exceeded 4 ms. Short-context decode averaged 36.32 tokens/s against
the 38 tokens/s requirement. The performance gates failed, so the candidate
is preserved for reference only.

## Decode candidates

The [comparison helper](https://github.com/nm-z/kernels/blob/ebddd59/validation/issue82/decode_ab.c)
accepts different cubin paths for two runs against the same library.
It checks the socket peer and restores the previous image. Its
`--test-connect` option checks the timeout on a private socket.

[The recorded comparison](https://github.com/nm-z/kernels/pull/118)
of overlapping PLE and MoE work yielded 40.20 tokens/s against 39.99 after
restoring the baseline. Changing the activation load policy instead yielded
38.91 against 40.33 and was reverted. The
[72-attempt record](https://github.com/nm-z/kernels/blob/00e0981/validation/astra-2026-10-21/RUNS.md)
retains the unsuccessful paths and their measurement conditions.
