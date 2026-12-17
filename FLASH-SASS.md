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
