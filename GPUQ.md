# Running measurements through GPUQ

The recorder moved to [nm-z/gpuq](https://github.com/nm-z/gpuq).
Use the installed `ssh archy gpuq` for GPU jobs. The old
`tools/gpuq` tree predates the Julia engine and is no longer shipped.
See the [Flash-SASS measurements](FLASH-SASS.md) to interpret recordings from that engine.

## Push checks

`make check` runs every test that needs no card. A push to any branch
runs it on GitHub, with one job for each word of `JOBS` in the `Makefile`:

- `go` and `race`: every Go test under `codex`, plain and with the race
  detector. The tokenizer tests get the metadata of the served Qwen3.8
  GGUF, without its tensors, and an LFM3 tokenizer that
  `test/lfm3-gguf.jl` makes from the vendor's files. A test that skips
  itself fails the run.
- `tests`: the words of `TESTS`, among them the builds of `mux` and of
  `test/gpuq-cuda.c`.

A new test is a file `test/NAME.mk`:

    TESTS += q27-prefix
    q27-prefix:
    	$(JULIA) test/q27-prefix.jl

With `JOBS +=` instead, for a test that takes minutes, it gets a job of its
own with a limit of 30 minutes. A new Go test needs nothing. The workflow
stays as it is.

A run of hours is started by hand. Its file says `MEASURES += NAME`. It
writes into `$(OUT)` and has 340 minutes:

    gh workflow run measure.yml -R nm-z/kernels --ref BRANCH -f target=NAME

What it wrote comes back as an artifact of the run, also when it failed.

A push to `master` also runs `gpuq-cuda` on a card through GPUQ, when the
repository variable `GPUQ_RUNNER` holds the label of a self-hosted Linux
x64 runner. GitHub marks the job skipped without the variable. The runner
needs `gpuq` and `jq` in its `PATH` and compiles nothing. The workflow
names no machine: `gpuq run` decides where the program runs, which is
the runner's own machine until nm-z/gpuq#122. The card has to be an NVIDIA
one. A passing run verifies all 64 output values. The queue label includes
the commit, run ID and attempt number.

What a job puts into `$(PROGRAMS)` is kept for a week, as the artifact
`programs-JOB`. On a machine with an NVIDIA card and no runner, this
fetches and runs the `gpuq-cuda` of the last push:

    gh run download -R nm-z/kernels -n programs-tests && chmod +x gpuq-cuda && ./gpuq-cuda

The other programs in `test` are tools, or they need a card, a model, a
running engine or a desktop. No push runs them.

## Concurrent writers

Inside a queued job, use `gpuq put LABEL` for documents and
`gpuq emit NAME UNIT VALUE` for metrics. Both inherit the run ID and
database. Keep the recorder at or after nm-z/gpuq commit `9e8b25d`.
The document identity check and insert need one immediate transaction.
A busy timeout alone cannot upgrade a stale WAL snapshot after a separate
writer commits.

For [#95](https://github.com/nm-z/kernels/issues/95), the
[two-writer reproducer](https://github.com/nm-z/kernels/blob/b846d67/tools/gpuq/sqlite_transaction_test.c)
uses private databases and requires only SQLite and a C compiler. It
reproduces `SQLITE_BUSY_SNAPSHOT` with deferred transactions and observes
the metric writer wait with immediate transactions.

## Writer contention during capture

If a run ends with `capture_failed`, inspect `gpuq logs JOB_ID` for
`runner_error` before attributing a signal or a failed validation to a
device. A competing writer that already has a write transaction is a
different case from a stale snapshot. Current GPUQ gives active captures
up to 300 seconds for the lock. Keep unrelated write transactions short.

The [#102 contention case](https://github.com/nm-z/kernels/blob/5b499b9/validation/issue102/lock_repro.c)
holds a private WAL writer for 18 seconds during a 22-second CPU job.
To repeat it against a checkout of the recorder, compile with `-lsqlite3`
and run `./lock_repro regression /absolute/path/to/gpuq.rb "$PWD/lock_repro"`.
It provides its own database, queue and lock.

## Rerun did not start

Keep stderr from `ssh archy gpuq rerun JOB_ID`. If the history could not be
opened, stderr carries the SQLite exception and path even when there is no
new row. If admission succeeded, locate the new ID by its `replay_of` field
in `gpuq jobs`. Inspect `gpuq job NEW_ID` and `gpuq logs NEW_ID` together.
A staging rejection has a `runner_error` and no start time. When the owner
vanishes before launch, a listing marks the run `abandoned` with a lifecycle
entry. Neither outcome measures a kernel.

## A command ended but the queue still looks busy

Use `gpuq status` to distinguish a running owner from a private artifact
import. A runner releases its lease after shared snapshots and external
captures. A later job can run while the earlier job is still recording
private artifacts. A process that inherited fd 9 cannot prolong the lease
once the owning runner unlocks it.

For a persistent engine launch, redirect its streams and use
`gpuq run --no-wait-children -- COMMAND`. Inspect `gpuq logs JOB_ID` for
surviving pipe holders. The default capture grace period is 250 ms.
For a hung live job, inspect the owner's wait channel and use
`gpuq cancel JOB_ID` for a job you own. Removing a live lock can let
GPU workloads overlap.
