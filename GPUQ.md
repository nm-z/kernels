# Running measurements through GPUQ

The recorder moved to [nm-z/gpuq](https://github.com/nm-z/gpuq).
Use the installed `ssh archy gpuq` for GPU jobs. The old
`tools/gpuq` tree predates the Julia engine and is no longer shipped.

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
