# Moiré search performance

The cost of a search grows with `--length`, with the total strain allowed, and with
the number of atoms allowed. Bounds on size help directly: `--atoms` is applied
while the cells are being generated.

A rigid search grows slowly with the length. On the development machine (Windows,
Python 3.14) the five graphene cells between 1.0° and 1.2°, up to 140 Å, take about
0.1 s. Strained searches find many more cells, and most of the time goes into
describing and saving them. Use `--max-candidates` for a shortlist; the search then
finds it without listing every cell.

```bash
cellstine moire search input/examples/graph.vasp input/examples/graph.vasp --length 140 --rigid --twist 1.0:1.2
```

These figures are for bilayers. The experimental `moire stack-search` and
`moire stack-build` commands are not covered.

## Reproducible benchmark

Run from the repository root:

```bash
python benchmarks/benchmark_gram_search.py
```

The benchmark compares independent canonical candidate classes from a direct
reference enumeration with the native Gram search at three increasing length
bounds. It stops on mismatch. Reported timings and scaling ratios are measured
wall-clock values, so compare candidate-class equality first and treat speed as
host-dependent evidence rather than a fixed performance promise.

For the algorithm and JSON fields, see the
[native Gram-form search note](../src/cellstine/moire/MOIRE_SEARCH.md).


## Concurrent structure builds

`moire build` calculates and writes each selected structure independently. Use
`--workers 4` for a process pool or `--workers 4 --parallel-backend thread` for
threads. Both return results in the requested index order and accept JSON, NPZ,
and compressed NPZ. The Python equivalent is
`Moire.make(..., workers=4, parallel_backend="thread")`.

The defaults remain one worker and the process backend. Process pools require a
normal multiprocessing main guard in Python scripts on Windows; threads avoid
that requirement. Pools start for each batch, so small selections can be faster
with one worker. Threads share the caller's numerical runtime and do not change
its native thread limits. Set numerical-library environment variables before
importing NumPy if controlling native threads yourself. The process initializer's
environment defaults cannot reconfigure a native runtime that is already loaded.

Actual pool size is capped to the selection length, and at most twice that many
tasks are pending. The result snapshot, requested indexes, and returned result
list still occupy memory proportional to the batch size. Each task reserves its
own output file. A failure can leave partial files and outputs from already
started tasks; pending tasks are cancelled and completed writes are never retried.
Duplicate candidates can receive filename suffixes in completion-dependent order,
as with the existing process backend; the returned list preserves request order.

A local warm Windows fixture with 12 structures of roughly 600 atoms each retained
exact coordinates, species, flags, contacts and requested order across backends.
The final implementation with inherited native-thread settings took 2.60s serial,
1.88s with two threads and 1.23s with four threads (three-repeat medians). A separate
controlled run with native threads set to one before import also retained exact
outputs and showed useful thread scaling. These local observations include pool
startup and writes but exclude fsync and peak worker memory measurement; they are
not a universal speedup promise. See the [optimization checkpoint](development/optimization/part-05g-bounded-concurrency.md)
for the fixture, baseline comparisons and limitations.
