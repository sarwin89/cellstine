# Moiré bilayers

Find commensurate cells of two layers, build the ones you want, and slide the
layers into the registry you need. See
[Conventions](../conventions.md#moiré-cells) for the twist sign, strain and
stacking.

## Search

```bash
cellstine moire search input/examples/mos2.vasp input/examples/mos2.vasp --length 30 --rigid
cellstine moire search input/examples/graph.vasp input/examples/mos2.vasp --length 30 --strain 0.01
```

Choose exactly one way to treat strain: `--rigid`, `--strain E` for the same
limit in both layers, or `--top-strain` with `--bottom-strain`.

Narrow the list with `--twist 9:14`, `--atoms 400` or `--max-candidates 200`. For
small twist angles between two hexagonal or two square layers, `--symmetric` is
much faster. When the layers do not share a rotation axis the general search runs
instead.

## Build and look

```bash
cellstine moire build runs/moire/<run-id>/manifest.json --indexes 1,3-5 --interlayer-distance 3.0 --vacuum 15
cellstine moire view runs/moire/<run-id>/manifest.json --indices 1,2,3
```

`--workers 4` writes many structures in parallel. Results are saved as
`results.npz`; add `--results-format json` to the search for a readable file.

## Change the registry

```bash
cellstine moire shift BILAYER.vasp --shift-direct 0.3333333,0.6666667
```

## Three or more layers

`moire stack-search` and `moire stack-build` are experimental. They keep the
bottom layer unstrained, match each upper layer to it, and then find the cell
common to all of them. Their file format may change.

How the search works: [the moiré search](../../src/cellstine/moire/MOIRE_SEARCH.md).
Timings: [performance](../moire-performance.md).
