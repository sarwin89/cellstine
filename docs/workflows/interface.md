# Surfaces and interfaces

## Cut a slab

```bash
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --vacuum 15 --output-path output/au111.vasp
cellstine surface sites output/au111.vasp
```

Write a bar with `x` after the digit: `11x1` is (1 −1 1). Use the conventional
cell of your crystal so that the indices mean what you expect. `--layers` counts
atomic layers. The summary says whether the slab is stoichiometric and whether its
two faces are equivalent, which matters for polar surfaces.

## Match two crystals

```bash
cellstine interface match input/examples/Au_Bulk.vasp input/examples/Au_Bulk.vasp --bottom-millers 1,1,1 --top-millers 1,0,0 --max-strain 0.03 --length 15
cellstine interface build --match runs/interface/<run-id>/matches.json --match-index 1 --gap 2.4
```

`--max-strain` limits the strain in one slab. `--strain-mode shared` strains both;
`film` keeps the bottom slab at its own lattice constant.

## Stack two slabs with the same surface cell

```bash
cellstine interface registries output/au111.vasp output/au111.vasp
cellstine interface build output/au111.vasp output/au111.vasp --gap 2.39 --registry fcc
```

`registries` lists the contacts that are really different. `--registry` picks one,
and `--top-stacking cba` reverses the top slab to make a twin boundary.
