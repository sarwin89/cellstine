# Point defects

## Find the inequivalent sites

```bash
cellstine defect analyse input/examples/mos2.vasp
cellstine defect preview runs/defect/<run-id>/manifest.json
```

Atoms, interstitial voids and surface sites that are equivalent by symmetry are
grouped. Wyckoff letters are given when spglib is installed. For bcc metals or
covalent crystals add `--interstitial-saddles`, which also lists sites held by only
two or three atoms, such as the octahedral site of a bcc metal.

## Make the defects

```bash
cellstine defect generate input/examples/mos2.vasp --defect-type vacancy --original-species S --min-image-distance 12
cellstine defect generate input/examples/mos2.vasp --defect-type substitution --original-species S --substitution-species Se --min-image-distance 12
```

One structure is written per inequivalent site. `--min-image-distance` enlarges
the host to the smallest supercell that keeps the defect that far from its images.
To make the supercell by itself:

```bash
cellstine defect supercell input/examples/mos2.vasp --min-image-distance 12
```

In a slab, `--layers surface` or `--layers 1,3` chooses the atomic planes, counted
from the bottom.

## Migration paths

```bash
cellstine defect path START.vasp END.vasp --images 5
```

The images are a straight-line interpolation. Relax both end states first.
