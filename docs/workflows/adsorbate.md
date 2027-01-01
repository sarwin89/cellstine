# Adsorbates

## Place a molecule

```bash
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --vacuum 15 --repeat-a 2 --repeat-b 2 --output-path output/au111.vasp
cellstine adsorbate place output/au111.vasp input/examples/co.vasp --site-type top --height 2.0
```

`--height` is the distance from the top atomic layer to the lowest atom of the
molecule. `--rotate`, `--tilt` and `--roll` turn the molecule about its centre of
mass. Add `--auto-repeat-substrate` if the molecule is wider than the slab cell.

You can also start from the bulk crystal:

```bash
cellstine adsorbate place input/examples/Au_Bulk.vasp input/examples/co.vasp --substrate-kind bulk --miller 111 --layers 4 --site-type fcc --height 1.3 --auto-repeat-substrate
```

## Move it

```bash
cellstine adsorbate move SLAB_WITH_MOLECULE.vasp --target-direct 0.5,0.5 --rotate 30
```

The target is the new centre of mass.

## Match an ordered monolayer

If you know the lattice of a self-assembled layer, for example from STM or LEED,
find the substrate cells that fit it:

```bash
cellstine adsorbate assemble input/examples/Au_Bulk.vasp --a-length 12 --b-length 12 --angle 60 --length 30 --top-strain 0.02 --bottom-strain 0
```

The first strain limit applies to the molecular lattice and the second to the
substrate.

## Diffusion paths

```bash
cellstine adsorbate path START.vasp END.vasp --images 5
```

This writes numbered folders with evenly spaced images for a nudged-elastic-band
run.
