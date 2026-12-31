# Tutorial

Each section stands on its own and takes a few seconds to run. The commands use
the four structures in `input/examples/`: graphene (`graph.vasp`), a MoS₂
monolayer (`mos2.vasp`), bulk gold (`Au_Bulk.vasp`) and a CO molecule
(`co.vasp`). Run them from a copy of the repository, or replace the paths with
your own POSCARs.

```bash
git clone https://github.com/sarwin89/cellstine.git
cd cellstine
python -m pip install -e ".[all]"
cellstine --version
```

Prefer to be asked? Run `cellstine` with no arguments for guided mode.

Every command prints a **manifest** path. The manifest records the inputs and all
parameters, and the next command accepts it in place of a file.
`<run-id>` below stands for the folder name that was printed.

## 1. Twisted bilayer graphene

List the exactly commensurate cells with moiré vectors up to 20 Å:

```bash
cellstine moire search input/examples/graph.vasp input/examples/graph.vasp --length 20 --rigid
```

The table gives the twist, the moiré vectors, the atoms per layer and the
supercell matrices. Entry 2 is the 28-atom cell at 21.79°. Write it as a POSCAR
with 15 Å of vacuum:

```bash
cellstine moire build runs/moire/<run-id>/manifest.json --indexes 2 --interlayer-distance 3.35 --vacuum 15 --output-dir output/tbg
```

For small angles use `--symmetric`. This lists the cells near the magic angle:

```bash
cellstine moire search input/examples/graph.vasp input/examples/graph.vasp --length 140 --rigid --symmetric --twist 1.0:1.2
```

## 2. Two different layers: graphene on MoS₂

Unequal lattices need strain. `--strain 0.01` allows up to 1% in each layer:

```bash
cellstine moire search input/examples/graph.vasp input/examples/mos2.vasp --length 30 --strain 0.01 --max-candidates 200
```

Choose a cell by weighing its size against its strain; `*` marks the best
trade-offs. To plot strain, angle and size for all of them:

```bash
cellstine moire view runs/moire/<run-id>/manifest.json
```

To keep MoS₂ unstrained and put the whole mismatch into graphene:

```bash
cellstine moire search input/examples/graph.vasp input/examples/mos2.vasp --length 30 --top-strain 0.02 --bottom-strain 0
```

The highest atom of the bottom layer is sulfur here, so `--interlayer-distance`
is the S–C gap.

## 3. An Au(111) slab with CO on it

Cut four layers with 15 Å of vacuum, repeated 2 × 2 in the plane:

```bash
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --vacuum 15 --repeat-a 2 --repeat-b 2 --output-path output/au111.vasp
cellstine surface sites output/au111.vasp
```

Put CO on an fcc hollow with its lowest atom 1.3 Å above the top layer:

```bash
cellstine adsorbate place output/au111.vasp input/examples/co.vasp --site-type fcc --height 1.3
```

The summary reports the closest contact. Check it before you relax the structure.

## 4. A vacancy in MoS₂

Find the inequivalent sites, then remove one sulfur atom from a cell large enough
to keep the vacancy 12 Å from its images:

```bash
cellstine defect analyse input/examples/mos2.vasp
cellstine defect generate input/examples/mos2.vasp --defect-type vacancy --original-species S --min-image-distance 12
```

One structure is written for each inequivalent site.

## 5. *k*-points and a band path

A mesh and a band path for a monolayer, both with no sampling along the vacuum:

```bash
cellstine symmetry kpoints input/examples/graph.vasp --spacing 0.2 --surface
cellstine symmetry kpath input/examples/graph.vasp --surface
```

The path is Γ–M–K–Γ. Spacings include the factor 2π, as `KSPACING` does in VASP.
Leave out `--surface` for a bulk crystal:

```bash
cellstine symmetry analyse input/examples/Au_Bulk.vasp
cellstine symmetry reduce input/examples/Au_Bulk.vasp --cell primitive --output output/au_primitive.vasp
cellstine symmetry kpath output/au_primitive.vasp
```

## 6. An interface between two crystals

Scan surface pairs for low-strain matches, then build the first one:

```bash
cellstine interface match input/examples/Au_Bulk.vasp input/examples/Au_Bulk.vasp --bottom-millers 1,1,1 --top-millers 1,0,0 --max-strain 0.03 --length 15
cellstine interface build --match runs/interface/<run-id>/matches.json --match-index 1 --gap 2.4
```

## 7. The same thing from Python

```python
from cellstine import Moire

moire = Moire()
search = moire.find(
    top_poscar="input/examples/graph.vasp",
    bottom_poscar="input/examples/graph.vasp",
    max_length=20.0,   # Ang
    top_strain=0.0,    # both zero: rigid layers
    bottom_strain=0.0,
)
built = moire.make(
    results_file=str(search.manifest_path),
    indexes=[2],               # the 21.79 degree cell
    interlayer_distance=3.35,  # Ang
    vacuum=15.0,               # Ang
)
print(built.artifacts["structures"])
```

Next: [Conventions and handles](conventions.md) explains what each number means.
Three or more layers are possible with the experimental `moire stack-search` and
`moire stack-build` commands.
