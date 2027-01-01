# CELLSTINE usage guide

The detail behind the [tutorial](docs/quickstart.md): what each workflow does with
its inputs, the options worth knowing, and the Python interface. What the numbers
mean is in [Conventions and handles](docs/conventions.md).

Every command explains all of its options with `--help`. The examples use the
structures in `input/examples/`.

## 1. Working folders

```text
input/    your structures (guided mode looks here first)
output/   generated POSCARs, KPOINTS files, reports and figures
runs/     one folder per run, with manifest.json and saved search results
```

File names end in a timestamp, so repeated runs do not overwrite each other. Use
`--output`, `--output-path` or `--output-dir` to choose the name yourself.

`manifest.json` records the inputs, all parameters and the files written. Commands
that continue a workflow accept a manifest in place of a file. In the examples,
`<run-id>` is the folder name printed by the command before.

## 2. Guided mode

`cellstine` asks for one input at a time and shows the full command before running
it, so it is also a way to learn the options. `cellstine moire`,
`cellstine surface` and so on open one workflow directly.

At any question, Enter accepts the default, `b` goes back and `q` quits. If a run
fails, you can change your answers instead of starting again.

## 3. Moiré bilayers

```bash
cellstine moire search input/examples/graph.vasp input/examples/mos2.vasp --length 30 --strain 0.01
cellstine moire build runs/moire/<run-id>/manifest.json --indexes 1,2,5-7 --interlayer-distance 3.35 --vacuum 15 --workers 4
cellstine moire view runs/moire/<run-id>/manifest.json --indices 1,2,3
```

The search finds every commensurate cell within the limits. Cells that are the
same bilayer described in another basis, or that are repeats of a smaller cell,
are listed once.

Candidates are ranked by atom count, then by strain. The saved results hold more
than the table shows: both principal strains per layer, the strained lattice, and
the transformation applied to each layer.

Result formats:

```bash
cellstine moire search input/examples/mos2.vasp input/examples/mos2.vasp --length 20 --rigid --results-format json
```

- `npz` (default): a NumPy archive, fast for large searches
- `npz-compressed`: the same, smaller and slower to write
- `json`: readable text, about 2 kB per cell

### Three or more layers (experimental)

```bash
cellstine moire stack-search input/examples/graph.vasp input/examples/graph.vasp input/examples/graph.vasp --length 12 --layer-strain 0
```

The first file is the bottom layer, which is never strained. Each upper layer is
matched to it, and the cell common to all layers is found exactly. Only the 40
smallest matches per layer are combined unless you raise `--per-layer-limit`, so
the list is not exhaustive. The file format may change in a later version.

## 4. Slabs and adsorption sites

```bash
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --vacuum 15 --output-path output/au111.vasp
cellstine surface build input/examples/Au_Bulk.vasp --miller 110 --layers 6 --repeat-a 2 --repeat-b 2
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --supercell-matrix 2,1,-1,1
cellstine surface sites output/au111.vasp --surface-side top
```

The slab is built on the 1×1 surface cell and then enlarged. The third command makes
the (√3 × √3)R30° cell. `--min-length-a 10` repeats the cell until that side is at
least 10 Å long.

The summary gives the stacking sequence, and says whether the slab is
stoichiometric and its two terminations are equivalent. A slab that is neither may
carry a dipole.

`--vacuum 0` writes the bulk cell in the surface orientation, which is useful as a
reference for surface energies.

## 5. Interfaces

```bash
cellstine interface match input/examples/Au_Bulk.vasp input/examples/Au_Bulk.vasp --bottom-millers 1,1,1 --top-millers 1,0,0 --max-strain 0.03 --length 15
cellstine interface build --match runs/interface/<run-id>/matches.json --match-index 1 --gap 2.4
```

Matches are ranked by strain, then by number of atoms, then by area. List several
surfaces after `--bottom-millers` and `--top-millers` to compare them.

When the two slabs already share a surface cell, build directly:

```bash
cellstine interface build output/au111.vasp output/au111.vasp --gap 2.39 --registry fcc
```

The top slab is then strained to the bottom one, up to `--max-strain`.

## 6. Adsorbates

```bash
cellstine surface build input/examples/Au_Bulk.vasp --miller 111 --layers 4 --vacuum 15 --repeat-a 3 --repeat-b 3 --output-path output/au111_3x3.vasp
cellstine adsorbate place output/au111_3x3.vasp input/examples/co.vasp --site-type bridge --height 1.5
cellstine adsorbate place output/au111_3x3.vasp input/examples/co.vasp --site-type top --height 2.0 --tilt 20
```

The molecule is kept rigid. It is rotated about its centre of mass, centred on the
site, and lifted until its lowest atom is `--height` above the surface plane.

If the molecule does not fit between its periodic images, the command stops. Add
`--auto-repeat-substrate` to enlarge the slab until it fits. When a molecule
reduces the vacuum, the cell is lengthened to keep it; `--keep-cell-height` turns
that off.

## 7. Defects

```bash
cellstine defect analyse input/examples/mos2.vasp
cellstine defect generate runs/defect/<run-id>/manifest.json --defect-type vacancy --site-ids atom_001
cellstine defect generate input/examples/Au_Bulk.vasp --defect-type interstitial --species H --supercell 2
cellstine defect supercell input/examples/Au_Bulk.vasp --min-image-distance 12
```

Site names such as `atom_001` come from the analysis table. They belong to the cell
that was analysed, so combine an enlarged host with `--original-species` or
`--layers` rather than `--site-ids`.

Interstitial sites are the centres of the largest empty spheres of the structure.
`--interstitial-saddles` adds the sites held by only two or three atoms.

## 8. Symmetry and reciprocal space

```bash
cellstine symmetry analyse input/examples/mos2.vasp
cellstine symmetry reduce input/examples/Au_Bulk.vasp --cell primitive --output output/au_primitive.vasp
cellstine symmetry lattice-reduce output/au_primitive.vasp --reduction niggli
cellstine symmetry kpoints output/au_primitive.vasp --spacing 0.2
cellstine symmetry kpoints input/examples/graph.vasp --divisions 12,12,1 --surface
cellstine symmetry kpath input/examples/graph.vasp --path 'GAMMA-K-M-GAMMA'
```

High-symmetry points are derived from the symmetry of the structure. Where a
standard name exists it is used; other points get names such as `P1`, with exact
coordinates. `--mesh gamma` (default) keeps Γ and the full symmetry of the mesh,
and `--mesh monkhorst` gives the shifted Monkhorst–Pack mesh.

## 9. Looking at structures

```bash
cellstine view input/examples/mos2.vasp
cellstine view input/examples/Au_Bulk.vasp --view-direction 111
cellstine view input/examples/mos2.vasp --plotly
```

The default figure is a PNG with top and side views. `--plotly` writes an
interactive HTML page, which loads Plotly from the internet when opened.

## 10. Python interface

Each workflow is a class, and each command is a method that returns the manifest
path, the files written and a summary:

```python
from cellstine import Defect, Molecule, Surface, Symmetry

slab = Surface().surface(
    bulk_poscar="input/examples/Au_Bulk.vasp",
    miller="1,1,1",
    layers=4,
    vacuum=15.0,
    repeat_a=2,
    repeat_b=2,
)
adsorbed = Molecule().place(
    substrate_poscar=str(slab.artifacts["slab_poscar"]),
    molecule_poscar="input/examples/co.vasp",
    site_type="fcc",
    height=1.3,
)
print(adsorbed.artifacts["output_poscar"])

symmetry = Symmetry().analyse("input/examples/Au_Bulk.vasp")
print(symmetry.summary["space_group"])

vacancies = Defect().generate(
    "input/examples/mos2.vasp",
    defect_type="vacancy",
    original_species="S",
    min_image_distance=12.0,
)
print(vacancies.artifacts["structures"])
```

The [tutorial](docs/quickstart.md#7-the-same-thing-from-python) has a moiré
example. Read saved moiré results with
`cellstine.moire.search.results.read_results(path)`, which returns a dictionary.

## 11. Optional packages

| Package | Adds | Extra |
| --- | --- | --- |
| spglib | space groups, Wyckoff letters, cell reduction | `[symmetry]` |
| Matplotlib | PNG figures | `[viz]` |
| Plotly | interactive HTML views | `[plotly]` |
| pymatgen | CIF and other structure formats | `[pymatgen]` |
| Typer, Rich | formatted guided mode | `[cli]` |

`cellstine --version` lists what is installed.

## 12. When something looks wrong

**No commensurate cells found.** Raise `--length` first, then the strain. Remove
`--twist` and `--atoms` to see what exists.

**Far too many cells.** Lower the strain, `--length` or `--atoms`, or save fewer
with `--max-candidates 200`.

**A hexagonal layer gives strained or duplicated angles.** Its lattice vectors are
not hexagonal to within `--symmetry-tolerance`. Symmetrise it with
`cellstine symmetry reduce POSCAR --cell refined`, or raise the tolerance.

**A search near 1° is slow.** Add `--symmetric`.

**The wrong surface, or an unexpectedly large surface cell.** The Miller indices
refer to the cell in the file. Convert it with
`cellstine symmetry reduce POSCAR --cell conventional`.

**Atoms too close.** The summary names the closest pair. Increase
`--interlayer-distance`, `--gap` or `--height`.

**The space group is lower than expected.** Raise `--symprec`, for example to 0.05.
