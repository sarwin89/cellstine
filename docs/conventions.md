# Conventions and handles

What the numbers mean, in the language of condensed-matter calculations.
Lengths are in Å, angles in degrees, and strains are fractions unless a column
is labelled %.

## Moiré cells

### Twist angle

The angle turns the **top layer relative to the bottom layer, counter-clockwise
positive**, seen from above. Zero twist means the two input cells are aligned
exactly as they are written in the two POSCARs.

The angle listed is the smallest one equivalent under the rotations of the two
layers. It lies within ±30° for two sixfold layers such as graphene and within
±60° for two threefold layers such as 2H-type MoS₂, for which 0° (R, parallel)
and 60° (H, antiparallel) stackings are different. When mirror symmetry makes
+θ and −θ equivalent, only one of them is listed, and its sign carries no
information.

`--twist 1.0:1.2` filters on the size of this angle.

### Twisted bilayer graphene

The rigid search reproduces the usual commensurate series labelled by two
integers (n, m):

cos θ = (n² + 4nm + m²) / (2(n² + nm + m²)),  N = 4(n² + nm + m²)

| (n, m) | θ | atoms N |
| --- | --- | --- |
| (2, 1) | 21.79° | 28 |
| (3, 2) | 13.17° | 76 |
| (4, 3) | 9.43° | 148 |
| (31, 30) | 1.08° | 11,164 |

When n − m is a multiple of 3 a smaller cell exists, and the smaller one is
listed.

For graphene, θ and 60° − θ have cells of the same size and differ only by a
lateral shift of the top layer, so they are listed once. The two registries, with
D₃ and D₆ symmetry, are still distinct structures at large commensurate angles.
Reach the other one with `moire shift`, or choose the twist axis through the
origin of the input cells as described below.

### Supercell matrices

The rows of `top [[m11, m12], [m21, m22]]` are the two moiré vectors in units
of the top layer's own **a** and **b**: L₁ = m11 **a** + m12 **b**, and so on.
The determinant is the number of primitive cells of that layer.

An input that is itself an in-plane supercell is first reduced to its primitive
cell, and the matrices refer to that reduced cell, which is saved next to the
results. Use `--keep-layer-cells` when the larger cell carries physics, such as
a charge-density wave or magnetic order.

### Strain

Two lattices that do not match exactly must be strained. CELLSTINE uses the
**principal logarithmic strain** ε = ln λ, where λ is the stretch along a
principal axis. For small strains it equals the usual engineering strain:
λ = 1.0100 is ε = 0.00995.

- `--strain 0.01` limits each principal strain **in each layer** to 1%. The two
  layers together can then absorb about 2% of lattice mismatch.
- The mismatch is shared in proportion to the two limits: half each with
  `--strain`, and everything in the film with `--top-strain 0.03 --bottom-strain 0`.
- `+` is tensile and `−` is compressive. Equal e1 and e2 mean biaxial strain;
  different values include shear or uniaxial strain.
- `--rigid` allows none, so only exact coincidence lattices are listed.

Strain changes gaps, band alignments and valley energies, so for electronic
structure compare several cells of decreasing strain. A `*` marks cells for
which no other cell found is both smaller and less strained; these are usually
the ones to consider.

### Stacking registry

The layers are rotated about the **origin of the input cells**, and no lateral
shift is added. With an atom at the origin, as in the graphene example, the
twist axis passes through an atom. Put the hexagon centre at the origin in both
POSCARs to twist about it instead.

Two identical POSCARs at 0° give AA stacking. Slide the top layer to change it;
for graphene, one third and two thirds along the cell vectors gives AB:

```bash
cellstine moire shift STACKED.vasp --shift-direct 0.3333333,0.6666667
```

The shift is given in the vectors of the **stacked** cell.

### Distance between the layers

`--interlayer-distance` runs from the **highest atom of the bottom layer to the
lowest atom of the top layer**. For graphene that is the usual 3.35 Å. For a
transition-metal dichalcogenide it is the chalcogen–chalcogen gap, around 3 Å,
and not the metal–metal distance of just over 6 Å. Set it for your materials:
the default is 3.35 Å whatever they are.

`--vacuum` is the total empty length along **c**, split equally above and below
the bilayer. Without it, the longer **c** vector of the two inputs is kept.

### Keeping a search small

| To | Use |
| --- | --- |
| limit the cell | `--length`, `--atoms` |
| keep the rotation axis of the layers | `--symmetric` (two hexagonal or two square layers) |
| avoid long thin cells | `--max-cell-aspect-ratio`, `--min-cell-angle`, `--max-cell-angle` |
| save only the useful cells | `--max-candidates 200` |

`--symmetric` lists only cells that keep the common rotation axis, for which any
strain is biaxial. If the layers do not share one, the general search runs
instead and the reason is recorded.

## Surfaces and interfaces

- **Miller indices** may be written `111`, `1,1,1` or, with a bar, `11x1` for
  (1 −1 1): `x` puts a bar on the digit before it. They refer to the cell in
  your POSCAR, so use the conventional cell for the usual (111) or (001).
- **Slabs** have the surface normal along **c**. `--layers` counts atomic
  layers, not unit cells, and `--vacuum` is the empty length along the normal.
- **Sites** are `top`, `bridge`, `fcc`, `hcp` and `hollow`. An hcp hollow has a
  second-layer atom below it; an fcc hollow does not.
- **`--gap`** is the distance between the facing atomic planes of the two slabs.
- **`interface match`** limits the strain per slab with `--max-strain`.
  `--strain-mode shared` strains both; `film` strains only the top slab, as in
  epitaxy on a thick substrate.
- **`--registry fcc`, `hcp` or `eclipsed`** sets where the first layer of the
  top slab sits. `--top-stacking cba` reverses its stacking, which makes a twin.

## Adsorbates

- **`--height`** is measured from the top atomic layer to the **lowest atom of
  the molecule**, not to its centre of mass.
- `--rotate` turns the molecule about the surface normal, `--tilt` about
  Cartesian y and `--roll` about Cartesian x, all about the centre of mass.
- `adsorbate move` sets the position of the centre of mass.

## Defects

- `defect analyse` groups atoms, voids and surface sites that are equivalent by
  symmetry. `defect generate` then writes one structure per inequivalent site;
  `--generate all` writes every copy.
- **`--min-image-distance 12`** picks the smallest supercell in which the defect
  is at least 12 Å from its periodic images. For a slab, only in-plane images
  count.
- The structures are neutral cells. Charge states, chemical potentials and
  finite-size corrections belong to the calculation that follows.
- `defect path` and `adsorbate path` interpolate linearly between two end states
  and pair the atoms so that the path is shortest. Relax both end states first.

## Reciprocal space

- **k spacings include 2π**: |**b**| = 2π/a. `symmetry kpoints --spacing 0.25`
  therefore uses the same definition as `KSPACING = 0.25` in VASP.
- `symmetry kpoints --surface` puts a single point along **c**, for slabs and
  monolayers.
- `symmetry kpath --surface` keeps the band path in the plane, for example
  Γ–M–K–Γ for a hexagonal layer. Choose your own with
  `--path GAMMA-K-M-GAMMA`.
- The bands of a supercell are folded. A band path through a moiré cell follows
  the moiré Brillouin zone, not that of either layer.

## Tolerances

| Handle | Meaning | When to change it |
| --- | --- | --- |
| `--symprec` (0.01 Å) | how far atoms may be from symmetric positions, as in spglib | raise to 0.05–0.1 for loosely relaxed structures |
| `--symmetry-tolerance` (1e-5) | relative tolerance on the layer lattice vectors in a moiré search | raise if a relaxed hexagonal layer is not recognised as hexagonal |
| `--layer-tolerance` (0.35 Å) | heights closer than this count as one atomic layer | raise for rumpled surfaces |

## Files

- `runs/<workflow>/<run-id>/manifest.json` records the inputs, every parameter
  and the files written. Pass it to the next command, and keep it with your data.
- Moiré results are saved as `results.npz`. Add `--results-format json` for a
  text file.
- `output/` holds the structures, figures and KPOINTS files. Structures are
  written as VASP 5 POSCARs.
