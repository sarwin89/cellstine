# Symmetry, *k*-meshes and band paths

```bash
cellstine symmetry analyse input/examples/Au_Bulk.vasp
cellstine symmetry reduce input/examples/Au_Bulk.vasp --cell primitive --output output/au_primitive.vasp
cellstine symmetry kpoints output/au_primitive.vasp --spacing 0.2
cellstine symmetry kpath output/au_primitive.vasp
```

For a monolayer or slab add `--surface` to `kpoints` and `kpath`. The mesh then has
one point along the vacuum, and the band path stays in the plane:

```bash
cellstine symmetry kpath input/examples/graph.vasp --surface
```

Name your own path with `--path 'GAMMA-K-M-GAMMA'`; `|` starts a new line. The
labels available are printed in the table.

- Spacings are in 1/Å and include 2π, as `KSPACING` does in VASP.
- Compute bands with the primitive cell. In a larger cell they are folded, and
  CELLSTINE warns you.
- `--symprec` is the position tolerance in Å, as in spglib. Raise it if a relaxed
  structure loses its expected space group.

The space group and cell reduction need spglib, which `[all]` or `[symmetry]`
installs.
