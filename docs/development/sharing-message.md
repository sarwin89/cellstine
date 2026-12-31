# Message for sharing CELLSTINE

Attach `docs/CELLSTINE-guide.pdf`.

## Email

Subject: CELLSTINE, a tool for building moiré, interface and defect cells

Hi,

I have written a Python code, CELLSTINE, that builds the periodic cells we need for
first-principles calculations of twisted bilayers, interfaces, adsorbates and point
defects. I would be glad if you tried it on your materials.

For a moiré bilayer you give it the POSCARs of the two layers, the longest moiré
vector you can afford and the strain you will accept. It lists every commensurate cell
within those limits, with the twist angle, number of atoms and strain in each layer,
and writes the ones you choose as POSCARs. The angle is an output, so you do not have
to guess it or scan a grid. For graphene it gives the usual series (21.79°, 13.17°,
9.43°, and so on, down to the 11,164-atom cell at 1.08°).

It also cuts slabs and finds adsorption sites, matches surfaces for interfaces, places
molecules, makes one defect structure per inequivalent site, and writes k-point meshes
and band paths, including in-plane paths for 2D materials.

It is fast, and one search covers all twist angles. For graphene on MoS₂ up to 30 Å, with
1% strain in each layer, it lists all 278 distinct cells in 0.03 seconds; pymatgen finds the
same 278 in about 7 minutes. I compared it with five other codes on eight different
bilayers, and none found a cell that CELLSTINE missed. The mathematics behind the search has also been proved in the Lean 4 proof
assistant, including that no cell within your limits is rejected by the strain test. The
code itself is tested against those results and against a brute-force search.

You can use it without knowing Python. After installing it, type `cellstine` and answer
the questions:

    python -m pip install "cellstine[all] @ git+https://github.com/sarwin89/cellstine.git"
    cellstine

The attached guide explains the options and conventions in six pages. The structures
are unrelaxed starting points, and stacks of three or more layers are still
experimental.

If it is useful in your work, please cite it as described in the repository, and credit
me if you build on the code or its design. I would especially like to hear about results
that look wrong or options that are unclear.

Code and documentation: https://github.com/sarwin89/cellstine

Best regards,
Sarwin

## Short version

CELLSTINE builds commensurate moiré cells, slabs, interfaces, adsorbate structures and
point defects from your POSCARs. For a bilayer, give it the largest cell and strain you
will accept, and it lists every commensurate twist angle within them, ready to write as a
POSCAR. A search with tens of thousands of cells takes seconds, and the mathematics
behind it is proved in Lean 4. It works from guided questions, the command line or Python, and is free under the
MIT License. Guide and code: https://github.com/sarwin89/cellstine. Feedback is welcome,
and please cite or credit it if you use or build on it. (Sarwin Chandran)
