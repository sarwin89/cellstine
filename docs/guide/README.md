# Source of the PDF guide

```bash
python docs/guide/figures.py
cd docs/guide
pdflatex guide.tex
pdflatex guide.tex
```

Copy the result to `docs/CELLSTINE-guide.pdf`. The figures are drawn from structures
and searches made by CELLSTINE and saved in `docs/images`.
