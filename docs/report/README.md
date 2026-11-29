# GPULake technical report

LaTeX source in the InfiniAI Lab template (as in arXiv:2611.06841): `main.tex`, `sections/*.tex`, `references.bib`.

Build (TeX Live with Libertinus, Inter and Inconsolata, e.g. Overleaf):

    pdflatex main && bibtex main && pdflatex main && pdflatex main

Figures (`figures/*.pdf`) come from `figures/src/plots.py` (matplotlib), which reads the lease and job timelines in
`figures/data/*.json`. Those were extracted from the runs' coordinator ledgers with `figures/src/extract.py`:

    python3 figures/src/extract.py NAME RUN_DIR [NAME RUN_DIR ...]   # writes figures/data/NAME.json
    python3 figures/src/plots.py                                      # writes figures/*.pdf and figures/preview/*.png

`figures/fig_e3_monitor.png` is the live monitor screenshot from experiment E3
(`experiments/timeshare/results/e3/monitor.png`, with the empty timeline strip at the bottom cropped off). The E3
timeline data comes from that run's ledger: `extract.py e3 RUN_DIR`.
