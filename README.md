# Replication code: On the distribution of spatial polarization indices

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24693429.svg)](https://doi.org/10.5281/zenodo.24693429)

Code and data to reproduce the figures and table in

> Rey, S. J. (2026). On the distribution of spatial polarization indices. *Geographical Analysis*.

The paper develops asymptotic and permutation inference for the spatial polarization index $S$ introduced in Rey (2026), *Mind the gap and the map: measuring distributional and spatial income polarisation*, Spatial Economic Analysis (https://doi.org/10.1080/17421772.2025.2606783). A packaged implementation of $S$ is available as `inequality.polarization.S` in [`inequality`](https://github.com/pysal/inequality) ≥ 1.2. Use that for new applications. The scripts here are the paper-specific code used to produce the published results.

## Quick start

```bash
conda env create -f environment.yml
conda activate spatial-polarization-inference
./make_figures.sh          # regenerates every figure and Table 1 from the cached results (~2 min)
```

The `libpysal` example datasets (`mexicojoin`, `NCOVR`) are downloaded automatically on first use.

## Contents

```
code/                      all scripts and notebooks; run from this directory
  stylized.ipynb           Figures 1-2 (stylized 7x7 lattice)
  experiments.py           simulation, regular lattices, k=2       -> asy_res.csv, perm_res.csv
  experiments_nat.py       simulation, US county (NCOVR) lattice   -> asy_nat_res.csv, perm_nat_res.csv
  experiments_k.py         simulation, regular lattices, k=2,3,5,10 -> asy_res_k.csv, perm_res_k.csv
  make_AI.py               (I - rho W)^-1 matrices required by experiments_nat.py
  reg_results.ipynb        Figures 3, 5 from asy_res.csv / perm_res.csv
  nat_results.ipynb        Figures 4, 6 from asy_nat_res.csv / perm_nat_res.csv
  reg_results-k.ipynb      Figure 7 from asy_res_k.csv / perm_res_k.csv
  mexico_fig9.py           Figure 8
  mexico.ipynb             Figure 9, Table 1
  run_uscounty_allyears.py Figures 10-12
  uscountypcincome.gpkg    US county per-capita personal income, 1969-2017 (BEA CAINC1), 3,076 counties
  *_res*.csv               cached simulation output used in the paper
  fig/                     output directory
reference/                 figures and Table 1 as submitted to the journal, for comparison
```

## Figure and table map

| Paper | Output file | Produced by |
|---|---|---|
| Figure 1 (a–f) | `kde.png`, `rincome.png`*, `income_binary.png`, `g_a.png`, `rook.png`, `i_g_random.png` | `stylized.ipynb` |
| Figure 2 (a–f) | `kde.png`, `sincome.png`, `income_binary_s.png`, `g_a_s.png`, `rook.png`, `i_graph_s.png` | `stylized.ipynb` |
| Figure 3 | `fig/regqq.png` | `reg_results.ipynb` |
| Figure 4 | `fig/natsize.png` | `nat_results.ipynb` |
| Figure 5 | `fig/regpower.png` | `reg_results.ipynb` |
| Figure 6 | `fig/natpower.png` | `nat_results.ipynb` |
| Figure 7 | `fig/power-perm-rook-k.png` | `reg_results-k.ipynb` |
| Table 1 | `fig/mexico_inference_table.tex` | `mexico.ipynb` |
| Figure 8 | `fig/mexico_null_dists.png` | `mexico_fig9.py` (also `mexico.ipynb`) |
| Figure 9 | `fig/mexico_component_maps.png` | `mexico.ipynb` |
| Figure 10 | `fig/uscounty_S_over_time.png` | `run_uscounty_allyears.py` |
| Figure 11 | `fig/uscounty_null_dists.png` | `run_uscounty_allyears.py` |
| Figure 12 | `fig/uscounty_component_maps.png` | `run_uscounty_allyears.py` |

\* The paper's panel file is named `rincomebar.png`; it is a copy of `rincome.png`. The Figure 1 and 2 panels are written to `code/` rather than `code/fig/`.

Some scripts also write extra exploratory outputs that are not in the paper (`mexico_S_over_time.png`, `mexico_pvalues.png`, `uscounty_inference_table.tex`, `choropleth_grid.png`, `income_random.png`, `*c.png`).

## Re-running the simulations (optional)

Figures 3–7 are plotted from the cached CSVs. Regenerating those CSVs is slow: 500 realizations per design, each with a 500-draw pilot and 999 permutations, single-threaded. Approximate times on a 2026 laptop:

| Script | Designs | Time |
|---|---|---|
| `experiments.py` | 2 contiguities x 4 lattice sizes (n = 25–1,600) x 4 rho | ~4 h |
| `experiments_k.py` | as above x 4 values of k | ~15 h |
| `experiments_nat.py` | 2 contiguities x 4 rho, n = 3,085 | ~9 h (after `make_AI.py`) |

```bash
cd code
python experiments.py
python experiments_k.py
python make_AI.py           # writes 8 dense 3085x3085 inverses (~610 MB total; git-ignored)
python experiments_nat.py
```

All simulations use `numpy.random.default_rng(42)`.

## Verification

All outputs were regenerated from this package on 2026-11-30 (Python 3.12, numpy 2.5, pandas 3.1, matplotlib 3.11, geopandas 1.2, libpysal 4.15, networkx, scipy) and compared pixel-by-pixel with `reference/`:

- **Figures 3–8, 11 and Table 1:** identical.
- **Figures 10 and 12:** identical up to anti-aliasing (a one-pixel difference in canvas width for Figure 10).
- **Figure 9:** same components and statistics. Some components are shaded differently.
- **Figures 1–2:** same content. One known difference: in the submitted **Figure 2, panels (c) and (f) have the two income groups' colours swapped** compared with panel (b) and the code. Low incomes are on the left in (b), but (c) and (f) label the left side "> median". Running `stylized.ipynb` gives the consistent version (left = ≤ median, blue). $S$ does not depend on which group is called high, so no reported value is affected.

The notebooks in `code/` are saved with the outputs from this verification run.

## Data

- `mexicojoin` and `NCOVR` are distributed with `libpysal` (`libpysal.examples`).
- `uscountypcincome.gpkg`: county per-capita personal income, U.S. Bureau of Economic Analysis, table CAINC1, joined to county boundaries (contiguous U.S.).

## Related

The descriptive framework and the Mexico application that this paper builds on: [mind-the-gap-replication](https://github.com/sjsrey/mind-the-gap-replication).

## License

Code: BSD 3-Clause. See `LICENSE`. Data are from the public sources listed above.
