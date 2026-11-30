"""US county per-capita income analysis for all years 1969-2017."""
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import libpysal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as sp_cc
from scipy.stats import norm
from pathlib import Path

FIG_DIR = Path(__file__).parent / "fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading data…")
gdf = gpd.read_file(
    Path(__file__).parent / "uscountypcincome.gpkg"
)
gdf = gdf.set_crs("EPSG:4326", allow_override=True)
YEAR_COLS = sorted([c for c in gdf.columns if c.isdigit()])
YEARS = [int(y) for y in YEAR_COLS]
print(f"n={len(gdf)}, years {YEARS[0]}–{YEARS[-1]} ({len(YEARS)} years)")

# ── 2. Spatial graph ──────────────────────────────────────────────────────────
print("Building queen contiguity graph…")
g_us = libpysal.graph.Graph.build_contiguity(gdf, rook=False)
n = g_us.n
KS = g_us.n_components
KA = 2
Kstar = max(KS, KA)
print(f"n={n}, KS={KS}, KA={KA}, Kstar={Kstar}")

# ── 3. Pre-compute edge arrays ─────────────────────────────────────────────────
GSN = g_us.to_networkx()
node_order = list(gdf.index)
nidx = {v: i for i, v in enumerate(node_order)}
edges = np.array([(nidx[u], nidx[v]) for u, v in GSN.edges()], dtype=np.int32)
src, dst = edges[:, 0], edges[:, 1]
print(f"Edges: {len(edges)}")


def _KI(labels_arr):
    same = labels_arr[src] == labels_arr[dst]
    r = np.concatenate([src[same], dst[same]])
    c = np.concatenate([dst[same], src[same]])
    A = csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
    k, _ = sp_cc(A, directed=False)
    return int(k)


def s_inference(y, rng, R0=499, R=999):
    labels = (y > np.median(y)).astype(np.int8)
    KI_obs = _KI(labels)
    S_obs  = 1.0 - (KI_obs - Kstar) / (n - Kstar)

    KI_null = np.array([_KI(rng.permutation(labels)) for _ in range(R0 + R)])

    KI_pilot  = KI_null[:R0]
    alpha_cap = KI_pilot.mean() / n
    beta_cap  = KI_pilot.var(ddof=1) / n
    alpha_star = Kstar / n
    d          = 1.0 - alpha_star
    s_star     = 1.0 - (alpha_cap - alpha_star) / d
    var_S      = beta_cap / (d**2) / n
    sd_S       = float(np.sqrt(max(var_S, 1e-16)))
    Z          = (S_obs - s_star) / sd_S
    p_asy      = float(1.0 - norm.cdf(Z))

    S_perm = 1.0 - (KI_null[R0:] - Kstar) / (n - Kstar)
    p_perm = float((1 + (S_perm >= S_obs).sum()) / (1 + R))

    return dict(S=S_obs, KI=KI_obs, Z=Z, s_star=s_star, sd_S=sd_S,
                p_asy=p_asy, p_perm=p_perm, S_perm=S_perm,
                ci_lo=S_obs - 1.645 * sd_S)


# ── 4. Run inference for all years ────────────────────────────────────────────
rng = np.random.default_rng(42)
results = {}
t_start = time.perf_counter()

for year in YEARS:
    y = gdf[str(year)].values.astype(float)
    res = s_inference(y, rng)
    res['year'] = year
    results[year] = res
    sig = "*" if res['p_asy'] < 0.05 else " "
    print(f"{year}  S={res['S']:.4f}  KI={res['KI']:5d}  Z={res['Z']:6.2f}"
          f"  p_asy={res['p_asy']:.4f}  p_perm={res['p_perm']:.4f} {sig}")

elapsed = time.perf_counter() - t_start
print(f"\nTotal inference time: {elapsed:.0f}s")

# ── 5. LaTeX table (decadal years + 2017) ─────────────────────────────────────
TABLE_YEARS = [1970, 1980, 1990, 2000, 2010, 2017]
rows = []
for year in TABLE_YEARS:
    r = results[year]
    p_a = f"{r['p_asy']:.4f}" if r['p_asy'] >= 0.0001 else "$<$0.0001"
    p_p = f"{r['p_perm']:.4f}" if r['p_perm'] >= 0.001  else "$<$0.001"
    rows.append({
        "Year": str(year),
        "$S$":           f"{r['S']:.4f}",
        r"$K_{\cap}$":   str(int(r['KI'])),
        "$s^*$":         f"{r['s_star']:.4f}",
        "$Z$":           f"{r['Z']:.2f}",
        r"$p_{\text{asy}}$":  p_a,
        r"$p_{\text{perm}}$": p_p,
    })

df_tab = pd.DataFrame(rows).set_index("Year")
tabular = df_tab.to_latex(escape=False, index=True)
latex_str = (
    "\\begin{table}[htbp]\n"
    "\\centering\n"
    "\\caption{Spatial polarization index and inference results for US county "
    "per-capita personal income, 1970--2017 (decadal years). "
    "$K_{\\cap}$ is the number of connected components in the intersection "
    "graph; $s^*$ is the expected $S$ under the fixed-margins null; "
    "$Z$ is the asymptotic test statistic (upper tail).}\n"
    "\\label{tab:uscounty-inference}\n"
    + tabular
    + "\\end{table}\n"
)
(FIG_DIR / "uscounty_inference_table.tex").write_text(latex_str)
print("Table saved.")

# ── 6. Figure: S over time 1969–2017 ──────────────────────────────────────────
yrs   = np.array(YEARS)
S_a   = np.array([results[y]['S']     for y in YEARS])
sst   = np.array([results[y]['s_star']for y in YEARS])
pasy  = np.array([results[y]['p_asy'] for y in YEARS])
pperm = np.array([results[y]['p_perm'] for y in YEARS])

both_mask     = (pasy < 0.05) & (pperm < 0.05)
asy_only_mask = (pasy < 0.05) & (pperm >= 0.05)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(yrs, sst, color="grey", linestyle="--", linewidth=1.4,
        label=r"$s^*$ (null mean)", zorder=2)
ax.plot(yrs, S_a, color="steelblue", linewidth=1.8,
        label=r"$S_{\mathrm{obs}}$", zorder=3)
if both_mask.any():
    ax.scatter(yrs[both_mask], S_a[both_mask], marker="*", s=200,
               color="crimson", zorder=4,
               label=r"$p_{\mathrm{asy}} < 0.05$ and $p_{\mathrm{perm}} < 0.05$")
if asy_only_mask.any():
    ax.scatter(yrs[asy_only_mask], S_a[asy_only_mask], marker="*", s=200,
               facecolors="none", edgecolors="crimson", linewidths=1.5,
               zorder=4, label=r"$p_{\mathrm{asy}} < 0.05$ only")
ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("$S$", fontsize=12)
ax.set_title("Spatial polarization of US county per-capita income, 1969–2017",
             fontsize=12)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
path1 = FIG_DIR / "uscounty_S_over_time.png"
fig.savefig(path1, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure → {path1}")

# ── 7. Figure: null distributions (significant years, KDE) ────────────────────
from scipy.stats import gaussian_kde

sig_years = sorted([y for y in YEARS if results[y]['p_perm'] < 0.05])
if len(sig_years) > 4:
    idx = np.linspace(0, len(sig_years) - 1, 4, dtype=int)
    select3 = [sig_years[i] for i in idx]
else:
    select3 = sig_years
print(f"Significant years (p_perm<0.05): {sig_years}, plotting: {select3}")

fig, axs = plt.subplots(1, len(select3), figsize=(4.5 * len(select3), 3.5))
if len(select3) == 1:
    axs = [axs]

for ax, year in zip(axs, select3):
    r = results[year]
    S_perm = r['S_perm']
    kde = gaussian_kde(S_perm)
    x = np.linspace(S_perm.min() - 0.0005, S_perm.max() + 0.0005, 300)
    ax.plot(x, kde(x), color="steelblue", linewidth=2)
    ax.fill_between(x, kde(x), alpha=0.25, color="steelblue")
    ax.axvline(r['S'], color="crimson", linewidth=2,
               label=f"$S_{{\\mathrm{{obs}}}}={r['S']:.4f}$")
    ax.axvline(r['s_star'], color="grey", linewidth=1.5, linestyle="--",
               label=f"$s^*={r['s_star']:.4f}$")
    ax.set_title(str(year), fontsize=12)
    ax.set_xlabel("$S$", fontsize=11)
    if year == select3[0]:
        ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

fig.suptitle(r"Permutation null distributions of $S$ — US county income (significant years)",
             fontsize=12, y=1.01)
fig.tight_layout()
path2 = FIG_DIR / "uscounty_null_dists.png"
fig.savefig(path2, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure → {path2}")

# ── 8. Figure: component maps (3 select years) ────────────────────────────────
print("Drawing component maps…")
select_map = [1969, 1995, 2015]
fig, axs = plt.subplots(1, 3, figsize=(16, 5))

for ax, year in zip(axs, select_map):
    y_col = gdf[str(year)].values.astype(float)
    above = y_col > np.median(y_col)
    h_series = pd.Series(above, index=gdf.index)
    gb = libpysal.graph.Graph.build_block_contiguity(h_series)
    gi = g_us.intersection(gb)
    comp = gi.component_labels.values

    low_ids  = np.where(~above)[0]
    high_ids = np.where( above)[0]
    low_comps  = comp[low_ids]
    high_comps = comp[high_ids]
    n_low  = len(np.unique(low_comps))
    n_high = len(np.unique(high_comps))
    uniq_low  = {c: i for i, c in enumerate(np.unique(low_comps))}
    uniq_high = {c: i for i, c in enumerate(np.unique(high_comps))}

    blues = cm.Blues(np.linspace(0.35, 0.85, max(n_low, 1)))
    reds  = cm.Reds( np.linspace(0.35, 0.85, max(n_high, 1)))
    colors = np.empty(len(gdf), dtype=object)
    for i in low_ids:
        colors[i] = blues[uniq_low[comp[i]]]
    for i in high_ids:
        colors[i] = reds[uniq_high[comp[i]]]

    gdf.plot(color=list(colors), edgecolor="white", linewidth=0.05, ax=ax)
    r = results[year]
    sig_str = " *" if r['p_asy'] < 0.05 else ""
    ax.set_title(
        f"{year}{sig_str}  $S={r['S']:.4f}$\n"
        f"$K_\\cap={r['KI']}$,  $p_{{\\mathrm{{asy}}}}={r['p_asy']:.4f}$",
        fontsize=10,
    )
    ax.axis("off")

low_patch  = mpatches.Patch(color=cm.Blues(0.6), label="Below-median income")
high_patch = mpatches.Patch(color=cm.Reds(0.6),  label="Above-median income")
fig.legend(handles=[low_patch, high_patch], loc="lower center",
           ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle(
    r"Intersection-graph components — US county per-capita income"
    "\n"
    r"(* $p_{\mathrm{asy}} < 0.05$; shading distinguishes components within income group)",
    fontsize=11,
)
fig.tight_layout()
path3 = FIG_DIR / "uscounty_component_maps.png"
fig.savefig(path3, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure → {path3}")

print("\nAll done.")
