"""Regenerate mexico_null_dists.png (Figure 9) — KDE, significant years only."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import libpysal
import networkx as nx
from scipy.stats import norm, gaussian_kde
from pathlib import Path

FIG_DIR = Path(__file__).parent / "fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [1940, 1950, 1960, 1970, 1980, 1990, 2000]
COLS  = [f'PCGDP{y}' for y in YEARS]

pth = libpysal.examples.get_path('mexicojoin.shp')
gdf = gpd.read_file(pth).set_crs("EPSG:4326")
g_queen = libpysal.graph.Graph.build_contiguity(gdf, rook=False)

n     = g_queen.n
KS    = g_queen.n_components
KA    = 2
Kstar = max(KS, KA)
GSN   = g_queen.to_networkx()

def _KI(labels_dict):
    H = nx.Graph()
    H.add_nodes_from(GSN.nodes())
    for u, v in GSN.edges():
        if labels_dict[u] == labels_dict[v]:
            H.add_edge(u, v)
    return nx.number_connected_components(H)

def s_inference(y, rng, R0=499, R=999):
    labels = (y > np.median(y)).astype(int)
    ld = dict(zip(gdf.index, labels))
    KI_obs = _KI(ld)
    S_obs  = 1.0 - (KI_obs - Kstar) / (n - Kstar)
    KI_null = np.array([_KI(dict(zip(gdf.index, rng.permutation(labels))))
                        for _ in range(R0 + R)])
    KI_pilot  = KI_null[:R0]
    alpha_cap = KI_pilot.mean() / n
    alpha_star = Kstar / n
    d          = 1.0 - alpha_star
    s_star     = 1.0 - (alpha_cap - alpha_star) / d
    beta_cap   = KI_pilot.var(ddof=1) / n
    sd_S       = float(np.sqrt(max(beta_cap / (d**2) / n, 1e-16)))
    Z          = (S_obs - s_star) / sd_S
    p_asy      = float(1.0 - norm.cdf(Z))
    S_perm     = 1.0 - (KI_null[R0:] - Kstar) / (n - Kstar)
    p_perm     = float((1 + (S_perm >= S_obs).sum()) / (1 + R))
    return dict(S=S_obs, s_star=s_star, p_asy=p_asy, p_perm=p_perm, S_perm=S_perm)

rng = np.random.default_rng(42)
results = {}
for year, col in zip(YEARS, COLS):
    results[year] = s_inference(gdf[col].values.astype(float), rng)
    print(f"{year}  p_perm={results[year]['p_perm']:.3f}")

# Select 2 most significant years by permutation p-value
select = sorted(YEARS, key=lambda y: results[y]['p_perm'])[:2]
select = sorted(select)
print(f"Selected years: {select}")

fig, axs = plt.subplots(1, len(select), figsize=(5 * len(select), 3.5))
if len(select) == 1:
    axs = [axs]

for ax, year in zip(axs, select):
    r = results[year]
    S_perm = r['S_perm']
    kde = gaussian_kde(S_perm)
    x = np.linspace(S_perm.min() - 0.01, S_perm.max() + 0.01, 300)
    ax.plot(x, kde(x), color="steelblue", linewidth=2)
    ax.fill_between(x, kde(x), alpha=0.25, color="steelblue")
    ax.axvline(r['S'], color="crimson", linewidth=2,
               label=f"$S_{{\\mathrm{{obs}}}}={r['S']:.3f}$")
    ax.axvline(r['s_star'], color="grey", linewidth=1.5, linestyle="--",
               label=f"$s^*={r['s_star']:.3f}$")
    ax.set_title(str(year), fontsize=12)
    ax.set_xlabel("$S$", fontsize=11)
    if year == select[0]:
        ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

fig.suptitle(r"Permutation null distributions of $S$ — Mexican state income",
             fontsize=12, y=1.01)
fig.tight_layout()
out = FIG_DIR / "mexico_null_dists.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {out}")
