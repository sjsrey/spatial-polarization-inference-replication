import libpysal
import pandas
import numpy
import networkx


def _getKI(GSN, labels, n):
    H = networkx.Graph()
    H.add_nodes_from(range(n))
    for u, v in GSN.edges:
        if labels[u] == labels[v]:
            H.add_edge(u, v)
    return networkx.number_connected_components(H)


def s(GS, labels, rng, R0=500, permutations=0):
    n = GS.n
    KA = int(numpy.unique(labels).size)
    KS = GS.n_components
    Kstar = max(KA, KS)
    GSN = GS.to_networkx()
    KI = _getKI(GSN, labels, n)
    S = 1 - (KI - Kstar) / (n - Kstar)
    results = {}
    if permutations:
        KI_sim = []
        for _ in range(permutations):
            rlabels = rng.permutation(labels)
            KI_sim.append(_getKI(GSN, rlabels, n))
        KI_sim = numpy.array(KI_sim)
        results["KI_sim"] = KI_sim
        results["S"] = S
        S_sim = 1 - (KI_sim - Kstar) / (n - Kstar)
        results["S_sim"] = S_sim
        results["p_sim"] = (1 + (S_sim >= S).sum()) / (1 + permutations)
        return results

    else:
        pilot_KI = []
        for _ in range(R0):
            rlabels = rng.permutation(labels)
            pilot_KI.append(_getKI(GSN, rlabels, n))

        pilot_KI = numpy.array(pilot_KI)
        alpha = pilot_KI.mean() / n
        beta = pilot_KI.var(ddof=1) / n
        alpha_star = Kstar / n
        d = 1.0 - alpha_star
        s_star = 1.0 - (alpha - alpha_star) / d
        var_S = beta / (d**2) / n
        sd_S = float(numpy.sqrt(max(var_S, 1e-16)))
        Z = (S - s_star) / sd_S
        results["Z"] = Z
        results["pilot_KI"] = pilot_KI
        results["sd_S"] = sd_S
        results["S"] = S
        results["S_star"] = s_star
        results["KI"] = KI
        return results


realizations = 500

lps = libpysal

rng = numpy.random.default_rng(42)

all_results = {}
asy_results = []
perm_results = []
# read nat
import geopandas

NCOVR = libpysal.examples.load_example("NCOVR")
gdf = geopandas.read_file(NCOVR.get_path("NAT.shp"))

for contiguity in ["rook", "queen"]:
    # create graph
    GS = libpysal.graph.Graph.build_contiguity(gdf, rook=contiguity == "rook")
    n = GS.n
    for rho in [0.0, 0.3, 0.6, 0.9]:
        # read in inverse
        head = "ARI"
        if contiguity == "queen":
            head = "AQI"
        inv_name = f"{head}_{rho}.npy"
        print(inv_name)
        AI = numpy.load(inv_name)
        for realization in range(realizations):
            # print(contiguity, L, realization)
            # y = numpy.zeros((n, 1))
            # mp = int(n / 2)
            # y[mp:] = 1
            # labels = y
            y = AI @ rng.normal(size=(n, 1))
            labels = (y >= numpy.median(y)) * 1.0
            results = s(GS, labels, rng, permutations=0)
            row = [
                rho,
                n,
                contiguity,
                results["Z"],
                results["S"],
                results["S_star"],
            ]
            asy_results.append(row)
            print(realization)
            print(row)
            results = s(GS, labels, rng, permutations=999)
            row = [
                rho,
                n,
                contiguity,
                results["p_sim"],
                results["S"],
            ]
            perm_results.append(row)

            print(row)

df = pandas.DataFrame(
    data=asy_results, columns=["rho", "n", "Rook", "Z", "S", "S_star"]
)

df.to_csv("asy_nat_res.csv")

df = pandas.DataFrame(data=perm_results, columns=["rho", "n", "Rook", "p-value", "S"])

df.to_csv("perm_nat_res.csv")
