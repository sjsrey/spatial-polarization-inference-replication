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


LS = [5, 10, 20, 40]
rook = [True, False]
realizations = 500

# numbers of groups (k) to evaluate
K_vals = [2, 3, 5, 10]  # drop 2 if you only want 3,5,10

lps = libpysal
rng = numpy.random.default_rng(42)

asy_results = []
perm_results = []

for contiguity in rook:
    for L in LS:
        W = lps.weights.lat2W(L, L, rook=contiguity)
        GS = lps.graph.Graph.from_W(W)
        W.transform = "r"
        W = W.full()[0]
        n = GS.n
        for rho in [0.0, 0.3, 0.6, 0.9]:
            print("reg lat", contiguity, L, rho)
            A = numpy.eye(n) - rho * W
            AI = numpy.linalg.inv(A)
            for realization in range(realizations):
                y = AI @ rng.normal(size=(n, 1))

                # loop over different numbers of groups k
                for k in K_vals:
                    if k == 2:
                        # original bipolar (median) case
                        labels = (y >= numpy.median(y)) * 1
                    else:
                        # multipolarization: k equal-probability groups via quantiles
                        # thresholds at 1/k, 2/k, ..., (k-1)/k
                        qs = numpy.linspace(0.0, 1.0, k + 1)[1:-1]
                        cuts = numpy.quantile(y, qs)
                        labels = numpy.digitize(y, cuts)

                    labels = labels.ravel()  # ensure 1D

                    # asymptotic test
                    results = s(GS, labels, rng, permutations=0)
                    row = [
                        rho,
                        n,
                        contiguity,
                        k,
                        results["Z"],
                        results["S"],
                        results["S_star"],
                    ]
                    asy_results.append(row)
                    print("reg_lat", realization, "k", k, row)

                    # permutation test
                    results = s(GS, labels, rng, permutations=999)
                    row = [
                        rho,
                        n,
                        contiguity,
                        k,
                        results["p_sim"],
                        results["S"],
                    ]
                    perm_results.append(row)

df = pandas.DataFrame(
    data=asy_results, columns=["rho", "n", "Rook", "k", "Z", "S", "S_star"]
)
df.to_csv("asy_res_k.csv", index=False)

df = pandas.DataFrame(
    data=perm_results, columns=["rho", "n", "Rook", "k", "p_sim", "S"]
)
df.to_csv("perm_res_k.csv", index=False)
