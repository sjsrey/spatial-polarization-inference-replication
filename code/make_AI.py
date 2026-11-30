import libpysal
import geopandas
import numpy

rhos = [0.0, 0.3, 0.6, 0.9]

nat = libpysal.examples.load_example("NCOVR")

gdf = geopandas.read_file(nat.get_path("NAT.shp"))

w_rook = libpysal.weights.Rook.from_dataframe(gdf)
w_queen = libpysal.weights.Queen.from_dataframe(gdf)

w_rook.transform = "r"
w_queen.transform = "r"

WQ = w_queen.full()[0]
WR = w_rook.full()[0]
n = w_rook.n

for rho in rhos:
    print(rho)
    AQ = numpy.eye(n) - rho * WQ
    AR = numpy.eye(n) - rho * WR
    AQI = numpy.linalg.inv(AQ)
    ARI = numpy.linalg.inv(AR)
    numpy.save(f"AQI_{rho}", AQI)
    numpy.save(f"ARI_{rho}", ARI)
