# Sabit yurume yaricapi R (m) ile V2 verisi; ayni tohumlar (ortak rastgele sayilar).
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sys, os, json, importlib.util
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("g", f"{REPO}/src/instances/generate_v2.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
data = f"{REPO}/data/Distance_Matrix"
for R in (400, 800, 1200):
    g.WALK_MIN_KM = g.WALK_MAX_KM = R / 1000.0
    out = os.path.join(REPO, "data", "radius_sensitivity", f"R{R}")
    os.makedirs(f"{out}/Distance_Matrix", exist_ok=True); os.makedirs(f"{out}/Walking", exist_ok=True)
    for t in range(1, 9):
        D1 = g.read_matrix(os.path.join(data, f"distance_matrix_test{t}.csv"))
        rng = np.random.default_rng(2026 + t)
        F, _, r, walk, st = g.build_v2(D1, g.UNIT_KM_TEST, rng, "original")
        g.write(F, f"{out}/Distance_Matrix/distance_matrix_test{t}_v2.csv")
        n = len(r)
        pd.DataFrame({"employee": range(1, n + 1), "home_node": [2*i+1 for i in range(n)],
                      "alt_node": [2*i+2 for i in range(n)], "walk_distance_units": r,
                      "walk_distance_km": np.round(r * g.UNIT_KM_TEST, 3), "walk_time_min": walk}
                     ).to_csv(f"{out}/Walking/walking_test{t}.csv", index=False)
    print(R, "ok", walk[:3])
