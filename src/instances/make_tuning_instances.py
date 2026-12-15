# -*- coding: utf-8 -*-
"""Parametre ayari icin TEST SETINDEN AYRI orneklerin uretimi.

Orijinal testmaker_ver2.py ile ayni kurallar (rastgele simetrik mesafe [0,100),
arac sahibi orani, gunluk ofis orani, gunluk uygunluk kontrolu), ama sabit
tohumlarla ve test 101-103 numaralariyla. Profiller onceki ayar orneklerini
(Test 6, 11, 21) yansitir:
    101: n=10, arac sahibi %80, ofis %100
    102: n=30, arac sahibi %50, ofis %50
    103: n=50, arac sahibi %80, ofis %50
V2 matrisleri ve yurume sureleri generate_v2.py'deki ayni kural ve modla
(original) uretilir.
Kullanim: python make_tuning_instances.py <cikti klasoru>
"""
import os
import sys
import random
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_v2 as G2

PROFILES = {101: (10, 0.8, 1.0), 102: (30, 0.5, 0.5), 103: (50, 0.8, 0.5)}
SEED = 777
DAYS = 5


def distance_matrix(n, rng):
    a = np.round(rng.random((n + 2, n + 2)) * 100, 2)
    D = np.tril(a) + np.tril(a, -1).T
    np.fill_diagonal(D, 1000)
    D[0, 1:] = 0.0
    D[1:, 0] = 0.0
    return D


def feasible(owner, sched, workers):
    for l in range(sched.shape[1]):
        inter = sum(1 for j in range(sched.shape[0] - 1) if sched[j][l] == 1 and owner[j] == 1)
        if inter * 5 < workers:
            return False
    return True


def main(out):
    for sub in ["Car_Owner", "Schedule", "Distance_Matrix", "Walking"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for tid, (n, y, z) in PROFILES.items():
        random.seed(SEED + tid)
        rng = np.random.default_rng(SEED + tid)
        owner = np.zeros(n + 2)
        cnt = 0
        while cnt < n * y:
            r = random.randint(1, n)
            if owner[r] == 0:
                owner[r] = 1
                cnt += 1
        workers = n * z
        sched = np.zeros((n + 2, DAYS))
        sched[0] = 1.0
        sched[-1] = 1.0
        ok = False
        while not ok:
            sched[1:-1, :] = 0
            for l in range(DAYS):
                c = 0
                while c < workers:
                    r = random.randint(1, n)
                    if sched[r][l] == 0:
                        sched[r][l] = 1
                        c += 1
            ok = feasible(owner, sched, workers)
        D = distance_matrix(n, rng)
        pd.DataFrame(owner).to_csv(os.path.join(out, "Car_Owner", f"car_owner_test{tid}.csv"), header=False)
        pd.DataFrame(sched, columns=[str(i) for i in range(1, DAYS + 1)]).to_csv(
            os.path.join(out, "Schedule", f"schedule_test{tid}.csv"))
        pd.DataFrame(D).to_csv(os.path.join(out, "Distance_Matrix", f"distance_matrix_test{tid}.csv"))
        # V2: alternatif noktalar + yurume (Set 1 ile ayni kural)
        F, _, r, walk, st = G2.build_v2(D, G2.UNIT_KM_TEST, np.random.default_rng(SEED + 1000 + tid), "original")
        G2.write(F, os.path.join(out, "Distance_Matrix", f"distance_matrix_test{tid}_v2.csv"))
        pd.DataFrame({"employee": range(1, n + 1), "home_node": [2 * i + 1 for i in range(n)],
                      "alt_node": [2 * i + 2 for i in range(n)], "walk_distance_units": r,
                      "walk_distance_km": np.round(r * G2.UNIT_KM_TEST, 3), "walk_time_min": walk}
                     ).to_csv(os.path.join(out, "Walking", f"walking_test{tid}.csv"), index=False)
        rows = [(0, 0)]
        for i in range(1, n + 1):
            rows += [(2 * i - 1, int(owner[i])), (2 * i, 0)]
        rows.append((2 * n + 1, 0))
        pd.DataFrame(rows).to_csv(os.path.join(out, "Car_Owner", f"car_owner_test{tid}_v2.csv"),
                                  header=False, index=False)
        print(f"test{tid}: n={n}, arac sahibi={int(owner.sum())}, "
              f"gunluk ofis={sched[1:-1].sum(0).astype(int).tolist()}, V2 tutarlilik={st['local_consistency_ok']}")


if __name__ == "__main__":
    main(sys.argv[1])
