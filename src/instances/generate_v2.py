# -*- coding: utf-8 -*-
"""
V2 (alternative pickup point) instance generator - Set 1.

The V1 data (schedules, car owners, distance matrices) are taken unchanged
from the original test set. Each employee i gets one alternative pickup node
a_i near home h_i. Distances of a_i are bounded perturbations of h_i's
distances, so that for every node x

    |d(a_i, x) - d(h_i, x)| <= r_i            (local triangle consistency)

where r_i is the walking distance between home and the alternative point.
Hence using a_i can save a vehicle at most r_i per visit; the large
"artificial" savings of independently drawn random distances are impossible.

Node numbering (same as the earlier V2 files):
    0          dummy origin (all arcs 0)
    2i-1       home of employee i          (i = 1..n)
    2i         alternative point of employee i
    2n+1       workplace
Home <-> own alternative point arc and the diagonal are set to M = 1000,
so the same employee cannot be visited twice on a route.

Modes
    original : V1 matrix used as is (V1 results stay valid).
    metric   : V1 matrix replaced by its shortest-path closure first,
               V2 matrix closed again. Both matrices then satisfy the
               triangle inequality. V1 must be re-run in this mode.

Usage
    python generate_v2.py --data <testproblems dir> --out <dir> --mode original
    python generate_v2.py --case <casestudy dir> --out <dir> --mode original
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

M = 1000.0

# ---------------- default scale (test problems) ----------------------------
# t_ij = 0.5 * d_ij minutes and 30 km/h urban speed  =>  1 unit ~ 0.25 km
UNIT_KM_TEST = 0.25
# ---------------- case study: distances already in km ----------------------
UNIT_KM_CASE = 1.0

WALK_MIN_KM, WALK_MAX_KM = 0.30, 0.80     # walking radius 300-800 m
WALK_SPEED_KMH = 5.0
WORK_BIAS = (0.3, 1.0)                    # a_i lies towards the workplace


def read_matrix(path):
    return pd.read_csv(path, index_col=0).values.astype(float)


def closure(D):
    """Floyd-Warshall shortest-path closure on a real-node block."""
    S = D.copy()
    for k in range(len(S)):
        S = np.minimum(S, S[:, [k]] + S[[k], :])
    return S


def v1_block(D1):
    """Real nodes of V1: homes 1..n and workplace n+1 (dummy 0 removed)."""
    B = D1[1:, 1:].copy()
    np.fill_diagonal(B, 0.0)
    return B


def build_v2(D1, unit_km, rng, mode):
    n = D1.shape[0] - 2
    B = v1_block(D1)                       # (n+1)x(n+1): homes 0..n-1, work n
    if mode == "metric":
        B = closure(B)
    B = np.round(B, 2)

    r = np.round(rng.uniform(WALK_MIN_KM, WALK_MAX_KM, n) / unit_km, 2)
    walk_min = np.round(r * unit_km / WALK_SPEED_KMH * 60.0, 2)

    # real-node indices in the V2 block: home i -> 2i, alt i -> 2i+1, work -> 2n
    N = 2 * n + 1
    W = 2 * n
    V = np.zeros((N, N))
    H = lambda i: 2 * i
    A = lambda i: 2 * i + 1

    # homes and workplace: copied from V1
    for i in range(n):
        for j in range(n):
            V[H(i), H(j)] = B[i, j]
        V[H(i), W] = V[W, H(i)] = B[i, n]

    # alt <-> other homes:  d(h_i,h_j) + U(-r_i, r_i)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            V[A(i), H(j)] = V[H(j), A(i)] = max(
                0.01, B[i, j] + rng.uniform(-r[i], r[i]))
    # alt <-> workplace: biased towards the workplace
    for i in range(n):
        V[A(i), W] = V[W, A(i)] = max(
            0.01, B[i, n] - r[i] * rng.uniform(*WORK_BIAS))
    # alt <-> alt: sample inside both admissible intervals
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = V[H(i), A(j)], V[A(i), H(j)]
            lo = max(c1 - r[i], c2 - r[j], 0.01)
            hi = min(c1 + r[i], c2 + r[j])
            V[A(i), A(j)] = V[A(j), A(i)] = rng.uniform(lo, hi)
    # home <-> own alt: walking distance (used only for closure / checks)
    for i in range(n):
        V[H(i), A(i)] = V[A(i), H(i)] = r[i]

    if mode == "metric":
        V = closure(V)
    V = np.round(V, 2)

    # ---- checks ----------------------------------------------------------
    tol = 0.011 + 1e-9
    worst = 0.0
    for i in range(n):
        diff = np.abs(V[A(i), :] - V[H(i), :])
        diff[[H(i), A(i)]] = 0.0
        worst = max(worst, float((diff - r[i]).max()))
    local_ok = worst <= tol
    if mode == "original":
        assert np.allclose(V[np.ix_(range(0, W, 2), range(0, W, 2))],
                           np.round(B[:n, :n], 2)), "V1 block changed"

    # ---- to file layout: dummy 0, homes odd, alts even, work 2n+1 ---------
    F = np.zeros((N + 1, N + 1))
    F[1:, 1:] = V
    F[0, :] = F[:, 0] = 0.0
    for i in range(n):
        F[2 * i + 1, 2 * i + 2] = F[2 * i + 2, 2 * i + 1] = M
    np.fill_diagonal(F, M)

    V1out = None
    if mode == "metric":
        # V1 must use the same network as V2: take the home/work block of
        # the closed V2 matrix (alt points are real locations a car may pass)
        idx = list(range(0, W, 2)) + [W]
        V1out = np.zeros_like(D1)
        V1out[1:, 1:] = V[np.ix_(idx, idx)]
        V1out[0, :] = V1out[:, 0] = 0.0
        np.fill_diagonal(V1out, M)

    stats = dict(
        n=n,
        local_consistency_ok=bool(local_ok),
        max_violation_of_local_bound=round(worst, 4),
        walk_km_mean=round(float((r * unit_km).mean()), 3),
        walk_min_mean=round(float(walk_min.mean()), 2),
        alt_to_work_saving_mean_units=round(
            float((V[[H(i) for i in range(n)], W]
                   - V[[A(i) for i in range(n)], W]).mean()), 3),
    )
    return F, V1out, r, walk_min, stats


def write(F, path):
    pd.DataFrame(F).to_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="testproblems directory")
    ap.add_argument("--case", help="casestudy directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["original", "metric"], default="original")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}

    jobs = []
    if a.data:
        for t in range(1, 25):
            jobs.append((f"test{t}",
                         os.path.join(a.data, f"distance_matrix_test{t}.csv"),
                         UNIT_KM_TEST, a.seed + t))
    if a.case:
        jobs.append(("case_study",
                     os.path.join(a.case, "case_study_distance_matrix.csv"),
                     UNIT_KM_CASE, a.seed + 999))

    for name, path, unit, seed in jobs:
        rng = np.random.default_rng(seed)
        D1 = read_matrix(path)
        F, V1out, r, walk, st = build_v2(D1, unit, rng, a.mode)
        write(F, os.path.join(a.out, f"distance_matrix_{name}_v2.csv"))
        if V1out is not None:
            write(V1out, os.path.join(a.out, f"distance_matrix_{name}_v1metric.csv"))
        n = len(r)
        pd.DataFrame({
            "employee": range(1, n + 1),
            "home_node": [2 * i + 1 for i in range(n)],
            "alt_node": [2 * i + 2 for i in range(n)],
            "walk_distance_units": r,
            "walk_distance_km": np.round(r * unit, 3),
            "walk_time_min": walk,
        }).to_csv(os.path.join(a.out, f"walking_{name}.csv"), index=False)
        st.update(seed=seed, mode=a.mode, unit_km=unit)
        report[name] = st

    with open(os.path.join(a.out, "generation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    bad = [k for k, v in report.items() if not v["local_consistency_ok"]]
    print(f"{len(report)} instances written to {a.out}; "
          f"local-consistency failures: {bad or 'none'}")


if __name__ == "__main__":
    main()
