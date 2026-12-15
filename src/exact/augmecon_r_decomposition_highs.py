"""Decomposition-based AUGMECON-R with the master model solved by HiGHS (scipy.milp).

Same column generation (augmecon_r_decomposition.py) and the same AUGMECON-R loop,
for users without a full Gurobi licence. Produces the exact Pareto front of a test
and stores walking time and meeting-point pickups for every front point.

Usage:  python augmecon_r_decomposition_highs.py --model V2 --tests 1,2,3 --data ../../data --out ../../results/exact_runs/highs
"""
import os, sys, time, argparse
import numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import augmecon_r_decomposition as G


def build(inst, cols, w_max):
    T = inst["T"]; owners = sorted(inst["owner_of"].values())
    idx = {}; n = 0
    for t in T:
        for j in range(len(cols[t])):
            idx[("z", t, j)] = n; n += 1
    for nm in ["X00", "SD", "dist", "s2", "s3"]:
        idx[nm] = n; n += 1
    for v in owners:
        for a in T[:-1]:
            idx[("f", v, a)] = n; n += 1
    rows, lo, hi = [], [], []
    def row(coefs, l, h):
        rows.append(coefs); lo.append(l); hi.append(h)
    for t in T:
        row({idx[("z", t, j)]: 1 for j in range(len(cols[t]))}, 1, 1)
        r = {idx[("z", t, j)]: -cols[t][j]["x0"] for j in range(len(cols[t]))}; r[idx["X00"]] = 1
        row(r, -np.inf, 0)
    r = {idx[("z", t, j)]: -cols[t][j]["dist"] for t in T for j in range(len(cols[t]))}; r[idx["dist"]] = 1
    row(r, 0, 0)
    for v in owners:
        for a, b in zip(T[:-1], T[1:]):
            r = {idx[("f", v, a)]: 1}
            for tt in (a, b):
                for j in range(len(cols[tt])):
                    if v in cols[tt][j]["D"]:
                        r[idx[("z", tt, j)]] = r.get(idx[("z", tt, j)], 0) - 1
            row(r, -1, np.inf)
        r = {idx["SD"]: 1}
        for a in T[:-1]:
            r[idx[("f", v, a)]] = -1
        row(r, 0, np.inf)
    e2row = len(rows); row({idx["X00"]: 1, idx["s2"]: -1}, 0, 0)
    e3row = len(rows); row({idx["SD"]: 1, idx["s3"]: 1}, 0, 0)
    A = lil_matrix((len(rows), n))
    for i, r in enumerate(rows):
        for k, v in r.items():
            A[i, k] = v
    lb = np.zeros(n); ub = np.ones(n)
    integ = np.zeros(n)
    for k, i in idx.items():
        if isinstance(k, tuple) and k[0] == "z":
            integ[i] = 1
    lb[idx["X00"]] = -w_max; ub[idx["X00"]] = G.T_MAX
    ub[idx["SD"]] = len(T) - 1; ub[idx["dist"]] = np.inf; ub[idx["s2"]] = np.inf; ub[idx["s3"]] = np.inf
    return idx, A.tocsr(), np.array(lo, float), np.array(hi, float), lb, ub, integ, e2row, e3row


def run(t):
    inst = G.read_instance(t, MODEL); T = inst["T"]; w_max = max(inst["w"].values())
    t0 = time.time()
    cols, _ = G.build_columns(inst)
    idx, A, lo, hi, lb, ub, integ, r2, r3 = build(inst, cols, w_max)
    n = len(lb)
    def solve(c, e2, e3):
        lo2, hi2 = lo.copy(), hi.copy(); lo2[r2] = hi2[r2] = e2; lo2[r3] = hi2[r3] = e3
        return milp(c, constraints=[LinearConstraint(A, lo2, hi2)], integrality=integ,
                    bounds=Bounds(lb, ub), options=dict(mip_rel_gap=0, time_limit=1800))
    def e(nm):
        v = np.zeros(n); v[idx[nm]] = 1; return v
    def decode(x):
        ch = {}
        for tt in T:
            for j in range(len(cols[tt])):
                if x[idx[("z", tt, j)]] > 0.5: ch[tt] = cols[tt][j]
        return G.evaluate(inst, ch)
    r = solve(e("SD"), -w_max, len(T) - 1); z3min = int(round(r.x[idx["SD"]]))
    eps2 = 0.8 * (G.DIST_RES / 2) / (G.T_MAX + w_max); eps3 = 0.1 * (G.DIST_RES / 2) / (len(T) - 1)
    c = e("dist") - eps2 * e("s2") - eps3 * e("s3")
    pts = []; e3 = len(T) - 1
    while e3 >= z3min:
        e2 = -w_max; first = True; lvl = -1
        while True:
            r = solve(c, e2, e3)
            if r.status != 0:
                if first: e3 = -1
                break
            first = False; ev = decode(r.x); pts.append(ev)
            lvl = max(lvl, ev["seqcar"]); e2 = r.x[idx["X00"]] + G.DELTA / 2
            if e2 > G.T_MAX: break
        if e3 < 0: break
        e3 = min(e3, lvl) - 1
    key = lambda p: (p["dist"], p["seqcar"], round(p["time"], 3))
    uniq = {key(p): p for p in pts}
    P = list(uniq.values())
    front = [p for p in P if not any(q["dist"] <= p["dist"] + 1e-6 and q["seqcar"] <= p["seqcar"] and q["time"] >= p["time"] - 1e-6 and key(q) != key(p) for q in P)]
    return sorted(front, key=key), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="V2", choices=["V1", "V2"])
    ap.add_argument("--tests", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--data", default=G.DATA_DIR)
    ap.add_argument("--out", default=os.path.join(G._REPO, "results", "exact_runs", "highs"))
    a = ap.parse_args()
    MODEL = a.model
    G.DIR_CAR_OWNER, G.DIR_SCHEDULE = os.path.join(a.data, "Car_Owner"), os.path.join(a.data, "Schedule")
    G.DIR_DIST, G.DIR_WALK = os.path.join(a.data, "Distance_Matrix"), os.path.join(a.data, "Walking")
    os.makedirs(a.out, exist_ok=True)
    for t in [int(x) for x in a.tests.split(",")]:
        F, sec = run(t)
        pd.DataFrame(F).to_csv(os.path.join(a.out, f"{MODEL}_front_test{t}.csv"), index=False)
        print(MODEL, "Test", t, "front size", len(F), f"{sec:.1f}s", flush=True)
