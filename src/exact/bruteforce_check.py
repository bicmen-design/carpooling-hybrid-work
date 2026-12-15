# Brute-force verification of AUGMECON-R on tiny instances.
import itertools, os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import augmecon_r_full_milp as G

SRC = sys.argv[1]  # Distance_Matrix ve Walking klasörlerini içeren proje klasörü


def make_tiny(folder, src_test, emps, owners, sched, model):
    """Write a tiny instance (employees emps of src_test) as test 99."""
    for sub in ["Car_Owner", "Schedule", "Distance_Matrix", "Walking"]:
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    n = len(emps)
    pd.DataFrame([[0, 0]] + [[k + 1, int(e in owners)] for k, e in enumerate(emps)]
                 + [[n + 1, 0]]).to_csv(os.path.join(folder, "Car_Owner", "car_owner_test99.csv"),
                                        header=False, index=False)
    S = np.zeros((n + 2, len(sched[0])))
    S[0] = S[-1] = 1
    for k in range(n):
        S[k + 1] = sched[k]
    pd.DataFrame(S, columns=[str(c + 1) for c in range(S.shape[1])]).to_csv(
        os.path.join(folder, "Schedule", "schedule_test99.csv"))
    D1 = pd.read_csv(f"{SRC}/Distance_Matrix/distance_matrix_test{src_test}.csv", index_col=0).values
    N1 = D1.shape[0] - 2
    idx = [0] + emps + [N1 + 1]
    pd.DataFrame(D1[np.ix_(idx, idx)]).to_csv(os.path.join(folder, "Distance_Matrix", "distance_matrix_test99.csv"))
    D2 = pd.read_csv(f"{SRC}/Distance_Matrix/distance_matrix_test{src_test}_v2.csv", index_col=0).values
    idx2 = [0] + [x for e in emps for x in (2 * e - 1, 2 * e)] + [2 * N1 + 1]
    pd.DataFrame(D2[np.ix_(idx2, idx2)]).to_csv(os.path.join(folder, "Distance_Matrix", "distance_matrix_test99_v2.csv"))
    wk = pd.read_csv(f"{SRC}/Walking/walking_test{src_test}.csv").set_index("employee")
    pd.DataFrame({"employee": range(1, n + 1),
                  "walk_time_min": [wk.loc[e, "walk_time_min"] for e in emps]}).to_csv(
        os.path.join(folder, "Walking", "walking_test99.csv"), index=False)


def brute(inst):
    d, w, office, K, T = inst["d"], inst["w"], inst["office"], inst["K"], inst["T"]
    home = inst["home"]
    owners = [inst["owner_of"][v] for v in inst["A"]]
    a = G.ALPHA
    day_plans = {}
    for t in T:
        att = [i for i in inst["I"] if inst["S"][i, t]]
        plans = {}
        for r in range(1, len(owners) + 1):
            for drv in itertools.combinations([o for o in owners if o in att], r):
                pas = [i for i in att if i not in drv]
                for asg in itertools.product(range(len(drv)), repeat=len(pas)):
                    groups = [[p for p, g in zip(pas, asg) if g == k] for k in range(len(drv))]
                    if any(len(g) > G.Q - 1 for g in groups):
                        continue
                    # each route independently: best (dist, earliest) options
                    route_opts = []
                    for dv, g in zip(drv, groups):
                        opts = []
                        for perm in itertools.permutations(g):
                            for nodes in itertools.product(*[K[p] for p in perm]):
                                seq = [home[dv]] + list(nodes)
                                path = seq + [office]
                                if any(d[(path[k], path[k + 1])] >= G.BIG_D for k in range(len(path) - 1)):
                                    continue
                                dist = sum(d[(path[k], path[k + 1])] for k in range(len(path) - 1))
                                rem, ear = 0.0, 1e9
                                for k in range(len(seq) - 1, -1, -1):
                                    rem += a * d[(path[k], path[k + 1])]
                                    ear = min(ear, G.T_MAX - rem - w[seq[k]])
                                if G.T_MAX - rem < -1e-9:
                                    continue
                                opts.append((round(dist, 2), round(ear, 3)))
                        opts = list(set(opts))
                        route_opts.append(opts)
                    if any(not o for o in route_opts):
                        continue
                    for combo in itertools.product(*route_opts):
                        key = tuple(sorted(drv))
                        val = (round(sum(c[0] for c in combo), 2), round(min(c[1] for c in combo), 3))
                        plans.setdefault(key, set()).add(val)
        # keep per driver set only (dist, earliest)-nondominated
        for k in plans:
            s = plans[k]
            plans[k] = [p for p in s if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in s)]
        day_plans[t] = plans
    pts = set()
    keys = [list(day_plans[t].items()) for t in T]
    for choice in itertools.product(*keys):
        drv_sets = [c[0] for c in choice]
        seq = max(sum(1 for k in range(len(T) - 1) if o in drv_sets[k] and o in drv_sets[k + 1])
                  for o in owners)
        for vals in itertools.product(*[c[1] for c in choice]):
            pts.add((round(sum(v[0] for v in vals), 2), round(min(v[1] for v in vals), 3), seq))
    pts = list(pts)
    front = [p for p in pts if not any(q[0] <= p[0] and q[1] >= p[1] and q[2] <= p[2] and q != p for q in pts)]
    return sorted(front)


if __name__ == "__main__":
    folder = sys.argv[1]
    cases = [
        # src test, employees, owners, schedule (rows=employees, cols=days)
        (5, [1, 2, 3, 5, 9], [1, 2, 3], [[1, 1, 0], [1, 1, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        (7, [1, 2, 3, 4], [1, 2, 3, 4], [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 0, 1]]),
        (1, [7, 10, 1, 2, 3, 4], [7, 10], [[1, 1, 1]] * 6),
    ]
    ok_all = True
    for model in ["V1", "V2"]:
        for src, emps, own, sch in cases:
            make_tiny(folder, src, emps, own, sch, model)
            G.DIR_CAR_OWNER = os.path.join(folder, "Car_Owner"); G.DIR_SCHEDULE = os.path.join(folder, "Schedule")
            G.DIR_DIST = os.path.join(folder, "Distance_Matrix"); G.DIR_WALK = os.path.join(folder, "Walking")
            G.DIR_OUT = os.path.join(folder, "out"); os.makedirs(G.DIR_OUT, exist_ok=True)
            G.run_augmecon_r(99, model)
            fr = pd.read_csv(os.path.join(G.DIR_OUT, f"AUGMECON_R_{model}_Test99_front.csv"))
            aug = sorted((round(r.dist, 2), round(r.time, 3), int(r.seqcar)) for r in fr.itertuples())
            bf = brute(G.read_instance(99, model))
            ok = aug == bf
            ok_all &= ok
            print(model, src, emps, "AUGMECON:", aug, "\n          BRUTE:   ", bf, "OK" if ok else "MISMATCH")
    print("ALL OK" if ok_all else "SOME MISMATCH")
