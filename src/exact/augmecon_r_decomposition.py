# -*- coding: utf-8 -*-
"""
V1 / V2 araç paylaşım modeli için kesin Pareto cephesi:
AYRIŞTIRMA TABANLI AUGMECON-R

Neden?  V2'de tam MILP (zaman değişkenleri + big-M) Test 1'de bile payoff
aşamasında 1 saatlik sınırlara takıldı. Aynı modeli kesinliği bozmadan iki
aşamada çözüyoruz:

1. aşama – günlük kesin cepheler (tam sayım)
   Haftalık amaçlar günlere ayrışır: Z1 = Σ_t mesafe_t, Z2 = min_t x0_t;
   Z3 yalnızca günlük SÜRÜCÜ KÜMELERİNE bağlıdır. Dolayısıyla her gün t ve
   her uygun sürücü kümesi D için yalnızca günün (mesafe, x0) Pareto
   cephesini bilmek yeterlidir (sürücü kümeleri sabitken haftalık bir Pareto
   noktası, günlük Pareto noktalarının birleşimidir; mesafe toplamı ve min x0
   monotondur). Bu cephe şöyle hesaplanır:
     - her sürücü v ve yolcu kümesi S (|S| <= 4) için tüm sıralar ve tüm alım
       düğümü (ev / alternatif nokta) seçimleri taranır -> rota cephesi;
     - yolcuların sürücülere bölünmesi alt küme DP'si ile kesin olarak taranır.
   Kısıtlar tam modelle aynıdır: kapasite 5, sürücü evden çıkar, ofisteki
   her çalışan tam bir kez alınır, rota süresi <= 120 dk, x0 = min (120 -
   kalan süre - yürüme süresi).

2. aşama – ana model (MILP) + AUGMECON-R
   z[t,j]: gün t için sütun j (sürücü kümesi + günlük Pareto seçeneği).
   Σ_j z = 1 ; Z1 = Σ c z ; X00 <= Σ_j x0_tj z_tj ; ardışık sürüş ve SD
   önceki modeldeki gibi. AUGMECON-R döngüsü önceki kodla aynıdır.

Doğrulama: V1 Test 1-8'de tam MILP ile elde edilen kesin cepheler birebir
yeniden üretilmelidir (bkz. OKUBENI).
"""
import os
import json
import time
import itertools

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

# ============================================================
# 0) GENEL AYARLAR
# ============================================================
MODEL = "V2"                 # "V1" veya "V2"
CASES = list(range(1, 9))    # Test 1-8
TIME_LIMIT = 3600            # ana model alt problemi başına saniye
THREADS = 0
ALPHA = 0.5                  # t_ij = ALPHA * d_ij (dk)
T_MAX = 120.0
Q = 5                        # araç kapasitesi (sürücü dahil)
DELTA = 0.005                # X00 ızgara adımı (kesin)
DIST_RES = 0.01              # mesafe çözünürlüğü
BIG_D = 1000.0

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.environ.get("CARPOOL_DATA", os.path.join(_REPO, "data"))
DIR_CAR_OWNER = os.path.join(DATA_DIR, "Car_Owner")
DIR_SCHEDULE = os.path.join(DATA_DIR, "Schedule")
DIR_DIST = os.path.join(DATA_DIR, "Distance_Matrix")
DIR_WALK = os.path.join(DATA_DIR, "Walking")
DIR_OUT = os.environ.get("CARPOOL_OUT", os.path.join(_REPO, "results", "exact_runs/decomposition"))
os.makedirs(DIR_OUT, exist_ok=True)


# ============================================================
# 1) VERİ OKUMA
# ============================================================
def read_car_owner(case_id):
    raw = pd.read_csv(os.path.join(DIR_CAR_OWNER, f"car_owner_test{case_id}.csv"),
                      header=None)
    if raw.shape[1] == 1:
        s = pd.Series(raw.iloc[:, 0].astype(float).astype(int).values,
                      index=range(len(raw)))
    else:
        s = pd.Series(raw.iloc[:, 1].astype(float).astype(int).values,
                      index=raw.iloc[:, 0].astype(int).values)
    return s


def read_schedule(case_id):
    S = pd.read_csv(os.path.join(DIR_SCHEDULE, f"schedule_test{case_id}.csv"),
                    index_col=0)
    S.columns = S.columns.astype(int)
    S.index = S.index.astype(int)
    return S.astype(float).astype(int)


def read_distance(path):
    D = pd.read_csv(path, index_col=0)
    D.columns = D.columns.astype(int)
    D.index = D.index.astype(int)
    return D.astype(float)


def read_instance(case_id, model):
    """Ortak veri yapısı:
        I      : çalışanlar 1..n
        K[i]   : çalışanın alım düğümleri (V1: [i], V2: [2i-1, 2i])
        home[i]: ev düğümü
        A      : sürücü düğümleri (araç sahiplerinin ev düğümleri)
        owner_of[v]: sürücü düğümünün çalışanı
        w[p]   : düğüm p'den alınınca yürüme süresi (ev: 0)
        nodes  : tüm alım düğümleri, office: iş yeri düğümü
    """
    O = read_car_owner(case_id)
    S_raw = read_schedule(case_id)
    n = len(S_raw.index) - 2 if 0 in S_raw.index else len(S_raw.index)
    I = list(range(1, n + 1))
    T = sorted(S_raw.columns.tolist())
    S = {(i, t): int(S_raw.loc[i, t]) for i in I for t in T}
    owners = [i for i in I if int(O.loc[i]) == 1]

    if model == "V1":
        D = read_distance(os.path.join(DIR_DIST, f"distance_matrix_test{case_id}.csv"))
        K = {i: [i] for i in I}
        home = {i: i for i in I}
        office = n + 1
        w = {i: 0.0 for i in I}
    elif model == "V2":
        D = read_distance(os.path.join(DIR_DIST, f"distance_matrix_test{case_id}_v2.csv"))
        K = {i: [2 * i - 1, 2 * i] for i in I}
        home = {i: 2 * i - 1 for i in I}
        office = 2 * n + 1
        wk = pd.read_csv(os.path.join(DIR_WALK, f"walking_test{case_id}.csv"))
        wmap = dict(zip(wk["employee"].astype(int), wk["walk_time_min"].astype(float)))
        w = {}
        for i in I:
            w[2 * i - 1] = 0.0
            w[2 * i] = float(wmap[i])
    else:
        raise ValueError("MODEL 'V1' veya 'V2' olmalı")

    if int(D.index.max()) != office:
        raise ValueError(f"test{case_id}: mesafe matrisi boyutu beklenenden farklı "
                         f"(son düğüm {D.index.max()}, beklenen {office})")

    nodes = [p for i in I for p in K[i]]
    emp_of = {p: i for i in I for p in K[i]}
    A = [home[i] for i in owners]
    owner_of = {home[i]: i for i in owners}
    d = {(i, j): float(D.loc[i, j]) for i in [0] + nodes for j in nodes + [office]}
    return dict(case_id=case_id, model=model, n=n, I=I, T=T, S=S, K=K, home=home,
                A=A, owner_of=owner_of, emp_of=emp_of, w=w, nodes=nodes,
                office=office, d=d)



# ============================================================
# 2) GÜNLÜK KESİN CEPHELER (ayrıştırma, 1. aşama)
# ============================================================
INF = float("inf")


def _pareto_insert(front, lab):
    """front: [(dist, x0, payload)], dist min / x0 max. Yerinde günceller."""
    d0, x0 = lab[0], lab[1]
    for f in front:
        if f[0] <= d0 + 1e-9 and f[1] >= x0 - 1e-9:
            return
    front[:] = [f for f in front if not (d0 <= f[0] + 1e-9 and x0 >= f[1] - 1e-9)]
    front.append(lab)


class DailyEnumerator:
    """Bir sürücünün belirli bir yolcu kümesini taşıdığı rotalar için (mesafe, x0)
    cephesi ve verilen sürücü kümesi için günün kesin (mesafe, x0) cephesi."""

    def __init__(self, inst):
        self.inst = inst
        self.d, self.w, self.K = inst["d"], inst["w"], inst["K"]
        self.home, self.office = inst["home"], inst["office"]
        self.route_cache = {}
        self.day_cache = {}

    def route_options(self, v, S):
        """v: sürücü çalışan, S: yolcu çalışan kümesi (frozenset).
        Tüm sıralar ve tüm alım düğümü seçimleri; (mesafe, x0) cephesi."""
        key = (v, S)
        if key in self.route_cache:
            return self.route_cache[key]
        d, w, off = self.d, self.w, self.office
        h = self.home[v]
        front = []
        for perm in itertools.permutations(sorted(S)):
            for nodes in itertools.product(*[self.K[i] for i in perm]):
                seq = (h,) + nodes
                dist = 0.0
                ok = True
                for a, b in zip(seq, seq[1:] + (off,)):
                    dab = d[(a, b)]
                    if dab >= BIG_D:
                        ok = False
                        break
                    dist += dab
                if not ok or ALPHA * dist > T_MAX + 1e-9:
                    continue
                rem, x0 = 0.0, INF
                path = seq + (off,)
                for k in range(len(seq) - 1, -1, -1):
                    rem += ALPHA * d[(path[k], path[k + 1])]
                    val = T_MAX - rem - w[path[k]]
                    if val < x0:
                        x0 = val
                _pareto_insert(front, (round(dist, 6), round(x0, 6), seq))
        self.route_cache[key] = front
        return front

    def day_front(self, workers, drivers):
        """workers: o gün ofisteki çalışanlar, drivers: sürücü kümesi.
        Yolcuların sürücülere bölünmesi üzerinde alt küme DP'si (kesin)."""
        key = (workers, drivers)
        if key in self.day_cache:
            return self.day_cache[key]
        P = sorted(workers - drivers)
        p = len(P)
        full = (1 << p) - 1
        F = {0: [(0.0, INF, ())]}
        for v in sorted(drivers):
            G = {}
            for mask, labs in F.items():
                rest = full & ~mask
                sub = rest
                while True:
                    if bin(sub).count("1") <= Q - 1:
                        S = frozenset(P[i] for i in range(p) if sub >> i & 1)
                        ropts = self.route_options(v, S)
                        if ropts:
                            tgt = G.setdefault(mask | sub, [])
                            for (ld, lx, lr) in labs:
                                for (od, ox, oseq) in ropts:
                                    _pareto_insert(tgt, (ld + od, min(lx, ox), lr + (oseq,)))
                    if sub == 0:
                        break
                    sub = (sub - 1) & rest
            F = G
        front = sorted(F.get(full, []))
        self.day_cache[key] = front
        return front


def build_columns(inst):
    """Her gün için tüm (sürücü kümesi, günlük Pareto seçeneği) sütunları."""
    T, S, I = inst["T"], inst["S"], inst["I"]
    owners = sorted(inst["owner_of"].values())
    en = DailyEnumerator(inst)
    cols = {}
    n_sets = 0
    for t in T:
        Wt = frozenset(i for i in I if S[i, t] == 1)
        Ot = [i for i in owners if i in Wt]
        cols[t] = []
        if not Wt:
            cols[t].append(dict(D=frozenset(), dist=0.0, x0=T_MAX, routes=()))
            continue
        for k in range(1, len(Ot) + 1):
            if len(Wt) - k > (Q - 1) * k:
                continue
            for Dset in itertools.combinations(Ot, k):
                Dset = frozenset(Dset)
                n_sets += 1
                for (dist, x0, routes) in en.day_front(Wt, Dset):
                    cols[t].append(dict(D=Dset, dist=dist, x0=x0, routes=routes))
        if not cols[t]:
            raise RuntimeError(f"gün {t}: uygun sürücü kümesi yok")
    return cols, n_sets


# ============================================================
# 3) ANA MODEL (2. aşama) – günlük sütun seçimi
# ============================================================
class Master:
    """z[t,j] ∈ {0,1}: gün t için sütun j.  Σ_j z = 1.
       dist = Σ c z ;  X00 <= Σ_j x0_tj z_tj (her gün) ;
       f_vt >= W_vt + W_v,t+1 - 1 ;  SD >= Σ_t f_vt ;  W_vt = Σ_{j: v∈D_j} z_tj"""

    def __init__(self, inst, cols, w_max):
        self.inst, self.cols = inst, cols
        T = inst["T"]
        owners = sorted(inst["owner_of"].values())
        m = gp.Model("Master")
        m.Params.OutputFlag = 0
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = 1e-7
        m.Params.TimeLimit = TIME_LIMIT
        m.Params.DualReductions = 0
        if THREADS:
            m.Params.Threads = THREADS
        self.z = {(t, j): m.addVar(vtype=GRB.BINARY, name=f"z[{t},{j}]")
                  for t in T for j in range(len(cols[t]))}
        self.X00 = m.addVar(lb=-w_max, ub=T_MAX, name="X00")
        self.SD = m.addVar(lb=0.0, ub=len(T) - 1, name="SD")
        self.dist = m.addVar(lb=0.0, name="dist")
        self.s2 = m.addVar(lb=0.0, name="s2")
        self.s3 = m.addVar(lb=0.0, name="s3")
        for t in T:
            m.addConstr(gp.quicksum(self.z[t, j] for j in range(len(cols[t]))) == 1)
            m.addConstr(self.X00 <= gp.quicksum(cols[t][j]["x0"] * self.z[t, j]
                                                 for j in range(len(cols[t]))))
        m.addConstr(self.dist == gp.quicksum(cols[t][j]["dist"] * self.z[t, j]
                                             for t in T for j in range(len(cols[t]))))
        Wexpr = {(v, t): gp.quicksum(self.z[t, j] for j in range(len(cols[t]))
                                     if v in cols[t][j]["D"])
                 for v in owners for t in T}
        for v in owners:
            fs = []
            for a, b in zip(T[:-1], T[1:]):
                f = m.addVar(lb=0.0, ub=1.0, name=f"f[{v},{a}]")
                m.addConstr(f >= Wexpr[v, a] + Wexpr[v, b] - 1)
                fs.append(f)
            if fs:
                m.addConstr(self.SD >= gp.quicksum(fs))
        self.c_e2 = m.addConstr(self.X00 - self.s2 == -w_max, name="e2")
        self.c_e3 = m.addConstr(self.SD + self.s3 == len(T) - 1, name="e3")
        m.update()
        self.m = m

    def chosen(self):
        T = self.inst["T"]
        return {t: self.cols[t][max(range(len(self.cols[t])), key=lambda j: self.z[t, j].X)]
                for t in T}


# ============================================================
# 4) YARDIMCI
# ============================================================
def status_txt(code):
    return {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.INFEASIBLE: "INFEASIBLE", GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.SUBOPTIMAL: "SUBOPTIMAL", GRB.INTERRUPTED: "INTERRUPTED"}.get(code, str(code))


def solve(m):
    m.optimize()
    st = status_txt(m.Status)
    gap = None
    if m.SolCount > 0:
        gap = 0.0 if m.Status == GRB.OPTIMAL else float(m.MIPGap) * 100
    return st, float(m.Runtime), gap


def evaluate(inst, chosen):
    """Seçilen günlük rotalardan amaçları bağımsız olarak yeniden hesaplar."""
    d, w, off, T = inst["d"], inst["w"], inst["office"], inst["T"]
    emp_of = inst["emp_of"]
    dist, earliest, walk, alt = 0.0, T_MAX, 0.0, 0
    owners = sorted(inst["owner_of"].values())
    drive = {v: [0] * len(T) for v in owners}
    seen = {}
    for t in T:
        for seq in chosen[t]["routes"]:
            drive[emp_of[seq[0]]][T.index(t)] = 1
            path = list(seq) + [off]
            dist += sum(d[(path[k], path[k + 1])] for k in range(len(path) - 1))
            rem = 0.0
            for k in range(len(seq) - 1, -1, -1):
                rem += ALPHA * d[(path[k], path[k + 1])]
                earliest = min(earliest, T_MAX - rem - w[path[k]])
                if w[path[k]] > 0:
                    walk += w[path[k]]
                    alt += 1
            for p in seq:
                seen[(emp_of[p], t)] = seen.get((emp_of[p], t), 0) + 1
    # her ofisteki çalışan tam bir kez alınmış mı
    for i in inst["I"]:
        for t in T:
            assert seen.get((i, t), 0) == inst["S"][i, t], f"atama hatası: çalışan {i}, gün {t}"
    sd = max((sum(a and b for a, b in zip(x[:-1], x[1:])) for x in drive.values()), default=0)
    return dict(dist=round(dist, 2), time=round(earliest, 3), seqcar=int(sd),
                walk_min_total=round(walk, 2), alt_pickups=alt)


def routes_to_json(inst, chosen):
    out = []
    for t in inst["T"]:
        for seq in chosen[t]["routes"]:
            out.append(dict(day=t, driver=inst["emp_of"][seq[0]],
                            stops=[dict(node=p, employee=inst["emp_of"][p],
                                        alt=bool(inst["w"][p] > 0)) for p in seq]))
    return out


# ============================================================
# 5) AUGMECON-R (ana model üzerinde)
# ============================================================
def lexicographic(M, order):
    m = M.m
    expr = {"dist": (M.dist, GRB.MINIMIZE), "time": (M.X00, GRB.MAXIMIZE),
            "seq": (M.SD, GRB.MINIMIZE)}
    tmp, rt, sts = [], 0.0, []
    for k in order:
        e, sense = expr[k]
        m.setObjective(e, sense)
        st, r, _ = solve(m)
        rt += r
        sts.append(st)
        if m.SolCount == 0:
            break
        val = e.X
        tmp.append(m.addConstr(e <= val + 1e-4 if sense == GRB.MINIMIZE else e >= val - 1e-4))
    row = dict(dist=M.dist.X, time=M.X00.X, seq=M.SD.X) if m.SolCount else None
    for c in tmp:
        m.remove(c)
    m.update()
    return row, rt, sts


def run_augmecon_r(case_id, model=MODEL):
    tag = f"{model}_Test{case_id}"
    inst = read_instance(case_id, model)
    T = inst["T"]
    w_max = max(inst["w"].values()) if inst["w"] else 0.0
    t_enum = time.perf_counter()
    cols, n_sets = build_columns(inst)
    t_enum = time.perf_counter() - t_enum
    n_cols = sum(len(v) for v in cols.values())
    print(f"\n=== {tag}: n={inst['n']}, araç sahibi={len(inst['A'])} | "
          f"{n_sets} (gün, sürücü kümesi), {n_cols} sütun, sayım {t_enum:.1f}s ===")
    M = Master(inst, cols, w_max)
    m = M.m

    pay, pay_rt, pay_st = [], 0.0, []
    for order in [("dist", "time", "seq"), ("time", "dist", "seq"), ("seq", "dist", "time")]:
        r, t_, s_ = lexicographic(M, order)
        pay.append(r); pay_rt += t_; pay_st += s_
    if any(r is None for r in pay):
        raise RuntimeError(f"{tag}: payoff tablosu tamamlanamadı: {pay_st}")
    z3_min = int(round(min(r["seq"] for r in pay)))
    print(f"payoff: time [{min(r['time'] for r in pay):.3f}, {max(r['time'] for r in pay):.3f}], "
          f"seq [{min(r['seq'] for r in pay):.0f}, {max(r['seq'] for r in pay):.0f}], "
          f"süre {pay_rt:.1f}s")

    s2_max = T_MAX + w_max
    s3_max = float(len(T) - 1)
    eps2 = 0.8 * (DIST_RES / 2.0) / s2_max
    eps3 = 0.1 * (DIST_RES / 2.0) / s3_max
    m.setObjective(M.dist - eps2 * M.s2 - eps3 * M.s3, GRB.MINIMIZE)

    log, points = [], []
    e3 = len(T) - 1
    t_start = time.perf_counter()
    while e3 >= z3_min:
        M.c_e3.RHS = e3
        e2 = -w_max
        first = True
        level_seq_max = -1
        while True:
            M.c_e2.RHS = e2
            st, rt, gap = solve(m)
            rec = dict(e3=e3, e2=round(e2, 4), status=st, runtime=round(rt, 3), gap_pct=gap)
            if m.SolCount == 0:
                log.append(rec)
                if first:
                    e3 = -1
                break
            first = False
            ch = M.chosen()
            ev = evaluate(inst, ch)
            x00, sd = M.X00.X, int(round(M.SD.X))
            rec.update(dist=round(M.dist.X, 2), time=round(x00, 3), seqcar=sd,
                       check_dist=ev["dist"], check_time=ev["time"], check_seqcar=ev["seqcar"])
            log.append(rec)
            points.append(dict(dist=ev["dist"], time=ev["time"], seqcar=ev["seqcar"],
                               walk_min_total=ev["walk_min_total"], alt_pickups=ev["alt_pickups"],
                               status=st, gap_pct=gap, e2=round(e2, 4), e3=e3,
                               routes=routes_to_json(inst, ch)))
            level_seq_max = max(level_seq_max, sd)
            e2 = x00 + DELTA / 2.0
            if e2 > T_MAX:
                break
        if e3 < 0:
            break
        e3 = min(e3, level_seq_max) - 1
    total_rt = time.perf_counter() - t_start + pay_rt + t_enum

    def dominates(a, b):
        return (a["dist"] <= b["dist"] + 1e-6 and a["time"] >= b["time"] - 1e-6
                and a["seqcar"] <= b["seqcar"]
                and (a["dist"] < b["dist"] - 1e-6 or a["time"] > b["time"] + 1e-6
                     or a["seqcar"] < b["seqcar"]))
    uniq = {}
    for p in points:
        uniq.setdefault((round(p["dist"], 2), round(p["time"], 3), p["seqcar"]), p)
    pts = list(uniq.values())
    front = [p for p in pts if not any(dominates(q, p) for q in pts if q is not p)]
    front.sort(key=lambda p: (p["seqcar"], -p["time"], p["dist"]))
    certified = all(p["status"] == "OPTIMAL" for p in front) and \
        all(r["status"] in ("OPTIMAL", "INFEASIBLE", "INF_OR_UNBD") for r in log)

    base = os.path.join(DIR_OUT, f"AUGMECON_R_{tag}")
    pd.DataFrame(log).to_csv(base + "_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in p.items() if k != "routes"} for p in front]) \
        .to_csv(base + "_front.csv", index=False, encoding="utf-8-sig")
    with open(base + "_routes.json", "w", encoding="utf-8") as fh:
        json.dump([dict(dist=p["dist"], time=p["time"], seqcar=p["seqcar"], routes=p["routes"])
                   for p in front], fh, ensure_ascii=False, indent=1)
    summary = dict(TestNo=case_id, Model=model, n=inst["n"], owners=len(inst["A"]),
                   day_driver_sets=n_sets, columns=n_cols, enum_s=round(t_enum, 2),
                   front_size=len(front), milps=len(log) + len(pay_st),
                   runtime_s=round(total_rt, 2), certified_exact=certified,
                   payoff=json.dumps(pay))
    print(f"{tag}: {len(front)} Pareto noktası, {summary['milps']} MILP, "
          f"{total_rt:.1f}s, kesin={certified}")
    return summary


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    _ap.add_argument("--model", default=MODEL, choices=["V1", "V2"])
    _ap.add_argument("--tests", default=",".join(map(str, CASES)), help="comma-separated, e.g. 1,2,3")
    _ap.add_argument("--data", default=DATA_DIR, help="folder with Car_Owner/, Schedule/, Distance_Matrix/, Walking/")
    _ap.add_argument("--out", default=DIR_OUT)
    _a = _ap.parse_args()
    MODEL, CASES = _a.model, [int(x) for x in _a.tests.split(",")]
    DIR_CAR_OWNER, DIR_SCHEDULE = os.path.join(_a.data, "Car_Owner"), os.path.join(_a.data, "Schedule")
    DIR_DIST, DIR_WALK, DIR_OUT = os.path.join(_a.data, "Distance_Matrix"), os.path.join(_a.data, "Walking"), _a.out
    os.makedirs(DIR_OUT, exist_ok=True)
    out_csv = os.path.join(DIR_OUT, f"AUGMECON_R_{MODEL}_Summary.csv")
    rows = []
    for cid in CASES:
        try:
            rows.append(run_augmecon_r(cid, MODEL))
        except Exception as e:
            print(f"[HATA] Test{cid}: {type(e).__name__}: {e}")
            rows.append(dict(TestNo=cid, Model=MODEL, error=f"{type(e).__name__}: {e}"))
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("Özet:", out_csv)
