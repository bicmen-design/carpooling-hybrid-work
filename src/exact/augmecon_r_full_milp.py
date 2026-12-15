# -*- coding: utf-8 -*-
"""
AUGMECON-R ile V1 / V2 araç paylaşım modelleri için kesin Pareto cephesi.

Amaçlar
    Z1 = dist   : toplam araç mesafesi                     (min)  -> birincil amaç
    Z2 = time   : haftalık en erken evden çıkış saati (X00) (max)  -> kısıt (iç döngü)
    Z3 = seqcar : en büyük ardışık sürücülük sayısı (SD)    (min)  -> kısıt (dış döngü)

Önceki W-Sum / WCS kodlarına göre değişiklikler
    1) Tek kod hem V1 hem V2'yi çözer (MODEL = "V1" veya "V2").
    2) V2'de sürücüler HER ZAMAN evden (tek numaralı düğüm 2i-1) yola çıkar.
       Araç sahipliği çalışan bazındaki car_owner_testX.csv dosyasından okunur;
       car_owner_testX_v2.csv dosyasına gerek yoktur.
    3) V2'de yolcu alternatif noktadan alınırsa evden çıkış saati
       = alınma saati - yürüme süresi. Z2 bu değer üzerinden ölçülür (c11).
    4) Big-M'ler sıkılaştırıldı: c9 için M_ij = 120 + t_ij, c11 için 120 + max(w).
       X değişkenlerinin üst sınırı 120 olduğundan eski c10 kısıtı gereksizdir.
    5) Kullanılamayan yaylar (d >= 1000) ve 0 -> yolcu yayları modelden çıkarıldı.
    6) Model test başına bir kez kurulur; her alt problemde yalnızca e2 / e3
       sağ taraf değerleri değişir. Gurobi önceki çözümü sıcak başlangıç olarak
       kullanır.

AUGMECON-R (Nikas vd. 2022; Mavrotas & Florios 2013 AUGMECON2 üzerine)
    min  Z1 - eps2 * s2 - eps3 * s3
    eps2, eps3 öyle seçilir ki eps2*max(s2) + eps3*max(s3) < DIST_RES/2.
    Böylece augmentation terimi hiçbir zaman 0.01'lik bir mesafe farkıyla
    takas edilemez (aksi halde bypass bir Pareto noktasını atlayabilirdi).
    Klasik s/r normalizasyonu r küçükken bu koşulu bozabildiği için
    katsayılar doğrudan bu üst sınırdan hesaplanır.
    s.t. X00 - s2 = e2      (X00 >= e2)
         SD  + s3 = e3      (SD  <= e3)
    - e3 dış döngü: 4, 3, ..., Z3_min (tam sayı, adım 1 -> kesin)
    - e2 iç döngü : alt sınırdan yukarı, adım DELTA; çözümden sonra
                    floor(s2/DELTA) ızgara noktası atlanır (bypass)
    - iç döngüde model uygunsuz olunca döngü kırılır (erken çıkış)
    - bir e3 seviyesinin ilk alt problemi uygunsuzsa daha sıkı seviyeler
      de uygunsuzdur, algoritma biter
    - bir e3 seviyesindeki tüm noktalar Z3 <= k ise, k < e3' <= e3 aralığındaki
      seviyeler aynı noktaları verir; doğrudan e3 = k - 1'e atlanır.

Izgara adımı
    t_ij = 0.5 * d_ij ve d_ij iki ondalıklı -> rota süreleri 0.005'in katı.
    Yürüme süreleri iki ondalıklı -> X00 değerleri 0.005'in katı.
    DELTA = 0.005 ile ızgara kesindir (hiçbir Pareto noktası atlanmaz).
    Sayısal güvenlik için kısıt e2 = önceki X00 + DELTA/2 olarak uygulanır.
"""
import os
import csv
import json
import math
import time

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

# ============================================================
# 0) GENEL AYARLAR
# ============================================================
MODEL = "V2"                 # "V1" veya "V2"
CASES = list(range(1, 9))    # Test 1-8
TIME_LIMIT = 3600            # alt problem başına saniye
THREADS = 0                  # 0 = Gurobi karar verir
ALPHA = 0.5                  # t_ij = ALPHA * d_ij (dk)
T_MAX = 120.0                # 07:00 -> 09:00
Q = 5                        # araç kapasitesi (sürücü dahil)
DELTA = 0.005                # X00 ızgara adımı (yukarıdaki açıklamaya bakın)
DIST_RES = 0.01              # mesafeler iki ondalıklı -> Z1 çözünürlüğü
BIG_D = 1000.0               # kullanılamayan yay mesafesi

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.environ.get("CARPOOL_DATA", os.path.join(_REPO, "data"))
DIR_CAR_OWNER = os.path.join(DATA_DIR, "Car_Owner")
DIR_SCHEDULE = os.path.join(DATA_DIR, "Schedule")
DIR_DIST = os.path.join(DATA_DIR, "Distance_Matrix")
DIR_WALK = os.path.join(DATA_DIR, "Walking")
DIR_OUT = os.environ.get("CARPOOL_OUT", os.path.join(_REPO, "results", "exact_runs/full_milp"))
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
# 2) MODEL
# ============================================================
def build_model(inst):
    I, T, S, K, A = inst["I"], inst["T"], inst["S"], inst["K"], inst["A"]
    nodes, office, d, w = inst["nodes"], inst["office"], inst["d"], inst["w"]
    owner_of = inst["owner_of"]
    t_ = {k: ALPHA * v for k, v in d.items()}
    w_max = max(w.values()) if w else 0.0

    m = gp.Model(f"AUGMECON_R_{inst['model']}_T{inst['case_id']}")
    m.Params.OutputFlag = 0
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 1e-7
    m.Params.DualReductions = 0      # uygunsuzluk INFEASIBLE olarak raporlansın
    m.Params.TimeLimit = TIME_LIMIT
    if THREADS:
        m.Params.Threads = THREADS

    # kullanılabilir yaylar
    arcs = [(0, v) for v in A]
    arcs += [(i, j) for i in nodes for j in nodes + [office]
             if i != j and d[(i, j)] < BIG_D]

    W = m.addVars(A, T, vtype=GRB.BINARY, name="W")
    P = m.addVars(nodes, A, T, vtype=GRB.BINARY, name="P")
    Y = m.addVars([(i, j, v, t) for (i, j) in arcs for v in A for t in T
                   if not (i == 0 and j != v)], vtype=GRB.BINARY, name="Y")
    X = m.addVars([0] + nodes + [office], T, lb=0.0, ub=T_MAX, name="X")
    X0 = m.addVars(T, lb=-w_max, ub=T_MAX, name="X0")
    X00 = m.addVar(lb=-w_max, ub=T_MAX, name="X00")
    f = m.addVars([(v, t) for v in A for t in T if t != max(T)],
                  vtype=GRB.BINARY, name="f")
    SD = m.addVar(lb=0.0, ub=len(T) - 1, name="SD")
    dist = m.addVar(lb=0.0, name="dist")

    out_arcs = {}
    in_arcs = {}
    for (i, j, v, t) in Y.keys():
        out_arcs.setdefault((i, v, t), []).append(Y[i, j, v, t])
        in_arcs.setdefault((j, v, t), []).append(Y[i, j, v, t])
    q = lambda dct, key: gp.quicksum(dct.get(key, []))

    # c1: ofisteki her çalışan tam bir alım düğümünden tam bir araca atanır
    m.addConstrs((gp.quicksum(P[p, v, t] for p in K[i] for v in A) == S[i, t]
                  for i in I for t in T), name="c1")
    # c2: atanan alım düğümünden aracın rotası çıkar
    m.addConstrs((q(out_arcs, (p, v, t)) == P[p, v, t]
                  for p in nodes for v in A for t in T), name="c2")
    # c3: yalnızca kullanılan araca atama
    m.addConstrs((P[p, v, t] <= W[v, t] for p in nodes for v in A for t in T),
                 name="c3")
    # c4: sürücü kendi aracında, evinden
    m.addConstrs((P[v, v, t] == W[v, t] for v in A for t in T), name="c4")
    # c5: kapasite
    m.addConstrs((gp.quicksum(P[p, v, t] for p in nodes if p != v)
                  <= (Q - 1) * W[v, t] for v in A for t in T), name="c5")
    # c6: rota sürücünün evinden başlar
    m.addConstrs((Y[0, v, v, t] == W[v, t] for v in A for t in T), name="c6")
    # c7: rota iş yerinde biter
    m.addConstrs((q(in_arcs, (office, v, t)) == W[v, t] for v in A for t in T),
                 name="c7")
    # c8: akış dengesi
    m.addConstrs((q(in_arcs, (p, v, t)) - q(out_arcs, (p, v, t)) == 0
                  for p in nodes for v in A for t in T), name="c8")
    # c9: zaman akışı (sıkı M_ij = T_MAX + t_ij)
    for (i, j, v, t) in Y.keys():
        tij = t_[(i, j)]
        m.addConstr(X[j, t] >= X[i, t] + tij - (T_MAX + tij) * (1 - Y[i, j, v, t]),
                    name=f"c9[{i},{j},{v},{t}]")
    # c10: X üst sınırı = 120 (değişken sınırı olarak tanımlı)
    # c11: günlük en erken evden çıkış saati (yürüme süresi dahil)
    Mc11 = T_MAX + w_max
    m.addConstrs((X0[t] <= X[p, t] - w[p]
                  + Mc11 * (1 - gp.quicksum(P[p, v, t] for v in A))
                  for p in nodes for t in T), name="c11")
    # c12
    m.addConstrs((X00 <= X0[t] for t in T), name="c12")
    # c14-c16: ardışık sürücülük (çalışan bazında; sürücü düğümü = ev düğümü)
    m.addConstrs((2 * f[v, t] <= W[v, t] + W[v, t + 1]
                  for v in A for t in T if t != max(T)), name="c14")
    m.addConstrs((W[v, t] + W[v, t + 1] <= 1 + f[v, t]
                  for v in A for t in T if t != max(T)), name="c15")
    m.addConstrs((gp.quicksum(f[v, t] for t in T if t != max(T)) <= SD for v in A),
                 name="c16")
    m.addConstr(dist == gp.quicksum(d[(i, j)] * Y[i, j, v, t]
                                    for (i, j, v, t) in Y.keys()), name="dist_def")

    # AUGMECON kısıtları (e2, e3 sonradan değiştirilir)
    s2 = m.addVar(lb=0.0, name="s2")
    s3 = m.addVar(lb=0.0, name="s3")
    c_e2 = m.addConstr(X00 - s2 == -w_max, name="e2")
    c_e3 = m.addConstr(SD + s3 == len(T) - 1, name="e3")

    vp = dict(W=W, P=P, Y=Y, X=X, X0=X0, X00=X00, f=f, SD=SD, dist=dist,
              s2=s2, s3=s3, c_e2=c_e2, c_e3=c_e3, w_max=w_max)
    return m, vp


# ============================================================
# 3) YARDIMCI: ÇÖZÜM, DOĞRULAMA, ROTA ÇIKTISI
# ============================================================
def status_txt(code):
    return {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.INFEASIBLE: "INFEASIBLE", GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.SUBOPTIMAL: "SUBOPTIMAL", GRB.INTERRUPTED: "INTERRUPTED"}.get(code, str(code))


def solve(m):
    t0 = time.perf_counter()
    m.optimize()
    rt = float(getattr(m, "Runtime", time.perf_counter() - t0))
    st = status_txt(m.Status)
    gap = None
    if m.SolCount > 0:
        try:
            gap = 0.0 if m.Status == GRB.OPTIMAL else float(m.MIPGap) * 100
        except Exception:
            gap = None
    return st, rt, gap


def extract_routes(inst, vp):
    """Her gün ve sürücü için sıralı rota (alım düğümleri)."""
    Y, W = vp["Y"], vp["W"]
    succ = {}
    for (i, j, v, t), var in Y.items():
        if var.X > 0.5:
            succ[(i, v, t)] = j
    routes = {}
    for t in inst["T"]:
        for v in inst["A"]:
            if W[v, t].X > 0.5:
                seq, cur = [], 0
                for _ in range(len(inst["nodes"]) + 2):
                    cur = succ[(cur, v, t)]
                    if cur == inst["office"]:
                        break
                    seq.append(cur)
                routes[(t, v)] = seq
    return routes


def evaluate(inst, routes):
    """Rotalardan amaçları bağımsız olarak yeniden hesaplar (doğrulama)."""
    d, w, office = inst["d"], inst["w"], inst["office"]
    dist, earliest = 0.0, math.inf
    walk_total, alt_count = 0.0, 0
    drive = {v: [0] * len(inst["T"]) for v in inst["A"]}
    for (t, v), seq in routes.items():
        drive[v][inst["T"].index(t)] = 1
        path = seq + [office]
        dist += sum(d[(path[k], path[k + 1])] for k in range(len(path) - 1))
        rem = 0.0                                  # node -> office süresi
        for k in range(len(seq) - 1, -1, -1):
            rem += ALPHA * d[(path[k], path[k + 1])]
            p = seq[k]
            earliest = min(earliest, T_MAX - rem - w[p])
            if w[p] > 0:
                walk_total += w[p]
                alt_count += 1
    seq_max = max((sum(a and b for a, b in zip(x[:-1], x[1:])) for x in drive.values()),
                  default=0)
    return dict(dist=round(dist, 2), time=round(earliest, 3), seqcar=int(seq_max),
                walk_min_total=round(walk_total, 2), alt_pickups=alt_count)


def routes_to_json(inst, routes):
    out = []
    for (t, v), seq in sorted(routes.items()):
        out.append(dict(day=t, driver=inst["owner_of"][v],
                        stops=[dict(node=p, employee=inst["emp_of"][p],
                                    alt=bool(inst["w"][p] > 0)) for p in seq]))
    return out


# ============================================================
# 4) PAYOFF TABLOSU (leksikografik)
# ============================================================
def lexicographic(m, vp, order):
    """order: ('dist'|'time'|'seq') sıralı; her aşamada önceki değer sabitlenir."""
    expr = {"dist": (vp["dist"], GRB.MINIMIZE), "time": (vp["X00"], GRB.MAXIMIZE),
            "seq": (vp["SD"], GRB.MINIMIZE)}
    tmp, vals, total_rt, statuses = [], {}, 0.0, []
    for k in order:
        e, sense = expr[k]
        m.setObjective(e, sense)
        st, rt, _ = solve(m)
        total_rt += rt
        statuses.append(st)
        if m.SolCount == 0:
            break
        val = e.X
        vals[k] = val
        tol = 1e-4
        tmp.append(m.addConstr(e <= val + tol if sense == GRB.MINIMIZE else e >= val - tol))
    row = dict(dist=vp["dist"].X, time=vp["X00"].X, seq=vp["SD"].X) if m.SolCount else None
    for c in tmp:
        m.remove(c)
    m.update()
    return row, total_rt, statuses


def payoff_table(m, vp):
    rows, rt, sts = [], 0.0, []
    for order in [("dist", "time", "seq"), ("time", "dist", "seq"), ("seq", "dist", "time")]:
        r, t, s = lexicographic(m, vp, order)
        rows.append(r)
        rt += t
        sts += s
    return rows, rt, sts


# ============================================================
# 5) AUGMECON-R
# ============================================================
def run_augmecon_r(case_id, model=MODEL):
    inst = read_instance(case_id, model)
    m, vp = build_model(inst)
    T = inst["T"]
    tag = f"{model}_Test{case_id}"
    print(f"\n=== {tag}: n={inst['n']}, sürücü adayı={len(inst['A'])} ===")

    # e2/e3 serbestken payoff tablosu
    vp["c_e2"].RHS = -vp["w_max"]
    vp["c_e3"].RHS = len(T) - 1
    pay, pay_rt, pay_st = payoff_table(m, vp)
    if any(r is None for r in pay):
        raise RuntimeError(f"{tag}: payoff tablosu tamamlanamadı: {pay_st}")
    t_lo, t_hi = min(r["time"] for r in pay), max(r["time"] for r in pay)
    s_lo, s_hi = min(r["seq"] for r in pay), max(r["seq"] for r in pay)
    z3_min = int(round(s_lo))
    print(f"payoff: time [{t_lo:.3f}, {t_hi:.3f}], seq [{s_lo:.0f}, {s_hi:.0f}], "
          f"süre {pay_rt:.1f}s")

    # augmented amaç: toplam augmentation < DIST_RES/2
    s2_max = T_MAX + vp["w_max"]
    s3_max = float(len(T) - 1)
    eps2 = 0.8 * (DIST_RES / 2.0) / s2_max
    eps3 = 0.1 * (DIST_RES / 2.0) / s3_max
    m.setObjective(vp["dist"] - eps2 * vp["s2"] - eps3 * vp["s3"], GRB.MINIMIZE)

    log, points = [], []
    e2_floor = -vp["w_max"]          # en gevşek alt sınır (tamlık için mutlak sınır)
    e3 = len(T) - 1                  # en gevşek üst sınır (mutlak: 4)
    t_start = time.perf_counter()

    while e3 >= z3_min:
        vp["c_e3"].RHS = e3
        e2 = e2_floor
        first = True
        level_seq_max = -1
        while True:
            vp["c_e2"].RHS = e2
            st, rt, gap = solve(m)
            rec = dict(e3=e3, e2=round(e2, 4), status=st, runtime=round(rt, 3),
                       gap_pct=gap)
            if m.SolCount == 0:
                log.append(rec)
                if first:
                    # AUGMECON-R erken çıkış: daha sıkı e3 seviyeleri de uygunsuz
                    e3 = -1
                break
            first = False
            routes = extract_routes(inst, vp)
            ev = evaluate(inst, routes)
            x00, sd = vp["X00"].X, int(round(vp["SD"].X))
            rec.update(dist=round(vp["dist"].X, 2), time=round(x00, 3), seqcar=sd,
                       s2=round(vp["s2"].X, 4), s3=round(vp["s3"].X, 4),
                       check_dist=ev["dist"], check_time=ev["time"],
                       check_seqcar=ev["seqcar"])
            log.append(rec)
            points.append(dict(dist=ev["dist"], time=ev["time"], seqcar=ev["seqcar"],
                               walk_min_total=ev["walk_min_total"],
                               alt_pickups=ev["alt_pickups"],
                               status=st, gap_pct=gap, e2=round(e2, 4), e3=e3,
                               routes=routes_to_json(inst, routes)))
            level_seq_max = max(level_seq_max, sd)
            # bypass: bir sonraki farklı X00 değerine atla
            #   (TIME_LIMIT durumunda da aynı atlama yapılır; nokta "kanıtsız"
            #    olarak işaretlenir, aradaki bölge sertifikasız kalır)
            e2 = x00 + DELTA / 2.0
            if e2 > T_MAX:
                break
        if e3 < 0:
            break
        # dış bypass: bu seviyedeki tüm noktalar SD <= level_seq_max
        e3 = min(e3, level_seq_max) - 1

    total_rt = time.perf_counter() - t_start + pay_rt

    # baskılanan / tekrar eden noktaları ayıkla
    def dominates(a, b):
        return (a["dist"] <= b["dist"] + 1e-6 and a["time"] >= b["time"] - 1e-6
                and a["seqcar"] <= b["seqcar"]
                and (a["dist"] < b["dist"] - 1e-6 or a["time"] > b["time"] + 1e-6
                     or a["seqcar"] < b["seqcar"]))
    uniq = {}
    for p in points:
        key = (round(p["dist"], 2), round(p["time"], 3), p["seqcar"])
        uniq.setdefault(key, p)
    pts = list(uniq.values())
    front = [p for p in pts if not any(dominates(q, p) for q in pts if q is not p)]
    front.sort(key=lambda p: (p["seqcar"], -p["time"], p["dist"]))
    certified = all(p["status"] == "OPTIMAL" for p in front) and \
        all(r["status"] in ("OPTIMAL", "INFEASIBLE", "INF_OR_UNBD") for r in log)

    # çıktılar
    base = os.path.join(DIR_OUT, f"AUGMECON_R_{tag}")
    pd.DataFrame(log).to_csv(base + "_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in p.items() if k != "routes"} for p in front]) \
        .to_csv(base + "_front.csv", index=False, encoding="utf-8-sig")
    with open(base + "_routes.json", "w", encoding="utf-8") as fh:
        json.dump([dict(dist=p["dist"], time=p["time"], seqcar=p["seqcar"],
                        routes=p["routes"]) for p in front], fh, ensure_ascii=False,
                  indent=1)
    summary = dict(TestNo=case_id, Model=model, n=inst["n"], owners=len(inst["A"]),
                   front_size=len(front), milps=len(log) + len(pay_st),
                   runtime_s=round(total_rt, 2), certified_exact=certified,
                   payoff=json.dumps(pay))
    print(f"{tag}: {len(front)} Pareto noktası, {summary['milps']} MILP, "
          f"{total_rt:.1f}s, kesin={certified}")
    return summary


# ============================================================
# 6) TOPLU ÇALIŞTIRMA
# ============================================================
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
