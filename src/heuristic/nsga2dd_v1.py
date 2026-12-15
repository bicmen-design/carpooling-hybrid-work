# -*- coding: utf-8 -*-
"""
DistMin-SD-X00-NSGA2 Deneme7 (PLUS)
===================================
Deneme6 -> Deneme7 (PLUS) degisiklikleri  [kodda "[PLUS]" ile isaretli]
  C1 USE_ARCHIVE        : dis Pareto arsivi; cikti son populasyon degil arsivdir.
  C2 USE_DRIVERSET_MUT  : surucu kumesi mutasyonu (ardisik surus cakismalarini
                          hedefler) + sabit-surucu rota kurucu. Kucuk gunlerde
                          tam sayim (o surucu kumesi icin kesin gunluk cephe),
                          buyuk gunlerde artimli degisiklik / insa + LNS.
  C3 USE_FINAL_POLISH   : arsiv uyelerinin surucu kumeleri sabitken gunluk
                          seceneklerin baskin olmayan birlesimleri.
  C4 USE_PLS            : surucu kumeleri uzerinde Pareto yerel arama.
  C5 USE_X00_CLIMB      : darbogaz gunlerin birlikte iyilestirilmesi (X00),
                          USE_COMPOUND_MOVES ile iki gunluk bilesik hamle.
  Diger: Pareto yuvarlama 1 -> 2/3 ondalik; CPU suresi (CPU_s) kaydi.
  Not: bu dosyanin yazdigi HV kendi sonuclarindan normalize edilir; algoritmalar
  arasi karsilastirma ortak sinirlarla ayri analiz betiginde yapilmalidir.

Deneme6 notlari:
Carpool 3-objective NSGA-II  (V1 — tek pickup noktasi).
OBJ1: Minimize total travel distance.
OBJ2: Minimize SD (max consecutive-day driver reuse).
OBJ3: Maximize X00 (latest possible earliest departure across all days).

Deneme6 degisiklikleri (Deneme5 -> Deneme6):
  1. [PERF] _mc_hv: n_samples parametresi eklendi.
       Stopper HV cagrisi n=1000 kullanir; final metrik n=5000 kalir.
  2. [PERF] _ROUTE_OPT_CACHE boyut kontrolu: her 50 nesilde bir,
       40000 siniri asilirsa temizlenir.
  3. select_compromise_3d kaldirildi (olu kod — hicbir ciktiya yazilmiyordu).
  4. solve_case: final_solution/td/SD/X00 hesabi kaldirildi.
  5. run_experiment verbose print sadeleştirildi: pf + rt.
  6. Gereksiz yorumlar temizlendi.
"""

import os, math, random, time, csv
from collections import Counter
from itertools import permutations

import pandas as pd
import numpy as np
from deap import base, creator, tools


# =========================================================
# Settings
# =========================================================
USE_V2 = False

# Daily solution pool
DAILY_PER_K           = 4
DAILY_KEEP_PER_K      = 3
K_OFFSET_MAX          = 5
LOCAL_ITER_SMALL      = 8
LOCAL_ITER_LARGE      = 20
LOCAL_NO_IMP          = 4
PARETO_DIST_ROUND     = 2   # [PLUS] 1 -> 2 (kesin noktalar birlesmesin)
PARETO_X00_ROUND      = 3   # [PLUS] 1 -> 3

# NSGA-II
NSGA2_POP = 150
NSGA2_GEN = 300
NSGA2_CX  = 0.80
NSGA2_MUT = 0.40

# Stopper
STOP_NO_IMP_HV         = 50
STOP_NO_IMP_BEST_OBJ   = 60
STOP_MIN_GEN           = 80
STOP_NO_IMP_SD         = 40
STOP_NO_IMP_X00        = 40
STOP_STRUCT_PF1_GEN    = 80
STOP_STRUCT_PF1_NO_IMP = 25
STOP_RUNTIME_CAP_S     = 60.0

# Haftalik birey olusturma stratejileri (oranlar)
INIT_RATIOS = {
    "sd_rotate":  0.18,
    "sd_aware":   0.12,
    "x00_max":    0.15,
    "best_dist":  0.10,
    "high_k":     0.10,
}

Qv_DEFAULT = 5
T_MAX      = 120.0
TIJ_RATIO  = 0.5

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.environ.get("CARPOOL_DATA", os.path.join(_REPO, "data"))
DIR_CAR_OWNER = os.path.join(DATA_DIR, "Car_Owner")
DIR_SCHEDULE = os.path.join(DATA_DIR, "Schedule")
DIR_DIST = os.path.join(DATA_DIR, "Distance_Matrix")
DIR_OUT = os.environ.get("CARPOOL_OUT", os.path.join(_REPO, "results", "heuristic_runs/V1"))
os.makedirs(DIR_OUT, exist_ok=True)


# =========================================================
# Caches
# =========================================================
_ROUTE_DIST_CACHE   = {}
_ROUTE_TRAVEL_CACHE = {}
_ROUTE_OPT_CACHE    = {}
_EVAL_CACHE         = {}

def reset_case_caches():
    _ROUTE_DIST_CACHE.clear()
    _ROUTE_TRAVEL_CACHE.clear()
    _ROUTE_OPT_CACHE.clear()
    _EVAL_CACHE.clear()


# =========================================================
# Signatures
# =========================================================
def canonical_day_signature(day_solution):
    return tuple(sorted(tuple(route) for route in day_solution if route))

def solution_signature(sol, T=None):
    keys = T if T is not None else sorted(sol.keys())
    return tuple((t, canonical_day_signature(sol.get(t, []))) for t in keys)

def get_signature(ind, T):
    if getattr(ind, '_sig', None) is None:
        ind._sig = solution_signature(ind, T)
    return ind._sig

def invalidate_signature(ind):
    ind._sig = None


# =========================================================
# DEAP types
# =========================================================
if not hasattr(creator, "FitnessNSGA3Obj"):
    creator.create("FitnessNSGA3Obj", base.Fitness, weights=(-1.0, -1.0, +1.0))
if not hasattr(creator, "Individual3Obj"):
    creator.create("Individual3Obj", dict, fitness=creator.FitnessNSGA3Obj, cv=0)

def make_deap_individual(data_dict):
    ind = creator.Individual3Obj(data_dict)
    ind.cv = 0
    ind._sig = None
    return ind

def clone_day_solution(day_sol):
    return [route[:] for route in day_sol]

def clone_solution_dict(sol):
    return {t: clone_day_solution(day_sol) for t, day_sol in sol.items()}

def clone_daily_rows(rows):
    return [{"sol": clone_day_solution(row["sol"]), "k": row["k"], "dist": row["dist"]}
            for row in rows]

def clone_individual(ind):
    cloned = make_deap_individual(clone_solution_dict(ind))
    cloned.cv = getattr(ind, "cv", 0)
    if ind.fitness.valid:
        cloned.fitness.values = ind.fitness.values
    cloned._sig = getattr(ind, "_sig", None)
    return cloned


# =========================================================
# Data loading
# =========================================================
def load_data(case_id, use_v2=False):
    v2 = "_v2" if use_v2 else ""
    base_name = f"test{case_id}{v2}"
    car_raw = pd.read_csv(
        os.path.join(DIR_CAR_OWNER, f"car_owner_{base_name}.csv"), header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy(); Ov.columns = ["O"]; Ov.index = range(1, len(Ov)+1)
    else:
        Ov = car_raw.copy(); Ov.columns = ["i", "O"]
        Ov["i"] = Ov["i"].astype(int); Ov = Ov.set_index("i")
    Ov["O"] = Ov["O"].astype(int)

    Sit = pd.read_csv(os.path.join(DIR_SCHEDULE, f"schedule_test{case_id}.csv"),
                      index_col=0)
    Sit.columns = Sit.columns.astype(int)
    Sit.index   = Sit.index.astype(int)
    Sit = Sit.astype(int)

    dij_df = pd.read_csv(
        os.path.join(DIR_DIST, f"distance_matrix_{base_name}.csv"), index_col=0)
    dij_df.columns = dij_df.columns.astype(int)
    dij_df.index   = dij_df.index.astype(int)
    dij_df = dij_df.astype(float)

    d    = {(i, j): float(dij_df.loc[i, j])
            for i in dij_df.index for j in dij_df.columns}
    t_ij = {(i, j): TIJ_RATIO * dist for (i, j), dist in d.items()}
    n    = max(dij_df.index) - 1
    I    = list(range(1, n + 1))
    T    = sorted(Sit.columns.tolist())
    START = 0; END = n + 1
    A    = [i for i in I if Ov.loc[i, "O"] == 1]
    return I, T, A, Sit, d, t_ij, Qv_DEFAULT, START, END

def get_day_data(t, I, A, Sit, Qv):
    workers = [i for i in I if Sit.loc[i, t] == 1]
    drivers = [i for i in workers if i in A]
    n_w = len(workers)
    return {"day": t, "workers": workers, "drivers": drivers,
            "k_min": math.ceil(n_w / Qv) if n_w > 0 else 0,
            "k_max": len(drivers)}


# =========================================================
# Route helpers
# =========================================================
def route_distance(route, d, START, END):
    if not route: return 0.0
    key = (id(d), START, END, tuple(route))
    if key in _ROUTE_DIST_CACHE:
        return _ROUTE_DIST_CACHE[key]
    full = [START] + list(route) + [END]
    dist = sum(d[(full[i], full[i+1])] for i in range(len(full)-1))
    _ROUTE_DIST_CACHE[key] = dist
    return dist

def route_travel(route, t_ij, START, END):
    if not route: return 0.0
    key = (id(t_ij), START, END, tuple(route))
    if key in _ROUTE_TRAVEL_CACHE:
        return _ROUTE_TRAVEL_CACHE[key]
    full = [START] + list(route) + [END]
    travel = sum(t_ij[(full[i], full[i+1])] for i in range(len(full)-1))
    _ROUTE_TRAVEL_CACHE[key] = travel
    return travel

def route_x_first(route, t_ij, START, END):
    if not route:
        return T_MAX
    return T_MAX - route_travel(route, t_ij, START, END)

def day_distance(day_solution, d, START, END):
    return sum(route_distance(r, d, START, END) for r in day_solution)


# =========================================================
# Feasibility
# =========================================================
def check_feasibility(day_solution, day_data, Qv):
    drivers_set = set(day_data["drivers"]); workers_set = set(day_data["workers"])
    assigned = [p for r in day_solution for p in r]
    counts   = Counter(assigned)
    missing  = [w for w in day_data["workers"] if counts[w] == 0]
    multiple = {w: c for w, c in counts.items() if c > 1 and w in workers_set}
    overload = [r for r in day_solution if len(r) > Qv]
    bad_drv  = [r for r in day_solution if r and r[0] not in drivers_set]
    nonwork  = [p for p in assigned if p not in workers_set]
    feasible = not any([missing, multiple, overload, bad_drv, nonwork])
    return {"feasible": feasible, "missing": missing, "multiple": multiple,
            "overload": overload, "bad_driver": bad_drv, "nonworking": nonwork}

def compute_cv(feas):
    return (len(feas["missing"]) + sum(feas["multiple"].values()) +
            len(feas["overload"]) + len(feas["bad_driver"]) +
            len(feas["nonworking"]))


# =========================================================
# Route optimization
# =========================================================
def optimize_route_with_driver_swap(route, d, START, END, drivers_set=None):
    if not route: return route
    key = (id(d), START, END, tuple(route),
           tuple(sorted(drivers_set)) if drivers_set is not None else None)
    cached = _ROUTE_OPT_CACHE.get(key)
    if cached is not None:
        return list(cached)
    driver_candidates = ([p for p in route if p in drivers_set]
                         if drivers_set else [route[0]])
    if not driver_candidates: driver_candidates = [route[0]]
    best_route = route[:]; best_dist = float("inf")
    for drv in driver_candidates:
        passengers = [p for p in route if p != drv]
        if not passengers:
            cost = d[(START, drv)] + d[(drv, END)]
            if cost < best_dist: best_dist = cost; best_route = [drv]
            continue
        if len(passengers) <= 4:
            for perm in permutations(passengers):
                seq  = [drv] + list(perm)
                cost = d[(START, seq[0])]
                for i in range(len(seq)-1): cost += d[(seq[i], seq[i+1])]
                cost += d[(seq[-1], END)]
                if cost < best_dist: best_dist = cost; best_route = seq
        else:
            cur = drv; rem = list(passengers); seq = [drv]; cost = d[(START, drv)]
            while rem:
                nxt = min(rem, key=lambda w: d[(cur, w)])
                cost += d[(cur, nxt)]; seq.append(nxt); rem.remove(nxt); cur = nxt
            cost += d[(cur, END)]
            if cost < best_dist: best_dist = cost; best_route = seq
    _ROUTE_OPT_CACHE[key] = tuple(best_route)
    return best_route

def optimize_routes(day_solution, d, START, END, drivers_set=None):
    return [optimize_route_with_driver_swap(r, d, START, END, drivers_set)
            for r in day_solution]

def cheapest_insertion_cost(route, w, d, START, END):
    seq = [START] + route + [END]; best_cost = float("inf"); best_pos = 1
    for i in range(len(seq)-1):
        cost = d[(seq[i], w)] + d[(w, seq[i+1])] - d[(seq[i], seq[i+1])]
        if cost < best_cost: best_cost = cost; best_pos = i
    return best_cost, best_pos

def assign_by_cheapest_insertion(workers_to_assign, routes, d, Qv, START, END,
                                 shuffle=True):
    remaining = list(workers_to_assign)
    if shuffle:
        random.shuffle(remaining)
    for w in remaining:
        best_idx = None; best_cost = float("inf"); best_pos = 1
        for idx, route in enumerate(routes):
            if len(route) >= Qv: continue
            cost, pos = cheapest_insertion_cost(route, w, d, START, END)
            if cost < best_cost: best_cost = cost; best_idx = idx; best_pos = pos
        if best_idx is not None: routes[best_idx].insert(max(1, best_pos), w)
        else: routes[min(range(len(routes)), key=lambda i: len(routes[i]))].append(w)
    return routes


# =========================================================
# Repair (gunluk cozum onarma)
# =========================================================
def repair_day_fast(day_solution, day_data, d, Qv, START, END):
    workers = day_data["workers"]; drivers = day_data["drivers"]
    drivers_set = set(drivers); workers_set = set(workers)
    day_solution = [r for r in day_solution if r]
    seen = set(); clean = []
    for route in day_solution:
        new_r = [p for p in route if p not in seen]
        for p in new_r: seen.add(p)
        if new_r: clean.append(new_r)
    day_solution = clean
    valid = []
    for route in day_solution:
        if not route: continue
        if route[0] not in drivers_set:
            drv_in = [p for p in route if p in drivers_set]
            if drv_in: route.remove(drv_in[0]); route.insert(0, drv_in[0])
            else:
                for p in route: seen.discard(p)
                continue
        valid.append(route)
    day_solution = valid
    for route in day_solution:
        route[:] = [p for p in route if p in workers_set]
    day_solution = [r for r in day_solution if r]
    assigned = set(p for r in day_solution for p in r)
    missing  = [w for w in workers if w not in assigned]
    if missing:
        if not day_solution:
            drv = drivers[0] if drivers else None
            if drv: day_solution = [[drv]]; missing = [w for w in missing if w != drv]
        day_solution = assign_by_cheapest_insertion(
            missing, day_solution, d, Qv, START, END)
    for route in day_solution:
        while len(route) > Qv:
            overflow = route.pop(); placed = False
            for r2 in day_solution:
                if r2 is not route and len(r2) < Qv:
                    r2.append(overflow); placed = True; break
            if not placed:
                free = [dv for dv in drivers
                        if dv not in {p for r in day_solution for p in r}]
                if free: day_solution.append([free[0], overflow])
                else:    day_solution.append([overflow])
    return optimize_routes(day_solution, d, START, END, drivers_set)


# =========================================================
# Daily solution builders
# =========================================================
def _select_drivers_medoids(drivers, workers, d, k):
    if k >= len(drivers): return drivers[:]
    selected = []; remaining = set(drivers)
    best = min(remaining,
               key=lambda dr: sum(d.get((dr, w), float('inf')) for w in workers))
    selected.append(best); remaining.discard(best)
    for _ in range(k - 1):
        if not remaining: break
        w_near = {w: min(d.get((s, w), float('inf')) for s in selected)
                  for w in workers}
        best = None; best_imp = -1
        for dr in remaining:
            imp = sum(max(0, w_near[w] - d.get((dr, w), float('inf')))
                      for w in workers)
            if imp > best_imp: best_imp = imp; best = dr
        if best is None: best = random.choice(list(remaining))
        selected.append(best); remaining.discard(best)
    return selected

def _build_daily_cheapest(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drivers = day_data["drivers"]
    if not workers or not drivers: return []
    k = max(1, min(k, len(drivers)))
    selected = random.sample(drivers, k)
    routes   = [[drv] for drv in selected]
    remaining = [w for w in workers if w not in set(selected)]
    routes = assign_by_cheapest_insertion(remaining, routes, d, Qv, START, END)
    return optimize_routes(routes, d, START, END, set(drivers))

def _build_daily_deterministic(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drivers = day_data["drivers"]
    if not workers or not drivers: return []
    k = max(1, min(k, len(drivers)))
    selected = _select_drivers_medoids(drivers, workers, d, k)
    routes   = [[drv] for drv in selected]
    remaining = [w for w in workers if w not in set(selected)]
    remaining.sort(key=lambda w: min(d.get((drv, w), float("inf")) for drv in selected))
    routes = assign_by_cheapest_insertion(
        remaining, routes, d, Qv, START, END, shuffle=False)
    return optimize_routes(routes, d, START, END, set(drivers))

def _build_daily_medoids(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drivers = day_data["drivers"]
    if not workers or not drivers: return []
    k = max(1, min(k, len(drivers)))
    selected = _select_drivers_medoids(drivers, workers, d, k)
    routes   = [[drv] for drv in selected]
    remaining = [w for w in workers if w not in set(selected)]
    routes = assign_by_cheapest_insertion(remaining, routes, d, Qv, START, END)
    return optimize_routes(routes, d, START, END, set(drivers))

def _build_daily_sd_aware(day_data, d, Qv, k, START, END, prev_drivers):
    """Onceki gunde aktif olmayan suruculeri onceliklendirir -> dusuk SD."""
    workers = day_data["workers"]; drivers = day_data["drivers"]
    if not workers or not drivers: return []
    k = max(1, min(k, len(drivers)))
    exclusive = [drv for drv in drivers if drv not in prev_drivers]
    shared    = [drv for drv in drivers if drv in prev_drivers]
    selected = []
    if exclusive:
        selected.extend(_select_drivers_medoids(
            exclusive, workers, d, min(k, len(exclusive))))
    if len(selected) < k and shared:
        need = k - len(selected)
        selected.extend(_select_drivers_medoids(
            shared, workers, d, min(need, len(shared))))
    if len(selected) < k:
        remaining_drivers = [drv for drv in drivers if drv not in selected]
        if remaining_drivers:
            need = k - len(selected)
            selected.extend(_select_drivers_medoids(
                remaining_drivers, workers, d, min(need, len(remaining_drivers))))
    routes    = [[drv] for drv in selected]
    remaining = [w for w in workers if w not in set(selected)]
    routes = assign_by_cheapest_insertion(remaining, routes, d, Qv, START, END)
    return optimize_routes(routes, d, START, END, set(drivers))

def _make_sd_aware_individual(all_day_data, d, Qv, START, END, T):
    ind = {}
    prev_drivers = frozenset()
    for t in T:
        dd = all_day_data[t]
        if not dd["workers"] or not dd["drivers"]:
            ind[t] = []; continue
        k   = dd["k_min"]
        sol = _build_daily_sd_aware(dd, d, Qv, k, START, END, prev_drivers)
        sol = repair_day_fast(sol, dd, d, Qv, START, END)
        ind[t] = sol
        prev_drivers = frozenset(r[0] for r in sol if r)
    return ind


# =========================================================
# Daily pool: her gun icin aday gunluk cozumler havuzu
# =========================================================
def _daily_signature(sol, d, START, END):
    return (len(sol), tuple(sorted(r[0] for r in sol if r)),
            round(day_distance(sol, d, START, END), 1))

def _local_improve(sol, day_data, d, Qv, START, END, max_iter, no_imp_limit):
    best_sol = sol; best_dist = day_distance(sol, d, START, END); no_imp = 0
    for _ in range(max_iter):
        cand = mutate_day(best_sol, d, Qv, START, END, day_data=day_data)
        cand = repair_day_fast(cand, day_data, d, Qv, START, END)
        cd   = day_distance(cand, d, START, END)
        if cd < best_dist - 0.01: best_sol = cand; best_dist = cd; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= no_imp_limit: break
    return best_sol, best_dist

def _k_cost_hint(day_data, d, Qv, START, END):
    if len(day_data["workers"]) < 15:
        return day_data["k_min"]
    if not day_data["workers"] or not day_data["drivers"]:
        return day_data["k_min"]
    k_min = day_data["k_min"]
    k_max = min(day_data["k_max"], k_min + K_OFFSET_MAX)
    best_k = k_min; best_cost = float("inf")
    for k in range(k_min, k_max + 1):
        costs = []
        for _ in range(5):
            try:
                sol = _build_daily_medoids(day_data, d, Qv, k, START, END)
                costs.append(day_distance(sol, d, START, END))
            except Exception: pass
        if costs:
            avg = sum(costs) / len(costs)
            if avg < best_cost: best_cost = avg; best_k = k
    return best_k

def build_daily_pool(day_data, d, Qv, START, END):
    k_min = day_data["k_min"]; k_max = day_data["k_max"]
    k_upper   = min(k_max, k_min + K_OFFSET_MAX)
    n_workers = len(day_data["workers"])
    if not day_data["workers"] or not day_data["drivers"]: return []
    local_iter = LOCAL_ITER_LARGE if n_workers >= 15 else LOCAL_ITER_SMALL
    builders   = [_build_daily_deterministic, _build_daily_cheapest,
                  _build_daily_medoids, _build_daily_cheapest, _build_daily_medoids]
    k_values = list(range(k_min, k_upper + 1))
    if k_max > k_upper: k_values.append(k_max)
    k_hint = _k_cost_hint(day_data, d, Qv, START, END)
    if k_hint not in k_values: k_values.append(k_hint)
    k_pool = {}
    for k in k_values:
        raw = []; seen = set()
        boost  = (k == k_min and n_workers >= 10) or (k == k_hint)
        n_gen  = (DAILY_PER_K * 2 if boost
                  else (min(4, DAILY_PER_K) if k == k_max and k > k_upper
                        else DAILY_PER_K))
        n_keep = DAILY_KEEP_PER_K * 3 if boost else DAILY_KEEP_PER_K
        for si in range(n_gen):
            try:
                sol = builders[si % len(builders)](day_data, d, Qv, k, START, END)
                sol = repair_day_fast(sol, day_data, d, Qv, START, END)
                if not sol: continue
                sol, dist = _local_improve(sol, day_data, d, Qv, START, END,
                                           local_iter, LOCAL_NO_IMP)
                sig = _daily_signature(sol, d, START, END)
                if sig in seen: continue
                seen.add(sig); raw.append((sol, dist))
            except Exception: pass
        raw.sort(key=lambda x: x[1])
        k_pool[k] = raw[:n_keep]
    pool = []
    for k in sorted(k_pool):
        for sol, dist in k_pool[k]:
            pool.append({"sol": sol, "k": k, "dist": dist})
    pool.sort(key=lambda x: x["dist"])
    return pool


# =========================================================
# SD metric (consecutive-day driver reuse)
# =========================================================
_T_PAIRS: list = []

def compute_sd(full_solution):
    driver_days: dict = {}
    for t, day_sol in full_solution.items():
        for route in day_sol:
            if route:
                v = route[0]
                if v not in driver_days: driver_days[v] = set()
                driver_days[v].add(t)
    if not driver_days: return 0
    best = 0
    for days in driver_days.values():
        cnt = sum(1 for a, b in _T_PAIRS if a in days and b in days)
        if cnt > best: best = cnt
    return best

def driver_pair_count_map(full_solution):
    counts = Counter()
    day_driver_sets = {
        t: {route[0] for route in day_sol if route}
        for t, day_sol in full_solution.items()
    }
    for a, b in _T_PAIRS:
        for drv in day_driver_sets.get(a, set()) & day_driver_sets.get(b, set()):
            counts[drv] += 1
    return counts

def transition_sd_counts(pair_counts, prev_drv_set, cand_drv_set):
    nxt = Counter(pair_counts)
    for drv in prev_drv_set & cand_drv_set:
        nxt[drv] += 1
    return (max(nxt.values()) if nxt else 0), nxt


# =========================================================
# X00 metric (latest possible earliest-departure)
# =========================================================
def compute_x00(full_solution, t_ij, START, END):
    x0_per_day = []
    for t, day_sol in full_solution.items():
        x_firsts = [route_x_first(r, t_ij, START, END) for r in day_sol if r]
        if x_firsts:
            x0_per_day.append(min(x_firsts))
    return min(x0_per_day) if x0_per_day else T_MAX

def count_time_violations(full_solution, t_ij, START, END):
    cnt = 0
    for t, day_sol in full_solution.items():
        for route in day_sol:
            if not route: continue
            if route_travel(route, t_ij, START, END) > T_MAX:
                cnt += 1
    return cnt


# =========================================================
# Evaluation
# =========================================================
def evaluate_individual(ind, all_day_data, d, t_ij, START, END, Qv, sig_keys=None):
    sig = (get_signature(ind, sig_keys)
           if sig_keys is not None else solution_signature(ind))
    cached = _EVAL_CACHE.get(sig)
    if cached is not None:
        ind.cv = cached[3]
        return cached[:3]
    total_dist = 0.0; total_cv = 0
    for t, day_sol in ind.items():
        dd = all_day_data[t]
        total_dist += day_distance(day_sol, d, START, END)
        total_cv   += compute_cv(check_feasibility(day_sol, dd, Qv))
    total_cv += count_time_violations(ind, t_ij, START, END)
    ind.cv = total_cv
    sd  = float(compute_sd(ind))
    x00 = float(compute_x00(ind, t_ij, START, END))
    fit = (total_dist, sd, x00)
    _EVAL_CACHE[sig] = (fit[0], fit[1], fit[2], total_cv)
    return fit


# =========================================================
# Selection (constraint-aware NSGA-II)
# =========================================================
def sel_constraint_nsga2(individuals, k):
    feasible   = [ind for ind in individuals if ind.cv == 0]
    infeasible = [ind for ind in individuals if ind.cv > 0]
    infeasible.sort(key=lambda ind: ind.cv)
    if len(feasible) >= k:
        return tools.selNSGA2(feasible, k)
    selected  = tools.selNSGA2(feasible, len(feasible)) if feasible else []
    remaining = k - len(selected)
    if infeasible and remaining > 0:
        saved = {id(ind): ind.fitness.values for ind in infeasible}
        for ind in infeasible:
            ind.fitness.values = (float(ind.cv), 0.0, 0.0)
        selected += tools.selNSGA2(infeasible, min(remaining, len(infeasible)))
        for ind in infeasible:
            if id(ind) in saved:
                ind.fitness.values = saved[id(ind)]
            else:
                del ind.fitness.values
    return selected[:k]


# =========================================================
# Crossover and mutation
# =========================================================
def cx_operator(ind1, ind2, T, add, d, Qv, S, E):
    c1_data, c2_data = nsga2_crossover(ind1, ind2, T, add, d, Qv, S, E)
    ind1.clear(); ind1.update(c1_data); del ind1.fitness.values; ind1.cv = 0
    ind2.clear(); ind2.update(c2_data); del ind2.fitness.values; ind2.cv = 0
    invalidate_signature(ind1); invalidate_signature(ind2)
    return ind1, ind2

def mut_operator(ind, T, add, d, t_ij, Qv, S, E):
    if USE_DRIVERSET_MUT and random.random() < DRIVERSET_MUT_PROB:
        mutated = mutate_driverset(ind, T, add, d, t_ij, Qv, S, E)
    else:
        mutated = nsga2_mutate(ind, T, add, d, t_ij, Qv, S, E)
    ind.clear(); ind.update(mutated); del ind.fitness.values; ind.cv = 0
    invalidate_signature(ind)
    return (ind,)

def nsga2_crossover(p1, p2, T, add, d, Qv, S, E):
    c1 = {t: [r[:] for r in v] for t, v in p1.items()}
    c2 = {t: [r[:] for r in v] for t, v in p2.items()}
    sd1 = compute_sd(p1); sd2 = compute_sd(p2)
    if sd1 == sd2 or random.random() < 0.30:
        for t in random.sample(T, random.randint(1, min(3, len(T)))):
            dd = add[t]
            if dd["workers"] and dd["drivers"]:
                a, b = crossover_day(c1[t], c2[t], dd)
                c1[t] = repair_day_fast(a, dd, d, Qv, S, E)
                c2[t] = repair_day_fast(b, dd, d, Qv, S, E)
        return c1, c2
    low_sd_p, high_sd_p = (p1, p2) if sd1 <= sd2 else (p2, p1)
    c1 = {}; c2 = {}
    for t_idx, t in enumerate(T):
        dd = add[t]
        if not dd["workers"] or not dd["drivers"]:
            c1[t] = [r[:] for r in p1[t]]
            c2[t] = [r[:] for r in p2[t]]
            continue
        if t_idx % 2 == 0:
            a = [r[:] for r in low_sd_p[t]]
            b = [r[:] for r in high_sd_p[t]]
        else:
            a = [r[:] for r in high_sd_p[t]]
            b = [r[:] for r in low_sd_p[t]]
        c1[t] = repair_day_fast(a, dd, d, Qv, S, E)
        c2[t] = repair_day_fast(b, dd, d, Qv, S, E)
    return c1, c2

def crossover_day(sol_a, sol_b, day_data):
    ws = set(day_data["workers"])
    def child(pri, sec):
        if not pri: return [r[:] for r in sec]
        cut = 1 if len(pri) == 1 else random.randint(1, len(pri)-1)
        c = list(pri[:cut]); used = set(p for r in c for p in r)
        for route in sec:
            nr = [p for p in route if p not in used and p in ws]
            if nr: c.append(nr); used.update(nr)
        return c
    return child(sol_a, sol_b), child(sol_b, sol_a)

def mutate_day(day_solution, d, Qv, START, END, day_data=None, t_ij=None):
    if not day_solution: return day_solution

    sol = [r[:] for r in day_solution]
    n_w = len(day_data["workers"]) if day_data else 10
    drivers_set = set(day_data["drivers"]) if day_data else None

    op_pool = ["inter_swap", "inter_swap", "driver_swap", "lns", "lns", "lns"]
    if t_ij is not None:
        op_pool.append("route_split")
    op = random.choice(op_pool)

    if op == "inter_swap" and len(sol) >= 2:
        r1, r2 = random.sample(range(len(sol)), 2)
        p1, p2 = sol[r1][1:], sol[r2][1:]
        if p1 and p2:
            sz = random.randint(1, min(len(p1), len(p2)))
            s1 = random.randint(0, len(p1)-sz); s2 = random.randint(0, len(p2)-sz)
            p1[s1:s1+sz], p2[s2:s2+sz] = p2[s2:s2+sz], p1[s1:s1+sz]
            sol[r1] = optimize_route_with_driver_swap(
                [sol[r1][0]] + p1, d, START, END, drivers_set)
            sol[r2] = optimize_route_with_driver_swap(
                [sol[r2][0]] + p2, d, START, END, drivers_set)
    elif op == "driver_swap" and day_data:
        ds = set(day_data["drivers"]); active = [r[0] for r in sol]
        unused = [dv for dv in ds if dv not in active]
        if unused and active:
            ns = 2 if (random.random() < 0.3 and
                       len(active) >= 2 and len(unused) >= 2) else 1
            for old, new in zip(random.sample(active, min(ns, len(active))),
                                random.sample(unused, min(ns, len(unused)))):
                for idx, r in enumerate(sol):
                    if r[0] == old:
                        sol[idx] = optimize_route_with_driver_swap(
                            [new] + r[1:], d, START, END, drivers_set); break
    elif op == "lns" and len(sol) >= 2:
        kl = 3 if (n_w > 15 and len(sol) >= 3) else 2
        if random.random() < 0.6:
            cs = sorted(range(len(sol)),
                        key=lambda i: route_distance(sol[i], d, START, END), reverse=True)
            si = cs[:min(kl, len(cs))]
        else:
            si = random.sample(range(len(sol)), min(kl, len(sol)))
        pool = []; sel_r = []
        for i in si: pool.extend(sol[i][1:]); sel_r.append([sol[i][0]])
        if random.random() < 0.5:
            upd = assign_by_cheapest_insertion(pool, sel_r, d, Qv, START, END)
        else:
            dp = [r[0] for r in sel_r]; ug = set(pool); upd = []
            for dv in dp:
                g = [dv]
                while len(g) < Qv and ug:
                    nn = min(ug, key=lambda w: d.get((g[-1], w), float('inf')))
                    g.append(nn); ug.discard(nn)
                upd.append(g)
            for w in list(ug):
                upd[min(range(len(upd)), key=lambda i: len(upd[i]))].append(w)
        upd = [optimize_route_with_driver_swap(r, d, START, END, drivers_set)
               for r in upd]
        new = []; ss = set(si); ui = 0
        for i, route in enumerate(sol):
            if i in ss: new.append(upd[ui]); ui += 1
            else:       new.append(route)
        sol = new
    elif op == "route_split" and day_data and t_ij is not None:
        if not sol: return sol
        ds_set = set(day_data["drivers"])
        active_drv = {r[0] for r in sol if r}
        unused_drv = [dv for dv in ds_set if dv not in active_drv]
        if not unused_drv:
            return sol
        candidates = [(i, route_travel(sol[i], t_ij, START, END))
                      for i in range(len(sol)) if len(sol[i]) >= 3]
        if not candidates:
            return sol
        longest_idx, _ = max(candidates, key=lambda x: x[1])
        r = sol[longest_idx]
        cut = max(1, len(r) // 2)
        first_half  = r[:cut]
        second_half_passengers = r[cut:]
        new_drv = random.choice(unused_drv)
        first_half = [p for p in first_half if p != new_drv]
        second_half_passengers = [p for p in second_half_passengers if p != new_drv]
        if not first_half or first_half[0] not in ds_set or not second_half_passengers:
            return sol
        second_half = [new_drv] + second_half_passengers
        sol[longest_idx] = optimize_route_with_driver_swap(
            first_half, d, START, END, drivers_set)
        sol.append(optimize_route_with_driver_swap(
            second_half, d, START, END, drivers_set))
    return sol

def nsga2_mutate(ind, T, add, d, t_ij, Qv, S, E):
    c = {t: [r[:] for r in v] for t, v in ind.items()}
    for t in random.sample(T, random.randint(1, min(3, len(T)))):
        dd = add[t]
        if dd["workers"] and dd["drivers"]:
            c[t] = repair_day_fast(
                mutate_day(c[t], d, Qv, S, E, day_data=dd, t_ij=t_ij),
                dd, d, Qv, S, E)
    return c


# =========================================================
# Weekly assembly
# Gunluk cozumleri (daily_pool[t]) farkli stratejilerle haftalik bireye
# birlestirir.
# =========================================================
def _extract_driver_sets(daily_rows):
    return [(frozenset(r[0] for r in s["sol"] if r), s) for s in daily_rows]

def _sd_overlap_cost(drv_set_a, drv_set_b):
    return len(drv_set_a & drv_set_b)

def make_individual(daily_pool, T, strategy="random", all_day_data=None,
                    t_ij=None, START=None, END=None):
    ind = {}

    if strategy == "sd_rotate":
        prev_drv_set = frozenset()
        pair_counts  = Counter()
        prev_active_drivers = set()
        for t in T:
            rows = daily_pool.get(t, [])
            if not rows: ind[t] = []; continue
            drv_sets  = _extract_driver_sets(rows)
            best_row  = None
            best_key  = None
            best_next = None
            for drv_set, row in drv_sets:
                overlap = _sd_overlap_cost(prev_drv_set, drv_set)
                new_driver_bonus = len(drv_set - prev_active_drivers)
                cand_sd, nxt = transition_sd_counts(pair_counts, prev_drv_set, drv_set)
                cand_key = (cand_sd, overlap, -new_driver_bonus, row["dist"])
                if best_key is None or cand_key < best_key:
                    best_key = cand_key; best_row = row; best_next = nxt
            ind[t] = clone_day_solution(best_row["sol"])
            prev_drv_set = frozenset(r[0] for r in ind[t] if r)
            prev_active_drivers = set(all_day_data[t]["drivers"]) if all_day_data else set()
            pair_counts = best_next if best_next is not None else pair_counts

    elif strategy == "best_dist":
        for t in T:
            rows = daily_pool.get(t, [])
            ind[t] = clone_day_solution(rows[0]["sol"]) if rows else []

    elif strategy == "high_k":
        for t in T:
            rows = daily_pool.get(t, [])
            if not rows: ind[t] = []; continue
            mk = max(s["k"] for s in rows)
            ind[t] = clone_day_solution(
                random.choice([s for s in rows if s["k"] == mk])["sol"])

    elif strategy == "x00_max":
        for t in T:
            rows = daily_pool.get(t, [])
            if not rows: ind[t] = []; continue
            def worst_route_travel(row):
                if not row["sol"]: return float('inf')
                return max(route_travel(r, t_ij, START, END) for r in row["sol"])
            best = min(rows, key=worst_route_travel)
            ind[t] = clone_day_solution(best["sol"])

    else:  # random
        for t in T:
            rows = daily_pool.get(t, [])
            ind[t] = clone_day_solution(random.choice(rows)["sol"]) if rows else []

    return ind


# =========================================================
# [PLUS] Guclendirme bilesenleri (ablasyon icin her biri bayrakla kapatilabilir)
# =========================================================
USE_ARCHIVE         = True   # C1: dis arsiv (tum nondominated cozumler saklanir)
USE_DRIVERSET_MUT   = True   # C2: surucu kumesi mutasyonu + sabit-surucu rota kurucu
USE_FINAL_POLISH    = True   # C3: arsivin surucu kumeleri sabitken gunluk birlestirme
USE_PLS             = True   # C4: surucu kumeleri uzerinde Pareto yerel arama (arsiv uzerinde)
PLS_MAX_NEIGHBORS   = 30000  # PLS'te degerlendirilen en fazla komsu (gun, kume) sayisi
USE_X00_CLIMB       = True   # C5: darbogaz gunleri birlikte iyilestirerek X00 tirmanmasi
X00_CLIMB_STEPS     = 40     # arsiv uyesi basina en fazla tirmanma adimi
USE_COMPOUND_MOVES  = True   # C5 icinde iki gunluk bilesik hamle (SD cakismasini komsu gunde cozer)
DRIVERSET_MUT_PROB  = 0.50   # mutasyon cagrilarinin bu orani C2 operatorunu kullanir
FIXED_ROUTE_TRIES   = 8      # sabit surucu kumesi icin denenen insa sayisi (sezgisel mod)
FIXED_LS_MAX_ITER   = 60
FIXED_LNS_ITER      = 80     # bozup-yeniden-kurma iterasyonu (sezgisel mod)
FIXED_ENUM_LIMIT    = 30000  # atama sayisi bunun altindaysa tam sayim (kesin gunluk cephe)
LARGE_DAY_PASSENGERS = 12    # bundan fazla yolculu gunlerde hafif kurucu ayari
LARGE_TRIES, LARGE_LNS, LARGE_LS = 3, 25, 25
POLISH_MAX_BUILDS   = 600    # C4+C5 icin en fazla YENI surucu kumesi kurulumu (butce)
NEIGH_SAMPLE        = 40     # buyuk gunlerde orneklenen en fazla komsu kume
_BUILD_COUNT = [0]

_DRVSET_CACHE = {}           # (gun deseni, surucu kumesi) -> [(dist, x0, sol), ...]
_SETCOST_CACHE = {}          # (surucu, yolcu kumesi) -> (en iyi rota, mesafe)


def reset_plus_caches():
    _DRVSET_CACHE.clear()
    _SETCOST_CACHE.clear()
    _BUILD_COUNT[0] = 0


def walk_time_of(node):
    """V1'de yurume yok. V2 surumunde bu fonksiyon yurume suresini dondurur."""
    return 0.0


def route_x_first_walk(route, t_ij, START, END):
    """Rotadaki en erken evden cikis: min_k (T_MAX - kalan sure_k - yurume_k)."""
    if not route:
        return T_MAX
    full = [START] + list(route) + [END]
    rem = 0.0
    best = T_MAX
    for k in range(len(full) - 2, 0, -1):
        rem += t_ij[(full[k], full[k + 1])]
        val = T_MAX - rem - walk_time_of(full[k])
        if val < best:
            best = val
    return best


def day_x0(day_sol, t_ij, START, END):
    vals = [route_x_first_walk(r, t_ij, START, END) for r in day_sol if r]
    return min(vals) if vals else T_MAX


def _fixed_route_cost(route, d, START, END):
    """Surucu sabit, yolcu sirasi en iyi (<=4 yolcu icin tam permutasyon).
    En iyi siralama yalnizca (surucu, yolcu kumesi)'ne bagli oldugundan
    onbellek anahtari budur."""
    key = (route[0], frozenset(route[1:]))
    hit = _SETCOST_CACHE.get(key)
    if hit is not None:
        return list(hit[0]), hit[1]
    drv = route[0]
    pas = list(route[1:])
    if len(pas) <= 4:
        best, bc = None, float("inf")
        for perm in permutations(pas):
            seq = (drv,) + perm
            c = d[(START, drv)]
            for i in range(len(seq) - 1):
                c += d[(seq[i], seq[i + 1])]
            c += d[(seq[-1], END)]
            if c < bc:
                bc, best = c, seq
    else:
        best = tuple(optimize_route_with_driver_swap(route, d, START, END, {drv}))
        bc = route_distance(list(best), d, START, END)
    if len(_SETCOST_CACHE) > 400000:
        _SETCOST_CACHE.clear()
    _SETCOST_CACHE[key] = (best, bc)
    return list(best), bc


def _insert_best(routes, w, d, Qv, START, END):
    best = None
    for idx, r in enumerate(routes):
        if len(r) >= Qv:
            continue
        seq = [START] + r + [END]
        for i in range(1, len(seq) - 1):          # surucunun onune eklenmez
            c = d[(seq[i], w)] + d[(w, seq[i + 1])] - d[(seq[i], seq[i + 1])]
            if best is None or c < best[0]:
                best = (c, idx, i)
    if best is None:
        return False
    _, idx, i = best
    routes[idx].insert(i, w)
    return True


def _local_search_fixed(routes, d, Qv, START, END, makespan_first, max_iter=None):
    """Surucular sabit; yolcu tasima ve degistirme ile iyilestirme."""
    routes = [_fixed_route_cost(r, d, START, END)[0] for r in routes]
    costs = [route_distance(r, d, START, END) for r in routes]

    def score(cs):
        return (max(cs), sum(cs)) if makespan_first else (sum(cs), max(cs))

    cur = score(costs)
    for _ in range(max_iter or FIXED_LS_MAX_ITER):
        improved = False
        n = len(routes)
        for a in range(n):
            for p in routes[a][1:]:
                for b in range(n):
                    if a == b:
                        continue
                    if len(routes[b]) < Qv:                       # tasima
                        ra = [x for x in routes[a] if x != p]
                        rb = routes[b] + [p]
                        ra, ca = _fixed_route_cost(ra, d, START, END)
                        rb, cb = _fixed_route_cost(rb, d, START, END)
                        nc = costs[:]; nc[a] = ca; nc[b] = cb
                        if score(nc) < cur:
                            routes[a], routes[b], costs, cur = ra, rb, nc, score(nc)
                            improved = True
                            break
                    for q in routes[b][1:]:                       # degistirme
                        ra = [x if x != p else q for x in routes[a]]
                        rb = [x if x != q else p for x in routes[b]]
                        ra, ca = _fixed_route_cost(ra, d, START, END)
                        rb, cb = _fixed_route_cost(rb, d, START, END)
                        nc = costs[:]; nc[a] = ca; nc[b] = cb
                        if score(nc) < cur:
                            routes[a], routes[b], costs, cur = ra, rb, nc, score(nc)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return routes


def _lns_fixed(routes, d, Qv, START, END, makespan_first, iters):
    """Bozup-yeniden-kurma: 2-3 yolcu cikarilip en iyi konumlara yeniden eklenir."""
    def sc(rs):
        cs = [route_distance(r, d, START, END) for r in rs]
        return (max(cs), sum(cs)) if makespan_first else (sum(cs), max(cs))
    best = [r[:] for r in routes]; best_s = sc(best)
    for _ in range(iters):
        pas = [p for r in best for p in r[1:]]
        if len(pas) < 2:
            break
        rem = random.sample(pas, min(len(pas), random.choice((2, 3))))
        cand = [[p for p in r if p not in rem] for r in best]
        random.shuffle(rem)
        if not all(_insert_best(cand, w, d, Qv, START, END) for w in rem):
            continue
        cand = [_fixed_route_cost(r, d, START, END)[0] for r in cand]
        cs = sc(cand)
        if cs < best_s:
            best, best_s = cand, cs
    return best


def _enumerate_fixed(drivers, passengers, d, t_ij, Qv, START, END):
    """Tum yolcu atamalari; her rota icin en iyi siralama. (mesafe, x0) cephesi."""
    k = len(drivers)
    groups = [[] for _ in range(k)]
    front = []

    def rec(i):
        if i == len(passengers):
            rs, dist = [], 0.0
            for dv, g in zip(drivers, groups):
                r, c = _fixed_route_cost([dv] + g, d, START, END)
                rs.append(r); dist += c
            if any(route_travel(r, t_ij, START, END) > T_MAX + 1e-9 for r in rs):
                return
            x0 = day_x0(rs, t_ij, START, END)
            for f in front:
                if f[0] <= dist + 1e-9 and f[1] >= x0 - 1e-9:
                    return
            front[:] = [f for f in front if not (dist <= f[0] + 1e-9 and x0 >= f[1] - 1e-9)]
            front.append((round(dist, 6), round(x0, 6), [r[:] for r in rs]))
            return
        w = passengers[i]
        for g in groups:
            if len(g) < Qv - 1:
                g.append(w); rec(i + 1); g.pop()
    rec(0)
    return front


def build_routes_fixed(day_data, drivers, d, t_ij, Qv, START, END):
    """Verilen surucu kumesiyle gunluk cozumler; (mesafe, x0) acisindan
    baskin olmayanlar dondurulur. Kucuk durumlarda tam sayim (kesin),
    buyuklerde insa + yerel arama + LNS. Sonuc onbellege alinir."""
    key = (tuple(sorted(day_data["workers"])), frozenset(drivers))
    if key in _DRVSET_CACHE:
        return _DRVSET_CACHE[key]
    _BUILD_COUNT[0] += 1
    drivers = sorted(drivers)
    passengers = [w for w in day_data["workers"] if w not in set(drivers)]
    if not drivers or len(passengers) > (Qv - 1) * len(drivers):
        _DRVSET_CACHE[key] = []
        return []
    large = len(passengers) > LARGE_DAY_PASSENGERS
    tries = LARGE_TRIES if large else FIXED_ROUTE_TRIES
    lns_it = LARGE_LNS if large else FIXED_LNS_ITER
    if len(drivers) ** len(passengers) <= FIXED_ENUM_LIMIT:
        nd = _enumerate_fixed(drivers, passengers, d, t_ij, Qv, START, END)
        nd.sort(key=lambda c: (c[0], -c[1]))
        _DRVSET_CACHE[key] = nd
        return nd
    cands = []
    for k in range(tries):
        routes = [[dv] for dv in drivers]
        order = passengers[:]
        if k == 0:
            order.sort(key=lambda w: -min(d[(dv, w)] for dv in drivers))
        else:
            random.shuffle(order)
        if not all(_insert_best(routes, w, d, Qv, START, END) for w in order):
            continue
        ms = (k % 2 == 1)
        sol = _local_search_fixed(routes, d, Qv, START, END, makespan_first=ms,
                                  max_iter=LARGE_LS if large else FIXED_LS_MAX_ITER)
        sol = _lns_fixed(sol, d, Qv, START, END, ms, lns_it)
        sol = _local_search_fixed(sol, d, Qv, START, END, makespan_first=ms,
                                  max_iter=LARGE_LS if large else FIXED_LS_MAX_ITER)
        if any(route_travel(r, t_ij, START, END) > T_MAX + 1e-9 for r in sol):
            continue
        cands.append((round(day_distance(sol, d, START, END), 6),
                      round(day_x0(sol, t_ij, START, END), 6),
                      [r[:] for r in sol]))
    uniq = {}
    for c in cands:
        uniq.setdefault((c[0], c[1]), c)
    cands = list(uniq.values())
    nd = [c for c in cands
          if not any(o[0] <= c[0] and o[1] >= c[1] and (o[0] < c[0] or o[1] > c[1])
                     for o in cands)]
    nd.sort(key=lambda c: (c[0], -c[1]))
    _DRVSET_CACHE[key] = nd
    return nd


def _day_options(dd, ns, base_sol, d, t_ij, Qv, S, E):
    """Bir gun icin surucu kumesi ns ile secenekler. Kucuk gunlerde kesin cephe
    (onbellekli tam sayim); buyuk gunlerde mevcut gunluk cozumden artimli degisiklik."""
    n_pas = len(dd["workers"]) - len(ns)
    if n_pas <= LARGE_DAY_PASSENGERS or not base_sol:
        return build_routes_fixed(dd, ns, d, t_ij, Qv, S, E)
    if n_pas > (Qv - 1) * len(ns):
        return []
    _BUILD_COUNT[0] += 1
    cur = frozenset(r[0] for r in base_sol if r)
    inc = _incremental_driver_change(base_sol, cur, set(ns), d, Qv, S, E)
    if inc is None or any(route_travel(r, t_ij, S, E) > T_MAX + 1e-9 for r in inc):
        return []
    return [(day_distance(inc, d, S, E), day_x0(inc, t_ij, S, E), inc)]


def _day_driver_sets(sol, T):
    return {t: frozenset(r[0] for r in sol.get(t, []) if r) for t in T}


def mutate_driverset(ind, T, add, d, t_ij, Qv, S, E):
    """C2: bir gunun surucu kumesini degistirir (ardisik surus cakismalarini
    hedefler) ve rotalari sabit-surucu kurucuyla yeniden insa eder."""
    c = {t: [r[:] for r in v] for t, v in ind.items()}
    D = _day_driver_sets(c, T)
    days = [t for t in T if add[t]["workers"] and add[t]["drivers"]]
    if not days:
        return c
    conflict_days = []
    for i, t in enumerate(T):
        nb = set()
        if i > 0: nb |= D[T[i - 1]]
        if i < len(T) - 1: nb |= D[T[i + 1]]
        if t in days and D[t] & nb:
            conflict_days.append(t)
    t = (random.choice(conflict_days) if conflict_days and random.random() < 0.7
         else random.choice(days))
    i = T.index(t)
    nb = set()
    if i > 0: nb |= D[T[i - 1]]
    if i < len(T) - 1: nb |= D[T[i + 1]]
    dd = add[t]
    owners = list(dd["drivers"])
    cur = set(D[t])
    free = [u for u in owners if u not in cur]
    free_pref = [u for u in free if u not in nb] or free
    r = random.random()
    new = None
    if r < 0.6 and cur and free:                                   # dondur
        out_pref = [v for v in cur if v in nb] or list(cur)
        new = (cur - {random.choice(out_pref)}) | {random.choice(free_pref)}
    elif r < 0.8 and free:                                         # surucu ekle
        new = cur | {random.choice(free_pref)}
    elif len(cur) > max(1, dd["k_min"]):                           # surucu cikar
        out_pref = [v for v in cur if v in nb] or list(cur)
        new = cur - {random.choice(out_pref)}
    if not new:
        return c
    n_pas = len(dd["workers"]) - len(new)
    if n_pas > LARGE_DAY_PASSENGERS:
        inc = _incremental_driver_change(c[t], cur, set(new), d, Qv, S, E)
        if inc is not None and not any(route_travel(r, t_ij, S, E) > T_MAX + 1e-9 for r in inc):
            c[t] = inc
        return c
    rows = build_routes_fixed(dd, new, d, t_ij, Qv, S, E)
    if not rows:
        return c
    c[t] = [rr[:] for rr in random.choice(rows)[2]]
    return c


def _incremental_driver_change(day_sol, cur, new, d, Qv, S, E):
    """Buyuk gunler icin: mevcut rotalar korunur, yalnizca degisen surucunun
    rotasi guncellenir (cikan surucunun yolculari en iyi konumlara eklenir,
    giren surucu icin en uzun rotadan yolcu aktarilir)."""
    sol = [r[:] for r in day_sol if r]
    out_d = cur - new
    in_d = new - cur
    loose = []
    for v in out_d:                               # cikan surucu: rotasi dagitilir
        for idx, r in enumerate(sol):
            if r[0] == v:
                loose += r          # v artik yolcu
                sol.pop(idx)
                break
    for u in in_d:                                # giren surucu: yeni rota
        for r in sol:
            if u in r[1:]:
                r.remove(u)
        if u in loose:
            loose.remove(u)
        newr = [u]
        if sol:
            lon = max(range(len(sol)), key=lambda i: route_distance(sol[i], d, S, E))
            mv = sol[lon][1 + (len(sol[lon]) - 1) // 2:]
            sol[lon] = sol[lon][:1 + (len(sol[lon]) - 1) // 2]
            newr += mv
        sol.append(newr)
    random.shuffle(loose)
    for w in loose:
        if not _insert_best(sol, w, d, Qv, S, E):
            return None
    sol = [_fixed_route_cost(r, d, S, E)[0] for r in sol]
    return _local_search_fixed(sol, d, Qv, S, E, makespan_first=False, max_iter=3)


class ParetoArchive:
    """C1: tum uygun ve baskin olmayan haftalik cozumler."""
    def __init__(self):
        self.items = {}          # key -> (dist, sd, x00, sol)

    @staticmethod
    def _dom(a, b):
        return (a[0] <= b[0] + 1e-9 and a[1] <= b[1] and a[2] >= b[2] - 1e-9 and
                (a[0] < b[0] - 1e-9 or a[1] < b[1] or a[2] > b[2] + 1e-9))

    def add(self, dist, sd, x00, sol):
        key = (round(dist, PARETO_DIST_ROUND), int(sd), round(x00, PARETO_X00_ROUND))
        if key in self.items:
            return False
        v = (dist, int(sd), x00)
        for o in self.items.values():
            if self._dom(o, v):
                return False
        for k2 in [k for k, o in self.items.items() if self._dom(v, o)]:
            del self.items[k2]
        self.items[key] = (dist, int(sd), x00, {t: [r[:] for r in s] for t, s in sol.items()})
        return True

    def add_population(self, pop):
        for ind in pop:
            if ind.cv == 0 and ind.fitness.valid:
                dist, sd, x00 = ind.fitness.values
                self.add(dist, sd, x00, ind)

    def as_upf(self):
        return [{"total_dist": v[0], "sd": v[1], "x00": v[2], "cv": 0,
                 "ind": v[3]} for v in self.items.values()]


def polish_archive(archive, T, add, d, t_ij, Qv, S, E):
    """C3: her arsiv uyesinin gunluk surucu kumeleri sabitken, gunluk
    alternatiflerin (mesafe, x0) baskin olmayan birlesimleri arsive eklenir."""
    for dist0, sd0, x0_0, sol in list(archive.items.values()):
        D = _day_driver_sets(sol, T)
        partial = [(0.0, T_MAX, {})]
        for t in T:
            dd = add[t]
            opts = [(day_distance(sol[t], d, S, E), day_x0(sol[t], t_ij, S, E), sol[t])]
            if dd["workers"] and D[t]:
                opts += build_routes_fixed(dd, D[t], d, t_ij, Qv, S, E)
            new = []
            for pd_, px, pc in partial:
                for od, ox, os_ in opts:
                    nc = dict(pc); nc[t] = os_
                    new.append((pd_ + od, min(px, ox), nc))
            new = [a for a in new
                   if not any(b[0] <= a[0] - 1e-9 and b[1] >= a[1] or
                              b[0] <= a[0] and b[1] >= a[1] + 1e-9 for b in new)]
            uniq = {}
            for a in new:
                uniq.setdefault((round(a[0], 6), round(a[1], 6)), a)
            partial = list(uniq.values())
        for td, tx, comb in partial:
            archive.add(td, sd0, tx, comb)


def _sd_from_sets(D, T):
    cnt = Counter()
    for a, b in zip(T[:-1], T[1:]):
        for v in D[a] & D[b]:
            cnt[v] += 1
    return max(cnt.values()) if cnt else 0


def pareto_local_search(archive, T, add, d, t_ij, Qv, S, E):
    """C4: arsivdeki her cozum icin, bir gunun surucu kumesinde tek degisiklik
    (degistir / ekle / cikar) yapilir; o gun sabit-surucu kurucunun cephesiyle
    yeniden kurulur ve sonuc arsive eklenir. Yeni eklenen cozumler de taranir."""
    explored = set()
    budget = PLS_MAX_NEIGHBORS
    build_end = _BUILD_COUNT[0] + POLISH_MAX_BUILDS // 2
    while budget > 0:
        todo = [k for k in archive.items if k not in explored]
        if not todo:
            break
        for key in todo:
            explored.add(key)
            if key not in archive.items:
                continue
            dist0, sd0, x00, sol = archive.items[key]
            D = _day_driver_sets(sol, T)
            day_d = {t: day_distance(sol[t], d, S, E) for t in T}
            day_x = {t: day_x0(sol[t], t_ij, S, E) for t in T}
            for t in T:
                dd = add[t]
                if not dd["workers"] or not D[t]:
                    continue
                neigh = _neighbor_sets(D[t], set(dd["drivers"]), dd["k_min"])[1:]
                other_d = dist0 - day_d[t]
                other_x = min([day_x[u] for u in T if u != t] or [T_MAX])
                for ns in neigh:
                    budget -= 1
                    if budget <= 0 or _BUILD_COUNT[0] > build_end:
                        return
                    opts = _day_options(dd, ns, sol[t], d, t_ij, Qv, S, E)
                    if not opts:
                        continue
                    D2 = dict(D); D2[t] = frozenset(ns)
                    sd2 = _sd_from_sets(D2, T)
                    for od, ox, os_ in opts:
                        nsol = {u: sol[u] for u in T}; nsol[t] = os_
                        archive.add(other_d + od, sd2, min(other_x, ox), nsol)


def _neighbor_sets(cur, owners, k_min, must_drop=None):
    """Tek degisiklikli komsu surucu kumeleri. must_drop verilirse yalnizca o
    suruculerden birini cikaran/degistiren kumeler. Buyukse orneklenir."""
    free = owners - cur
    drop = (cur & must_drop) if must_drop is not None else cur
    out = [] if must_drop is not None else [cur]
    out += [cur - {v} | {u} for v in drop for u in free]
    if must_drop is None:
        out += [cur | {u} for u in free]
    if len(cur) > max(1, k_min):
        out += [cur - {v} for v in drop]
    if len(out) > NEIGH_SAMPLE:
        keep = out[:1] if must_drop is None else []
        out = keep + random.sample(out[len(keep):], NEIGH_SAMPLE - len(keep))
    return out


def x00_climb(archive, T, add, d, t_ij, Qv, S, E):
    """C5: X00 haftanin en kotu gunune bagli oldugundan tek gunluk degisiklik
    X00'i yukseltemez. Her adimda darbogaz gunlerin hepsi birlikte, kendi
    surucu kumesi veya komsu kumeler icinden X00'i asan en kisa mesafeli
    secenekle degistirilir. SD ust siniri once uyenin SD'si, sonra serbest."""
    days = [t for t in T if add[t]["workers"] and add[t]["drivers"]]
    budget_end = _BUILD_COUNT[0] + POLISH_MAX_BUILDS // 2
    for dist0, sd0, x00_0, sol0 in list(archive.items.values()):
        if _BUILD_COUNT[0] > budget_end:
            break
        for sd_cap in sorted({sd0, len(T) - 1}):
            sol = {t: [r[:] for r in sol0[t]] for t in T}
            D = _day_driver_sets(sol, T)
            for _ in range(X00_CLIMB_STEPS):
                if _BUILD_COUNT[0] > budget_end:
                    break
                dx = {t: day_x0(sol[t], t_ij, S, E) for t in T}
                X = min(dx.values())
                bott = [t for t in days if dx[t] <= X + 1e-9]
                ok = True
                for t in bott:
                    dd = add[t]
                    best = None
                    i = T.index(t)
                    adj = [T[j] for j in (i - 1, i + 1) if 0 <= j < len(T) and T[j] in days]
                    for ns in _neighbor_sets(D[t], set(dd["drivers"]), dd["k_min"]):
                        ns = frozenset(ns)
                        opts = [o for o in _day_options(dd, ns, sol[t], d, t_ij, Qv, S, E)
                                if o[1] > X + 1e-6]
                        if not opts:
                            continue
                        od, ox, os_ = min(opts, key=lambda o: o[0])
                        D2 = dict(D); D2[t] = ns
                        if _sd_from_sets(D2, T) <= sd_cap:
                            if best is None or od < best[0]:
                                best = (od, os_, ns, None)
                            continue
                        if not USE_COMPOUND_MOVES:
                            continue
                        # iki gunluk bilesik hamle: komsu gunun cakisan suruculerini degistir
                        for u in adj:
                            if not (D[u] & ns):
                                continue
                            du = add[u]
                            if _BUILD_COUNT[0] > budget_end:
                                break
                            for nu in _neighbor_sets(D[u], set(du["drivers"]), du["k_min"],
                                                     must_drop=frozenset(ns)):
                                nu = frozenset(nu)
                                D3 = dict(D2); D3[u] = nu
                                if _sd_from_sets(D3, T) > sd_cap:
                                    continue
                                ou = [o for o in _day_options(du, nu, sol[u], d, t_ij, Qv, S, E)
                                      if o[1] > X + 1e-6]
                                if not ou:
                                    continue
                                b2 = min(ou, key=lambda o: o[0])
                                extra = b2[0] - day_distance(sol[u], d, S, E)
                                if best is None or od + extra < best[0]:
                                    best = (od + extra, os_, ns, (u, b2[2], nu))
                    if best is None:
                        ok = False
                        break
                    sol[t] = [r[:] for r in best[1]]
                    D[t] = best[2]
                    if best[3] is not None:
                        u, su, nu = best[3]
                        sol[u] = [r[:] for r in su]
                        D[u] = nu
                if not ok:
                    break
                tot = sum(day_distance(sol[t], d, S, E) for t in T)
                archive.add(tot, _sd_from_sets(D, T),
                            min(day_x0(sol[t], t_ij, S, E) for t in T),
                            {t: [r[:] for r in sol[t]] for t in T})


# =========================================================
# [PLUS] Durdurma kurali ve secim secenegi
#   1) En fazla nesil: NSGA2_GEN (ayarlanan parametre)
#   2) Durgunluk: en az STOP_MIN_GEN_NEW nesilden sonra, arsivin HV'si son
#      STOP_STALL_GEN nesilde goreli olarak STOP_HV_REL_EPS'ten fazla artmadiysa dur.
#      HV ham birimlerde, calistirma basinda sabitlenen referans noktasiyla, kesin.
#   3) Guvenlik siniri: STOP_SAFETY_CAP_S (yalnizca takilmaya karsi; raporlanir)
# =========================================================
STOP_MODE          = "stagnation"   # "stagnation" (yeni) | "legacy" (eski 7 sayacli kural + sure siniri)
STOP_MIN_GEN_NEW   = 50
STOP_STALL_GEN     = 50
STOP_HV_REL_EPS    = 0.001
STOP_SAFETY_CAP_S  = 1800.0
SELECTION          = "nsga2"        # "nsga2" | "nsga3" | "spea2" (karsilastirma deneyleri icin)
NSGA3_REF_P        = 12             # NSGA-III referans noktasi bolme sayisi (3 amac -> 91 nokta)


def exact_hv_raw(points, ref):
    """points: (mesafe min, SD min, X00 max). SD tam sayi oldugundan SD
    dilimleri uzerinde 2B HV toplanir (kesin)."""
    P = [p for p in points if p[0] < ref[0] and p[1] < ref[1] and p[2] > ref[2]]
    if not P:
        return 0.0
    levels = sorted({p[1] for p in P}) + [ref[1]]
    tot = 0.0
    for a, b in zip(levels[:-1], levels[1:]):
        pts = sorted((p[0], p[2]) for p in P if p[1] <= a)
        area, cur = 0.0, ref[2]
        for i, (dd, xx) in enumerate(pts):
            nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
            cur = max(cur, xx)
            area += (nxt - dd) * (cur - ref[2])
        tot += area * (b - a)
    return tot


class StagnationStopper:
    def __init__(self, ref, t0):
        self.ref, self.t0 = ref, t0
        self.hist = []
        self.safety_hit = False

    def update(self, points):
        self.hist.append(exact_hv_raw(points, self.ref))

    def stop(self, gen):
        if time.perf_counter() - self.t0 >= STOP_SAFETY_CAP_S:
            self.safety_hit = True
            return True
        if gen < STOP_MIN_GEN_NEW or len(self.hist) <= STOP_STALL_GEN:
            return False
        old, now = self.hist[-1 - STOP_STALL_GEN], self.hist[-1]
        return now - old <= STOP_HV_REL_EPS * max(abs(old), 1e-12)


def _hv_ref_from_population(pop, T):
    feas = [ind.fitness.values for ind in pop if ind.cv == 0 and ind.fitness.valid]
    vals = feas or [ind.fitness.values for ind in pop if ind.fitness.valid]
    dmax = max(v[0] for v in vals)
    xmin = min(v[2] for v in vals)
    return (1.5 * dmax, float(len(T)), xmin - 30.0)


def _current_points(pop, archive):
    if USE_ARCHIVE and archive.items:
        return [(v[0], v[1], v[2]) for v in archive.items.values()]
    feas = [ind for ind in pop if ind.cv == 0 and ind.fitness.valid]
    pts = [tuple(ind.fitness.values) for ind in feas]
    return [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and q[2] >= p[2] and q != p for q in pts)]


_NSGA3_REFS = {}


def sel_constraint_generic(individuals, k):
    """SELECTION'a gore NSGA-II / NSGA-III / SPEA2 cevresel secimi.
    Uygun cozumler once; eksik kalirsa kisit ihlali en kucuk olanlar."""
    if SELECTION == "nsga2":
        return sel_constraint_nsga2(individuals, k)
    feasible = [ind for ind in individuals if ind.cv == 0]
    infeasible = sorted([ind for ind in individuals if ind.cv > 0], key=lambda ind: ind.cv)
    if SELECTION == "nsga3":
        if NSGA3_REF_P not in _NSGA3_REFS:
            _NSGA3_REFS[NSGA3_REF_P] = tools.uniform_reference_points(3, NSGA3_REF_P)
        sel = lambda pop, kk: tools.selNSGA3(pop, kk, _NSGA3_REFS[NSGA3_REF_P])
    elif SELECTION == "spea2":
        sel = tools.selSPEA2
    else:
        raise ValueError(SELECTION)
    if len(feasible) >= k:
        return sel(feasible, k)
    return list(feasible) + infeasible[:k - len(feasible)]


def select_parents(pop):
    if SELECTION == "nsga2":
        return tools.selTournamentDCD(pop, 4)
    return tools.selRandom(pop, 4)


# =========================================================
# Pareto front (3D)
# =========================================================
def get_pareto_front(population):
    feasible = [ind for ind in population if ind.cv == 0]
    if not feasible:
        min_cv   = min(ind.cv for ind in population)
        feasible = [ind for ind in population if ind.cv == min_cv]
    vals = [ind.fitness.values for ind in feasible]
    n = len(vals)
    dominated = [False] * n
    for i in range(n):
        if dominated[i]: continue
        di, si, xi = vals[i]
        for j in range(n):
            if i == j or dominated[j]: continue
            dj, sj, xj = vals[j]
            if (dj <= di and sj <= si and xj >= xi and
                    (dj < di or sj < si or xj > xi)):
                dominated[i] = True; break
    return [feasible[i] for i in range(n) if not dominated[i]]

def unique_pareto_from_front(pf_inds, d, t_ij, START, END, T):
    seen = {}
    for ind in pf_inds:
        dist = sum(day_distance(ind[t], d, START, END) for t in T)
        sd   = int(ind.fitness.values[1])
        x00  = float(ind.fitness.values[2])
        key  = (round(dist, PARETO_DIST_ROUND), sd, round(x00, PARETO_X00_ROUND))
        if key not in seen or dist < seen[key]["total_dist"]:
            seen[key] = {"total_dist": dist, "sd": sd, "x00": x00,
                         "cv": ind.cv, "ind": ind}

    rows = list(seen.values())
    kept = []
    for i, pi in enumerate(rows):
        di = round(pi["total_dist"], PARETO_DIST_ROUND)
        si = int(pi["sd"])
        xi = round(pi["x00"], PARETO_X00_ROUND)
        dominated = False
        for j, pj in enumerate(rows):
            if i == j:
                continue
            dj = round(pj["total_dist"], PARETO_DIST_ROUND)
            sj = int(pj["sd"])
            xj = round(pj["x00"], PARETO_X00_ROUND)
            if (dj <= di and sj <= si and xj >= xi and
                    (dj < di or sj < si or xj > xi)):
                dominated = True
                break
        if not dominated:
            kept.append(pi)
    return kept


# =========================================================
# Hypervolume (3D) — pymoo, fallback olarak basit MC
# =========================================================
try:
    from pymoo.indicators.hv import HV as _PymooHV
    _PYMOO_AVAILABLE = True
except ImportError:
    _PYMOO_AVAILABLE = False

def _mc_hv(valid, ref, x_max_obj, n_samples=5000):
    if not valid: return 0.0
    d_min = min(p[0] for p in valid)
    s_min = min(p[1] for p in valid)
    if x_max_obj:
        x_extr = max(p[2] for p in valid)
        if d_min >= ref[0] or s_min >= ref[1] or x_extr <= ref[2]: return 0.0
        box = (ref[0] - d_min) * (ref[1] - s_min) * (x_extr - ref[2])
    else:
        x_extr = min(p[2] for p in valid)
        if d_min >= ref[0] or s_min >= ref[1] or x_extr >= ref[2]: return 0.0
        box = (ref[0] - d_min) * (ref[1] - s_min) * (ref[2] - x_extr)
    if box <= 0: return 0.0
    rng = random.Random(42); n = n_samples; hits = 0
    for _ in range(n):
        rd = d_min + (ref[0] - d_min) * rng.random()
        rs = s_min + (ref[1] - s_min) * rng.random()
        if x_max_obj:
            rx = ref[2] + (x_extr - ref[2]) * rng.random()
            for d_, s_, x_ in valid:
                if d_ <= rd and s_ <= rs and x_ >= rx: hits += 1; break
        else:
            rx = x_extr + (ref[2] - x_extr) * rng.random()
            for d_, s_, x_ in valid:
                if d_ <= rd and s_ <= rs and x_ <= rx: hits += 1; break
    return box * hits / n

def hypervolume_3d(pts, ref, n_samples=5000):
    # Stopper icin n_samples=1000 ile cagrilir; final metrik bu fonksiyonu kullanmaz.
    valid = [(p["total_dist"], p["sd"], p["x00"]) for p in pts
             if p["total_dist"] <= ref[0] and p["sd"] <= ref[1] and p["x00"] >= ref[2]]
    if not valid: return 0.0
    if _PYMOO_AVAILABLE:
        F = np.array([[d_, s_, -x_] for (d_, s_, x_) in valid])
        ref_pt = np.array([ref[0], ref[1], -ref[2]])
        try:
            return float(_PymooHV(ref_point=ref_pt)(F))
        except Exception:
            pass
    return _mc_hv(valid, ref, x_max_obj=True, n_samples=n_samples)

def hypervolume_min_3d(pts, ref=(1.1, 1.1, 1.1)):
    # Final metrik: n_samples=5000 (tam hassasiyet, run sonunda 1 kez cagrilir).
    valid = [(p["total_dist"], p["sd"], p["x00"]) for p in pts
             if p["total_dist"] <= ref[0] and p["sd"] <= ref[1] and p["x00"] <= ref[2]]
    if not valid: return 0.0
    if _PYMOO_AVAILABLE:
        try:
            return float(_PymooHV(ref_point=np.array(ref))(np.array(valid)))
        except Exception:
            pass
    return _mc_hv(valid, ref, x_max_obj=False, n_samples=5000)


# =========================================================
# Stopper
# =========================================================
class Stopper:
    def __init__(self, t0=None):
        self.bHV = 0; self.bPF = 0
        self.bD  = float("inf"); self.bS = float("inf"); self.bX = float("-inf")
        self.nHV = 0; self.nPF = 0; self.nO = 0; self.nSD = 0; self.nX = 0
        self.t0  = t0 if t0 is not None else time.perf_counter()

    def update(self, hv, pf, bd, bs, bx):
        if hv > self.bHV + 0.01: self.bHV = hv; self.nHV = 0
        else: self.nHV += 1
        if pf > self.bPF: self.bPF = pf; self.nPF = 0
        else: self.nPF += 1
        imp = False
        if bd < self.bD - 0.1: self.bD = bd; imp = True
        if bs < self.bS:        self.bS = bs; imp = True; self.nSD = 0
        else:                   self.nSD += 1
        if bx > self.bX + 0.01: self.bX = bx; imp = True; self.nX  = 0
        else:                   self.nX  += 1
        if imp: self.nO = 0
        else:   self.nO += 1

    def stop(self, gen, structural_pf1=False):
        if time.perf_counter() - self.t0 >= STOP_RUNTIME_CAP_S:
            return True
        if (structural_pf1 and gen >= STOP_STRUCT_PF1_GEN and self.bPF <= 1 and
                self.nO >= STOP_STRUCT_PF1_NO_IMP):
            return True
        if gen < STOP_MIN_GEN: return False
        if self.bPF <= 1 and gen < 150: return False
        main_stop = (self.nO >= STOP_NO_IMP_BEST_OBJ and
                     self.nHV >= STOP_NO_IMP_HV)
        sd_stop = (self.nSD >= STOP_NO_IMP_SD * 2 and self.nHV >= 30)
        x00_stop = (self.nX >= STOP_NO_IMP_X00 * 2 and self.nHV >= 30)
        return main_stop or sd_stop or x00_stop

    def info(self):
        elapsed = time.perf_counter() - self.t0
        return f"niHV={self.nHV} niSD={self.nSD} niX={self.nX} niObj={self.nO} rt={elapsed:.1f}s"


# =========================================================
# Toolbox
# =========================================================
def build_toolbox(daily_pool, T, add, d, t_ij, Qv, S, E):
    toolbox = base.Toolbox()
    def _make_ind(strategy="random"):
        return make_deap_individual(
            make_individual(daily_pool, T, strategy, all_day_data=add,
                            t_ij=t_ij, START=S, END=E))
    def _make_sd_aware():
        return make_deap_individual(_make_sd_aware_individual(add, d, Qv, S, E, T))
    toolbox.register("individual_sd_rotate",  _make_ind, strategy="sd_rotate")
    toolbox.register("individual_sd_aware",   _make_sd_aware)
    toolbox.register("individual_x00_max",    _make_ind, strategy="x00_max")
    toolbox.register("individual_best_dist",  _make_ind, strategy="best_dist")
    toolbox.register("individual_high_k",     _make_ind, strategy="high_k")
    toolbox.register("individual_random",     _make_ind, strategy="random")
    toolbox._random_factories = (
        toolbox.individual_sd_rotate,
        toolbox.individual_x00_max,
        toolbox.individual_best_dist,
        toolbox.individual_high_k,
        toolbox.individual_random,
    )
    toolbox.register("evaluate", evaluate_individual,
                     all_day_data=add, d=d, t_ij=t_ij, START=S, END=E, Qv=Qv,
                     sig_keys=tuple(T))
    toolbox.register("mate",   cx_operator,  T=T, add=add, d=d, Qv=Qv, S=S, E=E)
    toolbox.register("mutate", mut_operator, T=T, add=add, d=d, t_ij=t_ij,
                     Qv=Qv, S=S, E=E)
    toolbox.register("select", sel_constraint_generic)
    return toolbox

def random_individual_from_toolbox(toolbox):
    return random.choice(toolbox._random_factories)()

def diversify_population(pop, toolbox, T, attempts=10, keep_signatures=None,
                         max_copies=1):
    pop_keys = [get_signature(ind, T) for ind in pop]
    counts = Counter(keep_signatures or [])
    seen_in_batch = Counter()
    needs_work = False
    for key in pop_keys:
        seen_in_batch[key] += 1
        if counts[key] + seen_in_batch[key] > max_copies:
            needs_work = True
            break
    if not needs_work:
        return pop
    diversified = []
    for ind, key in zip(pop, pop_keys):
        if counts[key] < max_copies:
            diversified.append(ind); counts[key] += 1; continue
        repl = None
        for _ in range(attempts):
            cand = random_individual_from_toolbox(toolbox)
            if random.random() < 0.70:
                toolbox.mutate(cand)
            cand_key = get_signature(cand, T)
            if counts[cand_key] < max_copies:
                repl = cand; key = cand_key; break
        diversified.append(repl if repl is not None else ind)
        counts[key] += 1
    return diversified

def build_internal_hv_ref(daily_pool, T):
    worst_dist = 0.0
    for t in T:
        rows = daily_pool.get(t, [])
        if rows:
            worst_dist += max(s["dist"] for s in rows)
    if worst_dist <= 0:
        worst_dist = 1.0
    worst_sd = float(max(1, len(T)))
    worst_x00 = 0.0
    return (worst_dist * 1.05, worst_sd, worst_x00)


# =========================================================
# Solver
# =========================================================
def solve_case(case_id, use_v2=False, verbose=True, seed=None):
    t0 = time.perf_counter()
    c0 = time.process_time()
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
    reset_case_caches()
    reset_plus_caches()
    I, T, A, Sit, d, t_ij, Qv, S, E = load_data(case_id, use_v2)
    add = {t: get_day_data(t, I, A, Sit, Qv) for t in T}

    if verbose: print(f"\n{'='*50}\nTEST {case_id}\n{'='*50}")
    global _T_PAIRS
    _T_PAIRS = [(T[i], T[i+1]) for i in range(len(T)-1)]

    pat_map = {}; pat_days = {}
    for t in T:
        dd = add[t]
        if not dd["workers"] or not dd["drivers"]: pat_map[t] = None; continue
        pat = (tuple(sorted(dd["workers"])), tuple(sorted(dd["drivers"])))
        pat_map[t] = pat; pat_days.setdefault(pat, []).append(t)
    n_unique_patterns = len(pat_days)
    structural_pf1 = all(
        (not dd["workers"]) or (dd["k_min"] == dd["k_max"])
        for dd in add.values())

    daily_pool = {}; cache = {}
    for t in T:
        pat = pat_map[t]
        if pat is None: daily_pool[t] = []; continue
        if pat in cache:
            daily_pool[t] = clone_daily_rows(cache[pat])
            if verbose and len(pat_days[pat]) > 1:
                bd = daily_pool[t][0]["dist"] if daily_pool[t] else 0
                print(f"  Gun {t}: {len(daily_pool[t])} aday (shared, d*={bd:.1f})")
            continue
        rows = build_daily_pool(add[t], d, Qv, S, E)
        daily_pool[t] = rows; cache[pat] = rows
        if verbose:
            ns = len(pat_days[pat]); tag = f" x{ns}gun" if ns > 1 else ""
            if rows:
                ks = sorted(set(s['k'] for s in rows))
                print(f"  Gun {t}: {len(rows)} aday, d*={rows[0]['dist']:.1f}, k={ks}{tag}")
            else: print(f"  Gun {t}: 0 aday")

    toolbox = build_toolbox(daily_pool, T, add, d, t_ij, Qv, S, E)

    if verbose: print(f"[NSGA-II 3OBJ] pop={NSGA2_POP} maxgen={NSGA2_GEN}")

    N = NSGA2_POP
    n_sd_rotate = int(N * INIT_RATIOS["sd_rotate"])
    n_sd_aware  = 0 if n_unique_patterns == 1 else int(N * INIT_RATIOS["sd_aware"])
    n_x00_max   = int(N * INIT_RATIOS["x00_max"])
    n_best_dist = int(N * INIT_RATIOS["best_dist"])
    n_high_k    = int(N * INIT_RATIOS["high_k"])

    pop = (
        [toolbox.individual_sd_rotate()  for _ in range(n_sd_rotate)] +
        [toolbox.individual_sd_aware()   for _ in range(n_sd_aware)]  +
        [toolbox.individual_x00_max()    for _ in range(n_x00_max)]   +
        [toolbox.individual_best_dist()  for _ in range(n_best_dist)] +
        [toolbox.individual_high_k()     for _ in range(n_high_k)]
    )
    while len(pop) < N:
        pop.append(toolbox.individual_random())
    pop = diversify_population(pop, toolbox, T, attempts=12, max_copies=2)
    init_unique = len({get_signature(ind, T) for ind in pop})

    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    archive = ParetoArchive()
    if USE_ARCHIVE:
        archive.add_population(pop)

    if verbose:
        sd_counts = Counter(int(ind.fitness.values[1]) for ind in pop)
        x00_vals = [ind.fitness.values[2] for ind in pop]
        print(f"  Baslangic SD: {dict(sorted(sd_counts.items()))}")
        print(f"  Baslangic X00: min={min(x00_vals):.1f} max={max(x00_vals):.1f} med={sorted(x00_vals)[len(x00_vals)//2]:.1f}")
        print(f"  Baslangic unique: {init_unique}/{len(pop)}")

    href = build_internal_hv_ref(daily_pool, T)
    stp  = Stopper(t0=t0); fgen = NSGA2_GEN
    stp2 = StagnationStopper(_hv_ref_from_population(pop, T), t0)   # [PLUS]
    n_evals = len(pop)
    pop  = toolbox.select(pop, len(pop))

    for gen in range(1, NSGA2_GEN + 1):
        offspring = []
        while len(offspring) < N:
            parents = select_parents(pop)
            random.shuffle(parents)
            for a, b in ((parents[0], parents[1]), (parents[2], parents[3])):
                p1, p2 = clone_individual(a), clone_individual(b)
                if random.random() < NSGA2_CX: toolbox.mate(p1, p2)
                if random.random() < NSGA2_MUT: toolbox.mutate(p1)
                if random.random() < NSGA2_MUT: toolbox.mutate(p2)
                offspring.extend([p1, p2])
                if len(offspring) >= N:
                    break
        offspring = diversify_population(
            offspring[:N], toolbox, T, attempts=6,
            keep_signatures=[get_signature(ind, T) for ind in pop],
            max_copies=1)

        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid: ind.fitness.values = toolbox.evaluate(ind)
        n_evals += len(invalid)

        combined = pop + offspring[:N]
        pop = toolbox.select(combined, N)
        if USE_ARCHIVE:
            archive.add_population(offspring[:N])

        if STOP_MODE == "stagnation":                                   # [PLUS]
            stp2.update(_current_points(pop, archive))
            if gen % 50 == 0 and len(_ROUTE_OPT_CACHE) > 40000:
                _ROUTE_OPT_CACHE.clear()
            if verbose and gen % 25 == 0:
                print(f"  g{gen:3d} HV(arsiv)={stp2.hist[-1]:.1f}")
            if stp2.stop(gen):
                fgen = gen; break
            continue
        if True:
            pf_inds = get_pareto_front(pop)
            upf     = unique_pareto_from_front(pf_inds, d, t_ij, S, E, T)
            hv      = hypervolume_3d(upf, href, n_samples=1000)
            psz     = len(upf)
            bd      = min(p["total_dist"] for p in upf) if upf else float("inf")
            bs      = min(p["sd"]         for p in upf) if upf else float("inf")
            bx      = max(p["x00"]        for p in upf) if upf else float("-inf")
            stp.update(hv, psz, bd, bs, bx)

            if gen % 50 == 0 and len(_ROUTE_OPT_CACHE) > 40000:
                _ROUTE_OPT_CACHE.clear()

            if verbose and gen % 25 == 0:
                print(f"  g{gen:3d} PF:{psz} d*:{bd:.1f} SD*:{int(bs)} X00*:{bx:.1f} {stp.info()}")

            if stp.stop(gen, structural_pf1=structural_pf1): fgen = gen; break
    else: fgen = NSGA2_GEN

    pf_inds = get_pareto_front(pop)
    if USE_ARCHIVE:
        archive.add_population(pop)
        if USE_X00_CLIMB:
            x00_climb(archive, T, add, d, t_ij, Qv, S, E)
        if USE_PLS:
            pareto_local_search(archive, T, add, d, t_ij, Qv, S, E)
        if USE_FINAL_POLISH:
            polish_archive(archive, T, add, d, t_ij, Qv, S, E)
        upf = archive.as_upf()
    else:
        upf = unique_pareto_from_front(pf_inds, d, t_ij, S, E, T)
    rt      = time.perf_counter() - t0
    cpu     = time.process_time() - c0

    if verbose:
        pts_str = "  ".join(f"(d={p['total_dist']:.1f},SD={p['sd']},X00={p['x00']:.1f})"
                            for p in sorted(upf, key=lambda x: (x["sd"], x["total_dist"])))
        print(f"  => PF={len(upf)}  [{pts_str}]  {rt:.1f}s g={fgen}")

    return {"case_id": case_id,
            "runtime": rt, "cpu_time": cpu, "final_gen": fgen,
            "n_evals": n_evals, "safety_cap_hit": stp2.safety_hit,
            "d": d, "t_ij": t_ij, "Qv": Qv, "START": S, "END": E,
            "all_day_data": add, "pareto_front": upf,
            "pareto_size": len(upf), "T": T, "seed": seed,
            "eval_cache_size": len(_EVAL_CACHE),
            "init_unique": init_unique,
            "final_unique": len({get_signature(ind, T) for ind in pop})}


def print_report(result):
    pf = result["pareto_front"]
    print(f"\n--- TEST {result['case_id']} ---")
    print(f"PF={result['pareto_size']}  {result['runtime']:.1f}s  g={result['final_gen']}")
    for p in sorted(pf, key=lambda x: x["total_dist"]):
        print(f"  dist={p['total_dist']:.3f}  SD={p['sd']}  X00={p['x00']:.3f}")


# =========================================================
# Metric helpers
# =========================================================
def pareto_dicts_from_result(result):
    return [{"total_dist": float(p["total_dist"]), "sd": int(p["sd"]),
             "x00": float(p["x00"])} for p in result["pareto_front"]]

def copy_solution(sol):
    return {t: [route[:] for route in day_sol] for t, day_sol in sol.items()}

def pack_run_record(result, run_id):
    pareto_rows = []
    for sol_id, p in enumerate(sorted(result["pareto_front"],
                                      key=lambda x: (x["sd"], x["total_dist"], -x["x00"])), start=1):
        pareto_rows.append({
            "sol_id": sol_id,
            "total_dist": float(p["total_dist"]),
            "sd": int(p["sd"]),
            "x00": float(p["x00"]),
            "cv": int(p.get("cv", 0)),
            "solution": copy_solution(p["ind"]),
        })
    return {
        "Test": result["case_id"],
        "Run": run_id,
        "Seed": result["seed"],
        "ParetoSize": result["pareto_size"],
        "Runtime_s": float(result["runtime"]),
        "CPU_s": float(result.get("cpu_time", result["runtime"])),
        "FinalGen": int(result["final_gen"]),
        "pareto_points": pareto_dicts_from_result(result),
        "pareto_solutions": pareto_rows,
    }

def nondominated_points(points):
    uniq = []; seen = set()
    for p in points:
        key = (round(float(p["total_dist"]), 6), int(p["sd"]),
               round(float(p["x00"]), 6))
        if key in seen: continue
        seen.add(key)
        uniq.append({"total_dist": float(p["total_dist"]),
                     "sd": int(p["sd"]),
                     "x00": float(p["x00"])})
    nd = []
    for i, pi in enumerate(uniq):
        dominated = False
        for j, pj in enumerate(uniq):
            if i == j: continue
            if (pj["total_dist"] <= pi["total_dist"] and pj["sd"] <= pi["sd"] and
                    pj["x00"] >= pi["x00"] and
                    (pj["total_dist"] < pi["total_dist"] or pj["sd"] < pi["sd"] or
                     pj["x00"] > pi["x00"])):
                dominated = True; break
        if not dominated:
            nd.append(pi)
    return sorted(nd, key=lambda x: (x["total_dist"], x["sd"], -x["x00"]))

def metric_bounds_3d(points):
    if not points:
        return {"dmin": 0.0, "dmax": 1.0, "smin": 0.0, "smax": 1.0,
                "xmin": 0.0, "xmax": 1.0}
    ds = [float(p["total_dist"]) for p in points]
    ss = [float(p["sd"]) for p in points]
    xs = [float(p["x00"]) for p in points]
    return {"dmin": min(ds), "dmax": max(ds),
            "smin": min(ss), "smax": max(ss),
            "xmin": min(xs), "xmax": max(xs)}

def normalize_points_3d(points, bounds):
    out = []
    dr = bounds["dmax"] - bounds["dmin"]
    sr = bounds["smax"] - bounds["smin"]
    xr = bounds["xmax"] - bounds["xmin"]
    for p in points:
        out.append({
            "total_dist": 0.0 if dr <= 1e-12 else
                          ((float(p["total_dist"]) - bounds["dmin"]) / dr),
            "sd":         0.0 if sr <= 1e-12 else
                          ((float(p["sd"]) - bounds["smin"]) / sr),
            "x00":        0.0 if xr <= 1e-12 else
                          ((bounds["xmax"] - float(p["x00"])) / xr),
        })
    return out

def spacing_metric_3d(points):
    if len(points) <= 1: return 0.0
    dists = []
    for i, pi in enumerate(points):
        best = float("inf")
        for j, pj in enumerate(points):
            if i == j: continue
            cur = (abs(pi["total_dist"] - pj["total_dist"]) +
                   abs(pi["sd"] - pj["sd"]) +
                   abs(pi["x00"] - pj["x00"]))
            if cur < best: best = cur
        dists.append(best)
    avg = sum(dists) / len(dists)
    return math.sqrt(sum((di - avg)**2 for di in dists) / max(1, len(dists)-1))

def maxspread_metric_3d(points):
    if not points: return 0.0
    dvals = [p["total_dist"] for p in points]
    svals = [p["sd"] for p in points]
    xvals = [p["x00"] for p in points]
    return math.sqrt((max(dvals)-min(dvals))**2 +
                     (max(svals)-min(svals))**2 +
                     (max(xvals)-min(xvals))**2)


# =========================================================
# Output writers
# =========================================================
def summarize_run_rows(run_rows):
    metrics = []
    for cid in sorted({row["Test"] for row in run_rows}):
        case_rows = [row for row in run_rows if row["Test"] == cid]
        all_pts = [
            {"total_dist": float(pt["total_dist"]), "sd": int(pt["sd"]),
             "x00": float(pt["x00"])}
            for row in case_rows for pt in row["pareto_points"]
        ]
        bounds = metric_bounds_3d(all_pts) if all_pts else None
        for row in case_rows:
            pts = nondominated_points(row["pareto_points"])
            if len(pts) < 2 or bounds is None:
                metrics.append({
                    "Test": row["Test"], "Run": row["Run"],
                    "ParetoSize": row["ParetoSize"],
                    "Runtime_s": row["Runtime_s"],
                    "CPU_s": row.get("CPU_s", row["Runtime_s"]),
                    "FinalGen": row["FinalGen"],
                    "HV": 0.0, "Spacing": 0.0, "MaxSpread": 0.0,
                })
                continue
            norm_pts = normalize_points_3d(pts, bounds)
            hv_val = hypervolume_min_3d(norm_pts, (1.1, 1.1, 1.1))
            metrics.append({
                "Test": row["Test"], "Run": row["Run"],
                "ParetoSize": row["ParetoSize"],
                "Runtime_s": row["Runtime_s"],
                "CPU_s": row.get("CPU_s", row["Runtime_s"]),
                "FinalGen": row["FinalGen"],
                "HV": hv_val,
                "Spacing": spacing_metric_3d(norm_pts) if len(norm_pts) >= 2 else 0.0,
                "MaxSpread": maxspread_metric_3d(norm_pts) if len(norm_pts) >= 2 else 0.0,
            })
    return metrics

def write_run_summary(run_metrics):
    cols = ["Test", "Run", "ParetoSize", "Runtime_s", "CPU_s", "FinalGen",
            "HV", "Spacing", "MaxSpread"]
    df = pd.DataFrame(run_metrics, columns=cols).sort_values(["Test", "Run"])
    for col in ["Runtime_s", "HV", "Spacing", "MaxSpread"]:
        df[col] = df[col].map(lambda x: round(float(x), 6))
    df.to_csv(os.path.join(DIR_OUT, "run_summary.csv"),
              index=False, encoding="utf-8-sig")

def write_metrics_summary(run_metrics):
    df = pd.DataFrame(run_metrics)
    summary = df.groupby("Test", as_index=False).agg({
        "HV": ["mean", "std"],
        "Spacing": ["mean", "std"],
        "MaxSpread": ["mean", "std"],
        "Runtime_s": ["mean", "std"],
    })
    summary.columns = [
        "Test",
        "HV_mean", "HV_std",
        "Spacing_mean", "Spacing_std",
        "MaxSpread_mean", "MaxSpread_std",
        "AverageRuntime_s", "Runtime_std",
    ]
    summary = summary.fillna(0.0).sort_values("Test")
    for col in summary.columns:
        if col != "Test":
            summary[col] = summary[col].map(lambda x: round(float(x), 6))
    summary.to_csv(os.path.join(DIR_OUT, "metrics_summary.csv"),
                   index=False, encoding="utf-8-sig")

def write_test_outputs(run_rows):
    for cid in sorted({row["Test"] for row in run_rows}):
        _, _, _, _, d, t_ij, _, S, E = load_data(cid, USE_V2)
        case_rows = sorted([row for row in run_rows if row["Test"] == cid],
                           key=lambda row: row["Run"])

        # Pareto noktalari
        with open(os.path.join(DIR_OUT, f"pareto_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "TotalDist", "SD", "X00", "CV"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    w.writerow([
                        row["Run"], sol["sol_id"],
                        f"{sol['total_dist']:.6f}",
                        sol["sd"],
                        f"{sol['x00']:.6f}",
                        sol["cv"],
                    ])

        # Rotalar
        with open(os.path.join(DIR_OUT, f"routes_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "t", "k", "driver",
                        "route_idx", "node_order", "distance", "travel_time"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    for t in sorted(sol["solution"]):
                        day_sol = sol["solution"][t]
                        for route_idx, route in enumerate(day_sol, start=1):
                            full = [S] + route + [E]
                            tt = route_travel(route, t_ij, S, E)
                            w.writerow([
                                row["Run"], sol["sol_id"], t, len(day_sol),
                                route[0] if route else "-",
                                route_idx,
                                "->".join(map(str, full)),
                                f"{route_distance(route, d, S, E):.6f}",
                                f"{tt:.6f}",
                            ])

        with open(os.path.join(DIR_OUT, f"xit_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "t", "driver", "node", "Xit"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    for t in sorted(sol["solution"]):
                        day_sol = sol["solution"][t]
                        for route in day_sol:
                            if not route: continue
                            full = [S] + route + [E]
                            x_at = [0.0] * len(full)
                            x_at[-1] = T_MAX
                            for k in range(len(full)-2, -1, -1):
                                x_at[k] = x_at[k+1] - t_ij[(full[k], full[k+1])]
                            for k_idx in range(1, len(full)-1):
                                w.writerow([
                                    row["Run"], sol["sol_id"], t,
                                    route[0],
                                    full[k_idx],
                                    f"{x_at[k_idx]:.4f}",
                                ])

def write_experiment_outputs(run_rows, run_metrics):
    for m in run_metrics:
        m["Runtime_s"] = round(float(m["Runtime_s"]), 6)
        m["HV"]        = round(float(m["HV"]), 6)
        m["Spacing"]   = round(float(m["Spacing"]), 6)
        m["MaxSpread"] = round(float(m["MaxSpread"]), 6)
    write_run_summary(run_metrics)
    write_metrics_summary(run_metrics)
    write_test_outputs(run_rows)


# =========================================================
# Experiment runner
# =========================================================
def run_experiment(case_range=range(1, 25), n_runs=30,
                   seed_base=20260411, verbose=False):
    t0 = time.perf_counter()
    run_rows = []
    for run_id in range(1, n_runs + 1):
        run_seed = seed_base + run_id * 1000
        if verbose:
            print(f"\n{'='*28}\nRUN {run_id} (seed={run_seed})\n{'='*28}")
        for cid in case_range:
            res = solve_case(cid, USE_V2, verbose=False, seed=run_seed + cid)
            run_rows.append(pack_run_record(res, run_id))
            if verbose:
                print(f"test {cid:2d}  pf={res['pareto_size']}  rt={res['runtime']:.2f}s")
    run_metrics = summarize_run_rows(run_rows)
    write_experiment_outputs(run_rows, run_metrics)
    if verbose:
        print(f"\nFinished in {(time.perf_counter() - t0) / 60:.1f} min")
    return run_rows, run_metrics


if __name__ == "__main__":
    run_experiment(case_range=range(1, 25), n_runs=30, verbose=True)
