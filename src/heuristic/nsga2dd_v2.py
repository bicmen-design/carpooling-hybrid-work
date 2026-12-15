# -*- coding: utf-8 -*-
"""
[PLUS] Deneme4 -> PLUS degisiklikleri (kodda "[PLUS]" ile isaretli):
  - X00 artik EVDEN CIKIS saati: alternatif noktadan alinan yolcu icin
    (alinma saati - yurume suresi). Yurume sureleri Walking/walking_testX.csv.
  - Suruculer her zaman evden cikar: car_owner_testX_v2.csv dosyasinda yalnizca
    ev dugumleri (2i-1) arac sahibi olarak isaretlidir (yeni dosyalar pakette).
  - C1-C5 bilesenleri (dis arsiv, surucu kumesi mutasyonu + kesin gunluk cephe,
    birlestirme, PLS, X00 tirmanmasi) V1 PLUS ile aynidir; her biri bayrakla kapanir.
  - Pareto yuvarlama 2/3 ondalik; CPU suresi kaydi.
3OBJ_NSGA2_V2_Deneme5
=====================
V2 (alternatif pickup point) carpool icin 3-amacli NSGA-II.

Deneme4 -> Deneme5:
  - select_compromise_3d, metric_bounds_3d kaldirildi (olü kod)
  - solve_case: best/td/SD/X00 hesabi kaldirildi; result'tan cikarildi
  - run_experiment verbose print sadeleştirildi: pf + rt
  - Gereksiz satirir-ici yorumlar temizlendi

Deneme4 temeli:
  - HV stopper n=1000, final metrik n=5000
  - _ROUTE_OPT_CACHE her 50 gen / 40000 siniri
  - Deneme2 algoritmasi (diversify degisikligi yok)

OBJ1: Minimize total travel distance.
OBJ2: Minimize SD (max consecutive-day driver reuse).
OBJ3: Maximize X00 (latest possible earliest departure across all days).
"""

import os, math, random, time, csv
from collections import Counter
from itertools import permutations, product

import pandas as pd
import numpy as np
from deap import base, creator, tools


# =========================================================
# Settings
# =========================================================
USE_V2 = True

DAILY_PER_K           = 4
DAILY_KEEP_PER_K      = 3
K_OFFSET_MAX          = 5
LOCAL_ITER_SMALL      = 8
LOCAL_ITER_LARGE      = 20
LOCAL_NO_IMP          = 4
PARETO_DIST_ROUND     = 2   # [PLUS] 1 -> 2
PARETO_X00_ROUND      = 3   # [PLUS] 1 -> 3

NSGA2_POP = 150
NSGA2_GEN = 300
NSGA2_CX  = 0.80
NSGA2_MUT = 0.40

STOP_NO_IMP_HV         = 50
STOP_NO_IMP_BEST_OBJ   = 60
STOP_MIN_GEN           = 80
STOP_NO_IMP_SD         = 40
STOP_NO_IMP_X00        = 40
STOP_STRUCT_PF1_GEN    = 80
STOP_STRUCT_PF1_NO_IMP = 25
STOP_RUNTIME_CAP_S     = 90.0

INIT_RATIOS = {
    "sd_rotate":      0.18,
    "sd_aware":       0.12,
    "x00_max":        0.15,
    "best_dist":      0.10,
    "high_k":         0.10,
    "pickup_diverse": 0.08,
}

Qv_DEFAULT = 5
T_MAX      = 120.0
TIJ_RATIO  = 0.5

V2_PICKUP_SWAP_WEIGHT = 2

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.environ.get("CARPOOL_DATA", os.path.join(_REPO, "data"))
DIR_CAR_OWNER = os.path.join(DATA_DIR, "Car_Owner")
DIR_SCHEDULE = os.path.join(DATA_DIR, "Schedule")
DIR_DIST = os.path.join(DATA_DIR, "Distance_Matrix")
DIR_WALK = os.path.join(DATA_DIR, "Walking")
DIR_OUT = os.environ.get("CARPOOL_OUT", os.path.join(_REPO, "results", "heuristic_runs/V2"))
WALK = {}                                                       # [PLUS] dugum -> yurume (dk)
os.makedirs(DIR_OUT, exist_ok=True)


# =========================================================
# V2 globals
# =========================================================
worker_of = {}
K_global  = {}

def reset_v2_globals():
    worker_of.clear()
    K_global.clear()

def setup_v2_mappings(n_emp, n_v2):
    reset_v2_globals()
    for ip in range(1, n_v2 + 1):
        i = (ip + 1) // 2
        worker_of[ip] = i
        K_global.setdefault(i, []).append(ip)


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
def load_data(case_id):
    base_name = f"test{case_id}_v2"
    car_raw = pd.read_csv(
        os.path.join(DIR_CAR_OWNER, f"car_owner_{base_name}.csv"), header=None)
    if car_raw.shape[1] == 1:
        Ov = car_raw.copy(); Ov.columns = ["O"]
        Ov.index = range(1, len(Ov) + 1)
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

    n_v2  = max(dij_df.index) - 1
    n_emp = n_v2 // 2
    I     = list(range(1, n_emp + 1))
    T     = sorted(Sit.columns.tolist())
    START = 0
    END   = n_v2 + 1

    setup_v2_mappings(n_emp, n_v2)

    # [PLUS] yurume sureleri: alternatif nokta (2i) icin dosyadan, ev (2i-1) icin 0
    WALK.clear()
    wk = pd.read_csv(os.path.join(DIR_WALK, f"walking_test{case_id}.csv"))
    wmap = dict(zip(wk["employee"].astype(int), wk["walk_time_min"].astype(float)))
    for i in range(1, n_emp + 1):
        WALK[2 * i - 1] = 0.0
        WALK[2 * i] = float(wmap[i])

    A_v2 = [ip for ip in range(1, n_v2 + 1)
            if ip in Ov.index and int(Ov.loc[ip, "O"]) == 1]

    return I, T, A_v2, Sit, d, t_ij, Qv_DEFAULT, START, END, n_emp, n_v2


def get_day_data(t, I, A_v2, Sit, Qv):
    workers = [i for i in I if int(Sit.loc[i, t]) == 1]
    pickup_options = {w: list(K_global.get(w, [])) for w in workers}
    driver_pickups = {w: [ip for ip in K_global.get(w, []) if ip in A_v2]
                      for w in workers}
    driver_workers = [w for w in workers if driver_pickups[w]]
    n_w = len(workers)
    return {
        "day": t,
        "workers": workers,
        "driver_workers": driver_workers,
        "pickup_options": pickup_options,
        "driver_pickups": driver_pickups,
        "k_min": math.ceil(n_w / Qv) if n_w > 0 else 0,
        "k_max": len(driver_workers),
    }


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
    """[PLUS] Rotadaki en erken EVDEN CIKIS: min_k (T_MAX - kalan sure_k - yurume_k).
    Surucu ev dugumunden ciktigi icin yurume 0; alternatif noktadan alinan yolcu
    evden yurume suresi kadar once cikar."""
    if not route: return T_MAX
    key = (id(t_ij), START, END, tuple(route))
    hit = _RXF_CACHE.get(key)
    if hit is not None:
        return hit
    full = [START] + list(route) + [END]
    rem, best = 0.0, T_MAX
    for k in range(len(full) - 2, 0, -1):
        rem += t_ij[(full[k], full[k + 1])]
        val = T_MAX - rem - WALK.get(full[k], 0.0)
        if val < best:
            best = val
    if len(_RXF_CACHE) > 400000:
        _RXF_CACHE.clear()
    _RXF_CACHE[key] = best
    return best

def day_distance(day_solution, d, START, END):
    return sum(route_distance(r, d, START, END) for r in day_solution)


# =========================================================
# V2 helpers
# =========================================================
def driver_worker_of_route(route):
    return worker_of[route[0]] if route else None

def workers_in_day(day_sol):
    return [worker_of[ip] for r in day_sol for ip in r]


# =========================================================
# Feasibility
# =========================================================
def check_feasibility(day_solution, day_data, Qv):
    workers_set     = set(day_data["workers"])
    drv_workers_set = set(day_data["driver_workers"])
    pickup_opts     = day_data["pickup_options"]
    drv_pickups     = day_data["driver_pickups"]

    workers_assigned = [worker_of[ip] for r in day_solution for ip in r]
    counts   = Counter(workers_assigned)
    missing  = [w for w in day_data["workers"] if counts[w] == 0]
    multiple = {w: c for w, c in counts.items() if c > 1 and w in workers_set}
    overload = [r for r in day_solution if len(r) > Qv]

    bad_driver = []
    for r in day_solution:
        if not r: continue
        w0 = worker_of[r[0]]
        if w0 not in drv_workers_set:
            bad_driver.append(r); continue
        if r[0] not in drv_pickups.get(w0, []):
            bad_driver.append(r)

    bad_pickup = []
    for r in day_solution:
        for ip in r:
            w = worker_of[ip]
            if w not in workers_set: continue
            if ip not in pickup_opts.get(w, []):
                bad_pickup.append((r, ip))

    nonworking = [worker_of[ip] for r in day_solution for ip in r
                  if worker_of[ip] not in workers_set]

    feasible = not any([missing, multiple, overload, bad_driver, bad_pickup, nonworking])
    return {"feasible": feasible, "missing": missing, "multiple": multiple,
            "overload": overload, "bad_driver": bad_driver,
            "bad_pickup": bad_pickup, "nonworking": nonworking}

def compute_cv(feas):
    return (len(feas["missing"]) + sum(feas["multiple"].values()) +
            len(feas["overload"]) + len(feas["bad_driver"]) +
            len(feas["bad_pickup"]) + len(feas["nonworking"]))


# =========================================================
# Route optimization
# =========================================================
def optimize_route_v2(route, d, START, END,
                      drv_workers_set=None, drv_pickups=None,
                      pickup_options=None):
    if not route: return route

    drv_key = tuple(sorted(drv_workers_set)) if drv_workers_set is not None else None
    pck_key = (tuple(sorted((w, tuple(sorted(ips))) for w, ips in drv_pickups.items()))
               if drv_pickups is not None else None)
    opt_key = (tuple(sorted((w, tuple(sorted(ips))) for w, ips in pickup_options.items()))
               if pickup_options is not None else None)
    key = (id(d), START, END, tuple(route), drv_key, pck_key, opt_key)
    cached = _ROUTE_OPT_CACHE.get(key)
    if cached is not None:
        return list(cached)

    pck_opts = pickup_options if pickup_options is not None else K_global

    route_workers = []
    seen_w = set()
    for ip in route:
        w = worker_of[ip]
        if w not in seen_w:
            route_workers.append(w); seen_w.add(w)

    if drv_workers_set is not None:
        candidate_workers = [w for w in route_workers if w in drv_workers_set]
    else:
        candidate_workers = [route_workers[0]] if route_workers else []
    if not candidate_workers:
        _ROUTE_OPT_CACHE[key] = tuple(route)
        return route[:]

    n_passengers = len(route_workers) - 1
    if n_passengers <= 3:
        best_route = route[:]
        best_dist  = float("inf")
        for dw in candidate_workers:
            drv_ip_options = (drv_pickups[dw] if drv_pickups is not None and dw in drv_pickups
                              else [ip for ip in route if worker_of[ip] == dw])
            if not drv_ip_options: continue
            passenger_workers = [w for w in route_workers if w != dw]
            passenger_pickup_options = {w: list(pck_opts.get(w, [])) for w in passenger_workers}
            for drv_ip in drv_ip_options:
                pickup_choices = [[]]
                for w in passenger_workers:
                    opts = passenger_pickup_options.get(w, [])
                    if not opts: pickup_choices = []; break
                    pickup_choices = [prev + [(w, ip)] for prev in pickup_choices for ip in opts]
                for choice in pickup_choices:
                    chosen_ips = [ip for _, ip in choice]
                    for perm in permutations(chosen_ips):
                        seq  = [drv_ip] + list(perm)
                        cost = route_distance(seq, d, START, END)
                        if cost < best_dist:
                            best_dist = cost; best_route = seq
        _ROUTE_OPT_CACHE[key] = tuple(best_route)
        return best_route

    def _stage1_order_and_driver(rt):
        if not rt: return rt, 0.0
        rw = []; sn = set()
        for ip in rt:
            w = worker_of[ip]
            if w not in sn: rw.append(w); sn.add(w)
        cw = ([w for w in rw if w in drv_workers_set] if drv_workers_set is not None
              else ([rw[0]] if rw else []))
        if not cw: return rt[:], route_distance(rt, d, START, END)
        worker_to_ip = {worker_of[ip]: ip for ip in rt}
        best_seq = rt[:]; best_d = route_distance(rt, d, START, END)
        for dw in cw:
            drv_ip_opts = (drv_pickups[dw] if drv_pickups is not None and dw in drv_pickups
                           else [worker_to_ip[dw]])
            if not drv_ip_opts: continue
            passenger_ws  = [w for w in rw if w != dw]
            passenger_ips = [worker_to_ip[w] for w in passenger_ws]
            for drv_ip in drv_ip_opts:
                if len(passenger_ips) <= 4:
                    for perm in permutations(passenger_ips):
                        seq = [drv_ip] + list(perm)
                        cost = route_distance(seq, d, START, END)
                        if cost < best_d: best_d = cost; best_seq = seq
                else:
                    cur = drv_ip; rem = list(passenger_ips)
                    seq = [drv_ip]; cost = d[(START, drv_ip)]
                    while rem:
                        nxt = min(rem, key=lambda ip: d[(cur, ip)])
                        cost += d[(cur, nxt)]; seq.append(nxt); rem.remove(nxt); cur = nxt
                    cost += d[(cur, END)]
                    if cost < best_d: best_d = cost; best_seq = seq
        return best_seq, best_d

    def _stage2_pickup_swap(rt, cur_d):
        if not rt: return rt, cur_d
        improved = True; seq = rt[:]; sd = cur_d
        while improved:
            improved = False
            for pos in range(len(seq)):
                ip = seq[pos]; w = worker_of[ip]
                alts = (drv_pickups[w] if pos == 0 and drv_pickups is not None and w in drv_pickups
                        else pck_opts.get(w, []))
                for new_ip in alts:
                    if new_ip == ip: continue
                    cand = seq[:]; cand[pos] = new_ip
                    cd = route_distance(cand, d, START, END)
                    if cd < sd - 1e-9:
                        seq = cand; sd = cd; improved = True; break
                if improved: break
        return seq, sd

    cur_seq, cur_d = _stage1_order_and_driver(route)
    cur_seq, cur_d = _stage2_pickup_swap(cur_seq, cur_d)
    for _ in range(2):
        new_seq, new_d = _stage1_order_and_driver(cur_seq)
        if new_d < cur_d - 1e-9:
            new_seq, new_d = _stage2_pickup_swap(new_seq, new_d)
            if new_d < cur_d - 1e-9:
                cur_seq, cur_d = new_seq, new_d; continue
        break

    _ROUTE_OPT_CACHE[key] = tuple(cur_seq)
    return cur_seq


def optimize_routes_v2(day_solution, day_data, d, START, END):
    drv_set  = set(day_data["driver_workers"])
    drv_pck  = day_data["driver_pickups"]
    pck_opts = day_data["pickup_options"]
    return [optimize_route_v2(r, d, START, END,
                              drv_workers_set=drv_set, drv_pickups=drv_pck,
                              pickup_options=pck_opts)
            for r in day_solution]


def cheapest_insertion_v2(w, routes, K_w, d, Qv, START, END):
    best_cost = float("inf"); best = None
    for ip in K_w:
        for r_idx, route in enumerate(routes):
            if len(route) >= Qv or not route: continue
            for insert_idx in range(1, len(route) + 1):
                prev_node = route[insert_idx - 1]
                next_node = route[insert_idx] if insert_idx < len(route) else END
                cost = d[(prev_node, ip)] + d[(ip, next_node)] - d[(prev_node, next_node)]
                if cost < best_cost:
                    best_cost = cost; best = (ip, r_idx, insert_idx)
    return best, best_cost


def assign_by_cheapest_insertion_v2(workers_to_assign, routes, day_data,
                                     d, Qv, START, END, shuffle=True):
    pickup_opts = day_data["pickup_options"]
    drv_pickups = day_data["driver_pickups"]
    drv_workers = day_data["driver_workers"]
    remaining = list(workers_to_assign)
    if shuffle: random.shuffle(remaining)
    for w in remaining:
        K_w = pickup_opts.get(w, [])
        if not K_w: continue
        best, _ = cheapest_insertion_v2(w, routes, K_w, d, Qv, START, END)
        if best is not None:
            ip, r_idx, pos = best
            routes[r_idx].insert(pos, ip)
        else:
            free_drv = next(
                (dw for dw in drv_workers
                 if dw not in {worker_of[r[0]] for r in routes if r}), None)
            if free_drv is not None:
                routes.append([drv_pickups[free_drv][0], K_w[0]])
            else:
                routes[min(range(len(routes)), key=lambda i: len(routes[i]))].append(K_w[0])
    return routes


# =========================================================
# Repair
# =========================================================
def repair_day_fast(day_solution, day_data, d, Qv, START, END):
    workers     = day_data["workers"]
    drv_workers = day_data["driver_workers"]
    drv_set     = set(drv_workers)
    workers_set = set(workers)
    pickup_opts = day_data["pickup_options"]
    drv_pickups = day_data["driver_pickups"]

    day_solution = [r for r in day_solution if r]

    seen_workers = set()
    cleaned = []
    for route in day_solution:
        new_r = []
        for ip in route:
            w = worker_of[ip]
            if w not in workers_set or w in seen_workers: continue
            if ip not in pickup_opts.get(w, []):
                alts = pickup_opts.get(w, [])
                if not alts: continue
                ip = alts[0]
            new_r.append(ip); seen_workers.add(w)
        if new_r: cleaned.append(new_r)
    day_solution = cleaned

    valid = []
    for route in day_solution:
        w0 = worker_of[route[0]]
        if w0 in drv_set:
            if route[0] in drv_pickups[w0]:
                valid.append(route); continue
            target_ip = drv_pickups[w0][0]
            if target_ip in route: route.remove(target_ip)
            route[0] = target_ip
            valid.append(route)
        else:
            replacement = None
            for ip in route:
                w = worker_of[ip]
                if w in drv_set and ip in drv_pickups[w]:
                    replacement = ip; break
            if replacement is None:
                for ip in route:
                    w = worker_of[ip]
                    if w in drv_set and drv_pickups[w]:
                        new_ip = drv_pickups[w][0]
                        if new_ip in route and new_ip != ip: route.remove(new_ip)
                        idx = route.index(ip); route[idx] = new_ip
                        replacement = new_ip; break
            if replacement is None:
                for ip in route: seen_workers.discard(worker_of[ip])
                continue
            route.remove(replacement); route.insert(0, replacement)
            valid.append(route)
    day_solution = valid

    assigned_workers = {worker_of[ip] for r in day_solution for ip in r}
    missing = [w for w in workers if w not in assigned_workers]
    if missing:
        if not day_solution:
            if drv_workers:
                d0 = drv_workers[0]
                day_solution = [[drv_pickups[d0][0]]]
                missing = [w for w in missing if w != d0]
        day_solution = assign_by_cheapest_insertion_v2(
            missing, day_solution, day_data, d, Qv, START, END)

    for route in day_solution:
        while len(route) > Qv:
            overflow_ip = route.pop()
            overflow_w  = worker_of[overflow_ip]
            placed = False
            for r2 in day_solution:
                if r2 is not route and len(r2) < Qv:
                    K_w = pickup_opts.get(overflow_w, [overflow_ip])
                    best, _ = cheapest_insertion_v2(overflow_w, [r2], K_w, d, Qv, START, END)
                    if best is not None:
                        ip, _, pos = best; r2.insert(pos, ip); placed = True; break
                    else:
                        r2.append(overflow_ip); placed = True; break
            if not placed:
                free_drv = next(
                    (dw for dw in drv_workers
                     if dw not in {worker_of[r[0]] for r in day_solution if r}), None)
                if free_drv is not None:
                    day_solution.append([drv_pickups[free_drv][0], overflow_ip])
                else:
                    day_solution.append([overflow_ip])

    return optimize_routes_v2(day_solution, day_data, d, START, END)


# =========================================================
# Daily solution builders
# =========================================================
def _select_drivers_medoids(driver_workers, workers, d, day_data, k):
    if k >= len(driver_workers): return driver_workers[:]
    pck_opts = day_data["pickup_options"]
    drv_pck  = day_data["driver_pickups"]
    def d_eff(dw, w):
        return min(d.get((ip_d, ip_w), float("inf"))
                   for ip_d in drv_pck[dw] for ip_w in pck_opts[w])
    selected = []; remaining = set(driver_workers)
    best = min(remaining, key=lambda dw: sum(d_eff(dw, w) for w in workers))
    selected.append(best); remaining.discard(best)
    for _ in range(k - 1):
        if not remaining: break
        w_near = {w: min(d_eff(s, w) for s in selected) for w in workers}
        best = None; best_imp = -1
        for dw in remaining:
            imp = sum(max(0, w_near[w] - d_eff(dw, w)) for w in workers)
            if imp > best_imp: best_imp = imp; best = dw
        if best is None: best = random.choice(list(remaining))
        selected.append(best); remaining.discard(best)
    return selected


def _initial_routes_from_drivers(selected_drivers, day_data):
    drv_pck = day_data["driver_pickups"]
    return [[drv_pck[dw][0]] for dw in selected_drivers if drv_pck.get(dw)]


def _build_daily_cheapest(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drv_workers = day_data["driver_workers"]
    if not workers or not drv_workers: return []
    k = max(1, min(k, len(drv_workers)))
    selected_dw = random.sample(drv_workers, k)
    routes = _initial_routes_from_drivers(selected_dw, day_data)
    remaining = [w for w in workers if w not in set(selected_dw)]
    routes = assign_by_cheapest_insertion_v2(remaining, routes, day_data, d, Qv, START, END)
    return optimize_routes_v2(routes, day_data, d, START, END)


def _build_daily_deterministic(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drv_workers = day_data["driver_workers"]
    if not workers or not drv_workers: return []
    k = max(1, min(k, len(drv_workers)))
    selected_dw = _select_drivers_medoids(drv_workers, workers, d, day_data, k)
    routes = _initial_routes_from_drivers(selected_dw, day_data)
    remaining = [w for w in workers if w not in set(selected_dw)]
    pck_opts = day_data["pickup_options"]
    drv_pck  = day_data["driver_pickups"]
    def min_d_to_drivers(w):
        return min(d.get((ip_d, ip_w), float("inf"))
                   for dw in selected_dw for ip_d in drv_pck[dw]
                   for ip_w in pck_opts[w])
    remaining.sort(key=min_d_to_drivers)
    routes = assign_by_cheapest_insertion_v2(
        remaining, routes, day_data, d, Qv, START, END, shuffle=False)
    return optimize_routes_v2(routes, day_data, d, START, END)


def _build_daily_medoids(day_data, d, Qv, k, START, END):
    workers = day_data["workers"]; drv_workers = day_data["driver_workers"]
    if not workers or not drv_workers: return []
    k = max(1, min(k, len(drv_workers)))
    selected_dw = _select_drivers_medoids(drv_workers, workers, d, day_data, k)
    routes = _initial_routes_from_drivers(selected_dw, day_data)
    remaining = [w for w in workers if w not in set(selected_dw)]
    routes = assign_by_cheapest_insertion_v2(remaining, routes, day_data, d, Qv, START, END)
    return optimize_routes_v2(routes, day_data, d, START, END)


def _build_daily_sd_aware(day_data, d, Qv, k, START, END, prev_drv_workers):
    workers = day_data["workers"]; drv_workers = day_data["driver_workers"]
    if not workers or not drv_workers: return []
    k = max(1, min(k, len(drv_workers)))
    exclusive = [dw for dw in drv_workers if dw not in prev_drv_workers]
    shared    = [dw for dw in drv_workers if dw in prev_drv_workers]
    selected_dw = []
    if exclusive:
        selected_dw.extend(_select_drivers_medoids(
            exclusive, workers, d, day_data, min(k, len(exclusive))))
    if len(selected_dw) < k and shared:
        need = k - len(selected_dw)
        selected_dw.extend(_select_drivers_medoids(
            shared, workers, d, day_data, min(need, len(shared))))
    if len(selected_dw) < k:
        rem_drv = [dw for dw in drv_workers if dw not in selected_dw]
        if rem_drv:
            selected_dw.extend(_select_drivers_medoids(
                rem_drv, workers, d, day_data, min(k - len(selected_dw), len(rem_drv))))
    routes    = _initial_routes_from_drivers(selected_dw, day_data)
    remaining = [w for w in workers if w not in set(selected_dw)]
    routes = assign_by_cheapest_insertion_v2(remaining, routes, day_data, d, Qv, START, END)
    return optimize_routes_v2(routes, day_data, d, START, END)


def _make_sd_aware_individual(all_day_data, d, Qv, START, END, T):
    ind = {}; prev_drv_workers = frozenset()
    for t in T:
        dd = all_day_data[t]
        if not dd["workers"] or not dd["driver_workers"]: ind[t] = []; continue
        sol = _build_daily_sd_aware(dd, d, Qv, dd["k_min"], START, END, prev_drv_workers)
        sol = repair_day_fast(sol, dd, d, Qv, START, END)
        ind[t] = sol
        prev_drv_workers = frozenset(driver_worker_of_route(r) for r in sol if r)
    return ind


# =========================================================
# Daily pool
# =========================================================
def _daily_signature(sol, d, START, END):
    return (len(sol),
            tuple(sorted(driver_worker_of_route(r) for r in sol if r)),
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
    if len(day_data["workers"]) < 15: return day_data["k_min"]
    if not day_data["workers"] or not day_data["driver_workers"]: return day_data["k_min"]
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
    if not day_data["workers"] or not day_data["driver_workers"]: return []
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
                  else (min(4, DAILY_PER_K) if k == k_max and k > k_upper else DAILY_PER_K))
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
# SD metric
# =========================================================
_T_PAIRS: list = []

def compute_sd(full_solution):
    driver_days: dict = {}
    for t, day_sol in full_solution.items():
        for route in day_sol:
            if route:
                w = worker_of[route[0]]
                if w not in driver_days: driver_days[w] = set()
                driver_days[w].add(t)
    if not driver_days: return 0
    best = 0
    for days in driver_days.values():
        cnt = sum(1 for a, b in _T_PAIRS if a in days and b in days)
        if cnt > best: best = cnt
    return best


def driver_pair_count_map(full_solution):
    counts = Counter()
    day_drv_workers = {
        t: {worker_of[route[0]] for route in day_sol if route}
        for t, day_sol in full_solution.items()
    }
    for a, b in _T_PAIRS:
        for dw in day_drv_workers.get(a, set()) & day_drv_workers.get(b, set()):
            counts[dw] += 1
    return counts


def transition_sd_counts(pair_counts, prev_drv_set, cand_drv_set):
    nxt = Counter(pair_counts)
    for dw in prev_drv_set & cand_drv_set: nxt[dw] += 1
    return (max(nxt.values()) if nxt else 0), nxt


# =========================================================
# X00 metric
# =========================================================
def compute_x00(full_solution, t_ij, START, END):
    x0_per_day = []
    for t, day_sol in full_solution.items():
        x_firsts = [route_x_first(r, t_ij, START, END) for r in day_sol if r]
        if x_firsts: x0_per_day.append(min(x_firsts))
    return min(x0_per_day) if x0_per_day else T_MAX


def count_time_violations(full_solution, t_ij, START, END):
    cnt = 0
    for t, day_sol in full_solution.items():
        for route in day_sol:
            if route and route_travel(route, t_ij, START, END) > T_MAX: cnt += 1
    return cnt


# =========================================================
# Evaluation
# =========================================================
def evaluate_individual(ind, all_day_data, d, t_ij, START, END, Qv, sig_keys=None):
    sig = (get_signature(ind, sig_keys) if sig_keys is not None
           else solution_signature(ind))
    cached = _EVAL_CACHE.get(sig)
    if cached is not None:
        ind.cv = cached[3]; return cached[:3]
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
# Selection
# =========================================================
def sel_constraint_nsga2(individuals, k):
    feasible   = [ind for ind in individuals if ind.cv == 0]
    infeasible = [ind for ind in individuals if ind.cv > 0]
    infeasible.sort(key=lambda ind: ind.cv)
    if len(feasible) >= k: return tools.selNSGA2(feasible, k)
    selected  = tools.selNSGA2(feasible, len(feasible)) if feasible else []
    remaining = k - len(selected)
    if infeasible and remaining > 0:
        saved = {id(ind): ind.fitness.values for ind in infeasible}
        for ind in infeasible: ind.fitness.values = (float(ind.cv), 0.0, 0.0)
        selected += tools.selNSGA2(infeasible, min(remaining, len(infeasible)))
        for ind in infeasible:
            if id(ind) in saved: ind.fitness.values = saved[id(ind)]
            else: del ind.fitness.values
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
            if dd["workers"] and dd["driver_workers"]:
                a, b = crossover_day(c1[t], c2[t], dd)
                c1[t] = repair_day_fast(a, dd, d, Qv, S, E)
                c2[t] = repair_day_fast(b, dd, d, Qv, S, E)
        return c1, c2
    low_sd_p, high_sd_p = (p1, p2) if sd1 <= sd2 else (p2, p1)
    c1 = {}; c2 = {}
    for t_idx, t in enumerate(T):
        dd = add[t]
        if not dd["workers"] or not dd["driver_workers"]:
            c1[t] = [r[:] for r in p1[t]]; c2[t] = [r[:] for r in p2[t]]; continue
        if t_idx % 2 == 0:
            a = [r[:] for r in low_sd_p[t]]; b = [r[:] for r in high_sd_p[t]]
        else:
            a = [r[:] for r in high_sd_p[t]]; b = [r[:] for r in low_sd_p[t]]
        c1[t] = repair_day_fast(a, dd, d, Qv, S, E)
        c2[t] = repair_day_fast(b, dd, d, Qv, S, E)
    return c1, c2


def crossover_day(sol_a, sol_b, day_data):
    ws = set(day_data["workers"])
    def child(pri, sec):
        if not pri: return [r[:] for r in sec]
        cut = 1 if len(pri) == 1 else random.randint(1, len(pri)-1)
        c = [r[:] for r in pri[:cut]]
        used_workers = {worker_of[ip] for r in c for ip in r}
        for route in sec:
            nr = [ip for ip in route
                  if (worker_of[ip] not in used_workers) and (worker_of[ip] in ws)]
            if nr:
                c.append(nr)
                used_workers.update(worker_of[ip] for ip in nr)
        return c
    return child(sol_a, sol_b), child(sol_b, sol_a)


def mutate_day(day_solution, d, Qv, START, END, day_data=None, t_ij=None):
    if not day_solution: return day_solution
    sol = [r[:] for r in day_solution]
    n_w         = len(day_data["workers"]) if day_data else 10
    drv_set     = set(day_data["driver_workers"]) if day_data else None
    drv_pickups = day_data["driver_pickups"] if day_data else None
    pickup_opts = day_data["pickup_options"] if day_data else None

    op_pool = ["inter_swap", "inter_swap", "driver_swap", "lns", "lns", "lns"]
    if t_ij is not None: op_pool.append("route_split")
    if day_data is not None: op_pool.extend(["pickup_swap"] * V2_PICKUP_SWAP_WEIGHT)
    op = random.choice(op_pool)

    if op == "inter_swap" and len(sol) >= 2:
        r1, r2 = random.sample(range(len(sol)), 2)
        p1, p2 = sol[r1][1:], sol[r2][1:]
        if p1 and p2:
            sz = random.randint(1, min(len(p1), len(p2)))
            s1 = random.randint(0, len(p1)-sz); s2 = random.randint(0, len(p2)-sz)
            p1[s1:s1+sz], p2[s2:s2+sz] = p2[s2:s2+sz], p1[s1:s1+sz]
            sol[r1] = optimize_route_v2([sol[r1][0]] + p1, d, START, END,
                drv_workers_set=drv_set, drv_pickups=drv_pickups, pickup_options=pickup_opts)
            sol[r2] = optimize_route_v2([sol[r2][0]] + p2, d, START, END,
                drv_workers_set=drv_set, drv_pickups=drv_pickups, pickup_options=pickup_opts)

    elif op == "driver_swap" and day_data:
        active_dw = {worker_of[r[0]] for r in sol if r}
        unused_dw = [dw for dw in day_data["driver_workers"] if dw not in active_dw]
        if unused_dw and active_dw:
            ns = 2 if (random.random() < 0.3 and len(active_dw) >= 2 and len(unused_dw) >= 2) else 1
            old_dws = random.sample(list(active_dw), min(ns, len(active_dw)))
            new_dws = random.sample(unused_dw, min(ns, len(unused_dw)))
            for old_dw, new_dw in zip(old_dws, new_dws):
                for idx, r in enumerate(sol):
                    if worker_of[r[0]] == old_dw:
                        new_drv_ip = drv_pickups[new_dw][0]
                        rest = [ip for ip in r[1:] if ip != new_drv_ip]
                        sol[idx] = optimize_route_v2([new_drv_ip] + rest, d, START, END,
                            drv_workers_set=drv_set, drv_pickups=drv_pickups,
                            pickup_options=pickup_opts)
                        break

    elif op == "lns" and len(sol) >= 2:
        kl = 3 if (n_w > 15 and len(sol) >= 3) else 2
        if random.random() < 0.6:
            cs = sorted(range(len(sol)), key=lambda i: route_distance(sol[i], d, START, END), reverse=True)
            si = cs[:min(kl, len(cs))]
        else:
            si = random.sample(range(len(sol)), min(kl, len(sol)))
        passenger_workers = []
        sel_r = []
        for i in si:
            for ip in sol[i][1:]: passenger_workers.append(worker_of[ip])
            sel_r.append([sol[i][0]])
        if random.random() < 0.5 and pickup_opts is not None:
            upd = list(sel_r)
            for w in passenger_workers:
                K_w = pickup_opts.get(w, [])
                if not K_w: continue
                best, _ = cheapest_insertion_v2(w, upd, K_w, d, Qv, START, END)
                if best is not None:
                    ip, r_idx, pos = best; upd[r_idx].insert(pos, ip)
                else:
                    upd[min(range(len(upd)), key=lambda i: len(upd[i]))].append(K_w[0])
        else:
            dp = [r[0] for r in sel_r]; ug_workers = list(passenger_workers); upd = []
            for drv_ip in dp:
                g = [drv_ip]
                while len(g) < Qv and ug_workers:
                    best_w = None; best_ip = None; best_cost = float("inf")
                    for w in ug_workers:
                        for ip in pickup_opts.get(w, []):
                            cost = d.get((g[-1], ip), float("inf"))
                            if cost < best_cost: best_cost = cost; best_w = w; best_ip = ip
                    if best_w is None: break
                    g.append(best_ip); ug_workers.remove(best_w)
                upd.append(g)
            for w in list(ug_workers):
                K_w = pickup_opts.get(w, [])
                if not K_w: continue
                upd[min(range(len(upd)), key=lambda i: len(upd[i]))].append(K_w[0])
        upd = [optimize_route_v2(r, d, START, END, drv_workers_set=drv_set,
                                 drv_pickups=drv_pickups, pickup_options=pickup_opts)
               for r in upd]
        new = []; ss = set(si); ui = 0
        for i, route in enumerate(sol):
            if i in ss: new.append(upd[ui]); ui += 1
            else: new.append(route)
        sol = new

    elif op == "route_split" and day_data and t_ij is not None:
        if not sol: return sol
        active_dw = {worker_of[r[0]] for r in sol if r}
        unused_dw = [dw for dw in day_data["driver_workers"] if dw not in active_dw]
        if not unused_dw: return sol
        candidates = [(i, route_travel(sol[i], t_ij, START, END))
                      for i in range(len(sol)) if len(sol[i]) >= 3]
        if not candidates: return sol
        longest_idx, _ = max(candidates, key=lambda x: x[1])
        r = sol[longest_idx]; cut = max(1, len(r) // 2)
        first_half = r[:cut]; second_half_passengers = r[cut:]
        new_dw = random.choice(unused_dw); new_drv_ip = drv_pickups[new_dw][0]
        first_half = [ip for ip in first_half if worker_of[ip] != new_dw]
        second_half_passengers = [ip for ip in second_half_passengers if worker_of[ip] != new_dw]
        if (not first_half or
                worker_of[first_half[0]] not in drv_set or
                first_half[0] not in drv_pickups[worker_of[first_half[0]]] or
                not second_half_passengers):
            return sol
        second_half = [new_drv_ip] + second_half_passengers
        sol[longest_idx] = optimize_route_v2(first_half, d, START, END,
            drv_workers_set=drv_set, drv_pickups=drv_pickups, pickup_options=pickup_opts)
        sol.append(optimize_route_v2(second_half, d, START, END,
            drv_workers_set=drv_set, drv_pickups=drv_pickups, pickup_options=pickup_opts))

    elif op == "pickup_swap" and day_data:
        candidates = []
        for r_idx, route in enumerate(sol):
            for pos, ip in enumerate(route):
                w = worker_of[ip]
                alts = ([a for a in drv_pickups.get(w, []) if a != ip] if pos == 0
                        else [a for a in pickup_opts.get(w, []) if a != ip])
                if alts: candidates.append((r_idx, pos, alts))
        if candidates:
            r_idx, pos, alts = random.choice(candidates)
            new_route = sol[r_idx][:]; new_route[pos] = random.choice(alts)
            sol[r_idx] = optimize_route_v2(new_route, d, START, END,
                drv_workers_set=drv_set, drv_pickups=drv_pickups, pickup_options=pickup_opts)

    return sol


def nsga2_mutate(ind, T, add, d, t_ij, Qv, S, E):
    c = {t: [r[:] for r in v] for t, v in ind.items()}
    for t in random.sample(T, random.randint(1, min(3, len(T)))):
        dd = add[t]
        if dd["workers"] and dd["driver_workers"]:
            c[t] = repair_day_fast(
                mutate_day(c[t], d, Qv, S, E, day_data=dd, t_ij=t_ij),
                dd, d, Qv, S, E)
    return c


# =========================================================
# Weekly assembly
# =========================================================
def _extract_driver_sets(daily_rows):
    return [(frozenset(driver_worker_of_route(r) for r in s["sol"] if r), s)
            for s in daily_rows]

def _sd_overlap_cost(drv_set_a, drv_set_b):
    return len(drv_set_a & drv_set_b)


def make_individual(daily_pool, T, strategy="random", all_day_data=None,
                    t_ij=None, START=None, END=None, d=None, Qv=None):
    ind = {}
    if strategy == "sd_rotate":
        prev_drv_set = frozenset(); pair_counts = Counter(); prev_active_drv = set()
        for t in T:
            rows = daily_pool.get(t, [])
            if not rows: ind[t] = []; continue
            drv_sets = _extract_driver_sets(rows)
            best_row = None; best_key = None; best_next = None
            for drv_set, row in drv_sets:
                overlap = _sd_overlap_cost(prev_drv_set, drv_set)
                new_driver_bonus = len(drv_set - prev_active_drv)
                cand_sd, nxt = transition_sd_counts(pair_counts, prev_drv_set, drv_set)
                cand_key = (cand_sd, overlap, -new_driver_bonus, row["dist"])
                if best_key is None or cand_key < best_key:
                    best_key = cand_key; best_row = row; best_next = nxt
            ind[t] = clone_day_solution(best_row["sol"])
            prev_drv_set = frozenset(driver_worker_of_route(r) for r in ind[t] if r)
            prev_active_drv = (set(all_day_data[t]["driver_workers"]) if all_day_data else set())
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
                if not row["sol"]: return float("inf")
                return max(route_travel(r, t_ij, START, END) for r in row["sol"])
            ind[t] = clone_day_solution(min(rows, key=worst_route_travel)["sol"])

    elif strategy == "pickup_diverse":
        for t in T:
            rows = daily_pool.get(t, [])
            ind[t] = clone_day_solution(random.choice(rows)["sol"]) if rows else []
        flip_days = random.sample(T, k=random.randint(1, min(2, len(T))))
        for t in flip_days:
            if not ind[t]: continue
            dd = all_day_data[t] if all_day_data else None
            if dd is None: continue
            for _ in range(random.randint(1, 2)):
                flat_positions = []
                for r_idx, route in enumerate(ind[t]):
                    for pos, ip in enumerate(route):
                        w = worker_of[ip]
                        alts = ([a for a in dd["driver_pickups"].get(w, []) if a != ip] if pos == 0
                                else [a for a in dd["pickup_options"].get(w, []) if a != ip])
                        if alts: flat_positions.append((r_idx, pos, alts))
                if not flat_positions: break
                r_idx, pos, alts = random.choice(flat_positions)
                ind[t][r_idx][pos] = random.choice(alts)

    else:
        for t in T:
            rows = daily_pool.get(t, [])
            ind[t] = clone_day_solution(random.choice(rows)["sol"]) if rows else []

    return ind


# =========================================================
# [PLUS] V2 guclendirme bilesenleri (ablasyon icin her biri bayrakla kapatilabilir)
#   Rota = [surucu_dugumu, yolcu_dugumu, ...]; surucu her zaman ev dugumu.
#   Surucu kumeleri CALISAN duzeyindedir (worker_of[route[0]]).
# =========================================================
USE_ARCHIVE         = True   # C1: dis arsiv
USE_DRIVERSET_MUT   = True   # C2: surucu kumesi mutasyonu + sabit-surucu rota kurucu
USE_FINAL_POLISH    = True   # C3: arsivin surucu kumeleri sabitken gunluk birlestirme
USE_PLS             = True   # C4: surucu kumeleri uzerinde Pareto yerel arama
USE_X00_CLIMB       = True   # C5: darbogaz gunleri birlikte iyilestirerek X00 tirmanmasi
USE_COMPOUND_MOVES  = True   # C5 icinde iki gunluk bilesik hamle
DRIVERSET_MUT_PROB  = 0.50
FIXED_ROUTE_TRIES   = 8
FIXED_LS_MAX_ITER   = 60
FIXED_LNS_ITER      = 80
EXACT_DAY_MAX_PASSENGERS = 8   # bu sayiya kadar yolculu gunlerde tam sayim (kesin gunluk cephe)
EXACT_DAY_DP_LIMIT  = 60000   # tam sayim icin surucu_sayisi * 3^yolcu ust siniri
EXACT_DAY_MAX_WORKERS = 12    # tam sayim yalnizca bu kadar calisanli gunlerde
LARGE_DAY_PASSENGERS = 8      # daha fazla yolculu gunlerde artimli degisiklik (V2'de kurucu pahali)
LARGE_TRIES, LARGE_LNS, LARGE_LS = 3, 25, 25
PLS_MAX_NEIGHBORS   = 30000
X00_CLIMB_STEPS     = 40
POLISH_MAX_BUILDS   = 600
NEIGH_SAMPLE        = 40

_DRVSET_CACHE = {}
_GROUP_CACHE = {}            # (surucu dugumu, yolcu calisan kumesi) -> (en iyi dugum dizisi, mesafe)
_ROUTEOPT_FRONT = {}         # (surucu dugumu, yolcu kumesi) -> [(mesafe, x0, dizi)] (tam sayim)
_BUILD_COUNT = [0]
_RXF_CACHE = {}


def reset_plus_caches():
    _DRVSET_CACHE.clear(); _GROUP_CACHE.clear(); _ROUTEOPT_FRONT.clear(); _RXF_CACHE.clear()
    _BUILD_COUNT[0] = 0


def _home_node(dd, w):
    return dd["driver_pickups"][w][0]


def day_x0(day_sol, t_ij, START, END):
    vals = [route_x_first(r, t_ij, START, END) for r in day_sol if r]
    return min(vals) if vals else T_MAX


def _seq_cost(seq, d, START, END):
    c = d[(START, seq[0])]
    for i in range(len(seq) - 1):
        c += d[(seq[i], seq[i + 1])]
    return c + d[(seq[-1], END)]


def _group_route(drv_node, pas, dd, d, START, END):
    """Surucu sabit; yolcularin sira VE alim dugumu secimi, en kisa mesafe.
    <=4 yolcuda tam tarama; fazlasinda en yakin komsu."""
    key = (drv_node, frozenset(pas))
    hit = _GROUP_CACHE.get(key)
    if hit is not None:
        return list(hit[0]), hit[1]
    opts = dd["pickup_options"]
    best, bc = None, float("inf")
    if len(pas) <= 4:
        for perm in permutations(sorted(pas)):
            for nodes in product(*[opts[w] for w in perm]):
                seq = (drv_node,) + nodes
                c = _seq_cost(seq, d, START, END)
                if c < bc:
                    bc, best = c, seq
    else:
        seq = [drv_node]; left = set(pas)
        while left:
            cur = seq[-1]
            w, ip = min(((w, ip) for w in left for ip in opts[w]), key=lambda x: d[(cur, x[1])])
            seq.append(ip); left.discard(w)
        best = tuple(seq); bc = _seq_cost(best, d, START, END)
    if len(_GROUP_CACHE) > 400000:
        _GROUP_CACHE.clear()
    _GROUP_CACHE[key] = (best, bc)
    return list(best), bc


def _routes_from_groups(groups, dd, d, START, END):
    return [_group_route(_home_node(dd, v), g, dd, d, START, END)[0] for v, g in groups.items()]


def _groups_cost(groups, dd, d, START, END):
    return {v: _group_route(_home_node(dd, v), g, dd, d, START, END)[1] for v, g in groups.items()}


def _insert_worker(groups, w, dd, d, Qv, START, END):
    best = None
    for v, g in groups.items():
        if len(g) >= Qv - 1:
            continue
        c0 = _group_route(_home_node(dd, v), g, dd, d, START, END)[1]
        c1 = _group_route(_home_node(dd, v), g | {w}, dd, d, START, END)[1]
        if best is None or c1 - c0 < best[0]:
            best = (c1 - c0, v)
    if best is None:
        return False
    groups[best[1]] = groups[best[1]] | {w}
    return True


def _local_search_groups(groups, dd, d, Qv, START, END, makespan_first, max_iter=None):
    groups = dict(groups)
    costs = _groups_cost(groups, dd, d, START, END)

    def score(cs):
        vals = list(cs.values())
        return (max(vals), sum(vals)) if makespan_first else (sum(vals), max(vals))
    cur = score(costs)
    hn = lambda v: _home_node(dd, v)
    for _ in range(max_iter or FIXED_LS_MAX_ITER):
        improved = False
        vs = list(groups)
        for a in vs:
            for p in list(groups[a]):
                for b in vs:
                    if a == b:
                        continue
                    if len(groups[b]) < Qv - 1:
                        ga, gb = groups[a] - {p}, groups[b] | {p}
                        nc = dict(costs)
                        nc[a] = _group_route(hn(a), ga, dd, d, START, END)[1]
                        nc[b] = _group_route(hn(b), gb, dd, d, START, END)[1]
                        if score(nc) < cur:
                            groups[a], groups[b], costs, cur = ga, gb, nc, score(nc)
                            improved = True
                            break
                    for q in list(groups[b]):
                        ga, gb = (groups[a] - {p}) | {q}, (groups[b] - {q}) | {p}
                        nc = dict(costs)
                        nc[a] = _group_route(hn(a), ga, dd, d, START, END)[1]
                        nc[b] = _group_route(hn(b), gb, dd, d, START, END)[1]
                        if score(nc) < cur:
                            groups[a], groups[b], costs, cur = ga, gb, nc, score(nc)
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
    return groups


def _lns_groups(groups, dd, d, Qv, START, END, makespan_first, iters):
    def sc(gs):
        vals = list(_groups_cost(gs, dd, d, START, END).values())
        return (max(vals), sum(vals)) if makespan_first else (sum(vals), max(vals))
    best = dict(groups); best_s = sc(best)
    for _ in range(iters):
        pas = [p for g in best.values() for p in g]
        if len(pas) < 2:
            break
        rem = set(random.sample(pas, min(len(pas), random.choice((2, 3)))))
        cand = {v: g - rem for v, g in best.items()}
        order = list(rem); random.shuffle(order)
        if not all(_insert_worker(cand, w, dd, d, Qv, START, END) for w in order):
            continue
        cs = sc(cand)
        if cs < best_s:
            best, best_s = cand, cs
    return best


def _route_front_exact(drv_node, pas, dd, d, t_ij, START, END):
    """(mesafe, x0) cephesi: tum siralar ve dugum secimleri (yurume dahil x0)."""
    key = (drv_node, pas)
    if key in _ROUTEOPT_FRONT:
        return _ROUTEOPT_FRONT[key]
    opts = dd["pickup_options"]
    front = []
    for perm in permutations(sorted(pas)):
        for nodes in product(*[opts[w] for w in perm]):
            seq = (drv_node,) + nodes
            if route_travel(list(seq), t_ij, START, END) > T_MAX + 1e-9:
                continue
            dist = _seq_cost(seq, d, START, END)
            x0 = route_x_first(list(seq), t_ij, START, END)
            if any(f[0] <= dist + 1e-9 and f[1] >= x0 - 1e-9 for f in front):
                continue
            front = [f for f in front if not (dist <= f[0] + 1e-9 and x0 >= f[1] - 1e-9)]
            front.append((dist, x0, seq))
    _ROUTEOPT_FRONT[key] = front
    return front


def _enumerate_day_exact(dd, drivers, d, t_ij, Qv, START, END):
    """Alt kume DP: yolcularin suruculere bolunmesi (kesin gunluk cephe)."""
    P = sorted(w for w in dd["workers"] if w not in drivers)
    p = len(P); full = (1 << p) - 1
    F = {0: [(0.0, T_MAX, ())]}
    for v in sorted(drivers):
        hn = _home_node(dd, v)
        G = {}
        for mask, labs in F.items():
            rest = full & ~mask
            sub = rest
            while True:
                if bin(sub).count("1") <= Qv - 1:
                    S_ = frozenset(P[i] for i in range(p) if sub >> i & 1)
                    ro = _route_front_exact(hn, S_, dd, d, t_ij, START, END)
                    if ro:
                        tgt = G.setdefault(mask | sub, [])
                        for (ld, lx, lr) in labs:
                            for (od, ox, oseq) in ro:
                                nd_, nx = ld + od, min(lx, ox)
                                if any(f[0] <= nd_ + 1e-9 and f[1] >= nx - 1e-9 for f in tgt):
                                    continue
                                tgt[:] = [f for f in tgt if not (nd_ <= f[0] + 1e-9 and nx >= f[1] - 1e-9)]
                                tgt.append((nd_, nx, lr + (oseq,)))
                if sub == 0:
                    break
                sub = (sub - 1) & rest
        F = G
    return [(round(a, 6), round(b, 6), [list(s) for s in r]) for a, b, r in F.get(full, [])]


def build_routes_fixed(dd, drivers, d, t_ij, Qv, START, END):
    """Verilen surucu (calisan) kumesiyle gunluk (mesafe, x0) baskin olmayan cozumler."""
    key = (tuple(sorted(dd["workers"])), frozenset(drivers))
    if key in _DRVSET_CACHE:
        return _DRVSET_CACHE[key]
    _BUILD_COUNT[0] += 1
    drivers = sorted(drivers)
    passengers = [w for w in dd["workers"] if w not in set(drivers)]
    if not drivers or len(passengers) > (Qv - 1) * len(drivers):
        _DRVSET_CACHE[key] = []
        return []
    if (len(dd["workers"]) <= EXACT_DAY_MAX_WORKERS
            and len(passengers) <= EXACT_DAY_MAX_PASSENGERS
            and len(drivers) * 3 ** len(passengers) <= EXACT_DAY_DP_LIMIT):
        nd = _enumerate_day_exact(dd, set(drivers), d, t_ij, Qv, START, END)
        nd.sort(key=lambda c: (c[0], -c[1]))
        _DRVSET_CACHE[key] = nd
        return nd
    large = len(passengers) > LARGE_DAY_PASSENGERS
    tries = LARGE_TRIES if large else FIXED_ROUTE_TRIES
    lns_it = LARGE_LNS if large else FIXED_LNS_ITER
    ls_it = LARGE_LS if large else FIXED_LS_MAX_ITER
    cands = []
    for k in range(tries):
        groups = {v: frozenset() for v in drivers}
        order = passengers[:]
        if k == 0:
            order.sort(key=lambda w: -min(d[(_home_node(dd, v), ip)] for v in drivers
                                          for ip in dd["pickup_options"][w]))
        else:
            random.shuffle(order)
        if not all(_insert_worker(groups, w, dd, d, Qv, START, END) for w in order):
            continue
        ms = (k % 2 == 1)
        groups = _local_search_groups(groups, dd, d, Qv, START, END, ms, ls_it)
        groups = _lns_groups(groups, dd, d, Qv, START, END, ms, lns_it)
        groups = _local_search_groups(groups, dd, d, Qv, START, END, ms, ls_it)
        sol = _routes_from_groups(groups, dd, d, START, END)
        if any(route_travel(r, t_ij, START, END) > T_MAX + 1e-9 for r in sol):
            continue
        cands.append((round(day_distance(sol, d, START, END), 6),
                      round(day_x0(sol, t_ij, START, END), 6), sol))
    uniq = {}
    for c in cands:
        uniq.setdefault((c[0], c[1]), c)
    cands = list(uniq.values())
    nd = [c for c in cands
          if not any(o[0] <= c[0] and o[1] >= c[1] and (o[0] < c[0] or o[1] > c[1]) for o in cands)]
    nd.sort(key=lambda c: (c[0], -c[1]))
    _DRVSET_CACHE[key] = nd
    return nd


def _day_groups(day_sol):
    return {worker_of[r[0]]: frozenset(worker_of[ip] for ip in r[1:]) for r in day_sol if r}


def _incremental_driver_change(day_sol, cur, new, dd, d, Qv, START, END):
    groups = _day_groups(day_sol)
    loose = []
    for v in cur - new:
        loose += [v] + list(groups.pop(v, frozenset()))
    for u in new - cur:
        for v in list(groups):
            if u in groups[v]:
                groups[v] = groups[v] - {u}
        if u in loose:
            loose.remove(u)
        moved = frozenset()
        if groups:
            costs = _groups_cost(groups, dd, d, START, END)
            lon = max(costs, key=costs.get)
            g = sorted(groups[lon]); half = g[len(g) // 2:]
            groups[lon] = groups[lon] - set(half); moved = frozenset(half)
        groups[u] = moved
    random.shuffle(loose)
    for w in loose:
        if not _insert_worker(groups, w, dd, d, Qv, START, END):
            return None
    groups = _local_search_groups(groups, dd, d, Qv, START, END, False, 3)
    return _routes_from_groups(groups, dd, d, START, END)


def _day_options(dd, ns, base_sol, d, t_ij, Qv, S, E):
    n_pas = len(dd["workers"]) - len(ns)
    if (n_pas <= LARGE_DAY_PASSENGERS and len(dd["workers"]) <= EXACT_DAY_MAX_WORKERS) or not base_sol:
        return build_routes_fixed(dd, ns, d, t_ij, Qv, S, E)
    if n_pas > (Qv - 1) * len(ns):
        return []
    _BUILD_COUNT[0] += 1
    cur = frozenset(worker_of[r[0]] for r in base_sol if r)
    inc = _incremental_driver_change(base_sol, cur, set(ns), dd, d, Qv, S, E)
    if inc is None or any(route_travel(r, t_ij, S, E) > T_MAX + 1e-9 for r in inc):
        return []
    return [(day_distance(inc, d, S, E), day_x0(inc, t_ij, S, E), inc)]


def _day_driver_sets(sol, T):
    return {t: frozenset(worker_of[r[0]] for r in sol.get(t, []) if r) for t in T}


def _sd_from_sets(D, T):
    cnt = Counter()
    for a, b in zip(T[:-1], T[1:]):
        for v in D[a] & D[b]:
            cnt[v] += 1
    return max(cnt.values()) if cnt else 0


def _neighbor_sets(cur, owners, k_min, must_drop=None):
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


def mutate_driverset(ind, T, add, d, t_ij, Qv, S, E):
    c = {t: [r[:] for r in v] for t, v in ind.items()}
    D = _day_driver_sets(c, T)
    days = [t for t in T if add[t]["workers"] and add[t]["driver_workers"]]
    if not days:
        return c
    conflict = []
    for i, t in enumerate(T):
        nb = set()
        if i > 0: nb |= D[T[i - 1]]
        if i < len(T) - 1: nb |= D[T[i + 1]]
        if t in days and D[t] & nb:
            conflict.append(t)
    t = random.choice(conflict) if conflict and random.random() < 0.7 else random.choice(days)
    i = T.index(t)
    nb = set()
    if i > 0: nb |= D[T[i - 1]]
    if i < len(T) - 1: nb |= D[T[i + 1]]
    dd = add[t]
    cur = set(D[t]); free = [u for u in dd["driver_workers"] if u not in cur]
    free_pref = [u for u in free if u not in nb] or free
    r = random.random(); new = None
    if r < 0.6 and cur and free:
        out_pref = [v for v in cur if v in nb] or list(cur)
        new = (cur - {random.choice(out_pref)}) | {random.choice(free_pref)}
    elif r < 0.8 and free:
        new = cur | {random.choice(free_pref)}
    elif len(cur) > max(1, dd["k_min"]):
        out_pref = [v for v in cur if v in nb] or list(cur)
        new = cur - {random.choice(out_pref)}
    if not new:
        return c
    if len(dd["workers"]) - len(new) > LARGE_DAY_PASSENGERS or len(dd["workers"]) > EXACT_DAY_MAX_WORKERS:
        inc = _incremental_driver_change(c[t], frozenset(cur), set(new), dd, d, Qv, S, E)
        if inc is not None and not any(route_travel(r, t_ij, S, E) > T_MAX + 1e-9 for r in inc):
            c[t] = inc
        return c
    rows = build_routes_fixed(dd, new, d, t_ij, Qv, S, E)
    if rows:
        c[t] = [rr[:] for rr in random.choice(rows)[2]]
    return c


class ParetoArchive:
    def __init__(self):
        self.items = {}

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
        return [{"total_dist": v[0], "sd": v[1], "x00": v[2], "cv": 0, "ind": v[3]}
                for v in self.items.values()]


def polish_archive(archive, T, add, d, t_ij, Qv, S, E):
    for dist0, sd0, x0_0, sol in list(archive.items.values()):
        D = _day_driver_sets(sol, T)
        partial = [(0.0, T_MAX, {})]
        for t in T:
            dd = add[t]
            opts = [(day_distance(sol[t], d, S, E), day_x0(sol[t], t_ij, S, E), sol[t])]
            if dd["workers"] and D[t] and len(dd["workers"]) <= EXACT_DAY_MAX_WORKERS:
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


def pareto_local_search(archive, T, add, d, t_ij, Qv, S, E):
    explored = set(); budget = PLS_MAX_NEIGHBORS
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
                neigh = _neighbor_sets(D[t], set(dd["driver_workers"]), dd["k_min"])[1:]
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


def x00_climb(archive, T, add, d, t_ij, Qv, S, E):
    days = [t for t in T if add[t]["workers"] and add[t]["driver_workers"]]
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
                    dd = add[t]; best = None
                    i = T.index(t)
                    adj = [T[j] for j in (i - 1, i + 1) if 0 <= j < len(T) and T[j] in days]
                    for ns in _neighbor_sets(D[t], set(dd["driver_workers"]), dd["k_min"]):
                        ns = frozenset(ns)
                        opts = [o for o in _day_options(dd, ns, sol[t], d, t_ij, Qv, S, E) if o[1] > X + 1e-6]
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
                        for u in adj:
                            if not (D[u] & ns):
                                continue
                            if _BUILD_COUNT[0] > budget_end:
                                break
                            du = add[u]
                            for nu in _neighbor_sets(D[u], set(du["driver_workers"]), du["k_min"], must_drop=ns):
                                nu = frozenset(nu)
                                D3 = dict(D2); D3[u] = nu
                                if _sd_from_sets(D3, T) > sd_cap:
                                    continue
                                ou = [o for o in _day_options(du, nu, sol[u], d, t_ij, Qv, S, E) if o[1] > X + 1e-6]
                                if not ou:
                                    continue
                                b2 = min(ou, key=lambda o: o[0])
                                extra = b2[0] - day_distance(sol[u], d, S, E)
                                if best is None or od + extra < best[0]:
                                    best = (od + extra, os_, ns, (u, b2[2], nu))
                    if best is None:
                        ok = False
                        break
                    sol[t] = [r[:] for r in best[1]]; D[t] = best[2]
                    if best[3] is not None:
                        u, su, nu = best[3]
                        sol[u] = [r[:] for r in su]; D[u] = nu
                if not ok:
                    break
                tot = sum(day_distance(sol[t], d, S, E) for t in T)
                archive.add(tot, _sd_from_sets(D, T), min(day_x0(sol[t], t_ij, S, E) for t in T),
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
    n = len(vals); dominated = [False] * n
    for i in range(n):
        if dominated[i]: continue
        di, si, xi = vals[i]
        for j in range(n):
            if i == j or dominated[j]: continue
            dj, sj, xj = vals[j]
            if (dj <= di and sj <= si and xj >= xi and (dj < di or sj < si or xj > xi)):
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
            seen[key] = {"total_dist": dist, "sd": sd, "x00": x00, "cv": ind.cv, "ind": ind}
    rows = list(seen.values()); kept = []
    for i, pi in enumerate(rows):
        di = round(pi["total_dist"], PARETO_DIST_ROUND)
        si = int(pi["sd"]); xi = round(pi["x00"], PARETO_X00_ROUND)
        dominated = False
        for j, pj in enumerate(rows):
            if i == j: continue
            dj = round(pj["total_dist"], PARETO_DIST_ROUND)
            sj = int(pj["sd"]); xj = round(pj["x00"], PARETO_X00_ROUND)
            if (dj <= di and sj <= si and xj >= xi and (dj < di or sj < si or xj > xi)):
                dominated = True; break
        if not dominated: kept.append(pi)
    return kept


# =========================================================
# Hypervolume
# =========================================================
try:
    from pymoo.indicators.hv import HV as _PymooHV
    _PYMOO_AVAILABLE = True
except ImportError:
    _PYMOO_AVAILABLE = False


def _mc_hv(valid, ref, x_max_obj, n_samples=5000):
    if not valid: return 0.0
    d_min = min(p[0] for p in valid); s_min = min(p[1] for p in valid)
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
    valid = [(p["total_dist"], p["sd"], p["x00"]) for p in pts
             if p["total_dist"] <= ref[0] and p["sd"] <= ref[1] and p["x00"] >= ref[2]]
    if not valid: return 0.0
    if _PYMOO_AVAILABLE:
        F = np.array([[d_, s_, -x_] for (d_, s_, x_) in valid])
        ref_pt = np.array([ref[0], ref[1], -ref[2]])
        try: return float(_PymooHV(ref_point=ref_pt)(F))
        except Exception: pass
    return _mc_hv(valid, ref, x_max_obj=True, n_samples=n_samples)


def hypervolume_min_3d(pts, ref=(1.1, 1.1, 1.1)):
    valid = [(p["total_dist"], p["sd"], p["x00"]) for p in pts
             if p["total_dist"] <= ref[0] and p["sd"] <= ref[1] and p["x00"] <= ref[2]]
    if not valid: return 0.0
    if _PYMOO_AVAILABLE:
        try: return float(_PymooHV(ref_point=np.array(ref))(np.array(valid)))
        except Exception: pass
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
        if bs < self.bS: self.bS = bs; imp = True; self.nSD = 0
        else: self.nSD += 1
        if bx > self.bX + 0.01: self.bX = bx; imp = True; self.nX = 0
        else: self.nX += 1
        if imp: self.nO = 0
        else: self.nO += 1

    def stop(self, gen, structural_pf1=False):
        if time.perf_counter() - self.t0 >= STOP_RUNTIME_CAP_S: return True
        if (structural_pf1 and gen >= STOP_STRUCT_PF1_GEN and self.bPF <= 1 and
                self.nO >= STOP_STRUCT_PF1_NO_IMP): return True
        if gen < STOP_MIN_GEN: return False
        if self.bPF <= 1 and gen < 150: return False
        main_stop = self.nO >= STOP_NO_IMP_BEST_OBJ and self.nHV >= STOP_NO_IMP_HV
        sd_stop   = self.nSD >= STOP_NO_IMP_SD * 2 and self.nHV >= 30
        x00_stop  = self.nX  >= STOP_NO_IMP_X00 * 2 and self.nHV >= 30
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
                            t_ij=t_ij, START=S, END=E, d=d, Qv=Qv))
    def _make_sd_aware():
        return make_deap_individual(_make_sd_aware_individual(add, d, Qv, S, E, T))

    toolbox.register("individual_sd_rotate",      _make_ind, strategy="sd_rotate")
    toolbox.register("individual_sd_aware",       _make_sd_aware)
    toolbox.register("individual_x00_max",        _make_ind, strategy="x00_max")
    toolbox.register("individual_best_dist",      _make_ind, strategy="best_dist")
    toolbox.register("individual_high_k",         _make_ind, strategy="high_k")
    toolbox.register("individual_pickup_diverse", _make_ind, strategy="pickup_diverse")
    toolbox.register("individual_random",         _make_ind, strategy="random")
    toolbox._random_factories = (
        toolbox.individual_sd_rotate, toolbox.individual_x00_max,
        toolbox.individual_best_dist, toolbox.individual_high_k,
        toolbox.individual_pickup_diverse, toolbox.individual_random,
    )
    toolbox.register("evaluate", evaluate_individual,
                     all_day_data=add, d=d, t_ij=t_ij, START=S, END=E, Qv=Qv,
                     sig_keys=tuple(T))
    toolbox.register("mate",   cx_operator,  T=T, add=add, d=d, Qv=Qv, S=S, E=E)
    toolbox.register("mutate", mut_operator, T=T, add=add, d=d, t_ij=t_ij, Qv=Qv, S=S, E=E)
    toolbox.register("select", sel_constraint_generic)
    return toolbox


def random_individual_from_toolbox(toolbox):
    return random.choice(toolbox._random_factories)()


def diversify_population(pop, toolbox, T, attempts=10, keep_signatures=None, max_copies=1):
    pop_keys = [get_signature(ind, T) for ind in pop]
    counts = Counter(keep_signatures or []); seen_in_batch = Counter()
    needs_work = False
    for key in pop_keys:
        seen_in_batch[key] += 1
        if counts[key] + seen_in_batch[key] > max_copies: needs_work = True; break
    if not needs_work: return pop
    diversified = []
    for ind, key in zip(pop, pop_keys):
        if counts[key] < max_copies:
            diversified.append(ind); counts[key] += 1; continue
        repl = None
        for _ in range(attempts):
            cand = random_individual_from_toolbox(toolbox)
            if random.random() < 0.70: toolbox.mutate(cand)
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
        if rows: worst_dist += max(s["dist"] for s in rows)
    if worst_dist <= 0: worst_dist = 1.0
    return (worst_dist * 1.05, float(max(1, len(T))), 0.0)


# =========================================================
# Solver
# =========================================================
def solve_case(case_id, verbose=True, seed=None):
    t0 = time.perf_counter()
    c0 = time.process_time()
    if seed is not None:
        random.seed(seed); np.random.seed(seed % (2**32 - 1))
    reset_case_caches()
    reset_plus_caches()
    I, T, A_v2, Sit, d, t_ij, Qv, S, E, n_emp, n_v2 = load_data(case_id)
    add = {t: get_day_data(t, I, A_v2, Sit, Qv) for t in T}

    if verbose:
        print(f"\n{'='*50}\nTEST {case_id} (V2: n_emp={n_emp}, n_v2={n_v2})\n{'='*50}")

    global _T_PAIRS
    _T_PAIRS = [(T[i], T[i+1]) for i in range(len(T)-1)]

    pat_map = {}; pat_days = {}
    for t in T:
        dd = add[t]
        if not dd["workers"] or not dd["driver_workers"]:
            pat_map[t] = None; continue
        pat = (tuple(sorted(dd["workers"])), tuple(sorted(dd["driver_workers"])))
        pat_map[t] = pat; pat_days.setdefault(pat, []).append(t)
    n_unique_patterns = len(pat_days)

    structural_pf1 = all(
        (not dd["workers"]) or (
            dd["k_min"] == dd["k_max"] and len(dd["driver_workers"]) <= dd["k_min"]
        )
        for dd in add.values()
    )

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

    if verbose: print(f"[NSGA-II V2 3OBJ] pop={NSGA2_POP} maxgen={NSGA2_GEN}")

    N = NSGA2_POP
    n_sd_rotate      = int(N * INIT_RATIOS["sd_rotate"])
    n_sd_aware       = 0 if n_unique_patterns == 1 else int(N * INIT_RATIOS["sd_aware"])
    n_x00_max        = int(N * INIT_RATIOS["x00_max"])
    n_best_dist      = int(N * INIT_RATIOS["best_dist"])
    n_high_k         = int(N * INIT_RATIOS["high_k"])
    n_pickup_diverse = int(N * INIT_RATIOS["pickup_diverse"])

    pop = (
        [toolbox.individual_sd_rotate()      for _ in range(n_sd_rotate)] +
        [toolbox.individual_sd_aware()       for _ in range(n_sd_aware)]  +
        [toolbox.individual_x00_max()        for _ in range(n_x00_max)]   +
        [toolbox.individual_best_dist()      for _ in range(n_best_dist)] +
        [toolbox.individual_high_k()         for _ in range(n_high_k)]    +
        [toolbox.individual_pickup_diverse() for _ in range(n_pickup_diverse)]
    )
    while len(pop) < N: pop.append(toolbox.individual_random())
    pop = diversify_population(pop, toolbox, T, attempts=12, max_copies=2)
    init_unique = len({get_signature(ind, T) for ind in pop})

    for ind in pop: ind.fitness.values = toolbox.evaluate(ind)
    archive = ParetoArchive()
    if USE_ARCHIVE:
        archive.add_population(pop)

    if verbose:
        sd_counts = Counter(int(ind.fitness.values[1]) for ind in pop)
        x00_vals  = [ind.fitness.values[2] for ind in pop]
        print(f"  Baslangic SD: {dict(sorted(sd_counts.items()))}")
        print(f"  Baslangic X00: min={min(x00_vals):.1f} max={max(x00_vals):.1f} "
              f"med={sorted(x00_vals)[len(x00_vals)//2]:.1f}")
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
                if len(offspring) >= N: break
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

            if stp.stop(gen, structural_pf1=structural_pf1):
                fgen = gen; break
    else:
        fgen = NSGA2_GEN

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
        pts_str = "  ".join(
            f"(d={p['total_dist']:.1f},SD={p['sd']},X00={p['x00']:.1f})"
            for p in sorted(upf, key=lambda x: (x["sd"], x["total_dist"])))
        print(f"  => PF={len(upf)}  [{pts_str}]  {rt:.1f}s g={fgen}")

    return {"case_id": case_id, "runtime": rt, "cpu_time": cpu, "final_gen": fgen,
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
        key = (round(float(p["total_dist"]), 6), int(p["sd"]), round(float(p["x00"]), 6))
        if key in seen: continue
        seen.add(key)
        uniq.append({"total_dist": float(p["total_dist"]), "sd": int(p["sd"]), "x00": float(p["x00"])})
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
        if not dominated: nd.append(pi)
    return sorted(nd, key=lambda x: (x["total_dist"], x["sd"], -x["x00"]))

def normalize_points_3d(points, bounds):
    dr = bounds["dmax"] - bounds["dmin"]
    sr = bounds["smax"] - bounds["smin"]
    xr = bounds["xmax"] - bounds["xmin"]
    out = []
    for p in points:
        out.append({
            "total_dist": 0.0 if dr <= 1e-12 else (float(p["total_dist"]) - bounds["dmin"]) / dr,
            "sd":         0.0 if sr <= 1e-12 else (float(p["sd"]) - bounds["smin"]) / sr,
            "x00":        0.0 if xr <= 1e-12 else (bounds["xmax"] - float(p["x00"])) / xr,
        })
    return out

def metric_bounds_3d(points):
    if not points:
        return {"dmin": 0.0, "dmax": 1.0, "smin": 0.0, "smax": 1.0, "xmin": 0.0, "xmax": 1.0}
    ds = [float(p["total_dist"]) for p in points]
    ss = [float(p["sd"]) for p in points]
    xs = [float(p["x00"]) for p in points]
    return {"dmin": min(ds), "dmax": max(ds), "smin": min(ss),
            "smax": max(ss), "xmin": min(xs), "xmax": max(xs)}

def spacing_metric_3d(points):
    if len(points) <= 1: return 0.0
    dists = []
    for i, pi in enumerate(points):
        best = float("inf")
        for j, pj in enumerate(points):
            if i == j: continue
            cur = (abs(pi["total_dist"] - pj["total_dist"]) +
                   abs(pi["sd"] - pj["sd"]) + abs(pi["x00"] - pj["x00"]))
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
                     (max(svals)-min(svals))**2 + (max(xvals)-min(xvals))**2)


# =========================================================
# Output writers
# =========================================================
def summarize_run_rows(run_rows):
    metrics = []
    for cid in sorted({row["Test"] for row in run_rows}):
        case_rows = [row for row in run_rows if row["Test"] == cid]
        all_pts = [{"total_dist": float(pt["total_dist"]), "sd": int(pt["sd"]),
                    "x00": float(pt["x00"])}
                   for row in case_rows for pt in row["pareto_points"]]
        bounds = metric_bounds_3d(all_pts) if all_pts else None
        for row in case_rows:
            pts = nondominated_points(row["pareto_points"])
            if len(pts) < 2 or bounds is None:
                metrics.append({
                    "Test": row["Test"], "Run": row["Run"],
                    "ParetoSize": row["ParetoSize"], "Runtime_s": row["Runtime_s"], "CPU_s": row.get("CPU_s", row["Runtime_s"]),
                    "FinalGen": row["FinalGen"],
                    "HV": 0.0, "Spacing": 0.0, "MaxSpread": 0.0,
                }); continue
            norm_pts = normalize_points_3d(pts, bounds)
            hv_val   = hypervolume_min_3d(norm_pts, (1.1, 1.1, 1.1))
            metrics.append({
                "Test": row["Test"], "Run": row["Run"],
                "ParetoSize": row["ParetoSize"], "Runtime_s": row["Runtime_s"], "CPU_s": row.get("CPU_s", row["Runtime_s"]),
                "FinalGen": row["FinalGen"],
                "HV": hv_val,
                "Spacing":   spacing_metric_3d(norm_pts) if len(norm_pts) >= 2 else 0.0,
                "MaxSpread": maxspread_metric_3d(norm_pts) if len(norm_pts) >= 2 else 0.0,
            })
    return metrics


def write_run_summary(run_metrics):
    cols = ["Test", "Run", "ParetoSize", "Runtime_s", "CPU_s", "FinalGen", "HV", "Spacing", "MaxSpread"]
    df = pd.DataFrame(run_metrics, columns=cols).sort_values(["Test", "Run"])
    for col in ["Runtime_s", "HV", "Spacing", "MaxSpread"]:
        df[col] = df[col].map(lambda x: round(float(x), 6))
    df.to_csv(os.path.join(DIR_OUT, "run_summary.csv"), index=False, encoding="utf-8-sig")


def write_metrics_summary(run_metrics):
    df = pd.DataFrame(run_metrics)
    summary = df.groupby("Test", as_index=False).agg({
        "HV": ["mean", "std"], "Spacing": ["mean", "std"],
        "MaxSpread": ["mean", "std"], "Runtime_s": ["mean", "std"],
    })
    summary.columns = ["Test", "HV_mean", "HV_std", "Spacing_mean", "Spacing_std",
                       "MaxSpread_mean", "MaxSpread_std", "AverageRuntime_s", "Runtime_std"]
    summary = summary.fillna(0.0).sort_values("Test")
    for col in summary.columns:
        if col != "Test": summary[col] = summary[col].map(lambda x: round(float(x), 6))
    summary.to_csv(os.path.join(DIR_OUT, "metrics_summary.csv"), index=False, encoding="utf-8-sig")


def write_test_outputs(run_rows):
    for cid in sorted({row["Test"] for row in run_rows}):
        _, _, _, _, d, t_ij, _, S, E, _, _ = load_data(cid)
        case_rows = sorted([row for row in run_rows if row["Test"] == cid],
                           key=lambda row: row["Run"])

        with open(os.path.join(DIR_OUT, f"pareto_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "TotalDist", "SD", "X00", "CV"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    w.writerow([row["Run"], sol["sol_id"],
                                f"{sol['total_dist']:.6f}", sol["sd"],
                                f"{sol['x00']:.6f}", sol["cv"]])

        with open(os.path.join(DIR_OUT, f"routes_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "t", "k", "driver_pickup", "driver_worker",
                        "route_idx", "node_order_ip", "node_order_w", "distance", "travel_time"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    for t in sorted(sol["solution"]):
                        day_sol = sol["solution"][t]
                        for route_idx, route in enumerate(day_sol, start=1):
                            full_ip = [S] + route + [E]
                            full_w  = [S] + [worker_of[ip] for ip in route] + [E]
                            tt = route_travel(route, t_ij, S, E)
                            drv_ip = route[0] if route else "-"
                            drv_w  = (worker_of[route[0]] if route else "-")
                            w.writerow([row["Run"], sol["sol_id"], t, len(day_sol),
                                        drv_ip, drv_w, route_idx,
                                        "->".join(map(str, full_ip)),
                                        "->".join(map(str, full_w)),
                                        f"{route_distance(route, d, S, E):.6f}",
                                        f"{tt:.6f}"])

        with open(os.path.join(DIR_OUT, f"xit_test{cid}.csv"),
                  "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Run", "SolID", "t", "driver_pickup", "driver_worker",
                        "node_ip", "node_worker", "Xit", "Walk_min", "HomeDeparture"])
            for row in case_rows:
                for sol in row["pareto_solutions"]:
                    for t in sorted(sol["solution"]):
                        day_sol = sol["solution"][t]
                        for route in day_sol:
                            if not route: continue
                            full = [S] + route + [E]
                            x_at = [0.0] * len(full); x_at[-1] = T_MAX
                            for k in range(len(full)-2, -1, -1):
                                x_at[k] = x_at[k+1] - t_ij[(full[k], full[k+1])]
                            drv_ip = route[0]; drv_w = worker_of[drv_ip]
                            for k_idx in range(1, len(full)-1):
                                node_ip = full[k_idx]; node_w = worker_of[node_ip]
                                w.writerow([row["Run"], sol["sol_id"], t,
                                            drv_ip, drv_w, node_ip, node_w,
                                            f"{x_at[k_idx]:.4f}",
                                            f"{WALK.get(node_ip, 0.0):.2f}",
                                            f"{x_at[k_idx] - WALK.get(node_ip, 0.0):.4f}"])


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
            res = solve_case(cid, verbose=False, seed=run_seed + cid)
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
