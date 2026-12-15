# -*- coding: utf-8 -*-
"""
NSGA-II deneyleri: parametre ayari (tune), ablasyon (ablation), ana karsilastirma (main).

- Her calistirma bagimsiz bir surecte yapilir (multiprocessing), tohumlar sabittir.
- Sonuclar JSONL dosyasina satir satir yazilir; betik yarida kesilirse ayni komutla
  yeniden baslatildiginda biten calistirmalari atlar (devam eder).
- Sure olarak CPU suresi (time.process_time) kaydedilir; paralel calisma
  sure olcumunu bozmaz.

Ornek kullanim (Windows'ta PyCharm terminali):
  python run_experiments.py --model V1 --phase tune     --data ../tuning_instances --workers 8
  python run_experiments.py --model V1 --phase ablation --data ..               --workers 8 --best-params best_V1.json
  python run_experiments.py --model V1 --phase main     --data ..               --workers 8 --best-params best_V1.json
  (V2 icin --model V2)
"""
import os
import sys
import json
import time
import argparse
import itertools
import importlib.util
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = {"V1": os.path.join(HERE, "..", "heuristic", "nsga2dd_v1.py"),
        "V2": os.path.join(HERE, "..", "heuristic", "nsga2dd_v2.py")}

# ---------------- Parametre ayari tasarimi (3^4 = 81 kombinasyon) ----------------
TUNE_GRID = {
    "NSGA2_POP": [100, 150, 200],
    "NSGA2_GEN": [200, 400, 600],      # en fazla nesil (durgunluk kuraliyla birlikte)
    "NSGA2_CX":  [0.6, 0.8, 0.9],
    "NSGA2_MUT": [0.2, 0.4, 0.6],
}
TUNE_TESTS = [101, 102, 103]          # test setinden AYRI ayar ornekleri
TUNE_RUNS = 20

# ---------------- Ablasyon: tam algoritmadan birer bilesen cikarilir ----------------
ALL_ON = dict(USE_ARCHIVE=True, USE_DRIVERSET_MUT=True, USE_FINAL_POLISH=True,
              USE_PLS=True, USE_X00_CLIMB=True, USE_COMPOUND_MOVES=True)
ABLATION_VARIANTS = {
    "FULL":           {},
    "no_C2_drvmut":   {"USE_DRIVERSET_MUT": False},
    "no_C3_polish":   {"USE_FINAL_POLISH": False},
    "no_C4_PLS":      {"USE_PLS": False},
    "no_C5_climb":    {"USE_X00_CLIMB": False},
    "no_C5_compound": {"USE_COMPOUND_MOVES": False},
    "no_postopt":     {"USE_FINAL_POLISH": False, "USE_PLS": False, "USE_X00_CLIMB": False},
    "no_C1_archive":  {"USE_ARCHIVE": False},     # arsiv yoksa C3-C5 de calismaz
    "BASE_all_off":   {k: False for k in ALL_ON},  # Deneme6/Deneme4 algoritmasi
}
ABLATION_TESTS = [5, 6, 13, 14, 21, 22]   # her olcekten %50 ve %100 ofis katilimi
ABLATION_RUNS = 30

# ---------------- Ana karsilastirma ----------------
MAIN_ALGS = {
    "NSGA2_PLUS": {"SELECTION": "nsga2"},
    "NSGA2_ESKI": dict({k: False for k in ALL_ON}, SELECTION="nsga2"),
    "NSGA3_PLUS": {"SELECTION": "nsga3"},
    "SPEA2_PLUS": {"SELECTION": "spea2"},
}
MAIN_TESTS = list(range(1, 25))
MAIN_RUNS = 30


def load_module(path, data):
    spec = importlib.util.spec_from_file_location("nsga_mod", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.DIR_CAR_OWNER = os.path.join(data, "Car_Owner")
    m.DIR_SCHEDULE = os.path.join(data, "Schedule")
    m.DIR_DIST = os.path.join(data, "Distance_Matrix")
    if hasattr(m, "DIR_WALK"):
        m.DIR_WALK = os.path.join(data, "Walking")
    return m


def run_job(job):
    m = load_module(CODE[job["model"]], job["data"])
    for k, v in job["params"].items():
        setattr(m, k, v)
    t0 = time.time()
    try:
        r = m.solve_case(job["test"], verbose=False, seed=job["seed"])
    except Exception as e:  # hata da kaydedilir, deney durmaz
        return dict(job, error=f"{type(e).__name__}: {e}")
    pts = [[round(float(p["total_dist"]), 4), int(p["sd"]), round(float(p["x00"]), 4)]
           for p in r["pareto_front"]]
    return dict(job, points=pts, final_gen=r["final_gen"], n_evals=r.get("n_evals"),
                cpu_s=round(r.get("cpu_time", r["runtime"]), 3), wall_s=round(time.time() - t0, 3),
                safety_cap_hit=r.get("safety_cap_hit", False))


def job_key(j):
    return json.dumps([j["phase"], j["model"], j["config"], j["test"], j["run"]])


def build_jobs(a, best):
    jobs = []
    if a.phase == "tune":
        names = list(TUNE_GRID)
        for combo in itertools.product(*[TUNE_GRID[n] for n in names]):
            params = dict(zip(names, combo))
            cfg = "_".join(f"{n.split('_')[1]}{v}" for n, v in params.items())
            for t in (a.tests or TUNE_TESTS):
                for r in range(1, (a.runs or TUNE_RUNS) + 1):
                    jobs.append(dict(phase="tune", model=a.model, config=cfg, params=params,
                                     test=t, run=r, seed=100000 * t + r, data=a.data))
    elif a.phase == "ablation":
        for name, flags in ABLATION_VARIANTS.items():
            params = dict(best); params.update(flags)
            for t in (a.tests or ABLATION_TESTS):
                for r in range(1, (a.runs or ABLATION_RUNS) + 1):
                    jobs.append(dict(phase="ablation", model=a.model, config=name, params=params,
                                     test=t, run=r, seed=100000 * t + r, data=a.data))
    elif a.phase == "main":
        for name, flags in MAIN_ALGS.items():
            params = dict(best); params.update(flags)
            for t in (a.tests or MAIN_TESTS):
                for r in range(1, (a.runs or MAIN_RUNS) + 1):
                    jobs.append(dict(phase="main", model=a.model, config=name, params=params,
                                     test=t, run=r, seed=100000 * t + r, data=a.data))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["V1", "V2"], required=True)
    ap.add_argument("--phase", choices=["tune", "ablation", "main"], required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "data"), help="Car_Owner/Schedule/Distance_Matrix/Walking iceren klasor")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--best-params", help="ayar sonucunda secilen parametreler (JSON)")
    ap.add_argument("--tests", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--runs", type=int)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "runs"))
    ap.add_argument("--max-jobs", type=int, help="yalnizca deneme icin: ilk N calistirma")
    a = ap.parse_args()
    a.data = os.path.abspath(a.data)
    best = {}
    if a.best_params:
        with open(a.best_params, encoding="utf-8") as f:
            best = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    out_file = os.path.join(a.out, f"{a.phase}_{a.model}.jsonl")
    done = set()
    if os.path.exists(out_file):
        with open(out_file, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if "error" not in rec:
                        done.add(job_key(rec))
                except json.JSONDecodeError:
                    pass
    jobs = [j for j in build_jobs(a, best) if job_key(j) not in done]
    if a.max_jobs:
        jobs = jobs[:a.max_jobs]
    total = len(jobs) + len(done)
    print(f"{a.phase}/{a.model}: {total} calistirma, {len(done)} tamam, {len(jobs)} kaldi, "
          f"{a.workers} paralel isci -> {out_file}", flush=True)
    t0 = time.time()
    n = 0
    with Pool(a.workers, maxtasksperchild=20) as pool, open(out_file, "a", encoding="utf-8") as f:
        for rec in pool.imap_unordered(run_job, jobs, chunksize=1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - t0
                eta = el / n * (len(jobs) - n)
                print(f"  {n}/{len(jobs)}  gecen {el/60:.1f} dk  kalan ~{eta/60:.1f} dk"
                      + (f"  [HATA: {rec['error']}]" if "error" in rec else ""), flush=True)


if __name__ == "__main__":
    main()
