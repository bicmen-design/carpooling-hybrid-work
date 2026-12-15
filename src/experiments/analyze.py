# -*- coding: utf-8 -*-
"""
Deney sonuclarinin analizi (ortak sinirlarla).

Metrikler (her calistirma icin):
  HV      : normalize uzayda KESIN hipervolum (amaclar: mesafe min, SD min, X00 max),
            referans noktasi (1.1, 1.1, 1.1). Normalizasyon sinirlari, o test icin
            REFERANS CEPHENIN ideal ve nadir noktalaridir; tum algoritmalar ayni
            sinirlarla olculur.
  IGD+    : referans cepheye gore (ayni normalizasyon).
  Bulunan : kesin cephe noktalarinin bulunan orani (yalnizca kesin cephe varsa).
Referans cephe: kesin cephe varsa o (Test 1-8, --exact klasoru), yoksa o test icin
verilen dosyalardaki TUM calistirmalarin birlesik baskin olmayan kumesi.

Istatistik:
  tune     : test basina konfigurasyon siralamasi (ortalama HV), testler uzerinde ortalama
             sira (Friedman tipi); her parametre icin Kruskal-Wallis + Holm duzeltmeli
             ikili Mann-Whitney. En iyi konfigurasyon best_<model>.json olarak yazilir.
  ablation : her varyant FULL ile; test basina Mann-Whitney U + Vargha-Delaney A12,
             Holm duzeltmesi; +/=/- sayimlari.
  main     : her algoritma NSGA2_PLUS ile ayni sekilde; ayrica testler uzerinde Friedman
             testi ve ortalama siralar.

Kullanim:
  python analyze.py --phase tune     --model V1 --files sonuclar/tune_V1.jsonl
  python analyze.py --phase ablation --model V2 --files sonuclar/ablation_V2.jsonl --exact <AUGMECON klasoru>
  python analyze.py --phase main     --model V2 --files sonuclar/main_V2.jsonl     --exact <AUGMECON klasoru>
Gerekli: pandas, numpy, scipy
"""
import os
import json
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------------ yardimcilar
def nondominated(P):
    P = list({(round(p[0], 4), int(p[1]), round(p[2], 4)) for p in P})
    return [p for p in P if not any(q[0] <= p[0] and q[1] <= p[1] and q[2] >= p[2] and q != p for q in P)]


def to_min(P):
    return np.array([[p[0], p[1], -p[2]] for p in P], float)


def norm_factory(ref_front):
    R = to_min(ref_front)
    lo, hi = R.min(0), R.max(0)
    rg = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return lambda P: (to_min(P) - lo) / rg


def hv3_min(Z, ref=(1.1, 1.1, 1.1)):
    """3B minimizasyon, kesin: f2 (SD) degerleri uzerinde dilimleme + 2B HV."""
    Z = [z for z in Z if z[0] < ref[0] and z[1] < ref[1] and z[2] < ref[2]]
    if not Z:
        return 0.0
    levels = sorted({z[1] for z in Z}) + [ref[1]]
    tot = 0.0
    for a, b in zip(levels[:-1], levels[1:]):
        pts = sorted((z[0], z[2]) for z in Z if z[1] <= a + 1e-12)
        area, best = 0.0, ref[2]
        for i, (x, y) in enumerate(pts):
            nxt = pts[i + 1][0] if i + 1 < len(pts) else ref[0]
            best = min(best, y)
            area += (nxt - x) * (ref[2] - best)
        tot += area * (b - a)
    return tot


def igd_plus(A, R):
    if len(A) == 0:
        return np.nan
    return float(np.mean([np.min(np.sqrt((np.maximum(A - r, 0) ** 2).sum(1))) for r in R]))


def found_ratio(points, exact):
    hit = 0
    for f in exact:
        if any(abs(p[0] - f[0]) < 0.011 and p[1] == f[1] and abs(p[2] - f[2]) < 0.006 for p in points):
            hit += 1
    return hit / len(exact)


def a12(x, y):
    """Vargha-Delaney A12: P(X > Y) + 0.5 P(X = Y)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > y).sum() for xi in x)
    eq = sum((xi == y).sum() for xi in x)
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ yukleme
def load(files):
    rows = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "error" in r:
                    print("HATA kaydi atlandi:", r["config"], r["test"], r["run"], r["error"])
                    continue
                rows.append(r)
    return rows


def load_exact(exact_dir, model, test):
    if not exact_dir:
        return None
    fn = os.path.join(exact_dir, f"AUGMECON_R_{model}_Test{test}_front.csv")
    if not os.path.exists(fn):
        return None
    d = pd.read_csv(fn)
    return [(float(a), int(b), float(c)) for a, b, c in zip(d.dist, d.seqcar, d.time)]


def metrics_table(rows, model, exact_dir):
    out = []
    refinfo = []
    for t in sorted({r["test"] for r in rows}):
        R_t = [r for r in rows if r["test"] == t]
        exact = load_exact(exact_dir, model, t)
        ref = exact if exact else nondominated([tuple(p) for r in R_t for p in r["points"]])
        norm = norm_factory(ref)
        Rn = norm(ref)
        refinfo.append(dict(test=t, ref_type="kesin" if exact else "birlesik", ref_size=len(ref)))
        for r in R_t:
            P = nondominated([tuple(p) for p in r["points"]])
            Z = norm(P) if P else np.zeros((0, 3))
            out.append(dict(config=r["config"], test=t, run=r["run"], size=len(P),
                            HV=hv3_min([tuple(z) for z in Z]), IGDp=igd_plus(Z, Rn),
                            found=found_ratio(P, exact) if exact else np.nan,
                            cpu_s=r.get("cpu_s"), evals=r.get("n_evals"), gen=r.get("final_gen"),
                            safety=r.get("safety_cap_hit", False)))
    return pd.DataFrame(out), pd.DataFrame(refinfo)


# ------------------------------------------------------------------ analizler
def compare_to(df, base, outdir, tag):
    rows = []
    for t in sorted(df.test.unique()):
        d = df[df.test == t]
        b = d[d.config == base]
        others = [c for c in d.config.unique() if c != base]
        tests = []
        for c in others:
            x = d[d.config == c]
            for metric, better in [("HV", "high"), ("IGDp", "low")]:
                xv, bv = x[metric].dropna().values, b[metric].dropna().values
                if len(xv) == 0 or len(bv) == 0:
                    continue
                if np.allclose(np.r_[xv, bv], np.r_[xv, bv][0]):
                    p = 1.0
                else:
                    p = stats.mannwhitneyu(xv, bv, alternative="two-sided").pvalue
                A = a12(xv, bv)
                tests.append(dict(test=t, config=c, metric=metric, mean=np.mean(xv),
                                  base_mean=np.mean(bv), A12=A, p=p, better=better))
        if tests:
            adj = holm([r["p"] for r in tests])
            for r, pa in zip(tests, adj):
                r["p_holm"] = pa
                if pa >= 0.05:
                    r["sonuc"] = "="
                else:
                    up = r["mean"] > r["base_mean"]
                    r["sonuc"] = "+" if (up and r["better"] == "high") or (not up and r["better"] == "low") else "-"
            rows += tests
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(outdir, f"{tag}_karsilastirma.csv"), index=False, encoding="utf-8-sig")
    if not res.empty:
        cnt = res.groupby(["config", "metric"]).sonuc.value_counts().unstack(fill_value=0)
        cnt.to_csv(os.path.join(outdir, f"{tag}_arti_esit_eksi.csv"), encoding="utf-8-sig")
        print(f"\n{base} ile karsilastirma (+: {base}'dan iyi, -: kotu, =: fark yok; Holm, alfa=0.05)")
        print(cnt.to_string())
    return res


def friedman(df, metric="HV"):
    piv = df.groupby(["test", "config"])[metric].mean().unstack()
    piv = piv.dropna(axis=0)
    ranks = piv.rank(axis=1, ascending=(metric != "HV"))
    if piv.shape[1] >= 3 and piv.shape[0] >= 2:
        st, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    else:
        st, p = np.nan, np.nan
    return ranks.mean().sort_values(), st, p


def tune_analysis(df, model, outdir):
    rank_mean, st, p = friedman(df, "HV")
    print(f"\nKonfigurasyonlarin testler uzerindeki ortalama HV sirasi (1 = en iyi); Friedman p = {p:.3g}")
    print(rank_mean.head(10).to_string())
    rank_mean.to_csv(os.path.join(outdir, f"tune_{model}_siralama.csv"), encoding="utf-8-sig")
    best_cfg = rank_mean.index[0]
    best = {}
    for s in best_cfg.split("_"):
        for short, full in [("POP", "NSGA2_POP"), ("GEN", "NSGA2_GEN"), ("CX", "NSGA2_CX"), ("MUT", "NSGA2_MUT")]:
            if s.startswith(short):
                v = s[len(short):]
                best[full] = int(v) if full in ("NSGA2_POP", "NSGA2_GEN") else float(v)
    with open(os.path.join(outdir, f"best_{model}.json"), "w", encoding="utf-8") as f:
        json.dump(best, f, indent=1)
    print(f"\nSecilen parametreler -> best_{model}.json: {best}")
    # parametre bazinda Kruskal-Wallis (test icinde normalize HV ile)
    df = df.copy()
    for short, full in [("POP", "POP"), ("GEN", "GEN"), ("CX", "CX"), ("MUT", "MUT")]:
        df[full] = df.config.str.extract(rf"{short}([0-9.]+)")[0].astype(float)
    df["HV_z"] = df.groupby("test").HV.transform(lambda s: (s - s.mean()) / (s.std() or 1))
    rows = []
    for prm in ["POP", "GEN", "CX", "MUT"]:
        groups = [g.HV_z.values for _, g in df.groupby(prm)]
        if len(groups) < 2:
            continue
        H, p = stats.kruskal(*groups)
        levels = sorted(df[prm].unique())
        pairs = list(itertools.combinations(levels, 2))
        ps = [stats.mannwhitneyu(df[df[prm] == a].HV_z, df[df[prm] == b].HV_z).pvalue for a, b in pairs]
        adj = holm(ps)
        rows.append(dict(parametre=prm, H=H, p=p,
                         seviye_ortalama=json.dumps({str(l): round(df[df[prm] == l].HV_z.mean(), 3) for l in levels}),
                         ikili_holm=json.dumps({f"{a}-{b}": round(pa, 4) for (a, b), pa in zip(pairs, adj)})))
    kw = pd.DataFrame(rows)
    kw.to_csv(os.path.join(outdir, f"tune_{model}_kruskal.csv"), index=False, encoding="utf-8-sig")
    print("\nParametre etkileri (Kruskal-Wallis, test icinde standartlastirilmis HV):")
    print(kw[["parametre", "H", "p", "seviye_ortalama"]].to_string(index=False))


def summary(df, outdir, tag):
    s = df.groupby(["test", "config"]).agg(HV=("HV", "mean"), HV_sd=("HV", "std"), IGDp=("IGDp", "mean"),
                                           bulunan=("found", "mean"), nokta=("size", "mean"),
                                           cpu_s=("cpu_s", "mean"), nesil=("gen", "mean"),
                                           degerlendirme=("evals", "mean"),
                                           guvenlik_siniri=("safety", "sum")).reset_index()
    s.to_csv(os.path.join(outdir, f"{tag}_ozet.csv"), index=False, encoding="utf-8-sig")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tune", "ablation", "main"], required=True)
    ap.add_argument("--model", choices=["V1", "V2"], required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--exact", help="AUGMECON_R_<model>_Test<k>_front.csv dosyalarinin klasoru")
    ap.add_argument("--out", default="analiz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in load(a.files) if r["model"] == a.model and r["phase"] == a.phase]
    df, refinfo = metrics_table(rows, a.model, a.exact)
    tag = f"{a.phase}_{a.model}"
    df.to_csv(os.path.join(a.out, f"{tag}_calistirmalar.csv"), index=False, encoding="utf-8-sig")
    refinfo.to_csv(os.path.join(a.out, f"{tag}_referans.csv"), index=False, encoding="utf-8-sig")
    s = summary(df, a.out, tag)
    if df.safety.any():
        print(f"UYARI: {int(df.safety.sum())} calistirma guvenlik sure sinirina takildi.")
    if a.phase == "tune":
        tune_analysis(df, a.model, a.out)
    elif a.phase == "ablation":
        print(s.pivot(index="test", columns="config", values="HV").round(3).to_string())
        compare_to(df, "FULL", a.out, tag)
    else:
        print(s.pivot(index="test", columns="config", values="HV").round(3).to_string())
        compare_to(df, "NSGA2_PLUS", a.out, tag)
        rk, st, p = friedman(df, "HV")
        print(f"\nFriedman (testler uzerinde ortalama HV sirasi), p = {p:.3g}")
        print(rk.to_string())
        rk.to_csv(os.path.join(a.out, f"{tag}_friedman_siralar.csv"), encoding="utf-8-sig")
    print(f"\nTum tablolar: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
