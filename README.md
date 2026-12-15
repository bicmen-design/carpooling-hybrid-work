# Fair long-term carpooling under hybrid work with meeting points

Code, data and results for the article

> [Authors] (2027). *Fair long-term carpooling under hybrid work with meeting points: An exact decomposition and a decomposition-based NSGA-II.* [Journal]. DOI: [to be added]

The study plans employee carpooling over a five-day week under individual hybrid work schedules with three objectives:

- **Z1:** total vehicle distance (minimized)
- **Z2:** earliest home-departure time required from any employee (maximized)
- **Z3:** consecutive-day driving by car owners (minimized)

Two service structures are compared:

- **V1:** pickup at home only
- **V2:** pickup at home or at a meeting point within walking distance

This repository contains everything needed to reproduce the results:

- the test instances, including the new V2 meeting-point data
- the exact decomposition-based AUGMECON-R method
- the heuristic NSGA-II-DD
- the experiment runner and analysis scripts
- all raw and processed results reported in the article

## Repository structure

```
data/
  Car_Owner/          car_owner_testX.csv (V1), car_owner_testX_v2.csv (V2)       X = 1..24
  Schedule/           schedule_testX.csv
  Distance_Matrix/    distance_matrix_testX.csv (V1), distance_matrix_testX_v2.csv (V2)
  Walking/            walking_testX.csv (V2 walking distances and times)
  tuning_instances/   Tests 101-103, used only for parameter tuning (same folder layout)
  radius_sensitivity/ R400, R800, R1200: V2 data of Tests 1-8 with a fixed walking radius
config/
  best_V1.json, best_V2.json        tuned NSGA-II-DD parameters
src/
  exact/
    augmecon_r_full_milp.py               AUGMECON-R on the full MILP (Gurobi)
    augmecon_r_decomposition.py           decomposition-based AUGMECON-R (Gurobi)
    augmecon_r_decomposition_highs.py     the same method with HiGHS (no Gurobi licence needed)
    bruteforce_check.py                   brute-force check of the full MILP on tiny instances
  heuristic/
    nsga2dd_v1.py, nsga2dd_v2.py          NSGA-II-DD for V1 and V2 (also NSGA-III/SPEA2 selection)
  experiments/
    run_experiments.py                    tuning, ablation and main comparison (parallel, resumable)
    analyze.py                            HV, IGD+, recovered exact points, statistical tests
  instances/
    generate_v2.py                        V2 meeting-point data from the V1 instances
    make_tuning_instances.py              Tests 101-103
    generate_radius_scenarios.py          data/radius_sensitivity
  analysis/
    managerial_analysis.py                car ownership x attendance (Section 7.3)
    radius_summary.py                     walking-radius sensitivity (Section 7.4)
    fig_tuning.py, fig_fronts.py          Figures of Sections 6.4 and 6.6
    appendix_tables.py                    LaTeX tables of Appendices B-D
results/
  exact_fronts/       exact Pareto fronts, routes and logs (V1 full MILP, V1/V2 decomposition, radius scenarios)
  raw/                one JSON line per heuristic run: tune_*, ablation_*, main_*
  analysis/           processed tables produced by analyze.py and the analysis scripts
```

Some code comments and console messages are in Turkish.

## Installation

Python 3.10 or later:

```
pip install -r requirements.txt
```

The exact methods use Gurobi; the article reports results obtained with Gurobi 12.0.3 under an academic licence. Without a full licence, `augmecon_r_decomposition_highs.py` solves the same master model with HiGHS through SciPy and gives identical fronts.

## Data

Each test has `n` employees (10, 30 or 50). The 24 instances are those of İçmen Erdem et al. (2026) and are unchanged; Test 1 has full attendance in the original data set.

| File | Content |
|---|---|
| `distance_matrix_testX.csv` | V1 distances. Node 0 and node n+1 are the auxiliary origin and the workplace; nodes 1..n are employee homes. One distance unit is about 0.25 km; travel time is 0.5 min per unit. |
| `distance_matrix_testX_v2.csv` | V2 distances. Employee i has a home node 2i-1 and a meeting-point node 2i; node 2n+1 is the workplace. |
| `car_owner_testX.csv` | node, 1 if the node is the home of a car owner |
| `car_owner_testX_v2.csv` | as above for V2; only home nodes are flagged, because drivers always depart from home |
| `schedule_testX.csv` | node x day (1-5), 1 if the employee attends the office that day |
| `walking_testX.csv` | walking distance (units and km) and walking time (min) between each home and its meeting point |

The V2 data are generated from the V1 distances by a bounded perturbation (`src/instances/generate_v2.py`, mode `original`, seed 2026 + test number). The meeting point of employee i lies 300-800 m from home, and its distances to other nodes differ from those of the home by at most that radius. The script reproduces the files in `data/` exactly:

```
python src/instances/generate_v2.py --data data/Distance_Matrix --out <folder>
```

## Reproducing the results

All commands are run from the repository root. Use `--help` on any script for options.

**Exact Pareto fronts (Section 6.3).** Fronts are written to `results/exact_runs/`.

```
python src/exact/augmecon_r_decomposition.py --model V1 --tests 1,2,3,4,5,6,7,8
python src/exact/augmecon_r_decomposition.py --model V2 --tests 1,2,3,4,5,6,7,8
python src/exact/augmecon_r_full_milp.py     --model V1 --tests 1,2,3,4,5,6,7,8    # slow: up to 1.5 h per test
python src/exact/augmecon_r_decomposition_highs.py --model V2 --tests 1,2,3       # without Gurobi
```

**Parameter tuning, ablation and comparison (Sections 6.4-6.6).** Each command writes one JSON line per run to `results/runs/<phase>_<model>.jsonl`. An interrupted run resumes where it stopped.

```
python src/experiments/run_experiments.py --model V1 --phase tune --data data/tuning_instances --workers 8
python src/experiments/run_experiments.py --model V2 --phase tune --data data/tuning_instances --workers 8 --runs 10
python src/experiments/run_experiments.py --model V1 --phase ablation --best-params config/best_V1.json --workers 8
python src/experiments/run_experiments.py --model V2 --phase ablation --best-params config/best_V2.json --workers 8 --runs 20
python src/experiments/run_experiments.py --model V1 --phase main --best-params config/best_V1.json --workers 8
python src/experiments/run_experiments.py --model V2 --phase main --best-params config/best_V2.json --workers 8 --runs 20
```

`--tests 17,18,19` restricts a phase to some instances. The seed of each run is 100000 x test + run, so the runs are reproducible.

The article used 20 tuning runs for V1 and 10 for V2, 30 ablation and comparison runs for V1, and 20 for V2. `results/raw/tune_V2.jsonl` contains the first 10 runs of each V2 configuration, which were analysed; `tune_V2_all_runs.jsonl` also contains the additional runs completed before the run count was reduced.

**Analysis.**

```
python src/experiments/analyze.py --phase main --model V1 --files results/raw/main_V1.jsonl --exact results/exact_fronts/V1_full_milp --out results/analysis/main_V1
python src/experiments/analyze.py --phase main --model V2 --files results/raw/main_V2.jsonl --exact results/exact_fronts/V2_decomposition --out results/analysis/main_V2
```

Use `--phase tune` or `--phase ablation` with the corresponding files in the same way. The scripts in `src/analysis/` read `results/` and produce the managerial summaries, the figures and the appendix tables.

**Walking-radius sensitivity (Section 7.4).** The data in `data/radius_sensitivity` are produced by `src/instances/generate_radius_scenarios.py`. The fronts in `results/exact_fronts/radius_sensitivity` were obtained with the HiGHS version of the decomposition:

```
python src/exact/augmecon_r_decomposition_highs.py --model V2 --tests 1,2,3,4,5,6,7,8 --data data/radius_sensitivity/R800
```

## Computing environment

Experiments were run on two identical workstations (Intel Xeon E5-1650 v2, 3.50 GHz, 6 cores, 32 GB RAM, Windows 10 Enterprise), with eight heuristic runs in parallel per workstation. Each heuristic run stops after G_max generations, when the archive hypervolume improves by less than 0.1% over 50 generations, or after 30 minutes.

## Licence

Code: MIT. Data and results: CC BY 4.0. See `LICENSE`.

## Citation

See `CITATION.cff`. Please also cite İçmen Erdem et al. (2026) when using the original 24 instances.
