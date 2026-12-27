**English** | [中文](README.zh-CN.md)

# Least feasible congestion surcharges for energy communities

Code, trained models and results for the paper *Least Feasible Congestion Surcharges for Energy Communities: Learning Price
Responses with Built-In Gross Substitutability* (X. Du, F. Luo, Y. Fu, W. Zhou, J. Wen). The package contains the results
reported in the paper and the programs that produce them.

- Code: <https://github.com/Hycent-duxiao/energy-community-surcharges>
- Data: <https://doi.org/10.5281/zenodo.25475364>

A coordinator keeps the grid import of a community below an announced cap with shared storage and a surcharge on the members'
electricity price. It learns how the members respond, with a model in which gross substitutability and the law of aggregate
demand hold by construction, and announces the least surcharge that meets the cap.

## Quick start

Python 3.11 and a C compiler (`cc`). The first three steps need no compiler and take a few minutes in all.

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python unpack.py                                # archives/ -> runs/ (120 MB -> 360 MB)

python paper/figure_data.py                     # stored results -> paper/data/*.json (data of Figs. 4-9)
python paper/figures.py                         # -> paper/figures/fig4_year.pdf ... fig9_states.pdf
python paper/check_numbers.py                   # every number of the paper against the results -> paper/NUMBERS.md

python experiments/rerun_2018.py main 1 181     # one day of the evaluation in closed loop, compared with the stored day (2 min)
python experiments/rerun_2018.py free 1 181     # the same with the unstructured model
(cd world && python -m pytest -q tests)         # tests of the simulated community (some minutes)
```

A rerun on another processor differs from the stored results by rounding in single precision, up to 0.03 kW in the four days we tested; the program accepts 0.05 kW.

## Contents

| Folder | Content |
|---|---|
| `world/` | the simulated community, version 1.0.0: 25 households, charging station, office, industrial plant, data center; tariffs, weather, capacity events; its inputs of 2016-2018 in `world/data/` |
| `src/ctraj/` | the method: response models (`method/structure.py`, `method/interface.py`), least feasible surcharge (`method/floor.py`), storage plan (`method/storage_lp.py`), meter feedback (`method/feedback.py`), closed loop (`eval/`), yearly schedule (`pipeline/`) |
| `scripts/` | queries, training, closed loop, statistics fixed before the evaluation year |
| `experiments/` | evaluation runs and the further tests of Section V |
| `configs/` | all settings; `coordinator_2018.yaml` is the complete setting of the evaluation year |
| `models/` | trained models: `main` proposed, `free` unstructured, `penalty`, `own-slot`, `linear`; `2016` pretrained, `2017-12` adapted; `r1`-`r3` replications |
| `archives/`, `runs/` | results reported in the paper, packed and unpacked |
| `paper/` | figures, their data and the check of the numbers |

In file names, `main` is the proposed and `free` the unstructured model; `v00` pretrained, `v12` adapted; `m5`, `m10`, `m15` the
margin in kW; `d2018_181` the day of the year counted from 0.

## Where each figure and table comes from

| Paper | Program | Results |
|---|---|---|
| Figs. 1-3 (schematics) | `paper/schematics/fig1_motivation.py`, `fig2_system.py`, `fig3_method.py` (need Google Chrome and poppler) | none |
| Table I | `configs/coordinator_2018.yaml`, `configs/methods.yaml` | settings |
| Fig. 4 | `paper/figure_data.py year` | `runs/eval2018`, `runs/baselines/runs/r1/{idle,none}` |
| Fig. 5 | `paper/figure_data.py days` | `runs/eval2018` (days with full records), `runs/baselines/runs/r1/idle` |
| Fig. 6 | `paper/figure_data.py schemes` | `runs/baselines`, `runs/eval2018` |
| Fig. 7 | `paper/figure_data.py difference` | `runs/eval2018`, `runs/inexact`, `runs/mixed` |
| Fig. 8 | `paper/figure_data.py response errors` | `runs/response_models`, `runs/violation_origin` |
| Fig. 9 | `paper/figure_data.py work states` | `runs/jumps/count`, `runs/eval2018`, `runs/plain_update` |
| every number in the text | `paper/check_numbers.py` | listed one by one in `paper/NUMBERS.md` |

| Results | Produced by | Used in |
|---|---|---|
| `runs/eval2018` | `scripts/closed_loop_batch.py` through `experiments/fast_loop.py`, `configs/coordinator_2018.yaml` | V-B to V-F |
| `runs/timeline_results` | `scripts/timeline.py` (adaptation year 2017) | V-E, last sentence |
| `runs/baselines/runs/*/{idle,none,fixed,free_own,linear,softgs_w1}` | `scripts/closed_loop_batch.py` | V-B, V-C |
| `runs/baselines/runs/r1/oracle`, `table_oracle.json` | `experiments/oracle_loop.py`, `oracle_table.py` | V-B, true responses |
| `runs/baselines/storage_bound.json` | `experiments/storage_bound.py` | V-B, perfect foresight |
| `runs/response_models`, `runs/gs_audit` | `experiments/member_answers.py`, `response_models.py`, `sign_truth.py` | V-C, Fig. 8(a) |
| `runs/violation_origin` | `experiments/violation_origin.py`, `slot_tables.py` | V-C, Fig. 8(b) |
| `runs/least` | `experiments/least_exists.py` | V-D |
| `runs/jumps` | `experiments/jump_gain.py` | V-D, Fig. 9(a) |
| `runs/plain_update` | `scripts/train_interface.py`, `experiments/plain_table.py` | V-E, Fig. 9(b) |
| `runs/inexact` | `experiments/inexact_answers.py`, `inexact_table.py` | V-F, Fig. 7(a) |
| `runs/mixed` | `configs/coordinator_2018_rules.yaml`, `experiments/mixed_table.py` | V-F, Fig. 7(a) |

The full logs of every slot are too large for the package. Two shortened forms are included: the slot series of the evaluation year
(`runs/slot_series/r*.npz`: surcharge, member load and forecasts of all 34 848 slots, pretrained models at 10 kW and adapted models at 5, 10
and 15 kW) and the slot logs of the adapted models at 10 kW (`runs/eval2018/results/slots_*.npz`).
`experiments/slot_tables.py` recomputes from the slot series the forecast errors by state (`runs/baselines/slot_errors_by_state.json`, Fig. 9(b))
and the histograms of Fig. 8(b) (`runs/violation_origin/h_*.json`) and compares them with the stored tables. Of the monthly models of 2017, only
the last, used for the evaluation, is included.

## Training and evaluation from the start

1. Queries of 2016: `scripts/plan_plain_year.py` writes the job list, `scripts/collect_plain_year.py` runs it.
2. Pretraining: `scripts/timeline.py jobs train --method main --k 0`; the jobs are run by `scripts/queue/queue.sh`.
3. 2017, month by month: `scripts/timeline.py jobs period | probes | train`, the order is given at the head of `scripts/timeline.py`.
4. 2018: `experiments/fast_loop.py` (same arguments as `scripts/closed_loop_batch.py`) with `configs/coordinator_2018.yaml`.

Computing time as logged: about 1100 core-hours for all closed-loop runs of the evaluation year and the adaptation year (one day of the
community takes 1 to 6 minutes on one core), one to three hours of a GPU (RTX 4090 class) for each pretraining, less for each monthly
update, and some hundred core-hours for the queries. With 16 to 20 cores and one GPU, plan about a week.

## Data

The inputs in `world/data/` are all that the simulation reads. They are derived from public sources; the data set
<https://doi.org/10.5281/zenodo.25475364> holds the same series as CSV files, the minute files of 2016 and the way to obtain the source files. It is not needed to run the code.

| File of the data set | Size | Content |
|---|---|---|
| `hems-ca-inputs_v1.2.0_multiyear.zip` | 17 MB | the community's series of 2016-2018, 15 minutes; `series_15min/community_<year>_15min.npz` is the file `world/data/shared_cache_<year>.npz` of this repository, `households_1000/` the folder of the same name in `world/data/library/public/data/` |
| `hems-ca-inputs_v1.2.0_core.zip` | 13 MB | weather, tariff and carbon intensity of 2016 by minute, documentation, programs |
| `hems-ca-inputs_v1.2.0_behavior.zip` | 107 MB | occupant behavior of 2016 by minute |
| `hems-ca-inputs_v1.2.0_base_load.zip` | 239 MB | base load by minute |

`multiyear` unpacks into a folder of its own; unpack the other three into one common folder. Check the files with `shasum -a 256 -c SHA256SUMS`
in each of the two folders (the list of the common folder covers all three parts).

| Input | Source |
|---|---|
| weather | NOAA U.S. Climate Reference Network, Merced, California |
| household and office base load | NREL End-Use Load Profiles for the U.S. Building Stock, 2025 Release 1 (CC BY 4.0) |
| tariffs | PG&E tariff sheets, schedule E-TOU option B |
| occupant behavior | synthetic, generated by the programs of the data set |

No measured data of real households are used.

## License

Code: MIT (`LICENSE`). Inputs, results and trained models: CC BY 4.0; the base load profiles additionally require attribution to NREL.
