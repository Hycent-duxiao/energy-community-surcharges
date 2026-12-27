[English](README.md) | **中文**

# 能源社区的最小可行拥塞附加价

本仓库是论文 *Least Feasible Congestion Surcharges for Energy Communities: Learning Price Responses with Built-In Gross
Substitutability*（X. Du, F. Luo, Y. Fu, W. Zhou, J. Wen）的代码、训练好的模型和结果，包含论文报告的结果，以及得到这些结果的程序。

- 代码：<https://github.com/Hycent-duxiao/energy-community-surcharges>
- 数据：<https://doi.org/10.5281/zenodo.25475364>

协调器用共享储能和成员电价上的附加价，使社区的取电功率不超过事先公布的上限。它学习成员对价格的响应，所用模型在结构上满足总替代性和总需求律；协调器据此公布能够满足上限的最小附加价。

## 快速开始

需要 Python 3.11 和 C 编译器（`cc`）。解压、出图和核对数字不需要编译器，合计几分钟。

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python unpack.py                                # archives/ -> runs/（120 MB -> 360 MB）

python paper/figure_data.py                     # 已存结果 -> paper/data/*.json（图 4-9 的数据）
python paper/figures.py                         # -> paper/figures/fig4_year.pdf ... fig9_states.pdf
python paper/check_numbers.py                   # 论文中的每个数字与结果核对 -> paper/NUMBERS.md

python experiments/rerun_2018.py main 1 181     # 闭环重跑评估年中的一天，并与已存的这一天比较（2 分钟）
python experiments/rerun_2018.py free 1 181     # 同上，使用无结构模型
(cd world && python -m pytest -q tests)         # 仿真社区的测试（几分钟）
```

换一种处理器重跑时，结果与已存结果有单精度舍入造成的差别；在我们测试的四天中最大为 0.03 kW，程序允许 0.05 kW。

## 目录

| 文件夹 | 内容 |
|---|---|
| `world/` | 仿真社区，版本 1.0.0：25 户住宅、充电站、办公楼、工厂、数据中心；电价、天气、容量事件；2016-2018 年的输入在 `world/data/` |
| `src/ctraj/` | 方法：响应模型（`method/structure.py`、`method/interface.py`）、最小可行附加价（`method/floor.py`）、储能计划（`method/storage_lp.py`）、电表反馈（`method/feedback.py`）、闭环（`eval/`）、全年流程（`pipeline/`） |
| `scripts/` | 询问、训练、闭环，以及在评估年之前确定的统计方法 |
| `experiments/` | 评估年的运行，以及第五章的其他实验 |
| `configs/` | 全部设置；`coordinator_2018.yaml` 是评估年的完整设置 |
| `models/` | 训练好的模型：`main` 为所提方法，`free` 为无结构模型，另有 `penalty`、`own-slot`、`linear`；`2016` 为预训练，`2017-12` 为更新后；`r1`-`r3` 为三次重复 |
| `archives/`、`runs/` | 论文报告的结果，分别为压缩包和解压后的文件 |
| `paper/` | 图、图的数据和数字核对 |

文件名中，`main` 为所提模型，`free` 为无结构模型；`v00` 为预训练，`v12` 为更新后；`m5`、`m10`、`m15` 为余量（kW）；`d2018_181` 为该年的第几天，从 0 开始计。

## 图、表与程序的对应关系

| 论文 | 程序 | 结果 |
|---|---|---|
| 图 1-3（示意图） | `paper/schematics/fig1_motivation.py`、`fig2_system.py`、`fig3_method.py`（需要 Google Chrome 和 poppler） | 无 |
| 表 I | `configs/coordinator_2018.yaml`、`configs/methods.yaml` | 设置 |
| 图 4 | `paper/figure_data.py year` | `runs/eval2018`、`runs/baselines/runs/r1/{idle,none}` |
| 图 5 | `paper/figure_data.py days` | `runs/eval2018`（有完整记录的日子）、`runs/baselines/runs/r1/idle` |
| 图 6 | `paper/figure_data.py schemes` | `runs/baselines`、`runs/eval2018` |
| 图 7 | `paper/figure_data.py difference` | `runs/eval2018`、`runs/inexact`、`runs/mixed` |
| 图 8 | `paper/figure_data.py response errors` | `runs/response_models`、`runs/violation_origin` |
| 图 9 | `paper/figure_data.py work states` | `runs/jumps/count`、`runs/eval2018`、`runs/plain_update` |
| 正文中的每个数字 | `paper/check_numbers.py` | 逐项列在 `paper/NUMBERS.md` |

| 结果 | 由哪个程序得到 | 用于 |
|---|---|---|
| `runs/eval2018` | `scripts/closed_loop_batch.py`（经 `experiments/fast_loop.py` 调用）、`configs/coordinator_2018.yaml` | V-B 至 V-F |
| `runs/timeline_results` | `scripts/timeline.py`（2017 年，逐月更新） | V-E 最后一句 |
| `runs/baselines/runs/*/{idle,none,fixed,free_own,linear,softgs_w1}` | `scripts/closed_loop_batch.py` | V-B、V-C |
| `runs/baselines/runs/r1/oracle`、`table_oracle.json` | `experiments/oracle_loop.py`、`oracle_table.py` | V-B，真实响应 |
| `runs/baselines/storage_bound.json` | `experiments/storage_bound.py` | V-B，完全预知 |
| `runs/response_models`、`runs/gs_audit` | `experiments/member_answers.py`、`response_models.py`、`sign_truth.py` | V-C、图 8(a) |
| `runs/violation_origin` | `experiments/violation_origin.py`、`slot_tables.py` | V-C、图 8(b) |
| `runs/least` | `experiments/least_exists.py` | V-D |
| `runs/jumps` | `experiments/jump_gain.py` | V-D、图 9(a) |
| `runs/plain_update` | `scripts/train_interface.py`、`experiments/plain_table.py` | V-E、图 9(b) |
| `runs/inexact` | `experiments/inexact_answers.py`、`inexact_table.py` | V-F、图 7(a) |
| `runs/mixed` | `configs/coordinator_2018_rules.yaml`、`experiments/mixed_table.py` | V-F、图 7(a) |

每个时段的完整日志太大，没有放入。仓库提供两种精简形式：评估年的时段序列（`runs/slot_series/r*.npz`：全部 34 848 个时段的附加价、成员负荷和预测，含余量 10 kW
的预训练模型和余量 5、10、15 kW 的更新后模型），以及余量 10 kW 的更新后模型的时段日志（`runs/eval2018/results/slots_*.npz`）。`experiments/slot_tables.py`
由时段序列重新计算各类状态下的预测误差（`runs/baselines/slot_errors_by_state.json`，图 9(b)）和图 8(b) 的直方图（`runs/violation_origin/h_*.json`），并与已存的表比较。
2017 年逐月得到的模型中，只包含评估所用的最后一个。

## 从头训练和评估

1. 2016 年的询问：`scripts/plan_plain_year.py` 生成任务表，`scripts/collect_plain_year.py` 执行。
2. 预训练：`scripts/timeline.py jobs train --method main --k 0`；任务由 `scripts/queue/queue.sh` 执行。
3. 2017 年，逐月进行：`scripts/timeline.py jobs period | probes | train`，顺序见 `scripts/timeline.py` 开头的说明。
4. 2018 年：`experiments/fast_loop.py`（参数与 `scripts/closed_loop_batch.py` 相同），设置用 `configs/coordinator_2018.yaml`。

日志记录的计算时间：评估年和更新年的全部闭环运行约 1100 核时（社区的一天在单核上需 1 至 6 分钟）；每次预训练需 1 至 3 小时 GPU（RTX 4090 级别），每次逐月更新用时更短；询问需几百核时。使用 16 至 20 个核和一块 GPU，大约需要一周。

## 数据

`world/data/` 中的输入是仿真读取的全部数据，均由公开来源得到。数据集 <https://doi.org/10.5281/zenodo.25475364>
以 CSV 文件提供相同的序列，另有 2016 年的分钟级文件和源文件的获取方法。运行代码不需要下载它。

| 数据集中的文件 | 大小 | 内容 |
|---|---|---|
| `hems-ca-inputs_v1.2.0_multiyear.zip` | 17 MB | 社区 2016-2018 年的 15 分钟序列；`series_15min/community_<year>_15min.npz` 就是本仓库的 `world/data/shared_cache_<year>.npz`，`households_1000/` 就是 `world/data/library/public/data/` 中的同名文件夹 |
| `hems-ca-inputs_v1.2.0_core.zip` | 13 MB | 2016 年分钟级的天气、电价和碳强度，以及说明文档和程序 |
| `hems-ca-inputs_v1.2.0_behavior.zip` | 107 MB | 2016 年分钟级的住户行为 |
| `hems-ca-inputs_v1.2.0_base_load.zip` | 239 MB | 分钟级的基础负荷 |

`multiyear` 解压后自带一个文件夹；其余三个解压到同一个文件夹。在这两个文件夹中分别用 `shasum -a 256 -c SHA256SUMS` 核对文件
（共同文件夹中的清单覆盖三个部分）。

| 输入 | 来源 |
|---|---|
| 天气 | NOAA U.S. Climate Reference Network，加利福尼亚州 Merced 站 |
| 住宅和办公楼的基础负荷 | NREL End-Use Load Profiles for the U.S. Building Stock, 2025 Release 1（CC BY 4.0） |
| 电价 | PG&E 电价表，E-TOU Option B |
| 住户行为 | 合成数据，由数据集中的程序生成 |

没有使用真实住户的实测数据。

## 许可

代码：MIT（`LICENSE`）。输入、结果和训练好的模型：CC BY 4.0；使用基础负荷曲线时还须注明来源 NREL。
