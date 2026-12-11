# Project 7 · Flow Matching 标准单元布局

**English technical report** · [Read online](docs/placement_report.md) · [Download PDF](output/pdf/placement_report.pdf)

**Supplementary experiments** · [Published placer comparison](results/published_placer_comparison.csv) · [PEKO-MS and multi-seed results](results/followup) · [Follow-up protocol](docs/followup_protocol.md)

**v2 Phase 2** · [本地与 Colab L4 冒烟结果和复现命令](docs/v2_phase2.md)

**v2 Phase 3** · [加权展开、XDP 式布局与两电路的官方评测](docs/v2_phase3.md)

**v2 Phase 4** · [三语料、四级留出及三种子阶段诊断](docs/v2_phase4.md) · [Colab L4 Notebook](notebooks/Project7_Colab_L4_v2.ipynb)

模型从合成网表学习条件流，将随机坐标积分为簇级布局，再展开到单元并执行合法化。v2 在 NVIDIA L4 上完成 BF16 批量训练和稀疏加权展开，并用 CPU XDP 式内核执行 LG 和 DP。v1 的 CPU 实验和原始归档保留在下方。 [课程原题](docs/project_brief.md) · [方法论](docs/methodology.md)

## v2 结果与归档

| 阶段 | 数据和图片 | 模型、源码与日志 |
| --- | --- | --- |
| Phase 2 · BF16 冒烟与吞吐 | [CPU 计时](results/v2_l4/phase2/cpu/throughput/timing.json) · [L4 计时](results/v2_l4/phase2/l4/timing-120.json) · [吞吐与显存图](results/v2_l4/phase2/phase2_throughput.png) | [CPU 运行](results/v2_l4/phase2/cpu) · [L4 检查点和日志](results/v2_l4/phase2/l4) · [源码快照](results/v2_l4/phase2/source.zip) |
| Phase 3 · 两电路官方评测 | [八份布局评分](results/v2_l4/phase3/summary.csv) · [官方评分图](results/v2_l4/phase3/phase3_official_scores.png) | [配置和运行日志](results/v2_l4/phase3) · [adaptec1 布局和 Perl 日志](results/v2_l4/phase3/adaptec1-phase3.zip) · [bigblue3 布局和 Perl 日志](results/v2_l4/phase3/bigblue3-phase3.zip) |
| Phase 4 · 四级留出与三种子 | [全量逐阶段数据](results/v2_l4/phase4/stage_results.csv) · [汇总](results/v2_l4/phase4/summary.csv) · [阶段对比图](results/v2_l4/phase4/phase4_stage_comparison.png) | [九个模型](results/v2_l4/phase4/phase4-checkpoints.zip) · [指标、协议与 Perl 日志](results/v2_l4/phase4/phase4-metrics.zip) |

Phase 3 的八份布局通过原版 ISPD Perl 检查。Phase 4 的 1,152 份主评测布局全部通过行几何检查，28 项原版 Perl 审计一致，两阶段的分析式全局布局调用均为零。Phase 4 归档保留逐条分数与 Perl 日志，运行时回收前的原始 `.pl` 未进入增量备份。 [归档清单与校验值](results/v2_l4/README.md)

## 复现 v2

在 Colab 打开 [Phase 2–4 Notebook](notebooks/Project7_Colab_L4_v2.ipynb)。默认只读取和校验归档。启用实验单元前选择 NVIDIA L4，也可将工作目录设为挂载的 Google Drive。以下命令从分支根目录执行，使用 Python 3.10+、Perl 和支持 C++17 的 `g++`。评测入口会下载原始 ISPD、PEKO-MS 数据及校验工具。

```bash
git clone --single-branch -b v2/phase2-4-reproducibility https://github.com/Motosuko/project7-flowmatching-placement.git
cd project7-flowmatching-placement
sha256sum -c results/v2_l4/SHA256SUMS
python -m pip install -r requirements_colab.txt mtkahypar==1.7.1
python -m scripts.smoke_test
WORK=work/replay
P2_WEIGHTS=results/v2_l4/phase2/l4/throughput-best.pt
```

### Phase 2 · BF16 冒烟与吞吐

下列命令先验证 K=512 粗图和固定锚点，再按归档协议执行 140 次更新。前 20 次更新作为预热。将训练的 `--device cuda` 改为 `--device cpu` 可复跑 FP32 吞吐对照。

```bash
python -m scripts.prepare_v2 --work_dir "$WORK" --designs adaptec1 bigblue3
python -m scripts.train_v2 --work_dir "$WORK" --run-name v2_phase2_smoke --device cuda \
  --family hybrid --seed 7 --train-graphs 32 --val-graphs 4 --batch-size 16 \
  --steps 12 --save-every 6 --measure-after 2 --resume
python -m scripts.smoke_v2 --work_dir "$WORK" --run-name v2_phase2_smoke --device cuda
python -m scripts.train_v2 --work_dir "$WORK" --run-name v2_phase2_timing --device cuda \
  --family hybrid --seed 7 --train-graphs 32 --val-graphs 4 --batch-size 16 \
  --steps 140 --save-every 140 --measure-after 20 --resume
```

训练计时写入 `$WORK/experiments/v2_phase2_timing/checkpoints/` 中对应设备的目录。

### Phase 3 · 用已发布权重复跑

```bash
python -m scripts.run_phase3 --work_dir "$WORK" --device cuda --checkpoint "$P2_WEIGHTS" \
  --designs adaptec1 bigblue3
```

结果在 `$WORK/experiments/v2_l4/phase3-benchmark/`。两种初始化共用三轮展开、LG 和 DP，分别评测 LG-only 与 LG+DP。

### Phase 4 · 用归档权重评测，或从头训练

第一条命令恢复九个检查点和语料元数据。若要从头训练，换用一个全新的 `WORK`，将第一条命令替换为 `python -m scripts.train_phase4 --work_dir "$WORK"`。训练使用 PEKO、PEKU、Hybrid 三套语料，种子 7、19、42，每次 3,000 步。

```bash
python -m scripts.restore_phase4_checkpoints --work_dir "$WORK"
python -m scripts.run_phase4 --work_dir "$WORK" --device cuda --phase3-checkpoint "$P2_WEIGHTS"
python -m scripts.audit_phase4 --work_dir "$WORK"
python -m scripts.report_phase4 "$WORK/experiments/v2_l4/phase4-benchmark"
```

汇总 CSV 和阶段图写入 `phase4-benchmark/`。归档中的墙钟时间取自原来的分片和续跑环境，复跑时间随 GPU、缓存和 CPU 并发变化。使用现成数据重绘三阶段图片时，执行 `python -m scripts.plot_v2_release`。 [Phase 4 计分口径](docs/v2_phase4.md)

## v1 实验结果

四组模型各训练 300 步，使用种子 7。八个电路共 40 个布局均通过 ISPD 官方合法性检查，取得原始 HPWL 和目标密度 0.60 的评分。表中百分比为各电路相对随机基线的配对几何平均变化。

| 模型 | 原始 HPWL 下降的电路数 | 原始 HPWL 变化 | 密度调整后 HPWL 变化 |
| --- | ---: | ---: | ---: |
| Small / Pure | 8 / 8 | −26.92% | −16.67% |
| Small / Hybrid | 8 / 8 | −25.51% | −18.11% |
| GAT-only / Hybrid | 8 / 8 | −18.38% | −12.98% |
| Medium / Hybrid | 8 / 8 | −28.25% | −19.00% |

![四组模型在八个 ISPD 2005 电路上的原始 HPWL 变化](results/figures/official_hpwl.png)

[结果解读和实验限制](docs/project7_results.md) · [40 条逐布局评分及基线对照](results/placement_scores.csv) · [官方原始评分](results/official_ablation.csv) · [配对汇总](results/ablation_summary.csv) · [训练指标](results/ablation_training.csv) · [PNG 与 PDF 图表](results/figures) · [Colab 实际运行输出](https://colab.research.google.com/drive/1lM6MOL4k6dVG0XV5aD0ndgbvo0CybiN5#scrollTo=vhnUdl1zEIyG)

[Colab 归档索引](docs/colab_archive.md)列出原始 Perl 评测日志、四组检查点、40 个 `.pl` 布局及两次运行的源码和输出。 [Colab 导出 Notebook](notebooks/colab_runs) · [GitHub Release](https://github.com/Motosuko/project7-flowmatching-placement/releases/tag/project7-colab-archive)

## v1 本地 CPU 复现

使用 Python 3.10+ 和 Perl。在 Windows 上，可将 Git for Windows 自带的 Perl 加入 PATH。运行以下命令会先做烟雾测试，再准备八个电路并执行完整实验。

```bash
python -m pip install -r requirements_colab.txt
perl -v
python -m scripts.smoke_test
python -m scripts.prepare_ispd --benchmark all --work_dir work
python -m scripts.run_experiments --work_dir work --device cpu
```

单电路验证可把数据准备的 `--benchmark` 改为 `adaptec1`，并给实验命令加上 `--designs adaptec1 --run-name adaptec1`。运行产物写入 `work/`。布局算法位于 [src/](src)，入口位于 [scripts/](scripts)，早期本地和 Colab 单电路记录见 [adaptec1.csv](results/adaptec1.csv)。

## v1 Colab CPU 复现

在 Colab 打开 [全量实验 Notebook](notebooks/Project7_Colab_Experiments.ipynb) 或 [单电路 Notebook](notebooks/Project7_Colab_Pipeline.ipynb)，选择 CPU 运行时并按顺序执行。两个 Notebook 均嵌入项目源码。需要持久化运行日志和检查点时，将 `USE_DRIVE` 设为 `True` 并挂载 Google Drive。 [Colab 配置与参数](colab.md) · [运行产物索引](docs/project7_run_handoff.md)

ISPD 数据和 Perl 工具由准备脚本从官方站点下载。 [ISPD 2005 数据](https://www.ispd.cc/contests/05/contest.htm) · [官方评测工具](https://www.ispd.cc/contests/06/contest.html)
