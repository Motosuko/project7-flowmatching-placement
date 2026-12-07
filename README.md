# Project 7 · Flow Matching 标准单元布局

**English technical report** · [Read online](docs/placement_report.md) · [Download PDF](output/pdf/placement_report.pdf)

**Supplementary experiments** · [Published placer comparison](results/published_placer_comparison.csv) · [PEKO-MS and multi-seed results](results/followup) · [Follow-up protocol](docs/followup_protocol.md)

本项目在 Colab CPU 上复现了一条低算力的标准单元布局流程。模型在合成网表上学习条件流，将随机坐标积分为簇级布局，再展开到单元并执行 CPU 行合法化。在八个 ISPD 2005 电路上，用同一合法化流程对比四组模型与随机基线。 [课程原题](docs/project_brief.md) · [方法论](docs/methodology.md)

## 实验结果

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

## 本地 CPU 复现

使用 Python 3.10+ 和 Perl。在 Windows 上，可将 Git for Windows 自带的 Perl 加入 PATH。运行以下命令会先做烟雾测试，再准备八个电路并执行完整实验。

```bash
python -m pip install -r requirements_colab.txt
perl -v
python -m scripts.smoke_test
python -m scripts.prepare_ispd --benchmark all --work_dir work
python -m scripts.run_experiments --work_dir work --device cpu
```

单电路验证可把数据准备的 `--benchmark` 改为 `adaptec1`，并给实验命令加上 `--designs adaptec1 --run-name adaptec1`。运行产物写入 `work/`。布局算法位于 [src/](src)，入口位于 [scripts/](scripts)，早期本地和 Colab 单电路记录见 [adaptec1.csv](results/adaptec1.csv)。

## Colab CPU 复现

在 Colab 打开 [全量实验 Notebook](notebooks/Project7_Colab_Experiments.ipynb) 或 [单电路 Notebook](notebooks/Project7_Colab_Pipeline.ipynb)，选择 CPU 运行时并按顺序执行。两个 Notebook 均嵌入项目源码。需要持久化运行日志和检查点时，将 `USE_DRIVE` 设为 `True` 并挂载 Google Drive。 [Colab 配置与参数](colab.md) · [运行产物索引](docs/project7_run_handoff.md)

ISPD 数据和 Perl 工具由准备脚本从官方站点下载。 [ISPD 2005 数据](https://www.ispd.cc/contests/05/contest.htm) · [官方评测工具](https://www.ispd.cc/contests/06/contest.html)
