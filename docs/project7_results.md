# Project 7 实验结果

在 Colab CPU 上完成四组各 300 步训练。八个 ISPD 2005 电路各有一个随机基线和四个模型布局，40 个布局均通过原版 ISPD Perl 合法性检查，并取得官方 HPWL 和目标密度 0.60 的评测结果。全部使用同一 CPU 行合法化协议，未使用分析式全局布局。 [官方评测规则](https://www.ispd.cc/contests/06/contest.html)

| 模型 | 原始 HPWL 优于随机基线的电路数 | 原始 HPWL 变化 | 密度调整后 HPWL 变化 |
| --- | ---: | ---: | ---: |
| Small / Pure | 8 / 8 | −26.92% | −16.67% |
| Small / Hybrid | 8 / 8 | −25.51% | −18.11% |
| GAT-only / Hybrid | 8 / 8 | −18.38% | −12.98% |
| Medium / Hybrid | 8 / 8 | −28.25% | −19.00% |

百分比是各电路相对随机基线的配对几何平均变化。密度调整使用官方公式 `HPWL × (1 + scaled overflow / 100)`。Medium / Hybrid 在两种指标上取得最大的平均降幅。Small / Pure 的原始 HPWL 优于 Small / Hybrid，加入密度惩罚后两者顺序反转。相同混合网训练下，移除全局注意力后两种指标的收益都减小。 [逐项官方数据](../results/official_ablation.csv) · [配对汇总](../results/ablation_summary.csv)

实验为单随机种子。为并行处理最大电路，`bigblue3` 使用另一 Colab CPU 会话训练的同配置模型。两边记录到五位小数的训练损失一致，权重哈希不同，每个电路内部的五项比较均使用同一会话。合成参考诊断使用自建 PEKO 风格保留集，覆盖已知最优的短网场景和构造上界的混合网场景。 [合成参考诊断](../results/synthetic_reference.csv) · [网表分布统计](../results/netlist_shift.csv)

## 数据与图

- [八电路逐布局整合表](../results/placement_scores.csv) 将两次 Colab 会话的 40 条官方评分统一为一张表，包含原始 HPWL、scaled overflow、密度调整后的 HPWL，以及相对同电路随机基线的两项百分比变化。百分比为负表示改善。早期 [adaptec1 验证](../results/adaptec1.csv) 使用不同配置，作为独立复现记录。
- [Colab 结果副本](https://colab.research.google.com/drive/1lM6MOL4k6dVG0XV5aD0ndgbvo0CybiN5#scrollTo=vhnUdl1zEIyG) 已保存评分表、HPWL 热图、训练曲线、布局演化、密度图与合成参考图。
- 本地可导出 [原始 HPWL 热图 PDF](../results/figures/official_hpwl.pdf)、[密度调整热图 PDF](../results/figures/density_adjusted_hpwl.pdf)、[训练曲线 PDF](../results/figures/training.pdf) 和 [合成参考 PDF](../results/figures/synthetic_reference.pdf)。
- [adaptec1 布局演化](../results/figures/placement_evolution.png)和[合法化前后密度图](../results/figures/placement_density.png)取自原 Colab 完整 ZIP。密度图是绘图诊断，逐布局评分使用官方 Perl 密度评估。 [布局演化 PDF](../results/figures/placement_evolution.pdf) · [密度图 PDF](../results/figures/placement_density.pdf)
- Colab 归档中的原版 `summary.csv` 及 40 个逐项 `metrics.json` 已与仓库评分交叉核对。原版总表附运行耗时、合法化坐标移动和评估窗口等字段。 [Colab 原始总表](../results/colab/summary.csv) · [完整归档索引](colab_archive.md)
