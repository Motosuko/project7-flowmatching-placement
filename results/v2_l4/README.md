# Phase 2–4 归档清单

从仓库根目录运行 `sha256sum -c results/v2_l4/SHA256SUMS` 校验归档。三阶段可在 [Colab Notebook](../../notebooks/Project7_Colab_L4_v2.ipynb) 中查看、重跑或重绘。 [复现命令](../../README.md#复现-v2)

| 阶段 | 原始记录 | 检查点与可复用工件 |
| --- | --- | --- |
| Phase 2 | [CPU 计时、粗图与采样结果](phase2/cpu) · [L4 BF16 计时与冒烟记录](phase2/l4) · [吞吐图](phase2/phase2_throughput.png) | [Phase 3 使用的 140 步 L4 权重](phase2/l4/throughput-best.pt) · [CPU 候选张量](phase2/diagnostics) · [源码快照](phase2/source.zip) |
| Phase 3 | [八份官方评分](phase3/summary.csv) · [运行日志](phase3/phase3.log) · [参数](phase3/protocol.json) · [评分图](phase3/phase3_official_scores.png) | [adaptec1 布局与原始 Perl 输出](phase3/adaptec1-phase3.zip) · [bigblue3 布局与原始 Perl 输出](phase3/bigblue3-phase3.zip) · [指标归档](phase3/phase3-metrics.zip) · [源码快照](phase3/source.zip) |
| Phase 4 | [逐阶段数据](phase4/stage_results.csv) · [四候选数据](phase4/candidates.csv) · [配对诊断](phase4/by_stage_pairs.csv) · [Perl 审计](phase4/perl_audit.csv) · [阶段图](phase4/phase4_stage_comparison.png) | [九个模型的 best/latest 权重](phase4/phase4-checkpoints.zip) · [实验元数据、指标和逐条 Perl 日志](phase4/phase4-metrics.zip) · [可直接阅读的运行日志](phase4/runtime) · [源码快照](phase4/source.zip) |

`source.zip` 为各次运行保留下来的代码快照。分支根目录的 `src/` 和 `scripts/` 是当前整合后的复现入口。Phase 2 的原始训练日志为结构化计时、吞吐和验证损失 JSON。Phase 4 的运行时回收导致原始 `.pl` 缺失，日志和全部阶段指标由已校验的快照恢复。ISPD 与 PEKO-MS 的输入由准备脚本按需下载。
