# Project 7 Colab 续接记录

本轮已完成。已核实 40/40 合法布局、HPWL 和密度，完整 Colab 副本已保存。以下保留评测分批过程和运行路径，便于追溯。 [完整报告](project7_results.md) · [已保存的 Colab 副本](https://colab.research.google.com/drive/1lM6MOL4k6dVG0XV5aD0ndgbvo0CybiN5#scrollTo=vhnUdl1zEIyG)

两台原运行时中的项目生成文件及四份 Colab Notebook 已另行导出。 [GitHub 归档索引](colab_archive.md)

## 已完成

四组配置已各训练 300 步，种子为 7。两套 CPU 会话的打印损失一致，模型权重 SHA256 不同。每个电路内部的随机基线和四组模型使用同一会话、同一合法化与评测协议。汇总时保留会话来源。

[四组训练记录](../results/ablation_training.csv) · [合成参考结果](../results/synthetic_reference.csv) · [八电路网表统计](../results/netlist_shift.csv) · [可重新上传的实验 Notebook](../notebooks/Project7_Colab_Experiments.ipynb)

## 两批任务

| 会话 | 电路 | 最后一次已核实状态 |
| --- | --- | --- |
| [主 Colab](https://colab.research.google.com/drive/1N6x04HGCk7Z2vdQvR3z7lUD8gqVmR_-P) | adaptec1–4、bigblue1–2、bigblue4 | 七个电路的 35 个布局全部通过官方检查。主运行时已生成完整 ZIP。 |
| [并行 Colab](https://colab.research.google.com/drive/19l62QIXnehB8Y9FuBEDrnfc_o_1soSjJ) | bigblue3 | 五个布局均已得到合法性、HPWL 和密度结果。分批 ZIP 已打包，五条指标已合并进主运行目录。 |

[官方评分表](../results/official_ablation.csv) 已保存 40 条合法的官方评分。主 Notebook 的最终单元已重建八电路的结果与图。

两套运行目录都是各自 VM 的 `/content/project7_flowplace/experiments/ablation-v1`。每个公式化结果写到 `reports/<circuit>/<method>/metrics.json`，旁边有原版 Perl 的合法性、HPWL 和密度日志。临时文件在运行时结束后会消失，因此先提取或保存结果再释放运行时。

## 续接顺序

1. 主 Notebook 的长评测单元已经在完成前六个电路后结束。bigblue4 从主运行时的「终端」独立启动，日志是 `/content/project7_primary_bigblue4.log`。重新执行主 Notebook 最后现有的审计单元，可从已完成的 bigblue4 逐项 JSON 读取 `LARGE_DATA`。
2. 并行 Notebook 已保存 bigblue3 的独立报告及 ZIP，并将五条官方记录和全部 25 个原始日志及指标文件归齐到主运行目录。
3. 主 Notebook 中的 `Project7_Report_sources.zip` 已解包，具备合成参考诊断与最新汇总绘图。bigblue4 完成后，通过 `scripts.run_experiments.write_report(root, DESIGNS, METHODS)` 从逐项文件重建八电路 CSV，再运行 `--stage report`。确认 40/40 合法且带官方 HPWL，另统计密度失败状态。
4. 导出八电路 CSV、原始与密度调整后的相对 HPWL 图、验证曲线、`adaptec1` 五时点演化和密度图、合成参考图。云端前一份 ZIP 是部分结果，最终单元将写入 `/content/Project7_Official_Complete.zip`。如果原 Notebook 仍发生 Drive 版本冲突，从页面保存一份包含最终输出的副本，保留原版。使用原始 HPWL 与密度调整指标各自的八电路配对几何平均值。

实际运行使用项目内置 CPU 行合法化，不执行全局布局；HPWL、重叠和目标密度由原版 ISPD Perl 脚本评测。目标密度为 0.60。额外参考诊断使用自建 PEKO 风格合成保留集。 [官方评测工具](https://www.ispd.cc/contests/06/contest.html)
