# Project 7 Colab 归档

归档保留主 CPU 会话和独立的 bigblue3 CPU 会话的项目源码、检查点、评测日志、指标和绘图数据。两次运行的原始文件按会话保留，跨八电路的比较使用统一结果表。 [下载归档](https://github.com/Motosuko/project7-flowmatching-placement/releases/tag/project7-colab-archive) · [附件大小及 SHA-256](../results/colab/release_assets.csv) · [整合结果](../results/placement_scores.csv)

| 附件 | 内容 |
| --- | --- |
| `Project7_Official_Complete.zip` | 原始完整评分、四组模型检查点、40 项评测日志与指标、六套 PNG/PDF 图和绘图数据。 |
| `Project7_Runtime_Primary.zip` | 主会话项目目录的快照，含训练、单电路验证与批量实验产物。 |
| `Project7_Runtime_Parallel.zip` | 并行会话项目目录的快照，含独立训练的检查点、bigblue3 输出及当时的源码。 |
| `Project7_Placements_<design>.zip` | 每个 ISPD 2005 电路的五份官方评测输入布局及逐文件 SHA-256。 |
| `Project7_Official_Experiments.zip`、`Project7_BigBlue_Results.zip` | 在整合前由两个运行时分别生成的结果包。 |
| `Project7_Report_sources.zip`、`Project7_BigBlue_sources.zip` | 当时上传到 Colab 的源码包。 |
| `Project7_CPU_results.zip`、`project7_primary_bigblue4.log` | 早期 CPU 验证和 bigblue4 补跑记录。 |
| `Project7_Colab_Notebooks.zip` | 四份直接从 Colab 下载的 Notebook，包括带原始表格和内嵌图的完整运行结果。 |

八个布局包各包含 `placements/<design>/` 下的随机基线和四组模型 `.pl`。运行时快照把这批布局放在单独的下载包中。ISPD 输入数据和评测工具通过项目准备脚本获取。 [下载与运行说明](../README.md#本地-cpu-复现)

评分核对以 Colab 的原始指标为依据。`bigblue3` 的五个布局来自并行会话，其余七个电路由主会话评估。每个电路的模型与随机基线始终配对在同一会话。 [原始总表](../results/colab/summary.csv) · [实验协议](../results/colab/protocol.json) · [会话来源](../results/colab/replica_sources.json)

## Colab Notebook

- [完整结果](../notebooks/colab_runs/Project7_Colab_Official_Results.ipynb)保留最终表格和十个内嵌图输出。
- [主实验](../notebooks/colab_runs/Project7_Colab_Experiments.ipynb)和[单电路验证](../notebooks/colab_runs/Project7_Colab_Pipeline.ipynb)保留原运行输出。
- [bigblue3 Notebook](../notebooks/colab_runs/Project7_BigBlue_Official.ipynb)是 Colab 保存的源码版本。该文件的运行输出区为空，bigblue3 的实际输出随并行会话归档。
