# v2 Phase 3 加权展开与 XDP 式局部布局

Random 与 Flow 共用 K=512 粗图、四个初值、粗图评分、三轮加权展开、CPU 合法化及详细布局。两组使用种子 7。Flow 使用 Phase 2 L4 的 140 步吞吐复测 `best.pt` 检查点，采样采用 24 步引导 Euler。Random 从相同的四个初始坐标直接选粗图分数最低者。两组的分析式全局布局调用次数均为零。 [Phase 2 报告](v2_phase2.md)

## 实现

- **三轮加权展开**使用 L4 上的 `index_add_` 做节点到超网、超网到节点两次归约。每条保留网以 $w_e/(d_e-1)$ 加权，更新排除当前引脚，计入各引脚偏移。高连通的每簇前约 10% 单元保留在锚点附近，其余单元向邻接引脚及簇中心松弛。每轮限制最大偏移及边界。超过 64 引脚的网跳过展开阶段，官方评测使用完整原网表。 [实现](../src/uncluster/weighted.py)
- **宏 LG**先复用固定障碍物和多行跨度预约，再针对已有的合法行分配建立稀疏水平约束图。LP 最小化 X 位移。在站点网格上，先沿约束图反向收紧最晚起点，再正向修复取整后可能出现的相邻宏间距冲突。宏的 Y 决策来自先前的行预约。 [LP 与预约接口](../src/eval/xdp.py)
- **标准单元 LG**在 C++17 内核的邻近子行窗口内用线长增量提示和位移选段。先预约连续站点容量，再于同一子行内装填。候选窗口拥塞时扩展行搜索，若原生内核无法安置则执行原有合法化并记录回退状态。 [C++17 实现](../src/eval/xdp_kernels.cpp)
- **详细布局**在单行 3 单元滑窗内尝试排列且保留原窗口边界，最后一轮测试相邻行同尺寸交换。对涉及的网使用完整的受影响引脚外包框评估局部 HPWL，并加入轻量的中心面积 bin 溢出代理目标。与超过 64 引脚的网相连的详细布局窗口跳过。官方密度溢出单独由 Perl 脚本计算。 [XDP 论文](https://doi.org/10.1109/TCAD.2008.925792) · [官方评测工具](https://www.ispd.cc/contests/06/contest.html)

## 复现

使用有 L4、Perl、`g++` 和 Python 依赖的 Colab 运行时。准备好的 Phase 2 检查点 SHA-256 为 `db804f756bc71a42fc1c6c1d1605ea289b509479965e31ecb2f802c122b85404`。

```bash
python -m pip install -r requirements_colab.txt
python -m pip install mtkahypar==1.7.1
python -m scripts.run_phase3 --work_dir work --device cuda \
  --checkpoint results/v2_l4/phase2/l4/throughput-best.pt \
  --designs adaptec1 bigblue3
```

每一阶段写出一份 Bookshelf 布局，先检查行几何，再运行三个官方 Perl 工具。`.pl` 保留全部固定对象原始文本行。汇总记录阶段设置、原始 HPWL、Scaled Overflow、密度调整 HPWL、采样、展开、LG、DP、写盘及评分耗时。布局时间为采样、展开与相应 LG/DP 的总和。共享准备工作、几何校验、写盘和 Perl 评分单独执行。 [执行脚本](../scripts/run_phase3.py)

本地验证覆盖 v1 冒烟入口、加权展开及半站点宏取整。半站点用例包含两个相邻的奇数宽度宏，独立取整会缩短其法定间距，修复后的布局保留间距与固定障碍物位置。adaptec1 上用同一 v1 提案对照重构前后的合法化坐标，结果逐元素一致。

## Colab L4 官方结果

通过官方 Colab MCP 在 NVIDIA L4 运行，目标密度为 0.60。8 份布局的官方合法性错误计数均为零，分析式全局布局调用次数均为零。逐字节核对每份布局的固定对象原始行，adaptec1 每份 543 行，bigblue3 每份 1,293 行。HPWL 保留原始 Bookshelf 坐标单位。调整后 HPWL 为 `HPWL × (1 + Scaled Overflow / 100)`，表中四舍五入至整数。 [Colab MCP 文档](https://developers.google.com/colab/api/reference/mcp)

| 电路 | 初始化 | 阶段 | 官方合法性 | HPWL | Scaled Overflow | 调整后 HPWL | 布局时间（秒） | Perl 评分（秒） |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| adaptec1 | Random | LG-only | 通过 | 635,685,603 | 33.704% | 849,939,640 | 1.27 | 22.13 |
| adaptec1 | Random | LG+DP | 通过 | 626,854,647 | 33.665% | 837,884,411 | 1.85 | 22.00 |
| adaptec1 | Flow | LG-only | 通过 | 700,021,623 | 39.344% | 975,439,845 | 3.05 | 22.14 |
| adaptec1 | Flow | LG+DP | 通过 | 691,166,941 | 39.302% | 962,810,665 | 3.64 | 22.41 |
| bigblue3 | Random | LG-only | 通过 | 5,281,778,398 | 41.000% | 7,447,332,260 | 4.94 | 168.71 |
| bigblue3 | Random | LG+DP | 通过 | 5,240,248,388 | 40.993% | 7,388,382,990 | 7.38 | 168.36 |
| bigblue3 | Flow | LG-only | 通过 | 6,342,778,212 | 49.736% | 9,497,417,880 | 12.94 | 167.69 |
| bigblue3 | Flow | LG+DP | 通过 | 6,300,490,478 | 49.719% | 9,433,036,442 | 15.45 | 168.68 |

| 电路 | 初始化 | 采样（秒） | 三轮展开（秒） | LG（秒） | DP（秒） | DP 后 HPWL 变化 | DP 后溢出变化（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptec1 | Random | 0.055 | 0.089 | 1.121 | 0.588 | −1.39% | −0.0395 |
| adaptec1 | Flow | 1.896 | 0.011 | 1.144 | 0.590 | −1.26% | −0.0421 |
| bigblue3 | Random | 0.041 | 0.100 | 4.798 | 2.436 | −0.79% | −0.0075 |
| bigblue3 | Flow | 2.693 | 0.043 | 10.207 | 2.510 | −0.67% | −0.0168 |

DP 在四组配对实验中均降低原始 HPWL 和 Scaled Overflow，线长收益为 0.67%–1.39%。bigblue3 含 2,485 个可移动宏，两种初始化的最终结果均采用水平约束 LP 和站点修复。初次 Random 测试触发了宏 LP 的站点校验回退，修正后重新跑了 bigblue3 的 Random 与 Flow 两组。布局阶段的设计准备在 adaptec1 耗时 69.92 秒，在复用缓存的 bigblue3 重测耗时 15.93 秒，两项均在计时表之外。

在共同的 LG+DP 流程下，Flow 的原始 HPWL 在 adaptec1 和 bigblue3 上分别比 Random 高 10.26% 和 20.23%，溢出高 5.64 和 8.73 个百分点。粗图代理分数在两电路上均下降，但细图的官方评分均恶化。这两电路、单种子的结果表明，本次实验中的粗图代理分数未能选出细图 HPWL 更低的方案。

本地实验目录为 `work/experiments/v2_l4/phase3/`。其中 `summary.csv` 保留原始精度，`protocol.json` 记录运行配置，`phase3-metrics.zip` 收录逐阶段指标，`adaptec1-phase3.zip` 和 `bigblue3-phase3.zip` 收录全部八份 `.pl` 与原始 Perl 日志，`export.log` 保存固定对象核对和归档 SHA-256。
