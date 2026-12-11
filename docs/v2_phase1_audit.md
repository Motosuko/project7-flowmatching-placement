# v2 架构审计与接口设计

本轮依据 `task_opt.md` 完成 Phase 1。基线是仓库现有的 CPU 实验和后续 T4 复验。下文把可复现的事实、设计约束和性能目标分别落到具体接口及测试上。

## 现状核对

| 模块 | 现有实现 | v2 设计依据 |
| --- | --- | --- |
| 数据 | `generate()` 构造 9–14 格的二维图，短边和可选长边均为二引脚 | 实际 ISPD 数据含多引脚网。新语料需要保存结点尺寸、固定矩形、各网度数、有效空间及参考布局类型 |
| 聚类 | `cluster_design()` 用 RCM 排序与面积切分，分别处理标准单元和多行宏，粗网合并后保留最多 4,096 条 | 用分组边界、面积平衡、割网、峰值内存和最终合法 HPWL 验证新的分区器 |
| 训练与采样 | `PlacementFlow` 单图前向已有 SDPA。训练已有 CUDA BF16/FP16 检测、GradScaler、梯度裁剪、余弦学习率和断点恢复。Euler 已支持终点估计上的平滑线长及矩形排斥引导 | 增量集中在图批处理、验证与 checkpoint 兼容、EMA、warmup，以及对现有引导的定量消融 |
| 展开 | `expand()` 采用确定性随机抖动，输出物理左下角坐标 | 在相同粗图与种子下对照稀疏引脚加权松弛，再用同一 LG 评判收益 |
| 合法化 | `legalize()` 先扣除固定矩形并处理可移动多行宏，然后在实际子行内预留和打包普通单元 | XDP 增量应可回退，并且最终用独立检查器验证行、站点、重叠及固定坐标 |
| PEKO-MS | `evaluate_peko.py` 已读参考坐标、锁定固定对象，按真实行几何验合法性，并用原 Perl 脚本复算 HPWL | 将新语料模型并入同一协议，密度指标标注实现和分母 |

[聚类](../src/bookshelf/cluster.py) · [数据生成](../src/data/gen_synth.py) · [Flow Matching](../src/models/flow_matching.py) · [展开](../src/uncluster/expand.py) · [合法化](../src/eval/legalize.py) · [PEKO-MS 评测](../scripts/evaluate_peko.py)

## 数据、分区与批训练

1. **严格最优的 PEKO 子集。** 等尺寸标准单元放在互异的格点上，每条网在各参与单元上有一个中心引脚。对 $p$ 个引脚，整数外包框的边跨距 $a,b$ 应满足 $(a+1)(b+1) ≥ p$。以满足该条件的最小物理半周长为每条网的下界。仅当参考布局在每条计分网都达到下界时才标为 `proven_optimal`。异质尺寸、宏、空白和引脚偏移可进入 PEKU/Hybrid，其可行参考标为 `feasible_upper_bound`。给 PEKO 与 PEKU 做共享底图的配对诊断时，共用满足证明条件的均匀几何。异质尺寸诊断使用真实尺寸约束合法化，中心线性分配用于等尺寸格点。
2. **检查实际分布。** 18×18–36×36 是网格采样范围，扣除宏和留白后的活跃节点数需实测。以 18×18 的区域为例，先去掉 50% 宏面积，再留出剩余区域的 45%，容量仅约 89 个单位格点。因此位置生成后检查尺寸、可用面积、占用和节点数，裁剪不可行组合。用训练/验证/测试的独立底图 ID，PEKU 追加长网比例按实际接受的边数统计。网度截断在 20 可以作为训练近似，须同时报告 ISPD 高扇出尾部保留了多少网、权重和引脚。
3. **分区和缓存。** 默认 `512 + 128 + 128 + 256 = 1024` 分别分配给标准单元簇、多行宏簇、独立固定宏和固定空间锚点。标准单元升到 1,024 组时完整预算上界为 1,536，显式提高 `max_nodes`，并纳入单独的显存测试。Mt-KaHyPar 作为可选确定性后端，固定版本、种子和线程数。先保留 RCM 作对照及兼容回退，重边算法等独立验证后再增加。对大电路用分块、稀疏关联来生成粗网，避免为每条原网无条件分配长位图。缓存键包含输入摘要、划分器与版本、所有分组预算、种子和特征版本。缓存留存固定坐标和映射，排除可移动参考坐标。
4. **批训练接口。** 单图字段继续提供 `node_feat[V,F]`、`movable_mask[V]`、`fixed_xy[V,2]`、`pin_node[P]`、`pin_net[P]`、`net_degree[E]`、`net_weight[E]`。批图增加 `graph_ptr[B+1]` 和 `net_ptr[B+1]`，按偏移合并关联索引。`t[B]` 广播到各图的节点，MSE 对有效可移动节点按图归一化后平均。全局注意力按近似结点数分桶，打包为 `[B,H,Vmax,D]`。用 SDPA 的布尔有效 key 掩码并裁掉填充 query。SDPA 的 True 表示参与注意力。避免将全批节点拼成巨型块对角矩阵。即使按图分桶，16 图、4 头、1,024 节点的 BF16 稠密分数也有 128 MiB，尚未计入反传或中间量。L4 上测实际选择的内核、峰值显存和 graphs/s，从可控小批量再升到 16/32。
5. **训练与推理。** 使用版本化配置和新缓存名。训练保存参数、EMA、优化器、步数、采样 RNG 和验证口径，先测连续训练与重载的一致性。Euler 和显式梯形 Heun 按相同向量场调用数比较。显式梯形 Heun 与显式中点法是两个不同的 RK2 变体。每次采样维持固定锚点，四初值先报告粗图择优是否改善合法化后的整板评分。引导可作为粗图采样消融，实验标签写明梯度项及执行步数。全局布局器调用数保持为零。训练步数和防塌缩目标由留出集和密度结果决定。

[PEKO 构造论文](https://www.cecs.uci.edu/~papers/compendium94-03/papers/2003/aspdac03/pdffiles/07b_1.pdf) · [Mt-KaHyPar](https://github.com/kahypar/mt-kahypar) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [NVIDIA L4 规格](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=40)

## 稀疏展开和 XDP 后端

展开器保留同一物理坐标契约，新增可选 `weighted3`。预先缓存保留网的 pin-owner 和 pin-net 投影。每轮做 pin→net→cell 两次归约，以 leave-one-out 均值排除当前引脚，并用单元中心相对引脚的偏移转换回目标单元中心。固定引脚参与累积，固定坐标从原输入直接保留。按簇稳定选高连通锚点、允许确定性微扰、限制每轮位移。对放置坐标使用 FP32 或更高精度。分别计准备、H2D、三轮核、D2H 和峰值内存，5 秒是待实测的 bigblue4 指标。

**选择 C++17 CPU 内核。** Colab 用 `g++` 编译到 `work_dir` 的缓存，Python 通过 `ctypes` 传连续数组。SciPy 处理稀疏宏约束和 HiGHS，C++ 处理标准单元候选和保持合法性的 DP。Windows 使用现有 Python 路径运行 v1 测试。在 1 万、10 万和完整电路上测量运行时间与内存，另计冷编译时间。实现记录采用的稀疏约束、轮廓表示和搜索窗口。

- 宏图用稀疏邻接与边界限制，检查 DAG、最长路径和翻转后的可行性。SciPy 最大流要求整数容量，按误差预算缩放；不可割边以高于所有有限割容量总和的有限整数表示，预检溢出。LP 连续坐标完成行和站点修复并复检。发现不可行时运行现有障碍物感知法，任何失败如实归档。
- 标准单元 LG 以实际子行的剩余容量和站点为硬约束，在局部窗口中计算去重关联网上的线长变化与位移。拥塞重分配后需重新验证容量与行几何。DP 第一版先在单行小窗口内验证交换和空白分配，再启用跨行窗口，逐步锁定尺寸及占用。局部密度作为可记录的代理目标，最终以官方评测为准。
- ISPD 2005 的每份 `LG-only` 和 `LG+DP` 都运行原版 Perl 三项检查。Random 与 Flow 使用相同 LG/DP 参数。PEKO-MS 的 8 个归档均为行高、位宽和间距 32。原版检查器初始化行高 12，且用站点数充当 X 方向物理宽度。PEKO-MS 合法性继续用行几何验证、HPWL 用原版 Perl，复算参考与模型采用同一坐标口径。如增加密度，先在可比的 12 行高电路上与官方脚本校准，并在表中标明 `geometry-adapted` 及各电路目标密度。

[XDP 期刊论文](https://doi.org/10.1109/TCAD.2008.925792) · [SciPy 最大流接口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.maximum_flow.html) · [PEKO-MS 档案](https://github.com/jshinnerl/pekoMS_2006_book) · [ISPD 官方评测](https://www.ispd.cc/contests/06/contest.html)

## 兼容和验证门槛

- 通过新入口显式选择 v2。将语料、配置、日志、缓存和 checkpoint 放入 `work_dir/experiments/v2_l4/`，沿用现有 `--run-name` 拼写。v1 工件作为基线输入。v2 checkpoint 校验版本、语料摘要、种子和模型形状，再允许恢复。
- Phase 2 先做小语料完整性、逐网下界、固定锚点保持、批图隔离和恢复一致性测试。L4 冒烟记录设备、精度、有效 batch、峰值显存和 graphs/s，再确定正式训练预算。
- Phase 3 对 adaptec1 和 bigblue3 验证无重叠、站点与固定对象原文，报告 Random 与 Flow 两套 LG/DP 评分。随后测 bigblue4 以核对 5 秒展开和 120 秒 LG+DP 目标。将 `K=512` 与新训练单独切换为两个对照，以免联合改动掩盖各自贡献。其它环节固定上游 checkpoint、种子和下游预算。
- Phase 4 跑三种训练语料和四级留出集。公布所有尝试的合法性通过率与失败原因。汇报按设计和种子配对后的原始 HPWL、溢出、密度修正 HPWL 及阶段时间，再更新 Notebook 和文档。

## Phase 1 验证记录

- `python -B -m scripts.smoke_test` 通过。已归档的 40 条初始 ISPD、44 条补充 ISPD 以及 24 条 PEKO-MS 结果均核对了记录数与合法性标记。
- 官方 bigblue3 实际解析得到 1,096,812 个对象、行高 12 和 2,485 个可移动多行对象。
- CPU 用两张不同长度的小图做了 SDPA 张量原型。带掩码的批处理输出与逐图调用一致，改变第二张图的输入值后第一张图输出一致。
- 用唯一可见的 Google Cloud 配额项目恢复了官方 MCP。Colab API 的启用操作完成，授权 `list_runtimes` 返回 HTTP 200，活动运行时数为 0。
- 规格查询最初在 MCP 返回 403，官方 REST 返回 200。最终重试时，MCP 的 `list_runtime_specs` 也返回 HTTP 200，且 `VARIANT_GPU / L4 / SHAPE_STANDARD` 显示有资格。L4 实际分配与性能将在 GPU 冒烟阶段验证。
