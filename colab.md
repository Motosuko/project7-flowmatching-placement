# Phase 1 核对结果

以下核对结果用于当前配置。后文保留原方案，供后续选择实验与消融项。

| 原方案涉及的事项 | 核对结果与本项目的配置 |
| --- | --- |
| ISPD 2005 文件与固定对象 | 官方包内的 Bookshelf 成员还需要解一层 `.gz`。抽查原文件，`bigblue2` 有 23,084 个固定对象，`bigblue4` 有 8,170 个，`bigblue3` 有 1,293 个固定对象与 2,485 个超过 12 个单位行高的可移动对象。`bigblue2`、`bigblue3`、`bigblue4` 都有多种 `SubrowOrigin`，站点间距为 1，应按实际子行范围判断能否落位。[ISPD 2005 下载页](https://www.ispd.cc/contests/05/contest.htm) |
| 官方评测 | 已获取 ISPD 2006 的三个 Perl 脚本。`check_legality.pl` 发现固定对象移动后仍可返回 0，需读 `legality.error` 及错误计数。原版密度脚本在零溢出 bin 时可能除以零，需记录工具状态并处理这一边界。密度是指定目标值下的独立诊断。 [ISPD 2006 评测说明](https://www.ispd.cc/contests/06/contest.html) |
| DREAMPlace 纯合法化 | `gpu=0`、`global_place_flag=0`、`legalize_flag=1`、`detailed_place_flag=0`、`enable_fillers=0` 固化在模板中。使用 CPU 原生编译，首次运行前检查扩展能否导入。DREAMPlace 将输出命名为 `*.gp.pl`，实际阶段以配置和运行日志为准。 [DREAMPlace 4.2.1 Placer](https://github.com/limbo018/DREAMPlace/blob/4.2.1/dreamplace/Placer.py) · [阶段开关](https://github.com/limbo018/DREAMPlace/blob/4.2.1/dreamplace/NonLinearPlace.py) |
| T4 与 L4 | `is_bf16_supported()` 默认含模拟支持，训练时应使用 `including_emulation=False`。原生 BF16 可用时用 BF16，T4 用 FP16 和 GradScaler，CPU 用 FP32。直接用 PyTorch SDPA，由 PyTorch 选择可用内核。 [PyTorch BF16](https://docs.pytorch.org/docs/main/generated/torch.cuda.is_bf16_supported.html) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention) |
| FlowPlace、PEKO 与 PEKO-MS | FlowPlace 的公开流程生成宏位置，再交给 DREAMPlace 放置标准单元。PEKO-MS 发布为约 310 MB 的分卷归档，比较时报告 `HPWL / HPWL_ref`，并记录参考布局的来源和性质。首轮用小规模可证明最优的 PEKO 风格合成集跑通。 [FlowPlace](https://github.com/lamda-bbo/flowplace#global-placement) · [PEKO-MS](https://github.com/jshinnerl/pekoMS_2006_book) |
| 工作量与算力 | 首轮只准备 `adaptec1`，训练目标配置为轻量稀疏超图消息传递加一层全局注意力。展开先用簇中心和确定性小扰动。Xplace、mtKaHyPar、AMG、引导、多随机种子、DP 和四组消融可以在首轮指标出来后单独启用。 [接口与实验配置](docs/project7_contract.md) |

本地已验证八个电路的下载、内外层解压、`.aux` 引用和缓存复用。已运行 CPU SDPA 前后向，并用三对象小样例验证三份官方评测脚本。Colab 中的 DREAMPlace 原生构建与真实电路合法化待实际运行验证。

# 原方案

## 任务目标
请帮我新建一个完整、模块化、可直接部署在 **Google Colab（单卡 T4 16GB / L4 24GB）** 上运行的机器学习 EDA 项目：`project7-flowplace`（Standard-Cell Placement with Flow Matching）。

核心技术路线采用 **Cluster-FlowPlace**：基于条件流匹配（Conditional Flow Matching）在超图聚类后的粗粒度网表上学习全局布局，推理期使用轻量物理势能引导与 GPU 稀疏 AMG 反聚类插值还原标准单元坐标，最后通过关闭全局布局（GP=0）的纯合法化器与 ISPD 2006 官方脚本评测全部 8 个 ISPD 2005 电路（adaptec1–4, bigblue1–4）及 8 个 PEKO-MS 诊断电路。

---

## 一、Colab 运行环境硬约束（必须严格遵守）
1. **严禁使用 Docker**：Google Colab 不支持 Docker 守护进程。请勿在任何脚本或 Notebook 中写入 `docker pull` / `docker run`。合法化器（DREAMPlace 或 Xplace）必须通过 Colab 原生环境安装/编译脚本部署，并保留清晰的外部合法化接口。
2. **Google Drive 持久化与断点续训**：所有数据缓存、模型权重（`.pt`）、输出 `.pl` 文件与评测日志均通过 `--work_dir` 参数统一管理（Notebook 默认指向 `/content/drive/MyDrive/project7_flowplace`）。训练脚本必须支持 `--resume` 断点续训并定期保存 `latest.pt` 与 `best.pt`，防止 Colab 断连丢进度。
3. **显存与精度自适应（兼容 T4）**：Colab T4（sm_75）不原生支持硬件 `bfloat16`。训练与推理代码需自动检测 `torch.cuda.is_bf16_supported()`，支持则用 `bf16`，否则自动回退至 `fp16 + GradScaler`。全局自注意力必须使用 PyTorch 2.x 原生 `torch.nn.functional.scaled_dot_product_attention`（SDPA）。
4. **避免磁盘小文件 IO 瓶颈**：合成训练数据集生成后必须打包为单个紧凑 `.pt` 文件，训练时一次性加载常驻内存（RAM）。

---

## 二、不可妥协的学术与工程底线
1. **严禁分析式 GP“替考”**：调用 DREAMPlace 或 Xplace 评测时，必须强制关闭 Global Placement（DREAMPlace 设为 `global_place_flag: 0, legalize_flag: 1, enable_fillers: 0`；Xplace 设为 `--global_placement False --legalization True`），且分别汇报 **纯合法化（LG-only）** 与 **LG+DP** 两套 HPWL。
2. **Bookshelf 坐标与引脚偏置规范**：
   - `.pl` 记录对象**左下角**坐标 `(x_ll, y_ll)`；`.nets` 中的引脚偏置相对于对象**几何中心** `(x_ll + w/2, y_ll + h/2)`。
   - 模型在归一化中心坐标 `[-1, 1]^2` 内工作；写回 `.pl` 时必须严格减去 `(w/2, h/2)`。
   - **固定对象原样保留**：写回最终 `.pl` 文件时，必须直接按原文本行复制原始 `.pl` 中的所有固定对象行，彻底杜绝浮点精度漂移触发 `check_legality.pl` 报错。
3. **ISPD 2005 基准边界特判**：
   - `bigblue3` 包含 2,485 个**可移动宏**（`h > row_height` 且非固定）：解析器必须按高度将其与单行高标准单元隔离，禁止混入标准单元簇（数量过多时可单独按重边亲和度聚为 ≤128 个宏簇）。
   - `bigblue2`（23,084 个固定对象）与 `bigblue4`（8,170 个固定对象）：构图时若固定对象数 > 600，仅保留面积最大的前 128 个大宏为独立固定节点，其余小固定端子按 16×16 空间栅格合并为 ≤256 个固定锚点超节点，确保所有电路粗图总节点数 ≤1,280。
   - `bigblue2` / `bigblue3` 存在交错行（staggered rows），合法化后必须逐一调用官方 `check_legality.pl` 校验，若发现极少数违规需在日志中明确告警并支持备用对齐修复。

---

## 三、核心模块技术规格
1. **Bookshelf 解析与离线超图聚类（`src/bookshelf/`）**：
   - 解析 `.aux/.nodes/.nets/.pl/.scl`，提取版图边界、行高、固定/可移动单元、可移动宏与引脚偏置。
   - 仅对标准单元执行平衡超图聚类（目标块数默认 `K=512`，支持 `K=1024` 消融）。优先调用 `mtkahypar`（ε=0.05）；若 Colab 安装 `mtkahypar` 失败，自动回退至纯 Python/NumPy 向量化的 First-Choice 多级亲和度聚类。
   - 将 8 个 ISPD 2005 与 8 个 PEKO-MS 电路离线预处理为 `.pt` 粗图文件并缓存。
2. **高速合成训练数据生成器（`src/data/gen_synth.py`）**：
   - 在 CPU 上用向量化 2D 网格采样（20×20 至 36×36，对应 256–1,024 节点），移除宏布局的边界偏置；随机注入 5%–55% 面积的固定宏、周边或面阵固定 I/O 锚点（5%–15% 节点，确保打破对称性防中心塌缩）及 15%–45% 内部空白率。
   - 支持生成两套打包数据集：
     - `synth_pure_peko_2k.pt`（2,000 张）：100% 局部短网（用于分布偏移消融）。
     - `synth_hybrid_4k.pt`（4,000 张，含 500 张验证）：40% 局部短网 + 50% 多尺度指数衰减长短网（`s ~ LogUniform(0.05, 1.5)`）+ 10% 固定锚点跨区长网。
   - 超边按双向星型展开（对 >32 引脚大线网做截断采样），边权设为 `1 / (d - 1)`。
3. **Masked Conditional Flow Matching 与轻量 AttGNN（`src/models/`）**：
   - 源分布采用二维均匀分布 `x0 ~ Uniform(-1, 1)`。
   - 固定节点（`movable_mask == 0`）沿整条插值路径全程锁死在 `x1`：`xt = mask * ((1 - t) * x0 + t * x1) + (1 - mask) * x1`，MSE 速度场损失仅在 `movable_mask == 1` 上计算。
   - 骨干网参考 `lamda-bbo/flowplace` 的 AttGNN：交替堆叠 GATv2（4 头）与全局多头自注意力（SDPA，4 头）+ 2D 正弦位置编码 + 32 维时间步 FiLM 调制；输入特征含归一化宽高、面积、`movable_mask` 及宏/单元标志。
   - 通过配置支持规格 `--size {small(d=64, 2 blocks), medium(d=128, 2 blocks)}` 与架构消融 `--arch {attgnn, gat_only, attn_only}`。
   - 优化器：`AdamW(lr=3e-4, weight_decay=1e-4)` + Cosine LR + EMA（decay=0.999）。
4. **推理、物理引导与 AMG 反聚类（`src/models/flow_matching.py`, `src/uncluster/amg.py`）**：
   - 确定性 Euler ODE 采样（支持 `--steps 5/10/20/30/50`，默认 30 步），支持多初值（默认 3 个随机种子）按粗图 HPWL 择优。
   - 实现可选开关 `--guidance`：利用一步终点预测 `x1_hat = xt + (1 - t) * v_pred`，对可移动簇叠加平滑 WA-HPWL 与矩形有向距离重叠势能梯度微调。
   - 实现纯 PyTorch GPU 稀疏向量化 **AMG 加权反聚类插值**：每簇选连通度 Top 10% 单元作为 C-point 锚定于簇中心（加微小扰动），其余 F-point 与强连接跨簇邻居及固定引脚做 3–5 轮稀疏加权平均并柔和约束在簇邻域内。
5. **自动化评测与可视化（`src/eval/`）**：
   - 封装 ISPD 2006 官方 Perl 脚本（`check_legality.pl`, `hpwl.pl`, `check_density_target.pl`），自动解析并输出汇总 CSV/Markdown 表格（覆盖 `Random + LG` 底线、`FM-PurePEKO + LG`、`FM-Hybrid + LG`、`FM-Hybrid + Guidance + LG (+ DP)`）。
   - 生成 PEKO-MS 已知最优比值诊断表（`HPWL / HPWL_ref`）以及 `t = 0.0, 0.25, 0.50, 0.75, 1.0` 布局演化快照与密度热力图。

---

## 四、期望的仓库结构
请创建如下清晰结构：
```text
project7-flowplace/
├── README.md
├── requirements_colab.txt
├── configs/
│   ├── train_small_peko.yaml
│   ├── train_small_hybrid.yaml
│   ├── train_small_gat_only.yaml
│   ├── train_medium_hybrid.yaml
│   └── dreamplace_lg_only_template.json
├── src/
│   ├── bookshelf/
│   │   ├── parser.py
│   │   └── cluster.py
│   ├── data/
│   │   └── gen_synth.py
│   ├── models/
│   │   ├── attgnn.py
│   │   └── flow_matching.py
│   ├── uncluster/
│   │   └── amg.py
│   └── eval/
│       ├── legalize_colab.py
│       ├── official_eval.py
│       └── visualize.py
├── scripts/
│   ├── setup_colab.sh
│   ├── train.py
│   ├── eval_benchmark.py
│   └── smoke_test.py
└── notebooks/
    └── Project7_Colab_Pipeline.ipynb

---

## 五、协作开发流程要求
请不要一次性盲目输出所有未验证的代码，而是严格按以下步骤分阶段推进：

Phase 1（规划与确认）：先初始化项目目录、requirements_colab.txt 与 scripts/setup_colab.sh（重点说明 Colab 免 Docker 环境下如何可靠获取/编译纯合法化器），并列出关键接口的数据张量形状约定，等我确认后再进入编码。

Phase 2（核心实现）：依次实现 bookshelf、gen_synth、models、uncluster、train.py 与 eval。

Phase 3（冒烟测试）：编写并运行 scripts/smoke_test.py，在极小合成电路上端到端验证“数据生成 → 前向/反向传播 → Masked CFM 固定节点零位移校验 → ODE 采样 → AMG 展开 → .pl 读写回环”。

Phase 4（Colab Notebook 集成）：生成可直接上传 Google Colab 分步执行的 notebooks/Project7_Colab_Pipeline.ipynb（包含挂载 Drive、环境安装、冒烟测试、数据生成、4 组消融训练、8 电路官方评测与出图）。

现在请先执行 Phase 1。


---

### 给你的 3 条 Colab 落地配合建议

* **提前把合法化器编译拆成独立步骤**：Colab 无法运行 Docker，如果直接在每次重连后从源码编译 DREAMPlace（通常需 5–10 分钟且依赖 Boost/Cairo/CMake 版本），会很耗时间。可以让 Agent 在 `setup_colab.sh` 中把编译产物缓存到你的 Google Drive，或者只编 DREAMPlace 的合法化/评测部分；如果单次运行时长紧张，Colab 只跑训练、推理与 AMG 展开写出 `.pl`，将 `.pl` 下载到本地 Docker 跑 30 秒 DREAMPlace 纯合法化也是极省心的备选组合。
* **优先跑完 `smoke_test.py` 再切 GPU**：在 Colab 上先用免费 CPU 运行时验证 Phase 1–3 和合成数据生成（`gen_synth.py` 只需 CPU），确认 `.pt` 打包和 `.pl` 坐标换算零报错后，再切换 T4/L4 GPU 运行 `train.py`，能省下大量 Colab 计算单元（Compute Units）。
* **第一轮先盯住 `adaptec1` 闭环**：拿到 Agent 生成的 Notebook 后，先只对 `adaptec1` 跑通 `Random + LG`
