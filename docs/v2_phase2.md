# v2 Phase 2 实现与冒烟验证

[Phase 1 架构审计](v2_phase1_audit.md)

## 可用入口

- [合成语料](../src/data/synth_v2.py)提供 PEKO、PEKU 和 Hybrid 三个版本。PEKO 在等尺寸格点上逐网核对最小半周长，PEKU 复用完全相同的底图和局部网并加入跨区网。Hybrid 增加宽度 1–4 的可移动单元、固定矩形宏和不同位置的固定锚点。混合尺寸参考按可行上界记录。
- [粗图缓存](../scripts/prepare_v2.py)默认建立 512 个标准单元簇。分区优先使用固定参数的 Mt-KaHyPar，RCM 可用作对照。可移动多行宏单独划分，固定大宏和空间锚点另有预算。粗网按原网分块合并，保留最多 4,096 条。缓存键记录输入摘要、划分参数、种子和依赖版本。
- [批训练](../scripts/train_v2.py)在图簇规模相近时组成批次。稀疏消息传递使用偏移索引，全局注意力使用带掩码的 SDPA。训练支持 BF16、FP16 及其梯度缩放、EMA、warmup、余弦学习率和断点恢复。默认语料规模为 PEKO/PEKU 各 2,000/200，Hybrid 为 4,000/400，并可通过命令行缩小。
- [粗图采样](../scripts/sample_v2.py)支持 Euler、Heun 和同图多初值。可选引导使用平滑线长与尺寸感知软重叠。评分选择发生在粗图，作为 Phase 3 的展开及合法化输入。

## 可复现命令

从仓库根目录运行。本次实测使用 Mt-KaHyPar 1.7.1。

```bash
python -m pip install -r requirements_colab.txt
python -m pip install mtkahypar==1.7.1
python -m scripts.smoke_test
python -m scripts.prepare_v2 --work_dir work --designs adaptec1 bigblue3
python -m scripts.train_v2 --work_dir work --device cpu --steps 12 --train-graphs 32 --val-graphs 4 --batch-size 16 --save-every 6 --measure-after 2
python -m scripts.smoke_v2 --work_dir work --device cpu
```

L4 上将两处 `--device cpu` 改为 `--device cuda`。默认输出树为 `work/experiments/v2_l4/`，缓存目录包含按摘要命名的图。可将 `--work_dir` 设置到已挂载的持久存储，并使用 `--resume` 恢复同一训练协议的 `latest.pt`。采样入口通过 `--graph-cache` 和 `--checkpoint` 读取输入，通过 `--output` 输出粗图坐标、映射和候选分数。

## 冒烟覆盖

- 每个语料家族使用 16 张训练图和 4 张验证图核对几何、划分与多引脚度数。三组训练图平均网度依次为 3.49、3.67、3.71，最大网度依次为 9、20、20。PEKO/PEKU 共享底图、固定位置和局部网。
- adaptec1 得到 699 个粗节点和 4,096 条粗网，Mt-KaHyPar 与 RCM 入口均完成。bigblue3 的 1,096,812 个对象得到 853 个粗节点，其中包括 512 个标准单元簇和 104 个独立分区的移动宏簇。
- 本地验证了逐图与批训练前向的一致性、不同图之间的注意力隔离，以及保存和加载后的随机数状态。CPU 恢复的参数最大绝对差为 1.35e-6 以内，符合浮点容差。用旧源码对照相同权重及随机数，两种 v1 模型的小图引导采样输出逐位一致。现有 v1 冒烟通过。
- CPU 和 L4 都用 adaptec1 的四个初值完成了无引导 Euler、引导 Euler 与引导 Heun。固定锚点坐标逐值一致。引导在本次测试中让粗图代理分数下降。原版 Perl 分数仍需在展开和合法化后测量。

## 吞吐与显存实测

官方 Colab MCP 的 `create_runtime` 分配了标准型 NVIDIA L4，通过 `create_session` 与 `execute_code` 验证设备和执行代码。GPU 训练用前向钩子确认节点投影实际输出 `torch.bfloat16`。 [官方 MCP 参考](https://developers.google.com/colab/api/reference/mcp)

固定 32 张 Hybrid 图、batch 16、宽度 64、种子 7。每端跑 140 次优化更新，前 20 次预热，后 120 次计时，共 1,920 个图样本。计时包括批次的数据传输、训练更新和 EMA，计时区间之外完成验证及存盘。CUDA 内存为 PyTorch 在计时窗内记录的峰值。

| 环境 | 精度 | 120 次更新 | 图样本/秒 | CUDA 峰值已分配 | CUDA 峰值保留 |
| --- | --- | ---: | ---: | ---: | ---: |
| 本地 CPU，PyTorch 2.5.1，2 线程 | FP32 | 29.71 s | 64.62 | 不适用 | 不适用 |
| Colab NVIDIA L4，PyTorch 2.14.1+cu130 | BF16 | 1.62 s | 1,188.62 | 238.85 MiB | 388.00 MiB |

两端吞吐比为 18.39×。这个比值针对本次小规模、高复用的批训练协议。大语料、最高节点数和百万级电路端到端时间需要单独测量。

发布归档包含 L4 和 CPU 的原始计时、验证损失、检查点和吞吐图。 [Phase 2 发布归档](../results/v2_l4/phase2) · [整合后的复现入口](../README.md#复现-v2)
