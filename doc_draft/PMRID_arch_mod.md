# PMRID 网络架构调整讨论：优化 AI SoC 平台实际运行耗时

记录一次关于"为什么 PMRID 在真实 AI SoC 仿真平台上跑不出理论算力、以及网络架构层面有哪些应对方案"的讨论。**本文档只是讨论记录，目前没有任何代码/训练改动落地。**

## 1. 问题背景

- PMRID 网络对 2MP@30fps 的算力预估约为 **0.5TOPS**；PMRID-JDD（联合去噪+去马赛克）在此基础上预估增加约 10% 算力。
- 但在实际的 AI SoC 仿真平台上，处理一张网络原生输入尺寸（`256×256`）的 tile 需要 **30ms**（勘误，2026-11-25：之前写成"2MP 需要 30ms"是笔误）；最终目标是真实 **2MP 输入在 30fps（33ms/帧）下跑完**，且**最好只用 2 个 PE**（不是 4 个 PE 都占满）——实际吞吐远达不到 0.5TOPS 这个理论估算所暗示的水平。
- 同事反馈：根本原因是当前硬件架构对 **depthwise 卷积** 的支持不好，硬件处理时需要转换成非常复杂的操作。

## 2. 根因分析

0.5TOPS 是按理论 FLOPs 估算的，没有反映真实 PE 阵列利用率。

PMRID 几乎所有卷积都是 depthwise separable（`models/net_torch.py::Conv2D(is_seperable=True)`，depthwise 3x3 + pointwise 1x1），这是移动端省算力的经典设计。但问题在于：

- depthwise 卷积的 **reduction 维度是 1**（每个输出通道只对自身对应的输入通道做空间卷积，没有跨通道的累加求和）。
- 大多数定点 NPU 的 MAC 阵列是按"输入通道做内积累加"设计的（reduction 维度通常要达到一定深度，比如 16/32/64，才能充分利用阵列的并行度）。
- 把 reduction=1 的 depthwise 算子塞进这种阵列，利用率可能只有个位数到十几个百分点；硬件只能靠 padding/复制权重之类的手段把它硬凑成矩阵乘法，这正是同事说的"复杂转换"。

结论：**理论 FLOPs 低 ≠ 真实延迟低**，depthwise 在这类硬件上利用率极差，是实际耗时远超预期的根本原因。

## 3. 三个候选的网络架构级应对方案

### 方案 1：调整 group 数，不用满 depthwise（分组卷积）

把 `Conv2D` 里 `groups=channels`（完整 depthwise）改成一个折中值 `groups=G`（1 < G < C），具体 G 由硬件实测决定——找到刚好能喂满 PE 阵列 reduction 深度的分组粒度。

- **训练**：权重形状从 `(C_out, 1, k, k)` 变成 `(C_out, C_in/G, k, k)`，参数变多、形状不兼容，旧 checkpoint 无法 strict load。需要重新训练；如果 G 选得比较保守（如 4、8），本质仍是局部感受野的变体，大概率可以用小 lr 从预训练权重热启动微调（需要自定义部分初始化：本通道槽位用旧 depthwise 权重初始化，新增跨通道连接随机/零初始化）；G 越大越接近 dense conv，越接近从头训。
- **导出**：`export_onnx.py` **不需要改代码**——PyTorch 分组卷积导出到 ONNX 就是标准 `Conv` 算子 + `group` 属性，走现有路径即可。真正要确认的是目标 NPU 工具链能否把任意 group 数高效映射到 PE 阵列，这是本方案能否成立的关键，建议先用单层分组卷积在仿真平台量延迟。

### 方案 2：退回 dense conv，减窄通道数来对冲算力

彻底放弃 depthwise 分离结构，换成标准 dense 卷积，同时缩减通道宽度（16→64→128→256→512 的 encoder/decoder 配置有压缩空间）来控制算力预算。

- **训练**：必须从头训练。参数形状、感受野、容量全变了，旧 checkpoint 完全用不上。
- **导出**：`export_onnx.py` 同样不需要改代码。由于本轮架构调整**无需考虑量化**（见下方"共同点"的更新说明），不用跑 `quantize_onnx.py` 的 PTQ 校准，只需 `export_onnx.py --dtype fp16` 导出 fp16 图，再用 `tile_infer.py --compare-full`、`run_benchmark_pytorch.py` 做 PSNR/SSIM 和耗时验证即可。
- Dense conv（3x3）相对 depthwise+pointwise 组合，算力大致会膨胀到原来 **8-10 倍量级**（失去了把 3x3 拆成逐通道的省算力结构），哪怕硬件利用率再高，不同步减窄通道数也扛不住。

### 方案 3：结构重参数化（RepVGG / MobileOne 思路）

训练时用多分支结构（dense 3x3 + 1x1 + identity，甚至保留一个 depthwise 分支增加训练容量），推理前把所有分支代数融合成单个 dense conv，部署图里完全不出现 depthwise 算子。

- **训练**：必须重新训练，全新的多分支模块，跟现有 depthwise+pointwise 结构不兼容，同样无法热启动旧 checkpoint。
- **导出**：**需要改代码**——导出前要先加一步"重参数化/融合"（类似 RepVGG 的 `switch_to_deploy()`），把训练时多分支权重代数合并成单个 dense conv 权重，再调用 `torch.onnx.export`。这是三个方案里唯一需要额外导出端工程改动的，且融合这一步本身需要数值验证（跟训练时多分支前向结果做 diff，确认合并无损）。

### 共同点

**重要澄清（用户补充说明）**：本次讨论的所有架构改动，重新导出 ONNX 的流程**都无需考虑量化**——不需要跑 `quantize_onnx.py`（PTQ）或任何 int8/QAT 流程，只需 `export_onnx.py --dtype fp16` 导出 fp16 图，然后 `tile_infer.py` 跑 tiled 推理即可。这大幅简化了前面每个方案描述里原本提到的"量化校准需重新跑"的部分——按此澄清，三个方案统一改为：

无论选哪个方案：
- 训练完成后，只需 `export_onnx.py --dtype fp16` 导出 fp16 ONNX 图（`export_onnx.py`/`tile_infer.py` 均不需要新增量化相关代码或校准数据）。
- 用 `tile_infer.py --compare-full`、`run_benchmark_pytorch.py` 做 PSNR/SSIM 和（如果仿真平台支持 fp16 图直接跑）耗时验证，不需要重跑 PTQ 校准。
- 最终是否解决问题，必须回到 **AI SoC 仿真平台实测延迟**，不是看训练 loss 或 PSNR/SSIM——这才是本次讨论要解决的真实指标。

## 4. 方案 1 与方案 2 的关系

数学形式上，标准卷积的 `groups` 参数本身就是一个连续谱系：`groups=C`（纯 depthwise）→ `groups=G`（方案1）→ `groups=1`（dense conv，方案2）。所以方案2可以理解为方案1这个谱系走到底的极端情况。

但不建议简单划等号，有两点细微差别：

1. **"激进"不只是调大 G 这一个旋钮，还强制捆绑了通道变窄的补偿动作**。方案2不是"方案1调大一点"，而是"方案1调到极限 + 必须同步重新设计通道宽度"的打包方案；方案1选一个适中的 G，FLOPs 膨胀幅度小得多，基本不需要动通道宽度。
2. **PE 利用率提升很可能在 G 远小于 1 之前就已经饱和**——随着 G 从 C 往 1 走，利用率曲线大概率是先快速上升、后趋于平缓（一旦 reduction 维度达到硬件阵列的某个深度阈值，再往下分组收益有限）。如果是这样，"激进到底"（方案2）换来的硬件收益可能跟"适中分组"（方案1选对 G）相差无几，但方案2要多付出大得多的算力/参数开销和一次完全重新训练的成本。

结论：这是同一谱系上的两个采样点，但"更激进"不代表"线性更好"，中间很可能存在一个性价比拐点，需要靠实测而非预设来确定。

## 5. 建议的下一步（尚未执行）

在投入任何网络重训之前，先做低成本的**算子级延迟扫描**：不训练网络，只在仿真平台上跑单层 dense conv / 不同 group 数的分组卷积 / depthwise 的延迟对比，画出"PE 利用率（或延迟）vs. group 数 G"的曲线，定位拐点位置，再决定：

- 若拐点出现在较小的 G（远离 dense）：优先验证方案1，改动和重训成本最低。
- 若必须接近或等于 G=1 才能解决利用率问题：再考虑方案2（需要从头训练+重新设计通道宽度）或方案3（需要额外的重参数化导出流程，但可能在不过度牺牲算力预算的前提下更干净地去掉 depthwise）。

以上方案均未实施，仅为讨论和后续决策依据。

## 6. 来自 `light`/`ai_vp`（AICS-G1）平台代码与实测数据的反馈（2026-11-25）

在 `light`（这颗芯片的模型编译器）项目里查证方案 1 的可行性时，查到一些直接影响本文档根因判断（第 2 节）的硬件事实，记录在这里供决策参考。**前提澄清**：下面的依据全部来自 `light`/`ai_vp` 对 AICS-G1 这颗芯片的代码和实测数据（`golden_infer_vp.py` 在本仓库里的存在说明这就是同一个目标平台）；但本文档第 2 节提到的"2MP 需要 30ms、需要跑满整个 PE 阵列"这个具体数字，和 `light` 这边这次实测到的数字（`256×256` 单个 tile fp16 耗时 24.8ms，参见 `light` 仓库 `docs/light_and_ai_vp.md`）对不上量级，**没有核实过这个 30ms 是否来自同一条 `light` 编译+仿真路径**——如果来自别的工具链/早期估算，下面的结论可能不能直接套用，需要先确认测量口径一致。

### 方案 1（分组卷积，`1<G<C`）：不可行，而且针对的问题在这颗芯片上可能不存在

1. **depthwise 在 AICS-G1 上根本没有走"reduction 阵列"这条路**。`light` 仓库的 `KERNEL_PRINCIPLES.md` 原话：

   > Depthwise convolution is not a contraction. The channel index appears in both operands and the output... the matrix unit has no batch dimension. It maps to the element-wise ops instead.

   `light` 给 depthwise 用的是专门的对角逐元素指令（`mlmdig` 展开 16 通道权重成对角矩阵 + `mfmac.ll`/`mfmac.hh` 做对角乘加），而不是第 2 节描述的"硬凑进 reduction 数组、靠 padding/复制权重"那种通用路径。这是矩阵单元里和 contraction（`mfmacc`，`16×16×16`）完全分开的一条旁路，**天生没有"reduction 深度"这个概念**，所以也谈不上"没填满"。
   
   实测数据（`KERNEL_PRINCIPLES.md` §5bis 逐指令归因）：这条路径（dig2）每个 tap 约 15.3 cycle 处理 2 个 panel，瓶颈在 load（5.2 cyc）和标量开销（4.7 cyc），`mfmac` 本身已经接近每 2 cycle 发射上限（矩阵引擎每个 hart 固有的"每 2 周期发一条矩阵指令"硬限制）——不是"矩阵算力没喂饱"，是 load/标量开销主导，这正是第 2 节假设要靠分组卷积解决的那个问题，但在这颗芯片上它已经被绕开了。dig2 相对未优化的向量路径已有 5~9 倍提升，相对自己的 element-wise fallback 也有 2~2.7 倍。

2. **即使想试，`light` 现在也编译不出 `1<G<C` 的分组卷积**。`include/light/common/layout_capability.h`：

   ```cpp
   inline bool SupportsCblkDepthwiseConv(const int groups, ...) {
     return groups > 1 && ci == co && IsCblkChannelCount(co);
   }
   ```

   这个判定硬性要求 `groups == Ci == Co`（纯 depthwise），常规卷积路径反过来硬性要求 `groups == 1`，中间没有第三个分支。也就是说方案 1 描述的"导出到 ONNX 不需要改代码，核实工具链能否把任意 group 数映射到 PE 阵列"这一步，答案是**现在完全不能**——`light` 要支持这个，得先从零写一整套新的 weight packing + kernel，不是"调一个参数、跑一次延迟扫描"那么轻。

3. **物理上也不划算**：分组卷积的 MAC 数公式是 `(C²/G)×K²×H×W`，`G` 从 `C` 往下减，MAC 数单调增加。既然 depthwise（`G=C`）在这颗芯片上已经接近矩阵引擎的发射速率上限（不是被"阵列没填满"卡住），缩小 `G` 多付出的计算量没有对应的"利用率提升"来对冲——方向是反的。

### 对方案 2、方案 3 的连带影响

方案 2（退回 dense conv）和方案 3（RepVGG 式重参数化）部署后都是**纯 dense conv**，两者在推理图层面和"方案 1 把 G 调到底"是同一件事（第 4 节已经指出这点）。如果第 2 节"depthwise 利用率差"这个前提在 AICS-G1 上不成立（见上），那么方案 2/3 多付出的 **8-10 倍 FLOPs**（方案 2 原文自己估的数字）就没有相应的"硬件利用率提升"来对冲——很可能是纯粹的净亏损，而不是"用算力换利用率"的合理 tradeoff。这不是说方案 2/3 一定不可行，而是**它们的立项理由（depthwise 利用率差）如果经不住核实，两个方案就都失去了存在的必要性**，不需要分别论证。

### 建议：在投入任何重训之前，先核实前提本身

第 5 节"建议的下一步"方向是对的（先做低成本扫描，别急着重训），但鉴于上面的发现，建议把扫描目标从"group 数 vs 延迟曲线"**换成"真实的逐算子耗时占比"**：直接在 `light` 编译出的 `256×256` fp16 PMRID kernel 上做一次逐 op profiling（`light` 的 `--profile perfetto-timing`/`pointwise-trace`），看 depthwise（dig2）在真实总耗时里到底占多少比例。如果占比很小（因为 dig2 已经效率不错），那么第 2 节"depthwise 是根本原因"这个判断本身就需要重新核实——瓶颈很可能在别处（比如 43 个 pointwise 的 GEMM、或者每个 tile 的固定调度/DMA 开销），这种情况下方案 1/2/3 都不是该投的方向，需要先把"30ms 到底花在哪"这件事本身搞清楚，再决定要不要动网络结构。

## 7. 用 light 实测数据重新核算 2MP@30fps、限 2 PE 的真实差距（2026-11-25）

第 1 节的勘误（`256×256` 是 30ms，不是整个 2MP）澄清后，这个数字和 `light` 这边这次独立测到的 `256×256` fp16 耗时（**24,807,315 cycle ≈ 24.8ms**，`light` 仓库 `docs/light_and_ai_vp.md` 第 5 步的实测结果）量级一致（30ms vs 24.8ms，大概率是同一条 `light`/`ai_vp` 路径在不同 build/工具链版本下的测量，不是两个不同平台）——这解决了上一节结尾提出的"测量口径是否一致"的疑问，下面可以放心按同一套实测数据重新核算差距。

**这个重新核算的结论和此前任何基于"手写 ai_vp 实现"的估算都不能混用**——`light` 编译器自己生成的 kernel（dig2 depthwise、panel GEMM、cblk 布局、DMA 流水、dwconv→pointwise tile-chain 融合等，这些都是 `light` 默认应用的优化）比另一份独立的、从零手写 C/intrinsics 的 PMRID 实现（见 `ai_vp_v0.6.1/PMRID_plan.md`，已被要求忽略其具体优化过程）成熟得多——那份手写实现即使做完三轮优化，单 tile 最终也要 384ms（384,135,802 cycle），比 `light` 这边的 24.8ms **慢了约 15 倍**。所以下面只用 `light` 自己的实测/外推数字。

**按整图一次性编译（`light` 原生路径，非 tiling）外推：**

```
面积比 = (960×540) / (256×256) ≈ 7.91×
单 PE 外推周期数 ≈ 24,807,315 × 7.91 ≈ 1.962×10^8 cycle ≈ 196.2 ms/帧
2 PE（理想均分，忽略 PE 间通信/同步开销）≈ 98.1 ms/帧
目标 33.3 ms/帧（30fps）→ 差距 ≈ 98.1 / 33.3 ≈ 2.95 倍
```

（用文档本节勘误后的 30ms 代入算，结果是 237.3ms→118.7ms(2PE)→差距≈3.56倍，和上面 2.95 倍同量级，互相印证。）

**这个差距（约 3 倍）比此前参考手写实现得出的 43~173 倍小了一到两个数量级**——原因正是上一条：`light` 的 codegen 本身已经把那份手写实现摸索出来的大部分优化（panel 化 GEMM、depthwise 对角指令、DMA 流水）内置了，不需要重新发现一遍。

**不需要外部切 tile**：`light` 是静态 shape 编译器，但它在内部会自己把每层的激活按 TCM 容量切片流式搬运（`LIGHT_TCM_NEGOTIATE` 机制），`256×256` 实测已经是 100% TCM 命中（`tcm_hi=966656/966656`，零换入换出开销）——这和手写实现里因为单 tile 中间激活就有 ~2MiB、必须手工切 15 个 256×256 图像 tile 再拼接是两回事，`light` 这条路径原则上不需要在应用层做图像级 tiling，直接整图编译即可（目前卡在第 6 节提到的"非 256×256 shape 下 codegen 有 bug"，等这个修好后才能拿到真实数字，上面的 196ms/98ms 仍是外推，不是实测）。

**对三个方案的最终影响**：差距从"43~173 倍"修正到"约 3 倍"之后，方案 2/3（退回 dense conv，8-10 倍 FLOPs 代价）明显更不划算了——需要补偿的硬件利用率缺口本来就只有 3 倍左右，用 8-10 倍 FLOPs 去换，怎么算都亏。反而是更温和的手段（int8、小幅度减通道宽度、或者单纯等 light 的 `960×540` 正确性 bug 修好后跑真实数据再微调几个高开销层）更可能用更低的代价覆盖这 3 倍差距——不需要动 depthwise/dense 这条结构主线。

## 8. 544×960 真实 timing 实测结果 + 逐算子 profiling（记录于 2026-11-27，来自 `light`/`ai_vp` 侧的最新数据）

第 7 节末尾的 196ms/98ms 是**外推值**（等 non-256×256 shape 的 codegen bug 修好后才有真实数据）。这个 bug 已经修复，`light` 侧跑出了 544×960（对应真实 1920×1080 bayer 输入、网络侧 960×544）的**真实实测**数据，以及一次逐算子 profiling，记录在 `light` 仓库 `docs/light_and_ai_vp.md`（第 381 行起）。

### 真实 timing（不再是外推）

- 单 PE：**175,991,772 cycle ≈ 176.0ms**/帧
- TCM 命中率依然 100%，大图没有触发额外的 DMA 换入换出
- 和面积比外推对比：面积比 7.97×，实测周期数比值只有 7.10×——比线性外推低约 11%（固定开销被摊薄，印证了第7节的 caveat）
- 折算到 **2 PE**：≈ 88.0ms/帧，对比 30fps 的 33.3ms 预算，差距 ≈ **2.64 倍**（比第7节外推的 2.95~3.56 倍更小，而且是实测值）

### 逐算子 profiling（4541 轮全量）

| kernel | 实例数 | 总耗时占比 | wait 占比 |
|---|---|---|---|
| dwconv5x5 | 1620 | 31.1% | 15.0% |
| dwconv3x3 | 1746 | 30.0% | 12.8% |
| conv1x1 | 895 | 23.1% | 64.4% |
| conv3x3 | 272 | 9.3% | 68.7% |
| ConvTranspose | 4 | 4.7% | **99.6%** |
| 未融合的 Add | 4 | 1.8% | 99.0% |

### 这组数据目前最没有争议的结论

**ConvTranspose（上采样）是效率最差、最集中的单点瓶颈**——只占 4.7% 总时间，但 99.6% 纯粹在等数据。文档现有三个方案（分组卷积/dense+减通道/重参数化）都是围绕 depthwise↔dense 这条轴展开的，没有一个覆盖到上采样层——用更便宜的上采样方式（最近邻/双线性插值 + 1×1 卷积）替代 4 个 `ConvTranspose`，是目前数据支持力度最高、且不需要卷入 depthwise/dense 争论的独立优化项。

### depthwise 的真实瓶颈是 load + scalar setup，不是矩阵发射带宽/MAC 密度——别换算子类型，但工作量要砍

depthwise（`dig2`）走的 `mlmdig`+`mfmac.ll/hh` 是独立于 `mfmacc`（16×16×16 contraction，4096 MACs）的一条专用对角指令路径，不是把对角矩阵塞进满阵列单元跑出来的——硬件上没有"同一个阵列、不同利用率"这回事。`KERNEL_PRINCIPLES.md` 实测的逐 tap 开销分解给出了直接证据：dig2 每个 tap 里 loads 占 5.2 cyc、scalar 占 4.7 cyc，而 4 条 `mfmac` 只占 4.5 cyc（每条约 1.0~1.3 cyc，背靠背发射）——矩阵指令本身根本不是瓶颈。depthwise 占 61.1% 总耗时、wait 只有 13~15% 这组数据，说明的是"depthwise 已经跑到了它这条 kernel 设计下 load/scalar 开销的地板"，不是"矩阵引擎发射带宽不够用"——61.1% 这个占比高，根本原因是它的工作量大（4541 轮里 3366 轮是它），不是硬件把它处理得低效。

`conv1x1`/`conv3x3`（dense 卷积）wait 占比 64~69%，说明 dense 在这颗芯片上本身就是带宽瓶颈。把 depthwise 换成等效感受野的 dense/分组卷积，总 MAC 数会膨胀到原来 8~10 倍（第 7 节的估算），这些额外 MAC 恰好要走现在已经吃紧的那条数据搬运通道——用一次 im2col 式的稠密展开通常还需要*更多*的 load/scalar 开销（要处理全 Ci×Co 连接而不是逐通道），并不会因为矩阵指令更"稠密"就自动把这部分开销降下来。

**结论：不要换 depthwise 这个算子类型（方案 1/2/3 这条"调大 group 数/退回 dense 换硬件利用率"的立项理由不成立），但 depthwise 的工作量（tap 总数）本身仍然是架构层面最大的一块优化空间。** depthwise 的成本模型是 **tap 数 × load/scalar 固定单价**，dig2 这个 kernel 实现本身已经没什么可抠的，但"跑多少次 dig2"完全由网络架构决定，这个维度的收益可以直接算出来：

- **5×5→3×3**：`dwconv5x5`（31.1%）和 `dwconv3x3`（30.0%）现在几乎打平，但 5×5 每个位置的 tap 数是 3×3 的 25/9 ≈ 2.78 倍——换成 3×3（配合加深网络补感受野）能线性砍掉这部分 tap 数，这条杠杆（第 3 节末尾提过的"次要"选项）的价值比之前以为的更大。
- **减通道数/减 block 数**：depthwise 的 tap 数跟通道数线性走，通道数降多少，这部分耗时大致跟着降多少。
- **提早下采样**（比如输入端再加一级 space-to-depth）：depthwise 和 pointwise 的 tap 数都跟 H×W 成正比，更早把空间尺寸换成通道数，会把折扣乘在**所有下游层**上，是这几条里对总量影响最大的一条。

### 下一步建议

1. **把 4 个 `ConvTranspose` 换成更便宜的上采样方式**（最近邻/双线性插值 + 1×1 卷积）——只占 4.7% 总时间但 99.6% 纯等待，是目前数据里效率最差、最集中、也最没有争议的单一目标，优先级最高。
2. 检查剩下的未融合 Add 能不能也走融合路径。
3. **砍 depthwise 的工作量**（5×5→3×3、减通道数/block 数、提早下采样）+ `conv0`/`out1` 这两个稠密卷积 + 整体 pointwise 通道数——这是数据支持力度最高的一组架构改动，收益可以直接按 tap 数/字节数算出来，不是模糊的"抠细节"。
4. 如果还想探索一条"既不是 depthwise 也不是 dense"的路线，可以查一下这颗芯片的 DMA/寻址单元是否支持"按偏移量读取相邻像素"这类廉价操作——如果支持，ShiftNet 式的"无参数空间 shift + 纯 1×1 卷积"有可能同时绕开 depthwise 的 load/scalar 地板和 dense 的 MAC 膨胀问题，但这纯粹是一个待验证的方向，没有数据支持。

详见 `light` 仓库 `docs/light_and_ai_vp.md`（跨项目讨论记录于该文档 2026-11-27 新增的章节）。

## 9. 把逐算子 profiling 结论对应到 `models/net_torch.py` 的具体模块（记录于 2026-11-27）

`models/net_torch.py`（`Network` 类）的结构：`conv0`(4→16, dense 3×3) → `enc1~enc4`（4 个 EncoderStage，通道数 16→64→128→256→512，block 数 2/2/4/4）→ `encdec`(512→64，depthwise 3×3 压缩，跑在全网络分辨率最低处) → `dec1~dec4`（4 个 DecoderStage，对称地把通道数升回 64→32→32→16，分辨率升回 enc3/enc2/enc1/conv0 各自的尺度）→ `out0`(depthwise 3×3) → `out1`(16→4, dense 3×3) → 全局残差 `pred = inp + x`。每个 `EncoderBlock` 内部是两个 depthwise **5×5** + pointwise（`conv1`/`conv2`，mid_channels 固定是 `out_channels//4`），每个 stage 第一个 block 另有一条 depthwise **3×3** 的 proj 分支处理 stride=2 和通道跳变的 skip；每个 `DecoderStage` 内部是 `decode_conv`(两个 depthwise 3×3，带残差) → `upsample`(**纯 dense `nn.ConvTranspose2d`**，不是 separable) → 和 `proj_conv`(depthwise 3×3 处理的 skip 分支)的输出**直接相加**。

对上第 8 节逐算子 profiling 的两条具体发现：

1. **4 个未融合的 Add，就是每个 `DecoderStage.forward` 里的 `x + y`（`upsample` 的输出 + `proj_conv(skip)` 的输出）**——不是 4 个随机散落的残差连接，而是同一个模块、同一个位置。这意味着第 8 节"换掉 ConvTranspose"和"修未融合的 Add"大概率是**同一个改动点**：重新设计这个上采样+合并的路径，两个问题可能一起解决。
2. **depthwise 5×5 全部在 encoder（`EncoderBlock.conv1`/`conv2`，12 个 block × 2 = 24 处）；depthwise 3×3 全部在 decoder + proj 分支 + `encdec`（约 19 处）**——第 8 节"5×5→3×3"这条杠杆具体是指改 **encoder** 的 `EncoderBlock`，decoder 这边已经全是 3×3，没有这个空间。decoder 侧的 depthwise 3×3 总 round 数反而比 encoder 的 5×5 更多（1746 vs 1620），是因为它们跑在分辨率逐级变大、直到接近满分辨率（`dec4`/`out0`）的解码路径上——和"该优先砍高分辨率层/提早下采样"这条判断相互印证。

具体改动提案（哪些 block 改 kernel size/通道数、预期能砍多少 tap 数）还没有进一步展开，需要先确认 PSNR 预算，再决定具体数字。

## 10. 接下来的具体架构优化方案梳理（记录于 2026-11-27）

### 对第 8/9 节结论的复核

第 8 节"depthwise 真实瓶颈是 load+scalar，不是矩阵发射带宽"这个结论是合理的，而且推翻了本文档上一轮讨论（第 7 节末尾的"双约束问题"猜测）里"`dig2` 把对角矩阵塞进满阵列、浪费 240/256 个乘法位置"这个假设——实测的逐指令 cycle 拆解（load 5.2cyc、scalar 4.7cyc、4条 mfmac 仅 4.5cyc、背靠背发射）表明 `dig2` 是独立于 `mfmacc` 的专用廉价对角指令路径，不存在"借用满阵列、大部分位置算0"的浪费。这个结论和已有的逐算子平均耗时也能互相印证：`dwconv5x5` 平均 37,763 cyc/实例、`dwconv3x3` 平均 33,795 cyc/实例，均低于 `conv1x1` 的 50,785 cyc/实例——如果 depthwise 单条指令效率真的差，不会是这个方向。61.1% 总占比纯粹是调用次数多（3366/4541 轮），不是单轮低效。

由此得到的立场调整：**不是"depthwise 没问题、别管它"，而是"depthwise 这个算子类型没问题，但它的工作量（tap 总数）是可以、也应该从架构上砍的"**——这比"要么换算子类型、要么什么都不做"多出了第三条路：不换类型，只减少调用次数。下面的方案都是沿着这条新结论展开的。

### 方案 A（最高优先级）：重新设计 DecoderStage 的 upsample + skip 合并路径

第 9 节已经定位：4 个未融合 Add 就是每个 `DecoderStage.forward` 里 `upsample(x) + proj_conv(skip)` 这一行，和 4 个 `ConvTranspose` 是**同一个改动点**，两个问题（99.6%/99.0% wait）可能一起解决。

- 把 `nn.ConvTranspose2d` 换成最近邻/双线性插值 + 1×1（或 depthwise+pointwise）卷积。
- 顺带尝试把插值结果 + skip 分支这个 Add 重新组织成能走 `fused::conv_add` 融合路径的形式（比如让 Add 的输出直接喂给 `decode_conv` 的第一层）。
- **先排查一件事再动网络架构**：这 4 个 Add 没融合，到底是网络结构导致的（Add 后面没有紧跟的 conv，没有融合落点），还是纯粹 `light` 侧 codegen 调度没覆盖到——如果是后者，不需要改网络，报给 `light` 侧修复成本更低。
- 改动相对独立：只影响 decoder 的上采样子模块，大部分预训练权重可保留，只需重新训/微调这几个新增的 upsample 层。
- **插值本身是否真的廉价，目前没有实测数据**，需要先在 `light`/ai_vp 上单独验证 resize 算子的 timing，不能想当然。

### 方案 B：直接砍 depthwise 的 tap 数（不改算子类型）

对应第 8 节"tap数 × 固定单价"的成本模型，三条杠杆，按改动小/风险低到大排序：

1. **Encoder 的 5×5 → 3×3**：只影响 `EncoderBlock.conv1`/`conv2`（24 处），tap 数降到 9/25 ≈ 36%。代价是感受野变小，需要加深网络或其他方式补偿，需要重训+PSNR/SSIM 验证感受野损失有没有真实影响。改动最集中、验证成本最低，建议优先试。
2. **减通道数/减 block 数**：depthwise tap 数跟通道数线性相关。encoder 的 16→64→128→256→512 配置仍有压缩空间——这个理由现在独立于"对冲 dense FLOPs"（第3节方案2的原始动机）成立，两个理由可以叠加。
3. **提早下采样**（`conv0` 后加一级 space-to-depth/pixel-unshuffle）：H×W 下降会让**所有下游层**（depthwise 和 dense 都算）的 tap 数同步下降，是对总量影响最大的一条，但也是改动最大的一条，基本等同于重新设计整个网络的空间尺度安排，接近从头训练；需要重点验证细节保留能力有没有因为最早几层分辨率下降而受损（PMRID 是去噪网络，对高频细节比较敏感）。

### 方案 C（低优先级，纯探索）：DMA shift 能力调研

如果想找一条完全不同的路（既不是 depthwise 也不是 dense），还是需要先确认这颗芯片的 DMA/寻址单元支不支持廉价的按偏移读取——目前没有任何数据支持这个方向，纯粹是待验证假设，不建议现在投入。

### 训练/导出流程（适用上面所有方案）

和前面几节确认过的约定一致：不涉及量化。流程统一是 fp32 训练 → `export_onnx.py --dtype fp16` → `tile_infer.py`/`run_benchmark_pytorch.py` 验证 PSNR/SSIM → 回 AI SoC 仿真平台实测延迟。

以上方案均未实施，仅为讨论和后续决策依据。

## 11. 方案A（ConvTranspose → pointwise + PixelShuffle）的实现与验证结果（记录于 2026-11-27）

### 核心思路：无损重参数化，不需要重新训练

`DecoderStage.upsample` 原来是 `nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, padding=0)`。关键发现：kernel_size == stride 且无 padding，意味着输出的每个 2×2 块只依赖唯一一个输入像素（没有空间重叠）——本质上就是"4 个独立的逐通道线性映射（每个对应一个 2×2 子像素位置），按位置交织"，而这正是 `nn.PixelShuffle` 做的事。所以可以把 `ConvTranspose2d` **精确**转换成 `Conv2d(in, out*4, kernel_size=1) + PixelShuffle(2)`——这是纯粹的代数重参数化，不是近似，不需要重新训练。

### 实现

- `models/net_torch.py` 新增 `SubPixelUpsample` 模块（pointwise conv + PixelShuffle，带 `from_conv_transpose` 转换方法），`DecoderStage.upsample` 从 `nn.ConvTranspose2d` 换成它。`net_mge.py` 未同步改动（沿用 JDD 阶段已有的先例——MegEngine 侧已经停止同步）。
- 新增 `convert_ckp_subpixel_upsample.py`（项目根目录）：把任意旧架构 checkpoint 的 `dec{1..4}.upsample.{weight,bias}` 转换成新架构的 `dec{1..4}.upsample.conv.{weight,bias}`，其余 key 原样保留——对 JDD/QAT 等基于同一个 `DecoderStage` 的 checkpoint 同样适用，不止 `torch_pretrained.ckp`。
- 用这个脚本把 `models/torch_pretrained.ckp` 转换成了 `models/torch_pretrained_subpixel.ckp`。

### 验证结果

1. **数学等价性**（独立于真实 checkpoint，随机权重）：`ConvTranspose2d` vs. 转换后的 `Conv2d+PixelShuffle`，max abs diff 3.6e-7（float32 噪声水平）。
2. **真实 checkpoint 全网络等价性**：旧架构+原始 `torch_pretrained.ckp` vs. 新架构+转换后的 `torch_pretrained_subpixel.ckp`，同一随机输入下整网输出 max abs diff 1.5e-6——确认转换无损，不是近似。
3. **ONNX 导出**：`export_onnx.py --dtype fp16` 导出新架构（`models/torch_pretrained_subpixel_fp16_256x256.onnx`），fp16 cast 本身的 diff（2.877e-3）和原架构 fp16 导出的量级一致。检查节点类型：**`ConvTranspose` 节点完全消失，替换成 4 个 `DepthToSpace`**（Conv 节点数 88→92，正好是新增的 4 个 pointwise conv），符合预期。
4. **`tile_infer.py --compare-full`**（`dataset/test` 8 张真实图）：mean abs diff 7.2e-4~2.5e-3，max 2.9e-2~9.6e-2——和原架构既有的 tiling baseline（~4e-4 mean / 0.037 max）同量级，没有异常。
5. **`run_benchmark_pytorch.py`**（`dataset/benchmark/benchmark.json`）：**mean PSNR 39.99dB / mean SSIM 0.9357**——这是新架构+转换后 checkpoint 的基准数字，后续其他架构改动（方案B等）可以拿这个数字做对比。

### 重要提醒：这是全局性改动，不是加 flag 的可选项

`DecoderStage` 是 `Network`/`NetworkDemosaic` 共用的模块，这次改动修改的是 `net_torch.py` 本身，**不是新增一个开关**——这意味着所有基于旧架构训练的 checkpoint（`models/torch_pretrained.ckp` 本身、`models/checkpoints_qat/`、`models/checkpoints_jdd*/` 等）都需要用 `convert_ckp_subpixel_upsample.py` 转换一遍才能在当前代码下加载，否则会报 `missing/unexpected keys`（已验证会报错，不是静默出错）。目前只转换了 `torch_pretrained.ckp`；JDD/QAT 的 checkpoint 如果之后要在这个分支上继续用，需要同样转换一遍（脚本本身对它们同样适用，不需要改代码）。

### 还没有解决的部分

- **未融合的 Add 没有被这次改动修复**：4 个 `DecoderStage.forward` 里的 `x + y` 依然是独立的 elementwise add，架构上没变（新 upsample 的输出依然是一个独立张量，和 `proj_conv(skip)` 相加）。这部分修复与否取决于是 `light` 侧 codegen 调度能不能识别这种模式去融合，还是需要进一步重排网络结构——第 8 节已经建议先找 `light` 侧确认是不是纯编译器问题，目前依然悬而未决。
- **`DepthToSpace` 在这颗芯片上是否真的廉价，目前没有实测数据，而且现在还跑不起来**——实测拿 `models/torch_pretrained_subpixel_fp16_256x256.onnx` 跑 `lightc compile`，在导入阶段就直接失败：`frontend import failed: unsupported ops: DepthToSpace`。`light` 现在完全不支持这个算子（`src/`、`scripts/` 里搜不到 `DepthToSpace`/`PixelShuffle`/`SpaceToDepth` 的任何踪影），需要先补上 codegen 支持才能验证硬件延迟。这是一次纯粹的内存重排（block_size=2 的通道→空间 scatter，没有任何算术），`light` 已有的 scatter-DMA 分类（`scripts/parse_dma_trace.py` 里的 `scatter_2B_to_32Bstride` 等）说明类似模式有先例，但具体工作量需要进一步评估，还没有做。

以上已实施并验证的是 PyTorch/ONNX 层面的正确性；真实硬件延迟收益需要 `light` 先补上 `DepthToSpace` 支持，再由 ai_vp 侧验证。

## 12. `light` 当前支持的 ONNX 算子列表 + 候选架构改动的编译风险对照（记录于 2026-11-27）

`DepthToSpace` 这次撞的墙不是个例——**任何网络架构改动，只要引入了一个 `light` 不认识的新算子类型，都会在 `lightc compile` 导入阶段直接报 `unsupported ops: ...` 失败**（干净报错，不是算错）；只要复用的是已支持的算子（哪怕换了 kernel_size、通道数、stride 这些属性），编译上就是安全的。以后任何候选改动，**投入训练之前先花几分钟导出一个随机权重的小样例图、对照下面这个列表过一遍**，比训练+验证完才撞上不支持的算子成本低得多——这次 `DepthToSpace` 就是先做完训练/等价性验证才发现的。

`light` 侧 `src/star/frontend/importer.cc` 的 `SupportedOps()`（55 个算子，2026-11-27 的版本，以后可能增减）：

```
star.add, star.avg_pool2d, star.batch_norm, star.cast, star.clip, star.concat,
star.const, star.conv2d, star.conv_transpose2d, star.ctrl.{if,loop,raise},
star.{de,}quantize{,_act}, star.depthwise_conv2d, star.div, star.dropout,
star.expand, star.flatten, star.floor, star.gather, star.gemm,
star.global_avg_pool2d, star.hard_sigmoid, star.identity, star.layernorm,
star.leaky_relu, star.matmul, star.max_pool2d, star.meta.*, star.mul, star.neg,
star.pad, star.pow, star.relu, star.reshape, star.resize, star.rmsnorm,
star.rope, star.shape, star.sigmoid, star.silu, star.slice, star.softmax,
star.split, star.squeeze, star.sub, star.transpose, star.unsqueeze, star.where
```

**一个值得注意的点**：`star.resize`（对应 ONNX `Resize`，即最近邻/双线性插值）在支持列表里——本文档第 3/8 节最早提的"插值 + 1×1 卷积"替换 ConvTranspose，比第 11 节实际做的 PixelShuffle 重参数化**更安全**。如果 `DepthToSpace` 的 codegen 支持工作量评估下来较大，插值方案是现成的、已知能编译的备选，不需要等 `light` 补算子。

对照目前讨论过的候选改动：

| 改动 | 编译风险 | 原因 |
|---|---|---|
| encoder depthwise 5×5→3×3 | 低 | 仍是 `star.depthwise_conv2d`，只是 kernel_size 属性变了 |
| 减通道数/减 block 数 | 低（效率上可能有代价） | 算子类型不变；通道数落进 `Ci<16`/`Co<16` 会走专门但效率较低的兜底路径，不影响能不能编译 |
| ConvTranspose → Resize + conv | 低 | `star.resize` 已支持 |
| ConvTranspose → PixelShuffle/DepthToSpace | **已确认不行** | 就是第 11 节记录的这次 |
| 提早下采样，用 explicit SpaceToDepth/PixelUnshuffle | 高 | 和 DepthToSpace 同一类，不在列表里 |
| 提早下采样，改用 stride=2 卷积实现 | 低 | encoder 本来就全是 stride=2 卷积做下采样 |
| ShiftNet 式 shift（方案 C） | 待查 | 如果用 `star.pad`+`star.slice` 实现，两者都支持，可能可行；如果是专门的 shift 算子，不行 |
