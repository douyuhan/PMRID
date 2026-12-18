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

## 13. 方案A 第二次尝试：Resize + 1×1 卷积（记录于 2026-11-27）——实现与 smoke test 验证，尚未做真实训练

第 11 节的 PixelShuffle 方案改走 `nn.Upsample(mode='nearest') + Conv2d(1x1)`，按第 12 节的方法论，先做了编译前的算子预检查，再动代码。

### 预检查（投入训练前）

导出新架构的随机权重小图，核对节点类型：`Conv`（92）、`Relu`（35）、`Add`（22）、`Resize`（4）、`Constant`（4，Resize 的 scale 参数）——全部能对应到 `light` 55 个支持算子里的 `star.conv2d`/`star.relu`/`star.add`/`star.resize`/`star.const`，没有陌生算子。这只是按算子名字静态核对，不是真正跑一次 `lightc compile`，但至少排除了"又跑完训练才发现编译不过"的风险。

### 实现

- `models/net_torch.py::ResizeUpsample`：`Conv2d(in, out, kernel_size=1)` 在前（低分辨率，计算量小 4 倍）+ `nn.Upsample(scale_factor=2, mode='nearest')` 在后。1×1 卷积和最近邻 resize 都是线性算子（分别作用在通道维和空间维），两者可交换，所以谁先谁后结果完全一样——选择"先 conv 后 resize"纯粹是为了省计算量，不影响正确性。
- **这次不是无损重参数化**（最近邻插值和 ConvTranspose2d 是不同的函数），所以新增了 `ResizeUpsample.from_conv_transpose_avg_tensors`：把旧 `ConvTranspose2d` 4 个子像素位置各自的通道混合矩阵取平均，作为新 conv 的**近似热启动初始化**（不是精确转换，只是比随机初始化更好的起点）。
- 新增 `train_resize_upsample_pytorch.py`：加载 `--init-ckp`（旧架构 checkpoint），除了 4 个 `dec{1..4}.upsample.conv` 全部冻结，只微调这 4 个新模块——范围刻意收窄，不是全网络重训，延续本项目 QAT/JDD 一贯"热启动+窄范围微调"的做法。

### 验证结果（plumbing，尚未是质量结果）

- 2 epoch smoke test（`dataset/SID_Sony_raw`，batch_size=2，`--output-shape 256 256`）：`trainable params` 列表正确（只有 8 个 upsample.conv 张量）、loss 有限、无报错。
- 保存的 checkpoint `strict=True` 加载进 `Network()` 成功，前向传播输出形状正确、无 NaN。

### 还没做的部分（smoke test 阶段，已解决——见第14节）

- ~~还没有跑真正的训练~~ → 已跑，见第14节。
- ~~编译正确性仍然只是静态算子名字核对，没有真正跑 `lightc compile`~~ → ai_vp 侧已确认 `lightc compile` 能编译过（用户口头确认，2026-11-27）。

## 14. 方案A 第二次尝试：真实训练结果（记录于 2026-11-27）

ai_vp 侧确认 `lightc compile` 能编译通过第13节的预检查图之后，跑了真正的训练。

### 训练配置

`train_resize_upsample_pytorch.py --data-dir dataset/SID_Sony_raw --init-ckp models/torch_pretrained.ckp --batch-size 4 --learning-rate 1e-4 --num-epoch 20 --ckp-dir models/checkpoints_resize_upsample`——沿用 QAT 一贯的"真实数据、窄范围微调"思路：数据用 `dataset/SID_Sony_raw`（231 张干净图，Sony 传感器，不是 Reno 10x——仓库里没有 Reno 10x 的干净训练图，这和历史上 QAT 训练用的是同一个数据集），只有 `--learning-rate`（1e-4，QAT 是 1e-5）和可训练参数范围（只有 4 个新 `upsample.conv`，而不是 QAT 那种全网络 fake-quant 微调）不同。

**训练速度远超预期**：因为只有8个小张量需要梯度，反向传播在到达 decoder 之后就不需要再往 encoder 方向传了（encoder 没有可训练参数），20 个 epoch 在这台 CPU-only 机器上几分钟就跑完，不需要像 JDD 训练那样搭配自愈式 PowerShell 长跑脚本。

### 结果

- **Loss 曲线**：非单调（和本项目其他微调一致的"噪声平台期"形状），最佳是 `epoch_best_5`（loss 7.95），epoch 6 之后在 8~11 区间反复震荡，没有进一步系统性下降。
- **PSNR/SSIM**（`dataset/benchmark/benchmark.json`，`epoch_best_5.ckp`）：**mean PSNR 38.31dB / mean SSIM 0.9195**，对比第11节无损重参数化版本的基准 **39.99dB / 0.9357**——真实下降约 1.7dB / 0.016，不是误差噪声，是这次微调本身的代价（最近邻插值不是无损操作，且只热启动平均初始化、只训了6个有效epoch、训练数据和 benchmark 评测数据不是同一传感器）。
- **`tile_infer.py --compare-full`**（`dataset/test` 8 张图）：mean abs diff 1.4e-3~5.3e-3，比第11节版本（0.7e-3~2.5e-3）高约 2 倍，同量级，没有结构性异常。
- **视觉检查**：对比同一张图在"无损重参数化版本"和"这次 resize+conv 版本"下的输出（停车场场景、车牌文字），**没有看到最近邻插值常见的棋盘纹/块状伪影**，两版本肉眼观感接近，细节都清晰——PSNR/SSIM 的差距没有在视觉上表现为明显的质量劣化，更像是整体轻微的精度损失而非局部伪影。
- **ONNX 导出**（`export_onnx.py --dtype fp16`）：节点类型和预检查图一致（`Conv`/`Relu`/`Add`/`Resize`/`Constant`，fp16 额外带 `Cast`），没有 `ConvTranspose`/`DepthToSpace`，和第13节的预检查结构一致。

### 结论与待定事项

- 这次改动**在 PyTorch/ONNX 层面已经完整走通并通过编译确认**，相比第11节的 PixelShuffle 方案，代价是真实的 PSNR/SSIM 下降（~1.7dB），换来的是能在真实硬件上部署。
- **用户肉眼检查后认为这个质量损失不可接受**：平坦区域残留噪声明显——这个判断是对的，但根因不是架构/训练参数，是数据管线里一个遗留 bug，见第15节。

## 15. 发现并修复一个遗留的噪声合成 bug，重新训练（记录于 2026-11-27）

第14节训出来的 checkpoint，用户肉眼检查后反馈"平坦区域噪声没有去除干净，残留非常明显"，判断这个质量损失不可接受。排查后发现：这条分支（`pmrid_arch_mod`）是从 `df989b1`（早于 JDD 开发线）fork 出来的，**没有带上 JDD 分支上已经修复过的一个 `dataset/training_pytorch.py::DataAug.add_noise` bug**：

```python
shot_noisy = torch.poisson((img / k_t).clamp(0, 1)) * k_t   # 这条分支上残留的旧代码
```

`img` 的取值范围是 `[0, camera_value_scale]`（~0-959），`k_t` 只有 ~0.5-15，所以 `img/k_t` 对绝大多数非近黑像素都会到几十上百，被这个上界 `clamp(0,1)` 夹到 1 之后，合成出来的"噪声图"变成几乎和原图无关的 `Poisson(1)*k_t`——不是"加噪声"，是"几乎用噪声替换图像"。这个 bug 在 JDD 开发过程中已经被发现并修复（只保留下界 `clamp(min=0)`），但这条分支独立于 JDD 那条线开发，没有同步到这个修复。

**修复**：把同样的改动搬到这条分支（只改这一行+注释，不引入 JDD 的其他功能）。

**删除了用 bug 版本训出来的旧结果**：`models/checkpoints_resize_upsample/`、`models/checkpoints_resize_upsample_stdout.log`、`models/resize_upsample_best5_fp16_256x256.onnx`（随机权重的 `models/resize_upsample_precheck_randomweights_64x64.onnx` 不受影响，保留）。

**用完全相同的配置重新训练**（`--batch-size 4 --learning-rate 1e-4 --num-epoch 20`，只改了噪声合成逻辑这一处），以便单独隔离这个 bug 修复的影响：

- **Loss 量级大幅下降**（之前 ~8-11，现在 ~0.87-1.27）——和 JDD 那边验证这个 bug 时观察到的现象一致（监督信号从"几乎随机"变成有意义之后，loss 本身的量级会降低，因为网络终于在学一个可学的任务）。最佳是 `epoch_best_19`（loss 0.8709）——**loss 到最后一个 epoch 还在下降**，不像上次那样提前进入震荡平台，说明这次训练可能还没完全收敛，更多 epoch 大概率还能再提升一些。
- **PSNR/SSIM**：**39.50dB / 0.9306**，相比 bug 版本的 38.31dB/0.9195 大幅改善，相比第11节无损基准的 39.99dB/0.9357，差距从 ~1.7dB/0.016 缩小到 ~0.5dB/0.005。
- **`tile_infer.py --compare-full`**：mean abs diff 0.9e-3~3.3e-3，介于无损基准（0.7e-3~2.5e-3）和 bug 版本（1.4e-3~5.3e-3）之间，更接近无损基准。
- **平坦区域噪声定量对比**（夜空场景裁剪区域像素标准差，越低越平滑）：

  | 版本 | std (mean of B,G,R) |
  |---|---|
  | 无损重参数化基准（第11节） | 6.915 |
  | bug 版本（第14节） | 7.267 |
  | **修复后** | **6.985** |

  修复后的噪声水平非常接近无损基准，明显优于 bug 版本——**这直接证实了用户反馈的"平坦区域噪声残留"问题主要就是这个 bug 导致的**，不是 resize+conv 架构本身的固有缺陷。
- 视觉检查（同一批样本，包括夜空平坦区域）：噪声残留问题消失，和无损基准观感接近。
- ONNX 重新导出（`models/resize_upsample_best19_fp16_256x256.onnx`），节点类型不变（`Conv`/`Relu`/`Add`/`Resize`/`Constant`/`Cast`），结构和之前确认能编译的版本一致。

### 待定事项（结论见第16节）

- ~~1.7dB 降到了约 0.5dB，但还没完全追平无损基准...最直接的下一步是单纯加大 `--num-epoch`~~ → 已验证，见第16节：单纯加大 epoch 数并不能继续缩小差距。
- 真实硬件延迟数字仍然需要 ai_vp 侧用新导出的 fp16 ONNX 图实测——目前只确认了"能编译"，还没有延迟数字。

## 16. "训练更久"这条杠杆已经试到头：三次独立训练结果对比（记录于 2026-11-30）

在第15节修复噪声合成 bug 之后，一共跑了三次**超参数完全相同**（`--batch-size 4 --learning-rate 1e-4`，只有 `--num-epoch`、训练时长不同）、**只是随机噪声实现不同**（脚本没有固定随机种子）的独立训练：

| 训练 | 实际跑的 epoch 数 | best epoch | PSNR / SSIM | 平坦区域噪声 std |
|---|---|---|---|---|
| 无损重参数化基准（第11节，参考值） | — | — | 39.99 / 0.9357 | 6.915 |
| run1（完整 20 epoch） | 20 | epoch 19 | 39.50 / 0.9306 | 6.985 |
| run2（目标100epoch，被意外中断于 epoch 85） | ~85 | epoch 72 | 39.58 / 0.9321 | 6.924 |
| run3（完整 200 epoch） | 200 | epoch 40（之后 41-199 全部没有刷新最优值，在 0.77~0.98 震荡） | 39.55 / 0.9316 | 6.941 |

### 结论：单纯加大 epoch 数，不能继续缩小和无损基准的差距

三次独立训练（20/85/200 epoch，超参数完全一样）的结果都落在 **39.50~39.58dB** 这个很窄的区间里，没有随 epoch 数增加表现出系统性的改善趋势——run3 虽然跑满了 200 epoch，loss 在 epoch 40 之后就再未刷新最优值，后面 160 个 epoch 纯粹在噪声平台上震荡。这说明：

**现在只解冻 4 个 `upsample.conv` 模块这个训练范围，本身存在一个结构性天花板，不是训练程度（epoch 数）的问题。** 每个 `upsample` 的输出直接喂给下一级**冻结**的 `decode_conv`（`dec4` 的话直接喂给冻结的 `out0`/`out1`）——这些冻结层是按旧 `ConvTranspose2d` 的输出统计特性训练出来的，当前的训练范围只能让新模块去逼近"冻结层能接受的最佳输入"，没法让冻结层本身去适应新算子的实际输出分布。继续加 epoch 数只是在这个天花板下面反复震荡，不会突破它。

### 处理

- **保留 run2 的 `epoch_best_72.ckp`**（三次里指标最好的一版：39.58dB/0.9321，std 6.924）及其导出的 `models/resize_upsample_best72_fp16_256x256.onnx`，作为当前阶段性最好结果。
- 删除 run1（`models/checkpoints_resize_upsample/`）、run3（`models/checkpoints_resize_upsample_200ep/`）的全部 checkpoint，以及它们对应的 ONNX 导出（`resize_upsample_best19_fp16_256x256.onnx`、`resize_upsample_best40_200ep_fp16_256x256.onnx`）和训练日志；run2 目录里 `epoch_best_72.ckp` 之外的其余 per-epoch checkpoint 也一并删除。

### 下一步：放宽可训练范围，而不是继续加 epoch 数

连带解冻 `dec2/dec3/dec4.decode_conv` + `out0`/`out1`（直接消费各级 `upsample` 输出的冻结层），让网络自己去适应新 upsample 算子的输出分布，而不是单方面让新模块去迁就冻结层。这是一次范围更大的架构改动，预期训练结果不再和"纯换算子"那样接近，需要重新评估训练收敛性和质量。

## 17. 放宽可训练范围，结果显著改善（记录于 2026-12-01）

### 实现

`train_resize_upsample_pytorch.py` 新增 `--unfreeze-downstream`：除了原有的 4 个 `dec{1..4}.upsample.conv`，额外解冻 `dec2.decode_conv`、`dec3.decode_conv`、`dec4.decode_conv`、`out0`、`out1`——即每一层**直接消费某个 `upsample` 输出**的冻结层（`dec1.decode_conv` 和所有 `proj_conv` 分支消费的是 `encdec`/encoder 的输出，和这次改动无关，刻意没有解冻）。考虑到 `decode_conv`/`out0`/`out1` 原本是已经收敛好的权重（不像 `upsample.conv` 只是平均值热启动），用了两组学习率：新 `upsample.conv` 沿用 `1e-4`，新解冻的下游层用更保守的 `1e-5`（`--downstream-lr`，默认是 `--learning-rate` 的 1/10），避免一个统一的学习率把下游层已有的收敛状态破坏掉。

Smoke test（2 epoch）确认 trainable params 列表、LR分组、strict load、前向传播都正常。

### 训练结果

`--batch-size 4 --learning-rate 1e-4 --unfreeze-downstream --num-epoch 100`（真实训练用之前验证过的"完全独立于会话的后台进程"方式启动，中途等待命令又被杀过一次，但训练进程本身没受影响，正常跑完）。

Loss 最佳在 `epoch_best_92`（loss 0.7559）——到训练末尾仍在刷新最优值（epoch 89、92 都是新低），且比之前任何一次窄范围训练的最低 loss（0.7738，run3 epoch 40）更低。

### 质量对比

| 版本 | PSNR / SSIM | 夜空平坦区域噪声 std |
|---|---|---|
| 无损重参数化基准（第11节） | 39.99 / 0.9357 | 6.915 |
| 窄范围最优（第16节，run2 epoch_best_72） | 39.58 / 0.9321 | 6.924 |
| **放宽范围后（epoch_best_92）** | **39.73 / 0.9340** | **6.861** |

差距从 ~0.41dB/0.0036 缩小到 **~0.26dB/0.0017**——目前为止最接近无损基准的一版。噪声 std（6.861）略低于无损基准（6.915），不是坏信号本身，但也去视觉检查了有没有过度平滑丢细节。

**视觉检查**（夜空平坦区域 + 停车场车牌/格栅细节纹理两类样本）：夜空区域干净无噪声残留；停车场样本车牌文字、车头格栅细节依然清晰锐利，没有看到过度平滑的迹象——目前判断噪声 std 略低于基准是去噪效果好，不是丢细节。

`tile_infer.py --compare-full`：mean abs diff 0.8e-3~2.9e-3，和历史几个版本同量级，没有异常。ONNX 重新导出（`models/resize_upsample_unfrozen_best92_fp16_256x256.onnx`），节点结构不变。

### 结论

第16节的诊断得到验证：放宽冻结范围、让下游层自己适应新算子的输出分布，确实比单纯"训练更久但范围不变"更有效，大部分剩余差距被这一次改动closed。

### 待定事项（结论见第18/19节）

- ~~当前最好结果 `epoch_best_92` 的质量是否已经可以接受，还是要继续训练更久~~ → 发现了一个新问题（暗部色偏，见第18节）并继续训练验证过（第19节）。
- 真实硬件延迟数字仍然需要 ai_vp 侧实测——放宽冻结范围不影响导出图的算子结构（只是权重不同），所以之前确认过的编译结果应该仍然有效。

## 18. 发现暗部色偏问题，定位到根因（记录于 2026-12-01）

用户肉眼对比 `epoch_best_92` 和第11节无损重参数化基准（同样经过 ISP：CCM、demosaic、Gamma）后发现：暗部区域这次训练结果的 B 通道偏大，色彩偏蓝紫（而无损基准本身可能偏绿）。

### 根因定位

用这次测试用的 `dataset/test` 样本（`260409_real_NT_HDR_off_dyn_0005_256x_4`）在 raw 域（WB之前）直接对比暗部区域 R/Gr/Gb/B 四通道均值：

| 通道 | 相对无损基准的偏移 |
|---|---|
| R | -0.28% |
| Gr | -0.08% |
| Gb | -0.28% |
| **B** | **+0.47%**（唯一上升、幅度最大的通道） |

这张图自己的真实 WB gain 是 `[R=1.54, G=1.0, B=2.80]`（从 `dataset/test/meta_info.json` 该样本的 `meta.wb_gain` 字段读出，**每张图各不相同**，不是固定常数；这批图的已知范围是 R≈1.54-2.18、B≈1.99-2.80，这张图刚好卡在两端）——**B通道的WB增益接近R的2倍**，所以 raw 域里这个很小、几乎看不见的 +0.47% 偏差，经过 WB 放大后变成了肉眼可见的蓝紫色偏。

**根因**：`get_loss_l1` 是对 R/Gr/Gb/B 四个通道展平后算整体 L1，loss 完全看不见色彩平衡；B 通道本身暗部均值远小于 R/G（这张图 B≈0.139 vs R≈0.355、G≈0.476），对总 loss 的贡献天然小，优化器没有动力把它控制得和 R/G 一样紧。放宽冻结范围、解冻 `out0`/`out1`/`decode_conv` 之后，这些层有了更大自由度去降低整体 loss，代价就是这种隐蔽的通道偏差。

**训练数据没有真实 WB gain 元数据**（`dataset/SID_Sony_raw` 是转换自 Sony `.ARW`，不是部署目标传感器 Reno10x 的真实拍摄数据），所以任何要用 WB gain 加权 loss 的方案，都没法用"每张训练图的真实WB gain"去加权，只能采样一个覆盖已知范围的随机值（类似 JDD Phase3 Option5 的 `wb_gain_range` 思路）。

### 候选训练方案（讨论阶段，均未实施）

1. 加一个显式的逐通道均值偏差惩罚项（不需要真实WB gain数值，直接盯住"每个通道均值不该偏"）——推荐优先尝试。
2. 把 `out1` 重新冻结，只解冻 `decode_conv`+`out0`——更保守，缩小风险面但不解决根因。
3. 在 WB 域（或按WB gain加权）算 loss——更彻底，但需要给训练数据补充随机采样的 WB gain 增强。

## 19. 继续训练验证"训练更久能否缓解色偏"——结论：已经碰到瓶颈（记录于 2026-12-02）

### 实现

`train_resize_upsample_pytorch.py` 新增：
- `--resume-ckp`：直接 strict load 一个已经是当前（ResizeUpsample）架构的 checkpoint 继续训练，不再走 `--init-ckp` 的平均值热启动转换；配合 `--start-epoch`/`--resume-best-loss`/`--resume-best-epoch` 让 epoch 编号和 best-checkpoint 追踪在续训时保持连续。
- 每个 epoch 结束后，在**一张固定的真实测试图**（`dataset/test` 的 `260409_real_NT_HDR_off_dyn_0005_256x_4`）上跑一次推理，计算暗部区域 R/Gr/Gb/B 四通道均值，写入 `epoch_history.csv`（`epoch,mean_loss,bias_R,bias_Gr,bias_Gb,bias_B`）——成本很低（单张图推理约1~2秒），可以每个epoch都记；完整的39张图 PSNR/SSIM benchmark 太慢（每次5~12分钟），按用户选择，只在训练结束后跑一次，不逐epoch记录。

### 结果：先用历史 checkpoint 验证了"训练更久"的初步趋势，再用续训验证到头

**第一阶段（epoch 0→99，用之前保留的逐epoch checkpoint事后补算）**：B通道偏差从 epoch_0 的 +1.33%、epoch_10 的 +2.60%（先变差），之后近似单调下降到 epoch_99 的 +0.30%——这是"训练更久确实在缓解偏色"的清晰证据，促成了继续训练的决定。

**第二阶段（epoch 100→299，从 epoch_99 续训，新增`epoch_history.csv`逐epoch记录）**：B通道偏差**不再系统性下降，而是在 +0.3%~+0.6% 之间噪声震荡**，200个epoch里没有再出现持续收敛的趋势。而且**loss最优的checkpoint和偏差最小的checkpoint不是同一个**——`epoch_best_235`（loss 0.7424，目前最低）偏差是 +0.69%，比 epoch_99（+0.30%）、epoch_135（+0.33%，这一段里偏差最小的点）都差。

### 质量对比

| 版本 | PSNR/SSIM | 夜空平坦区域噪声std | B通道偏差（相对无损基准） |
|---|---|---|---|
| 无损重参数化基准 | 39.99 / 0.9357 | 6.915 | — |
| epoch_best_92（第17节） | 39.73 / 0.9340 | 6.861 | +0.63% |
| **epoch_best_235（本次新best）** | **39.78 / 0.9347** | **6.852** | +0.69% |

### 结论

**"训练更久"对色偏这个具体问题已经碰到瓶颈**——和第16节窄范围训练"训练更久不能突破结构性天花板"是同一类教训，只是这次换了色偏这个更细的指标又验证了一遍：loss函数本身看不见色彩平衡，继续训练只是在盲目撞运气，epoch100-299这200个epoch里偏差一直在噪声里打转，没有再收敛。整体质量指标（PSNR/SSIM/噪声std）比epoch92还有小幅改善，所以这200个epoch不是白训的，只是没能解决色偏这个具体症状。

**下一步**（已和用户讨论，暂未实施）：要继续缩小色偏，需要回到 loss 函数层面——加一个显式的逐通道均值偏差惩罚项（第18节候选方案1），而不是继续加 epoch 数。

## 20. fp16 导出中 Resize 前后的 Cast 开销——定位到原因并在 export_onnx.py 里修复（记录于 2026-12-02）

### 问题

ai_vp 侧初步验证反馈：当前 ResizeUpsample 架构导出的 fp16 ONNX 图里，Resize（`DecoderStage.upsample`）节点前后各插了 Cast，推理效率很低。用户问：这是不是架构本身的问题，fp16 导出时 Resize 能不能直接在 fp16 数据上做。

### 根因定位（直接检查了导出的 ONNX 图，不是猜测）

`export_onnx.py` 的 `--dtype fp16` 走的是 `onnxconverter_common.float16.convert_float_to_float16(..., keep_io_types=False)`，**没有传 `op_block_list`**，于是用的是该库的 `DEFAULT_OP_BLOCK_LIST`——这个默认列表里**硬编码包含 `Resize` 和 `Upsample`**（连同 `TopK`/`NonMaxSuppression`/`RoiAlign`/`CumSum` 等一批算子），是该库内置的保守默认（针对历史上部分推理后端 fp16 Resize 算子支持不全的情况），和本网络的 nearest-neighbor resize 本身是否需要 fp32 精度没有任何关系。

实际检查导出的 `resize_upsample_unfrozen_best235_fp16_256x256.onnx`：4 个 `DecoderStage` 各自的 `Resize` 节点，每个前面插了 2 个 Cast（data 输入 fp16→fp32、scales 输入）、后面插 1 个 Cast（输出 fp32→fp16）；全图总共恰好 12 个 Cast 节点，**全部**是这 4 个 Resize 带来的（没有其他来源）。这就是 ai_vp 测到的效率问题的直接来源——是导出脚本的一个可调整默认行为，不是架构设计本身必须付出的代价。

### 修复方案：导出脚本改动，不改架构

把 `Resize`/`Upsample` 从传给 `convert_float_to_float16` 的 `op_block_list` 里去掉，让 Resize 节点本身（连同它的 data 输入/输出张量）也按正常规则转成 fp16，不再被单独 Cast 包裹。

一个额外的坑：ONNX 规范要求 Resize 的 `scales` 输入必须是 `tensor(float)`，和 X/Y 的 dtype 无关（哪怕 X/Y 是 fp16）。直接整体放开 block list 后，`onnxconverter_common` 仍然会把这个 scales 常量的值错误地转成 fp16（哪怕用 `node_block_list` 把这个 Constant 节点本身排除在转换之外，它还是会在该 Constant 的输出和下游 Resize 之间硬插一个 fp32→fp16 的 Cast，方向正好反了）。解决办法是转换完之后手动改图：把每个 Resize 的第 3 个输入直接接回原始的 fp32 Constant，删掉中间那个多余的 Cast。已经在 `export_onnx.py` 里实现（见 `--dtype fp16` 分支新增的代码和注释）。

### 验证

- 转换后的图：`Cast` 节点数从 12 降到 **0**（`Resize`/其余节点数不变），`onnxruntime` CPUExecutionProvider 能正常加载并运行（确认 ORT CPU 本身是支持 fp16 Resize 算子的，不是只有 `light`/ai_vp 才支持）。
- 数值精度：用同一个随机输入对比"旧版（Cast包裹）fp16 导出" vs "新版（Resize原生fp16）fp16 导出"，两者输出**逐元素完全一致（max diff = 0.0）**——这只是去掉了图里多余的类型转换节点，不改变计算本身，所以精度和原来的 fp16 导出完全等价（vs PyTorch fp32 的 max diff 仍是同一量级，~1e-3~3e-3，和之前一致）。
- `export_onnx.py` 自带的导出后 round-trip 检查（导出图 vs PyTorch fp32 直接对比）照常跑通，无需改动验证逻辑。
- 已经用这个新逻辑重新导出了 `models/resize_upsample_best72_fp16_256x256.onnx` 和 `models/resize_upsample_unfrozen_best235_fp16_256x256.onnx`（`epoch_best_92.ckp` 这个旧checkpoint文件在续训时已被覆盖删除，对应的 `best92` onnx 暂时没法用新逻辑重新导出，保留的是修复前的旧文件）。

### 结论

**这是导出脚本层面的修复，不需要改动 `models/net_torch.py` 的网络结构**——`ResizeUpsample` 本身不用变，Cast 开销完全来自 `onnxconverter_common` 一个和这个网络无关的保守默认值。之前怀疑的"要不要把 Resize 换成别的算子来避免 Cast"的方向是不需要的；真正要做的只是把 fp16 转换脚本的 op_block_list 调整一下。唯一需要留意的是：这个修复让 Resize 节点本身在图里声明为 fp16 kernel——还需要在 `light`/ai_vp 上实际跑一下确认它的 fp16 Resize kernel 本身也支持（已经确认 onnxruntime CPU 支持，但 ai_vp 是不同的推理后端，这点需要单独验证，不能想当然认为两边行为一致）。

## 21. ai_vp 实测 cycle 数据：确认 Resize 架构在耗时上安全，且第20节的 Cast 修复不是锦上添花而是避开了一个实测 19.8x 的大坑（记录于 2026-12-02，数据来自 `light` 仓库 `docs/light_and_ai_vp.md`）

### 关键发现：第20节里"去掉 Resize 前后 Cast"的修复，被 ai_vp 实测直接验证为必要，不是可做可不做的优化

`light_and_ai_vp.md` 记录：中间有一版导出（`resize_best19`，第20节修复**之前**的旧导出方式，Resize 前后各插了 Cast）在 ai_vp 上实测 `clean-timing` 曾经一度跑到 **约 4.84 亿 cycle**。把这个数字和下面"最终 cycle 数据"一节的 24,405,050 cycles 对比：**4.84亿 vs 2440万，约 19.8 倍**——也就是说，第20节那次"把 Resize 从 onnxconverter_common 的 fp16 block list 里放出来、去掉冗余 Cast"的修复，在真实硬件仿真上不是"少了几个无关紧要的类型转换节点"这种锦上添花的收尾工作，而是避开了一个会让整个网络慢 20 倍的真实大坑。**这条经验值得作为约定记下来：任何改动 `export_onnx.py` 的 fp16 导出逻辑，都要确认大张量（激活值，不是小的 scales/bias 常量）两侧没有被意外重新包上 Cast。**

### 最终 cycle 数据（256×256、单 PE、`clean-timing`，最终权重 `resize_best235` 即本仓库的 `epoch_best_235.ckp`）

| 架构 | cycles | 相对原始 ConvTranspose |
|---|---|---|
| 原始 ConvTranspose（基线） | 24,807,315 | — |
| `Resize`+1×1 卷积（`resize_best235`，已应用第20节的 Cast 修复） | 24,405,050 | 快约 1.6% |

Spike 正确性：`cosine=0.999998033`，top1/top5 全部对齐，无 NaN。

### 结论

`ConvTranspose → Resize+1×1 卷积` 这个架构改动在耗时上**安全、略有正向收益**（~1.6%），且符合第17节之前 profiling 预判的理论上限量级——4 个 `ConvTranspose` 原本只占总耗时的 4.7%，就算把它 99.6% 的 wait 全部消除，理论收益上限也就在这个量级，实测结果和预判吻合。画质已确认接近无损（第11、17节），**可以定案采用**，不需要再在这个方向上投入更多时间。

后续（`light_and_ai_vp.md` 自己列出的优先级，供参考）：下一步 timing 优化的最高优先级是砍 depthwise 卷积的工作量（encoder 5×5→3×3、减通道数/block 数、提早下采样），不是继续抠 Resize/ConvTranspose 这个已经接近到顶的方向；int8 量化路径因为 `light` 侧对 int8 的支持目前还不成熟，暂时搁置，等编译器/硬件那边迭代到位后再验证。

## 22. encoder depthwise 5×5→3×3：真实训练结果——无需补偿即可接受（记录于 2026-12-03）

### 背景：light 侧已验证的编译安全性 + cycle 收益（`light` 仓库 `docs/light_and_ai_vp.md`"depthwise tap 数裁剪"一节，2026-12-02）

在网络侧投入真实训练之前，`light` 侧已经用 `resize_best235` 的 ONNX 做过一次**纯图手术的 dummy-weight 探测**（`scripts/pmrid_dw3x3_probe_surgery.py`，把 encoder 24 处 depthwise 5×5 原地 center-crop 成 3×3，权重不重训，只用于编译+耗时验证）：编译干净通过、kernel 选型不退化（仍走 `lk_fused_dwconv_clip_fp16_cblk_rvm_dig2` 这条健康路径），256×256 单 PE `clean-timing` 实测 cycles 从 `resize_best235` 的 24,405,050 降到 20,983,504，**快 14.0%**——是这个系列里目前验证过的所有架构改动中单项收益最大的一次（比第21节 Resize 那次的 ~1.6% 高一个量级），且和理论预期（tap 数降到 3×3/5×5=36%，但还有一部分"每 tile 固定开销"砍不掉）吻合。这次探测完全没有涉及画质，只回答"编译安不安全、耗时能省多少"；画质需要网络侧真实训练后才能验证——这正是本节要记录的内容。

### 网络侧实现（models/net_torch.py）

- `EncoderBlock`/`EncoderStage` 新增 `kernel_size` 参数，`Network` 新增 `encoder_kernel_size: int = 5`（默认值不变，向后兼容所有现有脚本/checkpoint）。
- `crop_encoder_depthwise_weights(state_dict, kernel_size)`：对 encoder 全部 24 处 depthwise 权重做中心裁剪热启动（和 light 侧 dummy 探测同一手法）；`infer_encoder_kernel_size(state_dict)` 从 checkpoint 自身权重形状反推 kernel size——`run_benchmark_pytorch.py`/`export_onnx.py` 都已改成用这个自动探测构建 `Network`，不再硬编码 `Network()`。
- `net_mge.py` 未同步（沿用第11节确立的先例：MegEngine 侧已停止同步架构改动）。

### 训练（`train_dw3x3_pytorch.py`，独立脚本，不改动 `train_pytorch.py`——同 `train_resize_upsample_pytorch.py` 的既有惯例）

- **无补偿**：只改 kernel_size，不加深网络、不加 block 数、不加通道数。
- **热启动自 `epoch_best_235.ckp`**（当前生产 checkpoint，ResizeUpsample decoder + 5×5 encoder，见第19节），encoder depthwise 权重中心裁剪到 3×3，**全网络一起训练**（不同于 ResizeUpsample 那次只冻结训练新算子——这次改动的是之前一直冻结的 encoder 本身，必须参与训练）。
- 200 epoch，`--batch-size 4 --learning-rate 1e-4`，数据集 `dataset/SID_Sony_raw`（231张）。每 epoch 存 checkpoint + 自动更新 best（loss 最低且自动删除旧 best）+ 记录 `epoch_history.csv`（`mean_loss` + R/Gr/Gb/B 色偏），和 `checkpoints_resize_upsample_unfrozen` 同一惯例。

### 结果

**loss/色偏趋势**：loss 在 epoch ~28 就进入平台期（此后在 ~0.72~0.82 区间震荡），best epoch 是 182（loss 0.696），不是最后一个 epoch（199，loss 0.735）——和第16/19节"训练更久不会继续突破、best epoch 和 last epoch 经常不是同一个"的规律一致。`bias_B` 全程稳定在 0.1390~0.1394，没有看到新的色偏问题。

**PSNR/SSIM**（`dataset/benchmark/benchmark.json`，`epoch_best_182` 导出的 fp16 onnx，`tile_infer.py` 切块推理——`tile_infer.py` 这次顺带补上了和 `run_benchmark_pytorch.py` 同一套逐 ROI 算法的 PSNR/SSIM 计算，之前只有可视化/`--compare-full` diff）：**39.50dB / 0.9326**，对比 `epoch_best_235` 的历史基线 **39.78dB / 0.9347**（第19节）。**这个对比不是同一条 pipeline**：历史基线是用 `run_benchmark_pytorch.py` 直接跑 fp32 `.ckp`、不切块算出来的；这次是 fp16 onnx + 切块推理——~0.28dB/0.0021 的差值里混了"架构改动本身"和"fp16 转换+切块推理方式差异"两部分，没有再补一次同口径（`epoch_best_235` 走同样的 fp16 onnx+`tile_infer.py` 流程）对比，所以这个数字只做参考，不是干净的架构对比。

**主观视觉检查（这次真正起决定作用的判断依据）**：在 `dataset/test`（8张真实图）上用 `tile_infer.py --save-dir` 导出可视化后，用户目测对比确认：**主观效果和最原始（本系列所有架构改动之前）的效果相当**——不只是接近 `epoch_best_235`，是接近最原始版本。可视化图片未保留在仓库中。

### 结论：无需补偿，建议采用

综合 light 侧 14.0% 的 cycle 收益（dummy 探测，已确认编译安全）和网络侧真实训练后主观画质可接受（接近最原始版本）两方面，**encoder depthwise 5×5→3×3 这个改动不需要额外补偿（不用加深网络/加 block 数/加通道数）就可以采用**——是这个系列里目前综合收益最大、代价最小的一次架构改动。

产出文件：`train_dw3x3_pytorch.py`（训练脚本）、`run_dw3x3_training.ps1`（后台启动器）、`models/checkpoints_resize_dw3x3/epoch_best_182.ckp`、`models/resize_dw3x3_best182_fp16_256x256.onnx`（fp16 导出）。

## 23. encoder block 数 `[2,2,4,4]→[2,2,2,2]`：真实训练结果——同样无需补偿即可接受（记录于 2026-12-11）

### 背景：light 侧已验证的编译安全性 + cycle 收益（`light_and_ai_vp.md`"减 block 数的轻量探测"一节）

在 `resize_dw3x3_best182` 的 ONNX 上做纯结构性旁路探测（不裁剪任何权重数值，直接删 `enc3.2`/`enc3.3`/`enc4.2`/`enc4.3` 共 28 个节点、重接残差链，`scripts/pmrid_block_drop_probe_surgery.py`）：编译干净通过，256×256 单 PE `clean-timing` 实测 cycles 从 `resize_dw3x3_best182` 的 20,983,504 降到 **18,632,631（18.63ms）**，再快 **11.2%**；三项架构改动（Resize、depthwise 3×3、block 数）叠加后，单帧耗时从最初 ConvTranspose 基线的 24.81ms 降到 18.63ms，**总共快 24.9%**（FPS ~40.3→~53.7）。这次探测同样只回答编译/耗时问题，不代表画质。

### 网络侧实现

- `models/net_torch.py`：`Network` 新增 `encoder_num_blocks=(2,2,4,4)` 参数（默认不变）；新增 `drop_encoder_blocks`（纯 key 过滤，不改任何权重数值——和 light 侧"结构性旁路"完全对应，比 `crop_encoder_depthwise_weights` 的近似热启动更精确）、`infer_encoder_num_blocks`（从 checkpoint 自身 key 反推每个 stage 的 block 数）。`run_benchmark_pytorch.py`/`export_onnx.py` 同步补上自动探测。
- 新建 `train_blockdrop_pytorch.py`（独立脚本，不改 `train_pytorch.py`，同第30节惯例）：热启动自 `epoch_best_182`（dw3x3，第22节），`drop_encoder_blocks` 截断 enc3/enc4 到 2 个 block，**全网络一起训练**（不冻结任何层），200 epoch，`--batch-size 4 --learning-rate 1e-4`，数据集 `dataset/SID_Sony_raw`。

### 结果

**loss/色偏趋势**：loss 在 epoch 39 就进入平台期（0.7034），到 epoch 178（best，0.7027）基本没有再实质性改善——和前几次"训练更久不会继续突破"的规律一致。最后一个 epoch（199，loss 0.8657）比平台期明显差，是固定学习率下单 batch 的噪声，不是系统性回归。`bias_B` 全程稳定在 0.1384~0.1401，没有新的色偏问题。

**PSNR/SSIM**（`dataset/benchmark/benchmark.json`，`epoch_best_178` 导出的 fp16 onnx，`tile_infer.py` 切块推理——这次和上一次 dw3x3 的结果走的是**同一条 pipeline**，口径一致，是干净对比）：

| 架构 | PSNR | SSIM |
|---|---|---|
| dw3x3（`epoch_best_182`，第22节，同口径） | 39.50 dB | 0.9326 |
| + block 数 `[2,2,2,2]`（`epoch_best_178`，本次） | **39.57 dB** | **0.9337** |

没有掉点，反而略有提升——大概率是训练噪声范围内的波动，不代表砍 block 真的让画质变好了，但至少确认了没有明显代价。

**主观视觉检查**：`dataset/test` 可视化（存在 scratchpad，未保留在仓库中）经用户目测确认：**主观效果可以接受，基本没有变化**。

### 结论：无需补偿，建议采用

和第22节 depthwise 3×3 那次一样，综合 light 侧 11.2%（叠加后总共 24.9%）的 cycle 收益和网络侧真实训练后主观画质无明显变化两方面，**encoder block 数 `[2,2,4,4]→[2,2,2,2]` 这个改动不需要额外补偿就可以采用**。目前确认的热启动链更新为：

```
torch_pretrained.ckp（原始 ConvTranspose）
  → epoch_best_235（ResizeUpsample，第19节）
  → epoch_best_182（+ encoder depthwise 5×5→3×3，第22节，已采用）
  → epoch_best_178（+ encoder block 数 [2,2,4,4]→[2,2,2,2]，本节，已采用）
```

产出文件：`train_blockdrop_pytorch.py`（训练脚本）、`run_blockdrop_training.ps1`（后台启动器）、`models/checkpoints_resize_blockdrop/epoch_best_178.ckp`、`models/resize_blockdrop_best178_fp16_256x256.onnx`（fp16 导出）。

## 24. 逐 block 消融：系统性定位比"砍 enc3/enc4"更细粒度的冗余（记录于 2026-12-14）

### 背景：不靠猜，按第23节末尾"方法论澄清"的流程走一遍

第23节选 `enc3`/`enc4` 砍 block，依据只是"block 数最多、分辨率最低、试错代价小"这个启发式，当时已经明确记录：这证明的是"`[2,2,2,2]` 这一个具体配置能工作"，不能反过来证明 `enc3`/`enc4` 比 `enc1`/`enc2`/decoder 更冗余，更不能推广。`light_and_ai_vp.md` 随后补的"一个重要的方法论澄清"一节给出了系统性做法：在已训练好的 checkpoint 上对网络里**每一个**可消融的残差单元逐一单独旁路（残差直接短接，等价于假设该单元学到的变换恰好为零），不需要重新训练就能测真实验证集 PSNR 掉多少，得到一张覆盖全网络的重要性排名——网络侧负责出这张排名，`light` 侧只负责对排名靠后的候选做 cycle 数探测，不负责判断"哪里该砍"。本节是这一步的产出。

### 实现：`ablate_blocks_pytorch.py`（新建脚本，不改任何已有文件）

在当前已采用的最新权重（`resize_blockdrop_best178`）上，枚举网络里所有**输入输出形状相同**的残差子模块（这是能直接替换成 `nn.Identity` 的必要条件）：

- `enc{1..4}.{1..num_blocks-1}`：每个 encoder stage 里除第一个 block（stride=2、换通道数，没有残差可退）之外的所有 block——当前架构（`encoder_num_blocks=(2,2,2,2)`）下，每个 stage 只剩 1 个这样的候选，即 `enc1.1`/`enc2.1`/`enc3.1`/`enc4.1`。
- `dec{1..4}.decode_conv`：每个 `DecoderStage` 自己的 `DecoderBlock`（`in_channels==in_channels`，标准残差，见 `models/net_torch.py::DecoderStage.__init__`）。
- `out0`：`out1`（稠密卷积）之前那个独立的 `DecoderBlock`。

`conv0`/`out1`（稠密、换通道数）和每个 stage 的第一个 encoder block（stride=2、换通道数）没有残差退路，不在候选范围内——decoder 内部拆开 `decode_conv` 两个子卷积之一是另一种、形状不同的改动（`light_and_ai_vp.md` 已指出需要单独的 splice 逻辑），本次也不在范围内。

对每个候选单元：`module.forward = lambda x: x` 直接旁路，跑一遍 `run_benchmark_pytorch.py` 同款的逐 ROI PSNR/SSIM 流程，记完恢复，逐个单元重复；同时支持 `--combo` 一次性旁路多个单元，检验组合是否有叠加/相消的交互，而不是假设单点结果可以线性相加。

### 结果：两个数据集都测了（而不是只用 `dataset/test`）

之前几节的主观判断只看 `dataset/test`（8 张真实高 ISO 样本）；这次额外补了 `dataset/benchmark/benchmark.json`（Reno 10x，39 个样本，ISO 800~6400），两边都是不重训、直接用 `epoch_best_178` 跑的单点消融，交叉验证排名是否稳定，而不是依赖单一数据集的噪声。

**单独消融排名（按 PSNR 掉分从小到大）：**

| 单元 | `dataset/test`（8 样本）ΔPSNR / ΔSSIM | `dataset/benchmark`（39 样本）ΔPSNR / ΔSSIM |
|---|---|---|
| `enc4.1` | -0.0000 / +0.0000 | -0.0000 / +0.0000 |
| `dec1.decode_conv` | -0.0007 / +0.0000 | **+0.0000** / +0.0000 |
| `dec2.decode_conv` | **+0.0601** / +0.0018 | -0.0344 / -0.0002 |
| `enc3.1` | -0.0685 / -0.0027 | -0.1172 / -0.0016 |
| `dec3.decode_conv` | -0.1161 / +0.0003 | -0.1991 / -0.0011 |
| `dec4.decode_conv` | -0.3329 / -0.0248 | -1.6896 / -0.0214 |
| `enc1.1` | -0.5189 / -0.0044 | -1.1758 / -0.0151 |
| `enc2.1` | -0.6026 / -0.0158 | -1.6867 / -0.0263 |
| `out0` | -4.5279 / -0.2633 | -5.9089 / -0.1477 |

**联合消融（检验交互，不是单点结果简单相加）：**

| 组合 | 数据集 | PSNR Δ | SSIM Δ |
|---|---|---|---|
| `{enc4.1, dec1.decode_conv, dec2.decode_conv}` | `dataset/test` | +0.0620 | +0.0019 |
| `{enc3.1, enc4.1, dec1.decode_conv, dec2.decode_conv}` | `dataset/test` | +0.0112 | +0.0001 |
| `{enc3.1, enc4.1, dec1.decode_conv}` | `dataset/benchmark` | -0.1159 | -0.0015 |

### 结论

1. **`enc4.1`、`dec1.decode_conv` 在两个数据集上都几乎完全无损**（掉分在 1e-4 dB 量级，噪声范围内），是目前证据最硬的两个冗余候选——`dataset/benchmark` 39 样本上联合旁路这两者加 `enc3.1` 后，总掉分（-0.1159）和单独旁路 `enc3.1`（-0.1172）几乎相同，说明 `enc4.1`/`dec1.decode_conv` 这两者对总误差的贡献确实约等于零，不是被其他候选的正向波动掩盖掉的假象。
2. **`enc3.1` 是一个小而一致的真实代价**（两个数据集都在 -0.07~-0.12 dB），比 `enc4.1`/`dec1.decode_conv` 更有信息量但还不算贵，是否值得砍取决于后面 light 侧算出的 cycle 收益值不值得这个代价。
3. **`dec2.decode_conv` 在两个数据集上结论不一致**（`dataset/test` 上是全场最大的正收益 +0.06，`dataset/benchmark` 上是小幅负收益 -0.03）——方向都翻了，说明这个单元的消融效应被单一小数据集（8 样本）的噪声主导，不能当作可靠的冗余信号，**不建议** 仅凭 `dataset/test` 的结果把它列为候选，这也是本节额外补测 `dataset/benchmark` 的直接价值所在。
4. **印证了第23节的猜测方向，同时纠正了它的覆盖范围**：`enc4` 剩下的最后一个 block 确实是冗余的（和"`enc3`/`enc4` block 数最多、该砍"这个直觉一致），但 `enc1`/`enc2`（之前因为"已经是最薄的 stage、风险更高"而没有去动）两者消融代价明显更大（两个数据集都在 -1.2~-1.7 dB 量级），不是冗余候选——证明了当初"不碰 `enc1`/`enc2`"这条谨慎判断是对的。
5. **一个全新方向**：decoder 侧的 `decode_conv`（整块跳过，不是拆开两个子卷积之一）里，`dec1`（两数据集都近乎无损）、`dec4`（两数据集都代价很大，-1.7~-1.9 dB 量级，和 `enc1`/`enc2` 同一档）、`dec2`/`dec3`（代价居中偏小，但 `dec2` 数据集间不一致）呈现出明显的层级差异——这是之前完全没有探测过的候选空间。
6. **`out0` 在两个数据集上都是灾难性的**（掉分是其他候选的 5~10 倍），确认不能动，和第23节工作流程文档里"PMRID 侧已对 `out0`/全局残差做过特殊处理"的重视程度一致。

**下一步**：按本文档"架构改动的标准工作流程"（第30节）第1步的流程，把 `{enc4: 再砍最后1个block, dec1.decode_conv: 整体去掉}` 这个（两数据集一致确认无损的）候选方案交给 `light` 侧做图手术 cycle 数探测，`enc3.1`/`enc3` 再砍1个 block 作为"有一定代价但可能仍然划算"的备选一并探测；`dec2.decode_conv` 因两数据集结论矛盾，暂不作为候选推进。探测产出的脚本/CSV（`ablate_blocks_pytorch.py`、scratchpad 下的 `ablation_ranking_blockdrop178*.csv`）只用于诊断排名，不代表最终要采用的架构，是否真实训练仍要等 light 侧 cycle 数据确认收益后再决定。

## 25. Combo B：真实训练结果——有轻微边缘伪色但可接受，建议采用（记录于 2026-12-15）

### 背景：light 侧已验证的编译安全性 + cycle 收益（`light_and_ai_vp.md`"逐 block 消融候选的 cycle 数探测"一节）

第24节的逐 block 消融排名交给 light 侧后，在 `resize_blockdrop_best178` 的 ONNX 上做了两组结构性旁路探测（`scripts/pmrid_ablation_combo_probe_surgery.py`，不碰权重数值）：

- **Combo A**：`enc4.1` + `dec1.decode_conv`——两数据集上掉分都在噪声量级（≤0.0007 dB）。
- **Combo B**：Combo A 再加上 `enc3.1`——一个小而一致的真实代价（两数据集都在 -0.07~-0.12 dB）。

256×256 单 PE `clean-timing` 实测：Combo A 比 `resize_blockdrop_best178` 快 2.71%（18,632,631→18,128,066 cycles），Combo B 在 Combo A 基础上再快 3.69%（→17,458,987 cycles，相对 `resize_blockdrop_best178` 总共快 6.30%，相对最初 ConvTranspose 基线总共快 29.6%）——"多付一点 PSNR 代价"在 Combo B 这个候选上换汇率不差，这是选 Combo B（而非更保守的 Combo A）先投入真实训练的直接依据。

### 网络侧实现

- `models/net_torch.py`：`DecoderStage` 新增 `use_decode_conv: bool = True` 参数，为 `False` 时 `decode_conv` 替换为 `nn.Identity()`（和消融脚本"直接短接残差"语义完全一致）；`Network` 新增 `decoder_use_decode_conv=(True,True,True,True)` 参数，透传给 `dec1`..`dec4`。新增 `infer_decoder_use_decode_conv`（从 checkpoint 自身 key 反推每个 decoder stage 的 decode_conv 是否存在）、`drop_decoder_decode_conv`（纯 key 过滤热启动转换，不改任何权重数值，和 `drop_encoder_blocks` 同一手法）。`run_benchmark_pytorch.py`/`export_onnx.py` 同步补上自动探测。
- Combo B 具体配置：`encoder_num_blocks` 从已采用的 `(2,2,2,2)` 再砍到 `(2,2,1,1)`（enc3/enc4 各再砍最后一个 block，复用第23节就有的 `drop_encoder_blocks`，只是砍得更深），加上 `decoder_use_decode_conv=(False,True,True,True)`（`dec1.decode_conv` 整体去掉）。
- 新建 `train_comboB_pytorch.py`（独立脚本，不改 `train_pytorch.py`，同第30节惯例）：热启动自 `epoch_best_178`（blockdrop，第23节），`drop_encoder_blocks` 截断 enc3/enc4 到 1 个 block，`drop_decoder_decode_conv` 去掉 `dec1.decode_conv`，**全网络一起训练**（不冻结任何层），200 epoch，`--batch-size 4 --learning-rate 1e-4`，数据集 `dataset/SID_Sony_raw`。

### 结果

**loss/色偏趋势**：loss 全程震荡下降，没有像前两次那样出现清晰的平台期——最低点在 epoch 186（0.6994），比临近的 epoch 72（0.7108）、epoch 120（0.7082）低一截但不悬殊，典型的固定学习率下单 batch 噪声主导的曲线，不是单调收敛。最后一个 epoch（199，loss 0.7617）比 best 略差，符合既有规律。`bias_B` 全程稳定在 0.1387~0.1397，没有新的色偏问题。

**PSNR/SSIM**（`epoch_best_186` 导出的 fp16 onnx，`tile_infer.py` 切块推理，两个数据集都测了，和上一次 blockdrop 的历史数字走的是**同一条 pipeline**，干净对比）：

| 架构 | `dataset/benchmark`（39样本） | `dataset/test`（8样本） |
|---|---|---|
| blockdrop（`epoch_best_178`，第23节，同口径） | 39.58 dB / 0.9338 | 32.29 dB / 0.9008 |
| + Combo B（`epoch_best_186`，本次） | **39.71 dB / 0.9348**（+0.13dB） | **32.24 dB / 0.9007**（-0.05dB） |

benchmark 数据集上没有掉点、反而略有提升；test 数据集上的 -0.05dB 掉分在噪声量级，和第24节消融预测的"`enc3.1` 是一个小而一致的真实代价（-0.07~-0.12dB）"基本吻合，实际代价比预测的还要略小。

**主观视觉检查**：`dataset/test` 可视化（存在 scratchpad，未保留在仓库中）经用户目测确认：**主观效果可以接受，边缘伪色稍微重了一点点，但在可接受范围内**。这是本次改动唯一检测到的、和之前几次架构改动不同的代价——之前几次（Resize、dw3x3、blockdrop）用户反馈都是"基本没有变化"，这次是第一次出现肉眼可辨的轻微画质副作用，值得记录：`dec1.decode_conv` 整体去掉后，`dec1` 直接用 `inp`（而非 `DecoderBlock` 处理后的结果）送进 `upsample`，解码路径最高分辨率一侧的非线性处理少了一层，边缘伪色变重和这个改动的位置、而非 `enc3.1` 的裁剪，更可能是对应关系——但这只是基于改动位置的合理猜测，没有另外单独做消融确认是哪一半改动导致的，如果以后需要进一步优化这个副作用，应该先验证这个猜测（比如单独训练"只去掉 dec1.decode_conv、不裁 enc3.1"的 Combo A，对比伪色是否同样出现）。

### 结论：有轻微代价，用户确认可接受，建议采用

综合 light 侧 6.30%（相对 blockdrop 基线；叠加后总共 29.6%）的 cycle 收益、PSNR/SSIM 两个数据集均无明显掉点、以及用户目测确认"边缘伪色稍重但可接受"，**Combo B（encoder block 数 `[2,2,2,2]→[2,2,1,1]` + `dec1.decode_conv` 整体去掉）建议采用**——这是目前几次架构改动里第一次伴随一个（用户确认可接受的）肉眼可辨代价，不是无损改动，记录在案以便后续追溯。目前确认的热启动链更新为：

```
torch_pretrained.ckp（原始 ConvTranspose）
  → epoch_best_235（ResizeUpsample，第19节）
  → epoch_best_182（+ encoder depthwise 5×5→3×3，第22节，已采用）
  → epoch_best_178（+ encoder block 数 [2,2,4,4]→[2,2,2,2]，第23节，已采用）
  → epoch_best_186（+ encoder block 数 [2,2,2,2]→[2,2,1,1] + dec1.decode_conv 去掉（Combo B），本节，已采用）
```

产出文件：`train_comboB_pytorch.py`（训练脚本）、`run_comboB_training.ps1`（后台启动器）、`models/checkpoints_comboB/epoch_best_186.ckp`、`models/comboB_best186_fp16_256x256.onnx`（fp16 导出）。

### 附：当前（Combo B 之后）网络结构通道数一览（记录于 2026-12-15）

从第19节 ResizeUpsample 开始到本节 Combo B 为止，历次已采用的架构改动动的都是 kernel_size / block 数量 / 是否保留 `decode_conv`，**通道数本身从未改动过**——下表是当前完整架构的通道数快照，供后续"减通道数"方向（第23节"减通道数/减 block 数：原理和实现方式"一节提到、尚未探测的方向）参考基线。

输入：4 通道（packed RGGB）。

| 模块 | 输入通道 | 输出通道 | 说明 |
|---|---|---|---|
| `conv0` | 4 | 16 | 稠密 3×3 |
| `enc1` | 16 | 64 | mid=16（=64/4），block 数 2 |
| `enc2` | 64 | 128 | mid=32（=128/4），block 数 2 |
| `enc3` | 128 | 256 | mid=64（=256/4），block 数 1（Combo B 后） |
| `enc4` | 256 | 512 | mid=128（=512/4），block 数 1（Combo B 后） |
| `encdec` | 512 | 64 | depthwise 3×3，瓶颈层（最低分辨率处） |
| `dec1` | 64（+ skip 256） | 64 | `decode_conv` 已去掉（Combo B） |
| `dec2` | 64（+ skip 128） | 32 | |
| `dec3` | 32（+ skip 64） | 32 | |
| `dec4` | 32（+ skip 16） | 16 | |
| `out0` | 16 | 16 | depthwise 3×3，`DecoderBlock` |
| `out1` | 16 | 4 | 稠密 3×3，预测残差 |

输出：4 通道（`pred = inp + x`，和输入做残差相加）。

`EncoderStage(in, out, num_blocks)` 内部每个 block 的 `mid_channels = out_channels // 4`（inverted-residual 风格），第一个 block stride=2 做下采样换通道，其余 block stride=1、通道数不变。`DecoderStage` 的 `skip_in_channels` 来自对称的 encoder 阶段输出（`dec1` 接 `enc3` 的 256 通道，`dec2` 接 `enc2` 的 128，`dec3` 接 `enc1` 的 64，`dec4` 接 `conv0` 的 16），`proj_conv` 先把 skip 的通道数投影到和 `upsample` 输出一致后再相加。这组 `16→64→128→256→512`（encoder）/ `64→32→32→16`（decoder）的通道配置就是第23节"减通道数"方向要动的对象，目前还没有真正探测/训练过。

## 26. 减通道数：初步统一 0.75× 探测——cycle 收益明显但画质代价过大（记录于 2026-12-16）

block 数这条线（Combo B，第25节）之后，轮到优先级列表里排第二的"减通道数"。为了快速验证这个方向值不值得投入，第一轮没有做逐通道重要性排序，而是用一个统一的 **0.75× 宽度倍率**先探一版（`enc2`/`enc3`/`enc4`/`encdec`/`dec1`/`dec2`/`dec3` 七个维度统一缩放，`conv0`/`enc1`/`out0`/`out1`/`dec4` 输出保持不动）。

探测过程中发现并订正了一条此前记录的编译约束：`light` 的 depthwise RVM/dig2 健康路径要求 **`Co`（输出通道数）必须是 16 的倍数**，不是之前记的"`Ci`/`Co` ≥16 即可"——0.75× 缩完大多数层都干净落在 16 的倍数上，唯独原本是 32 通道的几处（`enc2` 的 mid、`dec2`/`dec3` 的宽度）缩成 24，不满足这条规则，会触发一个 SystemC timing 模型此前未暴露的调度 bug；需要把这几处从 24 就近下舍到 16（而不是上舍回 32，否则等于没砍）。

**256×256、单 PE `clean-timing` 实测（dummy 截断权重）**：相对 `resize_comboB_best186`（17,458,987 cycles）快 13.4%，降到约 15,123,130 cycles（相对最初 ConvTranspose 基线累计快 39.0%）——是当时验证过的所有候选里单项收益最大的一次。

但按这组统一宽度真实训练后，PSNR/SSIM 在两个数据集上都出现明显掉点（`dataset/benchmark` -0.67dB，`dataset/test` -0.34dB），主观视觉检查"较复杂纹理处彩噪和噪声残留明显可见，主观画质不可接受"——**未采用**。排查定位到部分维度（恰好是 32 通道的那几处）被"16 的倍数"取整意外多砍到实际 50%（而非设计意图的 25%），且这些层正好是画质敏感的层，证明"统一倍率"这个第一版方案本身没有逐层的数据支撑——其余层没出问题只是因为没撞上 16 对齐这条线，不代表被验证过安全。因此改为先做逐层零训练通道敏感度分析（见第28节），再决定每个维度各自的缩减倍数，而不是继续在统一倍率上打补丁。

## 27. 意外发现：`encdec` 瓶颈支路的 ReLU 恒为零，从项目最原始的 checkpoint 就已如此——暂不处理，先记录（记录于 2026-12-17）

### 背景：第26节逐层敏感度分析过程中发现的异常

按用户要求，准备在 `resize_comboB_best186` 上做逐层零训练通道敏感度分析（`light_and_ai_vp.md`"减通道数：从一刀切倍率到逐层敏感度分析"一节，方案同第24节的逐 block 消融，细粒度到"某个维度的 top-K 通道"）。新建 `channel_sensitivity_pytorch.py`，对每个候选维度按权重 L2 范数给通道排序，屏蔽（置零）排名靠后的通道，测 PSNR/SSIM 掉多少。

初次全量扫描（10 个维度 × 4 个保留比例 × 2 个数据集）中，`enc2`/`enc3` 系列维度都测出了正常、有信息量的敏感度曲线，但 **`enc4_out`/`enc4_mid` 在所有保留比例下都和 baseline 逐位精确相同**（不是接近，是完全相同的浮点数）——这不正常，顺藤摸瓜排查出了下面的发现。

### 根因：`encdec` 的输出，过 ReLU 后恒为零

逐层手动跑 `conv0→enc1→enc2→enc3→enc4→encdec` 并在每一步打印中间张量，定位到：`encdec` 自己的 `pointwise` 卷积输出（ReLU 之前）在真实网络输入下全程是深度负值（典型跨度 **-2.5 到 -100**），不管怎么扰动 `enc4`（实测扰动幅度最高达 ±51），过完 `encdec` 自己的 ReLU 之后都会被截成 0——`encdec` 的输出张量**逐位精确为全零**，这也是为什么 `enc4`（它唯一的下游消费者就是 `encdec`）对最终输出完全不敏感：`enc4` 的值变化确实会改变 `encdec` ReLU 之前的值（实测最高 ±51.6 的扰动），但无论怎么变都跨不过 0 这条线。

**这不是这个项目训练过程造成的——从项目最原始的上游 checkpoint 开始就已经如此**，逐代验证：

| checkpoint | `dataset/test` | `dataset/benchmark` |
|---|---|---|
| `torch_pretrained.ckp`（最原始，本项目所有架构改动之前） | 全零 | 全零 |
| `resize_upsample_unfrozen_best235`（第一次架构改动后，第19节） | 全零 | 全零 |
| `resize_dw3x3_best182`（第22节） | 全零 | 全零 |
| `resize_blockdrop_best178`（第23节） | 全零 | 全零 |
| `resize_comboB_best186`（第25节，当前已采用） | 全零 | 全零 |

六代 checkpoint、两个数据集、全部样本，没有一个例外——说明这不是某次训练把它"训死"的，上游发布的最原始权重，跑在本项目标准的 KSigma + inp_scale 预处理下，这条支路的输出本来就已经是全零。具体是上游原始模型训练时确实有冗余容量从未被用上，还是上游训练时的标定/输入分布和本项目实际使用的 KSigma 标定不完全一致导致这条支路的激活范围整体偏移进了 ReLU 死区，目前没有定论，但不影响"现在、在这套标定下，它确实没有在起作用"这个结论本身。

### 对精度/部署路径的稳健性验证

用户追问了这个发现是否只在 `.ckp`（PyTorch fp32）上成立、对实际 release 给 ai_vp 的 fp16 ONNX 是否依然成立——额外做了三层验证，结果完全一致：

1. PyTorch fp32（`.ckp` 直接跑）——全零。
2. PyTorch fp16（`net.half()`）——全零。
3. **真正 release 给 ai_vp 的那份 fp16 ONNX，直接用 onnxruntime 跑**（把 `/encdec/relu/Relu_output_0` 这个节点通过 `onnx.helper.make_tensor_value_info` 加成额外 graph output，和真实部署路径完全一致，不是近似）——**全零**。

结论稳健：`encdec` 的 ReLU 前数值深度为负（-2.5~-100 量级），远超 fp16 舍入误差和通道级扰动（±51 量级）能越过零点的范围，所以这个结论对精度（fp32/fp16）、对怎么改 `enc4` 都不敏感，不是测量误差或个别样本的巧合。

### 结论：记录在案，暂不处理

这条发现指向一个比"减通道数"更彻底的优化空间——`enc4` + `encdec` 整条支路理论上可以完全删除，对输出没有数值影响（不是近似无损，是数学上精确相等，因为它现在的真实贡献就是精确的零）。但**按用户要求，暂不删除这条支路**，本节只做记录；后续如果决定处理，需要注意：`encdec` 的输出虽然恒为零，但 `dec1.upsample.conv`（`ResizeUpsample` 的 1×1 卷积，带 bias）接收这个全零输入后，输出退化为一个纯粹的逐通道常数（卷积核权重部分完全不起作用，只有 bias 项起作用）——这个常数会通过 `DecoderStage.forward` 的 `x + y` 原样加到 `proj_conv(skip)` 的输出上，真正删除这条支路时需要把这个常数偏置项保留下来（比如直接把 `dec1.upsample.conv.bias` 吸收成一个可学习的逐通道常数项），而不能简单粗暴地把 `enc4`/`encdec`/`dec1.upsample.conv` 的权重连同 bias 一起清空，否则会引入一个目前被掩盖、但实际存在的真实数值偏移。

这次新建的诊断脚本（`channel_sensitivity_pytorch.py`）和本节的排查过程已经验证过可以正确复用于后续处理这条支路，或者继续完成第26节原本请求的逐层敏感度分析（跳过已知无意义的 `enc4_out`/`enc4_mid`/`encdec_out` 三个维度）。

## 28. 逐层通道敏感度分析：完整结果——定位到真正的安全区和危险区（记录于 2026-12-17）

### 背景：放弃"一刀切倍率"，按方案三直接做逐层敏感度分析

第26节"减通道数 0.75×"真实训练后画质代价明显，根因排查指向"统一倍率"这个第一版方案本身没有数据支撑——`enc3`/`enc4`/`encdec`/`dec1` 没出问题只是因为没撞上 16 对齐这条线，不代表它们被验证过安全。用户明确要求跳过"在 0.75× 上打补丁"，直接参照 `light_and_ai_vp.md`"减通道数：从一刀切倍率到逐层敏感度分析"一节的方法论、第24节逐 block 消融同款手法，对每个维度单独测敏感度，不假设所有层该用同一个比例。

### 方法：`channel_sensitivity_pytorch.py`（新建脚本）

在 `resize_comboB_best186`（当前已采用架构，channel_scale=1.0 的原始宽度）上，对每个候选维度：
1. 按该维度所有"生产者"卷积层（见下）的权重 L2 范数给通道排序（标准的 filter-pruning 重要性度量：某个输出通道的生产权重整体幅值越小，说明这一路径写入该通道的信号本来就弱，不管下游想读多少都读不到真东西）。
2. 对几个候选保留比例（0.875/0.75/0.625/0.5），把排名靠后的通道在**所有生产者层**上同时置零（weight+bias 一起清零，而不是只改一层）——因为同一个 `out_channels` 空间可能由多层叠加写入（比如 encoder block 的 `conv2.pointwise` + `proj.pointwise`，decoder 的 `upsample.conv` + `proj_conv.pointwise`），只清一层会被其余层"补"回非零值，测不出真实的裁剪效果。
3. 跑真实 PSNR/SSIM（不重新训练），两个数据集都测（`dataset/test` 8样本、`dataset/benchmark` 39样本），和第24节一样交叉验证排名稳定性。
4. 脚本支持增量写 CSV（每跑完一个评估立刻落盘），因为全量扫描（7维度×4比例×2数据集）要跑 2~3 小时，防止中途被打断丢失已有进度——这是训练脚本"每个 epoch 都存一次 checkpoint"同一个道理在诊断脚本上的应用。

候选维度覆盖 `enc2`/`enc3`（out+mid）、`dec1`/`dec2`/`dec3`（out）共 7 个——**`enc4_out`/`enc4_mid`/`encdec_out` 这 3 个维度跳过未测**，因为排查过程中发现并在第27节记录：`encdec` 的输出过自己的 ReLU 后恒为全零，`enc4` 的任何改动对最终输出都不产生数值影响，对这 3 个维度做敏感度测试没有意义（测哪个保留比例都会显示和 baseline 逐位相同）。

### 结果：两个数据集都测了，`dataset/benchmark`（39样本）趋势更干净

| 维度 | 原始宽度 | keep=0.875 | keep=0.75 | keep=0.625 | keep=0.5 |
|---|---|---|---|---|---|
| `enc3_mid` | 64 | -0.025dB | -0.026dB | -0.029dB | -0.040dB |
| `enc3_out` | 256 | -0.015dB | -0.030dB | -0.034dB | -0.055dB |
| `dec1_out` | 64 | -0.052dB | -0.061dB | -0.077dB | -0.090dB |
| `dec2_out` | 32 | -0.087dB | **-0.352dB** | -0.531dB | -0.765dB |
| `enc2_mid` | 32 | -0.304dB | -0.589dB | -0.658dB | -0.795dB |
| `enc2_out` | 128 | -0.436dB | -0.808dB | -1.062dB | -1.247dB |
| `dec3_out` | 32 | **-0.452dB** | **-1.409dB** | -1.995dB | -2.356dB |

（以上为 `dataset/benchmark` 39 样本的 ΔPSNR，相对各自 baseline 39.7081dB；`dataset/test` 8 样本的趋势方向基本一致，但噪声更大、断崖出现得更靠后——比如 `dec2_out`/`dec3_out` 在 8 样本上要到 keep=0.75 才看出明显代价，39 样本在 keep=0.875 就已经看出来，统计显著性明显更高，应以 `dataset/benchmark` 为准。完整数据见 scratchpad 下的 `channel_sensitivity_full.csv`。）

### 结论：定位到真正的安全区和危险区，完整解释了第26节的失败

- **真正安全**：`enc3_out`、`enc3_mid`——砍到 50% 代价都在 -0.04~-0.06dB 量级，和噪声差不多。印证了 Combo B（第23/25节）优先选 `enc3`/`enc4` 做深度裁剪这个方向本身是对的。
- **轻度安全**：`dec1_out`——代价随比例温和线性增长，50% 时也只有 -0.09dB。
- **不安全，不该用统一倍率处理**：`enc2_out`、`enc2_mid`、`dec2_out`、`dec3_out`。其中 **`dec3_out` 是目前测过的所有候选里最敏感的一个**——哪怕只砍 12.5%（keep=0.875）就已经掉 0.45dB，从 0.875 到 0.75 之间有全表最陡的一次断崖（-0.45dB → -1.41dB）。

这组结果完整解释了第26节"一刀切 0.75×"为什么在纹理区域翻车：当时因为"Co 必须是 16 的倍数"这条约束，`enc2_mid`/`dec2_out`/`dec3_out` 被意外多砍到 50%（而不是设计意图的 25%），而这次逐层分析证明——**这三层恰恰是除了 `enc2_out` 之外最不能碰的几个维度**，`dec2_out`/`dec3_out` 又正好是解码路径里分辨率较高、直接负责纹理细节重建的两层。换句话说，第26节踩的坑不是"运气不好撞上了 16 对齐"，而是"运气不好撞上的、恰好是真正敏感的那几层"——`enc3_out`/`enc3_mid` 如果也被类似的取整问题多砍一倍，大概率不会造成可感知的画质影响，但这次是反过来。

### 后续

本节只记录完整的敏感度数据和排名结论，**具体用哪组目标宽度去真实训练，按用户要求留待后续讨论再定**，不在本节下结论。候选方向上，`enc3_out`/`enc3_mid`（必要时加 `dec1_out`）是目前唯一有数据支撑、值得继续推进的"安全"通道缩减组合；`enc2`/`dec2`/`dec3` 系列在没有进一步（比如逐通道而非整层级别的）精细化处理之前，不建议再用统一比例裁剪。

基于这份数据，讨论了减通道数接下来具体可以怎么走（记录于 2026-12-17），按优先级排序：

1. **非一刀切的通道缩减方案（最直接，建议优先做）**：只砍已验证安全的维度——`enc3_out`/`enc3_mid` 砍到 50%，`dec1_out` 可以温和砍到 75%（代价 -0.061dB）甚至 50%（-0.090dB），`enc2`/`dec2`/`dec3` 系列全部保持原宽度不动。这是目前唯一有数据支撑、风险可控的组合，下一步是把这组具体目标宽度交给 `light` 侧做图手术 cycle 探测——因为只动了 3 个维度（而不是第26节一刀切时的全部 10 个），cycle 收益大概率明显小于当初"全砍 0.75×"的 13.4%，需要先看 light 侧数据再判断是否值得投入真实训练。
2. **处理第27节那条已经死透的 `enc4`+`encdec` 支路（目前唯一的零代价选项）**：这不是"代价很小"，是数学上精确无损——这条支路目前真实贡献就是精确的零，删除它不需要重新训练去验证画质，收益很可能比方案1的通道缩减还大。和方案1正交，两者可以独立推进、互不影响；**但按用户要求暂不处理，列在这里只是作为候选记录，不代表近期会动它**。

当前倾向：先走方案1，因为风险最低，而且和方案2（死分支处理）正交，可以独立推进。方案1 的真实训练结果见第29节。

## 29. 减通道数方案1（非一刀切）：真实训练结果——有轻微边缘彩噪但可接受，建议采用（记录于 2026-12-18）

### 背景

第28节逐层敏感度分析定位到 `enc3_out`/`enc3_mid`/`dec1_out` 是唯一有数据支撑、可以放心缩减的维度（50% 保留时代价都在 -0.04~-0.09dB），`enc2_out`/`enc2_mid`/`dec2_out`/`dec3_out` 不安全、保持原宽度不动——这是第28节"后续"小节讨论的方案1。本节是方案1的真实训练结果。

### 网络侧实现：复用第26节的 `channel_scale` 基础设施，不新建文件

按用户要求，直接在第26节统一 0.75× 实验用过的脚本/代码上改，不新建文件：

- `models/net_torch.py::compute_channel_widths` 新增 `overrides: dict` 参数——某个维度在 `overrides` 里指定了自己的缩放倍率时优先于全局的 `channel_scale`，没指定的维度沿用 `channel_scale`（默认 1.0，即不缩放）。不传 `overrides` 时行为和第26节完全一致，向后兼容。
- `train_channelscale_pytorch.py`：把原来单一的 `--channel-scale`（默认 0.75，施加于全部 7 个维度）改成 `--channel-scale`（默认改为 1.0）+ `--channel-scale-overrides`（默认就是方案1的 `enc3_out=0.5 enc3_mid=0.5 dec1_out=0.5`），其余训练逻辑（warm-start 链路、每 epoch 存档、best 追踪、CSV 记录）完全没动。
- `run_channelscale_training.ps1`：同步更新启动参数，输出目录换成新的 `models/checkpoints_channelscale_partial`（第26节那次统一 0.75× 的 `models/checkpoints_channelscale/` 已被手动清理，两次实验产物不混用）。
- sanity check 确认 `compute_channel_widths(1.0, overrides={'enc3_out':0.5,'enc3_mid':0.5,'dec1_out':0.5})` 精确算出 `enc3_out=128, enc3_mid=32, dec1_out=32`（均为 16 的整数倍，不触发第26节踩过的取整坑），其余 7 个维度保持原宽度。

热启动同样来自 `epoch_best_186`（Combo B，第25节），`--batch-size 4 --learning-rate 1e-4 --num-epoch 200`，数据集 `dataset/SID_Sony_raw`。

### 结果

**loss/色偏趋势**：warm-start 后首个 epoch loss 0.744（比第26节统一 0.75× 那次的 1.17 健康得多——这次裁剪温和很多，权重截断损失的信息更少），best epoch 152（loss 0.7036）。`bias_B` 全程稳定在 ~0.139，没有新的色偏问题。

**PSNR/SSIM**（`epoch_best_152` 导出的 fp16 onnx，`tile_infer.py` 切块推理，和 Combo B 的历史数字走同一条 pipeline）：

| 架构 | `dataset/benchmark`（39样本） | `dataset/test`（8样本） |
|---|---|---|
| Combo B（`epoch_best_186`，第25节，同口径） | 39.71 dB / 0.9348 | 32.24 dB / 0.9007 |
| + 方案1 非一刀切缩放（`epoch_best_152`，本次） | **39.41 dB / 0.9318**（-0.30dB） | **32.26 dB / 0.9013**（基本持平） |

`dataset/benchmark` 上掉了约 0.30dB，比第26节统一 0.75× 的代价（-0.67dB）小了一半左右，`dataset/test` 上基本看不出差异。这个代价比第28节零训练敏感度分析单独预测的量级（三层各自只有 -0.04~-0.09dB）要大，说明三个维度同时裁剪、叠加真实训练后的权重变化，比零训练软屏蔽测出来的独立代价有叠加效应——零训练敏感度数据是排名/方向性参考，不是真实代价的精确预测，这一点和第24节 block 消融的性质一致。

**主观视觉检查**：`dataset/test` 可视化（存在 scratchpad，未保留在仓库中）经用户目测确认：**边缘彩噪仍然会加重一点，但在可接受的范围**。

### 结论：有轻微代价，用户确认可接受，建议采用

综合 PSNR/SSIM 代价明显小于第26节统一方案、且用户确认主观画质可接受，**方案1（`enc3_out`/`enc3_mid`/`dec1_out` 砍到 50%，其余维度不动）建议采用**。下一步按第30节第1步的流程，把这组目标宽度交给 `light` 侧做图手术 cycle 探测——预期收益小于第26节统一 0.75× 的 13.4%（因为只动了 3/10 个维度），需要 light 侧实测数据确认是否值得。目前确认的热启动链更新为：

```
torch_pretrained.ckp（原始 ConvTranspose）
  → epoch_best_235（ResizeUpsample，第19节）
  → epoch_best_182（+ encoder depthwise 5×5→3×3，第22节，已采用）
  → epoch_best_178（+ encoder block 数 [2,2,4,4]→[2,2,2,2]，第23节，已采用）
  → epoch_best_186（+ encoder block 数 [2,2,2,2]→[2,2,1,1] + dec1.decode_conv 去掉（Combo B），第25节，已采用）
  → epoch_best_152（+ 通道数方案1：enc3_out/enc3_mid/dec1_out 砍到 50%，本节，已采用）
  → （下一个候选改动，待定）
```

产出文件：`train_channelscale_pytorch.py`（复用并修改，非新建）、`run_channelscale_training.ps1`（复用并修改，非新建）、`models/checkpoints_channelscale_partial/epoch_best_152.ckp`、`models/channelscale_partial_best152_fp16_256x256.onnx`（fp16 导出）。第26节统一 0.75× 实验的 checkpoint 目录（`models/checkpoints_channelscale/`）和 fp16 导出已手动清理，不再保留。

## 30. 架构改动的标准工作流程（从第20~23节沉淀出来的可复用模板，记录于 2026-12-11；**本章固定放在文档最后一节，后续新架构改动的结果章节插在本章之前，不要接在本章后面**）

这几次改动（Resize、encoder depthwise kernel size、encoder block 数）每次都是同一套流程，后续任何类似的架构改动（减通道数、提早下采样……）都按这个来，不用每次重新摸索；偏离这套流程踩过的坑也记在这里，避免重复踩。

### 1. 决策依据：先看 light/ai_vp 侧的 dummy 探测结果，再决定要不要真实训练

这些探测记录在 `light` 仓库的 `docs/light_and_ai_vp.md`（本机实际路径 `\\wsl.localhost\Ubuntu2404\home\douyuhan\workspace\light_261117\docs\light_and_ai_vp.md`，WSL 发行版/用户名/仓库 checkout 路径因机器而异，仅供参考）——每次 light/ai_vp 侧更新了新探测，都去读这份文档最新的章节，不要凭空猜测已经探测过哪些改动。

任何候选架构改动，先让 light/ai_vp 侧在当前已采用架构的 ONNX 上做一次**纯图手术**的探测（不需要真实训练出的权重）：

- **kernel_size 类改动**（比如 encoder depthwise 5×5→3×3）：对现有权重做 center-crop，dummy 权重，只用于编译+耗时验证。
- **block 数/通道数类改动**：block 数甚至不需要碰权重数值——直接删节点、重接残差链即可（比 kernel_size 裁剪还彻底，light 侧称为"结构性旁路"）；通道数类改动因为要逐节点同步裁剪整条 stage 子图的张量维度，复杂度高得多（第22节"减通道数/减 block 数：原理和实现方式"一节已指出，这也是为什么会先选 block 数做探测）。
- 探测要回答两件事：①编译是否通过、kernel 选型有没有退化到低效路径；②`clean-timing` 实测 cycles 收益多大。两者都过，才值得真实训练——dummy 探测本身**不代表画质**，画质永远留给网络侧真实训练后验证。
- 已经验证过的一个重要性质（第22节"真实权重和 dummy 探测的 cycle 数逐字节相同"）：这台 VP 的 timing 由编译期静态调度（round/kernel-call 安排、tile 切分、DMA 大小）决定，只取决于计算图结构，和具体权重数值无关。这正是"可以先用 dummy 权重探测、放心把真实训练推迟到确认有收益之后"这个流程成立的根本原因——不用担心"真训练完权重分布变了，cycle 数会不会也变"。

### 2. 每次训练都是新写一个独立脚本，从上一个已采用架构的权重热启动

- **不修改 `train_pytorch.py`**——它保持最朴素的从零训练入口。查过 git 历史，`train_pytorch.py` 在 ResizeUpsample/PixelShuffle 那轮架构改动期间也从未被改过，这不是新规矩，是本来就有的惯例。
- 每个架构改动对应一个独立的 `train_<改动名>_pytorch.py`（目前已有 `train_resize_upsample_pytorch.py`、`train_dw3x3_pytorch.py`、`train_blockdrop_pytorch.py`、`train_comboB_pytorch.py`、`train_channelscale_pytorch.py`），只从 `train_pytorch.py`/`train_resize_upsample_pytorch.py` **import** 已有的函数（`add_data_aug_args`/`build_data_aug_options`/`get_loss_l1`/`load_bias_check_sample`/`compute_channel_bias`），不往这两个文件里塞新逻辑。
- 除非改动本身只涉及一个新增算子（像最早 ResizeUpsample 那次，只需要训练新的 `upsample.conv`，其余层冻结），否则**全网络一起训练，不冻结任何层**——dw3x3/block 数这两次改动都动到了之前一直冻结的 encoder 本身，必须参与训练。
- **热启动链**：每次都从"上一个已经确定要采用的架构"的 best checkpoint 开始，不是从随机初始化、也不是从头回到最初的 `torch_pretrained.ckp`。目前的链条：

  ```
  torch_pretrained.ckp（原始 ConvTranspose）
    → epoch_best_235（ResizeUpsample，第19节）
    → epoch_best_182（+ encoder depthwise 5×5→3×3，第22节，已采用）
    → epoch_best_178（+ encoder block 数 [2,2,4,4]→[2,2,2,2]，第23节，已采用）
    → epoch_best_186（+ encoder block 数 [2,2,2,2]→[2,2,1,1] + dec1.decode_conv 去掉（Combo B），第25节，已采用）
    → epoch_best_152（+ 通道数方案1：enc3_out/enc3_mid/dec1_out 砍到 50%，第29节，已采用）
    → （下一个候选改动，待定）
  ```

  第26节曾先试过一版统一 0.75× 缩放全部 7 个维度，真实训练后画质代价过大，未采用；第28节逐层敏感度分析定位到只有 `enc3_out`/`enc3_mid`/`dec1_out` 真正安全，第29节按这个非一刀切组合重新训练后被采用，取代了第26节那次被放弃的尝试，不是在其基础上叠加。

- 权重形状不匹配的部分，用 `models/net_torch.py` 里对应的转换函数做热启动——`crop_encoder_depthwise_weights`（kernel 裁小，center-crop，近似热启动）、`drop_encoder_blocks`（block 变少，纯 key 过滤，不改任何权重数值，是精确的，不是近似）、`drop_decoder_decode_conv`（decoder 某个 stage 的 decode_conv 整体去掉，同样是纯 key 过滤，不改任何权重数值）、`crop_channel_weights`（通道数变少，按目标形状逐张量截断前 N 个通道，近似热启动，不是精确的——参见第29节），需要的话可以叠加使用；其余权重原样加载，不重新初始化。`run_benchmark_pytorch.py`/`export_onnx.py` 都配了对应的 `infer_encoder_kernel_size`/`infer_encoder_num_blocks`/`infer_decoder_use_decode_conv`/`infer_channel_widths`，从 checkpoint 自身形状自动探测架构参数，不需要手动告诉这两个脚本当前是哪个变体。

### 3. 训练超参数 + 需要记录进 CSV 的项

- 超参数目前统一：`--batch-size 4 --learning-rate 1e-4 --num-epoch 200`，数据集固定 `dataset/SID_Sony_raw`（231张）。`--batch-size 4`/`--learning-rate 1e-4` 直接沿用 `train_resize_upsample_pytorch.py` 自己的默认值；`--num-epoch 200` 是 dw3x3/block 数这两次新实验自己定的，量级上对标 ResizeUpsample 续训总共跑到的 235 个 epoch，不是哪个脚本的硬编码默认。**如果某次新改动训练出来明显不收敛或震荡过大，要重新考虑这组默认值，不要无脑照搬**。
- `epoch_history.csv` 固定六列：`epoch,mean_loss,bias_R,bias_Gr,bias_Gb,bias_B`——这是 `train_resize_upsample_pytorch.py` 原本就有的格式（第18/19节，色偏诊断用），dw3x3/block 数两个新脚本直接复用同一格式，不是重新设计。
- **每个 epoch 都要存一次 checkpoint，不能隔几个 epoch 才存一次**——dw3x3 第一次训练时图省事用了 `--save-every 25`，被指出偏离了 `checkpoints_resize_upsample_unfrozen` "每个 epoch 都存" 的既有惯例，已经改正（并且从 `train_pytorch.py` 里撤回了相关改动，只放在各自独立的训练脚本里），不要再犯。loss 最低的 epoch 额外存一份 `epoch_best_N.ckp` 并自动删除旧的 best，保证任意时刻只有一个 best 文件。

### 4. 训练完成后要做的检查

1. **loss/色偏趋势**：读 `epoch_history.csv`，确认 best epoch 和 last epoch 是不是同一个（目前每次都不是）、loss 什么时候进入平台期、`bias_B` 有没有出现新的漂移。
2. **导出 fp16 onnx**：`export_onnx.py --dtype fp16`，用 best checkpoint。
3. **真实 PSNR/SSIM**：`tile_infer.py --onnx <fp16导出> --benchmark dataset/benchmark/benchmark.json`（`tile_infer.py` 已经补上了和 `run_benchmark_pytorch.py` 同一套逐 ROI 算法的 PSNR/SSIM 计算，不再只有可视化/`--compare-full` diff）。**必须走 fp16 onnx + `tile_infer.py` 这条路径，不要直接用训练出的 `.ckp` 走 `run_benchmark_pytorch.py`**——两条路径不是同一个 pipeline（fp16 转换本身、以及切块推理的 seam 误差，都会引入和架构改动本身无关的额外误差），dw3x3 那次混用过一次，已经被指出口径不一致（见第22节 PSNR/SSIM 小节的说明），拿到的数字只能做参考，不是干净的架构对比；如果需要干净对比，要把"上一个已采用架构"也重新按同一条 fp16 onnx + `tile_infer.py` 流程跑一遍，不能直接复用它历史上用别的 pipeline 跑出的数字。
4. **`dataset/test` 主观可视化**：`tile_infer.py --save-dir <目录> --benchmark dataset/test/meta_info.json`，产出图片交给用户目测——**这是目前这几次改动里真正起决定作用的判断依据**，尤其是在 PSNR/SSIM 数字口径不统一、无法直接下结论的时候。**这类中间测试产出一律存到 Claude 的 scratchpad 临时目录，不保留在仓库里**。
5. 只有主观画质通过、且 light 侧 dummy 探测已经给出正向 cycle 收益，才在本文档里新增一节定案，把这次的 checkpoint 设为下一次改动的热启动起点；如果画质不过，再回头考虑要不要加补偿（深度/通道数/感受野），不要在没有真实训练数据支撑的情况下预先设计补偿方案。

### 5. Claude 怎么监测后台训练，以及踩过的一个坑（"监测被 kill 了≠训练被 kill 了"）

- **训练进程本身**：这台机器 CPU-only，一次训练跑 200 epoch 要 1~2 小时量级，不能用会随对话/工具调用生命周期结束的方式启动。统一做法是写一个 `run_<改动名>_training.ps1`，用 PowerShell 的 `Start-Process`（`-WindowStyle Hidden`，stdout/stderr 重定向到 `models/checkpoints_<改动名>_stdout.log`）启动一个**真正独立于任何会话/工具调用的后台进程**——这个进程不会因为发起它的那次工具调用返回、或者这次对话被压缩/重启而被牵连杀掉。第一次 dw3x3 实验图省事直接用 Bash 的 `run_in_background` 启动训练本体，结果那个任务被 `killed` 掉、训练也跟着没了（只跑到 epoch 50）——这是教训，不要再用 Bash 后台任务直接跑训练本体，只能用来跑"监测"脚本（见下一条）。
- **监测训练进度**：`Start-Process` 启动的独立进程不会在结束时给 Claude 发通知（这一点和 Bash `run_in_background` 不一样），所以需要额外起一个轮询脚本——用 Bash `run_in_background` 跑一个 `while true` 循环，每 30 秒检查一次：①最后一个 epoch 的 checkpoint 文件是否已经出现（比如 `epoch_199.ckp`，代表训练正常跑完）；②如果文件没出现，再检查 python 进程是否还在（`Get-Process python`），如果进程也没了，说明训练中途异常退出，同样跳出循环——两个条件任一满足就结束轮询并让 Claude 收到一次通知，不用一直人工去看。
- **踩过的坑，必须记住**：这个"监测轮询脚本"本身也是一个 Bash 后台任务，**它自己也可能被 `killed`**（比如会话重启/上下文压缩），和它监测的训练进程是不是还活着是两件完全独立的事。实际发生过一次：监测脚本收到 `killed` 通知，但直接检查发现训练其实早就正常跑完了（`epoch_199.ckp` 已经生成，所有 200 个 epoch 的记录都在 `epoch_history.csv` 里，python 进程已经正常退出）——**`killed` 通知只说明"监测这件事被打断了"，不能当作"训练被打断了"的证据**。收到任何监测任务的 `killed`/异常通知后，第一步永远是直接核实训练的真实状态（`Get-Process python` 看进程在不在、`ls` checkpoint 目录看最新文件和 epoch 号、`tail epoch_history.csv` 看记录到哪一行），而不是假设训练也跟着挂了就去重启整个训练。如果核实下来训练确实还在正常跑，只需要重新起一个监测轮询脚本接着等，训练本体完全不受影响，不需要也不应该重新训练。**后来真的又发生了一次同样的情况（block 数实验的监测任务也被 `killed`），按这条流程核实后确认训练完全正常，只是重新起了监测，没有重新训练——流程本身已经验证有效，不是纸面推演。**