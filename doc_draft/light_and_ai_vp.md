# light 与 ai_vp：分别是什么，怎么配合工作

写给第一次接触 RISC-V / 推理编译器 / 硬件仿真的读者。目标是建立直觉，不是替代 `README.md` 或 `ai_vp` 自己的 README——具体命令请以那两份为准。

## 一句话

**light 负责"把模型变成这颗芯片能跑的程序"，ai_vp 负责"模拟这颗芯片，把程序真的跑起来"。** 两者单独都验证不了一个新模型能不能在目标硬件上跑、跑多快。

```
  PyTorch/ONNX 模型
        │
        ▼
   ┌─────────┐   编译      ┌──────────────────┐
   │  light  │ ────────▶   │ 裸机 ELF（C+RVM/RVV汇编）│
   └─────────┘             └──────────────────┘
   "软件/编译器"                       │
                                       │ 要跑起来验证/测速，得有"硬件"
                                       ▼
                            ┌────────────────────┐
                            │     ai_vp（VP）      │
                            │ "虚拟出来的那颗芯片"   │
                            └────────────────────┘
                            "硬件模拟器"
```

## 名词解释

按"先认识概念、再认识工具、再认识怎么测量"的顺序排列，后面章节会直接用这些词。

- **ISA（Instruction Set Architecture，指令集架构）**：CPU 能听懂的"词汇表"——规定了有哪些指令、寄存器、指令怎么编码。一颗芯片的硬件设计必须实现某个 ISA，编译器生成的机器码也必须符合这个 ISA，两边才能对上。**RISC-V** 就是一种开源、模块化的 ISA——"模块化"是说它有一个精简的基础指令集，再加上一堆可选"扩展"（下面的 RVM、RVV 就是扩展），一颗芯片可以只挑自己需要的扩展去实现。
- **RVV（RISC-V Vector extension，向量扩展）**：RISC-V 的向量指令扩展。一条向量指令可以同时对一整组数据做同样的运算（类似"批量处理"），用来加速激活函数、归一化这类逐元素操作。
- **RVM（RISC-V Matrix extension，矩阵扩展）**：RISC-V 的矩阵指令扩展（仍在草案阶段，light/ai_vp 用的是 v0.6 版本）。一条矩阵指令可以直接完成一个小矩阵块的乘加运算，用来加速卷积、GEMM 这类神经网络里最耗算力的部分——这也是 AICS G1 作为"AI 芯片"而不是普通 RISC-V CPU 的核心硬件。
- **GEMM（General Matrix Multiply，通用矩阵乘法）**：`C = A×B`（+ 可选 bias）这种"矩阵乘矩阵"的基本运算。神经网络里，1×1 卷积本身就是一次 GEMM；更大的卷积核（3×3/5×5）也常常先用 im2col 把卷积"摊平"成一个大矩阵乘法，再复用同一套 GEMM kernel 去算。这也是为什么 RVM 矩阵硬件对整个推理过程这么重要——大部分算力实际上都落在了 GEMM 上。
- **panel 模式**：ai_vp 矩阵硬件的一种特殊工作模式（来自 RISC-V 的 Zmpanel 扩展草案）。普通模式下，一条矩阵指令算一个小矩阵块、结果写回一个寄存器；panel 模式把多条矩阵指令打包成一条"流水线式"的批量操作，单指令吞吐更高（实测 >90% 的 MAC 利用率）。代价是**硬件直接把 panel 模式锁定成只能由 0 号核心（hart 0）发起**——别的核心碰了会直接卡死且不报错——所以 panel 模式的算力没法跨核心并行，只能靠"单核吞吐更高"去弥补；普通（非 panel）模式则允许两个核心轮流共享矩阵引擎。两条路径哪个更快要看具体形状实测，不能凭直觉判断。
- **chunk**：当一个维度（比如矩阵乘法里的 `K` 维，也就是"累加维度"）太大，装不进硬件一次能处理的寄存器/片上内存容量时，就把它切成若干个固定大小的小段，依次处理，每一段就叫一个 chunk（常说"按 K-chunk 展开循环"）。这是几乎所有硬件加速 kernel 的通用套路：硬件 tile/寄存器大小是固定的，数据形状是任意的，中间必须有一层"怎么切"的逻辑，chunk 就是切出来的那一份。
- **TCM（Tightly-Coupled Memory，紧耦合内存）**：一种挨着 CPU 核心很近、访问延迟极低、但容量很小的片上内存（AICS G1 每个 PE 有 1 MiB Main TCM + 32 KiB CPU TCM）。它和 cache 的关键区别是：**TCM 没有自动缓存/替换逻辑，内容完全由软件显式搬进搬出**（不像 cache 是硬件自动决定缓存什么）。因为片外主存（DDR）相对计算单元而言太慢，矩阵/向量计算单元（RVM/RVV）被设计成**只能读写 TCM，不能直接碰 DDR**——数据要先通过 DMA 从 DDR 搬到 TCM，算完再搬回去。`light` 的 `KERNEL_PRINCIPLES.md` 把这条列为第 2 条硬性规则，违反它实测会慢 5 倍以上。
- **Spike**：RISC-V 社区的官方参考 ISA 模拟器（reference simulator）。它只保证"指令执行的语义/结果是对的"，完全不管"跑多少个时钟周期"，所以常被当作**黄金参考（golden reference）**：别的模拟器、甚至真实芯片，算出来的结果如果和 Spike 对不上，就说明那边实现错了。
- **gem5**：学术界/工业界广泛使用的开源计算机系统仿真器，能对 CPU 微架构、内存、总线、片上网络（NoC）等建模，用来做**周期近似（cycle-approximate）**的性能仿真。ai_vp 用的是经过二次开发、并与 SystemC 联合仿真的 gem5 分支（`esp_gem5`），专门用来估算"这段程序在 AICS G1 上大概要跑多少个时钟周期"——也就是性能/算力评估，不保证位级精确。
- **cycle（时钟周期）、时钟频率与耗时的关系**：数字电路靠一个固定节奏的"滴答"推进状态，每一次滴答就是一个 **cycle（时钟周期）**。**时钟频率**（单位 Hz，常写作 GHz）说的是"每秒滴答多少次"——比如 1 GHz 就是每秒 10⁹ 次，也就是每个 cycle 耗时 `1/10⁹` 秒 = 1 纳秒（ns）。三者的关系很简单：

  ```
  耗时（秒） = cycle 数 × 每个 cycle 的时间 = cycle 数 / 时钟频率
  ```

  举个例子（来自 ai_vp 的算力预算实践）：AICS G1 的时钟频率是 1 GHz，即每个 cycle ≈ 1 ns；如果要在 30 fps（每帧 33.3 ms）内处理完一帧 2MP 图像，换算成 cycle 预算就是 `33.3 ms ÷ 1 ns ≈ 3.33×10⁷ cycle`——这一帧涉及的全部计算都必须在 3300 多万个 cycle 以内做完。这也解释了为什么前面说"gem5 timing 给出的是 `[P] prog=` 这样的 cycle 数，不是直接给出毫秒"：cycle 数乘上每个 cycle 的时间，才是真正的运行耗时；Spike 完全不建模这个维度（它只回答"结果对不对"，没有"cycle"这个概念）。
- **单层 / 单算子 micro-benchmark**：不跑完整个神经网络，而是只挑出其中一个算子（比如一次 3×3 卷积、一次矩阵乘）单独写一个很小的测试程序去跑，专门测量/对比这一个 kernel 实现的性能或正确性。好处是反馈快、容易对比不同实现的优劣——`light` 的 `KERNEL_PRINCIPLES.md` 里几乎所有"实测 X 比 Y 快几倍"的数据都来自这类 micro-benchmark。**但要小心一个坑**：如果测试程序本身混入了额外开销（比如数据直接从 DDR 读而不是先搬进 TCM、或者打印日志混进了计时区间），测出来的结果可能完全不能反映这个 kernel 在真实整网里的表现——`KERNEL_PRINCIPLES.md` 第 5bis 节记录的就是这种"怎么写一个干净的 benchmark"的教训。
- **ELF（Executable and Linkable Format）**：一种标准的可执行文件二进制格式（Linux/Unix 系统常见），里面打包了程序的代码段、数据段、符号表等。各种模拟器和操作系统的加载器都认识这个格式——light 编译模型之后产出的就是一个 `.elf` 文件，交给 Spike 或 gem5 去加载执行，就像普通程序交给操作系统执行一样，只不过这里没有操作系统（"裸机"）。
- **余弦相似度比对（cosine similarity）**：一种衡量两个向量"方向"有多接近的数值方法，计算两者夹角的余弦值，结果落在 `[-1, 1]`，越接近 1 表示两个向量方向越一致（数值大小可以略有差异）。这里用它来比较"芯片模拟器算出来的输出"和"PyTorch 跑出来的参考输出"——因为浮点运算的顺序、精度（fp16 vs fp32）不同，不可能要求逐比特完全相等，所以设一个阈值（比如 > 0.999）：超过阈值就认为"数值上基本一致，编译器和硬件实现是对的"。

## ai_vp 是什么

AICS G1 是一颗 **RISC-V AI 芯片**（带矩阵乘法硬件单元 RVM 扩展、向量运算单元 RVV 扩展，类似"RISC-V 版本的小型 NPU"），处在设计/验证阶段。在真实硅片造出来之前（或造出来了但要做架构探索、调试），工程师需要一种方式在电脑上"假装有这颗芯片"去跑程序、看结果对不对、看跑多少个时钟周期。**ai_vp 就是这个"假芯片"**，在 `configs/` 下提供两套典型的模拟方式：

- **`aics_g1_isa`（底层是 Spike）**：只关心"算出来的结果对不对"，不关心快慢，是**位级精确的黄金参考**。light 的正确性校验（与 PyTorch 结果做余弦相似度比对）就靠它。
- **`aics_g1_timing`（gem5 + SystemC）**：既能算结果，又能**估算跑这段程序大概需要多少个时钟周期**（性能/算力评估），但比 Spike 慢、且不是逐比特精确。

再往下 ai_vp 还能接到真实 RTL 仿真（Xcelium）和硬件加速仿真器（Palladium），一路通向真芯片——那是更后期的硬件验证环节，与 light 的日常开发关系不大。

## light 是什么

`light` 是一个**模型编译器**：输入一个 PyTorch/ONNX/TFLite 神经网络，经过图优化（算子融合、常量折叠等），生成针对 AICS G1 矩阵/向量指令集（RVM/RVV）的 C 代码 + 手写汇编 kernel，链接成一个裸机 ELF。

类比：如果 ai_vp 是"模拟出来的手机"，light 就是"把 App 源码编译成这台手机 CPU 能跑的机器码的编译器"——只不过这里的"App"是神经网络，"机器码"是专门为矩阵硬件写的汇编。

light 也内置一条 CPU 参考执行路径（`lightc run`），可在普通 x86 机器上跑模型做数值校验，但那只是"对答案"用的，**不是目标硬件**，不能反映真实芯片表现。

## 两者的实际联系（代码层面）

1. light 构建系统里，`third_party/ai_vp` 专门留给 ai_vp——要求是一个指向 ai_vp 检出目录的符号链接（或用环境变量 `LIGHT_AI_VP_ROOT` 指定，见 `env.sh`）。
2. light 的测试/运行脚本（`tests/integration/lightc_vp_baremetal_gem5.py`）**直接调用 ai_vp 的编译产物**，绕开 ai_vp 自带的 `cosim_cli.py` 封装（为了更快、更可控地批量跑 case）：
   - 正确性：调用 ai_vp 编译好的 **Spike 二进制**（默认路径 `third_party/ai_vp/sim_cores/aics_g1_spike/build/spike`，可用 `LIGHT_SPIKE_BIN` 覆盖），把 light 生成的 ELF 跑起来，再把输出与 PyTorch 参考结果做余弦相似度比对。
   - 性能：调用 ai_vp 编译好的 **`gem5.opt`**（路径 `third_party/ai_vp/configs/aics_g1_timing/build/gem5/RISCV/opt/gem5.opt`），拿到 `[P] prog=` 这样的周期数。
3. `ctest -L spike` 这批测试同理：每个测试编译一个很小的裸机 C 程序（调用某个 light_kernel 的汇编函数），用 ai_vp 的 Spike 跑一下，和同一文件里的参考实现比对，验证这条 kernel 本身对不对。
4. `env.sh` 里 `LIGHT_AI_VP_ROOT` 还用来定位 `lib_hp`（`ai_vp/sw/aics_g1_performance_study/lib_hp`，底层库/HAL）；`LIGHT_AICS_G1_SW_ROOT` 是给 Palladium 那条更下游的硬件验证路径用的。

简单说：light 生产"程序"，ai_vp 提供"跑这个程序的假硬件"，中间靠文件路径（符号链接/环境变量）和直接调用 Spike/gem5 二进制串起来，不是网络协议或 API。

## 怎么联合跑起来

1. **先构建 ai_vp 本身**（和 light 无关，按 ai_vp 自己的 README）：

   ```bash
   cd <ai_vp 检出目录>
   source env.sh
   cd configs/aics_g1_isa   && cosim_cli.py builder spike config && cosim_cli.py builder spike build   # 正确性要用
   cd ../aics_g1_timing     && cosim_cli.py builder config      && cosim_cli.py builder build -j <N>    # 测速要用
   ```

2. **把 light 和 ai_vp 接上**（二选一）：
   - 符号链接：在 light 仓库根目录下 `ln -s <ai_vp 检出目录> third_party/ai_vp`
   - 或者 `export LIGHT_AI_VP_ROOT=<ai_vp 检出目录>`，再 `source env.sh`
3. **构建 light**（得到 `lightc`）：

   ```bash
   cd <light 仓库根目录>
   source env.sh
   cmake -S . -B build -G Ninja && ninja -C build
   ```

4. **编译模型、跑到 ai_vp 上验证**：

   ```bash
   ./build/lightc compile mobilenetv2
   python3 tests/integration/lightc_vp_baremetal_gem5.py \
     --config tests/integration/vp_runtime_configs/mobilenetv2.yaml \
     --profile spike-cosine     # 正确性：跑 Spike，比对余弦相似度
   # --profile clean-timing   # 测速：跑 gem5 timing，看周期数
   ```

5. 日常开发中，`(cd build && ctest -L spike)` 会自动用到 ai_vp 的 Spike，是检验"某个 kernel 改动有没有搞错"最快的反馈方式。

### 模型文件从哪里来：`model.toml` 怎么被解析、文件怎么被找到

跑任何一个模型（`lightc compile <id>` 也好，`tests/integration/vp_runtime_configs/*.yaml` 的 harness 也好）都不是直接读某个写死的路径，而是分两层 TOML 解析出来的：

- **`Models/light_models.toml`**（全局注册表）：登记每个模型 id 对应哪个目录（`[models.<id>] dir = "..."`），以及一些全仓库共享的默认值（`python_bin`、`exporter_script`、`llvm_toolchain`、`mlir_toolchain`、`march` 等——这些就是前面几节踩过的坑：这些默认值硬编码成了某个开发者本机的内网路径）。
- **`Models/<model>/model.toml`**（每个模型自己的）：定义这个模型有哪些 **profile**，每个 profile 的输入文件名、从哪验证、quant 模式、input_shape 等。典型结构（以 `pmrid` 为例）：

  ```toml
  [defaults]                     # 本模型所有 profile 共享的默认值
  input_kind = "onnx"

  [profiles.fp16]                 # 具体一个 profile
  input  = "pmrid_fp16.onnx"       # 相对 Models/pmrid/ 的文件名
  zoo    = "pmrid:fp16"            # 配了 modelzoo 时，去 zoo 里按这个坐标找
  sha256 = "b472d889eb58f757..."   # 期望的文件哈希，用于校验/留痕
  quant  = "off"
  input_shape = "1,4,256,256"

  [profiles.int8] ...
  [profiles.int8_fp16head] ...

  [fetch]                         # 怎么把 input 文件"弄出来"
  manual = "..."                  # 或者 steps = ["某脚本.py --out 文件名"]
  ```

  `[fetch]` 要么是 `steps`（`scripts/fetch_models.py` 能自动执行的命令列表，比如 `tiny_bert` 就是"跑一下导出脚本"这种自动化程度），要么是 `manual`（一段纯文字说明，`fetch_models.py` 跑不了，需要人工处理——`pmrid` 就是这种，因为它的上游权重走内部渠道分发，没有可下载的 URL）。

**真正定位文件的逻辑**在 `scripts/model_source.py` 的 `resolve_input()`：

```
有没有配 modelzoo（$LIGHT_MODELZOO，或 Models/userDefine.toml 的 [modelzoo].root）？
  配了   → 去 zoo 里按 "pmrid:fp16" 这个坐标找文件；sha256 必须和 model.toml 的 pin 对上，
           对不上是硬错误（"a wrong sha256 ... is an error" —— 不允许静默回退，
           免得一个坏掉的 zoo 被当成正常情况）。
  没配   → 直接找本地 Models/pmrid/pmrid_fp16.onnx 这个路径：
           - 文件不存在           → 报错，提示跑 scripts/fetch_models.py pmrid
           - 文件存在但 sha256 对不上 model.toml 的 pin
                                  → 只是一条 warning，不阻止编译
             （"a locally re-exported file need not be bit-identical" ——
              本地重新导出的文件，字节不必和 pin 的版本完全一致，
              torch/onnx 版本不同就可能对不上）
```

这也是为什么前面 `tiny_bert`/`pmrid` 的运行日志里会打印一行 `model local sha256 <前16位>`——那只是**本地实际算出来的哈希**，用来留痕/溯源，并不是在和 `model.toml` 里的 pin 做强校验（没配 zoo 的情况下）。

**一次 fetch/prepare 脚本，可能一次性产出好几个 profile 要用的文件。** 以 `pmrid` 为例：`scripts/prepare_pmrid.py --src <上游 fp16 onnx>` 一次调用就写出 **3 个文件**——`pmrid_fp32.onnx`（upcast 当量化源+参考）、`pmrid_fp16.onnx`（再转回 fp16，等价于原始权重）、`pmrid_int8_qdq.onnx`（用 onnxruntime `quantize_static`配合脚本自己生成的合成校准帧做 per-tensor 对称量化），分别对应 `model.toml` 里的 `fp32`/`fp16`/`int8` 三个 profile。但**不是所有 profile 都来自同一个脚本**：`pmrid` 还有第 4 个 profile `int8_fp16head`（int8 主体 + fp16 头尾的混合精度版本，精度更高，是相机 ISP 路径真正想要的那个），它来自另一个独立脚本 `scripts/prepare_pmrid_mixed.py`，而且要用**真实留出的原始图像帧**校准（不是合成数据）——跑这个之前要先确认有没有这份真实标定数据。

`tests/integration/vp_runtime_configs/` 下，每个模型可能有好几个 yaml，每个 yaml 固定一个 `compile_profile`，彼此独立——`pmrid.yaml`（fp16）、`pmrid_int8.yaml`（int8）、`pmrid_int8_fp16head.yaml`（int8_fp16head）各自对应一个独立的 `ref.script`（分别是 `dump_pmrid_ref.py`/`dump_pmrid_int8_ref.py`/`dump_pmrid_mixed_ref.py`）。跑哪个 profile 的 Spike 正确性，就要单独跑对应那个 yaml 的 harness 命令，不是一次跑全部。

### 从零跑通一个 example 的完整步骤

上面五步是概要，这里是第一次从零开始、照着敲一遍就能跑通一个 example 的具体版本。建议第一次只走 **Spike 正确性路径**，不编译耗时的 gem5 timing 仿真器；跑通之后再按需加 timing。以 light 和 ai_vp 两个目录是兄弟目录（同级平铺）为例：

**第 1 步，建立 light 与 ai_vp 的链接：**

```bash
cd <light 仓库根目录>
ln -s <ai_vp 检出目录的绝对路径> third_party/ai_vp
readlink -f third_party/ai_vp   # 确认它指向 ai_vp 检出目录
```

`third_party/ai_vp` 在 `.gitignore` 里，是特意留给本地 symlink 的，不会被提交。

**第 2 步，编译 ai_vp 的 Spike（正确性参考）：**

```bash
cd <ai_vp 检出目录>
source env.sh                      # 配置 SPIKE_PATH 等变量，并把 cosim_cli.py 放到 PATH
cd configs/aics_g1_isa
cosim_cli.py builder spike config
cosim_cli.py builder spike build   # 产物：sim_cores/aics_g1_spike/build/spike
```

这一步跑完后，`third_party/ai_vp/sim_cores/aics_g1_spike/build/spike` 应该存在——这正是 light 的 `LIGHT_SPIKE_BIN` 默认指向的路径。内存紧张的机器可以加 `-j 4 --no-mold --no-distcc`。以后想要 `[P]` 周期数了，再回来对 `configs/aics_g1_timing` 跑 `cosim_cli.py builder config && cosim_cli.py builder build -j <N>`，第一次可以先跳过。

**注意：不同 ai_vp checkout 的产物路径可能不一样。** 公司内网的 `13p1_ai_vp` 用的是上面这条 `sim_cores/aics_g1_spike/build/spike` 路径；但对外发布/本地独立的 `ai_vp` 仓库（比如 `ai_vp_v0.6.1` 这种版本化 tag）目录结构不同，Spike 实际编译产物在 `modules/riscv-isa-sim/build/spike`。跑之前先 `find third_party/ai_vp -name spike -type f` 确认一下，对不上默认路径就显式设：

```bash
export LIGHT_SPIKE_BIN=$(readlink -f third_party/ai_vp)/modules/riscv-isa-sim/build/spike
```

**第 3 步，编译 light：**

```bash
cd <light 仓库根目录>
source env.sh                      # 会检测到 third_party/ai_vp，并打印 LIGHT_AI_VP_ROOT 等变量
cmake -S . -B build -G Ninja
ninja -C build
```

`source env.sh` 如果提示找不到 ai_vp 或 lib_hp，先解决提示里的那条路径问题再继续——后面的编译/运行都依赖这些变量。如果 `cmake` 在 `find_package(MLIR ...)` 这一步报错（提示找不到 `MLIRConfig.cmake`），说明这台机器连不上公司内网的 `13p1_unified_sdk`（`LIGHT_SDK_ROOT` 默认指向的 `/proj_2/...` 路径），需要本地另外准备一份带 MLIR 的 LLVM 工具链——见下面"本地没有内部 SDK 时"这一节，里面记录了具体怎么编、编到哪、以及 `source env.sh` 之前要多设哪个环境变量。

### 本地没有内部 SDK 时：从源码编译一份完整的 LLVM 工具链

如果这台机器连不上 `/proj_2`（公司内网的 `13p1_unified_sdk`），`cmake -S . -B build` 会在 `find_package(MLIR CONFIG REQUIRED ...)` 这一步失败，因为 light 需要的 LLVM 工具链必须同时具备三样东西：`lib/cmake/mlir/MLIRConfig.cmake`（构建 `lightc` 自己要链接 `MLIRIR`/`MLIRSupport`/`LLVMSupport`）、`bin/clang` 能把生成的 LLVM IR 编成 host 的 `.o`，**以及**一份带 RISC-V newlib/compiler-rt sysroot 的交叉工具链（`assert.h` 这类头文件、`rv32imaf`/`rv64imafdc` 等 multilib 变体）——跑 `lightc compile` 时，生成的 kernel C/汇编代码要交叉编译成 RISC-V（`rv32imaf`/`ilp32f`）目标码，这一步用的是另一次、性质完全不同的编译。内网 SDK 里这是一份统一产物（"host+MLIR+RISC-V sysroot都在一棵目录树下"），但内网 SDK 以外的地方通常拿不到。

**不要和 ai_vp 自己的交叉编译工具链搞混**：`~/opt/llvm`（如果机器上已经有，通常叫 `aics_llvm`）是 ai_vp 自己编译裸机代码用的工具链，目标 `riscv64-unknown-unknown-elf`，**没有带 MLIR**，ai_vp 的编译/运行依赖它，**不能覆盖或改动**。light 需要的是另一份、独立的工具链。

**怎么编：** 这份工具链的源码就是 `~/opt/llvm`（ai_vp 的 `aics_llvm`）所用的同一个内部仓库 `ssh://git@gitlab.espressif.cn:27227/aics/aics_llvm_toolchain.git`——这个仓库本身就是一个完整的 llvm-project monorepo，`mlir/` 目录齐全，而且它自带的构建脚本 `riscv-toolchain-build.sh` 原生支持一个 `--with-mlir` 选项（"Also build and install MLIR. ... the RISC-V runtimes and multilibs are unaffected"——也就是说带不带 `--with-mlir`，RISC-V 的 newlib/multilib sysroot 这部分都会编，`--with-mlir` 只是额外把 `mlir` 项目也加进 Stage 1）。clone 到本地（比如 `~/opt/aics_llvm_toolchain`）之后，直接用这个脚本编一份**完整**的、装到全新目录（不要用默认的 `~/opt/llvm`，会和 ai_vp 那份"不能覆盖"的撞路径）：

```bash
cd ~/opt/aics_llvm_toolchain
NPROC=2 ./riscv-toolchain-build.sh --with-mlir $HOME/opt/llvm-full
```

（`NPROC=2`：实测在一台 7.6 GiB 内存的机器上默认并发（`--print-build-config` 算出来是 6）编译 LLVM/MLIR 的个别大翻译单元时有被 OOM killer 杀掉的风险，`-j2` 更保险，只是编译时间变长，单次要跑数小时。`--check-prerequisites`/`--print-build-config` 可以先验证一遍环境再正式跑。这一步同时编 Stage 1（host clang + MLIR）和 RISC-V 的 `newlib`/`multilib` 运行时，跑完后日志末尾会打印 `=== Done ===` 和安装到的路径。)

~~之前走过一条弯路：手动只编 Stage 1（`-DLLVM_ENABLE_PROJECTS="clang;mlir"`，跳过 RISC-V 运行时以为能省时间），结果编出来的工具链只有 MLIR、没有 RISC-V sysroot,只能编译 `lightc` 自己、编不了生成的 kernel 代码（报 `fatal error: 'assert.h' file not found`），于是还得再配一份 `~/opt/llvm`（RISC-V sysroot，没 MLIR）来回切换 `LIGHT_LLVM_TOOLCHAIN`/`RISCV_LLVM_ROOT`。后来验证确认：`--with-mlir` 从来就不会跳过 RISC-V 运行时（脚本原文"unaffected"），手动拆开反而是把一份本该完整的工具链人为拆成了两份都不完整的——直接用官方脚本的 `--with-mlir` 走一次性的完整构建，装到独立目录，才是对的做法；这一段放在这里是给以后读到这条"两份工具链"旧说法的人提醒别重蹈覆辙。~~

编译安装完成后，产物在 **`~/opt/llvm-full`**，`lib/cmake/mlir/MLIRConfig.cmake`、`lib/cmake/llvm/LLVMConfig.cmake`、`bin/clang` 和 `lib/clang-runtimes/rv32imaf/...`（RISC-V sysroot）全都在这一份目录树下。之后不管是编译 `lightc` 本身，还是跑 `lightc compile`/测试脚本编译模型，**都只需要这一个环境变量**，不用再切换：

```bash
export LIGHT_LLVM_TOOLCHAIN=$HOME/opt/llvm-full
source env.sh
cmake -S . -B build -G Ninja
ninja -C build
```

`LIGHT_LLVM_TOOLCHAIN` 这个环境变量的优先级高于 `LIGHT_SDK_ROOT` 的默认推导（见 `env.sh`：`LIGHT_LLVM_TOOLCHAIN="${LIGHT_LLVM_TOOLCHAIN:-...${LIGHT_SDK_ROOT}/sdk/llvm}"`），显式 `export` 了就不会再去碰 `/proj_2`。这台机器上这件事只需要配一次；以后换了机器、或者接上了内网 SDK，把这行 `export` 去掉即可恢复默认行为。

`lightc compile` 还有一个独立的 `--llvm-toolchain <path>` CLI 参数（默认值硬编码在 `Models/light_models.toml` 的 `llvm_toolchain` 字段，同样指向内网 SDK 路径），`--no-run-toolchain` 也不能跳过它的存在性检查（它只是跳过"调用"，不跳过"校验 clang 存在"）。手动跑 `lightc compile` 时要显式带上这个参数：`--llvm-toolchain $HOME/opt/llvm-full`；通过 `tests/integration/lightc_vp_baremetal_gem5.py` 跑时，这个脚本已经会把它解析出的 `LIGHT_LLVM_TOOLCHAIN`/`RISCV_LLVM_ROOT` 路径透传给 `lightc` 的 `--llvm-toolchain`（2026-11 新增的改动，之前的版本不传，会在没有内网 SDK 的机器上固定报 `clang not found`）。

**第 4 步，跑一个 example（Spike 正确性）：**

主力例子用 **`pmrid`**（U-Net 风格的 RAW 图像降噪网络，`tests/integration/vp_runtime_configs/pmrid.yaml`，`fp16` profile）——这是在无内网沙箱环境里**真正端到端跑通、余弦比对真正 PASS** 的例子，直接按它走。`tiny_bert` 作为更轻量的备选例子也在，但目前有个还没修的 bug，放在本节末尾简要说明。

*第 0 步，拿到模型文件：* `Models/pmrid/model.toml` 的 `[fetch]` 是 `manual`——上游文件 `torch_pretrained_fp16_256x256.onnx` 走内部渠道分发，没有下载 URL（`[fetch]` 的两种形态见上面"模型文件从哪里来"一节）。这台机器上能跑通，是因为在 `third_party/ai_vp` 检出目录自带的一个脚本（`.../pmrid_network/full_tile_fp16_test/gen/export_pmrid_network.py`）的 `--model` 默认参数里，发现它硬编码指向这台机器 Windows 桌面下的一个路径（`/mnt/c/Users/<user>/Desktop/.../PMRID/models/torch_pretrained_fp16_256x256.onnx`）——`ls` 一下确认文件真的在，直接拿来用。换一台机器大概率要么本机留有类似痕迹，要么得真的联系内部渠道或配置 modelzoo。

*第 1 步，转成 light 能编译的 ONNX：* 只需要 `onnx`+`onnxruntime`，不需要 PyTorch：

```bash
python3 scripts/prepare_pmrid.py --src '<上游 torch_pretrained_fp16_256x256.onnx 的路径>'
```

一次调用会在 `Models/pmrid/` 下写出 `pmrid_fp32.onnx`、`pmrid_fp16.onnx`、`pmrid_int8_qdq.onnx` 三个文件（分别对应 `fp32`/`fp16`/`int8` 三个 profile，细节见上一节），并打印一个质量门槛 `ORT int8 vs fp32 cosine = ...`，低于阈值会非零退出。

*第 2 步，跑 Spike 正确性：*

```bash
export LIGHT_TORCH_PYTHON=$(which python3)     # 见下方"关于 --python-bin"
python3 tests/integration/lightc_vp_baremetal_gem5.py \
  --config tests/integration/vp_runtime_configs/pmrid.yaml \
  --profile spike-cosine --out-root /tmp/pmrid_run
```

跑起来的流程是：light 编译模型 → 生成裸机 ELF → 脚本直接调用 `third_party/ai_vp/.../spike` 跑这个 ELF → 把输出和 onnxruntime 参考做余弦相似度比对，通过即正确。只想验证编译链路通不通、不想真的跑仿真的话，加 `--dry-run`（只编译链接）。

跑通之后应该看到：

```
pmrid_cosine: cosine=0.999997854 threshold=0.990000000
pmrid_cosine: top1=167 ref_top1=167 top5_overlap=5/5 max_abs=0.031250
pmrid_cosine: spike ELF checks ok (m5_write_file calls=0, dig2=on)
pmrid_cosine: [spike] rc=0 wall=62s ...
pmrid_cosine: rebuilt from UART: g_output.bin(524288B)
```

这是数值真正吻合的一次 PASS（记录于 2026-11-23）——目前只验证了 `fp16` 这一个 profile；`int8`（`pmrid_int8.yaml`）理论上现在就能跑（`pmrid_int8_qdq.onnx` 上一步已经产出），`int8_fp16head`（`pmrid_int8_fp16head.yaml`）还需要先跑 `scripts/prepare_pmrid_mixed.py`（需要真实原始图像帧做校准），这两个都还没有实际跑过。

**关于 `--python-bin`（`LIGHT_TORCH_PYTHON`）：** `Models/light_models.toml` 里硬编码了一个 `python_bin` 默认值（指向某个开发者本机的内网路径），在没有那条路径的机器上会直接报 `No module named 'torch'` 或 `uvpy: no python venv`。设置 `LIGHT_TORCH_PYTHON=<可用的 python>` 之后，测试脚本会把它转成 `--python-bin` 传给 `lightc`，覆盖掉注册表默认值——这是脚本自带的机制（不是本次新加的），只是容易被忽略。

**`tiny_bert` 这个更轻量的备选例子，已知有 bug（记录于 2026-11-19，尚未解决），简要说明：** `tiny_bert.yaml`（`prajjwal1/bert-tiny`，靠 `Models/tiny_bert/export_tiny_bert.py` 从 HuggingFace 下载+导出，需要 `transformers`，导出时还要绕开新版 `torch`/`transformers` 的几个不兼容算子）同样能走完 `lightc compile`（含 `--strict-codegen`）→ 交叉编译 → 链接 → Spike 执行（`rc=0`），但 UART 取回的输出全是 `0x00`字节，和参考输出（范围 `[-1,1]`）对不上，余弦比对报 `cosine=nan`。编译期的 op-model agreement 自检是 `agree=19 disagree=0`，不像图/算子层面的问题，更像 runtime 层（UART/DMA 输出搬运、或 kernel 实际执行路径）的 bug。`pmrid` 在同一套环境（同一份 `~/opt/llvm-full`、同一个 Spike 二进制、同一条测试脚本）下端到端 PASS，说明这不是环境/工具链的系统性问题，而是 `tiny_bert` 这条路径本身的问题，根因还没有定位，留作后续调试。

**第 5 步（可选），跑一下 timing，拿周期数：**

前提是第 2 步额外把 `aics_g1_timing` 也编译了。继续用 pmrid（fp16）这个例子，跟第 4 步编译产出复用同一个模型，只是把 `--profile` 换成 `clean-timing`：

```bash
python3 tests/integration/lightc_vp_baremetal_gem5.py \
  --config tests/integration/vp_runtime_configs/pmrid.yaml \
  --profile clean-timing --out-root /tmp/pmrid_run_timing
```

这一步跑的是 gem5 + SystemC 联合仿真，比 Spike 慢得多（实测一次 wall ≈ 390s），跑完后周期数记录在 UART 输出里（`<out-root>/light_test_pmrid_cosine_gem5_timing_cosine/board.processor.terminals0`），实测结果（记录于 2026-11-23）：

```
[P] prog=24807315 tcm_hi=966656/966656 silu_fb=0 tcm_fb=0/0
```

`prog=24807315` 就是 gem5+SystemC 给出的这次编译产出跑一遍推理的周期数估计；`tcm_hi=966656/966656` 是 TCM 命中率（分子分母相等，100% 命中，没有 TCM miss 的开销）。记住它不是正确性证据，正确性以第 4 步的 Spike 比对为准。

**怎么把周期数换算成时间、以及外推到别的分辨率（2026-11-23 的解读）：** modeled 时钟是 1GHz（`aics_g1_sysc_compute_engine_cycle_time_ps=1000` = 1ns/cycle，和 `board.clk_freq="1GHz"` 一致，也能用 gem5 stats 里的 `simTicks`(ps) 反推验证），所以

```
耗时 = 周期数 / 时钟频率 = 24,807,315 / 1e9 Hz ≈ 24.81 ms
```

即这次 `256×256`（`pmrid.yaml` 固定编译的 input_shape）单 PE 跑一帧约 **24.8 ms（≈40.3 FPS）**。

如果想粗略外推到别的输入分辨率——比如真实图像对应的 `960×540` 网络输入——PMRID 是全卷积 U-Net（denoising，输出和输入同分辨率，没有 FC 层），单层算力基本和空间位置数（H×W）成正比，可以按面积比估算：

```
面积比 = (960×540) / (256×256) = 518400 / 65536 ≈ 7.91×
估算周期数 ≈ 24,807,315 × 7.91 ≈ 1.96×10^8 cycles
估算耗时 ≈ 196 ms/帧（约 5.1 FPS）
```

**这只是数量级估算，不是实测**，有几点会让真实数字偏离线性外推，务必注意：

1. **light 是静态 shape 编译器**——现在这份 ELF 是专门按 `1,4,256,256` 编的（tiling、哪些层融合、cblk 怎么切、用多少 TCM，全是针对这个 shape 决定的），不能直接拿去跑别的分辨率。真要测 `960×540`，得用 `lightc compile --input-shape 1,4,540,960`（`lightc compile --help` 里有这个 flag）重新编一份、配一套新的参考输出生成脚本，再跑一遍 Spike + timing——这是可行的，但是一次新的编译+跑通流程，不是改个参数那么简单。
2. **固定开销会被摊薄**：DMA 建链、kernel 调度的固定开销在小图里占比更明显，大图跑起来这部分开销占比下降，实际可能比线性外推略快。
3. **TCM 装不下会让它变慢**：`960×540` 的中间特征图远大于 `256×256`，如果某些层的激活值装不进 TCM（这次 `256×256` 实测 `tcm_hi=966656/966656` 是 100% 命中，但没有数据说明大图会不会触发额外的 TCM 换入换出/DMA 往返），实际可能比线性外推更慢，尤其是网络最浅、分辨率最高的那几层。
4. `960×540` 不一定是 light 愿意接受的合法 shape——U-Net 下采样/上采样对 H、W 的整除性通常有要求（比如要是 16 或 32 的倍数），`540` 不是 16 的整数倍，实际编译大概率要 pad 到比如 `544`，会比理论面积比略多算一点。

所以这类外推数字适合拿来判断"量级对不对"，不适合直接当产品性能承诺——真要一个可信数字，需要按上面第 1 点那样走一遍完整的"重新导出/编译 → Spike 确认正确性 → 跑 timing"流程，拿实测结果。

**如果目标是 960×540 下 30fps（33ms/帧），可能的优化方向是什么（记录于 2026-11-24）：** 上面 196ms 的外推和 33ms 的目标差了至少 6x，这一段记录当时讨论过的、有代码/文档依据的分析，而不是纯粹的猜测。

*关键事实：pmrid 是带宽瓶颈，不是算力瓶颈。* `Models/pmrid/model.toml` 里网络本身的注释写明：0.981 GMAC 对 105.2 MB 的 int8 激活流量，是 9.3 MAC/B，远低于这台机器 491 MAC/cyc ÷ 16 B/cyc ≈ 31 MAC/B 的平衡点——真正决定耗时的是 op 之间搬运了多少字节，不是矩阵单元吞吐。所以"让矩阵单元跑得更满"这条路径天花板本身不高，该优先看的是怎么减少搬进搬出的数据量。

*这个 256×256 的 shape 已经被仔细调过，继续抠编译器细节边际收益有限。* 从 `tests/integration/vp_runtime_configs/pmrid.yaml` 的注释能看到已经应用的优化：`LIGHT_DWCONV_RVM=1`（43 个 depthwise conv 走矩阵单元而不是退化到 RVV）、`LIGHT_CONV_DENSE_HEAD=1`（输入直接按 4-lane interleaved 布局读取，省掉一次 NCHW→cblk 的 DDR 往返，实测 worth -5.156%，35,209,864 → 33,394,332 cycles 的同树 A/B）、以及 dwconv→pointwise 的 tile-level 融合 kernel（`lk_dwconv_pw_fused_fp16_cblk`，inverted-residual 的 depthwise+pointwise 不再各自独立搬一次）。也就是说低垂的果子已经摘得差不多了。

*三条按成本排序的路径：*

1. **int8（成本最低，现在就能跑，不需要改网络/重新训练）。** `pmrid_int8_fp16head.yaml`（对应 `int8_fp16head` profile）已经有真实 PSNR 数据：32.1616 dB vs fp32 基线的 32.2261 dB（-0.065 dB，几乎无损），因为是 int8 核心 + fp16 头尾的混合精度方案。int8 直接把 activation 字节数减半，而这个网络恰好是带宽瓶颈，收益方向最确定。可以在现有 `256×256` shape 上先跑一遍 `int8_fp16head` 的 `spike-cosine`（确认正确性）+ `clean-timing`（拿真实周期数），和 fp16 的 24,807,315 cycles 做一次真实对比，而不是猜测能省多少。（另有一个 `int8` profile / `pmrid_int8.yaml`，是只做性能基准、精度未校准的变体，周期数可信但 cosine 不代表真实精度。）
2. **真实在 960×540 shape 下跑一遍，并做逐层 profiling，而不是依赖外推。** `--profile` 支持 `perfetto-timing`/`pointwise-trace`，能拿到逐 op/逐 round 的周期分布，回答"24.8M cycles 里到底是 256/128 两级高分辨率阶段占大头，还是 ConvTranspose 上采样，还是哪几个 op 的 DMA 没叠起来"——没有这份数据之前，任何"该砍哪一层"的结论都是猜测。同时要盯 `tcm_hi`：960×540 的中间特征图远大于 256×256，如果某些层的激活装不进 TCM，带宽问题会比外推更严重，这是第 2 点里第 3 条 caveat 的延伸。
3. **架构级改动（需要重新训练+ PSNR 验证，成本最高，只有①②加起来还不够时才值得做）。** 优先级依赖①②跑出来的数据确认热点在哪，大致方向：对带宽贡献最大的高分辨率阶段（很可能是 256/128 这两级）减通道数或减 block 数；输入端再加一级 space-to-depth（把空间尺寸换成通道数——输入已经是 4 通道 packed bayer，方向上是对的，但要验证对画质的影响）；depthwise 5x5→3x3 减少 halo 搬运（相对次要，对带宽的影响没有前两条直接）。

*坦率说一句量级：* 196ms（外推，很可能还偏乐观）到 33ms 的目标是至少 6x 的差距。int8 把字节数减半不等于把时间减半——还有不随字节数变化的固定开销（kernel 调度、scalar setup，参见 `KERNEL_PRINCIPLES.md` 第 7 条），所以单独靠①大概率买不到 6x，大概率需要①+③一起上，不要指望单一杠杆就能解决。

**实际去跑 960×540 时发现的真相：light 对 PMRID 在非 256×256 shape 下有 codegen 正确性 bug（记录于 2026-11-24）：** 按上面第 2 点的方向，真的新建了 `[profiles.fp16_544x960]`（`Models/pmrid/model.toml`，`input_shape="1,4,544,960"`，540 pad 到 544=34×16）和配套的 `tests/integration/vp_runtime_configs/pmrid_544x960.yaml`（参考输出走一个独立新脚本 `scripts/dump_pmrid_ref_544x960.py`，不是改 `dump_pmrid_ref.py`），编译本身是干净的（`lightc compile`、交叉编译、链接、Spike 执行全部 `rc=0`，输出字节数 4,177,920 也对），但 **Spike 的余弦比对远没过**：

```
pmrid_544x960_cosine: cosine=0.474244392 threshold=0.990000000
pmrid_544x960_cosine: top1=262156 ref_top1=857 top5_overlap=0/5 max_abs=268.296875
```

为了排查是"544×960 这个具体 shape/非正方形"的问题，还是更基础的问题，又拿一个干净的正方形、16 整除、和 256 同族的 `512×512` 单独测了一遍（新建 `[profiles.fp16_512x512]` + `pmrid_512x512_debug.yaml`，纯调试用、不打算长期保留）——**同样失败**：

```
pmrid_512x512_debug_cosine: cosine=0.567971484 threshold=0.990000000
pmrid_512x512_debug_cosine: top1=262156 ref_top1=1048090 top5_overlap=0/5 max_abs=268.281250
```

两次失败的 `max_abs`（268.296875 vs 268.281250）几乎是同一个数，尽管两个 shape 的总元素数完全不同——这排除了"544×960 这两个具体数值/非正方形"的假设。**结论：light 对 PMRID 这个网络，只在验证过的 256×256 这一个 shape 下 codegen 是对的；换成任何别的 shape（哪怕是同样方正、同样 16 整除的 512×512）codegen 都会产生错误结果**，不是 544×960 专属的问题。（排查过程中已经确认不是参考数据生成的问题——`scripts/dump_pmrid_ref_544x960.py`/`dump_pmrid_ref_shape_probe.py` 用的"把 onnx 声明的固定 256×256 输入/输出维度在内存里松绑成符号维度再跑 onnxruntime"这个方法，在 256×256 下和原始 `dump_pmrid_ref.py` 逐字节完全一致。）

**根因已定位（记录于 2026-11-25）：`scripts/export_torch_to_moonir.py` 的 ONNX 导入路径在算 shape inference 时，用的是模型文件里原始导出时的那个静态输入尺寸，和 `--input-shape` 这个编译期覆盖值完全脱节。** 排查方法：对比 256×256 和 512×512 两次编译各自产出的 `subgraph_0.elf.light_kernel.dispatch.json`（`generator.cc` 里 `record_dispatch`/`DispatchLogEntry` 机制自带的逐 op 输出 shape 记录），发现所有下采样/上采样边界处的节点（比如 node 3 这个 `fused::conv_batchnorm`）在两次编译里报的输出 shape 是**完全相同的字符串**（`1,64,128,128`），而 512×512 输入下它本该是 `1,64,256,256`——128×128 正是原始 256×256 导出在第一级下采样后的尺寸，被原封不动地搬进了 512×512 的编译产物里。同一时间把两次编译加 `LIGHT_TCM_NEGOTIATE=1` 跑出来的 TCM 分片决策日志逐字节对比，这 10 个节点的 `task_slot`/`out_slot`/`slices` 数值也完全相同——说明这不只是 dispatch 日志这一层的显示问题，是真正喂给 codegen 做 TCM tile 切分、循环边界计算的 H/W 本身就是错的。

链路：

1. `_extract_onnx_graph_descriptors()`（`scripts/export_torch_to_moonir.py:2606` 附近）先 `model = _load_onnx(input_path)` 把 `pmrid_fp16.onnx` 读进来——这个文件本身是按 `torch_pretrained_fp16_256x256.onnx` 静态导出的，`graph.input` 声明的维度就是写死的 `1,4,256,256`。
2. 紧接着在**完全没有改动这个声明维度**的前提下调用 `onnx.shape_inference.infer_shapes(model)`（2619-2633 行）——这一步确实接收了 `input_shape` 这个参数，但从代码看它从未被用来 patch `model.graph.input`/`graph.output` 的 `dim_value` 后再跑 shape inference；于是 onnx 自己算出来的每一个中间张量的 `value_info`（128×128、64×64、32×32、16×16……这些下采样阶梯）全部是基于**原始 256×256** 算出来的，和编译时真正请求的 `--input-shape` 无关。
3. 这些"写死的" shape 随后在 `src/sol/codegen/generator.cc:2107-2123` 那条优先级规则里被当成**权威**：注释写得很清楚——"inferred shapes now only fill in where the frontend has nothing concrete"，也就是只有当前端（这里就是 ONNX 导入出来的 moon IR）压根没给出具体 shape 时，C++ 这边自己算的 `InferShapes()`（它确实正确使用了 `--input-shape`）才会被拿来兜底。但 ONNX 导入出来的 shape 是"具体但错误"，不是"空的"，于是这条优先级规则反而保护了这个错误值，把它一路带到 codegen。

也正因为这样，256×256 这一个 shape 之所以"恰好是对的"，并不是因为别的 shape 触发了什么特殊的 codegen bug，而是单纯因为 256×256 的编译请求和 `pmrid_fp16.onnx` 文件本身的静态导出尺寸**刚好一致**，这条"用导出时写死的 shape inference 结果"的逻辑才没暴露出问题——换句话说，这很可能不是 PMRID 专属的 bug，而是**任何 ONNX 输入、只要编译时 `--input-shape` 和模型文件本身导出时的静态尺寸不一致，都会命中同一条路径**。

修复方向：在 `_extract_onnx_graph_descriptors` 调用 `onnx.shape_inference.infer_shapes(model)` 之前，把 `model.graph.input`（以及 `graph.output`）的维度 patch 成 `input_shape` 参数实际要求的值（和 `dump_pmrid_ref_shape_probe.py` 里对付 onnxruntime 用的是同一招，只是这里要落在导出到 moon IR 这条链路上，且更适合 patch 成具体数值而不是符号维度，这样 onnx 自带的 shape_inference 能直接算出正确的中间 shape，而不是退化成 "dynamic" 再指望 C++ 侧那个更简化的 `InferShapes()` 兜底）。具体实现和验证结果见下一节。

仓库里还有一套按 dump-site 序号导出逐层激活的机制（`LIGHT_SPIKE_DUMP_LAYERS` 环境变量，`tests/integration/lightc_vp_baremetal_gem5.py:904` 附近注释提到配套的 `tmp/spike_layer_compare.py`，但那个比对脚本本身没有留在仓库里）可以用来做更细粒度的逐层数值比对；这次直接对比 `dispatch.json` 的 shape 字段外加 `LIGHT_TCM_NEGOTIATE` 日志就已经锁定了根因，没有用到这套机制。

**这个 bug 已经修复（记录于 2026-11-25），512×512 和真正的目标 shape 544×960 都已经 Spike cosine PASS。** 改动分两处，分别对应上面链路里的两个环节：

1. **`scripts/export_torch_to_moonir.py`**（新增 `_override_onnx_declared_input_shape()`，在 `_extract_onnx_graph_descriptors()` 里调用）——在跑 `onnx.shape_inference.infer_shapes(model)` 之前，把 `model.graph.input` 的声明维度 patch 成编译时真正请求的 `input_shape`（rank 要对得上才会 patch，维度不变时整个函数是 no-op，不影响 256×256 这条已验证路径）。光 patch 输入还不够：
   - 原来的合并逻辑（"把 `_inferred.graph.value_info` 里`model.graph.value_info` 还没有的名字加进去"）只会给**全新**的名字补 shape，一个本来就带着导出时 value_info 的图（典型 `torch.onnx.export` 都会带）会让旧的 256×256 shape 原封不动地留着——所以这次 override 发生时要先 `del model.graph.value_info[:]`，把所有名字都变成"新的"，才能让每个中间张量都吃到基于新 input_shape 重新算出来的 shape。
   - `graph.output` 的 shape 不在 `value_info` 里，`infer_shapes` 是把它算到返回的 `_inferred.graph.output` 上的，**原来的合并代码根本没把这部分抄回来**——第一轮验证时就是栽在这里（`error: conv_residual_add fallback: unresolved output shape for output (node 148)`，PMRID 最后一个全局残差 Add），补的做法是 override 发生时也把 `model.graph.output` 清空、再从 `_inferred.graph.output` 按名字 `CopyFrom` 回来。
2. **C++ 侧的管线此前从未把 `--input-shape` 传给这个导出脚本**：`include/light/star/frontend/importer.h` 的 `ImportOptions` 加了 `input_shape` 字段，`src/compiler/driver.cc` 把 `request.input_shape` 接进去，`src/star/frontend/importer.cc` 在拼子进程命令行时追加 `--graph-input-shape <value>`——**只在 `input_kind == "onnx"` 时**加这个参数，torchscript/tflite 两条路径保持原来"dynamic"的默认行为不变，不去动它们已经验证过的 shape 解析逻辑。

验证结果：

```
pmrid_512x512_debug_cosine: cosine=1.000001431 threshold=0.990000000
pmrid_512x512_debug_cosine: top1=881 ref_top1=1048090 top5_overlap=5/5 max_abs=0.046875

pmrid_544x960_cosine: cosine=0.999984860 threshold=0.990000000
pmrid_544x960_cosine: top1=857 ref_top1=857 top5_overlap=5/5 max_abs=0.046875
```

（`512x512_debug` 的 `top1`/`ref_top1` 不相等是预期的——那是对 262,144 个 fp16 元素里哪一个数值最大的比较，cosine/top5_overlap 已经说明整体吻合，不是正确性问题。）256×256 回归测试确认无变化（`cosine=0.999997854`，和这条 bug 修之前完全一致）。至此，544×960（对应真实 1920×1080 bayer 输入）这个目标 shape 的 Spike 正确性已经跑通。

**544×960 真实 timing 实测结果（记录于 2026-11-25，不再是外推）：**

```
[P] prog=175991772 tcm_hi=966656/966656 silu_fb=0 tcm_fb=0/0
simSeconds 0.177033  (gem5 stats，与上面周期数一致)
```

换算成时间：`175,991,772 cycles / 1e9 Hz ≈ 175.99 ms`（单 PE，544×960 一帧）。几个直接从实测数据得到的结论，不再需要猜：

- **TCM 命中率仍然是 100%**（`tcm_hi=966656/966656`，和 256×256 一模一样）——之前文档里担心的"960×540 的中间激活可能装不进 TCM、触发额外 DMA 往返"这个风险点，实测没有发生，至少在当前的 TCM tile 切分策略下没有出现新的瓶颈。
- **和面积比外推对比**：`(544×960)/(256×256)` 的面积比是 522240/65536 ≈ 7.97×；而实测周期数比值是 `175,991,772 / 24,807,315 ≈ 7.10×`，比面积比低了约 11%——这印证了之前"固定开销会被摊薄，大图实际可能比线性外推略快"这条 caveat，而且现在是用真实数据确认的，不是理论推测。
- **折算到 2 PE、30fps 目标的差距**：最终部署目标是 2 个 PE（不是 4 个），按理想对分估算 `175,991,772 / 2 ≈ 87,995,886 cycles ≈ 88.0 ms/帧`；对比 30fps 的 33.3ms 预算，差距约 `88.0 / 33.3 ≈ 2.64×`——比之前用 256×256 外推算出来的 2.95~3.56× 还要再小一些。

这个差距本身应该怎么解读（int8 能不能单独补齐、架构改动是否还划算、`PMRID_arch_mod.md` 里几个方案要不要跟着这个新数字重新核算）留到下一步按需讨论，这里先如实记录实测数字。逐层 profiling 的结果见下一节。

### 网络架构层面可尝试的优化方向（汇总，记录于 2026-11-26～2026-12-02）

**耗时画像**：用 `--profile quiet-timing` 跑了一遍 544×960（全量 4541 轮调度，按 kernel 聚合 `total`/`wait`，`ctrl_runtime.c` 的 `lk_perf_round_print` 打的 `[T] op<N> r<round> <kernel> total=... wait=...` 行）：

```
kernel          cnt    total       %total   wait        wait%
dwconv5x5      1620   61,176,518   31.1%    9,160,914   15.0%
dwconv3x3      1746   59,002,770   30.0%    7,535,640   12.8%
conv1x1         895   45,452,239   23.1%   29,263,208   64.4%
conv3x3         272   18,363,380    9.3%   12,621,855   68.7%
ConvTranspose     4    9,336,954    4.7%    9,302,569   99.6%
Add               4    3,526,596    1.8%    3,492,207   99.0%
```

（`quiet-timing` 自带记录开销，总周期数比 `clean-timing` 干净基线 175,991,772 高——`[P] prog=242,660,089`——这里的 `%total`/`wait%` 只看相对占比；另外 `gaps` 占 `rounds` 总量约 20.1%，是轮与轮之间纯调度空隙，不属于任何 kernel，是 codegen/调度层面的开销，不是网络架构能直接改的。）

**结论（已对应到 PMRID 源码 `models/net_torch.py` 的具体模块）：**

1. **`ConvTranspose`（4 个 `DecoderStage.upsample`）**：只占 4.7% 总时间，但 wait 高达 99.6%——几乎纯粹在等数据，是效率最差、最集中的单一目标。**已验证可以优化，见后面"`Resize` 架构"一节的结果。**
2. **4 个未融合的残差 `Add`**：就是每个 `DecoderStage.forward` 里 `upsample(x) + proj_conv(skip)` 这一步，和 #1 是同一个模块、同一个位置，同样接近 99% 都在等；量不大（1.8%）但效率差。**已验证**（直接读 `resize_best235`/原始 ConvTranspose 两份编译产物的 `dispatch.json`，不需要重新跑 VP）：换成 `Resize` 之后这 4 个 Add 依然是独立的 `lk_add_fp16_rvm`，和原始 ConvTranspose 版本完全一样未被融合——不是回归，是因为 light 现有的"Add 折进 conv epilogue"融合只认前驱是 conv 的情形，`Resize`/`ConvTranspose` 都不是 conv，这几个 Add 从结构上就不是候选者，换哪种上游 op 都不会改变这一点。
3. **`conv1x1`/`conv3x3`（`conv0`/`out1` 两个唯一的稠密卷积）**：wait 占比 64~69%，是这颗芯片上 dense 卷积本身的带宽税，不是某一层特别差。
4. **depthwise（5×5+3×3，合计 61.1% 总时间，wait 只有 13~15%）**：这部分跑得很健康（接近矩阵引擎发射上限，瓶颈在 scalar/load，不在等数据），`KERNEL_PRINCIPLES.md` 的逐 tap 开销分解也证实 dig2 的 load/scalar 开销已经是地板，矩阵指令本身不是瓶颈。占比高纯粹是因为数量大（3366/4541 轮都是它）——**不要把"优化 depthwise 这个 kernel"当成目标**，换成等效感受野的 dense/分组卷积会让总 MAC 膨胀到 8~10 倍，带宽只会更紧张。但**depthwise 的工作量（tap 总数）本身仍然是架构层面最大的一块优化空间**，成本模型是 `tap 数 × load/scalar 固定单价`，"跑多少次"完全由网络架构决定：
   - depthwise 5×5 全部在 encoder（`EncoderBlock.conv1`/`conv2`，24 处）；5×5 每个位置的 tap 数是 3×3 的 25/9≈2.78 倍——换成 3×3（配合加深网络补感受野）能线性砍掉这部分 tap 数。
   - depthwise 3×3 全部在 decoder + proj 分支 + `encdec`（约 19 处），round 数（1746）反而比 encoder 的 5×5（1620）更多，因为它们跑在分辨率逐级变大、直到接近满分辨率的解码路径上。
   - 减通道数/减 block 数：tap 数跟通道数线性走。
   - **提早下采样**（用已支持的 stride=2 卷积实现，不要用 `light` 不支持的显式 SpaceToDepth/PixelUnshuffle）：depthwise 和 pointwise 的 tap 数都正比于 H×W，这条收益对所有下游层都生效，是这几条里对总量影响最大的一条。

**现阶段优先级（2026-12-02 更新）：**

1. ✅ **`ConvTranspose` → `Resize`+1×1 卷积**——已完成并验证，见后面一节，cycle 数小幅下降（~1.6%）。
2. ✅ **encoder depthwise 5×5→3×3**——已完成并验证（真实训练权重 `resize_dw3x3_best182`，见后面"depthwise tap 数裁剪"一节），cycle 数下降 14.0%，画质确认正常，可以定案采用。
3. ✅ **encoder block 数 `[2,2,4,4]→[2,2,2,2]`**——已完成并验证（真实训练权重 `resize_blockdrop_best178`，见后面"减 block 数"一节），cycle 数再降 11.2%，画质确认可接受，可以定案采用。
4. ✅ **Combo B（encoder block 数 `[2,2,2,2]→[2,2,1,1]` + `dec1.decode_conv` 去掉）**——已完成并验证（真实训练权重 `resize_comboB_best186`，见后面"逐 block 消融候选的 cycle 数探测"一节），cycle 数再降 6.30%（相对 `resize_blockdrop_best178`；叠加后相对最初基线共 29.6%），网络侧确认 PSNR/SSIM 无明显掉点，主观画质"边缘伪色稍重但可接受"——是目前几次架构改动里第一次伴随可感知（但可接受）代价的一次，已采用。
5. ✅ **减通道数（方案1：逐层敏感度分析定位的非一刀切缩放，`enc3_out`/`enc3_mid`/`dec1_out` 砍到 50%，其余维度不动）**——已完成并验证（真实训练权重 `channelscale_partial_best152`，见后面"减通道数：从逐层敏感度分析到真实训练"一节），cycle 数再降 4.91%（相对 `resize_comboB_best186`；叠加后相对最初基线共 33.1%），网络侧确认 PSNR 代价小、主观画质可接受，可以定案采用。这条路线走过一次弯路：第一版"统一 0.75× 一刀切"虽然 dummy 探测 cycle 收益更大（13.4%，叠加 39.0%），但真实训练后两个数据集画质都明显掉点、主观不可接受，根因排查定位到是统一倍率本身没有逐层数据支撑（细节、以及探测过程中顺带订正的编译约束/指标误读，见"减通道数：实操方案与第一版探测"一节）；逐层零训练敏感度分析（方法见"减通道数：从一刀切倍率到逐层敏感度分析"一节）之后才定位出 `enc3`/`dec1` 是真正安全的维度，`enc2`/`dec2`/`dec3` 不安全。另外，网络侧在做敏感度分析时意外发现 `enc4`+`encdec` 这条支路的输出经 ReLU 后对最终结果贡献恒为数学上精确的零（从项目最原始的 checkpoint 起就是如此，不是训练训死的）——按网络侧要求暂不处理，只记录在案，理论上是比任何"减通道数"都更大的一个零代价优化空间。提早下采样这条还没探测。
6. **暂不优先**（都是编译器/硬件侧的事，不是网络侧要补的差距，等 `light`/`ai_vp` 自身能力迭代后再回来验证）：2-PE 切分（`light` 当前多 PE 机制面向 transformer 设计，对纯卷积网络 `--num-pe 2` 大概率切不动卷积这 98%+ 的 cycles）、调度 gap、未融合的残差 Add（已验证不是融合候选，理论上限只有 1.8% 总时间，比 `ConvTranspose` 那次的 4.7% 还小——即使教会 codegen 做"非 conv 前驱 + Add"这种新融合模式也划不来优先做）、int8（硬件同事反馈 `light` 对 int8 的支持目前还不成熟）、`lk_fused_dwconv_clip_fp16_cblk_rvv` 的 SystemC timing 向量引擎调度 bug（2026-12-16 在减通道数探测时发现，`Co` 不是 16 倍数时会退到这条路径并让 `clean-timing` 直接崩溃——目前靠"把通道数调整到 16 的倍数"绕开，根治需要 `light`/`ai_vp` 侧介入，不是网络侧能解决的）。
7. **纯投机、无数据支持**：ShiftNet 式"无参数空间 shift + 纯 1×1 卷积"，取决于这颗芯片 DMA/寻址单元是否支持廉价的偏移读取，没人验证过。

**排查建议：** 第 4 步如果失败，大概率卡在这几个地方之一：`source env.sh` 没找到 Spike 二进制（检查第 2 步的产物路径，注意上面提到的 checkout 布局差异）、Python 环境没有 `onnx`/`onnxruntime`、`Models/pmrid/` 下没有 `pmrid_fp16.onnx`（`prepare_pmrid.py` 还没跑，或者 `--src` 指的上游文件在这台机器上根本不存在——见"第 0 步"）、`clang not found`（`LIGHT_LLVM_TOOLCHAIN` 没指向一份同时带 MLIR 和 RISC-V sysroot 的完整工具链——参考上面"本地没有内部 SDK 时"那节编一份 `~/opt/llvm-full`）。如果改用 `tiny_bert` 这个备选例子，额外需要 `torch`/`transformers`，而且可能报 `unsupported ops: ...`（模型导出脚本用的 `torch`/`transformers` 版本比脚本写的时候新，需要类似 `dynamo=False` 和改写 attention mask 构造那样的兼容性改动）。先用 `./build/lightc run --manifest <outdir>/manifest.json` 走纯 CPU 参考路径能排除是不是模型/编译本身的问题（而不是 Spike/工具链的问题）。

第 5 步如果报 `gem5.opt: error: unrecognized arguments: --dram_latency=...`（或者任何 `aics_fs_setup.py`/`cosim_parser` 不认识的 flag），先别怀疑 `aics_g1_timing` 没编译对——很可能是 `third_party/ai_vp` 的顶层仓库已经 `git pull`/`git checkout` 到了更新的 commit/tag，但 **submodule 没跟着同步**（`git submodule status` 看到 commit 前面带 `+` 号就是这个意思）。`configs/aics_g1_timing` 的 schema（`project.yaml`）是从 `modules/esp_gem5` 这个 submodule 生成的，Spike 本体在 `modules/riscv-isa-sim` submodule 里——顶层仓库的 `git pull` 只会更新这两个 submodule 应该指向的 commit 指针，不会自动把实际内容拉下来。补一条 `git submodule update --init --recursive`，再回到第 2 步把 Spike 和 `aics_g1_timing` 都重新 `cosim_cli.py builder ... config && ... build` 一遍——`make`/`scons` 如果打印 `Nothing to be done`，说明 submodule 还没真正同步，重新编译不会有任何效果。另外，ai_vp 的更新也可能连带要求 `~/opt/llvm-full` 升级：比如 `sw/aics_g1_hal` 某次 bump 用到了编译器还不认识的新 builtin（像 `__riscv_th_msetfence`，需要 `aics_llvm_toolchain` 源码里已经有对应的 `.td`/CodeGen 支持），这时候 `lightc_vp_baremetal_gem5.py` 会在编译 `vp_deps`（`sw/aics_g1_hal`）那一步报 `call to undeclared function`，解法是去 `~/opt/aics_llvm_toolchain` 检查有没有更新的 tag（`git fetch --tags`），切过去之后用"本地没有内部 SDK 时"那节的命令重新编一遍 `~/opt/llvm-full`——这类改动通常会牵连 LLVM 里被广泛 `#include` 的生成头文件（比如新增一个 intrinsic 会让 `Intrinsics*.td` 重新生成，进而让几乎整个代码库都要重编），即使实际 diff 很小，也不要指望这是一次快速的增量编译。

### 已知环境状态（记录于 2026-11-23，可能已过期）

在一台没有内网 `13p1_unified_sdk`、没有 GPU、只允许用 `vp` 这个 conda 环境跑 Python 的沙箱机器上，按本文档从零走了一遍：`third_party/ai_vp` 符号链接、Spike 编译、本地从源码编出的 `~/opt/llvm-full`（host+MLIR+RISC-V sysroot 一份完整工具链）、`lightc` 构建、`tiny_bert` 和 `pmrid` 两个模型的准备与编译——全部跑通，`lightc compile` 成功、RISC-V 交叉编译+链接成功、Spike 实际执行成功（`rc=0`）；`~/opt/llvm-full` 已验证可以同时承担"构建 `lightc`"和"编译/运行模型"两个角色，不需要像早期踩坑时那样配两份工具链来回切换。`tiny_bert`（fp32）编译/执行链路通但输出全零、余弦比对未过，根因尚未定位（见上面"`tiny_bert` 这个更轻量的备选例子，已知有 bug"一段）；`pmrid`（fp16）端到端真正 PASS，Spike 正确性和 gem5 timing 两条路径都走通了（见第 4、5 步）。若读到本节时该状态已变化，以仓库当前实际情况和上面各节的最新内容为准，不要依赖这条记录。

**2026-11-23 的后续更新：** `third_party/ai_vp` 后来又拉了一次上游更新（submodule 也同步了，`sw/aics_g1_hal` 升到 v0.3.1，`aics_g1_timing` 的 schema 新增了 `dram_latency` 等参数），`~/opt/llvm-full` 也因为 `sw/aics_g1_hal` 用到的新 builtin（`__riscv_th_msetfence`）重编了一版（`aics_llvm_toolchain` 切到 `aics_llvm_toolchain_v0.4.1`）。重编 Spike + `aics_g1_timing` 之后用新工具链重跑 pmrid（fp16），Spike 正确性依然 PASS，但 `cosine` 从 `0.999997854` 变成了 `0.999973568`——数值上仍远高于 0.99 的阈值，判断是 Spike/HAL 这次更新带来的正常抖动，不是回归；如果后续又出现类似的小数点漂移，属于预期内的行为，不必惊讶。

**补充背景（PMRID 源码模块对应）：** PMRID 网络源码在 PMRID 仓库的 `models/net_torch.py`（`Network` 类），不在 `light` 仓库里。结构：`conv0`(4→16, dense 3×3) → `enc1~enc4`（4 个 EncoderStage，通道数 16→64→128→256→512，block 数 2/2/4/4）→ `encdec`(512→64，depthwise 3×3 压缩，跑在全网络分辨率最低处) → `dec1~dec4`（4 个 DecoderStage，对称地把通道数升回 64→32→32→16，分辨率升回 enc3/enc2/enc1/conv0 各自的尺度）→ `out0`(depthwise 3×3) → `out1`(16→4, dense 3×3) → 全局残差 `pred = inp + x`。`depthwise（dig2）` 的真实瓶颈是 load + scalar setup、不是矩阵发射带宽/MAC 密度——`mlmdig`+`mfmac.ll/hh` 是独立于 `mfmacc` 的专用对角指令路径，`KERNEL_PRINCIPLES.md` 的逐 tap 分解显示 loads 占 5.2 cyc、scalar 占 4.7 cyc，4 条 `mfmac` 只占 4.5 cyc，矩阵指令本身不是瓶颈，这也是上面"不要换 depthwise 算子类型，但要砍它的工作量"这条结论的硬件侧依据。

2-PE 切分、调度 gap 这两项"不改网络结构"的测试项之所以暂不优先：`light` 现在的多 PE 切分机制（`README.md` "Multi-PE" 一节）是面向 transformer 工作负载设计的（weight GEMV 按输出列切、attention 按 head 切，**卷积节点没有任何 `pe_rank` 分支**），对 PMRID 这种纯卷积网络，`--num-pe 2` 大概率切不动占 98%+ cycles 的卷积部分，2-PE 真实耗时很可能接近单 PE 耗时而不是理想对分；调度 gap 同理，会随 `light` 自身迭代而变化。未融合的残差 Add 不属于这一类——它是否值得融合、上限多大已经验证清楚（见上面优先级列表第 3 条），不是"等 light 迭代"才会揭晓的未知项。int8（`int8_fp16head`）本来是最该优先测的真实硬件杠杆，但硬件同事反馈 `light` 对 int8 的支持目前还不成熟，一并搁置，等编译器/硬件那边迭代到位后再回来验证。

### PMRID 侧已经把 ConvTranspose 换成了 PixelShuffle，但 `light` 还不认识 `DepthToSpace`（记录于 2026-11-27）

PMRID 侧（`PMRID_arch_mod.md` 第 11 节）把 `DecoderStage.upsample` 从 `nn.ConvTranspose2d(kernel_size=2, stride=2)` 做了无损重参数化，换成 `Conv2d(1x1) + PixelShuffle(2)`——这两者在 `kernel_size==stride` 且无 padding 时数学上精确等价（经随机权重 + 真实 checkpoint 两层验证，diff 在 1e-6 量级），导出到 ONNX 后 `ConvTranspose` 节点消失，变成 4 个 `DepthToSpace` 节点（`models/torch_pretrained_subpixel_fp16_256x256.onnx`）。这是 PyTorch/ONNX 层面的工作，还没有在 `light`/`ai_vp` 侧验证过硬件延迟。

实测：`light` 现在**完全不支持 `DepthToSpace`**（`src/`、`scripts/` 里搜不到 `DepthToSpace`/`PixelShuffle`/`SpaceToDepth` 的任何踪影），直接拿这份新 ONNX 跑 `lightc compile` 会在导入阶段就失败：

```
frontend import failed: unsupported ops: DepthToSpace
```

`light` 要支持这条路径得先补上 `DepthToSpace` 的 codegen（纯内存重排，没有算术）。但后来改用功能等价的 `Resize`+1×1 卷积（`star.resize` 已支持，见下）验证通过、耗时也不输 `ConvTranspose`（见后面"`Resize` 架构"一节），所以没有必要再投入补 `DepthToSpace` 支持。

### `light` 当前完整支持的 ONNX 算子列表 + 候选架构改动的编译风险对照（记录于 2026-11-27）

任何网络架构改动，只要**引入了一个不在下面这个列表里的新算子类型**，就会在 `lightc compile` 的导入阶段直接报 `unsupported ops: ...` 失败（干净的错误，不是算错）；只要改动复用的是列表内已有的算子（哪怕换了 kernel_size、通道数、stride 这些属性），编译上就是安全的。这是 `src/star/frontend/importer.cc` 的 `SupportedOps()`（55 个算子，2026-11-27 的版本，以后可能增减）：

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

**一个值得注意的点**：`star.resize`（对应 ONNX `Resize`，即最近邻/双线性插值）在支持列表里——`PMRID_arch_mod.md` 方案 A 最早提的"插值 + 1×1 卷积"替换 ConvTranspose，比实际做的 PixelShuffle 重参数化**更安全**（`DepthToSpace`/`PixelShuffle`/`SpaceToDepth` 都不在列表里）。最终采用的就是这个插值方案，见后面"`Resize` 架构"一节。

对照目前讨论过的候选改动：

| 改动 | 编译风险 | 原因 |
|---|---|---|
| encoder depthwise 5×5→3×3 | 低 | 仍是 `star.depthwise_conv2d`，只是 kernel_size 属性变了 |
| 减通道数/减 block 数 | 低（效率上可能有代价） | 算子类型不变；但 depthwise 的 `Co` 必须是 **16 的倍数**才能走健康的 RVM 路径（`(Co & 15) == 0`，`variant_select.cc`），不满足会退到较少被跑到的 RVV 兜底 kernel——2026-12-16 实测过这条兜底路径在 SystemC timing 模型里有一个未修复的向量引擎调度 bug（见"减通道数：实操方案与第一版探测"一节），不只是效率打折，当前会直接崩溃 |
| ConvTranspose → Resize + conv | 低，**已采用** | `star.resize` 已支持，已验证 Spike/timing |
| ConvTranspose → PixelShuffle/DepthToSpace | **已确认不行** | 就是本节记录的这次 |
| 提早下采样，用 explicit SpaceToDepth/PixelUnshuffle | 高 | 和 DepthToSpace 同一类，不在列表里 |
| 提早下采样，改用 stride=2 卷积实现 | 低 | encoder 本来就全是 stride=2 卷积做下采样 |
| ShiftNet 式 shift | 待查 | 如果用 `star.pad`+`star.slice` 实现，两者都支持，可能可行；如果是专门的 shift 算子，不行 |

建议：以后任何候选架构改动，投入训练之前先花几分钟把候选用到的 ONNX 算子对照这个列表过一遍（哪怕只是导出一个随机权重的小样例图，不需要真训练），比训练+验证完才撞上不支持的算子成本低得多。

### `Resize` 架构：codegen bug 定位与修复（记录于 2026-12-01）

PMRID 侧把 4 个 `DecoderStage.upsample` 从 `ConvTranspose2d` 换成 `Resize`（最近邻 2x）+1×1 卷积并训练出真实权重后，编译链路走通，但 Spike 输出 **100% 是 NaN**（同一份权重在 onnxruntime 上正常）——确认是 `light` 侧的 codegen bug，不是模型/权重问题。已修复：

- 根因在 `lk_cast_fp16`（`Resize` 前后做 fp16↔"f32" 类型转换的 kernel）：它原本只认识 int32/uint8 源数据，把任何别的源都硬当 int32 读；调用它的 `cast_resize.cc` 传的是目标类型而非源类型，二者凑在一起，第一次有 fp16 激活值真正经过这条 `Cast` 路径时整段读错，产生 NaN。
- 顺带修了一个独立小 bug：`PlanCblkSlots`（`cblk_island_plan.cc`）没有处理 `Cast` 节点的布局透传，导致 layout-check 诊断出一组本该一致的 slot/emitted 不一致；和上面的 NaN 无关，一并修了。

修复后 Spike 正确性恢复正常（数据见下一节），原始 ConvTranspose 版本 256×256 回归测试确认无变化。

### `Resize` 架构：最终 cycle 数据（记录于 2026-12-02）

最终采用的权重是 `resize_best235`（和上面定位 bug 时用的中间权重结构完全一致，只是权重不同），PMRID 侧已确认画质接近无损。

一条排查记录：中间有一版导出（`resize_best19`）在 `Resize` 前后各插了一个 `Cast` 节点（dtype 转换），命中了 `lk_cast_fp16` 另一个独立的调度缺陷——该 kernel 在这种用法下单轮几乎 100% 的时间都花在 `wait` 上，曾经一度把 clean-timing 跑到约 4.84 亿 cycle。这不是架构本身的问题：PMRID 侧把导出改成 `Resize` 直接作用在 fp16 上（去掉前后两个 Cast）之后就恢复正常。**`lk_cast_fp16` 这个调度缺陷本身目前仍未在 `light` 侧根治，只是被这次导出改动绕开了**——以后任何模型的导出路径如果又对大 tensor 插入 Cast，有重新踩到同一个坑的风险，值得找机会补一个真正的修复。

最终 256×256、单 PE `clean-timing` 实测：

| 架构 | cycles | 相对原始 ConvTranspose |
|---|---|---|
| 原始 ConvTranspose（基线） | 24,807,315 | — |
| `Resize`+1×1 卷积（`resize_best235`） | 24,405,050 | 快约 1.6% |

Spike cosine `0.999998033`，top1/top5 全部对齐，无 NaN。

**结论：`ConvTranspose → Resize+1×1 卷积` 这个架构改动在耗时上安全、略有正向收益**（符合最早 profiling 预判的理论上限量级：4 个 `ConvTranspose` 只占 4.7% 总时间，就算 99.6% 的 wait 全部消除，理论上限也就 ~4.7% 左右）**，画质已确认接近无损，可以定案采用。**

### depthwise tap 数裁剪：encoder 5×5→3×3（记录于 2026-12-02～2026-12-03）

在网络侧投入真实训练之前，先在 `resize_best235` 的 ONNX 上做图手术：把 encoder 里 24 处 depthwise 5×5（`EncoderBlock.conv1`/`conv2`，`enc1~enc4`）原地 center-crop 成 3×3，权重不重训（`scripts/pmrid_dw3x3_probe_surgery.py`，按 `group==out_channels` 结构化识别目标节点，不会碰到 decoder/`encdec` 本来就是 3×3 的那些、也不会碰两个稠密卷积），对应 profile `fp16_resize_best235_dw3x3_probe`（dummy 权重，只用于编译+耗时探测，不代表画质）。这类探测完全在 light/ai_vp 侧完成，不需要网络研究侧先投入 PSNR 预算——两天后网络研究侧用同样的架构（encoder depthwise 全部 3×3）重新训练出了真实权重（`resize_dw3x3_best182`），两版结果列在一起：

**编译结果**：干净通过，kernel 选型不变，仍然走 `lk_fused_dwconv_clip_fp16_cblk_rvm_dig2` 这条健康路径，没有退化到别的 kernel 变体——说明单纯改 kernel_size 对 codegen 是安全的。

**256×256、单 PE `clean-timing` 实测**：

| 架构 | cycles | 相对 `resize_best235` | 相对最初 ConvTranspose 基线 |
|---|---|---|---|
| `Resize`+1×1 卷积（`resize_best235`，已采用） | 24,405,050 | — | 快 1.6% |
| + encoder depthwise 5×5→3×3，dummy 权重探测 | 20,983,504 | 快 14.0% | 快 15.4% |
| + encoder depthwise 5×5→3×3，真实权重（`resize_dw3x3_best182`） | 20,983,504 | **快 14.0%** | **快 15.4%** |

真实权重和 dummy 探测的 cycle 数逐字节相同——符合预期：这台 VP 的 timing 由编译期静态调度（round/kernel-call 安排、tile 切分、DMA 大小）决定，只取决于计算图结构，和权重/激活值的具体数值无关；Spike 侧的 `minstret`（指令计数）两次也完全一致，是同一个结论的另一个印证。真实权重 Spike cosine `0.999997854`，top1/top5 全部对齐，画质正常，不是占位数据。

和理论预期的对照：544×960 profiling 表里 `dwconv5x5`（就是这 24 处）占总时间 31.1%，tap 数是 3×3 的 25/9≈2.78 倍，如果成本严格跟 tap 数线性走，理论上能省到总时间的 ~20 个百分点；实测只省了 14%，说明这部分成本有一块是"每 tile 固定开销"（load/scalar setup），砍 tap 数砍不掉那部分——但即便打了折扣，14% 仍是目前验证过的所有架构改动里最大的单项收益，比 `Resize` 那次高一个量级。

**结论：`encoder depthwise 5×5 → 3×3` 这个架构改动耗时上明显受益（14.0%）、画质确认正常，可以定案采用**。减通道数/block 数、提早下采样这几条还没探测，`light` 侧可以用同一套图手术方法，随时对任意候选 kernel_size/通道数/block 数方案先给出真实 cycle 数，不需要等真实权重训练出来再验证——是接下来数据支持力度最高的方向（block 数的探测结果见后面一节）。

### 减通道数/减 block 数：原理和实现方式（记录于 2026-12-11）

对应 PMRID 源码两组独立配置：encoder 通道数 `16→64→128→256→512`/decoder 对称 `64→32→32→16`（**宽度**），以及 encoder 四个 stage 的 block 重复次数 `[2,2,4,4]`（**深度**）。两者的成本模型不一样：

- **通道数（宽度）**：depthwise 成本随通道数线性走；但 inverted residual 里做跨通道混合的 **pointwise 1×1**，成本正比于 `Cin×Cout`——整体按比例 r 缩放宽度时按 **r² 下降**。结合 `Models/pmrid/model.toml` 里早就记下的定性（PMRID 是带宽瓶颈，不是算力瓶颈：0.981 GMAC / 105.2 MB 激活流量，远低于 31 MAC/B 的平衡点），通道数直接决定每层要搬多少字节的权重+激活，是对带宽税最直接的一刀，潜在收益可能比已验证的 depthwise tap 裁剪（14.0%）还大。代价是纯粹的容量/带宽取舍，不影响感受野，PSNR 影响只能靠训练验证。
- **block 数（深度）**：同一 stage 内各 block 通道宽度相同，砍掉几个 block 就线性砍掉几份完整的 depthwise+pointwise 开销；代价是网络深度/非线性层数变少，对需要更深结构才能学到的降噪模式可能有损。`enc3`/`enc4` 各 4 个 block、跑在较低分辨率上，是深度冗余最可能先砍的位置。

**网络侧实现**（两者都是重新训练，不是无损重参数化）：改 `net_torch.py` 构造 `EncoderStage`/`DecoderStage` 时传入的通道数列表/block 数列表。导出 ONNX 后算子类型不变（还是 `star.conv2d`/`star.depthwise_conv2d`/`star.gemm`），编译风险"低"，和已验证过的 kernel_size 改动同一类。

**ai_vp 侧图手术探测的复杂度不对称**：砍 block 数只需要在 ONNX 图里删掉某几个重复 block、把残差链重新接上，不涉及任何维度改写，比上次的 kernel_size 裁剪还简单；砍通道数要沿着整条 stage 的子图逐节点同步裁剪权重张量维度（下游所有消费者的 `Cin` 都要跟着变），工作量大得多。这是先选"砍 block 数"做下一个探测对象的直接原因。

### 减 block 数：encoder `[2,2,4,4]→[2,2,2,2]`（记录于 2026-12-11）

先在 `resize_dw3x3_best182` 的 ONNX 上做图手术探测：删掉 `enc3`、`enc4` 各 4 个 block 里末尾的 2 个（`enc3.2`/`enc3.3`/`enc4.2`/`enc4.3`，共 28 个节点），把残差链重新接到各自 stage 最后保留的那个 block 的输出上。和上次的 kernel_size 裁剪不同，这次连权重裁剪都不需要——每个 stage 内通道宽度/分辨率不变，纯粹是节点删除+张量改名，不触碰任何权重张量，比"dummy 权重"还要再轻一层，只是结构性旁路，只用于编译+耗时探测，不代表画质。

PMRID 侧随后用同样的架构（encoder block 数 `[2,2,2,2]`）重新训练出真实权重（`resize_blockdrop_best178`），PSNR 确认可接受。两版结果列在一起：

**编译结果**：两版都干净通过，走 dig2 健康路径；真实权重 Spike cosine `0.999997914`，top1/top5 全部对齐，和结构性旁路探测时的 `minstret`（指令计数）逐字节相同。

**256×256、单 PE `clean-timing` 实测**：

| 架构 | cycles | ms | 相对上一步 | 相对最初基线 |
|---|---|---|---|---|
| `Resize`+1×1 卷积（已采用） | 24,405,050 | 24.41 | — | 快 1.6% |
| + encoder depthwise 5×5→3×3（已采用） | 20,983,504 | 20.98 | 快 14.0% | 快 15.4% |
| + encoder block 数 `[2,2,4,4]→[2,2,2,2]`，结构性旁路探测 | 18,632,631 | 18.63 | 快 11.2% | 快 24.9% |
| + encoder block 数 `[2,2,4,4]→[2,2,2,2]`，真实权重（`resize_blockdrop_best178`） | **18,632,631** | **18.63** | **快 11.2%** | **快 24.9%** |

真实权重和结构性旁路探测的 cycle 数再次逐字节相同——和 depthwise 裁剪那次一样，印证了"timing 只取决于计算图结构、与权重数值无关"这个结论。三项架构改动叠加后，单帧耗时从最初的 24.81 ms 降到 18.63 ms（FPS 从 ~40.3 升到 ~53.7），画质已确认可接受，可以定案采用。

**结论：`encoder block 数 [2,2,4,4]→[2,2,2,2]` 耗时上明显受益（11.2%）、画质确认可接受，可以定案采用**。探测用的结构性旁路脚本和产物（`pmrid_block_drop_probe_surgery.py`、`fp16_resize_dw3x3_blockdrop_probe` 相关文件）在确认真实权重结果一致后已清理，不再保留。具体要砍到多深、`enc1`/`enc2`/decoder 侧是否也有同样的深度冗余，以及减通道数这条还没探测的方向，由网络研究侧结合 PSNR 预算和下一步优先级决定。

### 一个重要的方法论澄清：怎么系统性地找深度冗余，而不是靠猜（记录于 2026-12-11）

上面选 `enc3`/`enc4` 砍 block，**不是**靠某种深度冗余检测方法确定的，只是一个"哪里空间最大"的启发式：这两个 stage 的 block 数在 encoder 里最多（4 个，`enc1`/`enc2` 只有 2 个，已经最少），又跑在较低分辨率、试错代价小，所以挑它们做第一个实验。后续网络侧重新训练、确认 PSNR 可接受，证明的是"`[2,2,2,2]` 这一个具体配置能工作"，不能反过来证明 `enc3`/`enc4` 比 `enc1`/`enc2`/decoder 更冗余，更不是一个可以推广的方法——这一点需要明确记录下来，避免后续被误读成"light/ai_vp 侧判断过哪里冗余"。

**系统性的做法应该是网络侧的事，不该由 light/ai_vp 去猜**：在已经训练好的 checkpoint（`resize_dw3x3_best182`/`resize_blockdrop_best178`）上，对网络里**每一个** block 依次做 ablation（PyTorch/onnxruntime 里直接跳过该 block、残差链重接，和 `pmrid_block_drop_probe_surgery.py` 的 splice 逻辑同一类手术，但目的是测验证集 PSNR 掉多少，不是测 cycle），不需要重新训练就能拿到一张覆盖全网络的 block 重要性排名——PSNR 掉得少的才是真正冗余的候选，而不是"block 数最多的 stage"。

几点具体差异，留给网络侧参考：

- `enc1`/`enc2` 各只有 2 个 block，已经是最薄的 stage，ablation 可以照做（砍到只剩 1 个），但预期风险比 `enc3`/`enc4` 那次高——砍一个就是砍掉一半深度。
- decoder 没有"block 数"这个旋钮：查过 `resize_blockdrop_best178` 的 ONNX（`/dec1/decode_conv/...`），每个 `DecoderStage` 的 `decode_conv` 是固定的两个 depthwise+pointwise 子卷积，不是像 encoder 那样的可变长度 block 列表。decoder 侧要探测深度冗余，单位是"砍掉 `decode_conv` 的两个子卷积之一"，是和 encoder 不同形状的改动，需要单独写 splice 逻辑，不能直接套用现有脚本。

**流程上的结论**：网络研究侧先用"逐 block ablation + PSNR"跑出一份全网络重要性排名，把排名靠后的候选交过来；`light` 侧的角色和之前一致——只负责对网络侧选定的候选，用图手术方法快速给出真实 cycle 数，不负责判断"哪里该砍"。

### 逐 block 消融候选的 cycle 数探测（记录于 2026-12-14）

网络研究侧按上面这套流程，在 `resize_blockdrop_best178` 上对全网络所有可消融的残差单元（`enc{1..4}.{1..num_blocks-1}`、`dec{1..4}.decode_conv`、`out0`）逐一零训练旁路，在 `dataset/test`（8 样本）和 `dataset/benchmark`（39 样本）两个数据集上交叉验证排名（`PMRID_arch_mod.md` 第24节）。排名前两位、两数据集一致确认"近乎无损"或"代价很小"的候选交了过来：

- **Combo A**：旁路 `enc4.1`（`enc4` 剩的最后一个 block）+ `dec1.decode_conv`（整体跳过，不拆分内部两个子卷积）——两数据集上掉分都在噪声量级（≤0.0007 dB）。
- **Combo B**：Combo A 再加上 `enc3.1`——一个小而一致的真实代价（两数据集都在 -0.07~-0.12 dB），测出来看这部分代价能换多少额外 cycle 收益。

两者先在 `resize_blockdrop_best178` 的 ONNX 上做结构性旁路探测（纯节点删除+残差链重接，不碰权重），编译干净，Spike 自洽 cosine 正常，走 dig2 健康路径。

**256×256、单 PE `clean-timing` 实测（结构性旁路探测阶段）**：

| 架构 | cycles | ms | 相对 `resize_blockdrop_best178` | 相对最初基线 |
|---|---|---|---|---|
| `resize_blockdrop_best178`（当前已采用） | 18,632,631 | 18.63 | — | 快 24.9% |
| + Combo A（`enc4.1`+`dec1.decode_conv`，近乎无损） | 18,128,066 | 18.13 | 快 2.71% | 快 26.9% |
| + Combo B（Combo A + `enc3.1`，有小幅 PSNR 代价） | 17,458,987 | 17.46 | 快 6.30% | 快 29.6% |

Combo B 比 Combo A 多砍 `enc3.1` 一个 block，多拿到了 3.69%（`18,128,066→17,458,987`）的额外收益——比单独 Combo A 的 2.71% 还高，说明"多付一点 PSNR 代价"在这个候选上换汇率不差，这也是网络侧选 Combo B（而非更保守的 Combo A）投入真实训练的直接依据。

**真实训练结果（`resize_comboB_best186`，记录于 2026-12-15）**：PMRID 侧按 Combo B 的配置重新训练（`PMRID_arch_mod.md` 第25节），PSNR/SSIM 在两个数据集上均无明显掉点（`dataset/benchmark` 还略有提升），主观视觉检查确认"边缘伪色稍微重了一点点，但可接受"——这是目前几次架构改动里第一次伴随可感知代价的一次，不是无损改动。Spike cosine `0.999998033`，`minstret` 和结构性旁路探测时逐字节相同；`clean-timing` 实测 **17,458,987 cycles，和探测时完全一致**——再次印证"timing 只取决于计算图结构、与权重数值无关"。

**结论：Combo B（`encoder block 数 [2,2,2,2]→[2,2,1,1]` + `dec1.decode_conv` 去掉）耗时上明显受益（6.30%，叠加后相对最初基线共 29.6%），画质代价确认可接受，可以定案采用**。探测用的结构性旁路脚本和产物（`pmrid_ablation_combo_probe_surgery.py`、`fp16_resize_ablation_comboA_probe`/`comboB_probe` 相关文件）在确认真实权重结果一致后已清理，不再保留。

### 减通道数：实操方案与第一版探测（记录于 2026-12-15～2026-12-16）

block 数这条线（`[2,2,4,4]→[2,2,2,2]→[2,2,1,1]`）已经告一段落，接下来轮到优先级列表里排第二的"减通道数"。

**和之前三类改动的本质区别**：kernel_size 裁剪只动一个节点；block 数/Combo A/B 是纯节点删除+残差旁路（恒等映射，不碰权重）。改通道数不一样——改一个 conv 的 `Cout`，下游所有消费者的 `Cin` 都要跟着变，包括同 stage 内下一层、stage 边界的 proj/skip 分支、encoder→decoder 的跳连（比如 `dec1.proj_conv` 读 `enc3` 的输出），depthwise conv 的 `group` 属性也要跟着通道数走——需要遍历整个网络的通道流去同步裁剪，图手术脚本的复杂度明显高于前三次。

**方法上的决定**：第一轮不做逐通道重要性排序（那是精细化手段，等方向验证值得投入之后再上）——先用一个**统一的宽度倍率**（0.75×）探一版，回答"值不值得往这个方向投入"。权重处理是"dummy 截断"（直接取前 N 个通道，不代表真实画质，只用于编译+耗时探测），不是结构性旁路——通道数缩减没有"恒等映射"这个选项，形状真的变了。

**一个概念澄清**：通道数的缩放倍率和空间下采样倍率是两件完全独立的事。PMRID 的空间下采样（256→128→64→32→16）是 stride=2 卷积决定的，必须是 2 的幂次；但通道数不存在这种架构上的硬约束——MobileNet/EfficientNet 的 width multiplier 常见做法就是 0.75×/0.5× 这类非 2 的幂次倍率。

**范围确定**：对照 `PMRID_arch_mod.md`"当前（Combo B 之后）网络结构通道数一览"给出的真实通道表，发现 `enc1` 的 `mid`（`out_channels // 4` 派生值）现在正好卡在 16——只要对 `enc1` 做任何幅度的缩减，`mid` 就会跌破 16。最终范围：**不动** `conv0`、`enc1`（含其 `mid`）、`out0`/`out1`、`dec4` 的 proj_conv 和最终输出（被 `out0`/`out1` 的固定输入形状钉住）；**按 0.75× 缩** `enc2`/`enc3`/`enc4`/`encdec`/`dec1`/`dec2`/`dec3`（`dec4` 的 `decode_conv` 因为输入接的是已缩小的 `dec3` 输出，也跟着变，但这是继承，不是独立选择）。

**第一次踩坑：`Co` 必须是 16 的倍数，不是"≥16"就够**。图手术脚本（`scripts/pmrid_channel_scale_probe_surgery.py`）第一版编译、Spike 都正常，但 `clean-timing`（SystemC 精确计时模型）直接崩溃：

```
Fatal: ...VectorEngine: BEGIN_REQ while the hart's ID slot is occupied
```

定位到根因：`src/sol/codegen/ops/variant_select.cc` 里 depthwise 走健康的 RVM 路径（dig2/dig/ew）要求 `(Co & 15) == 0`，即 **`Co` 必须是 16 的倍数**，不是之前"候选架构改动的编译风险对照"那节记的"`Ci`/`Co` ≥16 即可"（这条约束需要订正）。0.75× 砍完大多数 stage 都干净落在 16 的倍数上，唯独原本是 32 通道的几处（`enc2` 的 mid、`dec2`/`dec3`/`dec4` 的宽度）缩成 24——不满足这条规则，codegen 正确地退到了一条很少被跑到的兜底 kernel（`lk_fused_dwconv_clip_fp16_cblk_rvv`），而这条 kernel 在 SystemC timing 模型里有一个之前从未暴露过的向量引擎调度 bug（`hart2` 的 `BEGIN_REQ` 冲突，Spike 功能级完全不受影响，因为它不建模这类微架构时序 hazard）。修正做法：把这几处原本是 32 通道的位置，从 24 就近下舍到 16（这几个点实际砍了 50%，不是 25%——上舍到 32 等于不砍，下舍到 16 才符合"缩减"的方向），而不是去碰那个 RVV 兜底 kernel 本身的 bug。

**256×256、单 PE `clean-timing` 实测（0.75× 通道数，dummy 截断权重）**：

| 架构 | cycles | ms | 相对上一步（`resize_comboB_best186`） | 相对最初基线 |
|---|---|---|---|---|
| `resize_comboB_best186`（当前已采用） | 17,458,987 | 17.46 | — | 快 29.6% |
| + 通道数 0.75×（本次探测） | **15,123,130** | **≈15.12** | **快 13.4%** | **快 39.0%** |

四项架构改动叠加后，单帧耗时从最初的 24.81 ms 降到约 15.12 ms（FPS 从 ~40.3 升到 ~66.1）——是目前验证过的所有候选里单项收益最大的一次。

**关于 `tcm_hi` 的一个订正**：这次 `[P]` 行显示 `tcm_hi=825344/966656`，第一次不是分子分母相等。`tcm_hi` 不是"TCM 命中率"——查 `src/sol/light_kernel/runtime/ctrl_runtime.c`/`lk_conv_fp16_nhwc.c` 源码确认：分母 `966656`（`LK_MAIN_TCM_POOL_BYTES`）是 main TCM pool 的固定总容量，分子 `g_lk_conv_pool_high_bytes` 是整个运行过程中 TCM pool 用量的峰值（high-water mark）——这行诊断存在的唯一目的是让 TCM 溢出（峰值超过容量）这件事可见，和耗时/cycle 数没有直接关系。之前每次架构改动都显示`966656/966656`，是那些架构在某一时刻把 pool 用到刚好满（没有溢出）；这次通道数变小、张量变小，峰值用量自然也变小（≈85.4%），是方向正确的预期结果，**不代表任何额外开销，不需要 light 编译器介入优化**——真正需要关注的场景是反过来，如果这个数字变大、接近或超过 `966656`，那才是 TCM 布局挤不下、需要调整 tile 切分策略的信号。

**结论（dummy 探测阶段）**：0.75× 通道数缩减方向上收益显著（13.4%，叠加后相对最初基线 39.0%），是目前数据支持力度最强的单项改动；但这是 dummy 截断权重，不代表画质，真实画质由网络研究侧训练后验证。顺带订正了一条编译风险约束（`Co` 需要是 16 的倍数，不只是 ≥16）和一个此前误读的指标（`tcm_hi` 是峰值占用量，不是命中率）。

**真实训练结果（记录于 2026-12-16，`PMRID_arch_mod.md` 第26节）**：PMRID 侧按 0.75× 的目标通道数真实训练后，两个数据集 PSNR/SSIM 都出现明显掉点（`dataset/benchmark` -0.67dB，`dataset/test` -0.34dB，比之前任何一次改动的代价都大一个数量级），主观视觉检查"较复杂纹理处彩噪和噪声残留明显可见，主观画质不可接受"——**未采用**。根因排查定位到：`enc2` 的 `mid`、`dec2`/`dec3` 的宽度这三处原本是 32 通道的层，因为 0.75×=24 不满足"`Co` 必须是 16 的倍数"，被机械下舍到 16，实际砍了 50% 而不是设计意图的 25%，恰好是网络里偏高分辨率、偏纹理重建的几层，和观察到的画质问题（纹理区域受损、平坦区域影响小）吻合。

这次失败说明的不是"这三层需要打补丁"，而是**统一倍率这个第一版方案本身就没有数据支撑**——0.75× 对其余层（`enc3`/`enc4`/`encdec`/`dec1` 等）是不是安全的，只是因为它们没有撞上 16 对齐这条线而没有暴露问题，不代表它们被验证过安全。继续在同一个盲猜倍率上打补丁解决不了这个问题，下一步需要给每一层单独建立有数据支撑的缩放目标，见下一节。

### 减通道数：从一刀切倍率到逐层敏感度分析（记录于 2026-12-16）

和 block 数那条路线走过的弯路是同一个模式：当初选 `enc3`/`enc4` 砍 block 也是"block 数最多"的启发式猜测，后来补上"逐 block 零训练消融"（`PMRID_arch_mod.md` 第24节）才拿到有数据支撑的结论（`enc4.1`/`dec1.decode_conv` 近乎无损，`enc1`/`enc2` 代价很大）。通道数这条路现在应该直接复用同一套方法论，不必再在"一刀切倍率"上反复打补丁。

**方法：逐层零训练通道敏感度分析（网络侧，在已训练好的 `resize_comboB_best186` checkpoint 上做，不需要重新训练）**：

1. 对每个候选缩放维度（`enc2`/`enc3`/`enc4` 各自的 `out`+`mid`、`encdec` 的 `out`、`dec1`/`dec2`/`dec3` 各自的宽度，共约 11 个维度），按输出通道的权重幅值（L1/L2 范数）排序——纯数值计算，不需要前向推理，瞬间完成。
2. 对每个维度分别测试"只保留 top-K 个通道、其余置零"在几个候选 K 值下（比如保留 87.5%/75%/62.5%/50%）验证集 PSNR/SSIM 掉多少——两个数据集（`dataset/benchmark` 39 样本、`dataset/test` 8 样本）都测，和第24节一样交叉验证排名稳定性。
3. 这一步是对现有 `ablate_blocks_pytorch.py` 的直接扩展（同一种"事后屏蔽+测 PSNR"手法，粒度从"整个 block"细化到"某个维度的 top-K 通道"），不是从零搭建新工具；候选维度数量和第24节 block 消融是同一量级，预期一天之内能出结果，总耗时大概率低于一次 200 epoch 的完整训练。
4. 产出：每个维度自己的"砍到多少开始疼"曲线，而不是假设所有层都该用同一个倍率。

**分工不变**：网络研究侧负责产出这份逐层敏感度数据、决定每层的目标通道数；`light` 侧的角色和 block 数那次一致——只负责对网络侧给出的具体目标通道数列表，用现成的图手术方法（`scripts/pmrid_channel_scale_probe_surgery.py`，按目标宽度调整 `CROPS` 表即可复用）快速给出真实 cycle 数，不参与"每层该砍多少"的判断。

### 减通道数：从逐层敏感度分析到真实训练（记录于 2026-12-17～2026-12-18）

网络研究侧按上一节的方法论完成了逐层零训练敏感度分析（`PMRID_arch_mod.md` 第28节），在 `resize_comboB_best186` 上对 7 个维度（`enc4_out`/`enc4_mid`/`encdec_out` 这 3 个维度因下面的意外发现被跳过，不是遗漏）、4 个保留比例、两个数据集做了完整扫描。结果：

- **真正安全**：`enc3_out`、`enc3_mid`——砍到 50% 代价都只有 -0.04~-0.06dB，和噪声量级相当。
- **轻度安全**：`dec1_out`——代价随比例温和线性增长，50% 时 -0.09dB。
- **不安全**：`enc2_out`、`enc2_mid`、`dec2_out`、`dec3_out`——`dec3_out` 是测过的所有候选里最敏感的一个，哪怕只砍 12.5% 就已经掉 0.45dB。

这组数据完整解释了上一轮"统一 0.75×"为什么会翻车：当时因为 16 对齐被意外多砍到 50% 的三处（`enc2_mid`/`dec2_out`/`dec3_out`），恰好就是这次测出来"不安全"的几个维度——不是运气不好撞上了对齐问题，是运气不好撞上的恰好是真正敏感的那几层。

**一个意外发现（`PMRID_arch_mod.md` 第27节）**：敏感度分析过程中，`enc4_out`/`enc4_mid`/`encdec_out` 这 3 个维度在所有保留比例下测出来都和 baseline 逐位精确相同——顺藤摸瓜定位到 `encdec` 自己的 `pointwise` 卷积输出（ReLU 之前）在真实输入下深度为负（典型 -2.5~-100），不管怎么扰动 `enc4`（实测扰动幅度最高 ±51.6）都跨不过 0 这条线，`encdec` 的输出因此**逐位精确为全零**，`enc4`→`encdec` 这整条支路对最终结果没有任何数值贡献。六代 checkpoint（从项目最原始的 `torch_pretrained.ckp` 起）、两个数据集、fp32/fp16/真实部署 ONNX 三层验证，结论都一致——不是训练训死的，是从上游最原始的权重就已经如此。这是一个理论上比"减通道数"更彻底、而且是**数学上精确无损**（不是近似）的优化空间：`enc4`+`encdec` 可以整条删除。但 `dec1.upsample.conv` 接收全零输入后会退化成一个纯逐通道常数（只有 bias 项起作用），真正删除时需要把这个常数吸收保留下来，不能把权重+bias 一起清空。按网络侧要求，这条支路**暂不处理**，只记录在案，留作后续候选。

基于逐层敏感度数据，网络侧敲定"方案1"：只缩 `enc3_out`/`enc3_mid`/`dec1_out` 到 50%，`enc2`/`enc4`/`encdec`/`dec2`/`dec3` 全部保持原宽度不动——这次没有先让 light 侧做 dummy 探测，直接真实训练（热启动自 `resize_comboB_best186`，复用第一版"统一 0.75×"实验的 `channel_scale` 基础设施，加了一个 `overrides` 参数支持逐维度指定倍率）。

**真实训练结果**：PSNR 代价 -0.30dB（`dataset/benchmark`，比统一 0.75× 的 -0.67dB 小了一半左右），`dataset/test` 上基本持平；主观视觉检查"边缘彩噪仍会加重一点，但在可接受范围"。值得记录的一点：这个代价比敏感度分析单独预测的量级（三个维度各自只有 -0.04~-0.09dB）要大——三个维度同时裁剪、叠加真实训练后权重变化的代价有叠加效应，零训练敏感度数据是排名/方向性参考，不是真实代价的精确预测，这一点和 block 消融的性质一致。

**256×256、单 PE `clean-timing` 实测（真实训练权重 `channelscale_partial_best152`）**：

| 架构 | cycles | ms | 相对 `resize_comboB_best186` | 相对最初基线 |
|---|---|---|---|---|
| `resize_comboB_best186`（Combo B，已采用） | 17,458,987 | 17.46 | — | 快 29.6% |
| + 通道数方案1（`enc3_out`/`enc3_mid`/`dec1_out` 砍到 50%，真实权重） | **16,601,775** | **≈16.60** | **快 4.91%** | **快 33.1%** |

Spike cosine `0.999998033`，`tcm_hi=825344/966656`（未溢出）。这次没有先跑 dummy 探测，`clean-timing` 是这个架构第一次、也是唯一一次实测——4.91% 比"统一 0.75×"dummy 探测测出的 13.4% 小了不少，符合预期（这次只缩了 10 个维度里的 3 个），但这是真实训练权重、真实画质的干净结果，不是 dummy 截断，可以直接采信。

**结论：通道数方案1（`enc3_out`/`enc3_mid`/`dec1_out` 砍到 50%，其余维度不动）耗时上有收益（4.91%，叠加后相对最初基线共 33.1%），画质代价小、用户确认可接受，可以定案采用**。`enc4`+`encdec` 死分支这条数学上精确无损的候选暂未处理，是后续如果还想继续在这条线上挖的话，理论上性价比最高的一项。
