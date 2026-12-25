# 实现思路详解

本文展开 [README](../README.md) 里的引擎部分。所有描述都能在本仓库源码中逐条对上；
凡是源码里读不出来的结论，都标了「**待确认**」。

---

## 1. 为什么要有自研引擎

PP-OCRv4 的 rec 模型是整条链路里最重的一段：它要处理整页所有文本行的裁片，
每行是一张 48×W 的图，W 归一到固定桶后拼批前向。

在纯 CPU 上，这一段的耗时占全链路的大头，而现成方案各有各的问题：

- ONNX Runtime 的 CPU EP 虽然通用，但它每个算子的调度、内存分配、形状推导都在每次 `Run` 里发生；
  批形状虽然固定，仍然有固定的 per-call 开销，而且它不肯为了省内存牺牲吞吐。
- OpenVINO 好一些，但它的编译模型是按宽度分桶的，每桶一份 compiled model，
  内存占用和编译时间都是乘法关系；而且它是又一个需要分发的大二进制。

selfinfer 的思路是：**把图离线拆成「权重 + 拓扑」，运行时用自己的内核逐算子解释执行**，
把 per-call 开销、内存分配这些通用运行时的东西全部去掉。代价是只支持用到的算子，
并且模型必须经过离线导出。

## 2. 数据流

```
ONNX 模型 ──export-weights──> rec_ppocrv4.wbin   （权重，MWBIN002）
                         └──> rec_ppocrv4.wgraph （拓扑，MWGRAPH1）

运行时：
  .wgraph ──> 节点列表（op / 输入 / 输出 / 属性）
  .wbin   ──> 张量表（名字 / dtype / dims / 原始字节）
  两者合起来 ──> 解释器按节点顺序执行
```

格式细节见 [`weights-format.md`](weights-format.md)。

## 3. 权重量化与打包

### int8 路径（`quantMode = 0`）

权重是 **per-output-channel 对称量化**：每个输出通道一个 `scale`，零点固定为 0。

打包布局（`kernel.h` 的 `PackedWeightI8`）：

```
panel(Np/16) × kg(Kp/4) × 2(half) × 8(lane) × 4(byte of k)
```

其中 `Np` 是 16 对齐后的输出列数、`Kp` 是 4 对齐后的归约维。
一次 VNNI 指令处理 16 列 × 4 个 k 字节，权重按面板预排布，
运行时不需要任何转置或重排。

另外保存一组 `corr`（`Np/8` 组，每组 8 个 int32）用于量化误差的逐通道补偿，
以及按 `(panel, half, lane)` 排列的 `wScale`，与 `corr` 同序。

### FP32 路径（`quantMode = 1`）

权重按 `(N/16) panels × K × 16` 预排布（`PackedWeightF32`），
GEMM 时一次吃 16 列。

## 4. 隐式 GEMM

`Conv`（`group = 1`）不直接做卷积，而是：

1. 每个输出像素展开成一个 **token**；
2. 每个 token 按 `(ky, kx, c)` 的顺序展开成 `Kcol` 长的行，写进 `im2col` 缓冲；
3. 整个卷积变成一次 `M×Kcol × N` 的 GEMM，`M` 就是 token 数；
4. GEMM 直接复用上面打包好的权重面板。

这样卷积和矩阵乘共用一套内核，量化、打包、线程调度全部只写一遍。

代价是要多写一遍 `im2col` 缓冲（`M×Kcol` 个 float）。

深度卷积（`group > 1`）的 `group` 维没有可展开的乘性结构，走另一条路径：
按通道寄存器累加，不经过 im2col 缓冲（可用 `SI_NO_DW_REG` 关掉做对拍）。

## 5. AVX2 转置

`NCHW ↔ NHWC` 的转换是卷积内核的固定开销。`kernel.cpp` 里的
`nchw_to_nhwc` / `nhwc_to_nchw` 用 AVX2 的 8×8 分块做，
每块一次 8×8 的转置指令组合，在内核线程内完成，不额外起线程。

## 6. 融合与写回

引擎在构图阶段（`si_create` 里）会扫一遍节点表，识别可以合并的模式。

### 6.1 Conv → HardSwish epilogue 下沉

HardSwish 的计算链是纯逐元素的：

```
a = x * s;  b = a + t;  c = b + three;  d = clip(c, lo, hi);
e = b * d;  f = e / six;  g = f * m;    h = g + b2
```

这些全是标量常数运算，**不引入 FMA，除法保持除法**——目的是让结果与逐算子执行逐位一致。
融合后这条链直接在 Conv 写回寄存器时做掉，省掉一次整张量的读-改-写。

### 6.2 分类头 MatMul → Add → Softmax 融合

rec 的输出头是一个 `[N, T, 6625]` 的分类（6625 = blank + 6623 个字符 + 空格）。

朴素做法要物化 `(N*T, 6625)` 的 logits，再物化一份同样大的 softmax 概率。
融合后：

- logits 与 Add 的输出**都不落盘**；
- Softmax 在 L1 驻留的 4×16 小块上做在线求和；
- 直接写出 `outputMode = 2` 的紧凑格式：每个时间步两个 float，`(prob, classIdx)`，
  其中 `classIdx` 是**首次** argmax（与 Go 侧 `DecodeCompactLine` 的规则一致）。

`outputMode = 0` 则输出完整 softmax 概率（`N*T*C` 个 float），用于与 ORT 做逐位对拍。

### 6.3 SE 通道门控输入融合

SE（Squeeze-and-Excitation）分支产生一个逐通道的 gate。融合的做法是：
在激活量化之前，把 gate 逐元素乘到输入 A 的对应行上。

这样与「先生成 Y = A×gate，再把 Y 量化」的结果**逐位一致**
（前提是乘法和量化的顺序不变），但省掉了中间张量 Y。

三个融合都可以用 `SI_NO_FUSION` / `SI_NO_SM_FUSION` / `SI_NO_SE_FUSION` 单独关掉，
这是做数值对拍时的主要手段。

## 7. 线程池与亲和性

### 7.1 C++ 侧

`ThreadPool` 是常驻线程池：创建时传入 CPU 列表，每个工作线程启动后立刻
`SetThreadAffinityMask` 把自己钉到对应的逻辑核上；`set_affinity` 可以在运行期改绑。

`si_set_affinity` 暴露给 Go 层。

### 7.2 CPU 拓扑探测

`detect_topology` 用 `GetLogicalProcessorInformationEx(RelationProcessorCore, ...)` 拿到每个物理核，
按 `EfficiencyClass` 区分 P-Core（性能核）与 E-Core（能效核），返回：

- `PCoreMain`：每个 P-Core 的主逻辑 CPU；
- `PCoreSMT`：所有 P-Core 的逻辑 CPU（含超线程）；
- `ECoreLogical`：所有 E-Core 的逻辑 CPU。

Go 层通过 `selfinfer.DetectTopology()` 拿到同一份信息。

### 7.3 多实例池

`internal/ocr/selfrec.Pool` 的关键约束：**一个引擎实例内部用互斥锁串行化调用**
（`Engine.Run` 上有一把 `sync.Mutex`）。

所以：

- 批级并行**只能**靠多实例实现；
- 多实例共享同一份权重（引擎内部全局缓存），**不重复占用权重内存**；
- 每实例独有的是激活缓冲和线程池。

实例与核的绑定：

- 默认：`splitCPU` 把 P-Core 列表连续切成若干块，第 i 块给第 i 个实例。
  连续切分是为了让同一物理核的两个超线程尽量留在同一个实例里，减少跨实例抢占。
- 显式：`MYAGENT_SELFREC_CPUSETS="0,2,4,6;8,10,12,14"`，分号分组、逗号分隔，
  每组给一个实例，组数即实例数（可以故意重叠来测争用）。

## 8. Go 侧批调度

### 8.1 固定宽度桶

`recBuckets = {128, 192, 256, 320, 480, 640}`。每行的自然宽度 `natW` 被吸附到不小于它的最小桶。
同桶的行按 `maxBatchSize` 打包。

好处是每次推理的输入形状完全固定（`[N, 3, 48, W]`），既不浪费 padding，也不用动态 shape。

### 8.2 token 预算

rec 的中间张量（`[N, 64, 24, W/2]` fp32）体积与 `N×W` 成正比。

`RecBytesPerToken = 3072` 字节/token，是这么来的：

```
60 × 64 × 24 × 320 × 4 B = 112.5 MiB
60 × 640 = 38400 token
112.5 MiB ÷ 38400 token = 3072 B/token
```

`PlanBatchesWithBudget(natWidths, buckets, maxBatchSize, tokenBudget)` 对每个桶 W 算
行数上限 `max(1, tokenBudget / W)`，再与 `maxBatchSize` 取小；
`W > tokenBudget` 时退化成每批 1 行。

`tokenBudget = 0`（不设置）时输出与加预算之前**逐字段完全一致**，调度行为不变。

### 8.3 LPT 批顺序

`MYAGENT_REC_ORDER` 支持三种排序：

| 值 | 规则 |
|---|---|
| `lpt` | 按 `N×W` 降序，同值再按桶宽降序 |
| `lpt_asc` | 按 `N×W` 升序，同值再按桶宽升序 |
| `wdesc` | 按桶宽降序，同值再按行数降序 |
| 不设置 | 保持原有的桶宽升序 |

**排序不影响结果**：批内的行在推理完成后按**原始裁片下标**回填到结果数组，
所以换顺序只是改变「多 worker 并行时的下发次序」。

LPT（Longest Processing Time first）的作用是让最重的批最先占住 worker，
避免最后剩一个最重的批拖尾。

## 9. 与 ORT / OpenVINO 的接口统一

三种 rec 后端都实现同一个 Go 接口：

```
// pipeline.CompactRecRunner
RunCompact(input []float32, n, w int) ([]float32, int, error)
```

返回紧凑输出 `[]float32`（每时间步 2 个 float：`prob`、`classIdx`）和时间步数 `tSteps`。

统一输出格式的好处是：Go 侧的 CTC 解码只有一份实现，
换后端时不需要改流水线任何一行。

OpenVINO 后端另外实现了 `PoolCompactRecRunner`（多出 `Parallelism()`），
因为它的每个 compiled model 可以开多个推理槽，**单槽内并发不安全**
（官方 DML 也要求不同会话才能并发 `Run`）。

## 10. 已知边界

- 引擎只支持 PP-OCRv4 用到的算子集合，不是通用 ONNX 运行时。
- 本快照中 selfinfer **只接在 rec 前向**；det 走 ONNX Runtime。
  （把 det 也切到自研引擎的实验在别的工作树里做过，不包含在本仓库快照中。）
- int8 量化会改变识别结果（FP32 与 ORT 逐行一致，int8 不一致），
  所以 int8 只能用在允许一定误差的场景。
- 引擎在 16 线程时的扩展性会崩，**根因尚未定位**
  （自旋预算、Go 运行时、调用方钉核三个假设都已被实测排除）。
