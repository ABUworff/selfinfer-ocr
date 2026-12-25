# selfinfer-ocr

自研 OCR 推理引擎 **selfinfer** 的源码，以及配套的纯 Go OCR 流水线与 EPUB 排版器。

引擎只做一件事：**把 ONNX 图里的一部分算子用自己的内核执行**。图用官方 ONNX 工具离线导出，
再用本仓库的 `export-weights` 转成 `.wbin` / `.wgraph`，模型不需要重新训练。

可执行文件通过 Releases 分发。

> English version: [README.en.md](README.en.md)

---

## 目录

- [整体流水线](#整体流水线)
- [det / rec 的职责划分](#det--rec-的职责划分)
- [rec 后端切换](#rec-后端切换)
- [selfinfer 引擎](#selfinfer-引擎)
- [权重与拓扑](#权重与拓扑)
- [隐式 GEMM](#隐式-gemm)
- [算子融合与写回](#算子融合与写回)
- [线程池、拓扑探测与多实例池](#线程池拓扑探测与多实例池)
- [批调度：固定桶、token 预算、LPT](#批调度固定桶token-预算lpt)
- [统一的后端接口](#统一的后端接口)
- [EPUB 排版](#epub-排版)
- [构建](#构建)
- [运行](#运行)
- [配置项](#配置项)
- [实测数据](#实测数据)
- [仓库结构](#仓库结构)
- [第三方组件](#第三方组件)

---

## 整体流水线

```mermaid
flowchart TD
  PDF["PDF 文件"] --> PDFIUM["pdfbridge · PDFium<br/>页面位图 + 原生文字层"]
  PDFIUM --> ROUTE{"页面路由"}
  ROUTE -->|"有原生文字层"| NATIVE["原生文字行<br/>直接进排版"]
  ROUTE -->|"扫描页"| DET["det 前向<br/>ONNX Runtime · PP-OCRv4 det"]
  DET --> DB["DB 后处理 · 纯 Go<br/>internal/ocr/imgproc"]
  DB --> BOX["行框四边形"]
  BOX --> CROP["按行裁切 + 透视矫正<br/>宽度归一到固定桶"]
  CROP --> REC["rec 前向<br/>ORT / OpenVINO / selfinfer"]
  REC --> CTC["CTC 贪心解码 + 字符框映射<br/>internal/ocr/ctc"]
  CTC --> ORDER["阅读顺序 · 切栏<br/>internal/ocr/layout"]
  NATIVE --> ORDER
  ORDER --> PARA["段落重建 + 章节切分<br/>internal/typeset"]
  PARA --> EPUB["EPUB3 写出 + 结构校验<br/>internal/epub"]
```

PDF 渲染、原生文字层抽取、检测框后处理、CTC 解码、阅读顺序、段落重建与 EPUB 生成全部是 Go；
运行时不启动 Python，不调用 RapidOCR / OpenCV。

## det / rec 的职责划分

| | 职责 | 实现 |
|---|---|---|
| **det** | 检测文本行框 | ONNX Runtime 执行 PP-OCRv4 det；DB 可微二值化后处理用 Go 重写（`internal/ocr/imgproc/db.go`） |
| **cls** | 0°/180° 方向分类 | 可选（`MYAGENT_OCR_CLS=1`），ONNX Runtime |
| **rec** | 行内文字识别 | 三种可切换后端：ONNX Runtime / OpenVINO / **selfinfer** |
| **后处理** | CTC 解码、字符框映射、阅读顺序、切栏 | 全部纯 Go（`internal/ocr/ctc`、`geom`、`layout`） |

det 和 rec 走不同后端是这套设计的关键：det 的图小、形状随页面变，交给成熟的 ORT 更省事；
rec 是纯 CPU 上最耗时的一段，也是最容易按固定形状批处理的一段，因此它是自研引擎的主战场。

## rec 后端切换

```mermaid
flowchart LR
  ENV["MYAGENT_REC_ENGINE"] --> SEL{"取值"}
  SEL -->|"未设置"| ORT["ONNX Runtime CPU<br/>internal/ortbridge"]
  SEL -->|"ov"| OV["OpenVINO<br/>internal/ovbridge"]
  SEL -->|"self"| SI["selfinfer<br/>internal/selfinfer + selfrec"]
  ORT --> IFACE["CompactRecRunner<br/>RunCompact"]
  OV --> IFACE
  SI --> IFACE
  IFACE --> DEC["CTC 解码<br/>唯一一份实现"]
```

三者共用同一套 Go 侧的裁切、批调度与 CTC 解码，换后端不改变流水线结构。

## selfinfer 引擎

引擎源码在 `internal/selfinfer/`（C++ 内核 + Go 绑定），约 211 KB：

| 文件 | 作用 |
|---|---|
| `engine.cpp` / `engine.h` | 图解释器：加载 `.wbin` / `.wgraph`，逐算子执行，融合与写回优化 |
| `kernel.cpp` / `kernel.h` | 计算内核：AVX-VNNI int8 GEMM、AVX2 FP32 GEMM、量化打包、NCHW↔NHWC 转置、线程池 |
| `floatbuf.h` | 带引用计数的 float 缓冲区 |
| `selfinfer.go` / `stub.go` | Go 绑定与无 cgo 时的桩实现 |

支持的算子：`Conv`、`BatchNormalization`、`MatMul`、`Add`/`Sub`/`Mul`/`Div`、
`Relu`/`Sqrt`/`Sigmoid`/`HardSigmoid`、`Slice`、`Concat`、`Reshape`、`Transpose`、`Softmax`、`Clip`。

### 数值模式

| `MYAGENT_SELFREC_QUANT` | 路径 | 说明 |
|---|---|---|
| `0`（默认） | **W8A8 int8 + AVX-VNNI** | 权重按 per-output-channel 对称量化并预打包；激活在进入 GEMM 前逐行动态量化 |
| `1` | **FP32 + AVX2** | 与 ONNX Runtime CPU 的输出可逐行对齐 |

### 权重打包布局

int8（`kernel.h` 的 `PackedWeightI8`）：

```
panel(Np/16) × kg(Kp/4) × 2(half) × 8(lane) × 4(byte of k)
```

`Np` 是 16 对齐后的输出列数，`Kp` 是 4 对齐后的归约维。一次 VNNI 指令处理 16 列 × 4 个 k 字节，
权重按面板预排布，运行时不需要任何转置或重排。另存一组 `corr`（`Np/8` 组，每组 8 个 int32）
做逐通道量化误差补偿，以及与 `corr` 同序的 `wScale`。

FP32（`PackedWeightF32`）：权重按 `(N/16) panels × K × 16` 预排布，GEMM 一次吃 16 列。

## 权重与拓扑

```mermaid
flowchart TD
  ONNX["PP-OCRv4 rec .onnx"] --> EXP["export-weights<br/>internal/infer"]
  EXP --> WBIN[".wbin 权重<br/>MWBIN002"]
  EXP --> WGRAPH[".wgraph 拓扑<br/>MWGRAPH1"]
  WBIN --> LOAD["si_create<br/>张量表 + 节点表"]
  WGRAPH --> LOAD
  LOAD --> FUSE["构图期融合识别"]
  FUSE --> EXEC["按节点顺序解释执行"]
  EXEC --> CONV["Conv group=1<br/>im2col + GEMM"]
  EXEC --> DW["Conv group&gt;1<br/>按通道寄存器累加"]
  EXEC --> TR["NCHW↔NHWC<br/>AVX2 8×8 转置"]
  CONV --> OUT["紧凑输出<br/>每时间步 (prob, classIdx)"]
  DW --> OUT
  TR --> OUT
```

格式细节见 [`docs/weights-format.md`](docs/weights-format.md)。

## 隐式 GEMM

`Conv`（`group = 1`）不直接做卷积：

1. 每个输出像素展开成一个 **token**；
2. 每个 token 按 `(ky, kx, c)` 顺序展开成 `Kcol` 长的行，写进 `im2col` 缓冲；
3. 整个卷积退化为一次 `M×Kcol × N` 的 GEMM，`M` 即 token 数；
4. GEMM 直接复用打包好的权重面板。

卷积和矩阵乘共用一套内核，量化、打包、线程调度只写一遍；代价是多一份 `M×Kcol` 的 im2col 缓冲。

深度卷积（`group > 1`）没有可展开的乘性结构，走独立路径：按通道寄存器累加，不经过 im2col 缓冲
（可用 `SI_NO_DW_REG` 关掉做对拍）。

`NCHW ↔ NHWC` 的转置用 AVX2 8×8 分块实现（`kernel.cpp` 的 `nchw_to_nhwc` / `nhwc_to_nchw`），
在内核线程内完成，不额外起线程。

## 算子融合与写回

引擎在 `si_create` 里扫一遍节点表，识别可合并的模式。三处融合都可以用环境变量单独关掉，便于对拍。

**Conv → HardSwish epilogue 下沉**：HardSwish 的逐元素链（乘、加、截断、除、乘、加）直接写进 Conv 的
寄存器写回阶段，省掉一次整张量往返。融合严格保持标量常数运算顺序，不引入 FMA，除法保持除法，
因此与逐算子执行逐位一致。

**分类头 MatMul → Add → Softmax 融合**：rec 输出头是 `[N, T, 6625]` 的分类
（6625 = blank + 6623 字符 + 空格）。朴素做法要物化 `(N*T, 6625)` 的 logits 与同样大的 softmax 概率；
融合后 logits 与 Add 的输出都不落盘，softmax 在 L1 驻留的 4×16 小块上做在线求和，
直接写出紧凑格式：每个时间步两个 float `(prob, classIdx)`，`classIdx` 是**首次** argmax。
`outputMode = 0` 则输出完整 softmax 概率，用于与 ORT 逐位对拍。

**SE 通道门控输入融合**：SE 分支的通道门控在激活量化之前逐元素乘到输入上，
与「先生成 `Y = A×gate` 再量化 `Y`」逐位一致，但省掉中间张量。

对应开关：`SI_NO_FUSION` / `SI_NO_SM_FUSION` / `SI_NO_SE_FUSION`；另有 `SI_NO_INPLACE`、`SI_NO_DW_REG`。

## 线程池、拓扑探测与多实例池

```mermaid
flowchart TD
  TOPO["detect_topology<br/>GetLogicalProcessorInformationEx"] --> PC["PCoreMain<br/>每个 P-Core 的主逻辑核"]
  TOPO --> SMT["PCoreSMT<br/>P-Core 全部逻辑核"]
  TOPO --> EC["ECoreLogical<br/>E-Core 逻辑核"]
  PC --> SPLIT["splitCPU 连续切分"]
  SPLIT --> INST["每块一个引擎实例"]
  CPUSETS["MYAGENT_SELFREC_CPUSETS<br/>显式分组"] --> INST
  INST --> SHARE["共享权重<br/>引擎全局缓存"]
  INST --> OWN["每实例独有<br/>激活缓冲 + 线程池"]
```

- C++ 侧 `ThreadPool` 是常驻线程池：创建时传入 CPU 列表，每个工作线程启动后立刻
  `SetThreadAffinityMask` 钉到对应逻辑核；`si_set_affinity` 可在运行期改绑。
- `internal/ocr/selfrec.Pool` 的关键约束：**单个引擎实例内部用互斥锁串行化调用**
  （`Engine.Run` 上有一把 `sync.Mutex`），所以批级并行只能靠多实例实现。
  多实例共享同一份权重，只有激活缓冲和线程池是每实例一份。
- 默认按 P-Core 连续切分，让同一物理核的两个超线程尽量落在同一实例里；显式指定时
  `MYAGENT_SELFREC_CPUSETS="0,2,4,6;8,10,12,14"` 用分号分组、逗号分隔，每组给一个实例。

## 批调度：固定桶、token 预算、LPT

```mermaid
flowchart TD
  LINES["裁片行"] --> BUCKET["宽度吸附到固定桶<br/>128 / 192 / 256 / 320 / 480 / 640"]
  BUCKET --> BUDGET["token 预算切批<br/>N×W 上限"]
  BUDGET --> ORDER["批顺序<br/>lpt / lpt_asc / wdesc / 默认"]
  ORDER --> POOL["多实例池并行"]
  POOL --> FILL["按原始裁片下标回填"]
```

**固定宽度桶**：每行的自然宽度吸附到不小于它的最小桶，同桶的行拼成一个 batch。
输入形状完全固定（`[N, 3, 48, W]`），既不浪费 padding，也没有动态 shape 的重新规划开销。

**token 预算**：rec 的中间张量体积与 `N×W` 成正比，单批太大会撑爆内存。
`PlanBatchesWithBudget` 给每个桶加行数上限 `max(1, tokenBudget / W)`，再与 `maxBatchSize` 取小；
`W > tokenBudget` 时退化成每批 1 行。

| 变量 | 含义 |
|---|---|
| `MYAGENT_REC_TOKEN_BUDGET` | 单批 token（`N×W`）上限 |
| `MYAGENT_REC_TOKEN_BUDGET_MIB` | 单批中间张量体积上限（MiB），按 `RecBytesPerToken = 3072` 字节/token 换算 |

两者都不设置时不限预算，调度行为与加预算之前逐字段一致。

**LPT 批顺序**（`MYAGENT_REC_ORDER`）：

| 值 | 规则 |
|---|---|
| `lpt` | 按 `N×W` 降序，同值再按桶宽降序 |
| `lpt_asc` | 按 `N×W` 升序，同值再按桶宽升序 |
| `wdesc` | 按桶宽降序，同值再按行数降序 |
| 不设置 | 桶宽升序 |

批内行在写回时按**原始裁片下标**回填，所以调整批顺序不会改变逐行识别结果，
只影响多 worker 并行时的整体完工时间。LPT 让最重的批最先占住 worker，避免最后剩一个最重的批拖尾。

## 统一的后端接口

三种 rec 后端都实现同一个 Go 接口：

```go
// pipeline.CompactRecRunner
RunCompact(input []float32, n, w int) ([]float32, int, error)
```

返回紧凑输出（每时间步 2 个 float：`prob`、`classIdx`）和时间步数。输出格式统一，
所以 Go 侧的 CTC 解码只有一份实现，换后端不需要改流水线任何一行。

OpenVINO 后端另外实现 `PoolCompactRecRunner`（多出 `Parallelism()`），
因为它的每个 compiled model 可以开多个推理槽，单槽内并发不安全。

## EPUB 排版

排版阶段（`internal/typeset` + `internal/epub`）是纯 Go、零 cgo、不加载任何模型、不用 LLM 的确定性过程，
只吃 Stage A 产出的结构化中间 JSON。

```mermaid
flowchart TD
  STAGEA["Stage A 中间 JSON"] --> S1["1 重建阅读顺序<br/>重新切栏排序"]
  S1 --> S2["2 剥离跨页重复行<br/>页眉 / 页脚 / 水印 / 页码"]
  S2 --> S3["3 跳过原书目录页<br/>记录被跳过的页号"]
  S3 --> S4["4 定位正文起点与字号基线<br/>标题分级 h1/h2/h3 + sec-XXXX 锚点"]
  S4 --> S5["5 重建段落并切成章节"]
  S5 --> WRITE["写 EPUB3<br/>nav 目录 + CSS"]
  WRITE --> VALID["epub.Validate 结构校验"]
```

- **阅读顺序**：按页重跑切栏排序，避免 OCR 行在多栏页面上交错。
- **重复行剥离**：统计每行「文本 + 纵向分带」的重复次数，阈值取「页数/3」与「页数/2」。
- **目录页**：整页丢弃并记录页号，便于事后核对有没有误伤正文。
- **正文起点与标题分级**：找到第一个真正的编号章节（第 X 章 / Chapter N），此前的封面/版权/前言不生成标题与目录项；
  再据此估计正文字号与左边距，用字号、位置、行距判定层级。
- **段落与章节**：段落边界由行距、缩进、字号跳变、换栏、上一行是否句末、下一行是否列表开头共同判定；
  章节按「遇到 h1 且当前章已有正文」或「累计字符 > 6000 / 块数 ≥ 45」切分。

CSS 有三套预设：`default` / `compact` / `large`（`--style` 选择）。

## 构建

需要 **Go ≥ 1.27** 和一套 **MinGW-w64（gcc + g++）**。引擎的 Go 绑定带 `#cgo LDFLAGS: -static -lstdc++`，
所以必须有可用的 `libstdc++` 静态库。

```bat
set CC=%MINGW64%\bin\gcc.exe
set CXX=%MINGW64%\bin\g++.exe
set PATH=%MINGW64%\bin;%PATH%

set CGO_ENABLED=1
set GOFLAGS=-mod=mod

:: 带自研 OCR 的构建（-tags ocr + cgo）
go build -trimpath -ldflags "-s -w" -tags ocr -o parser.exe ./cmd/parser

:: 不带 OCR 的纯 Go 构建
set CGO_ENABLED=0
go build -trimpath -o parser.exe ./cmd/parser
```

`-ldflags "-s -w"` 去掉符号表与 DWARF 调试信息。细节见 [`docs/build.md`](docs/build.md)。

## 运行

### 需要的外部组件

仓库里不含下列二进制与模型权重，按各自许可证自行获取：

| 组件 | 用途 | 许可证 |
|---|---|---|
| @microsoft/onnxruntime | det / cls / 默认 rec 后端（`onnxruntime.dll`） | MIT |
| @microsoft/DirectML | 可选 GPU 后端 | MIT |
| @openvinotoolkit/openvino | 可选 rec 后端（`openvino_c.dll`） | Apache-2.0 |
| @chromium/pdfium | PDF 渲染与原生文字层（`pdfium.dll`） | BSD-3-Clause |
| @PaddlePaddle/PaddleOCR | PP-OCRv4 det / cls / rec 模型 | Apache-2.0 |

需要的模型文件：`ch_PP-OCRv4_det_infer.onnx`、`ch_ppocr_mobile_v2.0_cls_infer.onnx`、`ch_PP-OCRv4_rec_infer.onnx`。

用自研引擎跑 rec 时还需要 `.wbin` / `.wgraph`：

```
parser.exe export-weights --model ch_PP-OCRv4_rec_infer.onnx --output rec_ppocrv4.wbin
```

三个 cgo 桥都是运行时 `LoadLibrary` 动态加载，编译期不链接 `.lib` / `.a`。

### 常用命令

```
:: 健康检查
parser.exe health

:: 单页 OCR（stdio JSON Lines 协议）
echo {"id":"1","op":"ocr-page","payload":{"pdfPath":"book.pdf","page":1}} | parser.exe ocr-worker

:: 抽页出中间 JSON
parser.exe ocr-json --input book.pdf --output ocr.json --pages 1-20 --dpi 120

:: 直接出 EPUB（Stage A 抽页 + Stage B 排版，带中间 JSON 缓存）
parser.exe pdf-to-epub --input book.pdf --output book.epub --pages 1-20 --title "书名"

:: 只排版（吃已生成的中间 JSON，纯 Go）
parser.exe typeset-epub --ocr-json ocr.json --output book.epub

:: 看 ONNX 图拓扑 / 权重清单
parser.exe inspect-onnx --model ch_PP-OCRv4_rec_infer.onnx --shape-w 320

:: 引擎自测（GEMM 吞吐 / rec 整模型耗时 / 与 ORT 的精度对拍）
parser.exe self-bench --mode rec --input book.pdf --pages 214
```

## 配置项

全部通过环境变量配置，源码里没有任何写死的绝对路径。

### 路径类

| 变量 | 作用 | 默认值 |
|---|---|---|
| `MYAGENT_RUNTIME_DIR` | 运行时目录（`onnxruntime.dll` / `pdfium.dll`） | `runtime`（相对当前工作目录） |
| `MYAGENT_MODELS_DIR` | ONNX 模型目录 | `runtime`（相对当前工作目录） |
| `MYAGENT_SELFREC_WBIN` | 自研引擎 rec 权重 `.wbin` | `<models-dir>/rec_ppocrv4.wbin` |
| `MYAGENT_SELFREC_WGRAPH` | 自研引擎图拓扑 `.wgraph` | `<models-dir>/rec_ppocrv4.wgraph` |
| `MYAGENT_OV_DLL` | `openvino_c.dll` 路径 | `<runtime-dir>/openvino_c.dll` |
| `MYAGENT_OV_MODEL` | OpenVINO 编译用的 ONNX 模型 | `<models-dir>/ch_PP-OCRv4_rec_infer.onnx` |
| `MYAGENT_DML_DLL` | DirectML 版 `onnxruntime.dll` | `<runtime-dir>/dml/onnxruntime/capi/onnxruntime.dll` |
| `MYAGENT_EXPORT_DIR` | EPUB 导出目录 | `exports`（相对当前工作目录） |
| `MYAGENT_CACHE_DIR` | OCR 中间 JSON 缓存目录 | `cache`（相对当前工作目录） |
| `MYAGENT_WRITE_ROOTS` | 允许写入的额外根目录（`os.PathListSeparator` 分隔） | 空 |
| `MYAGENT_READONLY_DIRS` | 禁止写入的目录（`os.PathListSeparator` 分隔） | 空 |

### 引擎与调度类

| 变量 | 作用 | 默认值 |
|---|---|---|
| `MYAGENT_REC_ENGINE` | rec 后端：`self` / `ov`；不设置用 ONNX Runtime | ORT |
| `MYAGENT_REC_ORDER` | 批顺序：`lpt` / `lpt_asc` / `wdesc` | 桶宽升序 |
| `MYAGENT_REC_TOKEN_BUDGET` | 单批 token（`N×W`）上限 | 不限 |
| `MYAGENT_REC_TOKEN_BUDGET_MIB` | 单批中间张量体积上限（MiB） | 不限 |
| `MYAGENT_SELFREC_PARALLEL` | 自研引擎实例数（批级并行靠多实例） | 1 |
| `MYAGENT_SELFREC_CPUSETS` | 每实例显式逻辑核列表（`;` 分组、`,` 分隔） | 自动探测 P-Core |
| `MYAGENT_SELFREC_QUANT` | 量化模式：`0`=int8 VNNI，`1`=FP32 AVX2 | 0 |
| `MYAGENT_SELFREC_THREADS` | 每实例线程数 | 该实例分到的核数 |
| `MYAGENT_OCR_THREADS` | ORT 会话 intra 线程数 | 4 |
| `MYAGENT_OCR_WORKERS` | 流水线 worker 数 | 4 |
| `MYAGENT_OCR_BATCH` | rec 单批最大行数 | 64 |
| `MYAGENT_DET_LIMIT` | det 输入长边上限 | 384 |
| `MYAGENT_OCR_CLS` | 置 `1` 启用方向分类 | 关闭 |
| `MYAGENT_OCR_DEVICE_PLAN` | `cpu` / `dml` / `hybrid` / `det-dml-rec-cpu` / `det-cpu-rec-dml` | `auto`（有 DML 则 `dml`） |
| `MYAGENT_ORT_EXEC_MODE` | ORT 执行模式（`0`=SEQUENTIAL，`1`=PARALLEL） | 0 |

### 引擎调试类

| 变量 | 作用 |
|---|---|
| `SI_DEBUG` / `SI_DEBUG_TRACE` / `SI_DEBUG_SHAPES` | 引擎调试输出 |
| `SI_PROFILE` / `SI_PROFILE_NODES` | 引擎算子级 profiling |
| `SI_NO_FUSION` / `SI_NO_SM_FUSION` / `SI_NO_SE_FUSION` | 关掉对应融合，用于对拍 |
| `SI_NO_INPLACE` / `SI_NO_DW_REG` | 关掉就地写回 / 深度卷积寄存器累加 |
| `SI_CHECK_NAN` | 检查 NaN |

## 实测数据

同一份 3 页 PDF，三种 rec 后端（`ocr-json --pages 1-3 --dpi 120`）：

| rec 后端 | 识别行数 | `detMs` | `recMs` |
|---|---|---|---|
| ONNX Runtime CPU（默认） | 70 | 592.0 | 2203.5 |
| selfinfer FP32（`MYAGENT_SELFREC_QUANT=1`） | 70 | 565.8 | 2601.1 |
| selfinfer int8 VNNI（`MYAGENT_SELFREC_QUANT=0`） | 70 | 612.6 | 3015.8 |

逐行对拍：selfinfer FP32 与 ONNX Runtime **70/70 行完全一致**；int8 有 13/70 行存在字符级差异
（量化所致），需要严格等价时用 FP32。

完整记录与另一修订版的整本吞吐数据见 [`docs/benchmarks.md`](docs/benchmarks.md)。

## 仓库结构

```
selfinfer-ocr/
├─ cmd/parser/            # 命令行入口（health / ocr-worker / pdf-to-epub / typeset-epub / inspect-onnx / export-weights / self-bench）
├─ internal/
│  ├─ selfinfer/          # ★ 自研推理引擎（C++ 内核 + Go 绑定）
│  ├─ ocr/
│  │  ├─ pipeline/        # OCR 流水线：检测、裁切、批调度、rec 调度、区域渲染
│  │  ├─ scheduler/       # 固定宽度桶的批计划 + token 预算
│  │  ├─ selfrec/         # 自研引擎多实例并发池（CPUSETS 切分）
│  │  ├─ imgproc/         # 图像处理：DB 后处理、缩放、透视矫正、旋转
│  │  ├─ ctc/             # CTC 贪心解码 + 字符框映射
│  │  ├─ geom/            # 2D 几何：四边形、单应变换
│  │  └─ layout/          # 阅读顺序与页面区域切分
│  ├─ infer/              # 纯 Go ONNX 解析器 + .wbin/.wgraph 导出与读取
│  ├─ ortbridge/          # ONNX Runtime / DirectML 的 cgo 桥（运行时动态加载 DLL）
│  ├─ ovbridge/           # OpenVINO 的 cgo 桥与多槽并发池
│  ├─ pdfbridge/          # PDFium 的 cgo 桥
│  ├─ typeset/            # 纯 Go 排版引擎（段落重建、章节切分、标题分级）
│  ├─ epub/               # 纯 Go EPUB3 写出与校验
│  └─ common/             # 通用工具：原子写、路径守卫、错误码、diff
├─ parser/                # 独立 Go module：零依赖的纯 Go OCR 算法模块（geom/ctc/layout/scheduler）
├─ docs/                  # 实现思路文档
├─ THIRD_PARTY_NOTICES.md
└─ README.md
```

## 第三方组件

运行时需要的外部二进制与模型见 [运行](#运行) 一节，许可证与再分发要求见
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
