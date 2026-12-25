# selfinfer-ocr

自研 OCR 推理引擎 **selfinfer** 的源码，以及配套的纯 Go OCR 流水线与 EPUB 排版器。

> **本仓库只发布源码与实现思路文档。** 可执行文件（`parser.exe`）不随仓库分发，需要时从 Releases 取。

---

## 目录

- [它是什么](#它是什么)
- [整体流水线](#整体流水线)
- [selfinfer 引擎](#selfinfer-引擎)
- [与 ONNX Runtime / OpenVINO 的关系](#与-onnx-runtime--openvino-的关系)
- [EPUB 排版做了什么](#epub-排版做了什么)
- [构建](#构建)
- [运行](#运行)
- [配置项](#配置项)
- [实测数据](#实测数据)
- [仓库结构](#仓库结构)
- [第三方组件](#第三方组件)

---

## 它是什么

一段 PDF 到一本 EPUB 的完整链路，核心是两件事：

1. **selfinfer** —— 从零写的轻量张量推理引擎（C++），离线读取自制的 `.wbin` / `.wgraph` 权重与图拓扑，
   在纯 CPU 上跑 PP-OCRv4 的 rec 前向，不依赖 `onnxruntime.dll`。
2. **Go 侧流水线** —— 纯 Go 实现的 PDF 渲染、检测框后处理、CTC 解码、阅读顺序、段落重建与 EPUB 生成，
   运行时不启动 Python、不调用 RapidOCR / OpenCV。

引擎只做一件事：**把 ONNX 图里的一部分算子用自己的内核执行**。图仍然是用官方 ONNX 工具离线导出、
再用本仓库的 `export-weights` 转成 `.wbin` / `.wgraph`，所以模型不需要重新训练。

---

## 整体流水线

```
PDF ──PDFium(pdfbridge)──> 页面位图 + 原生文字层
        │
        ├─ 有原生文字层 ──> 原生文字行（直接进排版）
        │
        └─ 扫描页 ──> det(ONNX Runtime) ──> DB 后处理(Go) ──> 行框四边形
                            │
                            └─> 按行裁切 + 透视矫正(imgproc) ──> 宽度归一到固定桶
                                    │
                                    └─> rec ──> CTC 解码(ctc) ──> 文本 + 字符框
                                                    │
                                                    └─> 阅读顺序(layout) ──> 行序列
                                                                │
                                                                └─> 段落重建 + EPUB(typeset/epub)
```

### det / rec 的职责划分

| | 职责 | 本仓库实现 |
|---|---|---|
| **det** | 检测文本行框 | ONNX Runtime 执行 PP-OCRv4 det；**DB 可微二值化后处理用 Go 重写**（`internal/ocr/imgproc/db.go`），不依赖 OpenCV |
| **cls** | 0°/180° 方向分类 | 可选（`MYAGENT_OCR_CLS=1`），ONNX Runtime |
| **rec** | 行内文字识别 | **三种可切换的后端**：ONNX Runtime / OpenVINO / **selfinfer** |
| **后处理** | CTC 贪心解码、字符框映射、阅读顺序、切栏 | 全部纯 Go（`internal/ocr/ctc`、`internal/ocr/geom`、`internal/ocr/layout`） |

det 和 rec 走不同后端，是这套设计的关键：det 的图小、形状随页面变，
交给成熟的 ORT 更省事；rec 是纯 CPU 上最耗时的一段，也是最容易按固定形状批处理的一段，
因此它是自研引擎的主战场。

**rec 的固定宽度桶**：行宽被归一到 `{128, 192, 256, 320, 480, 640}` 六个桶之一（`recBuckets`），
同桶的行拼成一个 batch 前向。这样每次推理的输入形状完全固定，既避免 padding 浪费，
也避免动态 shape 带来的重新规划开销。

---

## selfinfer 引擎

引擎源码在 `internal/selfinfer/`（C++ 内核 + Go 绑定），约 211 KB：

| 文件 | 作用 |
|---|---|
| `engine.cpp` / `engine.h` | 图解释器：加载 `.wbin`/`.wgraph`，逐算子执行，融合与写回优化 |
| `kernel.cpp` / `kernel.h` | 计算内核：AVX-VNNI int8 GEMM、AVX2 FP32 GEMM、量化打包、NCHW↔NHWC 转置、线程池 |
| `floatbuf.h` | 带引用计数的 float 缓冲区 |
| `selfinfer.go` / `stub.go` | Go 绑定与无 cgo 时的桩实现 |

### 数值模式

- `quantMode = 0`：**W8A8 int8 + AVX-VNNI**。权重按 per-output-channel 对称量化，
  预打包成 `panel(Np/16) × kg(Kp/4) × 2(half) × 8(lane) × 4(byte of k)` 的布局，
  激活在进入 GEMM 前逐行动态量化。
- `quantMode = 1`：**FP32 + AVX2**。与 ONNX Runtime CPU 的输出可逐行对齐（本仓库有对拍，见 [实测数据](#实测数据)）。

### 算子与融合

引擎支持的算子：`Conv`、`BatchNormalization`、`MatMul`、`Add`/`Sub`/`Mul`/`Div`、`Relu`/`Sqrt`/`Sigmoid`/`HardSigmoid`、
`Slice`、`Concat`、`Reshape`、`Transpose`、`Softmax`、`Clip`。

在此之上做了三处融合/写回优化（都可用环境变量关掉，便于对拍）：

- **Conv → HardSwish epilogue 下沉**：把 HardSwish 的逐元素链（乘、加、截断、除、乘、加）直接写进 Conv 的寄存器写回阶段，
  避免一次额外的整张量往返。融合严格保持标量常数运算顺序，不引入 FMA。
- **分类头 MatMul → Add → Softmax 融合**：不物化 `(M, 6625)` 的 logits 与完整 softmax 概率，
  在 L1 驻留的 4×16 小块上做 `biasAdd → 在线 softmax → 首次 argmax`，
  直接写出 `(prob, classIdx)` 的紧凑输出。
- **SE 通道门控输入融合**：SE 分支的通道门控在激活量化前逐元素乘到输入上，
  与「先生成 Y=A*gate 再量化 Y」逐位一致。

### 隐式 GEMM

`Conv`（`group=1`）走 **im2col + GEMM**：每个输出像素展开成一个 token，
按 `(ky, kx, c)` 顺序展开成 `Kcol` 长的行，token 数即 `M`，
于是卷积退化为一次 `M×Kcol × N` 的 GEMM，直接复用量化打包好的权重面板。
深度卷积（`group>1`）走独立的寄存器累加路径。

### AVX2 转置

`NCHW ↔ NHWC` 的转置用 AVX2 8×8 分块实现（`kernel.cpp` 的 `nchw_to_nhwc` / `nhwc_to_nchw`），
在内核内完成，不额外开线程。

### 线程池与 CPUSETS 实例池

- C++ 侧有一个常驻 `ThreadPool`，创建时可用 `SetThreadAffinityMask` 把每个工作线程钉到指定逻辑核；
  `si_set_affinity` 可以在运行期改绑。
- Go 侧 `internal/ocr/selfrec` 把「多个引擎实例」包成池：**单个引擎实例内部用互斥锁串行化调用**，
  所以批级并行只能靠多实例实现；多实例共享同一份权重（引擎全局缓存），
  只有激活缓冲和线程池是每实例一份，因此多实例不会重复吃权重内存。
- 实例与逻辑核的绑定有两种方式：
  - 默认：自动探测 CPU 拓扑（`GetLogicalProcessorInformationEx`），取每个 P-Core 的主逻辑核，再连续切分给各实例；
  - 显式：`MYAGENT_SELFREC_CPUSETS="0,2,4,6;8,10,12,14"` 用分号分组、逗号分隔，
    每组给一个实例（支持 SMT 组合与核重叠测试）。

### LPT 批次顺序

`MYAGENT_REC_ORDER` 控制批的下发顺序：

- `lpt`（Longest Processing Time first）：按 `N×W`（token 数）从大到小排，先发最重的批；
- `lpt_asc`：反过来，先发最轻的；
- `wdesc`：只按桶宽从宽到窄；
- 不设置：保持原有的桶宽升序。

批内行在写回时按**原始裁片下标**回填，所以**调整批顺序不会改变逐行识别结果**——
它只影响多 worker 并行时的整体完工时间（makespan）。

### token 预算

rec 的中间张量体积与 `N×W`（token 数）成正比，单批太大时会撑爆内存。
`internal/ocr/scheduler` 的 `PlanBatchesWithBudget` 给每个宽度桶加一个行数上限：

- `MYAGENT_REC_TOKEN_BUDGET=800`：单批 token 上限（正整数）；
- `MYAGENT_REC_TOKEN_BUDGET_MIB=256`：中间张量体积上限（MiB），按 `RecBytesPerToken = 3072` 字节/token 换算。

两者都不设置时不限预算，调度行为与加预算之前完全一致。

详见 [`docs/architecture.md`](docs/architecture.md) 与 [`docs/weights-format.md`](docs/weights-format.md)。

---

## 与 ONNX Runtime / OpenVINO 的关系

三者在 **rec 前向** 上是可互换的后端，由 `MYAGENT_REC_ENGINE` 选择：

| 取值 | 后端 | 说明 |
|---|---|---|
| 不设置（默认） | ONNX Runtime CPU | `internal/ortbridge`，运行时动态加载 `onnxruntime.dll`（不链接 .lib） |
| `MYAGENT_OCR_DEVICE_PLAN=dml` | ONNX Runtime DirectML | 同一个 shim 加载 DirectML 发行包，走 GPU |
| `MYAGENT_REC_ENGINE=ov` | OpenVINO CPU | `internal/ovbridge`，按桶宽编译多份 compiled model，每个 compiled model 多个推理槽并发 |
| `MYAGENT_REC_ENGINE=self` | **selfinfer** | `internal/selfinfer` + `internal/ocr/selfrec`，本仓库自研 |

三者都走同一套 Go 侧的裁切、批调度、CTC 解码，所以**换后端不改变流水线结构**，
只是把 `CompactRecRunner` 接口的实现换掉（输出统一为 `(prob, classIdx)` 紧凑格式）。

selfinfer 的定位是：**在不引入新的运行时依赖的前提下，把 rec 这段最热的纯 CPU 计算做到可控**。
它不追求支持任意 ONNX 图——只支持 PP-OCRv4 rec 用到的那批算子；
`.wgraph` 是离线导出的图拓扑，引擎按节点顺序解释执行。

---

## EPUB 排版做了什么

排版阶段（`internal/typeset` + `internal/epub`）是**纯 Go、零 cgo、不加载任何模型、不用 LLM** 的确定性过程，
只吃 Stage A 产出的结构化中间 JSON。按顺序做五件事：

1. **重建阅读顺序**：按页重新跑一次切栏排序（`layout.OrderReadingLines`），
   避免 OCR 行的顺序在多栏页面上交错。
2. **剥离跨页重复行**：统计每行「文本 + 纵向分带」的重复次数，识别页眉/页脚/水印/页码并删除；
   阈值取「页数/3」与「页数/2」。
3. **跳过原书目录页**：识别目录页并整页丢弃，同时把被跳过的页号记录进结果，
   便于事后核对有没有误伤正文。
4. **定位正文起点与字号基线**：找到第一个真正的编号章节（第 X 章 / Chapter N），
   在此之前一律视为封面/版权/前言/编委等前置页，不生成标题与目录项；
   再据此估计正文字号与左边距，用字号、位置、行距判定标题层级（h1/h2/h3），
   给每个标题分配 `sec-XXXX` 锚点。
5. **重建段落并切成章节**：
   - 段落边界用行距、缩进、字号跳变、换栏、上一行是否句末、下一行是否列表开头共同判定；
   - 标题与段落分开成块，标题块变成 `<h1..h3 id="sec-XXXX">`，正文块变成 `<p>`（图注变成 `<p class="caption">`）；
   - 章节按「遇到 h1 且当前章已有正文」或「累计字符 > 6000 / 块数 ≥ 45」切分；
   - 写 EPUB3（含 nav 目录与 CSS），最后跑一次 `epub.Validate` 做结构校验。

CSS 有三套预设：`default` / `compact` / `large`（`--style` 选择）。

---

## 构建

需要 **Go ≥ 1.27** 和一套 **MinGW-w64（gcc + g++）**。
引擎的 Go 绑定带 `#cgo LDFLAGS: -static -lstdc++`，所以必须有可用的 `libstdc++` 静态库。

```bat
:: MinGW-w64 工具链
set CC=%MINGW64%\bin\gcc.exe
set CXX=%MINGW64%\bin\g++.exe
set PATH=%MINGW64%\bin;%PATH%

set CGO_ENABLED=1
set GOFLAGS=-mod=mod

:: 带自研 OCR 的构建（-tags ocr + cgo）
go build -trimpath -ldflags "-s -w" -tags ocr -o parser.exe ./cmd/parser

:: 不带 OCR 的纯 Go 构建（不启动 Python，同样不调 RapidOCR/OpenCV）
set CGO_ENABLED=0
go build -trimpath -o parser.exe ./cmd/parser
```

`-ldflags "-s -w"` 去掉符号表与 DWARF 调试信息：可执行文件会小很多，
并且不会把编译机的工具链路径写进产物。不加也能构建，只是产物里会带上调试信息。

细节见 [`docs/build.md`](docs/build.md)。

---

## 运行

### 必需文件

运行时目录（`MYAGENT_RUNTIME_DIR`）需要：

- `onnxruntime.dll`（ONNX Runtime CPU，MIT）
- `pdfium.dll`（PDFium，BSD-3-Clause）
- `ch_PP-OCRv4_det_infer.onnx`、`ch_ppocr_mobile_v2.0_cls_infer.onnx`、`ch_PP-OCRv4_rec_infer.onnx`
  （PP-OCRv4 / PaddleOCR，Apache-2.0）

用自研引擎跑 rec 时还需要 `.wbin` / `.wgraph`：

```
parser.exe export-weights --model ch_PP-OCRv4_rec_infer.onnx --output rec_ppocrv4.wbin
```

（会同时产出同名的 `.wgraph`；也可以用 `--graph-output` 指定路径。）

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

---

## 配置项

全部通过环境变量配置，**源码里没有任何写死的本机绝对路径**。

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

> **关于 `MYAGENT_` 前缀**：这是历史命名，保留是为了不破坏既有部署脚本里已经写死的环境变量
> （例如 `MYAGENT_REC_TOKEN_BUDGET`、`MYAGENT_OCR_WORKERS`、`MYAGENT_REC_ORDER`）。
> 变量名里不含任何路径、机器名或账号信息。

---

## 实测数据

完整的实测记录、复现口径与出处见 [`docs/benchmarks.md`](docs/benchmarks.md)。这里只列结论。

---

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

---

## 第三方组件

引擎运行时需要几个第三方二进制与模型，**它们都不在本仓库里**，
需自行按各自许可证获取。清单、许可证与获取方式见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

简表：

| 组件 | 用途 | 许可证 |
|---|---|---|
| ONNX Runtime | det / cls / rec 的默认后端 | MIT |
| ONNX Runtime DirectML | GPU 后端 | MIT |
| OpenVINO | 可选的 rec 后端 | Apache-2.0 |
| PDFium | PDF 渲染与原生文字层提取 | BSD-3-Clause |
| PP-OCRv4 (PaddleOCR) | 检测 / 方向分类 / 识别模型 | Apache-2.0 |
