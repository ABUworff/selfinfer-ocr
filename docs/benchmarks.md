# 实测数据

本文分两部分，**来源不同、口径不同，不要混用**：

- **A. 本仓库快照的实测** —— 在本仓库这份源码上跑出来的，命令与产物可复现。
- **B. 工程实测记录** —— 来自项目内部的实测简报（`项目内部实测简报 FLEET_BRIEF.md（不随本仓库发布）`），
  描述的是**另一个代码修订版**（并行的实验工作树），用来给出量级参考，
  **不代表本快照的数字**。

---

## A. 本仓库快照的实测

### A.1 环境

| 项 | 值 |
|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i9-13900HX（24 核 / 32 逻辑核；P-Core 在逻辑核 0~15，E-Core 在 16~31） |
| Go | go1.27.5 windows/amd64 |
| 编译器 | MinGW-w64 gcc/g++ 16.2.0 |
| 样本 PDF | `学习之道＝A MIND FOR NUMBERS`（3 页） |
| 模型 | PP-OCRv4 det / cls / rec（Apache-2.0） |

### A.2 构建与静态检查

```
go build -trimpath -ldflags "-s -w" -tags ocr -o parser.exe ./cmd/parser    # 退出码 0
go vet -tags ocr ./...                                                       # 退出码 0
go test -count=1 -tags ocr ./...                                            # 全部 ok
go vet ./... && go test -count=1 ./...    (在 parser/ 子模块内)              # 全部 ok
```

产物：7,397,376 字节（`-ldflags "-s -w"`）。
不剥离调试信息时同一份源码产出 18,969,342 字节，差别全部是符号表与 DWARF。

### A.3 冒烟测试：同一份 PDF，三种 rec 后端

`parser.exe ocr-json --input <样本 PDF> --output <json> --pages 1-3 --dpi 120`

| rec 后端 | 页数 | 识别行数 | `renderMs` | `detMs` | `recMs` | 墙钟 |
|---|---|---|---|---|---|---|
| ONNX Runtime CPU（默认） | 3 | 70 | 250.8 | 592.0 | **2203.5** | 2203.5 |
| selfinfer FP32（`MYAGENT_REC_ENGINE=self`、`MYAGENT_SELFREC_QUANT=1`） | 3 | 70 | 181.4 | 565.8 | **2601.1** | 2601.1 |
| selfinfer int8 VNNI（`MYAGENT_REC_ENGINE=self`、`MYAGENT_SELFREC_QUANT=0`） | 3 | 70 | 228.9 | 612.6 | **3015.8** | 3015.8 |

单页量级的样本，**不代表整本 throughput**，只用于验证三条路径都能跑通、产出行数一致。

### A.4 数值对拍：selfinfer vs ONNX Runtime

把两份 OCR 中间 JSON 的 `pages[].lines[].text` 按顺序逐条比较：

| 对比 | 结果 |
|---|---|
| selfinfer **FP32** vs ONNX Runtime | **70 / 70 行完全一致** |
| selfinfer **int8** vs ONNX Runtime | 13 / 70 行有差异 |

int8 的差异形态（举例）：

```
ORT : "How to Excel at Mathand Science"
int8: "How to Excel at Math and Science"

ORT : "Copyright o 2014 by Barbara Oakley."
int8: "Copyright @ 2014 by Barbara Oakley."
```

即：**FP32 路径与 ORT 逐行等价，int8 路径会因量化产生字符级偏差**。
需要严格等价的场景必须用 FP32（`MYAGENT_SELFREC_QUANT=1`）。

### A.5 OpenVINO 后端 vs ONNX Runtime（仓库内单测）

`internal/ovbridge` 的 `TestOVRouterCompactVsORT`（带真实 `openvino_c.dll` 与真实 rec 模型）：

```
OV vs ORT: tSteps=24  argmax一致率=1.0000  maxProbDiff=0.000003
--- PASS: TestOVRouterCompactVsORT (1.46s)
```

---

## B. 工程实测记录（来自项目内部实测简报）

> **口径说明**：以下数字来自项目内部的并行实验简报 `项目内部实测简报 FLEET_BRIEF.md（不随本仓库发布）`，
> 描述的是**另一个修订版**的代码（当时的实验工作树），在本仓库这份快照上**没有复跑**。
> 引用它们是为了给量级与结论提供背景，不能当作本快照的发布数字。

### B.1 三种组合的整本结果

| 组合 | 墙钟 | 吞吐 | 峰值内存 | 行数 | 等价性 |
|---|---|---|---|---|---|
| ORT FP32 det 1×2 + 自研 rec 8×2 | 16.31 s | **3.68 p/s** | 4039 MB | 1214 | **EXACT** |
| 自研 INT8 det 4×2 + 自研 rec 4×2 | 15.04 s | **3.99 p/s** | 3052 MB | 1215 | 非等价 |
| 自研 FP32 det 4×2 + 自研 rec 4×2（完全不用 ORT） | 23.2 s | 2.59 p/s | — | 1214 | **EXACT** |

第一行的环境变量组合为：

```
MYAGENT_REC_TOKEN_BUDGET=800
MYAGENT_ORT_DET_GRAPH_OPT=1
MYAGENT_OCR_WORKERS=10
MYAGENT_REC_ORDER=lpt
```

「EXACT」的判定口径：1214 行基线与输出按 Ordinal 逐字一致，
基线 JSON 的 SHA-256 为 `63087632b89264de88a8136c16c72d40877439500ba3bacc6f76c059a230a687`。

注意第一行与第三行的差别：**det 也换成自研引擎后墙钟从 16.31 s 涨到 23.2 s**，
说明纯 CPU 环境下自研 det 的性价比不如 ORT det + 自研 rec 的组合。
这也解释了本快照为什么只把自研引擎接在 rec 上。

### B.2 纯 CPU 核时拆解

```
总耗时约 178 核秒
  det    ≈ 62 核秒（自研 INT8）
  rec    ≈ 96 核秒
  渲染   ≈ 20 核秒
机器约能撑 13 个忙线程
```

rec 是最大的单块。

### B.3 det 逐算子耗时（单页 1120×1600，8 线程，稳态）

| 算子 | INT8 |
|---|---|
| Conv | ≈ 104.5 ms |
| Add | ≈ 21.8 ms |
| ConvTranspose | ≈ 19.8 ms |
| BN | ≈ 9.6 ms |
| Mul | ≈ 7.4 ms |
| Concat | ≈ 5.6 ms |
| GAP | ≈ 4.6 ms |
| Resize | ≈ 6.8 ms |
| Relu | ≈ 4.2 ms |
| **合计** | **≈ 185 ms** |

FP32 合计 ≈ 330 ms，其中 Conv ≈ 258 ms。

det 输入是 1120×1600 ≈ 179 万像素，模型 15.6 MB。

### B.4 已验证的优化与已证伪的优化

**有效**：

- ConvTranspose 沿 Cout 向量化：**85 ms → 35 ms / 页**，FP32 门禁通过；
- NCHW↔NHWC 转置改用 AVX2 8×8 + 线程池（端到端在噪声内）；
- Go 侧 DB 后处理只占墙钟 2~3%，不值得动。

**已证伪 / 不允许做**：

- **ROI 裁切**：在多本教材上最多只能裁 20% 像素，且必然非等价 —— 证伪；
- **det 输入缩小**：1120×1600 → 1120×1568，行数就从 1214 掉到 1211 —— 必然非等价；
- **降渲染 DPI**：150 → 1211 行，120 → 1199 行 —— 非等价；
- **Resize / Mul 优化**：稳态只有 4~7 ms，不值得动（此前的 45/29 ms 是冷启动首帧）；
- **Winograd、OpenVINO 替代 rec、E-Core、改 rec 桶宽**：明确禁止。

### B.5 已知开销

```
进程启动 + 模型加载 + PDF + EPUB ≈ 0.85 s
60 页的非 OCR 部分            ≈ 2.6 s
```

### B.6 竞品参照（同期同代 i9-13900 纯 CPU）

| 竞品 | 吞吐 |
|---|---|
| SimdPaddleOCR v6 small | 5.5 ~ 6.6 p/s |
| SimdPaddleOCR v6 tiny | 17.4 p/s |

对照口径：竞品的 5.5~6.6 p/s 对应的 det 输入约 71 万像素（不含解码与模型加载），
**本项目的 det 输入是 1120×1600 ≈ 179 万像素（对方的 2.5 倍），模型 15.6 MB**。

### B.7 未定位的问题

**引擎在 16 线程时扩展性崩塌，根因尚未定位。**
三个候选假设——自旋预算、Go 运行时、调用方钉核——都已实测排除。

这是当前最值得继续查的方向，**本文档不对根因下任何结论**。

---

## C. 本文没有覆盖的

- **60 页整本墙钟基准**：本仓库快照**没有复跑**。
  内部实验简报明确说明该轮次因多代理并发、墙钟全是噪声而不允许作为发布数字，
  定版需要在干净环境串行跑。本仓库快照只做了 3 页冒烟与逐行对拍。
- **INT8 的量化误差上界**：只观察到 13/70 行有字符级偏差，未做更系统的统计。
- **自研 det**：本快照不含自研 det 的代码路径，B 节的 det 数字来自别处的实验工作树。