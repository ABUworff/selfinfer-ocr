# selfinfer-ocr

Source of the **selfinfer** OCR inference engine, plus the pure-Go OCR pipeline and EPUB typesetter that go with it.

The engine does one thing: **it executes part of an ONNX graph with its own kernels**. The graph is exported
offline with the official ONNX tooling and converted to `.wbin` / `.wgraph` by this repository's
`export-weights`, so no retraining is involved.

Binaries are distributed through Releases.

> 中文版：[README.md](README.md)

---

## Contents

- [Pipeline](#pipeline)
- [det / rec split](#det--rec-split)
- [rec backends](#rec-backends)
- [The selfinfer engine](#the-selfinfer-engine)
- [Weights and topology](#weights-and-topology)
- [Implicit GEMM](#implicit-gemm)
- [Operator fusion and write-back](#operator-fusion-and-write-back)
- [Thread pool, topology detection, instance pool](#thread-pool-topology-detection-instance-pool)
- [Batch scheduling: fixed buckets, token budget, LPT](#batch-scheduling-fixed-buckets-token-budget-lpt)
- [The common backend interface](#the-common-backend-interface)
- [EPUB typesetting](#epub-typesetting)
- [Build](#build)
- [Run](#run)
- [Configuration](#configuration)
- [Measured numbers](#measured-numbers)
- [Repository layout](#repository-layout)
- [Third-party components](#third-party-components)

---

## Pipeline

```mermaid
flowchart TD
  PDF["PDF file"] --> PDFIUM["pdfbridge · PDFium<br/>page bitmap + native text layer"]
  PDFIUM --> ROUTE{"page routing"}
  ROUTE -->|"native text layer"| NATIVE["native text lines<br/>straight to typesetting"]
  ROUTE -->|"scanned page"| DET["det forward<br/>ONNX Runtime · PP-OCRv4 det"]
  DET --> DB["DB post-processing · pure Go<br/>internal/ocr/imgproc"]
  DB --> BOX["line quadrilaterals"]
  BOX --> CROP["per-line crop + perspective warp<br/>width snapped to a fixed bucket"]
  CROP --> REC["rec forward<br/>ORT / OpenVINO / selfinfer"]
  REC --> CTC["greedy CTC decode + char boxes<br/>internal/ocr/ctc"]
  CTC --> ORDER["reading order · column split<br/>internal/ocr/layout"]
  NATIVE --> ORDER
  ORDER --> PARA["paragraph rebuild + chapter split<br/>internal/typeset"]
  PARA --> EPUB["EPUB3 writer + validation<br/>internal/epub"]
```

PDF rendering, native text extraction, detection post-processing, CTC decoding, reading order, paragraph
rebuilding and EPUB generation are all Go. No Python, no RapidOCR, no OpenCV at runtime.

## det / rec split

| | Role | Implementation |
|---|---|---|
| **det** | detect text line boxes | ONNX Runtime runs PP-OCRv4 det; the differentiable binarization post-processing is rewritten in Go (`internal/ocr/imgproc/db.go`) |
| **cls** | 0°/180° orientation | optional (`MYAGENT_OCR_CLS=1`), ONNX Runtime |
| **rec** | per-line recognition | three swappable backends: ONNX Runtime / OpenVINO / **selfinfer** |
| **post** | CTC decode, char boxes, reading order, column split | all pure Go (`internal/ocr/ctc`, `geom`, `layout`) |

Running det and rec on different backends is the key design choice: det is a small graph whose shape changes
with the page, so a mature runtime is the pragmatic answer; rec is the hottest pure-CPU stage and the one that
batches to a fixed shape, which makes it the natural home for a purpose-built engine.

## rec backends

```mermaid
flowchart LR
  ENV["MYAGENT_REC_ENGINE"] --> SEL{"value"}
  SEL -->|"unset"| ORT["ONNX Runtime CPU<br/>internal/ortbridge"]
  SEL -->|"ov"| OV["OpenVINO<br/>internal/ovbridge"]
  SEL -->|"self"| SI["selfinfer<br/>internal/selfinfer + selfrec"]
  ORT --> IFACE["CompactRecRunner<br/>RunCompact"]
  OV --> IFACE
  SI --> IFACE
  IFACE --> DEC["CTC decode<br/>single implementation"]
```

All three share the same Go-side cropping, batch scheduling and CTC decoding, so switching backends does not
change the pipeline structure.

## The selfinfer engine

The engine lives in `internal/selfinfer/` (C++ kernels + Go bindings), about 211 KB:

| File | Role |
|---|---|
| `engine.cpp` / `engine.h` | graph interpreter: loads `.wbin` / `.wgraph`, executes node by node, fusion and write-back |
| `kernel.cpp` / `kernel.h` | compute kernels: AVX-VNNI int8 GEMM, AVX2 FP32 GEMM, quantized packing, NCHW↔NHWC transpose, thread pool |
| `floatbuf.h` | reference-counted float buffer |
| `selfinfer.go` / `stub.go` | Go bindings and the no-cgo stub |

Supported operators: `Conv`, `BatchNormalization`, `MatMul`, `Add`/`Sub`/`Mul`/`Div`,
`Relu`/`Sqrt`/`Sigmoid`/`HardSigmoid`, `Slice`, `Concat`, `Reshape`, `Transpose`, `Softmax`, `Clip`.

### Numeric modes

| `MYAGENT_SELFREC_QUANT` | Path | Notes |
|---|---|---|
| `0` (default) | **W8A8 int8 + AVX-VNNI** | weights quantized per output channel and pre-packed; activations quantized per row right before the GEMM |
| `1` | **FP32 + AVX2** | output aligns line by line with ONNX Runtime CPU |

### Weight packing layout

int8 (`PackedWeightI8` in `kernel.h`):

```
panel(Np/16) × kg(Kp/4) × 2(half) × 8(lane) × 4(byte of k)
```

`Np` is the output column count padded to 16, `Kp` the reduction dimension padded to 4. One VNNI instruction
consumes 16 columns × 4 k-bytes, and the weights are pre-arranged into panels, so nothing is transposed or
reordered at runtime. A `corr` array (`Np/8` groups of 8 int32) compensates per-channel quantization error,
alongside a `wScale` array in the same order.

FP32 (`PackedWeightF32`): weights pre-arranged as `(N/16) panels × K × 16`; the GEMM consumes 16 columns at a time.

## Weights and topology

```mermaid
flowchart TD
  ONNX["PP-OCRv4 rec .onnx"] --> EXP["export-weights<br/>internal/infer"]
  EXP --> WBIN[".wbin weights<br/>MWBIN002"]
  EXP --> WGRAPH[".wgraph topology<br/>MWGRAPH1"]
  WBIN --> LOAD["si_create<br/>tensor table + node table"]
  WGRAPH --> LOAD
  LOAD --> FUSE["fusion pass at graph build"]
  FUSE --> EXEC["interpret node by node"]
  EXEC --> CONV["Conv group=1<br/>im2col + GEMM"]
  EXEC --> DW["Conv group&gt;1<br/>per-channel register accumulation"]
  EXEC --> TR["NCHW↔NHWC<br/>AVX2 8×8 transpose"]
  CONV --> OUT["compact output<br/>(prob, classIdx) per time step"]
  DW --> OUT
  TR --> OUT
```

Format details: [`docs/weights-format.md`](docs/weights-format.md).

## Implicit GEMM

`Conv` with `group = 1` does not convolve directly:

1. every output pixel becomes one **token**;
2. each token is expanded in `(ky, kx, c)` order into a row of length `Kcol` in the `im2col` buffer;
3. the convolution becomes one `M×Kcol × N` GEMM, where `M` is the token count;
4. the GEMM reuses the packed weight panels directly.

Convolution and matrix multiply share one set of kernels, so quantization, packing and threading are written
once; the cost is an extra `M×Kcol` im2col buffer.

Depthwise convolution (`group > 1`) has no multiplicative structure to expand, so it takes a separate path:
per-channel register accumulation without the im2col buffer (disable with `SI_NO_DW_REG` for A/B checks).

The `NCHW ↔ NHWC` transpose uses AVX2 8×8 blocks (`nchw_to_nhwc` / `nhwc_to_nchw` in `kernel.cpp`),
inside the kernel thread, without spawning extra threads.

## Operator fusion and write-back

At `si_create` the engine scans the node table for mergeable patterns. All three fusions can be disabled
individually for A/B checks.

**Conv → HardSwish epilogue sinking**: the element-wise HardSwish chain (mul, add, clamp, div, mul, add) is
written into the Conv register write-back stage, saving a full-tensor round trip. The fusion preserves the
scalar constant operation order exactly, introduces no FMA and keeps division as division, so results are
bit-identical to per-operator execution.

**Classifier head MatMul → Add → Softmax fusion**: the rec head is a `[N, T, 6625]` classifier
(6625 = blank + 6623 characters + space). The naive path materializes `(N*T, 6625)` logits and an equally
large softmax probability tensor. Fused, neither the logits nor the Add output ever land in memory; softmax
runs as an online sum over a 4×16 block resident in L1, writing the compact format directly: two floats per
time step, `(prob, classIdx)`, where `classIdx` is the **first** argmax. `outputMode = 0` emits the full
softmax probabilities for bit-level comparison against ORT.

**SE channel-gate input fusion**: the SE branch's per-channel gate is multiplied into the input before
activation quantization, which is bit-identical to materializing `Y = A×gate` and then quantizing `Y`,
minus the intermediate tensor.

Switches: `SI_NO_FUSION` / `SI_NO_SM_FUSION` / `SI_NO_SE_FUSION`, plus `SI_NO_INPLACE` and `SI_NO_DW_REG`.

## Thread pool, topology detection, instance pool

```mermaid
flowchart TD
  TOPO["detect_topology<br/>GetLogicalProcessorInformationEx"] --> PC["PCoreMain<br/>primary logical CPU of each P-Core"]
  TOPO --> SMT["PCoreSMT<br/>all P-Core logical CPUs"]
  TOPO --> EC["ECoreLogical<br/>E-Core logical CPUs"]
  PC --> SPLIT["splitCPU contiguous split"]
  SPLIT --> INST["one engine instance per block"]
  CPUSETS["MYAGENT_SELFREC_CPUSETS<br/>explicit groups"] --> INST
  INST --> SHARE["shared weights<br/>engine-global cache"]
  INST --> OWN["per instance<br/>activation buffers + thread pool"]
```

- The C++ `ThreadPool` is long-lived: it takes a CPU list at creation and each worker pins itself with
  `SetThreadAffinityMask` immediately; `si_set_affinity` can rebind at runtime.
- The constraint in `internal/ocr/selfrec.Pool`: **a single engine instance serializes calls under a mutex**
  (a `sync.Mutex` on `Engine.Run`), so batch-level parallelism can only come from multiple instances.
  Instances share one copy of the weights; only activation buffers and thread pools are per instance.
- By default the P-Core list is split contiguously so the two hyperthreads of a physical core stay in the same
  instance; explicitly, `MYAGENT_SELFREC_CPUSETS="0,2,4,6;8,10,12,14"` groups with semicolons and separates
  with commas, one group per instance.

## Batch scheduling: fixed buckets, token budget, LPT

```mermaid
flowchart TD
  LINES["cropped lines"] --> BUCKET["snap width to a fixed bucket<br/>128 / 192 / 256 / 320 / 480 / 640"]
  BUCKET --> BUDGET["split by token budget<br/>N×W cap"]
  BUDGET --> ORDER["batch order<br/>lpt / lpt_asc / wdesc / default"]
  ORDER --> POOL["instance pool in parallel"]
  POOL --> FILL["write back by original crop index"]
```

**Fixed width buckets**: each line's natural width snaps to the smallest bucket that is not smaller, and lines
in the same bucket form a batch. The input shape is fully fixed (`[N, 3, 48, W]`), so there is no padding
waste and no dynamic-shape replanning.

**Token budget**: the rec intermediate tensor grows with `N×W`, and an oversized batch blows up memory.
`PlanBatchesWithBudget` caps rows per bucket at `max(1, tokenBudget / W)`, then takes the minimum with
`maxBatchSize`; when `W > tokenBudget` it degrades to one row per batch.

| Variable | Meaning |
|---|---|
| `MYAGENT_REC_TOKEN_BUDGET` | cap on tokens per batch (`N×W`) |
| `MYAGENT_REC_TOKEN_BUDGET_MIB` | cap on intermediate tensor bytes per batch (MiB), converted at `RecBytesPerToken = 3072` bytes/token |

With neither set there is no budget and scheduling output is field-for-field identical to the unbudgeted path.

**LPT batch order** (`MYAGENT_REC_ORDER`):

| Value | Rule |
|---|---|
| `lpt` | descending `N×W`, ties broken by descending bucket width |
| `lpt_asc` | ascending `N×W`, ties broken by ascending bucket width |
| `wdesc` | descending bucket width, ties broken by descending row count |
| unset | ascending bucket width |

Rows are written back by **original crop index**, so changing batch order never changes per-line recognition
results; it only changes the dispatch order across workers. LPT lets the heaviest batch occupy a worker first
so the tail does not end on the heaviest remaining batch.

## The common backend interface

All three rec backends implement the same Go interface:

```go
// pipeline.CompactRecRunner
RunCompact(input []float32, n, w int) ([]float32, int, error)
```

It returns the compact output (2 floats per time step: `prob`, `classIdx`) and the time-step count. With a
unified output format there is exactly one CTC decoder on the Go side, and switching backends changes no
pipeline code.

The OpenVINO backend additionally implements `PoolCompactRecRunner` (with `Parallelism()`), because each
compiled model can open several inference slots while a single slot is not concurrency-safe.

## EPUB typesetting

The typesetting stage (`internal/typeset` + `internal/epub`) is pure Go, zero cgo, loads no model and uses no
LLM. It is deterministic and consumes only the structured intermediate JSON from Stage A.

```mermaid
flowchart TD
  STAGEA["Stage A intermediate JSON"] --> S1["1 rebuild reading order<br/>re-run column split per page"]
  S1 --> S2["2 strip cross-page repeats<br/>headers / footers / watermarks / page numbers"]
  S2 --> S3["3 skip the book's own table of contents<br/>record skipped page numbers"]
  S3 --> S4["4 locate body start and font baseline<br/>heading levels h1/h2/h3 + sec-XXXX anchors"]
  S4 --> S5["5 rebuild paragraphs and split chapters"]
  S5 --> WRITE["write EPUB3<br/>nav + CSS"]
  WRITE --> VALID["epub.Validate structural check"]
```

- **Reading order**: the column-split sort runs again per page so OCR lines do not interleave on multi-column pages.
- **Repeat stripping**: counts occurrences of "text + vertical band" per line; thresholds are pages/3 and pages/2.
- **Table-of-contents pages**: dropped whole, with page numbers recorded so the skip can be audited later.
- **Body start and heading levels**: the first real numbered chapter (第 X 章 / Chapter N) marks the body;
  cover, copyright and front matter before it produce no headings or TOC entries. Font size and left margin
  are then estimated, and heading levels come from size, position and line spacing.
- **Paragraphs and chapters**: paragraph boundaries come from line spacing, indent, font-size jumps, column
  changes, whether the previous line ends a sentence and whether the next line starts a list; chapters split
  on "h1 encountered while the current chapter already has body text" or on "accumulated characters > 6000 /
  blocks ≥ 45".

Three CSS presets: `default` / `compact` / `large` (via `--style`).

## Build

Requires **Go ≥ 1.27** and a **MinGW-w64 (gcc + g++)** toolchain. The engine's Go binding carries
`#cgo LDFLAGS: -static -lstdc++`, so a usable static `libstdc++` is required.

```bat
set CC=%MINGW64%\bin\gcc.exe
set CXX=%MINGW64%\bin\g++.exe
set PATH=%MINGW64%\bin;%PATH%

set CGO_ENABLED=1
set GOFLAGS=-mod=mod

:: build with the in-house OCR engine (-tags ocr + cgo)
go build -trimpath -ldflags "-s -w" -tags ocr -o parser.exe ./cmd/parser

:: pure Go build without OCR
set CGO_ENABLED=0
go build -trimpath -o parser.exe ./cmd/parser
```

`-ldflags "-s -w"` strips the symbol table and DWARF debug info. Details: [`docs/build.md`](docs/build.md).

## Run

### External components required

The repository contains none of the following binaries or model weights; obtain them under their own licenses:

| Component | Used for | License |
|---|---|---|
| @microsoft/onnxruntime | det / cls / default rec backend (`onnxruntime.dll`) | MIT |
| @microsoft/DirectML | optional GPU backend | MIT |
| @openvinotoolkit/openvino | optional rec backend (`openvino_c.dll`) | Apache-2.0 |
| @chromium/pdfium | PDF rendering and native text layer (`pdfium.dll`) | BSD-3-Clause |
| @PaddlePaddle/PaddleOCR | PP-OCRv4 det / cls / rec models | Apache-2.0 |

Model files needed: `ch_PP-OCRv4_det_infer.onnx`, `ch_ppocr_mobile_v2.0_cls_infer.onnx`,
`ch_PP-OCRv4_rec_infer.onnx`.

Running rec on the in-house engine also needs `.wbin` / `.wgraph`:

```
parser.exe export-weights --model ch_PP-OCRv4_rec_infer.onnx --output rec_ppocrv4.wbin
```

All three cgo bridges load their DLL with `LoadLibrary` at runtime; nothing is linked at build time.

### Common commands

```
:: health check
parser.exe health

:: single-page OCR (stdio JSON Lines protocol)
echo {"id":"1","op":"ocr-page","payload":{"pdfPath":"book.pdf","page":1}} | parser.exe ocr-worker

:: dump intermediate JSON for a page range
parser.exe ocr-json --input book.pdf --output ocr.json --pages 1-20 --dpi 120

:: straight to EPUB (Stage A extraction + Stage B typesetting, with intermediate JSON cache)
parser.exe pdf-to-epub --input book.pdf --output book.epub --pages 1-20 --title "Title"

:: typeset only (consumes existing intermediate JSON, pure Go)
parser.exe typeset-epub --ocr-json ocr.json --output book.epub

:: inspect ONNX graph topology / weight inventory
parser.exe inspect-onnx --model ch_PP-OCRv4_rec_infer.onnx --shape-w 320

:: engine self-bench (GEMM throughput / whole-model rec time / accuracy check against ORT)
parser.exe self-bench --mode rec --input book.pdf --pages 214
```

## Configuration

Everything is configured through environment variables; the source contains no hard-coded absolute paths.

### Paths

| Variable | Purpose | Default |
|---|---|---|
| `MYAGENT_RUNTIME_DIR` | runtime directory (`onnxruntime.dll` / `pdfium.dll`) | `runtime` (relative to the working directory) |
| `MYAGENT_MODELS_DIR` | ONNX model directory | `runtime` (relative to the working directory) |
| `MYAGENT_SELFREC_WBIN` | rec weights `.wbin` | `<models-dir>/rec_ppocrv4.wbin` |
| `MYAGENT_SELFREC_WGRAPH` | rec graph topology `.wgraph` | `<models-dir>/rec_ppocrv4.wgraph` |
| `MYAGENT_OV_DLL` | `openvino_c.dll` path | `<runtime-dir>/openvino_c.dll` |
| `MYAGENT_OV_MODEL` | ONNX model compiled by OpenVINO | `<models-dir>/ch_PP-OCRv4_rec_infer.onnx` |
| `MYAGENT_DML_DLL` | DirectML build of `onnxruntime.dll` | `<runtime-dir>/dml/onnxruntime/capi/onnxruntime.dll` |
| `MYAGENT_EXPORT_DIR` | EPUB export directory | `exports` (relative to the working directory) |
| `MYAGENT_CACHE_DIR` | intermediate OCR JSON cache | `cache` (relative to the working directory) |
| `MYAGENT_WRITE_ROOTS` | extra writable roots (`os.PathListSeparator` separated) | empty |
| `MYAGENT_READONLY_DIRS` | directories that must never be written (`os.PathListSeparator` separated) | empty |

### Engine and scheduling

| Variable | Purpose | Default |
|---|---|---|
| `MYAGENT_REC_ENGINE` | rec backend: `self` / `ov`; unset means ONNX Runtime | ORT |
| `MYAGENT_REC_ORDER` | batch order: `lpt` / `lpt_asc` / `wdesc` | ascending bucket width |
| `MYAGENT_REC_TOKEN_BUDGET` | cap on tokens per batch (`N×W`) | unlimited |
| `MYAGENT_REC_TOKEN_BUDGET_MIB` | cap on intermediate tensor bytes per batch (MiB) | unlimited |
| `MYAGENT_SELFREC_PARALLEL` | number of engine instances (batch parallelism comes from instances) | 1 |
| `MYAGENT_SELFREC_CPUSETS` | explicit logical CPUs per instance (`;` groups, `,` separated) | auto-detect P-Cores |
| `MYAGENT_SELFREC_QUANT` | quantization mode: `0`=int8 VNNI, `1`=FP32 AVX2 | 0 |
| `MYAGENT_SELFREC_THREADS` | threads per instance | cores assigned to that instance |
| `MYAGENT_OCR_THREADS` | ORT session intra-op threads | 4 |
| `MYAGENT_OCR_WORKERS` | pipeline workers | 4 |
| `MYAGENT_OCR_BATCH` | max rows per rec batch | 64 |
| `MYAGENT_DET_LIMIT` | det input long-side cap | 384 |
| `MYAGENT_OCR_CLS` | set to `1` to enable orientation classification | off |
| `MYAGENT_OCR_DEVICE_PLAN` | `cpu` / `dml` / `hybrid` / `det-dml-rec-cpu` / `det-cpu-rec-dml` | `auto` (`dml` when available) |
| `MYAGENT_ORT_EXEC_MODE` | ORT execution mode (`0`=SEQUENTIAL, `1`=PARALLEL) | 0 |

### Engine debugging

| Variable | Purpose |
|---|---|
| `SI_DEBUG` / `SI_DEBUG_TRACE` / `SI_DEBUG_SHAPES` | engine debug output |
| `SI_PROFILE` / `SI_PROFILE_NODES` | per-operator profiling |
| `SI_NO_FUSION` / `SI_NO_SM_FUSION` / `SI_NO_SE_FUSION` | disable the corresponding fusion for A/B checks |
| `SI_NO_INPLACE` / `SI_NO_DW_REG` | disable in-place write-back / depthwise register accumulation |
| `SI_CHECK_NAN` | check for NaN |

## Measured numbers

Same 3-page PDF, three rec backends (`ocr-json --pages 1-3 --dpi 120`):

| rec backend | lines | `detMs` | `recMs` |
|---|---|---|---|
| ONNX Runtime CPU (default) | 70 | 592.0 | 2203.5 |
| selfinfer FP32 (`MYAGENT_SELFREC_QUANT=1`) | 70 | 565.8 | 2601.1 |
| selfinfer int8 VNNI (`MYAGENT_SELFREC_QUANT=0`) | 70 | 612.6 | 3015.8 |

Line-by-line comparison: selfinfer FP32 matches ONNX Runtime on **70/70 lines**; int8 differs on 13/70 lines
at character level (quantization), so use FP32 when strict equivalence is required.

Full records and whole-book throughput from another revision: [`docs/benchmarks.md`](docs/benchmarks.md).

## Repository layout

```
selfinfer-ocr/
├─ cmd/parser/            # CLI entry (health / ocr-worker / pdf-to-epub / typeset-epub / inspect-onnx / export-weights / self-bench)
├─ internal/
│  ├─ selfinfer/          # ★ in-house inference engine (C++ kernels + Go bindings)
│  ├─ ocr/
│  │  ├─ pipeline/        # OCR pipeline: detection, cropping, batch scheduling, rec scheduling, region rendering
│  │  ├─ scheduler/       # fixed-bucket batch planning + token budget
│  │  ├─ selfrec/         # instance pool for the in-house engine (CPUSETS split)
│  │  ├─ imgproc/         # image processing: DB post-processing, resize, perspective warp, rotation
│  │  ├─ ctc/             # greedy CTC decode + char box mapping
│  │  ├─ geom/            # 2D geometry: quadrilaterals, homography
│  │  └─ layout/          # reading order and page region split
│  ├─ infer/              # pure-Go ONNX parser + .wbin/.wgraph export and loading
│  ├─ ortbridge/          # cgo bridge to ONNX Runtime / DirectML (DLLs loaded at runtime)
│  ├─ ovbridge/           # cgo bridge to OpenVINO with a multi-slot pool
│  ├─ pdfbridge/          # cgo bridge to PDFium
│  ├─ typeset/            # pure-Go typesetter (paragraph rebuild, chapter split, heading levels)
│  ├─ epub/               # pure-Go EPUB3 writer and validator
│  └─ common/             # utilities: atomic write, path guard, error codes, diff
├─ parser/                # separate Go module: dependency-free pure-Go OCR algorithms (geom/ctc/layout/scheduler)
├─ docs/                  # implementation notes
├─ THIRD_PARTY_NOTICES.md
├─ README.md
└─ README.en.md
```

## Third-party components

The external binaries and models required at runtime are listed under [Run](#run); licenses and
redistribution requirements are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
