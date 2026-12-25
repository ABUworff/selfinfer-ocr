# 构建与运行

## 1. 依赖

| 依赖 | 版本要求 | 说明 |
|---|---|---|
| Go | ≥ 1.27 | `go.mod` 声明 `go 1.27`；两个 module 都无第三方 Go 依赖 |
| MinGW-w64 | gcc + g++ | 引擎的 Go 绑定带 `#cgo LDFLAGS: -static -lstdc++`，需要可用的 `libstdc++` 静态库 |
| MSVC 运行时 | — | MinGW 产物依赖系统自带的 `msvcrt.dll` |

运行时还需要（**不在本仓库，需自行获取**）：

- `onnxruntime.dll`（MIT）
- `pdfium.dll`（BSD-3-Clause）
- PP-OCRv4 的三个 ONNX 模型（Apache-2.0）

## 2. 构建

### 2.1 带自研 OCR（需要 C++ 编译器）

```bat
set CC=%MINGW64%\bin\gcc.exe
set CXX=%MINGW64%\bin\g++.exe
set PATH=%MINGW64%\bin;%PATH%

set CGO_ENABLED=1
set GOFLAGS=-mod=mod

go build -trimpath -ldflags "-s -w" -tags ocr -o parser.exe ./cmd/parser
```

### 2.2 纯 Go（不需要编译器）

```bat
set CGO_ENABLED=0
go build -trimpath -o parser.exe ./cmd/parser
```

纯 Go 构建同样不启动 Python、不调用 RapidOCR / OpenCV，
只是没有 cgo 桥（PDFium / ONNX Runtime / OpenVINO / 自研引擎），因此不能做 OCR。

### 2.3 关于 `-trimpath` 与 `-ldflags "-s -w"`

- `-trimpath`：去掉编译时写进二进制的源码绝对路径。
- `-ldflags "-s -w"`：去掉符号表与 DWARF 调试信息。
  不加也能构建，但产物里会带上编译机的**工具链路径**（例如 MinGW 的 include 目录），
  这对公开发布的二进制没有意义。

两个开关都建议保留。

### 2.4 缓存

Go 的构建缓存建议落在与源码分开的目录，例如：

```bat
set GOCACHE=%BUILD_CACHE%\gocache
set GOPATH=%BUILD_CACHE%\gopath
set GOMODCACHE=%BUILD_CACHE%\gomodcache
set GOTMPDIR=%BUILD_CACHE%\gotmp
```

## 3. 校验与测试

```bat
set CGO_ENABLED=1
set PATH=%MINGW64%\bin;%PATH%

:: 静态检查
go vet -tags ocr ./...

:: 单元测试（模型相关的用例在没有模型时自动跳过）
set MYAGENT_MODELS_DIR=<模型目录>
set MYAGENT_RUNTIME_DIR=<运行时目录>
go test -count=1 -tags ocr ./...

:: 纯 Go 算法模块（独立 module，零依赖）
cd parser
go vet ./...
go test -count=1 ./...
```

## 4. 准备运行时文件

```bat
:: 运行时目录
set MYAGENT_RUNTIME_DIR=%RUNTIME_DIR%
:: 模型目录
set MYAGENT_MODELS_DIR=%RUNTIME_DIR%

:: 把 onnxruntime.dll / pdfium.dll / 三个 .onnx 放进 %MYAGENT_RUNTIME_DIR%

:: 导出自研引擎权重（输出到 %MYAGENT_WRITE_ROOTS% 允许的目录）
set MYAGENT_WRITE_ROOTS=%MODELS_DIR%
parser.exe export-weights --model %MYAGENT_MODELS_DIR%\ch_PP-OCRv4_rec_infer.onnx --output %MODELS_DIR%\rec_ppocrv4.wbin

:: 用自研引擎跑
set MYAGENT_REC_ENGINE=self
set MYAGENT_SELFREC_WBIN=%MODELS_DIR%\rec_ppocrv4.wbin
set MYAGENT_SELFREC_WGRAPH=%MODELS_DIR%\rec_ppocrv4.wgraph
parser.exe health
```

## 5. 跑一次 OCR

```bat
parser.exe ocr-json --input book.pdf --output ocr.json --pages 1-3 --dpi 120
```

输出是一行 JSON：

```json
{"ok":true,"result":{"jsonPath":"...","pages":3,"ocrPages":3,"rawLines":70,
 "ocrMs":2203.537,"cacheHit":false,
 "timing":{"renderMs":250.808,"detMs":591.996,"clsMs":0,"recMs":2203.537,"wallMs":2203.537}}}
```

`timing` 里 `renderMs` 是 PDFium 渲染，`detMs` 是检测，
`recMs` 是识别（**包含在 `ocrMs` 里**），`wallMs` 是总墙钟。

## 6. 边界与注意事项

- **只跑逻辑核 0~15**：本机 P-Core 落在 0~15、E-Core 落在 16~31。
  引擎默认只绑定 P-Core（`PCoreMain`），可用 `MYAGENT_SELFREC_CPUSETS` 显式指定。
  不要把 E-Core 编进 `MYAGENT_SELFREC_CPUSETS`。
- **不要用 OpenVINO / Winograd 替代 rec 引擎**：会改变数值语义。
- **不要改 rec 桶宽集合** `{128,192,256,320,480,640}`：这是与基线数值对齐的前提。
- `self-bench --mode gemm` 的线程扫描里包含 E-Core 组，**不要在受限环境跑**。
