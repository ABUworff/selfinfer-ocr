# 第三方组件声明（THIRD_PARTY NOTICES）

本仓库**只包含自研代码**。

> **仓库里不含任何下列二进制、模型权重或它们的副本。**
> 下面的组件需要在部署时自行获取，并遵守各自许可证。

---

## 运行时依赖

### ONNX Runtime（CPU）

- **用途**：默认的 rec 后端；同时负责 det 与可选的方向分类（cls）。
- **许可证**：MIT License。
- **获取**：<https://github.com/microsoft/onnxruntime>（发布页提供 Windows 预编译包）。
- **加载方式**：运行时由 `internal/ortbridge` 用 `LoadLibrary` 动态加载 `onnxruntime.dll`，
  **编译期不链接 `.lib` / `.a`**，因此仓库不需要携带它的导入库。

### ONNX Runtime DirectML

- **用途**：可选的 GPU 后端（`MYAGENT_OCR_DEVICE_PLAN=dml` / `hybrid` 等）。
- **许可证**：MIT License。
- **获取**：<https://github.com/microsoft/onnxruntime>（DirectML 发布包）。
- **说明**：DirectML 版与 CPU 版按**不同绝对路径独立加载**，两者的 API 版本也不同，
  不能互相替换。

### OpenVINO

- **用途**：可选的 rec 后端（`MYAGENT_REC_ENGINE=ov`），按宽度桶编译多份 compiled model，
  每份开多个推理槽并发。
- **许可证**：Apache License 2.0。
- **获取**：<https://github.com/openvinotoolkit/openvino>（发行包含 `openvino_c.dll`）。
- **加载方式**：同样由 `internal/ovbridge` 在运行时动态加载 `openvino_c.dll`。

### PDFium

- **用途**：PDF 渲染与原生文字层提取。
- **许可证**：BSD 3-Clause License。
- **获取**：<https://github.com/chromium/pdfium>（或通过各发行版的 Python wheel 分发）。
- **加载方式**：运行时由 `internal/pdfbridge` 动态加载 `pdfium.dll`。

## 模型

### PP-OCRv4（PaddleOCR）

- **用途**：文本检测（det）、方向分类（cls）、文本识别（rec）。
- **许可证**：Apache License 2.0。
- **获取**：<https://github.com/PaddlePaddle/PaddleOCR>。
- **需要的模型文件**：

  | 文件 | 用途 |
  |---|---|
  | `ch_PP-OCRv4_det_infer.onnx` | 检测 |
  | `ch_ppocr_mobile_v2.0_cls_infer.onnx` | 方向分类 |
  | `ch_PP-OCRv4_rec_infer.onnx` | 识别 |

- **自研引擎权重**：`.wbin` / `.wgraph` 由本仓库的 `export-weights` 从上面的 ONNX 模型离线导出，
  **是模型权重的派生格式，同样受上游 Apache-2.0 约束，一并按 Apache-2.0 处理**。
  仓库里不含这些文件。

---

## 本仓库自身

自研代码部分（`internal/selfinfer` 的 C++ 内核、`internal/ocr` 的 Go 流水线、
`internal/typeset` / `internal/epub` 的排版器、`internal/infer` 的格式与导出器、
`cmd/parser` 的入口）的授权由仓库所有者另行指定 ——
**本仓库当前未附带 LICENSE 文件**，发布前需要补上。

## 第三方组件的再分发

如果你把上述二进制或模型**随自己的发行物一起再分发**，
必须同时：

1. 附上对应许可证的全文副本；
2. 在发行说明里标明组件名称、版本与来源；
3. 保留各组件版权声明。

Apache-2.0 的组件（OpenVINO、PP-OCRv4）还要求：若修改了原文件需注明修改、
并保留 NOTICE 文件的内容（若上游提供了 NOTICE）。