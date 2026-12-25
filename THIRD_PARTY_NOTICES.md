# 第三方组件

仓库只包含自研代码，不含下列二进制或模型权重的副本。

| 组件 | 用途 | 许可证 |
|---|---|---|
| @microsoft/onnxruntime | det / cls / 默认 rec 后端（`onnxruntime.dll`）；DirectML 发行包提供 GPU 后端 | MIT |
| @microsoft/DirectML | 可选 GPU 后端 | MIT |
| @openvinotoolkit/openvino | 可选 rec 后端（`openvino_c.dll`） | Apache-2.0 |
| @chromium/pdfium | PDF 渲染与原生文字层（`pdfium.dll`） | BSD-3-Clause |
| @PaddlePaddle/PaddleOCR | PP-OCRv4 det / cls / rec 模型 | Apache-2.0 |

需要的模型文件：

| 文件 | 用途 |
|---|---|
| `ch_PP-OCRv4_det_infer.onnx` | 检测 |
| `ch_ppocr_mobile_v2.0_cls_infer.onnx` | 方向分类 |
| `ch_PP-OCRv4_rec_infer.onnx` | 识别 |

`rec_ppocrv4.wbin` / `rec_ppocrv4.wgraph` 由本仓库的 `export-weights` 从上面的 ONNX 模型离线导出，
是模型权重的派生格式，按 Apache-2.0 处理。

三个 cgo 桥都是运行时 `LoadLibrary` 动态加载，编译期不链接 `.lib` / `.a`。

## 再分发

把上述二进制或模型随自己的发行物一起再分发时，需要同时附上对应许可证全文、
标明组件名称、版本与来源，并保留各组件的版权声明。
Apache-2.0 的组件还要求：若修改了原文件需注明修改，并保留上游 NOTICE 文件的内容。
