# `.wbin` / `.wgraph` 权重格式

两种文件都是**小端、定长头、无 JSON** 的二进制布局，Go 与 C++ 都能零解析地直接读。

由 `parser.exe export-weights` 从 ONNX 模型导出。

```
parser.exe export-weights --model ch_PP-OCRv4_rec_infer.onnx --output rec_ppocrv4.wbin
```

`--graph-output` 可以单独指定 `.wgraph` 的输出路径；默认与 `.wbin` 同名换后缀。

---

## `.wbin`（magic `MWBIN002`）

存放**权重张量**与 CTC 字符表。

```
[8B  magic "MWBIN002"]
[u32 character 字节长度]
[character 字节（UTF-8，\n 分隔）]
[u32 tensor 数量]
每条 tensor：
    [u32 名字字节长度]
    [名字字节]
    [u32 数据类型]
    [u32 维数 ndim]
    [ndim × u64 维度]
    [u64 原始字节长度]
    [原始字节]
```

要点：

- 原始 float32 / int64 小端位流**原样保留**，不损失精度；
- `float16` 的张量在导出时**升精度转成 float32**（`dtype` 同步改为 float），
  避免引擎侧再实现一套半精度解包；
- `character` 字段是 ONNX 模型 metadata 里 `character` 键的原文；
- `constant` 节点产出的张量也会被导出（`ExportWBin` 收集的是「初始权重 + Constant 权重」）。

### 字符表还原

`WBinFile.Classes()` 的规则与 ONNX Runtime 桥完全一致：

```
classes = ["blank"] + split(character, "\n")（逐行去掉尾部 \r） + [" "]
```

对 PP-OCRv4 rec 来说是 6625 类（blank + 6623 字符 + 空格）；
`pipeline.NewRuntime` 会在加载后断言这个数量，不符直接报错。

---

## `.wgraph`（magic `MWGRAPH1`）

存放**图拓扑**：节点顺序、算子类型、输入输出名、属性。

```
[8B  magic "MWGRAPH1"]
[u32 图输入名长度][图输入名字节]
[u32 图输出名长度][图输出名字节]
[u32 节点数量]
每条节点：
    [u32 算子类型长度][算子类型字节]
    [u32 输入数]
        每个输入：[u32 长度][字节]
    [u32 输出数]
        每个输出：[u32 长度][字节]
    [u32 属性数]
        每个属性：
            [u32 属性名长度][属性名字节]
            [u32 值类型]   // 1 = float, 2 = int, 3 = ints, 4 = floats
            // 1: [u32 2][u32 float32 位模式]
            // 2: [u32 1][u64 int64]
            // 3: [u32 3][u32 元素个数][元素个数 × u64]
            // 4: [u32 4][u32 元素个数][元素个数 × u32 float32 位模式]
```

要点：

- `Constant` 节点**不写进 `.wgraph`**——它们的张量已经在 `.wbin` 里；
- 属性里的 **tensor** 类型（`a.T != nil`）**不导出**，只保留标量属性；
- 节点顺序即 ONNX 图里的拓扑顺序，引擎按这个顺序解释执行。

---

## 为什么不用 ONNX Runtime 直接加载

自研引擎要拿到的是「权重 + 拓扑」这两样最朴素的东西，而不是 ONNX 的完整语义
（算子集、属性、shape 推导、优化器、EP 机制）。
拆成两个定长头的二进制之后：

- 引擎的加载路径是「读文件 → 建张量表 → 建节点表」，没有 protobuf 解析、没有 shape 推导；
- 加载耗时与内存占用都比 ONNX Runtime 小；
- 格式是本仓库自己的，可以独立演进（换格式版本号即可：`MWBIN002` → `MWBIN003`）。

代价是：`.wbin` / `.wgraph` **只能由本仓库的导出器产出**，
第三方工具没法直接生成；换模型需要重新导出。

## 导出器的写入白名单

`export-weights` 与 `internal/infer` 的导出函数都受写入白名单约束：

- `MYAGENT_WRITE_ROOTS`（`os.PathListSeparator` 分隔）配置允许写入的根目录；
  **未配置时不额外限制**（只受只读目录约束）；
- `MYAGENT_READONLY_DIRS`（同样分隔）配置的目录永远拒绝写入。

这组环境变量同时作用于流水线里的其他写操作（`common.GuardWritePath`）。