package infer

import (
	"encoding/binary"
	"errors"
	"math"
)

type NodeTrace struct {
	Index    int      `json:"index"`
	Op       string   `json:"op"`
	OutShape []int64  `json:"outShape"`
	Flops    float64  `json:"flops"` // 乘加按 2 FLOPs 计，纯激活/搬运按元素操作数估算
}

type TraceSummary struct {
	InputShape  []int64          `json:"inputShape"`
	OutputShape []int64          `json:"outputShape"`
	TotalFlops  float64          `json:"totalFlops"`
	ByOp       map[string]float64 `json:"byOp"`
	Nodes      []NodeTrace      `json:"nodes"`
}

func tensorInt64s(t *TensorInfo) []int64 {
	if t == nil {
		return nil
	}
	n := elemCount(t.Dims)
	out := make([]int64, 0, n)
	for i := 0; i < n; i++ {
		switch t.DataType {
		case onnxDataTypeInt64:
			if (i+1)*8 <= len(t.Raw) {
				out = append(out, int64(binary.LittleEndian.Uint64(t.Raw[i*8:])))
			}
		case onnxDataTypeInt32:
			if (i+1)*4 <= len(t.Raw) {
				out = append(out, int64(int32(binary.LittleEndian.Uint32(t.Raw[i*4:]))))
			}
		case onnxDataTypeFloat:
			if (i+1)*4 <= len(t.Raw) {
				out = append(out, int64(math.Float32frombits(binary.LittleEndian.Uint32(t.Raw[i*4:]))))
			}
		}
	}
	return out
}

func normAxis(a, rank int) int {
	if a < 0 {
		return a + rank
	}
	return a
}

func prodShape(s []int64) int64 {
	p := int64(1)
	for _, d := range s {
		p *= d
	}
	return p
}

// TraceShapes 对 PP-OCRv4 rec 用到的算子做静态形状推演与 FLOPs 统计（按节点顺序拓扑执行）。
func TraceShapes(m *Model, inputShape []int64) (*TraceSummary, error) {
	shapes := map[string][]int64{}
	ints := map[string][]int64{}
	for k, t := range m.AllWeights() {
		shapes[k] = append([]int64(nil), t.Dims...)
		ints[k] = tensorInt64s(t)
	}
	shapes[m.Graph.Inputs[0].Name] = append([]int64(nil), inputShape...)

	res := &TraceSummary{InputShape: inputShape, ByOp: map[string]float64{}}

	getInts := func(name string) []int64 { return ints[name] }

	for idx, n := range m.Graph.Nodes {
		if n.OpType == "Constant" {
			for _, a := range n.Attributes {
				if a.Name == "value" && a.T != nil && len(n.Outputs) > 0 {
					shapes[n.Outputs[0]] = append([]int64(nil), a.T.Dims...)
					ints[n.Outputs[0]] = tensorInt64s(a.T)
				}
			}
			continue
		}
		in0 := func() []int64 {
			if len(n.Inputs) == 0 {
				return nil
			}
			return shapes[n.Inputs[0]]
		}
		var out []int64
		var flops float64
		switch n.OpType {
		case "Conv":
			x := in0()
			w := shapes[n.Inputs[1]]
			N, C, H, W := x[0], x[1], x[2], x[3]
			_ = C
			M := w[0]
			kh, kw := w[2], w[3]
			st := n.AttrInts("strides")
			pads := n.AttrInts("pads")
			sh, sw := int64(1), int64(1)
			if len(st) >= 2 {
				sh, sw = st[0], st[1]
			}
			p0, p1, p2, p3 := int64(0), int64(0), int64(0), int64(0)
			if len(pads) == 4 {
				p0, p1, p2, p3 = pads[0], pads[1], pads[2], pads[3]
			}
			group := n.AttrInt("group", 1)
			oh := (H + p0 + p2 - kh)/sh + 1
			ow := (W + p1 + p3 - kw)/sw + 1
			out = []int64{N, M, oh, ow}
			flops = 2 * float64(N*M*oh*ow*(kh*kw*(C/group)))
		case "BatchNormalization":
			out = append([]int64(nil), in0()...)
			flops = 4 * float64(prodShape(out))
		case "GlobalAveragePool":
			x := in0()
			out = []int64{x[0], x[1], 1, 1}
			flops = float64(x[0] * x[1] * x[2] * x[3])
		case "AveragePool":
			x := in0()
			ks := n.AttrInts("kernel_shape")
			st := n.AttrInts("strides")
			pads := n.AttrInts("pads")
			kh, kw := ks[0], ks[1]
			sh, sw := st[0], st[1]
			var p0, p1 int64
			if len(pads) == 4 {
				p0, p1 = pads[0], pads[1]
			}
			out = []int64{x[0], x[1], (x[2] + 2*p0 - kh)/sh + 1, (x[3] + 2*p1 - kw)/sw + 1}
		case "MatMul":
			a := shapes[n.Inputs[0]]
			b := shapes[n.Inputs[1]]
			if len(a) == 2 && len(b) == 2 {
				out = []int64{a[0], b[1]}
			} else if len(b) == 2 {
				out = append([]int64(nil), a[:len(a)-1]...)
				out = append(out, b[1])
			} else {
				out = append([]int64(nil), a[:len(a)-1]...)
				out = append(out, b[len(b)-1])
			}
			mDim, kDim, nDim := a[len(a)-2], a[len(a)-1], b[len(b)-1]
			var batch int64 = 1
			if len(a) > 2 {
				batch = prodShape(a[:len(a)-2])
			}
			if len(b) > 2 {
				bb := prodShape(b[:len(b)-2])
				if bb > batch {
					batch = bb
				}
			}
			flops = 2 * float64(batch*mDim*nDim*kDim)
		case "Softmax":
			out = append([]int64(nil), in0()...)
			flops = 5 * float64(prodShape(out))
		case "Add", "Sub", "Mul", "Div":
			a := in0()
			b := shapes[n.Inputs[1]]
			// 简化广播：取较高维并逐维取 max
			rank := len(a)
			if len(b) > rank {
				rank = len(b)
			}
			out = make([]int64, rank)
			for i := 0; i < rank; i++ {
				da, db := int64(1), int64(1)
				if i >= rank-len(a) {
					da = a[i-(rank-len(a))]
				}
				if i >= rank-len(b) {
					db = b[i-(rank-len(b))]
				}
				if da == 1 {
					out[i] = db
				} else {
					out[i] = da
				}
			}
			flops = float64(prodShape(out))
		case "Clip", "Relu", "Sigmoid", "HardSigmoid", "Sqrt", "Squeeze":
			out = append([]int64(nil), in0()...)
			if n.OpType == "Squeeze" {
				axes := n.AttrInts("axes")
				src := append([]int64(nil), out...)
				out = out[:0]
				for i, d := range src {
					drop := false
					for _, ax := range axes {
						if normAxis(int(ax), len(src)) == i {
							drop = true
						}
					}
					if !drop {
						out = append(out, d)
					}
				}
			}
		case "Pow":
			out = append([]int64(nil), in0()...)
		case "ReduceMean":
			src := in0()
			axes := n.AttrInts("axes")
			keep := n.AttrInt("keepdims", 1) == 1
			rank := len(src)
			axisSet := map[int]bool{}
			for _, ax := range axes {
				axisSet[normAxis(int(ax), rank)] = true
			}
			for i := 0; i < rank; i++ {
				if axisSet[i] {
					if keep {
						out = append(out, 1)
					}
				} else {
					out = append(out, src[i])
				}
			}
			flops = float64(prodShape(src))
		case "Transpose":
			src := in0()
			perm := n.AttrInts("perm")
			out = make([]int64, len(src))
			for i, p := range perm {
				out[i] = src[p]
			}
		case "Reshape":
			shapeInts := getInts(n.Inputs[1])
			src := in0()
			out = make([]int64, len(shapeInts))
			copy(out, shapeInts)
			neg := -1
			total := int64(1)
			for i, d := range out {
				if d == -1 {
					neg = i
				} else if d == 0 && i < len(src) {
					out[i] = src[i]
					total *= out[i]
				} else {
					total *= d
				}
			}
			if neg >= 0 {
				out[neg] = prodShape(src) / total
			}
		case "Concat":
			axis := int(n.AttrInt("axis", 0))
			first := in0()
			out = append([]int64(nil), first...)
			for i := 1; i < len(n.Inputs); i++ {
				s := shapes[n.Inputs[i]]
				out[axis] += s[axis]
			}
			// 1D shape 向量拼接时同步维护整数内容，供下游 Reshape 使用
			if len(out) == 1 && out[0] > 0 {
				var merged []int64
				allOK := true
				for _, inName := range n.Inputs {
					if iv, ok := ints[inName]; ok {
						merged = append(merged, iv...)
					} else {
						allOK = false
					}
				}
				if allOK && int64(len(merged)) == out[0] {
					ints[n.Outputs[0]] = merged
				}
			}
		case "Slice":
			src := in0()
			starts := getInts(n.Inputs[1])
			ends := getInts(n.Inputs[2])
			var ax []int64
			if len(n.Inputs) > 3 {
				ax = getInts(n.Inputs[3])
			} else {
				for i := range starts {
					ax = append(ax, int64(i))
				}
			}
			out = append([]int64(nil), src...)
			for i := range starts {
				a := normAxis(int(ax[i]), len(src))
				st, en := starts[i], ends[i]
				if st < 0 {
					st += src[a]
				}
				if en < 0 || en > src[a] {
					en = src[a]
				}
				if en < st {
					en = st
				}
				out[a] = en - st
			}
			if iv, ok := ints[n.Inputs[0]]; ok && len(out) == 1 {
				// 保持切片结果的小整数向量内容（供 Reshape 使用）
				starts0, ends0 := starts[0], ends[0]
				if starts0 < 0 {
					starts0 += int64(len(iv))
				}
				if ends0 < 0 || ends0 > int64(len(iv)) {
					ends0 = int64(len(iv))
				}
				ints[n.Outputs[0]] = iv[starts0:ends0]
			}
		case "Shape":
			s := in0()
			out = []int64{int64(len(s))}
			ints[n.Outputs[0]] = append([]int64(nil), s...)
		case "Cast":
			src := in0()
			out = append([]int64(nil), src...)
			if iv, ok := ints[n.Inputs[0]]; ok {
				ints[n.Outputs[0]] = append([]int64(nil), iv...)
			}
		default:
			return nil, errors.New("TraceShapes 未实现算子：" + n.OpType)
		}
		for _, o := range n.Outputs {
			shapes[o] = out
		}
		res.TotalFlops += flops
		res.ByOp[n.OpType] += flops
		res.Nodes = append(res.Nodes, NodeTrace{Index: idx, Op: n.OpType, OutShape: out, Flops: flops})
	}
	if len(m.Graph.Outputs) > 0 {
		res.OutputShape = shapes[m.Graph.Outputs[0].Name]
	}
	return res, nil
}
