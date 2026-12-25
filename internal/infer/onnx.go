package infer

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

// 本文件实现零第三方依赖的 ONNX protobuf wire format 只读解析。
// 字段编号依据 ONNX 官方 onnx.proto3（https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3）：
// ModelProto: ir_version=1, producer_name=2, graph=7, opset_import=8, metadata_props=14；
// GraphProto: node=1, name=2, initializer=5, input=11, output=12；
// NodeProto: input=1, output=2, name=3, op_type=4, attribute=5, domain=7；
// TensorProto: dims=1, data_type=2, float_data=4, int32_data=5, int64_data=7, name=8, raw_data=9；
// AttributeProto: name=1, f=2, i=3, s=4, floats=7, ints=8, type=20。

const (
	onnxDataTypeFloat  = 1
	onnxDataTypeInt8   = 3
	onnxDataTypeInt32  = 6
	onnxDataTypeInt64  = 7
	onnxDataTypeFloat16 = 10
)

type TensorInfo struct {
	Name     string
	DataType int
	Dims     []int64
	Raw      []byte // little-endian raw bytes (float32/float16/int64/int8 decoded into canonical)
}

type Attribute struct {
	Name   string
	Type   int64
	F      float32
	I      int64
	S      []byte
	T      *TensorInfo
	Ints   []int64
	Floats []float32
}

type Node struct {
	Name       string
	OpType     string
	Inputs     []string
	Outputs    []string
	Attributes []Attribute
}

func (n Node) AttrInt(name string, def int64) int64 {
	for _, a := range n.Attributes {
		if a.Name == name {
			return a.I
		}
	}
	return def
}

func (n Node) AttrInts(name string) []int64 {
	for _, a := range n.Attributes {
		if a.Name == name {
			return a.Ints
		}
	}
	return nil
}

func (n Node) AttrFloat(name string, def float32) float32 {
	for _, a := range n.Attributes {
		if a.Name == name {
			return a.F
		}
	}
	return def
}

func (n Node) AttrString(name string, def string) string {
	for _, a := range n.Attributes {
		if a.Name == name {
			return string(a.S)
		}
	}
	return def
}

type ValueInfo struct {
	Name     string
	ElemType int
	Dims     []int64
	DimParam []string
}

type Graph struct {
	Name          string
	Nodes         []Node
	Initializers  map[string]*TensorInfo
	Inputs        []ValueInfo
	Outputs       []ValueInfo
}

type Model struct {
	IRVersion    int64
	OpsetVersion int64
	Producer     string
	Metadata     map[string]string
	Graph        Graph
}

type pbField struct {
	Num  int
	Wire int
	Var  uint64
	Bytes []byte
}

func readVarint(b []byte, pos *int) (uint64, error) {
	var v uint64
	for shift := 0; shift < 64; shift += 7 {
		if *pos >= len(b) {
			return 0, errors.New("varint 越界")
		}
		c := b[*pos]
		*pos++
		v |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return v, nil
		}
	}
	return 0, errors.New("varint 过长")
}

func parseFields(b []byte) ([]pbField, error) {
	pos := 0
	var out []pbField
	for pos < len(b) {
		tag, err := readVarint(b, &pos)
		if err != nil {
			return nil, err
		}
		f := pbField{Num: int(tag >> 3), Wire: int(tag & 7)}
		switch f.Wire {
		case 0:
			v, err := readVarint(b, &pos)
			if err != nil {
				return nil, err
			}
			f.Var = v
		case 1:
			if pos+8 > len(b) {
				return nil, errors.New("fixed64 越界")
			}
			f.Bytes = b[pos : pos+8]
			pos += 8
		case 2:
			n, err := readVarint(b, &pos)
			if err != nil || n > uint64(len(b)-pos) {
				return nil, errors.New("len 字段越界")
			}
			f.Bytes = b[pos : pos+int(n)]
			pos += int(n)
		case 5:
			if pos+4 > len(b) {
				return nil, errors.New("fixed32 越界")
			}
			f.Bytes = b[pos : pos+4]
			pos += 4
		default:
			return nil, fmt.Errorf("不支持的 wire type %d", f.Wire)
		}
		out = append(out, f)
	}
	return out, nil
}

func parseIntList(fs []pbField, fieldNum int) []int64 {
	var out []int64
	for _, f := range fs {
		if f.Num != fieldNum {
			continue
		}
		if f.Wire == 0 {
			out = append(out, int64(f.Var))
		} else if f.Wire == 2 {
			pos := 0
			for pos < len(f.Bytes) {
				v, err := readVarint(f.Bytes, &pos)
				if err != nil {
					break
				}
				out = append(out, int64(v))
			}
		}
	}
	return out
}

func parseFloatList(fs []pbField, fieldNum int) []float32 {
	var out []float32
	for _, f := range fs {
		if f.Num != fieldNum {
			continue
		}
		if f.Wire == 5 {
			out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(f.Bytes)))
		} else if f.Wire == 2 {
			for p := 0; p+4 <= len(f.Bytes); p += 4 {
				out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(f.Bytes[p:p+4])))
			}
		}
	}
	return out
}

func parseTensor(b []byte) (*TensorInfo, error) {
	fs, err := parseFields(b)
	if err != nil {
		return nil, err
	}
	t := &TensorInfo{DataType: -1}
	for _, f := range fs {
		switch f.Num {
		case 8:
			if f.Wire == 2 {
				t.Name = string(f.Bytes)
			}
		case 2:
			if f.Wire == 0 {
				t.DataType = int(f.Var)
			}
		case 9:
			if f.Wire == 2 {
				t.Raw = append([]byte(nil), f.Bytes...)
			}
		}
	}
	t.Dims = parseIntList(fs, 1)
	if len(t.Raw) == 0 {
		// 兼容 typed_data 编码（float_data / int64_data / int32_data）
		switch t.DataType {
		case onnxDataTypeFloat:
			fl := parseFloatList(fs, 4)
			t.Raw = make([]byte, 4*len(fl))
			for i, v := range fl {
				binary.LittleEndian.PutUint32(t.Raw[i*4:], math.Float32bits(v))
			}
		case onnxDataTypeInt64:
			iv := parseIntList(fs, 7)
			t.Raw = make([]byte, 8*len(iv))
			for i, v := range iv {
				binary.LittleEndian.PutUint64(t.Raw[i*8:], uint64(v))
			}
		case onnxDataTypeInt32:
			iv := parseIntList(fs, 5)
			t.Raw = make([]byte, 4*len(iv))
			for i, v := range iv {
				binary.LittleEndian.PutUint32(t.Raw[i*4:], uint32(v))
			}
		}
	}
	return t, nil
}

func (t *TensorInfo) Float32s() []float32 {
	n := elemCount(t.Dims)
	out := make([]float32, n)
	switch t.DataType {
	case onnxDataTypeFloat:
		for i := 0; i < n && (i+1)*4 <= len(t.Raw); i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.Raw[i*4:]))
		}
	case onnxDataTypeFloat16:
		for i := 0; i < n && i*2+2 <= len(t.Raw); i++ {
			u := binary.LittleEndian.Uint16(t.Raw[i*2:])
			out[i] = float16To32(u)
		}
	}
	return out
}

func float16To32(u uint16) float32 {
	sign := uint32(u&0x8000) << 16
	exp := uint32((u >> 10) & 0x1f)
	frac := uint32(u & 0x3ff)
	var f uint32
	if exp == 0 {
		if frac == 0 {
			f = sign
		} else {
			for frac&0x400 == 0 {
				frac <<= 1
				exp--
			}
			exp++
			frac &= 0x3ff
			f = sign | ((exp + 112) << 23) | (frac << 13)
		}
	} else if exp == 31 {
		f = sign | 0x7f800000 | (frac << 13)
	} else {
		f = sign | ((exp + 112) << 23) | (frac << 13)
	}
	return math.Float32frombits(f)
}

func elemCount(dims []int64) int {
	n := 1
	for _, d := range dims {
		if d <= 0 {
			return 0
		}
		n *= int(d)
	}
	return n
}

func parseAttribute(b []byte) (Attribute, error) {
	fs, err := parseFields(b)
	if err != nil {
		return Attribute{}, err
	}
	a := Attribute{Type: -1}
	for _, f := range fs {
		switch f.Num {
		case 1:
			if f.Wire == 2 {
				a.Name = string(f.Bytes)
			}
		case 20:
			if f.Wire == 0 {
				a.Type = int64(f.Var)
			}
		case 2:
			if f.Wire == 5 {
				a.F = math.Float32frombits(binary.LittleEndian.Uint32(f.Bytes))
			}
		case 3:
			if f.Wire == 0 {
				a.I = int64(f.Var)
			}
		case 4:
			if f.Wire == 2 {
				a.S = append([]byte(nil), f.Bytes...)
			}
		case 5:
			if f.Wire == 2 {
				t, err := parseTensor(f.Bytes)
				if err == nil {
					a.T = t
				}
			}
		}
	}
	a.Ints = parseIntList(fs, 8)
	a.Floats = parseFloatList(fs, 7)
	return a, nil
}

func parseNode(b []byte) (Node, error) {
	fs, err := parseFields(b)
	if err != nil {
		return Node{}, err
	}
	var n Node
	for _, f := range fs {
		if f.Wire != 2 {
			continue
		}
		switch f.Num {
		case 1:
			n.Inputs = append(n.Inputs, string(f.Bytes))
		case 2:
			n.Outputs = append(n.Outputs, string(f.Bytes))
		case 3:
			n.Name = string(f.Bytes)
		case 4:
			n.OpType = string(f.Bytes)
		case 5:
			a, err := parseAttribute(f.Bytes)
			if err == nil {
				n.Attributes = append(n.Attributes, a)
			}
		}
	}
	return n, nil
}

func parseValueInfo(b []byte) ValueInfo {
	fs, _ := parseFields(b)
	var vi ValueInfo
	for _, f := range fs {
		if f.Wire != 2 {
			continue
		}
		if f.Num == 1 {
			vi.Name = string(f.Bytes)
		} else if f.Num == 2 {
			tfs, err := parseFields(f.Bytes)
			if err != nil {
				continue
			}
			for _, tf := range tfs {
				if tf.Num == 1 && tf.Wire == 2 { // tensor_type
					ttfs, err := parseFields(tf.Bytes)
					if err != nil {
						continue
					}
					for _, ttf := range ttfs {
						if ttf.Num == 1 && ttf.Wire == 0 {
							vi.ElemType = int(ttf.Var)
						} else if ttf.Num == 2 && ttf.Wire == 2 {
							sfs, err := parseFields(ttf.Bytes)
							if err != nil {
								continue
							}
							for _, sf := range sfs {
								if sf.Num == 1 && sf.Wire == 2 {
									dfs, err := parseFields(sf.Bytes)
									if err != nil {
										continue
									}
									dimVal := int64(-1)
									dimStr := ""
									for _, df := range dfs {
										if df.Num == 1 && df.Wire == 0 {
											dimVal = int64(df.Var)
										} else if df.Num == 2 && df.Wire == 2 {
											dimStr = string(df.Bytes)
										}
									}
									vi.Dims = append(vi.Dims, dimVal)
									vi.DimParam = append(vi.DimParam, dimStr)
								}
							}
						}
					}
				}
			}
		}
	}
	return vi
}

func parseGraph(b []byte) (Graph, error) {
	fs, err := parseFields(b)
	if err != nil {
		return Graph{}, err
	}
	g := Graph{Initializers: map[string]*TensorInfo{}}
	for _, f := range fs {
		if f.Wire != 2 {
			continue
		}
		switch f.Num {
		case 1:
			n, err := parseNode(f.Bytes)
			if err != nil {
				return g, err
			}
			g.Nodes = append(g.Nodes, n)
		case 2:
			g.Name = string(f.Bytes)
		case 5:
			t, err := parseTensor(f.Bytes)
			if err != nil {
				return g, err
			}
			g.Initializers[t.Name] = t
		case 11:
			g.Inputs = append(g.Inputs, parseValueInfo(f.Bytes))
		case 12:
			g.Outputs = append(g.Outputs, parseValueInfo(f.Bytes))
		}
	}
	return g, nil
}

// LoadONNX 只读加载并解析 ONNX 模型（纯 Go，不加载 onnxruntime）。
func LoadONNX(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	fs, err := parseFields(b)
	if err != nil {
		return nil, fmt.Errorf("ONNX protobuf 解析失败：%w", err)
	}
	m := &Model{Metadata: map[string]string{}}
	for _, f := range fs {
		if f.Wire != 2 {
			if f.Num == 1 && f.Wire == 0 {
				m.IRVersion = int64(f.Var)
			}
			continue
		}
		switch f.Num {
		case 8:
			of, err := parseFields(f.Bytes)
			if err == nil {
				for _, o := range of {
					if o.Num == 2 && o.Wire == 0 {
						m.OpsetVersion = int64(o.Var)
					}
				}
			}
		case 2:
			m.Producer = string(f.Bytes)
		case 7:
			g, err := parseGraph(f.Bytes)
			if err != nil {
				return nil, err
			}
			m.Graph = g
		case 14:
			kf, err := parseFields(f.Bytes)
			if err != nil {
				continue
			}
			var k, v string
			for _, e := range kf {
				if e.Num == 1 && e.Wire == 2 {
					k = string(e.Bytes)
				} else if e.Num == 2 && e.Wire == 2 {
					v = string(e.Bytes)
				}
			}
			if k != "" {
				m.Metadata[k] = v
			}
		}
	}
	return m, nil
}

// CharactersFromMetadata 与 ortbridge 一致的规则构造 6625 类 CTC 类别表：
// index 0 = "blank"，metadata["character"] 按 \n 切分（仅去 \r），末尾追加 " "。
func (m *Model) CharactersFromMetadata() ([]string, error) {
	raw, ok := m.Metadata["character"]
	if !ok {
		return nil, errors.New("模型 metadata 缺少 character 字典")
	}
	lines := strings.Split(raw, "\n")
	// 若原始字典以换行结尾，Split 末尾会多一个空串；ortbridge 行为是直接全部 append，
	// 先按原始行为统计再核对 6625。
	classes := make([]string, 0, len(lines)+2)
	classes = append(classes, "blank")
	for _, l := range lines {
		classes = append(classes, strings.TrimSuffix(l, "\r"))
	}
	classes = append(classes, " ")
	return classes, nil
}

type OpCount struct {
	OpType string `json:"opType"`
	Count  int    `json:"count"`
}

func (m *Model) OpSummary() []OpCount {
	cnt := map[string]int{}
	for _, n := range m.Graph.Nodes {
		cnt[n.OpType]++
	}
	out := make([]OpCount, 0, len(cnt))
	for k, v := range cnt {
		out = append(out, OpCount{OpType: k, Count: v})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].OpType < out[j].OpType })
	return out
}

// AllWeights 汇总 graph initializer 与 Constant 节点中的权重张量（key = 张量输出名）。
func (m *Model) AllWeights() map[string]*TensorInfo {
	out := make(map[string]*TensorInfo, len(m.Graph.Initializers)+len(m.Graph.Nodes))
	for k, v := range m.Graph.Initializers {
		out[k] = v
	}
	for _, n := range m.Graph.Nodes {
		if n.OpType != "Constant" || len(n.Outputs) == 0 {
			continue
		}
		for _, a := range n.Attributes {
			if a.Name == "value" && a.T != nil {
				t := *a.T
				if t.Name == "" {
					t.Name = n.Outputs[0]
				}
				out[n.Outputs[0]] = &t
			}
		}
	}
	return out
}

// SortedInitializerNames 返回排序后的权重名列表，便于确定性导出。
func (m *Model) SortedInitializerNames() []string {
	names := make([]string, 0, len(m.Graph.Initializers))
	for k := range m.Graph.Initializers {
		names = append(names, k)
	}
	sort.Strings(names)
	return names
}
