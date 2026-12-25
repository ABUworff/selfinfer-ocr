package infer

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"sort"
	"strings"

	"selfinfer-ocr/internal/common"
)

// .wbin 纯二进制布局（MWBIN002），Go 与 C++ 均可零 JSON 解析：
// [8B magic][u32 charLen][charBytes][u32 tensorCount]
// 每 tensor: [u32 nameLen][name][u32 dataType][u32 ndim][ndim*i64 dims][u64 rawLen][raw]
// 原始 float32/int64 小端位流原样保留，不损失精度。

const wbinMagic = "MWBIN002"
const wgraphMagic = "MWGRAPH1"

// guardWhitelistWrite 复用 common.GuardExportWrite：写入白名单与只读目录均由环境变量配置。
func guardWhitelistWrite(target string) error {
	return common.GuardExportWrite(target)
}

func putU32(b *bytes.Buffer, v uint32) {
	var tmp [4]byte
	binary.LittleEndian.PutUint32(tmp[:], v)
	b.Write(tmp[:])
}

func putU64(b *bytes.Buffer, v uint64) {
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], v)
	b.Write(tmp[:])
}

func putStr(b *bytes.Buffer, s string) {
	putU32(b, uint32(len(s)))
	b.WriteString(s)
}

type WBinTensorMeta struct {
	Name     string
	DataType int
	Dims     []int64
}

type WBinFile struct {
	Character string
	Tensors   map[string]*TensorInfo
	Order     []WBinTensorMeta
}

// ExportWBin 导出全部初始权重与 Constant 权重 + character 字典到 .wbin。
func ExportWBin(outPath string, m *Model, classes []string) (int, int64, error) {
	if err := guardWhitelistWrite(outPath); err != nil {
		return 0, 0, err
	}
	weights := m.AllWeights()
	names := make([]string, 0, len(weights))
	for k := range weights {
		names = append(names, k)
	}
	sort.Strings(names)

	var buf bytes.Buffer
	buf.WriteString(wbinMagic)
	putStr(&buf, m.Metadata["character"])
	putU32(&buf, uint32(len(names)))
	for _, name := range names {
		t := weights[name]
		raw := t.Raw
		dt := t.DataType
		if dt == onnxDataTypeFloat16 {
			f32 := t.Float32s()
			raw = make([]byte, 4*len(f32))
			for i, v := range f32 {
				binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
			}
			dt = onnxDataTypeFloat
		}
		putStr(&buf, name)
		putU32(&buf, uint32(dt))
		putU32(&buf, uint32(len(t.Dims)))
		for _, d := range t.Dims {
			putU64(&buf, uint64(d))
		}
		putU64(&buf, uint64(len(raw)))
		buf.Write(raw)
	}
	if err := common.AtomicWrite(outPath, buf.Bytes()); err != nil {
		return 0, 0, err
	}
	return len(names), int64(buf.Len()), nil
}

func LoadWBin(path string) (*WBinFile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	pos := 0
	readN := func(n int) ([]byte, error) {
		if n < 0 || pos+n > len(b) {
			return nil, io.ErrUnexpectedEOF
		}
		s := b[pos : pos+n]
		pos += n
		return s, nil
	}
	u32 := func() (uint32, error) {
		s, err := readN(4)
		if err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint32(s), nil
	}
	u64 := func() (uint64, error) {
		s, err := readN(8)
		if err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint64(s), nil
	}
	readStr := func() (string, error) {
		n, err := u32()
		if err != nil {
			return "", err
		}
		s, err := readN(int(n))
		return string(s), err
	}
	if len(b) < 8 || string(b[:8]) != wbinMagic {
		return nil, errors.New("无效的 .wbin magic")
	}
	pos = 8
	charRaw, err := readStr()
	if err != nil {
		return nil, err
	}
	nt, err := u32()
	if err != nil {
		return nil, err
	}
	out := &WBinFile{Character: charRaw, Tensors: map[string]*TensorInfo{}}
	for i := 0; i < int(nt); i++ {
		name, err := readStr()
		if err != nil {
			return nil, err
		}
		dt32, err := u32()
		if err != nil {
			return nil, err
		}
		nd, err := u32()
		if err != nil {
			return nil, err
		}
		dims := make([]int64, nd)
		for j := range dims {
			v, err := u64()
			if err != nil {
				return nil, err
			}
			dims[j] = int64(v)
		}
		rl, err := u64()
		if err != nil {
			return nil, err
		}
		raw, err := readN(int(rl))
		if err != nil {
			return nil, err
		}
		cp := append([]byte(nil), raw...)
		out.Tensors[name] = &TensorInfo{Name: name, DataType: int(dt32), Dims: dims, Raw: cp}
		out.Order = append(out.Order, WBinTensorMeta{Name: name, DataType: int(dt32), Dims: dims})
	}
	return out, nil
}

// Classes 按与 ortbridge 完全一致的规则还原 CTC 类别表。
func (w *WBinFile) Classes() []string {
	if w.Character == "" {
		return nil
	}
	lines := strings.Split(w.Character, "\n")
	classes := make([]string, 0, len(lines)+2)
	classes = append(classes, "blank")
	for _, l := range lines {
		classes = append(classes, strings.TrimSuffix(l, "\r"))
	}
	classes = append(classes, " ")
	return classes
}

// ExportWGraph 导出非 Constant 节点拓扑（节点名/输入输出/属性），供自研 C++ 引擎解释执行。
func ExportWGraph(outPath string, m *Model) error {
	if err := guardWhitelistWrite(outPath); err != nil {
		return err
	}
	var nodes []Node
	for _, n := range m.Graph.Nodes {
		if n.OpType == "Constant" {
			continue
		}
		nodes = append(nodes, n)
	}
	var buf bytes.Buffer
	buf.WriteString(wgraphMagic)
	inName := ""
	if len(m.Graph.Inputs) > 0 {
		inName = m.Graph.Inputs[0].Name
	}
	outName := ""
	if len(m.Graph.Outputs) > 0 {
		outName = m.Graph.Outputs[0].Name
	}
	putStr(&buf, inName)
	putStr(&buf, outName)
	putU32(&buf, uint32(len(nodes)))
	for _, n := range nodes {
		putStr(&buf, n.OpType)
		putU32(&buf, uint32(len(n.Inputs)))
		for _, in := range n.Inputs {
			putStr(&buf, in)
		}
		putU32(&buf, uint32(len(n.Outputs)))
		for _, o := range n.Outputs {
			putStr(&buf, o)
		}
		var attrs []Attribute
		for _, a := range n.Attributes {
			if a.T != nil || a.Type == 4 {
				continue
			}
			attrs = append(attrs, a)
		}
		putU32(&buf, uint32(len(attrs)))
		for _, a := range attrs {
			putStr(&buf, a.Name)
			switch a.Type {
			case 1: // FLOAT
				putU32(&buf, 2)
				putU32(&buf, math.Float32bits(a.F))
			case 7: // INTS
				putU32(&buf, 3)
				putU32(&buf, uint32(len(a.Ints)))
				for _, v := range a.Ints {
					putU64(&buf, uint64(v))
				}
			case 6: // FLOATS
				putU32(&buf, 4)
				putU32(&buf, uint32(len(a.Floats)))
				for _, v := range a.Floats {
					putU32(&buf, math.Float32bits(v))
				}
			default: // INT (2)
				putU32(&buf, 1)
				putU64(&buf, uint64(a.I))
			}
		}
	}
	return common.AtomicWrite(outPath, buf.Bytes())
}
