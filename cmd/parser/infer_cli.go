package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/infer"
)

// inspect-onnx：纯 Go 解析 ONNX 图拓扑（不加载 onnxruntime），输出节点与权重清单。
func runInspectONNX(args []string) int {
	fs := flag.NewFlagSet("inspect-onnx", flag.ContinueOnError)
	modelPath := fs.String("model", "", "ONNX 模型路径（只读）")
	maxNodes := fs.Int("max-nodes", 0, "最多打印节点数（0 为全部）")
	shapeW := fs.Int("shape-w", 0, "可选：按输入 [B,3,48,W] 推演所有节点形状与 FLOPs")
	shapeB := fs.Int64("shape-b", 1, "形状推演 batch")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *modelPath == "" {
		fmt.Fprintln(os.Stderr, "inspect-onnx 需要 --model")
		return 2
	}
	m, err := infer.LoadONNX(*modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "解析失败：", err)
		return 1
	}
	classes, _ := m.CharactersFromMetadata()
	type nodeOut struct {
		Index int      `json:"index"`
		Name  string   `json:"name,omitempty"`
		Op    string   `json:"op"`
		In    []string `json:"in"`
		Out   []string `json:"out"`
		Attrs string   `json:"attrs,omitempty"`
	}
	nodes := make([]nodeOut, 0, len(m.Graph.Nodes))
	limit := len(m.Graph.Nodes)
	if *maxNodes > 0 && *maxNodes < limit {
		limit = *maxNodes
	}
	for i := 0; i < limit; i++ {
		n := m.Graph.Nodes[i]
		attrs := ""
		for _, a := range n.Attributes {
			s := a.Name + "="
			switch {
			case a.T != nil:
				b, _ := json.Marshal(a.T.Dims)
				s += "tensor" + string(b)
			case len(a.Ints) > 0:
				b, _ := json.Marshal(a.Ints)
				s += string(b)
			case len(a.Floats) > 0:
				b, _ := json.Marshal(a.Floats)
				s += string(b)
			case len(a.S) > 0:
				s += string(a.S)
			case a.Type == 1: // FLOAT
				s += fmt.Sprintf("%g", a.F)
			default:
				s += fmt.Sprintf("%d", a.I)
			}
			if attrs != "" {
				attrs += ","
			}
			attrs += s
		}
		nodes = append(nodes, nodeOut{Index: i, Name: n.Name, Op: n.OpType, In: n.Inputs, Out: n.Outputs, Attrs: attrs})
	}
	type tensorOut struct {
		Name string  `json:"name"`
		Type int     `json:"type"`
		Dims []int64 `json:"dims"`
	}
	weights := m.AllWeights()
	wnames := make([]string, 0, len(weights))
	for k := range weights {
		wnames = append(wnames, k)
	}
	sort.Strings(wnames)
	inits := make([]tensorOut, 0, len(weights))
	for _, name := range wnames {
		t := weights[name]
		inits = append(inits, tensorOut{Name: name, Type: t.DataType, Dims: t.Dims})
	}
	metaKeys := make([]string, 0, len(m.Metadata))
	for k, v := range m.Metadata {
		if k == "character" {
			metaKeys = append(metaKeys, fmt.Sprintf("%s(len=%d)", k, len(v)))
		} else {
			metaKeys = append(metaKeys, k+"="+v)
		}
	}
	out := map[string]interface{}{
		"irVersion": m.IRVersion, "opset": m.OpsetVersion, "producer": m.Producer,
		"inputs": m.Graph.Inputs, "outputs": m.Graph.Outputs,
		"nodeCount": len(m.Graph.Nodes), "opSummary": m.OpSummary(),
		"initializerCount": len(inits), "graphInitializerCount": len(m.Graph.Initializers), "initializers": inits,
		"metadataKeys": metaKeys, "characterClasses": len(classes),
		"nodes": nodes,
	}
	if *shapeW > 0 {
		tr, err := infer.TraceShapes(m, []int64{*shapeB, 3, 48, int64(*shapeW)})
		if err != nil {
			fmt.Fprintln(os.Stderr, "TraceShapes 失败：", err)
			return 1
		}
		out["trace"] = tr
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(b))
	return 0
}

// export-weights：把 ONNX 权重与 character 字典导出为自研 .wbin 格式。
func runExportWeights(args []string) int {
	fs := flag.NewFlagSet("export-weights", flag.ContinueOnError)
	modelPath := fs.String("model", "", "输入 ONNX 模型路径（只读）")
	outPath := fs.String("output", "", "输出 .wbin 路径（须位于写入白名单）")
	graphOut := fs.String("graph-output", "", "可选输出 .wgraph 图拓扑路径（默认与 .wbin 同名换后缀）")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *modelPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "export-weights 需要 --model 与 --output")
		return 2
	}
	if err := common.GuardExportWrite(*outPath); err != nil {
		fmt.Fprintln(os.Stderr, "输出路径不在写入白名单内：", *outPath)
		return 3
	}

	m, err := infer.LoadONNX(*modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "解析 ONNX 失败：", err)
		return 1
	}
	classes, err := m.CharactersFromMetadata()
	if err != nil {
		// det 模型没有 character 元数据也允许导出权重
		classes = nil
	}
	n, bytesW, err := infer.ExportWBin(*outPath, m, classes)
	if err != nil {
		fmt.Fprintln(os.Stderr, "导出 .wbin 失败：", err)
		return 1
	}
	gpath := *graphOut
	if gpath == "" {
		ext := filepath.Ext(*outPath)
		gpath = strings.TrimSuffix(*outPath, ext) + ".wgraph"
	}
	if err := infer.ExportWGraph(gpath, m); err != nil {
		fmt.Fprintln(os.Stderr, "导出 .wgraph 失败：", err)
		return 1
	}
	b, _ := json.Marshal(map[string]interface{}{
		"ok": true, "output": *outPath, "graphOutput": gpath, "tensors": n, "bytes": bytesW, "classes": len(classes),
	})
	fmt.Println(string(b))
	return 0
}
