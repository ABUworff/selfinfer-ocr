package infer

import (
	"os"
	"path/filepath"
	"testing"
)

func TestAttrTypes(t *testing.T) {
	dir := os.Getenv("MYAGENT_MODELS_DIR")
	if dir == "" {
		t.Skip("需要 MYAGENT_MODELS_DIR 指向 PP-OCRv4 rec ONNX 模型目录")
	}
	model := filepath.Join(dir, "ch_PP-OCRv4_rec_infer.onnx")
	if _, err := os.Stat(model); err != nil {
		t.Skip("model not present")
	}
	m, err := LoadONNX(model)
	if err != nil { t.Fatal(err) }
	seen := map[string]map[int64]int{}
	for _, n := range m.Graph.Nodes {
		for _, a := range n.Attributes {
			if seen[n.OpType] == nil { seen[n.OpType] = map[int64]int{} }
			seen[n.OpType][a.Type]++
		}
	}
	for op, mp := range seen { t.Logf("%s: %v", op, mp) }
}
