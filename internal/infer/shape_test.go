package infer

import (
	"os"
	"path/filepath"
	"testing"
)

func TestTraceShapesRec(t *testing.T) {
	dir := os.Getenv("MYAGENT_MODELS_DIR")
	if dir == "" {
		t.Skip("需要 MYAGENT_MODELS_DIR 指向 PP-OCRv4 rec ONNX 模型目录")
	}
	p := filepath.Join(dir, "ch_PP-OCRv4_rec_infer.onnx")
	if _, err := os.Stat(p); err != nil {
		t.Skip("model not present")
	}
	m, err := LoadONNX(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Log("loaded model, nodes=", len(m.Graph.Nodes))
	tr, err := TraceShapes(m, []int64{64, 3, 48, 256})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("out=%v totalGFLOPs=%.3f byOp=%v", tr.OutputShape, tr.TotalFlops/1e9, tr.ByOp)
}
