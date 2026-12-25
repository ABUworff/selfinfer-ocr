package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"time"
)

// parser.exe 角色实现：text-worker / ocr-worker / health。
// --ocr 构建（CGO_ENABLED=1 -tags ocr）接入自研 Go OCR 流水线与官方 DLL，
// 运行时不启动 Python、不调用 RapidOCR/OpenCV。
func main() {
	role := "health"
	if len(os.Args) > 1 {
		role = os.Args[1]
	}
	guard := NewJobGuard()
	defer guard.Close()

	switch role {
	case "health":
		health := map[string]interface{}{
			"status": "ok", "role": "health", "jobObject": guard.Enabled(),
			"at": time.Now().UTC().Format(time.RFC3339),
		}
		if guard.Reason != "" {
			health["fallbackReason"] = guard.Reason
		}
		for k, v := range ocrHealthStatus() {
			health[k] = v
		}
		writeLine(os.Stdout, health)
		if len(os.Args) > 2 && os.Args[2] == "--loop" {
			t := time.NewTicker(2 * time.Second)
			defer t.Stop()
			for range t.C {
				writeLine(os.Stdout, map[string]interface{}{
					"type": "heartbeat", "role": "health",
					"at": time.Now().UTC().Format(time.RFC3339),
				})
			}
		}
		return
	case "pdf-to-epub", "ocr-json":
		if code := runPDFToEPUB(os.Args[1], os.Args[2:]); code != 0 {
			os.Exit(code)
		}
		return
	case "typeset-epub":
		if code := runTypesetEPUB(os.Args[2:]); code != 0 {
			os.Exit(code)
		}
		return
	case "inspect-onnx":
		os.Exit(runInspectONNX(os.Args[2:]))
	case "export-weights":
		os.Exit(runExportWeights(os.Args[2:]))
	case "self-bench":
		os.Exit(runSelfBench(os.Args[2:]))
	case "text-worker", "ocr-worker":
		serveWorker(role, guard)
	default:
		fmt.Fprintln(os.Stderr, "未知子命令："+role+"（可用：text-worker / ocr-worker / health）")
		os.Exit(2)
	}
}

func serveWorker(role string, guard *JobGuard) {
	reader := bufio.NewReader(os.Stdin)
	heartbeat := 0
	for {
		line, err := reader.ReadBytes('\n')
		if err != nil && (err != io.EOF || len(line) == 0) {
			break
		}
		req, perr := parseRequest(line)
		if perr != nil {
			_ = writeLine(os.Stdout, errResponse("", "VALIDATION_ERROR", perr.Error()))
			if err == io.EOF {
				break
			}
			continue
		}
		heartbeat++
		if heartbeat%15 == 0 {
			_ = writeLine(os.Stdout, Response{Type: "heartbeat", OK: true,
				Data: map[string]interface{}{"role": role, "jobObject": guard.Enabled()}})
		}
		resp := handleOp(role, req, guard)
		if werr := writeLine(os.Stdout, resp); werr != nil {
			break
		}
		if req.Op == "shutdown" {
			return
		}
	}
}
