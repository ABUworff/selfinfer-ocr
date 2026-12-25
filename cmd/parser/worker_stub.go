//go:build !ocr

package main

func ocrHealthStatus() map[string]interface{} {
	return map[string]interface{}{
		"ocr": false,
		"ocrNote": "当前为纯 Go 构建；带自研 OCR 请使用 CGO_ENABLED=1 -tags ocr 重新编译",
	}
}

func handleOp(role string, req Request, guard *JobGuard) Response {
	switch req.Op {
	case "ping":
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{
			"role": role, "alive": true, "jobObject": guard.Enabled(),
		}}
	case "cancel":
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{
			"canceled": true, "jobObject": guard.Enabled(),
			"note": "M1 无外部子进程，仅标记取消；Job Object 负责进程树回收",
		}}
	case "shutdown":
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"shutdown": true}}
	default:
		return errResponse(req.ID, "UNSUPPORTED",
			"当前 parser.exe 未以 --ocr 构建；请使用 CGO_ENABLED=1 -tags ocr 重新编译以启用自研 OCR")
	}
}
