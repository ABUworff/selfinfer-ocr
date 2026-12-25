//go:build !ocr

package main

import (
	"fmt"
	"os"
)

func runPDFToEPUB(subcmd string, args []string) int {
	fmt.Fprintln(os.Stderr, "pdf-to-epub 需要 --ocr 构建（CGO_ENABLED=1 -tags ocr）")
	return 2
}
