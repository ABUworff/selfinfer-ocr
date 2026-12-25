//go:build !ocr || !cgo

package main

import (
	"fmt"
	"os"
)

func runSelfBench(args []string) int {
	fmt.Fprintln(os.Stderr, "self-bench 需要 --ocr 与 CGO_ENABLED=1 构建")
	return 2
}
