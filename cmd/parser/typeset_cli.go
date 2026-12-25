package main

import (
	"flag"
	"fmt"
	"os"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/typeset"
)

// runTypesetEPUB 是纯 Go（无 cgo）独立排版入口，只吃 OCR 中间 JSON。
func runTypesetEPUB(args []string) int {
	fs := flag.NewFlagSet("typeset-epub", flag.ContinueOnError)
	jsonPath := fs.String("ocr-json", "", "Stage A 产出的结构化 OCR 中间 JSON")
	output := fs.String("output", "", "输出 EPUB 绝对路径")
	title := fs.String("title", "", "书名（默认取中间 JSON）")
	author := fs.String("author", "", "作者")
	style := fs.String("style", "default", "排版预设：default / compact / large")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(os.Stderr, "参数解析失败：", err)
		return 2
	}
	if *jsonPath == "" || *output == "" {
		fmt.Fprintln(os.Stderr, "typeset-epub 需要 --ocr-json 与 --output")
		return 2
	}
	if err := common.GuardWritePath("", *output); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 3
	}
	doc, err := typeset.LoadDocJSON(*jsonPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	res, err := typeset.BuildEPUB(doc, typeset.Options{
		Title: *title, Author: *author, Style: *style,
	}, *output)
	if err != nil {
		fmt.Fprintln(os.Stderr, "排版失败：", err)
		return 1
	}
	_ = writeLine(os.Stdout, map[string]interface{}{"ok": true, "result": res})
	return 0
}
