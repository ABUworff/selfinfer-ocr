package main

import (
	"encoding/json"
	"fmt"
	"io"
)

// Request / Response 是 parser.exe stdio JSON Lines 契约。
type Request struct {
	ID      string                 `json:"id"`
	Op      string                 `json:"op"`
	Payload map[string]interface{} `json:"payload,omitempty"`
}

type Response struct {
	ID    string                 `json:"id"`
	OK    bool                   `json:"ok"`
	Data  map[string]interface{} `json:"data,omitempty"`
	Error *ProtocolError         `json:"error,omitempty"`
	Type  string                 `json:"type,omitempty"`
}

type ProtocolError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func writeLine(w io.Writer, v interface{}) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(w, string(b))
	return err
}

func parseRequest(line []byte) (Request, error) {
	var req Request
	if err := json.Unmarshal(line, &req); err != nil {
		return Request{}, fmt.Errorf("非法 JSONL 请求：%w", err)
	}
	return req, nil
}

func errResponse(id, code, message string) Response {
	return Response{
		ID: id, OK: false,
		Error: &ProtocolError{Code: code, Message: message},
	}
}
