package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestParseRequestAndWriteLine(t *testing.T) {
	req, err := parseRequest([]byte(`{"id":"r1","op":"ping","payload":{"role":"text-worker"}}` + "\n"))
	if err != nil {
		t.Fatalf("parseRequest failed: %v", err)
	}
	if req.ID != "r1" || req.Op != "ping" || req.Payload["role"] != "text-worker" {
		t.Fatalf("unexpected request: %+v", req)
	}
	var buf bytes.Buffer
	if err := writeLine(&buf, Response{ID: "r1", OK: true, Data: map[string]interface{}{"alive": true}}); err != nil {
		t.Fatalf("writeLine failed: %v", err)
	}
	line := strings.TrimSpace(buf.String())
	var resp Response
	if err := json.Unmarshal([]byte(line), &resp); err != nil {
		t.Fatalf("invalid JSONL output: %v", err)
	}
	if !resp.OK || resp.ID != "r1" || resp.Data["alive"] != true {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if _, err := parseRequest([]byte("{broken\n")); err == nil {
		t.Fatal("expected error for malformed JSONL")
	}
}

func TestErrResponse(t *testing.T) {
	r := errResponse("r2", "UNSUPPORTED", "M1 skeleton")
	if r.OK || r.Error == nil || r.Error.Code != "UNSUPPORTED" {
		t.Fatalf("unexpected error response: %+v", r)
	}
}
