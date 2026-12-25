package common

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSHA256AndIDs(t *testing.T) {
	if SHA256String("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
		t.Fatal("sha256 mismatch")
	}
	if len(RandHex(32)) != 64 {
		t.Fatal("token must be 32 bytes = 64 hex chars")
	}
}

func TestAtomicWriteAndLineDiff(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "unit-"+RandHex(4))
	p := filepath.Join(dir, "NOTES.md")
	if err := AtomicWrite(p, []byte("a\nb\n")); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(p)
	if err != nil || string(b) != "a\nb\n" {
		t.Fatalf("atomic write mismatch: %q %v", string(b), err)
	}
	stat := LineDiffStat("NOTES.md", "a\nb\n", "a\nb\nc\n")
	if stat.Added != 1 || stat.Removed != 0 || stat.Status != "modified" {
		t.Fatalf("unexpected diff stat: %+v", stat)
	}
}

func TestGuardWritePath(t *testing.T) {
	base := t.TempDir()
	readonly := filepath.Join(base, "readonly")
	if err := os.MkdirAll(readonly, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MYAGENT_READONLY_DIRS", readonly)
	if err := GuardWritePath("", filepath.Join(readonly, "foo.md")); err == nil {
		t.Fatal("readonly root must be rejected")
	}
	dataDir := filepath.Join(base, "data")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MYAGENT_WRITE_ROOTS", dataDir)
	if err := GuardWritePath(dataDir, filepath.Join(dataDir, "books", "x")); err != nil {
		t.Fatalf("allowed path rejected: %v", err)
	}
	if _, err := SafeJoin(dataDir, `..\escape`); err == nil {
		t.Fatal("path traversal must be rejected")
	}
}
