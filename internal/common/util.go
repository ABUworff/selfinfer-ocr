package common

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func SHA256Bytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func SHA256String(s string) string { return SHA256Bytes([]byte(s)) }

func RandHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		panic("crypto/rand unavailable: " + err.Error())
	}
	return hex.EncodeToString(b)
}

func ShortID(prefix string) string { return prefix + "_" + RandHex(4)[:8] }

func NowISO() string { return time.Now().UTC().Format("2006-01-02T15:04:05.000Z") }

// AtomicWrite 同目录临时文件 + rename，保证崩溃一致性；绝不写只读目录。
func AtomicWrite(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return IO("无法创建目录 " + dir + "：" + err.Error())
	}
	tmp := filepath.Join(dir, ".selfinfer-tmp-"+RandHex(8))
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return IO("无法创建临时文件：" + err.Error())
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(tmp)
		return IO("写入临时文件失败：" + err.Error())
	}
	if err := f.Sync(); err != nil {
		f.Close()
		os.Remove(tmp)
		return IO("同步临时文件失败：" + err.Error())
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return IO("关闭临时文件失败：" + err.Error())
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return IO("原子替换失败：" + err.Error())
	}
	return nil
}

func WriteJSON(path string, v interface{}) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return Internal("序列化失败：" + err.Error())
	}
	return AtomicWrite(path, append(b, '\n'))
}

func ReadJSON(path string, dst interface{}) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, dst)
}

func Exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func ReadFileText(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func LinesOf(s string) []string {
	if s == "" {
		return []string{}
	}
	return strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n")
}

func JoinLines(lines []string) string { return strings.Join(lines, "\n") }

func HumanSize(n int64) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}

func EscapeHTML(s string) string {
	r := strings.NewReplacer(
		"&", "&amp;", "<", "&lt;", ">", "&gt;", "\"", "&quot;", "'", "&#39;",
	)
	return r.Replace(s)
}

// IsInside 判断 target 是否位于 base 之内（大小写/分隔符归一化，Windows 友好）。
func IsInside(target, base string) bool {
	t := strings.ToLower(filepath.Clean(target))
	b := strings.ToLower(filepath.Clean(base))
	return t == b || strings.HasPrefix(t, b+string(filepath.Separator))
}

// WriteRoots 返回允许写入的根目录白名单，由环境变量 MYAGENT_WRITE_ROOTS 配置，
// 多个目录用 os.PathListSeparator 分隔；未设置时为空（不额外放宽）。
func WriteRoots() []string {
	return splitPathList(os.Getenv("MYAGENT_WRITE_ROOTS"))
}

// ReadOnlyDirs 返回禁止写入的目录清单，由环境变量 MYAGENT_READONLY_DIRS 配置，
// 多个目录用 os.PathListSeparator 分隔；未设置时为空。
func ReadOnlyDirs() []string {
	return splitPathList(os.Getenv("MYAGENT_READONLY_DIRS"))
}

// ExportDir 返回 EPUB 等产物的导出目录，由环境变量 MYAGENT_EXPORT_DIR 配置；
// 未设置时用相对当前工作目录的 "exports"。
func ExportDir() string {
	if v := strings.TrimSpace(os.Getenv("MYAGENT_EXPORT_DIR")); v != "" {
		return v
	}
	return "exports"
}

// CacheDir 返回 OCR 中间 JSON 的缓存目录，由环境变量 MYAGENT_CACHE_DIR 配置；
// 未设置时用相对当前工作目录的 "cache"。
func CacheDir() string {
	if v := strings.TrimSpace(os.Getenv("MYAGENT_CACHE_DIR")); v != "" {
		return v
	}
	return "cache"
}

func splitPathList(v string) []string {
	if strings.TrimSpace(v) == "" {
		return nil
	}
	parts := strings.Split(v, string(os.PathListSeparator))
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// GuardWritePath 阻止写操作落入只读目录（MYAGENT_READONLY_DIRS）或写入根目录之外。
// root 非空时，目标必须位于 root 或 MYAGENT_WRITE_ROOTS 之一；root 为空时只校验只读目录。
func GuardWritePath(root, target string) error {
	abs := filepath.Clean(target)
	if !filepath.IsAbs(abs) {
		return Validation("路径必须是绝对路径：" + target)
	}
	for _, ro := range ReadOnlyDirs() {
		if IsInside(abs, ro) {
			return NewError(ErrForbidden, "禁止在只读目录执行写操作")
		}
	}
	if root != "" && !IsInside(abs, root) {
		for _, wr := range WriteRoots() {
			if IsInside(abs, wr) {
				return nil
			}
		}
		return NewError(ErrForbidden, "禁止在只读目录执行写操作："+abs)
	}
	return nil
}

// GuardExportWrite 校验导出类写入路径：命中只读目录直接拒绝；
// 配置了 MYAGENT_WRITE_ROOTS 时还必须位于白名单之一，未配置则不额外限制。
func GuardExportWrite(target string) error {
	abs, err := filepath.Abs(target)
	if err != nil {
		return err
	}
	abs = filepath.Clean(abs)
	for _, ro := range ReadOnlyDirs() {
		if IsInside(abs, ro) {
			return NewError(ErrForbidden, "输出路径位于只读目录内："+abs)
		}
	}
	roots := WriteRoots()
	if len(roots) == 0 {
		return nil
	}
	for _, r := range roots {
		if IsInside(abs, r) {
			return nil
		}
	}
	return NewError(ErrForbidden, "输出路径不在写入白名单内："+abs)
}

// SafeJoin 校验子路径不越出 root，返回绝对路径。
func SafeJoin(root, rel string) (string, error) {
	if strings.Contains(rel, "\x00") {
		return "", Validation("非法路径")
	}
	clean := filepath.Clean(strings.ReplaceAll(rel, "/", string(filepath.Separator)))
	if filepath.IsAbs(clean) || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", Validation("路径越界：" + rel)
	}
	return filepath.Join(root, clean), nil
}

// CopyFile 原子复制文件到目标路径。
func CopyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return IO("读取源文件失败：" + err.Error())
	}
	defer in.Close()
	b, err := io.ReadAll(in)
	if err != nil {
		return IO("读取源文件失败：" + err.Error())
	}
	return AtomicWrite(dst, b)
}
