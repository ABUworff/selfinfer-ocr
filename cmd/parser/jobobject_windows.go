package main

import (
	"fmt"
	"os/exec"
	"strconv"
	"syscall"
	"unsafe"
)

// JobGuard 在 Windows 上通过 Job Object 绑定当前 worker 及其整棵子进程树，
// 取消时 TerminateJobObject 一次性回收；不可用时退化为 taskkill /T /F。
type JobGuard struct {
	handle    syscall.Handle
	jobObject bool
	Reason    string
}

type jobObjectBasicLimitInformation struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type jobObjectExtendedLimitInformation struct {
	BasicLimitInformation jobObjectBasicLimitInformation
	IoCounters            [48]byte // IO_COUNTERS: 6 * uint64
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

const (
	jobObjectExtendedLimitInformationClass = 9
	jobObjectLimitKillOnJobClose           = 0x00002000
)

func NewJobGuard() *JobGuard {
	g := &JobGuard{}
	kernel32 := syscall.NewLazyDLL("kernel32.dll")
	create := kernel32.NewProc("CreateJobObjectW")
	setInfo := kernel32.NewProc("SetInformationJobObject")
	assign := kernel32.NewProc("AssignProcessToJobObject")
	current := kernel32.NewProc("GetCurrentProcess")

	h, _, _ := create.Call(uintptr(unsafe.Pointer(nil)), uintptr(unsafe.Pointer(nil)))
	lastErr := syscall.GetLastError()
	if h == 0 || h == ^uintptr(0) {
		g.Reason = fmt.Sprintf("CreateJobObjectW failed (handle=%d, lastError=%v)", h, lastErr)
		return g
	}
	g.handle = syscall.Handle(h)
	info := jobObjectExtendedLimitInformation{}
	info.BasicLimitInformation.LimitFlags = jobObjectLimitKillOnJobClose
	_, _, _ = setInfo.Call(
		uintptr(g.handle),
		uintptr(jobObjectExtendedLimitInformationClass),
		uintptr(unsafe.Pointer(&info)),
		uintptr(unsafe.Sizeof(info)),
	)
	proc, _, _ := current.Call()
	ok, _, aerr := assign.Call(uintptr(g.handle), proc)
	if ok == 0 {
		g.Reason = "AssignProcessToJobObject failed: " + fmt.Sprint(aerr)
		terminate := kernel32.NewProc("TerminateJobObject")
		_, _, _ = terminate.Call(uintptr(g.handle), 0)
		_ = syscall.CloseHandle(g.handle)
		g.handle = 0
		return g
	}
	g.jobObject = true
	return g
}

func (g *JobGuard) Enabled() bool { return g != nil && g.jobObject }

// KillTree 终止指定子进程及其整棵子树；本 Job 绑定保证 worker 退出时其子进程一并被回收。
func (g *JobGuard) KillTree(pid int) error {
	if pid <= 0 {
		return fmt.Errorf("无效 PID：%d", pid)
	}
	cmd := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(pid))
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("进程树回收失败：%v (%s)", err, string(out))
	}
	return nil
}

// Close 显式终止 Job 内全部进程（含子进程树），随后释放句柄。
func (g *JobGuard) Close() {
	if g != nil && g.handle != 0 {
		if g.jobObject {
			kernel32 := syscall.NewLazyDLL("kernel32.dll")
			terminate := kernel32.NewProc("TerminateJobObject")
			_, _, _ = terminate.Call(uintptr(g.handle), 0)
		}
		_ = syscall.CloseHandle(g.handle)
		g.handle = 0
	}
}
