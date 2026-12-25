package common

import "net/http"

// ErrorCode 是本引擎对外返回的错误码，与调用方协议一一对应。
type ErrorCode string

const (
	ErrValidation       ErrorCode = "VALIDATION_ERROR"
	ErrNotFound         ErrorCode = "NOT_FOUND"
	ErrStaleRevision    ErrorCode = "STALE_REVISION"
	ErrConflict         ErrorCode = "CONFLICT"
	ErrPrecondition     ErrorCode = "PRECONDITION_FAILED"
	ErrWorktreeDirty    ErrorCode = "WORKTREE_DIRTY"
	ErrLocked           ErrorCode = "LOCKED"
	ErrUnsupported      ErrorCode = "UNSUPPORTED"
	ErrNeedsApproval    ErrorCode = "NEEDS_APPROVAL"
	ErrForbidden        ErrorCode = "FORBIDDEN"
	ErrIO               ErrorCode = "IO_ERROR"
	ErrInternal         ErrorCode = "INTERNAL"
)

// BridgeError 是唯一跨契约边界的错误形状。
type BridgeError struct {
	Code    ErrorCode              `json:"code"`
	Message string                 `json:"message"`
	Details map[string]interface{} `json:"details,omitempty"`
}

func (e *BridgeError) Error() string { return string(e.Code) + ": " + e.Message }

func NewError(code ErrorCode, message string, details ...map[string]interface{}) *BridgeError {
	be := &BridgeError{Code: code, Message: message}
	for _, d := range details {
		if d != nil {
			be.Details = d
			break
		}
	}
	return be
}

func Validation(msg string) *BridgeError { return NewError(ErrValidation, msg) }
func NotFound(msg string) *BridgeError   { return NewError(ErrNotFound, msg) }
func IO(msg string) *BridgeError         { return NewError(ErrIO, msg) }
func Internal(msg string) *BridgeError   { return NewError(ErrInternal, msg) }
func Precondition(msg string) *BridgeError {
	return NewError(ErrPrecondition, msg)
}

// StatusOf 把错误码映射为 HTTP 状态码，供把本引擎嵌入 HTTP 服务时使用。
func StatusOf(code ErrorCode) int {
	switch code {
	case ErrValidation:
		return http.StatusBadRequest
	case ErrForbidden:
		return http.StatusForbidden
	case ErrNotFound:
		return http.StatusNotFound
	case ErrStaleRevision, ErrConflict, ErrWorktreeDirty:
		return http.StatusConflict
	case ErrPrecondition:
		return http.StatusUnprocessableEntity
	case ErrLocked:
		return http.StatusLocked
	case ErrUnsupported:
		return http.StatusNotImplemented
	case ErrNeedsApproval:
		return http.StatusPreconditionRequired
	default:
		return http.StatusInternalServerError
	}
}

// AsBridgeError 将任意 error 归一化为契约错误，不跨边界暴露原始 panic 文本。
func AsBridgeError(err error) *BridgeError {
	if err == nil {
		return nil
	}
	if be, ok := err.(*BridgeError); ok {
		return be
	}
	return NewError(ErrInternal, err.Error())
}
