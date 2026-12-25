// Package ocr contains the from-scratch Go OCR pipeline modules for the
// selfinfer-ocr project.
//
// Design boundary:
//   - All pre/post-processing, geometry, CTC decoding, character-box mapping,
//     column-aware reading order and batch scheduling are written in Go without
//     importing Python packages (no rapidocr / paddleocr runtime).
//   - Neural forward execution is isolated behind an inference backend interface
//     (planned: minimal C bridge to official ONNX Runtime C API, plus pluggable
//     model weights). OCR local vision models are pixel-to-text tools, not LLMs.
package ocr

// Backend is the minimal tensor forward contract implemented by the native
// ONNX Runtime bridge (and test doubles). Shapes are NCHW float32.
type Tensor interface {
	Dims() []int
	Float32s() []float32
}

// Session runs one named-input model forward pass.
type Session interface {
	Run(inputName string, input Tensor) (Tensor, error)
	Close() error
}
