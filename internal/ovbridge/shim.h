#ifndef OVBRIDGE_SHIM_H
#define OVBRIDGE_SHIM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ov_e_init 动态加载 openvino_c.dll 并创建全局 Core 实例。
int ov_e_init(const char* dll_path, char* err, int err_len);
void ov_e_shutdown(void);

// ov_e_compile_width 读取 ONNX 并将输入 reshape 为 {[1,maxBatch],3,48,w} 后编译为 CPU compiled_model。
// props 为 6 个 key/value 对（key 为 NULL 的项忽略）。
void* ov_e_compile_width(const char* onnx_path, int w, int max_batch,
                         const char* const* prop_pairs, int pair_count,
                         char* err, int err_len);
void ov_e_free_compiled(void* cm);

// ov_e_new_req 为 compiled_model 创建独立推理请求（可跨 goroutine 并发，每请求一次只跑一个推理）。
void* ov_e_new_req(void* cm, char* err, int err_len);
void ov_e_free_req(void* req);

// ov_e_run_compact 执行一次同步推理并直接算出紧凑 [prob, classIdx] 序列（在 C 内完成 argmax）。
// 输出紧凑数组由 C malloc 分配，长度 *out_len，调用方需用 ov_e_free_buf 释放。
int ov_e_run_compact(void* req, const float* input, int n, int w,
                     float** out_buf, int* out_tsteps, int* out_len,
                     char* err, int err_len);
void ov_e_free_buf(void* p);

#ifdef __cplusplus
}
#endif
#endif
