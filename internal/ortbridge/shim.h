//go:build ocr
#ifndef MYAGENT_ORT_SHIM_H
#define MYAGENT_ORT_SHIM_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 初始化：动态加载 onnxruntime.dll 并取 OrtApi 表（不依赖 .lib/.a） */
int myort_init(const char* dll_path, char* err_buf, int err_len);
const char* myort_version(void);
void myort_shutdown(void);

/* 创建常驻会话（det/cls/rec），线程数显式固定并开启 CPU arena 内存池 */
void* myort_create_session(const char* model_path, int intra_threads, char* err_buf, int err_len);
void* myort_create_session_ex(const char* model_path, int intra_threads, int exec_mode, char* err_buf, int err_len);
void myort_release_session(void* session);

/* 从 rec 模型 metadata 的 "character" 键读取 CTC 字典（UTF-8） */
int myort_get_characters(void* session, char* out_buf, int out_len, char* err_buf, int err_len);

/* 执行推理：输入 float32 NCHW；输出首张量 float32 的 malloc 副本与维度，调用方须 myort_free_output */
int myort_run(void* session, const float* input, const int64_t* shape, int shape_len,
              float** out_data, int64_t* out_shape, int max_out_dims,
              char* err_buf, int err_len);
void myort_free_output(float* data);

#ifdef __cplusplus
}
#endif
#endif
