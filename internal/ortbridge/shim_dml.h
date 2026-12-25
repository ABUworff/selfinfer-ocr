//go:build ocr
#ifndef MYAGENT_SHIM_DML_H
#define MYAGENT_SHIM_DML_H
#include <stdint.h>
#ifdef __cplusplus
extern C {
#endif
int mydml_init(const char* dll_path, char* err_buf, int err_len);
const char* mydml_version(void);
void mydml_shutdown(void);
void* mydml_create_session(const char* model_path, int intra_threads, int use_dml, char* err_buf, int err_len);
void mydml_release_session(void* s);
int mydml_get_characters(void* s, char* out_buf, int out_len, char* err_buf, int err_len);
int mydml_run(void* s, const float* input, const int64_t* shape, int shape_len,
              float** out_data, int64_t* out_shape, int max_out_dims, char* err_buf, int err_len);
void mydml_free_output(float* data);
#ifdef __cplusplus
}
#endif
#endif
