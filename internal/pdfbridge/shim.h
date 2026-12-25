//go:build ocr
#ifndef MYAGENT_PDF_SHIM_H
#define MYAGENT_PDF_SHIM_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MyPdfChar {
  unsigned int unicode;
  float x0, y0, x1, y1; /* PDF point, top-left origin */
  float size;
} MyPdfChar;

int mypdf_init(const char* dll_path, char* err_buf, int err_len);
const char* mypdf_version(void);
void mypdf_shutdown(void);

void* mypdf_load(const char* pdf_path, char* err_buf, int err_len);
void mypdf_close_doc(void* doc);
int mypdf_page_count(void* doc);

void* mypdf_load_page(void* doc, int page_index, float* width_pt, float* height_pt, char* err_buf, int err_len);
void mypdf_close_page(void* page);

/* 渲染页面为 BGRA 位图（malloc 副本），调用方须 mypdf_free_buffer */
unsigned char* mypdf_render_page(void* page, int dpi, int* width, int* height, int* stride, char* err_buf, int err_len);
void mypdf_free_buffer(unsigned char* buf);

/* 提取原生文字层字符 + 左上原点 bbox */
int mypdf_get_chars(void* page, MyPdfChar* out, int max_chars, char* err_buf, int err_len);

#ifdef __cplusplus
}
#endif
#endif
