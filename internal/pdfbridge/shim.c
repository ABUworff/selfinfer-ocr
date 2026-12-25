//go:build ocr
/*
 * 自研 C 薄桥：仅通过 Win32 LoadLibraryA/GetProcAddress 动态加载官方
 * pdfium.dll，封装 PDFium C API 供 Go 调用（不依赖 .lib/.a）。
 * 所有坐标统一为页面左上角原点、单位 PDF point（1/72 英寸）。
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "shim.h"

typedef void* FPDF_DOCUMENT;
typedef void* FPDF_PAGE;
typedef void* FPDF_TEXTPAGE;
typedef void* FPDF_BITMAP;
typedef const char* FPDF_STRING;

static HMODULE g_pdf_dll = NULL;
static char g_version[64] = {0};

static void (*fn_InitLibrary)(void) = NULL;
static void (*fn_DestroyLibrary)(void) = NULL;
static FPDF_DOCUMENT (*fn_LoadDocument)(FPDF_STRING, const char*) = NULL;
static void (*fn_CloseDocument)(FPDF_DOCUMENT) = NULL;
static int (*fn_GetPageCount)(FPDF_DOCUMENT) = NULL;
static FPDF_PAGE (*fn_LoadPage)(FPDF_DOCUMENT, int) = NULL;
static void (*fn_ClosePage)(FPDF_PAGE) = NULL;
static float (*fn_GetPageWidthF)(FPDF_PAGE) = NULL;
static float (*fn_GetPageHeightF)(FPDF_PAGE) = NULL;
static FPDF_BITMAP (*fn_Bitmap_Create)(int, int, int) = NULL;
static void (*fn_Bitmap_Destroy)(FPDF_BITMAP) = NULL;
static int (*fn_Bitmap_FillRect)(FPDF_BITMAP, int, int, int, int, unsigned long) = NULL;
static void* (*fn_Bitmap_GetBuffer)(FPDF_BITMAP) = NULL;
static int (*fn_Bitmap_GetStride)(FPDF_BITMAP) = NULL;
static void (*fn_RenderPageBitmap)(FPDF_BITMAP, FPDF_PAGE, int, int, int, int, int, int) = NULL;
static FPDF_TEXTPAGE (*fn_Text_LoadPage)(FPDF_PAGE) = NULL;
static void (*fn_Text_ClosePage)(FPDF_TEXTPAGE) = NULL;
static int (*fn_Text_CountChars)(FPDF_TEXTPAGE) = NULL;
static unsigned int (*fn_Text_GetUnicode)(FPDF_TEXTPAGE, int) = NULL;
static int (*fn_Text_GetCharBox)(FPDF_TEXTPAGE, int, double*, double*, double*, double*) = NULL;
static double (*fn_Text_GetFontSize)(FPDF_TEXTPAGE, int) = NULL;

#define LOAD_SYM(name, var) do { \
  var = (void*)GetProcAddress(g_pdf_dll, name); \
  if (!var) { set_err(err_buf, err_len, "pdfium.dll missing export: " name); return -1; } \
} while (0)

static void set_err(char* err_buf, int err_len, const char* msg) {
  if (err_buf && err_len > 0) {
    strncpy_s(err_buf, (size_t)err_len, msg ? msg : "unknown PDFium error", (size_t)(err_len - 1));
  }
}

int mypdf_init(const char* dll_path, char* err_buf, int err_len) {
  if (fn_InitLibrary != NULL) return 0;
  if (!dll_path || !*dll_path) { set_err(err_buf, err_len, "empty pdfium.dll path"); return -1; }
  char dir[MAX_PATH];
  strncpy_s(dir, sizeof(dir), dll_path, _TRUNCATE);
  char* slash = strrchr(dir, '\\');
  if (slash) *slash = '\0';
  SetDllDirectoryA(dir);
  g_pdf_dll = LoadLibraryExA(dll_path, NULL,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (!g_pdf_dll) g_pdf_dll = LoadLibraryA(dll_path);
  if (!g_pdf_dll) { set_err(err_buf, err_len, "LoadLibraryA failed for pdfium.dll"); return -1; }

  LOAD_SYM("FPDF_InitLibrary", fn_InitLibrary);
  LOAD_SYM("FPDF_DestroyLibrary", fn_DestroyLibrary);
  LOAD_SYM("FPDF_LoadDocument", fn_LoadDocument);
  LOAD_SYM("FPDF_CloseDocument", fn_CloseDocument);
  LOAD_SYM("FPDF_GetPageCount", fn_GetPageCount);
  LOAD_SYM("FPDF_LoadPage", fn_LoadPage);
  LOAD_SYM("FPDF_ClosePage", fn_ClosePage);
  LOAD_SYM("FPDF_GetPageWidthF", fn_GetPageWidthF);
  LOAD_SYM("FPDF_GetPageHeightF", fn_GetPageHeightF);
  LOAD_SYM("FPDFBitmap_Create", fn_Bitmap_Create);
  LOAD_SYM("FPDFBitmap_Destroy", fn_Bitmap_Destroy);
  LOAD_SYM("FPDFBitmap_FillRect", fn_Bitmap_FillRect);
  LOAD_SYM("FPDFBitmap_GetBuffer", fn_Bitmap_GetBuffer);
  LOAD_SYM("FPDFBitmap_GetStride", fn_Bitmap_GetStride);
  LOAD_SYM("FPDF_RenderPageBitmap", fn_RenderPageBitmap);
  LOAD_SYM("FPDFText_LoadPage", fn_Text_LoadPage);
  LOAD_SYM("FPDFText_ClosePage", fn_Text_ClosePage);
  LOAD_SYM("FPDFText_CountChars", fn_Text_CountChars);
  LOAD_SYM("FPDFText_GetUnicode", fn_Text_GetUnicode);
  LOAD_SYM("FPDFText_GetCharBox", fn_Text_GetCharBox);
  LOAD_SYM("FPDFText_GetFontSize", fn_Text_GetFontSize);

  fn_InitLibrary();
  strncpy_s(g_version, sizeof(g_version), "pdfium (official DLL)", _TRUNCATE);
  return 0;
}

const char* mypdf_version(void) { return g_version; }

void mypdf_shutdown(void) {
  if (fn_DestroyLibrary) fn_DestroyLibrary();
  fn_InitLibrary = NULL;
  fn_DestroyLibrary = NULL;
  g_pdf_dll = NULL;
  SetDllDirectoryA(NULL);
}

void* mypdf_load(const char* pdf_path, char* err_buf, int err_len) {
  if (!fn_LoadDocument) { set_err(err_buf, err_len, "PDFium not initialized"); return NULL; }
  FPDF_DOCUMENT doc = fn_LoadDocument(pdf_path, NULL);
  if (!doc) { set_err(err_buf, err_len, "FPDF_LoadDocument failed (encrypted/corrupt/missing)"); return NULL; }
  return doc;
}

void mypdf_close_doc(void* doc) { if (doc && fn_CloseDocument) fn_CloseDocument((FPDF_DOCUMENT)doc); }
int mypdf_page_count(void* doc) { return doc && fn_GetPageCount ? fn_GetPageCount((FPDF_DOCUMENT)doc) : 0; }

void* mypdf_load_page(void* doc, int page_index, float* width_pt, float* height_pt, char* err_buf, int err_len) {
  if (!doc || !fn_LoadPage) { set_err(err_buf, err_len, "PDFium not initialized"); return NULL; }
  FPDF_PAGE page = fn_LoadPage((FPDF_DOCUMENT)doc, page_index);
  if (!page) { set_err(err_buf, err_len, "FPDF_LoadPage failed"); return NULL; }
  if (width_pt) *width_pt = fn_GetPageWidthF(page);
  if (height_pt) *height_pt = fn_GetPageHeightF(page);
  return page;
}

void mypdf_close_page(void* page) { if (page && fn_ClosePage) fn_ClosePage((FPDF_PAGE)page); }

unsigned char* mypdf_render_page(void* page, int dpi, int* width, int* height, int* stride, char* err_buf, int err_len) {
  if (!page || !fn_Bitmap_Create || dpi <= 0) { set_err(err_buf, err_len, "invalid render arguments"); return NULL; }
  float wpt = fn_GetPageWidthF(page);
  float hpt = fn_GetPageHeightF(page);
  int w = (int)ceilf(wpt * (float)dpi / 72.0f);
  int h = (int)ceilf(hpt * (float)dpi / 72.0f);
  if (w <= 0 || h <= 0 || (long long)w * h > 40LL * 1024 * 1024) {
    set_err(err_buf, err_len, "page bitmap too large");
    return NULL;
  }
  FPDF_BITMAP bmp = fn_Bitmap_Create(w, h, 0); /* 0 = BGRx/BGRA */
  if (!bmp) { set_err(err_buf, err_len, "FPDFBitmap_Create failed"); return NULL; }
  fn_Bitmap_FillRect(bmp, 0, 0, w, h, 0xFFFFFFFF);
  fn_RenderPageBitmap(bmp, (FPDF_PAGE)page, 0, 0, w, h, 0, 0);
  int st = fn_Bitmap_GetStride(bmp);
  void* buf = fn_Bitmap_GetBuffer(bmp);
  unsigned char* copy = NULL;
  if (buf && st > 0) {
    copy = (unsigned char*)malloc((size_t)st * (size_t)h);
    if (copy) memcpy(copy, buf, (size_t)st * (size_t)h);
    *width = w;
    *height = h;
    *stride = st;
  } else {
    set_err(err_buf, err_len, "FPDFBitmap_GetBuffer failed");
  }
  fn_Bitmap_Destroy(bmp);
  return copy;
}

void mypdf_free_buffer(unsigned char* buf) { free(buf); }

int mypdf_get_chars(void* page, MyPdfChar* out, int max_chars, char* err_buf, int err_len) {
  if (!page || !fn_Text_LoadPage) { set_err(err_buf, err_len, "PDFium not initialized"); return -1; }
  FPDF_TEXTPAGE tp = fn_Text_LoadPage((FPDF_PAGE)page);
  if (!tp) { set_err(err_buf, err_len, "FPDFText_LoadPage failed"); return -1; }
  int n = fn_Text_CountChars(tp);
  if (n > max_chars) n = max_chars;
  float ph = fn_GetPageHeightF(page);
  int written = 0;
  for (int i = 0; i < n; i++) {
    double left = 0, right = 0, bottom = 0, top = 0;
    if (!fn_Text_GetCharBox(tp, i, &left, &right, &bottom, &top)) continue;
    out[written].unicode = fn_Text_GetUnicode(tp, i);
    out[written].x0 = (float)left;
    out[written].x1 = (float)right;
    /* PDF user space 原点左下 → 应用坐标原点左上 */
    out[written].y0 = ph - (float)top;
    out[written].y1 = ph - (float)bottom;
    out[written].size = (float)fn_Text_GetFontSize(tp, i);
    written++;
  }
  fn_Text_ClosePage(tp);
  return written;
}
