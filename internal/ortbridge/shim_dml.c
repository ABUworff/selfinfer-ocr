//go:build ocr
/*
 * 自研 C 薄桥：按 ONNX Runtime v1.24.4 官方 onnxruntime_c_api.h（ORT_API_VERSION 24）
 * 精确槽位动态加载官方 DirectML 发行包 onnxruntime.dll，支持 DmlExecutionProvider。
 * 槽位来源：v1.24.4 onnxruntime_c_api.h struct OrtApi 逐项解析（含 ORT_CLASS_RELEASE 宏）。
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "shim_dml.h"

#define ORT_CALL __stdcall
#define ORT_API_VERSION 24
#define ORT_LOGGING_LEVEL_ERROR 3
#define ORT_ENABLE_ALL 99
#define ORT_ARENA_ALLOCATOR 0
#define ORT_MEM_TYPE_DEFAULT 0
#define ONNX_FLOAT 1
#define ORT_STATUS_OK 0

typedef struct OrtEnv OrtEnv;
typedef struct OrtStatus OrtStatus;
typedef struct OrtSessionOptions OrtSessionOptions;
typedef struct OrtSession OrtSession;
typedef struct OrtAllocator OrtAllocator;
typedef struct OrtMemoryInfo OrtMemoryInfo;
typedef struct OrtValue OrtValue;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtModelMetadata OrtModelMetadata;

typedef const char* (ORT_CALL* fn_get_error_message)(const OrtStatus*);
typedef OrtStatus* (ORT_CALL* fn_create_env)(int, const char*, OrtEnv**);
typedef OrtStatus* (ORT_CALL* fn_create_session)(const OrtEnv*, const wchar_t*, const OrtSessionOptions*, OrtSession**);
typedef OrtStatus* (ORT_CALL* fn_run)(OrtSession*, void*, const char* const*, const OrtValue* const*, size_t,
                                      const char* const*, size_t, OrtValue**);
typedef OrtStatus* (ORT_CALL* fn_create_session_options)(OrtSessionOptions**);
typedef OrtStatus* (ORT_CALL* fn_set_execution_mode)(OrtSessionOptions*, int);
typedef OrtStatus* (ORT_CALL* fn_set_threads)(OrtSessionOptions*, int);
typedef OrtStatus* (ORT_CALL* fn_enable_cpu_arena)(OrtSessionOptions*);
typedef OrtStatus* (ORT_CALL* fn_set_graph_opt)(OrtSessionOptions*, int);
typedef OrtStatus* (ORT_CALL* fn_session_get_name)(const OrtSession*, size_t, const OrtAllocator*, char**);
typedef OrtStatus* (ORT_CALL* fn_create_tensor)(const OrtMemoryInfo*, void*, size_t, const int64_t*, size_t, int, OrtValue**);
typedef OrtStatus* (ORT_CALL* fn_get_mutable_data)(OrtValue*, void**);
typedef OrtStatus* (ORT_CALL* fn_get_elem_type)(const OrtTensorTypeAndShapeInfo*, int*);
typedef OrtStatus* (ORT_CALL* fn_get_dims_count)(const OrtTensorTypeAndShapeInfo*, size_t*);
typedef OrtStatus* (ORT_CALL* fn_get_dims)(const OrtTensorTypeAndShapeInfo*, int64_t*, size_t);
typedef OrtStatus* (ORT_CALL* fn_get_type_and_shape)(const OrtValue*, OrtTensorTypeAndShapeInfo**);
typedef OrtStatus* (ORT_CALL* fn_create_cpu_memory_info)(int, int, OrtMemoryInfo**);
typedef void (ORT_CALL* fn_allocator_free)(OrtAllocator*, void*);
typedef OrtStatus* (ORT_CALL* fn_get_default_allocator)(OrtAllocator**);
typedef void (ORT_CALL* fn_release)(void*);
typedef OrtStatus* (ORT_CALL* fn_session_get_model_metadata)(const OrtSession*, OrtModelMetadata**);
typedef OrtStatus* (ORT_CALL* fn_lookup_custom_metadata)(const OrtModelMetadata*, const OrtAllocator*, const char*, char**);
typedef OrtStatus* (ORT_CALL* fn_append_ep)(OrtSessionOptions*, const char*, const char* const*, const char* const*, size_t);

#define SLOT(n) void* _slot##n;

struct OrtApi24 {
  SLOT(1) SLOT(2)
  fn_get_error_message GetErrorMessage; /* 3 */
  fn_create_env CreateEnv; /* 4 */
  SLOT(5)
  SLOT(6)
  SLOT(7)
  fn_create_session CreateSession; /* 8 */
  SLOT(9)
  fn_run Run; /* 10 */
  fn_create_session_options CreateSessionOptions; /* 11 */
  SLOT(12)
  SLOT(13)
  fn_set_execution_mode SetSessionExecutionMode; /* 14 */
  SLOT(15)
  SLOT(16)
  SLOT(17)
  SLOT(18)
  fn_enable_cpu_arena EnableCpuMemArena; /* 19 */
  SLOT(20)
  SLOT(21)
  SLOT(22)
  SLOT(23)
  fn_set_graph_opt SetSessionGraphOptimizationLevel; /* 24 */
  fn_set_threads SetIntraOpNumThreads; /* 25 */
  fn_set_threads SetInterOpNumThreads; /* 26 */
  SLOT(27)
  SLOT(28)
  SLOT(29)
  SLOT(30)
  SLOT(31)
  SLOT(32)
  SLOT(33)
  SLOT(34)
  SLOT(35)
  SLOT(36)
  fn_session_get_name SessionGetInputName; /* 37 */
  fn_session_get_name SessionGetOutputName; /* 38 */
  SLOT(39)
  SLOT(40)
  SLOT(41)
  SLOT(42)
  SLOT(43)
  SLOT(44)
  SLOT(45)
  SLOT(46)
  SLOT(47)
  SLOT(48)
  SLOT(49)
  fn_create_tensor CreateTensorWithDataAsOrtValue; /* 50 */
  SLOT(51)
  fn_get_mutable_data GetTensorMutableData; /* 52 */
  SLOT(53)
  SLOT(54)
  SLOT(55)
  SLOT(56)
  SLOT(57)
  SLOT(58)
  SLOT(59)
  SLOT(60)
  fn_get_elem_type GetTensorElementType; /* 61 */
  fn_get_dims_count GetDimensionsCount; /* 62 */
  fn_get_dims GetDimensions; /* 63 */
  SLOT(64)
  SLOT(65)
  fn_get_type_and_shape GetTensorTypeAndShape; /* 66 */
  SLOT(67)
  SLOT(68)
  SLOT(69)
  fn_create_cpu_memory_info CreateCpuMemoryInfo; /* 70 */
  SLOT(71)
  SLOT(72)
  SLOT(73)
  SLOT(74)
  SLOT(75)
  SLOT(76)
  fn_allocator_free AllocatorFree; /* 77 */
  SLOT(78)
  fn_get_default_allocator GetAllocatorWithDefaultOptions; /* 79 */
  SLOT(80)
  SLOT(81)
  SLOT(82)
  SLOT(83)
  SLOT(84)
  SLOT(85)
  SLOT(86)
  SLOT(87)
  SLOT(88)
  SLOT(89)
  SLOT(90)
  SLOT(91)
  SLOT(92)
  fn_release ReleaseEnv; /* 93 */
  fn_release ReleaseStatus; /* 94 */
  fn_release ReleaseMemoryInfo; /* 95 */
  fn_release ReleaseSession; /* 96 */
  fn_release ReleaseValue; /* 97 */
  SLOT(98)
  SLOT(99)
  fn_release ReleaseTensorTypeAndShapeInfo; /* 100 */
  fn_release ReleaseSessionOptions; /* 101 */
  SLOT(102)
  SLOT(103)
  SLOT(104)
  SLOT(105)
  SLOT(106)
  SLOT(107)
  SLOT(108)
  SLOT(109)
  SLOT(110)
  SLOT(111)
  fn_session_get_model_metadata SessionGetModelMetadata; /* 112 */
  SLOT(113)
  SLOT(114)
  SLOT(115)
  SLOT(116)
  fn_lookup_custom_metadata ModelMetadataLookupCustomMetadataMap; /* 117 */
  SLOT(118)
  fn_release ReleaseModelMetadata; /* 119 */
  SLOT(120)
  SLOT(121)
  SLOT(122)
  SLOT(123)
  SLOT(124)
  SLOT(125)
  SLOT(126)
  SLOT(127)
  SLOT(128)
  SLOT(129)
  SLOT(130)
  SLOT(131)
  SLOT(132)
  SLOT(133)
  SLOT(134)
  SLOT(135)
  SLOT(136)
  SLOT(137)
  SLOT(138)
  SLOT(139)
  SLOT(140)
  SLOT(141)
  SLOT(142)
  SLOT(143)
  SLOT(144)
  SLOT(145)
  SLOT(146)
  SLOT(147)
  SLOT(148)
  SLOT(149)
  SLOT(150)
  SLOT(151)
  SLOT(152)
  SLOT(153)
  SLOT(154)
  SLOT(155)
  SLOT(156)
  SLOT(157)
  SLOT(158)
  SLOT(159)
  SLOT(160)
  SLOT(161)
  SLOT(162)
  SLOT(163)
  SLOT(164)
  SLOT(165)
  SLOT(166)
  SLOT(167)
  SLOT(168)
  SLOT(169)
  SLOT(170)
  SLOT(171)
  SLOT(172)
  SLOT(173)
  SLOT(174)
  SLOT(175)
  SLOT(176)
  SLOT(177)
  SLOT(178)
  SLOT(179)
  SLOT(180)
  SLOT(181)
  SLOT(182)
  SLOT(183)
  SLOT(184)
  SLOT(185)
  SLOT(186)
  SLOT(187)
  SLOT(188)
  SLOT(189)
  SLOT(190)
  SLOT(191)
  SLOT(192)
  SLOT(193)
  SLOT(194)
  SLOT(195)
  SLOT(196)
  SLOT(197)
  SLOT(198)
  SLOT(199)
  SLOT(200)
  SLOT(201)
  SLOT(202)
  SLOT(203)
  SLOT(204)
  SLOT(205)
  SLOT(206)
  SLOT(207)
  SLOT(208)
  SLOT(209)
  SLOT(210)
  SLOT(211)
  SLOT(212)
  SLOT(213)
  SLOT(214)
  SLOT(215)
  SLOT(216)
  fn_append_ep SessionOptionsAppendExecutionProvider; /* 217 */
};

struct OrtApiBase24 {
  const struct OrtApi24* (ORT_CALL* GetApi)(uint32_t version);
  const char* (ORT_CALL* GetVersionString)(void);
};

typedef struct MyOrtSession {
  OrtSession* session;
  OrtMemoryInfo* mem_info;
  char input_name[128];
  char output_name[128];
} MyOrtSession;

static HMODULE g_dml_dll = NULL;
static const struct OrtApi24* g_dml_api = NULL;
static OrtEnv* g_dml_env = NULL;
static OrtAllocator* g_dml_allocator = NULL;
static OrtMemoryInfo* g_dml_mem_info = NULL;
static char g_dml_version[64] = {0};

static void set_err(char* err_buf, int err_len, const char* msg) {
  if (err_buf && err_len > 0) {
    strncpy_s(err_buf, (size_t)err_len, msg ? msg : "unknown ORT DML error", (size_t)(err_len - 1));
  }
}
static int check_status(OrtStatus* st, char* err_buf, int err_len) {
  if (st == NULL) return ORT_STATUS_OK;
  const char* msg = g_dml_api ? g_dml_api->GetErrorMessage(st) : "ORT status error";
  set_err(err_buf, err_len, msg);
  g_dml_api->ReleaseStatus(st);
  return -1;
}

int mydml_init(const char* dll_path, char* err_buf, int err_len) {
  if (g_dml_api != NULL) return 0;
  if (!dll_path || !*dll_path) { set_err(err_buf, err_len, "empty DML onnxruntime.dll path"); return -1; }
  char dir[MAX_PATH];
  strncpy_s(dir, sizeof(dir), dll_path, _TRUNCATE);
  char* slash = strrchr(dir, '\\');
  if (slash) *slash = '\0';
  SetDllDirectoryA(dir);
  g_dml_dll = LoadLibraryExA(dll_path, NULL,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (!g_dml_dll) g_dml_dll = LoadLibraryA(dll_path);
  if (!g_dml_dll) { set_err(err_buf, err_len, "LoadLibraryA failed for DML onnxruntime.dll"); return -1; }
  typedef const struct OrtApiBase24* (ORT_CALL* fn_get_api_base)(void);
  fn_get_api_base get_base = (fn_get_api_base)GetProcAddress(g_dml_dll, "OrtGetApiBase");
  if (!get_base) { set_err(err_buf, err_len, "OrtGetApiBase not found"); return -1; }
  const struct OrtApiBase24* base = get_base();
  if (!base) { set_err(err_buf, err_len, "OrtGetApiBase returned NULL"); return -1; }
  g_dml_api = base->GetApi(ORT_API_VERSION);
  if (!g_dml_api) { set_err(err_buf, err_len, "OrtApi version 24 unsupported by DML DLL"); return -1; }
  const char* ver = base->GetVersionString();
  strncpy_s(g_dml_version, sizeof(g_dml_version), ver ? ver : "unknown", _TRUNCATE);
  if (check_status(g_dml_api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "selfinferdml", &g_dml_env), err_buf, err_len) != 0) return -1;
  if (check_status(g_dml_api->GetAllocatorWithDefaultOptions(&g_dml_allocator), err_buf, err_len) != 0) return -1;
  if (check_status(g_dml_api->CreateCpuMemoryInfo(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &g_dml_mem_info), err_buf, err_len) != 0) return -1;
  return 0;
}
const char* mydml_version(void) { return g_dml_version; }
void mydml_shutdown(void) {
  if (g_dml_api) {
    if (g_dml_mem_info) g_dml_api->ReleaseMemoryInfo(g_dml_mem_info);
    if (g_dml_env) g_dml_api->ReleaseEnv(g_dml_env);
  }
  g_dml_mem_info = NULL; g_dml_env = NULL; g_dml_allocator = NULL; g_dml_api = NULL;
  if (g_dml_dll) { FreeLibrary(g_dml_dll); g_dml_dll = NULL; }
  SetDllDirectoryA(NULL);
}

static int utf8_to_wide(const char* utf8, wchar_t** out) {
  int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, NULL, 0);
  if (n <= 0) return -1;
  wchar_t* w = (wchar_t*)calloc((size_t)n, sizeof(wchar_t));
  if (!w) return -1;
  if (MultiByteToWideChar(CP_UTF8, 0, utf8, -1, w, n) <= 0) { free(w); return -1; }
  *out = w; return 0;
}

void* mydml_create_session(const char* model_path, int intra_threads, int use_dml, char* err_buf, int err_len) {
  if (!g_dml_api || !model_path) { set_err(err_buf, err_len, "ORT DML not initialized"); return NULL; }
  wchar_t* wide = NULL;
  if (utf8_to_wide(model_path, &wide) != 0) { set_err(err_buf, err_len, "UTF-8 to UTF-16 path failed"); return NULL; }
  OrtSessionOptions* opts = NULL;
  OrtSession* session = NULL;
  if (check_status(g_dml_api->CreateSessionOptions(&opts), err_buf, err_len) != 0) { free(wide); return NULL; }
  int threads = intra_threads > 0 ? intra_threads : 4;
  check_status(g_dml_api->SetIntraOpNumThreads(opts, threads), err_buf, err_len);
  check_status(g_dml_api->SetInterOpNumThreads(opts, 1), err_buf, err_len);
  check_status(g_dml_api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), err_buf, err_len);
  check_status(g_dml_api->EnableCpuMemArena(opts), err_buf, err_len);
  if (use_dml) {
    OrtStatus* st = g_dml_api->SessionOptionsAppendExecutionProvider(opts, "DmlExecutionProvider", NULL, NULL, 0);
    if (check_status(st, err_buf, err_len) != 0) {
      g_dml_api->ReleaseSessionOptions(opts); free(wide); return NULL;
    }
  }
  OrtStatus* st = g_dml_api->CreateSession(g_dml_env, wide, opts, &session);
  g_dml_api->ReleaseSessionOptions(opts);
  free(wide);
  if (check_status(st, err_buf, err_len) != 0) return NULL;
  MyOrtSession* ms = (MyOrtSession*)calloc(1, sizeof(MyOrtSession));
  if (!ms) { g_dml_api->ReleaseSession(session); set_err(err_buf, err_len, "out of memory"); return NULL; }
  ms->session = session; ms->mem_info = g_dml_mem_info;
  char* in_name = NULL; char* out_name = NULL;
  if (check_status(g_dml_api->SessionGetInputName(session, 0, g_dml_allocator, &in_name), err_buf, err_len) == 0 && in_name) {
    strncpy_s(ms->input_name, sizeof(ms->input_name), in_name, _TRUNCATE);
    g_dml_api->AllocatorFree(g_dml_allocator, in_name);
  }
  if (check_status(g_dml_api->SessionGetOutputName(session, 0, g_dml_allocator, &out_name), err_buf, err_len) == 0 && out_name) {
    strncpy_s(ms->output_name, sizeof(ms->output_name), out_name, _TRUNCATE);
    g_dml_api->AllocatorFree(g_dml_allocator, out_name);
  }
  if (!ms->input_name[0]) strncpy_s(ms->input_name, sizeof(ms->input_name), "input", _TRUNCATE);
  if (!ms->output_name[0]) strncpy_s(ms->output_name, sizeof(ms->output_name), "output", _TRUNCATE);
  return ms;
}

void mydml_release_session(void* s) {
  if (!s || !g_dml_api) return;
  MyOrtSession* ms = (MyOrtSession*)s;
  if (ms->session) g_dml_api->ReleaseSession(ms->session);
  free(ms);
}

int mydml_get_characters(void* s, char* out_buf, int out_len, char* err_buf, int err_len) {
  if (!s || !g_dml_api) { set_err(err_buf, err_len, "ORT DML not initialized"); return -1; }
  MyOrtSession* ms = (MyOrtSession*)s;
  OrtModelMetadata* md = NULL;
  if (check_status(g_dml_api->SessionGetModelMetadata(ms->session, &md), err_buf, err_len) != 0) return -1;
  char* value = NULL;
  OrtStatus* st = g_dml_api->ModelMetadataLookupCustomMetadataMap(md, g_dml_allocator, "character", &value);
  if (check_status(st, err_buf, err_len) != 0) { g_dml_api->ReleaseModelMetadata(md); return -1; }
  if (!value) { set_err(err_buf, err_len, "metadata key 'character' missing"); g_dml_api->ReleaseModelMetadata(md); return -1; }
  int n = (int)strlen(value);
  if (out_buf && out_len > 0) strncpy_s(out_buf, (size_t)out_len, value, (size_t)(out_len - 1));
  g_dml_api->AllocatorFree(g_dml_allocator, value);
  g_dml_api->ReleaseModelMetadata(md);
  return n;
}

int mydml_run(void* s, const float* input, const int64_t* shape, int shape_len,
              float** out_data, int64_t* out_shape, int max_out_dims,
              char* err_buf, int err_len) {
  if (!s || !g_dml_api || !input || !shape || shape_len <= 0) {
    set_err(err_buf, err_len, "invalid run arguments"); return -1;
  }
  MyOrtSession* ms = (MyOrtSession*)s;
  size_t elems = 1;
  for (int i = 0; i < shape_len; i++) elems *= (size_t)shape[i];
  OrtValue* in_val = NULL; OrtValue* out_val = NULL;
  OrtTensorTypeAndShapeInfo* info = NULL; float* copy = NULL; int rc = -1;
  if (check_status(g_dml_api->CreateTensorWithDataAsOrtValue(
          ms->mem_info, (void*)input, elems * sizeof(float), shape, (size_t)shape_len,
          ONNX_FLOAT, &in_val), err_buf, err_len) != 0) goto done;
  const char* in_names[1] = {ms->input_name};
  const OrtValue* in_vals[1] = {in_val};
  const char* out_names[1] = {ms->output_name};
  OrtValue* out_vals[1] = {NULL};
  if (check_status(g_dml_api->Run(ms->session, NULL, in_names, in_vals, 1, out_names, 1, out_vals),
                   err_buf, err_len) != 0) goto done;
  out_val = out_vals[0];
  if (!out_val) { set_err(err_buf, err_len, "ORT returned NULL output"); goto done; }
  if (check_status(g_dml_api->GetTensorTypeAndShape(out_val, &info), err_buf, err_len) != 0) goto done;
  int elem_type = 0;
  if (check_status(g_dml_api->GetTensorElementType(info, &elem_type), err_buf, err_len) != 0) goto done;
  if (elem_type != ONNX_FLOAT) { set_err(err_buf, err_len, "unexpected non-float output tensor"); goto done; }
  size_t dims = 0;
  if (check_status(g_dml_api->GetDimensionsCount(info, &dims), err_buf, err_len) != 0) goto done;
  if (dims > (size_t)max_out_dims) dims = (size_t)max_out_dims;
  if (dims > 0 && check_status(g_dml_api->GetDimensions(info, out_shape, dims), err_buf, err_len) != 0) goto done;
  size_t out_elems = 1;
  for (size_t i = 0; i < dims; i++) out_elems *= (size_t)out_shape[i];
  void* raw = NULL;
  if (check_status(g_dml_api->GetTensorMutableData(out_val, &raw), err_buf, err_len) != 0) goto done;
  copy = (float*)malloc(out_elems * sizeof(float));
  if (!copy) { set_err(err_buf, err_len, "out of memory copying output"); goto done; }
  memcpy(copy, raw, out_elems * sizeof(float));
  *out_data = copy; rc = (int)dims;
done:
  if (info) g_dml_api->ReleaseTensorTypeAndShapeInfo(info);
  if (out_val) g_dml_api->ReleaseValue(out_val);
  if (in_val) g_dml_api->ReleaseValue(in_val);
  return rc;
}
void mydml_free_output(float* data) { free(data); }
