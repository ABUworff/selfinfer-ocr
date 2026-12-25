//go:build ocr
/*
 * OpenVINO C API 薄桥：通过 LoadLibraryExA/GetProcAddress 动态加载官方 openvino_c.dll。
 * 仅允许在 parser.exe（CGO_ENABLED=1, -tags ocr）中使用。
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "shim.h"

typedef int64_t ov_rank_or_dim_min;
typedef struct { int64_t min; int64_t max; } ov_dim_t;
typedef struct { ov_dim_t rank; ov_dim_t* dims; } ov_pshape_t;
typedef struct { int64_t rank; int64_t* dims; } ov_shape_t;

typedef void* ov_core_t;
typedef void* ov_model_t;
typedef void* ov_compiled_model_t;
typedef void* ov_infer_request_t;
typedef void* ov_tensor_t;

typedef int (WINAPI *fn_status_int)(void);
typedef int (*fn_core_create)(ov_core_t**);
typedef void (*fn_core_free)(ov_core_t*);
typedef int (*fn_read_model)(const ov_core_t*, const char*, const char*, ov_model_t**);
typedef void (*fn_model_free)(ov_model_t*);
typedef int (*fn_pshape_create)(int64_t, const ov_dim_t*, ov_pshape_t*);
typedef void (*fn_pshape_free)(ov_pshape_t*);
typedef int (*fn_reshape_single)(const ov_model_t*, const ov_pshape_t);
typedef int (*fn_compile_model)(const ov_core_t*, const ov_model_t*, const char*, size_t, ov_compiled_model_t**, ...);
typedef void (*fn_compiled_free)(ov_compiled_model_t*);
typedef int (*fn_create_req)(const ov_compiled_model_t*, ov_infer_request_t**);
typedef void (*fn_req_free)(ov_infer_request_t*);
typedef int (*fn_set_input_tensor)(ov_infer_request_t*, const ov_tensor_t*);
typedef int (*fn_get_out_by_idx)(const ov_infer_request_t*, size_t, ov_tensor_t**);
typedef int (*fn_req_infer)(ov_infer_request_t*);
typedef int (*fn_tensor_host)(int, const ov_shape_t, void*, ov_tensor_t**);
typedef int (*fn_tensor_shape)(const ov_tensor_t*, ov_shape_t*);
typedef int (*fn_tensor_data)(const ov_tensor_t*, void**);
typedef void (*fn_tensor_free)(ov_tensor_t*);
typedef void (*fn_shape_free)(ov_shape_t*);
typedef const char* (*fn_error_info)(int);

static HMODULE g_ov_dll = NULL;
static fn_core_free g_core_free = NULL;
static fn_compiled_free g_compiled_free = NULL;
static fn_req_free g_req_free = NULL;
static fn_model_free g_model_free = NULL;
static fn_tensor_free g_tensor_free = NULL;
static fn_shape_free g_shape_free = NULL;
static fn_error_info g_error_info = NULL;
static ov_core_t* g_core = NULL;

static void set_err(char* err, int err_len, const char* prefix, int code) {
    const char* info = g_error_info ? g_error_info(code) : "unknown";
    if (err && err_len > 0) {
        _snprintf(err, (size_t)err_len - 1, "%s (code=%d: %s)", prefix, code, info ? info : "");
        err[err_len - 1] = '\0';
    }
}

int ov_e_init(const char* dll_path, char* err, int err_len) {
    if (g_core) return 0;
    char dir[MAX_PATH];
    strncpy(dir, dll_path, MAX_PATH - 1);
    dir[MAX_PATH - 1] = '\0';
    char* slash = strrchr(dir, '\\');
    if (!slash) slash = strrchr(dir, '/');
    if (slash) *slash = '\0';

    // 让 openvino_c.dll 的同级依赖（openvino.dll/tbb12.dll）与后续插件解析到同一目录
    SetDllDirectoryA(dir);
    g_ov_dll = LoadLibraryExA(dll_path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!g_ov_dll) {
        if (err && err_len > 0) _snprintf(err, err_len - 1, "LoadLibrary openvino_c.dll 失败 winErr=%lu", GetLastError());
        return -1;
    }
    fn_core_create p_core_create = (fn_core_create)GetProcAddress(g_ov_dll, "ov_core_create");
    g_core_free = (fn_core_free)GetProcAddress(g_ov_dll, "ov_core_free");
    g_compiled_free = (fn_compiled_free)GetProcAddress(g_ov_dll, "ov_compiled_model_free");
    g_req_free = (fn_req_free)GetProcAddress(g_ov_dll, "ov_infer_request_free");
    g_model_free = (fn_model_free)GetProcAddress(g_ov_dll, "ov_model_free");
    g_tensor_free = (fn_tensor_free)GetProcAddress(g_ov_dll, "ov_tensor_free");
    g_shape_free = (fn_shape_free)GetProcAddress(g_ov_dll, "ov_shape_free");
    g_error_info = (fn_error_info)GetProcAddress(g_ov_dll, "ov_get_error_info");
    fn_pshape_create p_pshape_create = (fn_pshape_create)GetProcAddress(g_ov_dll, "ov_partial_shape_create");
    fn_pshape_free g_pshape_free_tmp = (fn_pshape_free)GetProcAddress(g_ov_dll, "ov_partial_shape_free");
    (void)p_pshape_create; (void)g_pshape_free_tmp;
    if (!p_core_create || !g_core_free || !g_compiled_free || !g_req_free ||
        !g_model_free || !g_tensor_free || !g_error_info) {
        if (err && err_len > 0) _snprintf(err, err_len - 1, "GetProcAddress 核心符号缺失");
        return -2;
    }
    int rc = p_core_create(&g_core);
    if (rc != 0 || !g_core) {
        set_err(err, err_len, "ov_core_create 失败", rc);
        return -3;
    }
    return 0;
}

void ov_e_shutdown(void) {
    if (g_core && g_core_free) {
        g_core_free(g_core);
        g_core = NULL;
    }
}

void* ov_e_compile_width(const char* onnx_path, int w, int max_batch,
                         const char* const* prop_pairs, int pair_count,
                         char* err, int err_len) {
    if (!g_core) {
        if (err && err_len > 0) _snprintf(err, err_len - 1, "OpenVINO Core 未初始化");
        return NULL;
    }
    fn_read_model p_read = (fn_read_model)GetProcAddress(g_ov_dll, "ov_core_read_model");
    fn_pshape_create p_ps_create = (fn_pshape_create)GetProcAddress(g_ov_dll, "ov_partial_shape_create");
    fn_pshape_free p_ps_free = (fn_pshape_free)GetProcAddress(g_ov_dll, "ov_partial_shape_free");
    fn_reshape_single p_reshape = (fn_reshape_single)GetProcAddress(g_ov_dll, "ov_model_reshape_single_input");
    fn_compile_model p_compile = (fn_compile_model)GetProcAddress(g_ov_dll, "ov_core_compile_model");

    ov_model_t* model = NULL;
    int rc = p_read(g_core, onnx_path, NULL, &model);
    if (rc != 0 || !model) { set_err(err, err_len, "ov_core_read_model 失败", rc); return NULL; }

    ov_dim_t dims[4] = {{1, max_batch}, {3, 3}, {48, 48}, {w, w}};
    ov_pshape_t ps;
    memset(&ps, 0, sizeof(ps));
    rc = p_ps_create(4, dims, &ps);
    if (rc != 0) { g_model_free(model); set_err(err, err_len, "partial_shape 创建失败", rc); return NULL; }
    rc = p_reshape(model, ps);
    p_ps_free(&ps);
    if (rc != 0) { g_model_free(model); set_err(err, err_len, "reshape 失败", rc); return NULL; }

    // 固定 6 个槽位，按 pair_count 调用对应数量的键值对（property_args_size = 键值对数）
    const char* k[6]; const char* v[6];
    int n = 0;
    for (int i = 0; i < pair_count && n < 6; i++) {
        if (prop_pairs[i * 2] && prop_pairs[i * 2 + 1]) {
            k[n] = prop_pairs[i * 2];
            v[n] = prop_pairs[i * 2 + 1];
            n++;
        }
    }
    // OpenVINO C API property_args_size 语义为 const char* 参数总个数（键值对数*2），并追加 NULL 安全尾
    size_t nargs = (size_t)(n * 2);
    ov_compiled_model_t* cm = NULL;
    if (n == 0) rc = p_compile(g_core, model, "CPU", 0, &cm, NULL, NULL);
    else if (n == 1) rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], NULL, NULL);
    else if (n == 2) rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], k[1], v[1], NULL, NULL);
    else if (n == 3) rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], k[1], v[1], k[2], v[2], NULL, NULL);
    else if (n == 4) rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], k[1], v[1], k[2], v[2], k[3], v[3], NULL, NULL);
    else if (n == 5) rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], k[1], v[1], k[2], v[2], k[3], v[3], k[4], v[4], NULL, NULL);
    else rc = p_compile(g_core, model, "CPU", nargs, &cm, k[0], v[0], k[1], v[1], k[2], v[2], k[3], v[3], k[4], v[4], k[5], v[5], NULL, NULL);

    g_model_free(model);
    if (rc != 0 || !cm) { set_err(err, err_len, "ov_core_compile_model 失败", rc); return NULL; }
    return cm;
}

void ov_e_free_compiled(void* cm) {
    if (cm && g_compiled_free) g_compiled_free((ov_compiled_model_t*)cm);
}

void* ov_e_new_req(void* cm, char* err, int err_len) {
    if (!cm) return NULL;
    fn_create_req p_create_req = (fn_create_req)GetProcAddress(g_ov_dll, "ov_compiled_model_create_infer_request");
    ov_infer_request_t* req = NULL;
    int rc = p_create_req((ov_compiled_model_t*)cm, &req);
    if (rc != 0 || !req) { set_err(err, err_len, "create_infer_request 失败", rc); return NULL; }
    return req;
}

void ov_e_free_req(void* req) {
    if (req && g_req_free) g_req_free((ov_infer_request_t*)req);
}

int ov_e_run_compact(void* req, const float* input, int n, int w,
                     float** out_buf, int* out_tsteps, int* out_len,
                     char* err, int err_len) {
    fn_tensor_host p_thost = (fn_tensor_host)GetProcAddress(g_ov_dll, "ov_tensor_create_from_host_ptr");
    fn_set_input_tensor p_set_in = (fn_set_input_tensor)GetProcAddress(g_ov_dll, "ov_infer_request_set_input_tensor");
    fn_get_out_by_idx p_out = (fn_get_out_by_idx)GetProcAddress(g_ov_dll, "ov_infer_request_get_output_tensor_by_index");
    fn_req_infer p_infer = (fn_req_infer)GetProcAddress(g_ov_dll, "ov_infer_request_infer");
    fn_tensor_shape p_tshape = (fn_tensor_shape)GetProcAddress(g_ov_dll, "ov_tensor_get_shape");
    fn_tensor_data p_tdata = (fn_tensor_data)GetProcAddress(g_ov_dll, "ov_tensor_data");

    int64_t dims[4] = {n, 3, 48, w};
    ov_shape_t shape = {4, dims};
    ov_tensor_t* tin = NULL;
    int rc = p_thost(4 /* F32 */, shape, (void*)input, &tin);
    if (rc != 0 || !tin) { set_err(err, err_len, "创建输入 tensor 失败", rc); return -1; }
    rc = p_set_in((ov_infer_request_t*)req, tin);
    if (rc != 0) { g_tensor_free(tin); set_err(err, err_len, "set_input_tensor 失败", rc); return -2; }
    rc = p_infer((ov_infer_request_t*)req);
    if (rc != 0) { g_tensor_free(tin); set_err(err, err_len, "infer 失败", rc); return -3; }

    ov_tensor_t* tout = NULL;
    rc = p_out((ov_infer_request_t*)req, 0, &tout);
    if (rc != 0 || !tout) { g_tensor_free(tin); set_err(err, err_len, "get_output_tensor 失败", rc); return -4; }
    ov_shape_t oshape = {0, NULL};
    rc = p_tshape(tout, &oshape);
    if (rc != 0 || oshape.rank != 3) {
        if (oshape.dims && g_shape_free) g_shape_free(&oshape);
        g_tensor_free(tout); g_tensor_free(tin);
        set_err(err, err_len, "输出 shape 异常", rc);
        return -5;
    }
    int tsteps = (int)oshape.dims[1];
    int classes = (int)oshape.dims[2];
    if (g_shape_free) g_shape_free(&oshape);
    const float* src = NULL;
    rc = p_tdata(tout, (void**)&src);
    if (rc != 0 || !src) {
        g_tensor_free(tout); g_tensor_free(tin);
        set_err(err, err_len, "tensor_data 失败", rc);
        return -6;
    }
    int rows = n * tsteps;
    float* dst = (float*)malloc((size_t)rows * 2 * sizeof(float));
    for (int r = 0; r < rows; r++) {
        const float* row = src + (size_t)r * classes;
        float bestP = row[0];
        int best = 0;
        for (int c = 1; c < classes; c++) {
            float p = row[c];
            if (p > bestP) { bestP = p; best = c; }
        }
        dst[2 * r] = bestP;
        dst[2 * r + 1] = (float)best;
    }
    g_tensor_free(tout);
    g_tensor_free(tin);
    *out_buf = dst;
    *out_tsteps = tsteps;
    *out_len = rows * 2;
    return 0;
}

void ov_e_free_buf(void* p) {
    if (p) free(p);
}
