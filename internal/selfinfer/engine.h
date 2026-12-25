#ifndef MYAGENT_SELFINFER_ENGINE_H
#define MYAGENT_SELFINFER_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 返回整数数组：[logicalCount, pCoreCount, eCoreCount, hasAvx2, hasAvxvnni,
//               pCoreLogical..., pCoreSMT..., eCoreLogical...]；bufLen 不足时返回所需长度正数（负数表示错误）。
int si_cpu_info(int* buf, int bufLen);

// quantMode: 0 = W8A8 int8 VNNI, 1 = FP32 AVX2
// outputMode: 0 = 完整 softmax 概率 (N*T*C floats), 2 = 每步 (prob, classIdx) 两 float 紧凑输出 (N*T*2 floats)
void* si_create(const char* wbinPath, const char* graphPath, int threads,
                const int* cpuIds, int nCpu, int quantMode, int outputMode,
                char* err, int errLen);
int si_set_affinity(void* handle, const int* cpuIds, int nCpu, char* err, int errLen);

// 输入 NCHW float32 [N, C, H, W]；返回元素个数（>0 成功，<=0 失败），outPtr 由 si_free_output 释放。
long long si_run(void* handle, const float* input, int N, int C, int H, int W,
                 float** outPtr, int64_t* outShape, int maxDims,
                 char* err, int errLen);
void si_free_output(float* p);
void si_destroy(void* handle);

// 单算子 GEMM 原型基准：quantMode 0=int8 VNNI，1=FP32 AVX2；返回平均毫秒（含激活量化）。
int si_bench_gemm(int M, int K, int N, int threads, const int* cpuIds, int nCpu,
                  int quantMode, int iters, double* msOut, double* gflopsOut,
                  char* err, int errLen);

#ifdef __cplusplus
}
#endif

#endif
