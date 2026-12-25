#ifndef MYAGENT_SELFINFER_KERNEL_H
#define MYAGENT_SELFINFER_KERNEL_H

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace selfinfer {

struct TopologyInfo {
    int logicalCount = 0;
    int pCoreCount = 0;   // P-Core 物理核数（EfficiencyClass 最大者）
    int eCoreCount = 0;   // E-Core 物理核数
    std::vector<int> pCoreLogical;   // 每个 P-Core 的主逻辑核编号
    std::vector<int> pCoreSMT;       // 所有 P-Core 逻辑核（含超线程）
    std::vector<int> eCoreLogical;   // 所有 E-Core 逻辑核
};

TopologyInfo detect_topology();
bool has_avxvnni();
bool has_avx2();

// 常驻线程池：支持创建时绑定指定逻辑 CPU（Win32 SetThreadAffinityMask）。
class ThreadPool {
public:
    explicit ThreadPool(int threads, const std::vector<int>& cpuIds);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int thread_count() const { return threads_; }
    // 将 [0, jobs) 个任务并行分派；fn(jobIndex, workerIndex)。
    void run(int jobs, const std::function<void(int, int)>& fn);
    void set_affinity(const std::vector<int>& cpuIds);

private:
    struct Impl;
    Impl* p_;
    int threads_;
};

// 预打包 int8 权重（per-output-channel 对称量化 + AVX-VNNI 16 列分块打包）。
struct PackedWeightI8 {
    int N = 0;        // 输出列数（逻辑 N）
    int K = 0;        // 归约维 K（未 padding）
    int Np = 0;       // 16 对齐后的 N
    int Kp = 0;       // 4 对齐后的 K
    std::vector<int8_t> packed;  // panel(Np/16) × kg(Kp/4) × 2(half) × 8(lane) × 4(byte of k)
    std::vector<int32_t> corr;   // Np/8 组，每组 8 个 int32 = 128 * colSum
    std::vector<float> wScale;   // Np（尾部补 0）
    std::vector<float> bias;     // Np（无 bias 补 0）
    std::vector<float> wScale8;  // 按 (panel, half, lane) 排列的 scale，与 corr 同序（即 Np 顺序）
};

void quantize_pack_weight_i8(const float* w_kn, int K, int N, bool hasBias, const float* bias, PackedWeightI8& out);
// w_kn: [K, N] 行主序（ONNX MatMul 权重原布局）；若传入 [N, K] 行主序需先用 transpose_w

void quantize_pack_weight_nk(const float* w_nk, int N, int K, bool hasBias, const float* bias, PackedWeightI8& out);
// w_nk: [N, K] 行主序（Conv 权重展开成 [outCh, K] 布局）

// 可选 Conv epilogue：把 HardSwish 逐元素链下沉到 Conv 写回寄存器阶段。
// 数学形式（全部为标量常数，严格不引入 FMA，除法保持 div）：
//   a = x * s; b = a + t; c = b + three; d = clip(c, lo, hi);
//   e = b * d; f = e / six; g = f * m; h = g + b2
struct ConvEpilogueParams {
    bool enabled = false;
    float s = 1.f, t = 0.f, three = 3.f, lo = 0.f, hi = 6.f, six = 6.f, m = 1.f, b2 = 0.f;
};

// AVX-VNNI int8 GEMM：C[M, N] = A_f32[M, K] @ W。threads <= 1 或 pool==nullptr 时单线程。
// ep != nullptr 时在写回 C 之前直接对元素应用 epilogue（C 物理行主序 [M, N]）。
// gateIn != nullptr 时在激活量化前对 A 的每行乘通道门控：row m 对应 gateIn[(m/gateSpatial)*K + k]。
// 门控乘法逐元素独立，与先生成 Y=A*gate 再量化 Y 的结果逐位一致。要求 gateSpatial > 0。
void gemm_i8_vnni(const float* A, int M, int K, const PackedWeightI8& pw, float* C,
                  ThreadPool* pool, const ConvEpilogueParams* ep = nullptr,
                  const float* gateIn = nullptr, int gateSpatial = 0);

// 分类头专用：INT8 VNNI GEMM + biasAdd[N] + 在线 Softmax + 首次 argmax 直接写 compactOut[M*2]。
// 全程只在 L1 驻留的 4x16 小块上运行，不物化 (M, N) logits 张量，也不写回完整 Softmax 概率。
// compactOut[2*r] = 1/sum(exp(x-max)), compactOut[2*r+1] = first argmax。
void gemm_i8_vnni_compact_sm(const float* A, int M, int K, const PackedWeightI8& pw,
                             const float* biasAdd, float* compactOut, ThreadPool* pool);

// AVX2 FP32 GEMM 对照内核：C[M, N] = A[M, K] @ W_kn[K, N]。
struct PackedWeightF32 {
    int N = 0, K = 0;
    std::vector<float> bPanel; // (N/16 panels) × K × 16
    std::vector<float> bias;
};
void pack_weight_f32(const float* w_kn, int K, int N, bool hasBias, const float* bias, PackedWeightF32& out);
void gemm_f32_avx2(const float* A, int M, int K, const PackedWeightF32& pw, float* C, ThreadPool* pool,
                   const ConvEpilogueParams* ep = nullptr);

void nchw_to_nhwc(const float* src, float* dst, int N, int C, int H, int W);
void nhwc_to_nchw(const float* src, float* dst, int N, int C, int H, int W);

} // namespace selfinfer

#endif
