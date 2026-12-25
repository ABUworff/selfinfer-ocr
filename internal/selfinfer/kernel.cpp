#include "kernel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>

namespace selfinfer {

bool has_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
}

bool has_avxvnni() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("avxvnni") != 0;
}

TopologyInfo detect_topology() {
    TopologyInfo info;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return info;
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return info;
    }
    struct CoreEntry { uint8_t eff; unsigned long long mask; };
    std::vector<CoreEntry> cores;
    uint8_t* p = buf.data();
    uint8_t* end = p + len;
    while (p < end) {
        auto* s = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(p);
        if (s->Relationship == RelationProcessorCore && s->Processor.GroupCount > 0) {
            cores.push_back({s->Processor.EfficiencyClass, s->Processor.GroupMask[0].Mask});
        }
        p += s->Size;
    }
    uint8_t maxEff = 0;
    for (auto& c : cores) if (c.eff > maxEff) maxEff = c.eff;
    for (auto& c : cores) {
        bool isPCore = (c.eff == maxEff);
        if (isPCore) info.pCoreCount++; else info.eCoreCount++;
        bool first = true;
        for (int bit = 0; bit < 64; bit++) {
            if (c.mask & (1ULL << bit)) {
                int logical = bit;
                info.logicalCount = std::max(info.logicalCount, logical + 1);
                if (isPCore) {
                    info.pCoreSMT.push_back(logical);
                    if (first) { info.pCoreLogical.push_back(logical); first = false; }
                } else {
                    info.eCoreLogical.push_back(logical);
                }
            }
        }
    }
    std::sort(info.pCoreLogical.begin(), info.pCoreLogical.end());
    std::sort(info.pCoreSMT.begin(), info.pCoreSMT.end());
    std::sort(info.eCoreLogical.begin(), info.eCoreLogical.end());
    return info;
}

// ---------------------------------------------------------------------------
// 常驻线程池：epoch 代计数 + 自旋优先（spin -> yield -> block）等待。
//
// 背景：旧实现每轮 dispatch 都用 condition_variable 唤醒全部 worker。实测单次
// run() 往返（dispatch + barrier）在 125-410us，worker 睡熟后更慢；b5 里约
// 300 次 run()，这部分几乎全是纯开销。
// 新实现：worker 先在原子 epoch 上自旋，命中后零内核调用；只有长时间空闲才
// 退到 condition_variable。调用方等待 worker 收尾同样先自旋再阻塞。
// 语义保持不变：每个 job 恰好执行一次、调用方参与执行、worker 线程保持钉核、
// 调用方线程不钉核。
// ---------------------------------------------------------------------------
struct ThreadPool::Impl {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cvStart;
    std::condition_variable cvDone;
    std::atomic<uint64_t> epoch{0};      // 每次 run() +1，即一代任务
    std::atomic<int> nextJob{0};
    std::atomic<int> doneCount{0};       // 本代已收尾的 worker 数
    std::atomic<int> sleepers{0};        // 正在阻塞等待的 worker 数
    std::atomic<bool> stop{false};
    const std::function<void(int, int)>* fn = nullptr;
    int jobs = 0;
    int nWorkers = 0;
    std::vector<int> cpuIds;
    std::atomic<int> affVersion{0};

    // worker 自旋预算（_mm_pause 次数）：热路径用长预算命中 epoch，
    // 冷路径（长时间空闲后刚醒）用短预算，尽快入睡避免空转烧 CPU。
    static constexpr int kSpinHot = 10000;        // ~100us
    static constexpr int kSpinCold = 500;         // ~5us
    static constexpr int kYieldIters = 16;        // 自旋用尽后退让给同核线程
    static constexpr int kCallerSpinIters = 4000; // 调用方等待收尾的自旋预算
};

static void apply_current_thread_affinity(const std::vector<int>& cpuIds, int workerIdx) {
    if (cpuIds.empty()) return;
    int cpu = cpuIds[workerIdx % static_cast<int>(cpuIds.size())];
    if (cpu < 0 || cpu >= 64) return;
    DWORD_PTR mask = static_cast<DWORD_PTR>(1ULL << cpu);
    SetThreadAffinityMask(GetCurrentThread(), mask);
}

ThreadPool::ThreadPool(int threads, const std::vector<int>& cpuIds) : threads_(std::max(1, threads)) {
    p_ = new Impl();
    p_->cpuIds = cpuIds;
    p_->nWorkers = threads_ - 1;
    // 不钉死调用方线程（可能是 Go runtime 管理的 OS 线程）
    for (int i = 1; i < threads_; i++) {
        p_->workers.emplace_back([this, i]() {
            // 初始必须是 0（= "尚未处理过任何一代"），不能读当前 epoch：
            // 若 worker 启动晚于第一次 dispatch，读当前值会漏掉那一代 -> 死锁。
            uint64_t localEpoch = 0;
            int lastAffVersion = p_->affVersion.load(std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> lk(p_->mtx);
                apply_current_thread_affinity(p_->cpuIds, i);
            }
            using Clock = std::chrono::steady_clock;
            int spinBudget = Impl::kSpinCold;
            for (;;) {
                // ---- 等待新一代任务 ----
                int spins = spinBudget;
                // 只有热路径（长自旋预算）才做退让；冷路径直接阻塞，避免额外延迟。
                int yields = (spinBudget >= Impl::kSpinHot) ? Impl::kYieldIters : 0;
                uint64_t e = localEpoch;
                const auto tWait = Clock::now();
                for (;;) {
                    e = p_->epoch.load(std::memory_order_acquire);
                    if (e != localEpoch) break;
                    if (p_->stop.load(std::memory_order_relaxed)) return;
                    if (spins > 0) { --spins; _mm_pause(); continue; }
                    if (yields > 0) { --yields; SwitchToThread(); continue; }
                    {
                        std::unique_lock<std::mutex> lk(p_->mtx);
                        p_->sleepers.fetch_add(1, std::memory_order_seq_cst);
                        p_->cvStart.wait(lk, [&]() {
                            return p_->epoch.load(std::memory_order_acquire) != localEpoch ||
                                   p_->stop.load(std::memory_order_relaxed);
                        });
                        p_->sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    }
                    spins = Impl::kSpinCold;
                    yields = 0;
                }
                localEpoch = e;
                if (p_->stop.load(std::memory_order_relaxed)) return;
                // 上一代等待很短 => 线程池处于连续调用状态，下一轮用长自旋预算；
                // 等待很久（冷启动后第一次）=> 用短预算，尽快回到阻塞等待。
                const auto waited = Clock::now() - tWait;
                spinBudget = (waited < std::chrono::microseconds(1000)) ? Impl::kSpinHot : Impl::kSpinCold;

                int av = p_->affVersion.load(std::memory_order_acquire);
                if (av != lastAffVersion) {
                    lastAffVersion = av;
                    std::vector<int> ids;
                    {
                        std::lock_guard<std::mutex> lk(p_->mtx);
                        ids = p_->cpuIds;
                    }
                    apply_current_thread_affinity(ids, i);
                }
                const std::function<void(int, int)>* fn = p_->fn;
                const int jobs = p_->jobs;
                for (;;) {
                    int j = p_->nextJob.fetch_add(1, std::memory_order_relaxed);
                    if (j >= jobs) break;
                    (*fn)(j, i);
                }
                if (p_->doneCount.fetch_add(1, std::memory_order_acq_rel) + 1 == p_->nWorkers) {
                    std::lock_guard<std::mutex> lk(p_->mtx);
                    p_->cvDone.notify_all();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->stop.store(true, std::memory_order_relaxed);
        p_->epoch.fetch_add(1, std::memory_order_release);
    }
    p_->cvStart.notify_all();
    for (auto& w : p_->workers) if (w.joinable()) w.join();
    delete p_;
}

void ThreadPool::set_affinity(const std::vector<int>& cpuIds) {
    std::lock_guard<std::mutex> lk(p_->mtx);
    p_->cpuIds = cpuIds;
    p_->affVersion.fetch_add(1, std::memory_order_release);
}

void ThreadPool::run(int jobs, const std::function<void(int, int)>& fn) {
    if (jobs <= 0) return;
    if (threads_ <= 1 || p_->workers.empty()) {
        for (int j = 0; j < jobs; j++) fn(j, 0);
        return;
    }
    p_->fn = &fn;
    p_->jobs = jobs;
    p_->nextJob.store(0, std::memory_order_relaxed);
    p_->doneCount.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->epoch.fetch_add(1, std::memory_order_release);
        // 只有确实有 worker 阻塞在 cvStart 上时才需要 notify（避免惊群）。
        if (p_->sleepers.load(std::memory_order_seq_cst) > 0) p_->cvStart.notify_all();
    }
    // 调用方也参与执行任务
    for (;;) {
        int j = p_->nextJob.fetch_add(1, std::memory_order_relaxed);
        if (j >= jobs) break;
        fn(j, 0);
    }
    // 等待所有 worker 收尾：先自旋，再退到 condition_variable
    const int nw = p_->nWorkers;
    int spins = Impl::kCallerSpinIters;
    for (;;) {
        if (p_->doneCount.load(std::memory_order_acquire) >= nw) break;
        if (spins > 0) { --spins; _mm_pause(); continue; }
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cvDone.wait(lk, [&]() { return p_->doneCount.load(std::memory_order_acquire) >= nw; });
        break;
    }
}

void quantize_pack_weight_i8(const float* w_kn, int K, int N, bool hasBias, const float* bias, PackedWeightI8& out) {
    std::vector<float> w_nk(static_cast<size_t>(N) * K);
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
            w_nk[static_cast<size_t>(n) * K + k] = w_kn[static_cast<size_t>(k) * N + n];
        }
    }
    quantize_pack_weight_nk(w_nk.data(), N, K, hasBias, bias, out);
}

void quantize_pack_weight_nk(const float* w_nk, int N, int K, bool hasBias, const float* bias, PackedWeightI8& out) {
    out.N = N;
    out.K = K;
    out.Np = (N + 15) & ~15;
    out.Kp = (K + 3) & ~3;
    const int panels = out.Np / 16;
    const int kgCount = out.Kp / 4;
    out.packed.assign(static_cast<size_t>(panels) * kgCount * 64, 0);
    out.corr.assign(out.Np, 0);
    out.wScale.assign(out.Np, 0.f);
    out.bias.assign(out.Np, 0.f);

    std::vector<int8_t> qw(static_cast<size_t>(out.Np) * out.Kp, 0);
    for (int n = 0; n < N; n++) {
        const float* row = w_nk + static_cast<size_t>(n) * K;
        float maxAbs = 0.f;
        for (int k = 0; k < K; k++) maxAbs = std::max(maxAbs, std::fabs(row[k]));
        float s = maxAbs > 1e-12f ? maxAbs / 127.0f : 1.f;
        out.wScale[n] = s;
        int sum = 0;
        for (int k = 0; k < K; k++) {
            int q = static_cast<int>(std::lrintf(row[k] / s));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qw[static_cast<size_t>(n) * out.Kp + k] = static_cast<int8_t>(q);
            sum += q;
        }
        out.corr[n] = 128 * sum;
        out.bias[n] = hasBias ? bias[n] : 0.f;
    }
    for (int p = 0; p < panels; p++) {
        for (int kg = 0; kg < kgCount; kg++) {
            for (int h = 0; h < 2; h++) {
                for (int l = 0; l < 8; l++) {
                    int n = p * 16 + h * 8 + l;
                    size_t base = ((static_cast<size_t>(p) * kgCount + kg) * 2 + h) * 32 + l * 4;
                    const int8_t* src = &qw[static_cast<size_t>(n) * out.Kp + kg * 4];
                    std::memcpy(&out.packed[base], src, 4);
                }
            }
        }
    }
}

namespace {

// HardSwish epilogue：严格保持 a=x*s, b=a+t, c=b+three, d=clip(c,lo,hi), e=b*d, f=e/six, g=f*m, h=g+b2
// 只用 mul/add/div/min/max 独立指令，不合成 FMA，除法保留 div（与逐节点执行逐位一致）。
// 编译屏障：阻止 GCC 在 -ffp-contract=fast 下把相邻 mul+add 合成 FMA，
// 保证与原逐节点/融合链内核（逐步调用不跨步融合）逐位一致。
__attribute__((target("avx2,fma"), always_inline))
inline __m256 epNoFma(__m256 v) { asm("" : "+x"(v)); return v; }

__attribute__((target("avx2,fma"), always_inline))
inline __m256 epilogueVec8(__m256 x, const ConvEpilogueParams* ep) {
    const __m256 a = epNoFma(_mm256_mul_ps(x, _mm256_set1_ps(ep->s)));
    const __m256 b = _mm256_add_ps(a, _mm256_set1_ps(ep->t));
    const __m256 c = _mm256_add_ps(b, _mm256_set1_ps(ep->three));
    const __m256 d = _mm256_max_ps(_mm256_set1_ps(ep->lo), _mm256_min_ps(_mm256_set1_ps(ep->hi), c));
    const __m256 e = _mm256_mul_ps(b, d);
    const __m256 f = _mm256_div_ps(e, _mm256_set1_ps(ep->six));
    const __m256 g = epNoFma(_mm256_mul_ps(f, _mm256_set1_ps(ep->m)));
    return _mm256_add_ps(g, _mm256_set1_ps(ep->b2));
}

inline float epilogueF1(float x, const ConvEpilogueParams* ep) {
    float a = x * ep->s;
    asm("" : "+x"(a));
    const float b = a + ep->t;
    const float c = b + ep->three;
    const float d = std::min(ep->hi, std::max(ep->lo, c));
    const float e = b * d;
    const float f = e / ep->six;
    float g = f * ep->m;
    asm("" : "+x"(g));
    return g + ep->b2;
}

// MR=4 x NR=16：8 个命名 YMM 累加器常驻寄存器，A 按 4 字节广播，B 连续 32B 加载。
__attribute__((target("avx2,fma,avxvnni")))
void kernel_4x16(const uint8_t* au8, int lda, const int8_t* bp, int kgCount,
                 const int32_t* corrBase, const float* wScale, const float* bias, float* C, int ldc,
                 const float* rowScale, int N, int colOffset, const ConvEpilogueParams* ep = nullptr) {
    const __m256i corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corrBase));
    const __m256i corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corrBase + 8));
    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
    __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
    __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
    for (int kg = 0; kg < kgCount; kg++) {
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
        bp += 64;
        int32_t v0, v1, v2, v3;
        std::memcpy(&v0, au8 + kg * 4, 4);
        std::memcpy(&v1, au8 + lda + kg * 4, 4);
        std::memcpy(&v2, au8 + 2 * lda + kg * 4, 4);
        std::memcpy(&v3, au8 + 3 * lda + kg * 4, 4);
        __m256i va0 = _mm256_set1_epi32(v0);
        __m256i va1 = _mm256_set1_epi32(v1);
        __m256i va2 = _mm256_set1_epi32(v2);
        __m256i va3 = _mm256_set1_epi32(v3);
        a00 = _mm256_dpbusd_epi32(a00, va0, b0);
        a01 = _mm256_dpbusd_epi32(a01, va0, b1);
        a10 = _mm256_dpbusd_epi32(a10, va1, b0);
        a11 = _mm256_dpbusd_epi32(a11, va1, b1);
        a20 = _mm256_dpbusd_epi32(a20, va2, b0);
        a21 = _mm256_dpbusd_epi32(a21, va2, b1);
        a30 = _mm256_dpbusd_epi32(a30, va3, b0);
        a31 = _mm256_dpbusd_epi32(a31, va3, b1);
    }
    const __m256 ws0 = _mm256_loadu_ps(wScale + colOffset);
    const __m256 ws1 = _mm256_loadu_ps(wScale + colOffset + 8);
    auto makeRow = [&](__m256i x0, __m256i x1, float rs, float* dst) __attribute__((target("avx2,fma,avxvnni"))) {
        __m256 vs = _mm256_set1_ps(rs);
        __m256 o0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x0, corr0)), _mm256_mul_ps(vs, ws0));
        __m256 o1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x1, corr1)), _mm256_mul_ps(vs, ws1));
        __m256 y0 = _mm256_add_ps(o0, _mm256_loadu_ps(bias + colOffset));
        __m256 y1 = _mm256_add_ps(o1, _mm256_loadu_ps(bias + colOffset + 8));
        if (ep) { y0 = epilogueVec8(y0, ep); y1 = epilogueVec8(y1, ep); }
        _mm256_storeu_ps(dst, y0);
        _mm256_storeu_ps(dst + 8, y1);
    };
    float* base = C;
    if (colOffset + 16 <= N) {
        makeRow(a00, a01, rowScale[0], base + 0 * ldc + colOffset);
        makeRow(a10, a11, rowScale[1], base + 1 * ldc + colOffset);
        makeRow(a20, a21, rowScale[2], base + 2 * ldc + colOffset);
        makeRow(a30, a31, rowScale[3], base + 3 * ldc + colOffset);
    } else {
        alignas(32) float tmp0[8], tmp1[8];
        alignas(32) float wsv0[8], wsv1[8];
        _mm256_store_ps(wsv0, ws0);
        _mm256_store_ps(wsv1, ws1);
        int rem = N - colOffset;
        float* rows[4] = {base + colOffset, base + ldc + colOffset, base + 2 * ldc + colOffset, base + 3 * ldc + colOffset};
        __m256i v[4][2] = {{a00, a01}, {a10, a11}, {a20, a21}, {a30, a31}};
        for (int r = 0; r < 4; r++) {
            __m256 vs = _mm256_set1_ps(rowScale[r]);
            _mm256_store_ps(tmp0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v[r][0], corr0)), _mm256_mul_ps(vs, ws0)));
            _mm256_store_ps(tmp1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v[r][1], corr1)), _mm256_mul_ps(vs, ws1)));
            for (int j = 0; j < rem; j++) {
                float w = j < 8 ? tmp0[j] : tmp1[j - 8];
                float y = w + bias[colOffset + j];
                rows[r][j] = ep ? epilogueF1(y, ep) : y;
            }
        }
        (void)wsv0; (void)wsv1;
    }
}

__attribute__((target("avx2,fma,avxvnni")))
void kernel_1x16(const uint8_t* au8, const int8_t* bp, int kgCount,
                 const int32_t* corrBase, const float* wScale, const float* bias, float* C,
                 float rowScale, int N, int colOffset, const ConvEpilogueParams* ep = nullptr) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    for (int kg = 0; kg < kgCount; kg++) {
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
        bp += 64;
        int32_t v0;
        std::memcpy(&v0, au8 + kg * 4, 4);
        __m256i va = _mm256_set1_epi32(v0);
        a0 = _mm256_dpbusd_epi32(a0, va, b0);
        a1 = _mm256_dpbusd_epi32(a1, va, b1);
    }
    const __m256i corr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corrBase));
    const __m256i corr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(corrBase + 8));
    __m256 vs = _mm256_set1_ps(rowScale);
    __m256 o0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, corr0)), _mm256_mul_ps(vs, _mm256_loadu_ps(wScale + colOffset)));
    __m256 o1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1, corr1)), _mm256_mul_ps(vs, _mm256_loadu_ps(wScale + colOffset + 8)));
    if (colOffset + 16 <= N) {
        __m256 y0 = _mm256_add_ps(o0, _mm256_loadu_ps(bias + colOffset));
        __m256 y1 = _mm256_add_ps(o1, _mm256_loadu_ps(bias + colOffset + 8));
        if (ep) { y0 = epilogueVec8(y0, ep); y1 = epilogueVec8(y1, ep); }
        _mm256_storeu_ps(C + colOffset, y0);
        _mm256_storeu_ps(C + colOffset + 8, y1);
    } else {
        alignas(32) float t0[8], t1[8];
        _mm256_store_ps(t0, _mm256_add_ps(o0, _mm256_loadu_ps(bias + colOffset)));
        _mm256_store_ps(t1, _mm256_add_ps(o1, _mm256_loadu_ps(bias + colOffset + 8)));
        int rem = N - colOffset;
        for (int j = 0; j < rem; j++) {
            float y = j < 8 ? t0[j] : t1[j - 8];
            C[colOffset + j] = ep ? epilogueF1(y, ep) : y;
        }
    }
}

__attribute__((target("avx2,fma")))
void gemm_f32_panel4(const float* A, int lda, const float* bPanel, int K,
                     const float* bias, float* C, int ldc, int N, int colOffset, int rows,
                     const ConvEpilogueParams* ep = nullptr) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    const float* bp = bPanel;
    if (rows == 4 && colOffset + 16 <= N) {
        for (int k = 0; k < K; k++) {
            __m256 b0 = _mm256_load_ps(bp);
            __m256 b1 = _mm256_load_ps(bp + 8);
            bp += 16;
            c00 = _mm256_fmadd_ps(_mm256_set1_ps(A[k]), b0, c00);
            c01 = _mm256_fmadd_ps(_mm256_set1_ps(A[k]), b1, c01);
            c10 = _mm256_fmadd_ps(_mm256_set1_ps(A[lda + k]), b0, c10);
            c11 = _mm256_fmadd_ps(_mm256_set1_ps(A[lda + k]), b1, c11);
            c20 = _mm256_fmadd_ps(_mm256_set1_ps(A[2 * lda + k]), b0, c20);
            c21 = _mm256_fmadd_ps(_mm256_set1_ps(A[2 * lda + k]), b1, c21);
            c30 = _mm256_fmadd_ps(_mm256_set1_ps(A[3 * lda + k]), b0, c30);
            c31 = _mm256_fmadd_ps(_mm256_set1_ps(A[3 * lda + k]), b1, c31);
        }
        __m256 vb0 = _mm256_loadu_ps(bias + colOffset);
        __m256 vb1 = _mm256_loadu_ps(bias + colOffset + 8);
        __m256 y00 = _mm256_add_ps(c00, vb0), y01 = _mm256_add_ps(c01, vb1);
        __m256 y10 = _mm256_add_ps(c10, vb0), y11 = _mm256_add_ps(c11, vb1);
        __m256 y20 = _mm256_add_ps(c20, vb0), y21 = _mm256_add_ps(c21, vb1);
        __m256 y30 = _mm256_add_ps(c30, vb0), y31 = _mm256_add_ps(c31, vb1);
        if (ep) {
            y00 = epilogueVec8(y00, ep); y01 = epilogueVec8(y01, ep);
            y10 = epilogueVec8(y10, ep); y11 = epilogueVec8(y11, ep);
            y20 = epilogueVec8(y20, ep); y21 = epilogueVec8(y21, ep);
            y30 = epilogueVec8(y30, ep); y31 = epilogueVec8(y31, ep);
        }
        _mm256_storeu_ps(C + colOffset, y00);
        _mm256_storeu_ps(C + colOffset + 8, y01);
        _mm256_storeu_ps(C + ldc + colOffset, y10);
        _mm256_storeu_ps(C + ldc + colOffset + 8, y11);
        _mm256_storeu_ps(C + 2 * ldc + colOffset, y20);
        _mm256_storeu_ps(C + 2 * ldc + colOffset + 8, y21);
        _mm256_storeu_ps(C + 3 * ldc + colOffset, y30);
        _mm256_storeu_ps(C + 3 * ldc + colOffset + 8, y31);
        return;
    }
    for (int r = 0; r < rows; r++) {
        float* out = C + r * ldc + colOffset;
        const float* a = A + r * lda;
        for (int j = 0; j < 16 && colOffset + j < N; j++) {
            float s = 0.f;
            for (int k = 0; k < K; k++) s += a[k] * bPanel[k * 16 + j];
            float y = s + bias[colOffset + j];
            out[j] = ep ? epilogueF1(y, ep) : y;
        }
    }
}

} // namespace

__attribute__((target("avx2,fma")))
void quantRowAvx2(const float* a, int K, int Kp, uint8_t* dst, float& outScale) {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 signMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 v = _mm256_and_ps(_mm256_loadu_ps(a + k), signMask);
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float maxAbs = std::max({tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]});
    for (int kk = k; kk < K; kk++) maxAbs = std::max(maxAbs, std::fabs(a[kk]));
    float s = maxAbs > 1e-12f ? maxAbs / 127.0f : 1.f;
    outScale = s;
    __m256 vinv = _mm256_set1_ps(1.f / s);
    __m256i vmin = _mm256_set1_epi32(-127), vmaxi = _mm256_set1_epi32(127);
    k = 0;
    for (; k + 32 <= K; k += 32) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a + k), vinv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a + k + 8), vinv));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a + k + 16), vinv));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(a + k + 24), vinv));
        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, vmin), vmaxi);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, vmin), vmaxi);
        q2 = _mm256_min_epi32(_mm256_max_epi32(q2, vmin), vmaxi);
        q3 = _mm256_min_epi32(_mm256_max_epi32(q3, vmin), vmaxi);
        __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i s2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        __m128i s3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
        __m128i b01 = _mm_packs_epi16(s0, s1);
        __m128i b23 = _mm_packs_epi16(s2, s3);
        __m256i b = _mm256_castsi128_si256(b01);
        b = _mm256_inserti128_si256(b, b23, 1);
        b = _mm256_xor_si256(b, _mm256_set1_epi8(static_cast<char>(0x80)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), b);
    }
    for (; k < K; k++) {
        int q = static_cast<int>(std::lrintf(a[k] / s));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[k] = static_cast<uint8_t>(q + 128);
    }
    for (int kk = K; kk < Kp; kk++) dst[kk] = 0;
}

namespace {
// GEMM 的 A 量化暂存区。
// 用 malloc/realloc 手动管理而不是 std::vector::resize：resize 会把新增区域零填充，
// 而 b5 里各 Conv 的 M*Kp 反复增减（7MB -> 30MB -> 14MB ...），累计会产生几十 MB
// 的无用写流量，并且每次扩容都要重新映射大块内存。
// 安全性：quantRowAvx2 会写满 [0,Kp) 的每一行，缓冲区内容无需预初始化。
struct GemmScratch {
    uint8_t* au8 = nullptr;
    size_t au8Cap = 0;
    float* rowScale = nullptr;
    size_t rowScaleCap = 0;
    ~GemmScratch() {
        std::free(au8);
        std::free(rowScale);
    }
};
} // namespace

__attribute__((target("avx2,fma")))
static void quantRowGatedAvx2(const float* a, const float* g, int K, int Kp, uint8_t* dst, float& outScale) {
    // 与「先写 Y[m,k]=a[k]*g[k] 再 quantRowAvx2(Y[m])」完全等价：先算逐元素乘积再复用同一量化函数。
    alignas(32) float tmp[2048];
    if (K > 2048) {
        std::vector<float> dyn(static_cast<size_t>(K));
        for (int k = 0; k + 8 <= K; k += 8) {
            _mm256_storeu_ps(dyn.data() + k, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(g + k)));
        }
        for (int k = (K / 8) * 8; k < K; k++) dyn[k] = a[k] * g[k];
        quantRowAvx2(dyn.data(), K, Kp, dst, outScale);
        return;
    }
    for (int k = 0; k + 8 <= K; k += 8) {
        _mm256_store_ps(tmp + k, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(g + k)));
    }
    for (int k = (K / 8) * 8; k < K; k++) tmp[k] = a[k] * g[k];
    quantRowAvx2(tmp, K, Kp, dst, outScale);
}

void gemm_i8_vnni(const float* A, int M, int K, const PackedWeightI8& pw, float* C, ThreadPool* pool,
                  const ConvEpilogueParams* ep, const float* gateIn, int gateSpatial) {
    const int Kp = pw.Kp;
    static thread_local GemmScratch tls;
    const size_t needAu8 = static_cast<size_t>(M) * Kp;
    if (needAu8 > tls.au8Cap) {
        size_t cap = tls.au8Cap ? tls.au8Cap * 2 : (static_cast<size_t>(1) << 20);
        while (cap < needAu8) cap *= 2;
        uint8_t* p = static_cast<uint8_t*>(std::realloc(tls.au8, cap));
        if (!p) throw std::bad_alloc();
        tls.au8 = p;
        tls.au8Cap = cap;
    }
    if (static_cast<size_t>(M) > tls.rowScaleCap) {
        size_t cap = tls.rowScaleCap ? tls.rowScaleCap * 2 : (static_cast<size_t>(1024));
        while (cap < static_cast<size_t>(M)) cap *= 2;
        float* p = static_cast<float*>(std::realloc(tls.rowScale, cap * sizeof(float)));
        if (!p) throw std::bad_alloc();
        tls.rowScale = p;
        tls.rowScaleCap = cap;
    }
    uint8_t* au8 = tls.au8;
    float* rowScale = tls.rowScale;
    const int panels = pw.Np / 16;
    const int kgCount = Kp / 4;
    const int mBlocks = (M + 3) / 4;
    const float* wScale = pw.wScale.data();

    auto quantRows = [&](int r0, int r1) {
        if (gateIn && gateSpatial > 0) {
            for (int m = r0; m < r1; m++) {
                const float* gRow = gateIn + static_cast<size_t>(m / gateSpatial) * K;
                quantRowGatedAvx2(A + static_cast<size_t>(m) * K, gRow, K, Kp,
                                  au8 + static_cast<size_t>(m) * Kp, rowScale[m]);
            }
        } else {
            for (int m = r0; m < r1; m++) {
                quantRowAvx2(A + static_cast<size_t>(m) * K, K, Kp,
                             au8 + static_cast<size_t>(m) * Kp, rowScale[m]);
            }
        }
    };

    // 缓存宏块大小（单位：4 行 mBlock）。默认 1 = 原 mBlock outer / panel inner 顺序。
    // mcB > 1 时改为 panel outer / 宏块内 mBlock inner，使 B 面板驻留 L1 被 mcB 个 4 行块复用。
    // 每个输出 tile 仍独立调用同一个 kernel_4x16 / kernel_1x16，结果逐位不变。
    static const int mcBEnv = []() {
        const char* s = std::getenv("SI_GEMM_MC");
        return s ? std::max(1, std::atoi(s)) : 4;
    }();

    auto oneTile = [&](int b, int p, const int8_t* packedBase) {
        int mb = b * 4;
        int cnt = std::min(4, M - mb);
        if (cnt == 4) {
            const uint8_t* aBlk = au8 + static_cast<size_t>(mb) * Kp;
            kernel_4x16(aBlk, Kp, packedBase + static_cast<size_t>(p) * kgCount * 64,
                        kgCount, pw.corr.data() + p * 16, wScale, pw.bias.data(),
                        C + static_cast<size_t>(mb) * pw.N, pw.N, rowScale + mb, pw.N, p * 16, ep);
        } else {
            for (int m = mb; m < mb + cnt; m++) {
                const uint8_t* aRow = au8 + static_cast<size_t>(m) * Kp;
                kernel_1x16(aRow, packedBase + static_cast<size_t>(p) * kgCount * 64,
                            kgCount, pw.corr.data() + p * 16, wScale, pw.bias.data(),
                            C + static_cast<size_t>(m) * pw.N, rowScale[m], pw.N, p * 16, ep);
            }
        }
    };

    // 二维任务：(mBlock, panelGroup)，兼顾 M 小 N 大与 M 大 N 小
    auto gemmRange = [&](int b0, int b1, int p0, int p1) {
        const int8_t* packedBase = pw.packed.data();
        if (mcBEnv <= 1) {
            for (int b = b0; b < b1; b++) {
                for (int p = p0; p < p1; p++) oneTile(b, p, packedBase);
            }
        } else {
            for (int bs = b0; bs < b1; bs += mcBEnv) {
                int be = std::min(b1, bs + mcBEnv);
                for (int p = p0; p < p1; p++) {
                    for (int b = bs; b < be; b++) oneTile(b, p, packedBase);
                }
            }
        }
    };

    if (!pool || pool->thread_count() <= 1 || M * panels < 2048) {
        quantRows(0, M);
        gemmRange(0, mBlocks, 0, panels);
        return;
    }
    const int T = pool->thread_count();
    const int qJobs = std::min(M, T * 2);
    pool->run(qJobs, [&](int job, int) {
        int r0 = static_cast<int>((static_cast<long long>(M) * job) / qJobs);
        int r1 = static_cast<int>((static_cast<long long>(M) * (job + 1)) / qJobs);
        quantRows(r0, r1);
    });
    // 任务粒度：把连续的 mBlock（4 行）聚成一段，任务总数控制在 ~T*8。
    // 旧实现把每个 mBlock 当成独立任务（b5 单个 Conv 可达 46 万任务），
    // nextJob 原子的争用与每个任务的固定开销把 Conv 变成调度瓶颈：
    // 实测 conv29(M=460800,K=32,N=64) 单节点 25.7ms，其中绝大部分是这 46 万次
    // fetch_add + 极短任务的启动开销。
    // 分段不改变任何一次乘加的顺序与内核，因此结果逐位一致。
    const int maxJobs = T * 8;
    int mbPerJob = (mBlocks + maxJobs - 1) / maxJobs;
    if (mbPerJob < 1) mbPerJob = 1;
    const int mbJobs = (mBlocks + mbPerJob - 1) / mbPerJob;
    int pGroups = 1;
    if (mbJobs < maxJobs && panels > 1) {
        pGroups = std::min(panels, std::max(1, maxJobs / mbJobs));
    }
    const int jobs = mbJobs * pGroups;
    pool->run(jobs, [&](int job, int) {
        const int mbIdx = job / pGroups;
        const int pg = job % pGroups;
        const int p0 = (panels * pg) / pGroups;
        const int p1 = (panels * (pg + 1)) / pGroups;
        const int b0 = mbIdx * mbPerJob;
        const int b1 = std::min(mBlocks, b0 + mbPerJob);
        gemmRange(b0, b1, p0, p1);
    });
}

namespace {
// 与 engine.cpp 中 exp256_ps / hsum256_ps 完全相同的实现，用于在线 Softmax 块内求和。
__attribute__((target("avx2,fma")))
__m256 sm_exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.37626266f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.37626266f));
    __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504089f), _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.f / 720.f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 120.f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 24.f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 6.f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f));
    __m256i emm = _mm256_cvttps_epi32(fx);
    emm = _mm256_slli_epi32(_mm256_add_epi32(emm, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm));
}

__attribute__((target("avx2,fma")))
float sm_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
} // namespace

void gemm_i8_vnni_compact_sm(const float* A, int M, int K, const PackedWeightI8& pw,
                             const float* biasAdd, float* compactOut, ThreadPool* pool) {
    const int Kp = pw.Kp;
    static thread_local GemmScratch tls;
    const size_t needAu8 = static_cast<size_t>(M) * Kp;
    if (needAu8 > tls.au8Cap) {
        size_t cap = tls.au8Cap ? tls.au8Cap * 2 : (static_cast<size_t>(1) << 20);
        while (cap < needAu8) cap *= 2;
        uint8_t* p = static_cast<uint8_t*>(std::realloc(tls.au8, cap));
        if (!p) throw std::bad_alloc();
        tls.au8 = p;
        tls.au8Cap = cap;
    }
    if (static_cast<size_t>(M) > tls.rowScaleCap) {
        size_t cap = tls.rowScaleCap ? tls.rowScaleCap * 2 : (static_cast<size_t>(1024));
        while (cap < static_cast<size_t>(M)) cap *= 2;
        float* p = static_cast<float*>(std::realloc(tls.rowScale, cap * sizeof(float)));
        if (!p) throw std::bad_alloc();
        tls.rowScale = p;
        tls.rowScaleCap = cap;
    }
    uint8_t* au8 = tls.au8;
    float* rowScale = tls.rowScale;
    const int panels = pw.Np / 16;
    const int kgCount = Kp / 4;
    const int mBlocks = (M + 3) / 4;
    const float* wScale = pw.wScale.data();
    const float* biasZero = pw.bias.data(); // MatMul 量化权重无 bias，调用方 biasAdd 才含真实偏置

    auto quantRows = [&](int r0, int r1) {
        for (int m = r0; m < r1; m++) {
            quantRowAvx2(A + static_cast<size_t>(m) * K, K, Kp,
                         au8 + static_cast<size_t>(m) * Kp, rowScale[m]);
        }
    };

    // 每个 4 行块独立跨所有 panel 滚动维护 (mRun, lRun, bestIdx)，因此任务按行区间划分、无需跨线程归约。
    auto bodyRange = [&](int bStart, int bEnd) __attribute__((target("avx2,fma"))) {
        for (int b = bStart; b < bEnd; b++) {
            const int mb = b * 4;
            const int cnt = std::min(4, M - mb);
            const uint8_t* aBlk = au8 + static_cast<size_t>(mb) * Kp;
            float mRun[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float lRun[4] = {0.f, 0.f, 0.f, 0.f};
            int bestIdx[4] = {-1, -1, -1, -1};
            // kernel_4x16 内部按 C + r*ldc + colOffset 寻址，因此给一块按 ldc=pw.N 跨距的暂存区。
            // 每个 panel 实际只读写其中 4 段各 16 个 float（4 条 cache line），驻留 L1。
            thread_local std::vector<float> smTile;
            if (smTile.size() < static_cast<size_t>(4) * pw.N) smTile.resize(static_cast<size_t>(4) * pw.N);
            float* tile = smTile.data();
            for (int p = 0; p < panels; p++) {
                const int base = p * 16;
                const int jMax = std::min(16, pw.N - base);
                if (cnt == 4) {
                    kernel_4x16(aBlk, Kp, pw.packed.data() + static_cast<size_t>(p) * kgCount * 64,
                                kgCount, pw.corr.data() + p * 16, wScale, biasZero,
                                tile, pw.N, rowScale + mb, pw.N, base, nullptr);
                } else {
                    for (int r = 0; r < cnt; r++) {
                        kernel_1x16(aBlk + static_cast<size_t>(r) * Kp,
                                    pw.packed.data() + static_cast<size_t>(p) * kgCount * 64,
                                    kgCount, pw.corr.data() + p * 16, wScale, biasZero,
                                    tile + static_cast<size_t>(r) * pw.N, rowScale[mb + r], pw.N, base, nullptr);
                    }
                }
                const __m256 vzero = _mm256_setzero_ps();
                for (int r = 0; r < cnt; r++) {
                    const float* xptr = tile + static_cast<size_t>(r) * pw.N + base;
                    // 块内 max 与块内首次最大值位置（先加 Add 节点偏置）
                    alignas(32) float xs[16];
                    if (jMax == 16) {
                        _mm256_store_ps(xs, _mm256_add_ps(_mm256_loadu_ps(xptr), _mm256_loadu_ps(biasAdd + base)));
                        _mm256_store_ps(xs + 8, _mm256_add_ps(_mm256_loadu_ps(xptr + 8), _mm256_loadu_ps(biasAdd + base + 8)));
                    } else {
                        for (int j = 0; j < jMax; j++) xs[j] = xptr[j] + biasAdd[base + j];
                    }
                    for (int j = jMax; j < 16; j++) xs[j] = -1e30f;
                    __m256 v0 = _mm256_load_ps(xs);
                    __m256 v1 = _mm256_load_ps(xs + 8);
                    __m256 vm = _mm256_max_ps(v0, v1);
                    vm = _mm256_max_ps(vm, _mm256_permute2f128_ps(vm, vm, 0x01));
                    vm = _mm256_max_ps(vm, _mm256_permute_ps(vm, 0x4e));
                    vm = _mm256_max_ps(vm, _mm256_shuffle_ps(vm, vm, _MM_SHUFFLE(1, 0, 3, 2)));
                    vm = _mm256_max_ps(vm, _mm256_shuffle_ps(vm, vm, _MM_SHUFFLE(2, 3, 0, 1)));
                    const float cmax = _mm_cvtss_f32(_mm256_castps256_ps128(vm));

                    float mOld = mRun[r];
                    bool grew = (p == 0) || (cmax > mOld);
                    if (grew) mRun[r] = cmax;
                    __m256 vmCur = _mm256_set1_ps(mRun[r]);
                    __m256 e0 = sm_exp256_ps(_mm256_sub_ps(_mm256_load_ps(xs), vmCur));
                    __m256 e1 = sm_exp256_ps(_mm256_sub_ps(_mm256_load_ps(xs + 8), vmCur));
                    float chunkSum = sm_hsum256_ps(_mm256_add_ps(e0, e1));
                    if (grew) {
                        if (p > 0) lRun[r] *= std::exp(mOld - cmax);
                        lRun[r] += chunkSum;
                        // 全局最大值在本块严格增大（或首块）：取块内首次等于 cmax 的下标
                        int hit = -1;
                        for (int j = 0; j < jMax; j++) { if (xs[j] == cmax) { hit = base + j; break; } }
                        bestIdx[r] = hit;
                    } else {
                        lRun[r] += chunkSum;
                    }
                    (void)vzero;
                }
            }
            for (int r = 0; r < cnt; r++) {
                compactOut[2 * static_cast<size_t>(mb + r)] = 1.0f / lRun[r];
                compactOut[2 * static_cast<size_t>(mb + r) + 1] = static_cast<float>(bestIdx[r] < 0 ? 0 : bestIdx[r]);
            }
        }
    };

    if (!pool || pool->thread_count() <= 1 || mBlocks < 16) {
        quantRows(0, M);
        bodyRange(0, mBlocks);
        return;
    }
    const int T = pool->thread_count();
    const int qJobs = std::min(M, T * 2);
    pool->run(qJobs, [&](int job, int) {
        int r0 = static_cast<int>((static_cast<long long>(M) * job) / qJobs);
        int r1 = static_cast<int>((static_cast<long long>(M) * (job + 1)) / qJobs);
        quantRows(r0, r1);
    });
    const int maxJobs = T * 8;
    int mbPerJob = (mBlocks + maxJobs - 1) / maxJobs;
    if (mbPerJob < 1) mbPerJob = 1;
    const int mbJobs = (mBlocks + mbPerJob - 1) / mbPerJob;
    pool->run(mbJobs, [&](int job, int) {
        int b0 = job * mbPerJob;
        int b1 = std::min(mBlocks, b0 + mbPerJob);
        bodyRange(b0, b1);
    });
}

void pack_weight_f32(const float* w_kn, int K, int N, bool hasBias, const float* bias, PackedWeightF32& out) {
    out.N = N;
    out.K = K;
    int Np = (N + 15) & ~15;
    int panels = Np / 16;
    out.bPanel.assign(static_cast<size_t>(panels) * K * 16, 0.f);
    out.bias.assign(Np, 0.f);
    if (hasBias && bias) std::memcpy(out.bias.data(), bias, sizeof(float) * N);
    for (int p = 0; p < panels; p++) {
        for (int k = 0; k < K; k++) {
            for (int l = 0; l < 16; l++) {
                int n = p * 16 + l;
                float v = (n < N) ? w_kn[static_cast<size_t>(k) * N + n] : 0.f;
                out.bPanel[(static_cast<size_t>(p) * K + k) * 16 + l] = v;
            }
        }
    }
}

void gemm_f32_avx2(const float* A, int M, int K, const PackedWeightF32& pw, float* C, ThreadPool* pool,
                   const ConvEpilogueParams* ep) {
    const int Np = (pw.N + 15) & ~15;
    const int panels = Np / 16;
    if (!pool || pool->thread_count() <= 1) {
        for (int mb = 0; mb < M; mb += 4) {
            int cnt = std::min(4, M - mb);
            for (int p = 0; p < panels; p++) {
                gemm_f32_panel4(A + static_cast<size_t>(mb) * K, K,
                                pw.bPanel.data() + static_cast<size_t>(p) * K * 16, K,
                                pw.bias.data(), C + static_cast<size_t>(mb) * pw.N, pw.N, pw.N, p * 16, cnt, ep);
            }
        }
        return;
    }
    const int T = pool->thread_count();
    pool->run(T * 4, [&](int job, int) {
        int b0 = (M * job) / (T * 4);
        int b1 = (M * (job + 1)) / (T * 4);
        b0 = (b0 / 4) * 4;
        b1 = (b1 / 4) * 4;
        if (job == T * 4 - 1) b1 = M;
        for (int mb = b0; mb < b1; mb += 4) {
            int cnt = std::min(4, b1 - mb);
            for (int p = 0; p < panels; p++) {
                gemm_f32_panel4(A + static_cast<size_t>(mb) * K, K,
                                pw.bPanel.data() + static_cast<size_t>(p) * K * 16, K,
                                pw.bias.data(), C + static_cast<size_t>(mb) * pw.N, pw.N, pw.N, p * 16, cnt, ep);
            }
        }
    });
}

void nchw_to_nhwc(const float* src, float* dst, int N, int C, int H, int W) {
    const int S = H * W;
    for (int n = 0; n < N; n++) {
        const float* sn = src + static_cast<size_t>(n) * C * S;
        float* dn = dst + static_cast<size_t>(n) * C * S;
        for (int s0 = 0; s0 < S; s0 += 64) {
            int sMax = std::min(S, s0 + 64);
            for (int c0 = 0; c0 < C; c0 += 32) {
                int cMax = std::min(C, c0 + 32);
                float tile[64][32];
                for (int c = c0; c < cMax; c++) {
                    const float* row = sn + static_cast<size_t>(c) * S + s0;
                    for (int s = s0; s < sMax; s++) tile[s - s0][c - c0] = row[s - s0];
                }
                for (int s = s0; s < sMax; s++) {
                    float* out = dn + static_cast<size_t>(s) * C + c0;
                    for (int c = c0; c < cMax; c++) out[c - c0] = tile[s - s0][c - c0];
                }
            }
        }
    }
}

void nhwc_to_nchw(const float* src, float* dst, int N, int C, int H, int W) {
    const int S = H * W;
    for (int n = 0; n < N; n++) {
        const float* sn = src + static_cast<size_t>(n) * C * S;
        float* dn = dst + static_cast<size_t>(n) * C * S;
        for (int s0 = 0; s0 < S; s0 += 64) {
            int sMax = std::min(S, s0 + 64);
            for (int c0 = 0; c0 < C; c0 += 32) {
                int cMax = std::min(C, c0 + 32);
                float tile[64][32];
                for (int s = s0; s < sMax; s++) {
                    const float* row = sn + static_cast<size_t>(s) * C + c0;
                    for (int c = c0; c < cMax; c++) tile[s - s0][c - c0] = row[c - c0];
                }
                for (int c = c0; c < cMax; c++) {
                    float* out = dn + static_cast<size_t>(c) * S + s0;
                    for (int s = s0; s < sMax; s++) out[s - s0] = tile[s - s0][c - c0];
                }
            }
        }
    }
}

} // namespace selfinfer
