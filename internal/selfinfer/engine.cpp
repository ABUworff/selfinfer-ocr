#include "engine.h"
#include "kernel.h"
#include "floatbuf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>

namespace selfinfer {
namespace {

void set_err(char* err, int errLen, const std::string& msg) {
    if (!err || errLen <= 0) return;
    int n = static_cast<int>(std::min<size_t>(msg.size(), static_cast<size_t>(errLen - 1)));
    std::memcpy(err, msg.data(), n);
    err[n] = 0;
}

int64_t numel_of(const std::vector<int64_t>& s) {
    int64_t p = 1;
    for (auto d : s) p *= d;
    return p;
}

int norm_axis(int a, int rank) { return a < 0 ? a + rank : a; }

// 标量广播（一个输入 numel==1）并行阈值，单位：元素数。
// 8 MiB = 2097152 个 float，与同形状路径的既有阈值一致。
// 实测：引擎内 pool->run 的派发/唤醒开销是毫秒级（隔离微基准只有 ~45us，
// 但引擎里有 Go 运行时与 CPU 亲和，抖动到数 ms），小于该阈值的标量广播
// 并行后反而更慢（288000 元素 0.13ms -> 0.32ms，576000 元素 0.23ms -> 5.36ms），
// 因此低于该阈值保持单线程。
static constexpr size_t kScalarBroadcastMinElems = 2097152;

// 标量广播并行分块数，与同形状路径/Clip 路径保持同一套分块规则。
static int scalarBroadcastJobs(size_t nOut, int threads) {
    return std::min<int>(threads * 4, static_cast<int>(nOut / 32768) + 1);
}

struct Tensor {
    std::vector<int64_t> shape; // 4D 特征图始终存逻辑 NCHW；其余存精确逻辑维度
    FloatBuf f; // resize 不清零：acquireF 的调用方必须整块覆写
    std::vector<int64_t> i;
    bool isInt = false;
    bool nhwc = false; // rank==4 时 f 物理排布为 NHWC

    void physShape(std::vector<int64_t>& out) const {
        if (shape.size() == 4 && nhwc) {
            out = {shape[0], shape[2], shape[3], shape[1]};
        } else {
            out = shape;
        }
    }
};

// ---------------------------------------------------------------------------
// 融合元素级链（Add / Sub / Mul / Div / Clip）
//
// 目的：连续的 k 个元素级节点合并为一次遍历 —— k 次全张量往返降为 1 次。
//
// 数值等价性（必须与逐节点执行逐位一致）：
//   * 运算顺序与操作数顺序完全保留：不做重结合、不引入 FMA、不交换操作数；
//   * 中间结果以 float32 留在寄存器里，与"写回内存再读回"完全等价；
//   * 融合内核按整张量 n%8 划分向量段/标量段，与原 Clip 实现的分界一致；
//     其余算子的标量尾部与向量尾部结果本就逐位相同（IEEE 逐元素运算与向量宽度无关）；
//   * "重放"（某成员的值被组内后续成员再次使用）按原顺序重算该成员的表达式，
//     中间结果不落内存，因此数值不变。
// ---------------------------------------------------------------------------
enum FusedKind : uint8_t { FK_SCALAR = 0, FK_TENSOR = 1, FK_CLIP = 2, FK_REPLAY = 3 };

struct FusedStep {
    uint8_t kind = FK_SCALAR;
    uint8_t op = '+';
    uint8_t operandLeft = 0; // 1 = 非主操作数在左（保持原输入顺序）
    float scalar = 0.f;
    float lo = 0.f;
    float hi = 0.f;
    int slot = -1;     // FK_TENSOR: 外部张量槽
    int replayTo = -1; // FK_REPLAY: 重放到第几步（该步执行完之后的值）
    int matSlot = -1;  // 需要落盘的中间结果槽（-1 = 不落盘）
};

struct FusedProg {
    int firstNode = -1;
    int lastNode = -1;
    int baseSlot = -1;
    int outSlot = -1;
    size_t n = 0;
    bool inPlace = false;
    std::vector<int> members;
    std::vector<FusedStep> steps;
};

struct Weight {
    std::vector<int64_t> dims;
    std::vector<float> f;
    std::vector<int64_t> i;
    bool isInt = false;
};

struct RawNode {
    std::string op;
    std::vector<std::string> ins, outs;
    std::map<std::string, int64_t> attrI;
    std::map<std::string, float> attrF;
    std::map<std::string, std::vector<int64_t>> attrIs;

    int64_t getI(const std::string& k, int64_t def) const {
        auto it = attrI.find(k);
        return it == attrI.end() ? def : it->second;
    }
    float getF(const std::string& k, float def) const {
        auto it = attrF.find(k);
        return it == attrF.end() ? def : it->second;
    }
};

// 轻量字节读取器
struct Reader {
    const uint8_t* p;
    size_t n, pos = 0;
    Reader(const uint8_t* data, size_t len) : p(data), n(len) {}
    void need(size_t k) { if (pos + k > n) throw std::runtime_error("文件截断"); }
    uint32_t u32() { need(4); uint32_t v; std::memcpy(&v, p + pos, 4); pos += 4; return v; }
    uint64_t u64() { need(8); uint64_t v; std::memcpy(&v, p + pos, 8); pos += 8; return v; }
    float f32() { need(4); float v; std::memcpy(&v, p + pos, 4); pos += 4; return v; }
    std::string str() {
        uint32_t l = u32();
        need(l);
        std::string s(reinterpret_cast<const char*>(p + pos), l);
        pos += l;
        return s;
    }
};

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("无法打开文件：" + path);
    f.seekg(0, std::ios::end);
    auto len = f.tellg();
    f.seekg(0, std::ios::beg);
    if (len <= 0) throw std::runtime_error("文件为空：" + path);
    std::vector<uint8_t> b(static_cast<size_t>(len));
    f.read(reinterpret_cast<char*>(b.data()), len);
    return b;
}

// AVX2 向量 exp（Taylor 6 阶 + 2^n 缩放，相对误差 ~1e-6，避免 13M 次标量 expf）
__attribute__((target("avx2,fma")))
__m256 exp256_ps(__m256 x) {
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
float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

struct NodePlan {
    RawNode raw;
    std::vector<int> inSlots, outSlots;
    bool skipInPlan = false;

    // Conv 预计算
    int kh = 1, kw = 1, sh = 1, sw = 1, p0 = 0, p1 = 0, p2 = 0, p3 = 0, group = 1;
    int Kgemm = 0, Mout = 0, Cin = 0;
    bool isDw = false;
    bool isGemmConv = false; // 1x1 无 pad 直接 GEMM
    bool isIm2col = false;   // 其余 group=1 走 im2col + GEMM
    PackedWeightI8 pwI8;
    PackedWeightF32 pwF32;
    std::vector<float> dwW;  // [kh*kw, C]
    std::vector<float> bias; // [Mout]

    // BN 预折叠
    std::vector<float> bnMul, bnAdd;

    // MatMul 2D 常量权重
    bool isLinear = false;
};

struct ModelWeights {
    std::string inputName, outputName;
    std::map<std::string, std::shared_ptr<Weight>> weights;
    std::vector<NodePlan> nodes;
    int numSlots = 0;
    int inSlot = -1, outSlot = -1;
    std::vector<bool> isConstSlot;
    std::vector<Tensor> constInit; // 仅 const 槽有初始值
    int lastSoftmaxNodeIdx = -1;

    // 布局转换工作缓冲不共享；nodes 的预打包权重只读共享。
};

std::shared_ptr<ModelWeights> load_model(const std::string& wbinPath, const std::string& graphPath, int quantMode) {
    auto mw = std::make_shared<ModelWeights>();
    const bool dbgLoad = std::getenv("SI_DEBUG") != nullptr;
    if (dbgLoad) { std::fprintf(stderr, "[load_model] start wbin=%s wgraph=%s\n", wbinPath.c_str(), graphPath.c_str()); std::fflush(stderr); }
    {
        auto bytes = read_file_bytes(wbinPath);
        if (bytes.size() < 16 || std::memcmp(bytes.data(), "MWBIN002", 8) != 0) {
            throw std::runtime_error("wbin magic 不匹配");
        }
        Reader r(bytes.data(), bytes.size());
        r.pos = 8;
        r.str(); // character 字符串（C++ 侧不直接做 CTC，由 Go 字典解码）
        uint32_t nt = r.u32();
        for (uint32_t k = 0; k < nt; k++) {
            std::string name = r.str();
            uint32_t dt = r.u32();
            uint32_t nd = r.u32();
            auto w = std::make_shared<Weight>();
            for (uint32_t j = 0; j < nd; j++) w->dims.push_back(static_cast<int64_t>(r.u64()));
            uint64_t rawLen = r.u64();
            r.need(rawLen);
            const uint8_t* rp = r.p + r.pos;
            if (dt == 1) {
                w->f.resize(rawLen / 4);
                std::memcpy(w->f.data(), rp, w->f.size() * 4);
            } else if (dt == 7) {
                w->i.resize(rawLen / 8);
                std::memcpy(w->i.data(), rp, w->i.size() * 8);
                w->isInt = true;
            } else if (dt == 6) {
                size_t cnt = rawLen / 4;
                w->i.resize(cnt);
                for (size_t j = 0; j < cnt; j++) {
                    int32_t v;
                    std::memcpy(&v, rp + j * 4, 4);
                    w->i[j] = v;
                }
                w->isInt = true;
            }
            r.pos += rawLen;
            mw->weights[name] = w;
        }
    }

    if (dbgLoad) { std::fprintf(stderr, "[load_model] wbin loaded weights=%zu\n", mw->weights.size()); std::fflush(stderr); }
    // 先解析 .wgraph 原始节点
    std::vector<RawNode> rawNodes;
    {
        auto bytes = read_file_bytes(graphPath);
        if (bytes.size() < 12 || std::memcmp(bytes.data(), "MWGRAPH1", 8) != 0) {
            throw std::runtime_error("wgraph magic 不匹配");
        }
        Reader r(bytes.data(), bytes.size());
        r.pos = 8;
        mw->inputName = r.str();
        mw->outputName = r.str();
        uint32_t nn = r.u32();
        rawNodes.reserve(nn);
        for (uint32_t k = 0; k < nn; k++) {
            RawNode n;
            n.op = r.str();
            uint32_t ni = r.u32();
            for (uint32_t j = 0; j < ni; j++) n.ins.push_back(r.str());
            uint32_t no = r.u32();
            for (uint32_t j = 0; j < no; j++) n.outs.push_back(r.str());
            uint32_t na = r.u32();
            for (uint32_t j = 0; j < na; j++) {
                std::string an = r.str();
                uint32_t kind = r.u32();
                if (kind == 1) {
                    n.attrI[an] = static_cast<int64_t>(r.u64());
                } else if (kind == 2) {
                    n.attrF[an] = r.f32();
                } else if (kind == 3) {
                    uint32_t cnt = r.u32();
                    auto& vec = n.attrIs[an];
                    for (uint32_t q = 0; q < cnt; q++) vec.push_back(static_cast<int64_t>(r.u64()));
                } else if (kind == 4) {
                    uint32_t cnt = r.u32();
                    for (uint32_t q = 0; q < cnt; q++) r.f32();
                }
            }
            rawNodes.push_back(std::move(n));
        }
    }

    if (dbgLoad) { std::fprintf(stderr, "[load_model] wgraph loaded rawNodes=%zu in=%s out=%s\n", rawNodes.size(), mw->inputName.c_str(), mw->outputName.c_str()); std::fflush(stderr); }
    // 分配 slot：输入、权重、全部节点输出
    std::unordered_map<std::string, int> slotMap;
    auto allocSlot = [&](const std::string& name) {
        if (name.empty()) return -1;
        auto it = slotMap.find(name);
        if (it != slotMap.end()) return it->second;
        int id = static_cast<int>(mw->numSlots++);
        slotMap[name] = id;
        return id;
    };
    mw->inSlot = allocSlot(mw->inputName);
    mw->outSlot = slotMap.count(mw->outputName) ? 0 : 0; // 稍后所有节点分配完再取
    for (auto& kv : mw->weights) allocSlot(kv.first);
    for (auto& n : rawNodes) for (auto& o : n.outs) allocSlot(o);
    mw->outSlot = slotMap[mw->outputName];

    mw->isConstSlot.assign(mw->numSlots, false);
    mw->constInit.resize(mw->numSlots);
    for (auto& kv : mw->weights) {
        int s = slotMap[kv.first];
        mw->isConstSlot[s] = true;
        Tensor t;
        t.shape = kv.second->dims;
        t.f = kv.second->f;
        t.i = kv.second->i;
        t.isInt = kv.second->isInt;
        mw->constInit[s] = std::move(t);
    }

    mw->nodes.reserve(rawNodes.size());
    for (size_t idx = 0; idx < rawNodes.size(); idx++) {
        NodePlan np;
        np.raw = rawNodes[idx];
        for (auto& inName : np.raw.ins) {
            auto it = slotMap.find(inName);
            np.inSlots.push_back(inName.empty() || it == slotMap.end() ? -1 : it->second);
        }
        for (auto& o : np.raw.outs) np.outSlots.push_back(slotMap[o]);

        if (dbgLoad && (idx % 20 == 0)) { std::fprintf(stderr, "[load_model] node %zu op=%s\n", idx, np.raw.op.c_str()); std::fflush(stderr); }
        if (np.raw.op == "Conv") {
            auto& raw = np.raw;
            auto sit = raw.attrIs.find("strides");
            if (sit != raw.attrIs.end() && sit->second.size() >= 2) { np.sh = sit->second[0]; np.sw = sit->second[1]; }
            sit = raw.attrIs.find("pads");
            if (sit != raw.attrIs.end() && sit->second.size() == 4) {
                np.p0 = sit->second[0]; np.p1 = sit->second[1]; np.p2 = sit->second[2]; np.p3 = sit->second[3];
            }
            np.group = static_cast<int>(raw.getI("group", 1));
            int wSlot = np.inSlots.size() > 1 ? np.inSlots[1] : -1;
            if (wSlot < 0) throw std::runtime_error("Conv 缺少权重");
            // 找权重对应的 Weight（slot 到名字映射：遍历 weights 构建反查一次开销大，直接从 slots constInit 构造 W）
            // constInit[wSlot].f 已保存 float 权重与 shape（dims 存于 t.shape）
            const Tensor& wt = mw->constInit[wSlot];
            np.Mout = static_cast<int>(wt.shape[0]);
            int cPerG = static_cast<int>(wt.shape[1]);
            np.kh = static_cast<int>(wt.shape[2]);
            np.kw = static_cast<int>(wt.shape[3]);
            np.Cin = cPerG * np.group;
            np.bias.assign(np.Mout, 0.f);
            if (np.inSlots.size() > 2 && np.inSlots[2] >= 0) {
                const Tensor& bt = mw->constInit[np.inSlots[2]];
                if (bt.f.size() >= static_cast<size_t>(np.Mout)) {
                    std::memcpy(np.bias.data(), bt.f.data(), sizeof(float) * np.Mout);
                }
            }
            if (np.group == 1) {
                np.Kgemm = np.Cin * np.kh * np.kw;
                np.isGemmConv = (np.kh == 1 && np.kw == 1 && np.sh == 1 && np.sw == 1 &&
                                 np.p0 == 0 && np.p1 == 0 && np.p2 == 0 && np.p3 == 0);
                np.isIm2col = !np.isGemmConv;
                // 展开成 w_nk [Mout, Kgemm]（k 顺序 = (ky,kx,c)）
                std::vector<float> wnk(static_cast<size_t>(np.Mout) * np.Kgemm);
                std::vector<float> wkn(static_cast<size_t>(np.Kgemm) * np.Mout);
                for (int n = 0; n < np.Mout; n++) {
                    for (int c = 0; c < np.Cin; c++) {
                        for (int ky = 0; ky < np.kh; ky++) {
                            for (int kx = 0; kx < np.kw; kx++) {
                                int k = (ky * np.kw + kx) * np.Cin + c;
                                float v = wt.f[((static_cast<size_t>(n) * np.Cin + c) * np.kh + ky) * np.kw + kx];
                                wnk[static_cast<size_t>(n) * np.Kgemm + k] = v;
                                wkn[static_cast<size_t>(k) * np.Mout + n] = v;
                            }
                        }
                    }
                }
                quantize_pack_weight_nk(wnk.data(), np.Mout, np.Kgemm, true, np.bias.data(), np.pwI8);
                pack_weight_f32(wkn.data(), np.Kgemm, np.Mout, true, np.bias.data(), np.pwF32);
            } else {
                np.isDw = (np.group == np.Cin && np.Mout == np.Cin);
                np.dwW.assign(static_cast<size_t>(np.kh * np.kw) * np.Cin, 0.f);
                for (int n = 0; n < np.Mout; n++) {
                    for (int ky = 0; ky < np.kh; ky++) {
                        for (int kx = 0; kx < np.kw; kx++) {
                            np.dwW[static_cast<size_t>(ky * np.kw + kx) * np.Cin + n] =
                                wt.f[(static_cast<size_t>(n) * np.kh + ky) * np.kw + kx];
                        }
                    }
                }
            }
        } else if (np.raw.op == "BatchNormalization") {
            float eps = np.raw.getF("epsilon", 1e-5f);
            const Tensor& scale = mw->constInit[np.inSlots[1]];
            const Tensor& b = mw->constInit[np.inSlots[2]];
            const Tensor& mean = mw->constInit[np.inSlots[3]];
            const Tensor& var = mw->constInit[np.inSlots[4]];
            size_t C = scale.f.size();
            np.bnMul.resize(C);
            np.bnAdd.resize(C);
            for (size_t c = 0; c < C; c++) {
                float m = scale.f[c] / std::sqrt(var.f[c] + eps);
                np.bnMul[c] = m;
                np.bnAdd[c] = b.f[c] - mean.f[c] * m;
            }
        } else if (np.raw.op == "MatMul") {
            int bSlot = np.inSlots.size() > 1 ? np.inSlots[1] : -1;
            if (bSlot >= 0 && mw->isConstSlot[bSlot]) {
                const Tensor& wt = mw->constInit[bSlot];
                if (wt.shape.size() == 2 && !wt.isInt) {
                    np.isLinear = true;
                    int K = static_cast<int>(wt.shape[0]);
                    int N = static_cast<int>(wt.shape[1]);
                    quantize_pack_weight_i8(wt.f.data(), K, N, false, nullptr, np.pwI8);
                    pack_weight_f32(wt.f.data(), K, N, false, nullptr, np.pwF32);
                }
            }
        }
        if (np.raw.op == "Softmax") mw->lastSoftmaxNodeIdx = static_cast<int>(mw->nodes.size());
        mw->nodes.push_back(std::move(np));
    }
    (void)quantMode;
    return mw;
}

void ensure_nchw(Tensor& t) {
    if (!t.nhwc) return;
    if (t.shape.size() != 4) { t.nhwc = false; return; }
    int N = static_cast<int>(t.shape[0]);
    int C = static_cast<int>(t.shape[1]);
    int H = static_cast<int>(t.shape[2]);
    int W = static_cast<int>(t.shape[3]);
    FloatBuf tmp(t.f.size());
    nhwc_to_nchw(t.f.data(), tmp.data(), N, C, H, W);
    t.f.swap(tmp);
    t.nhwc = false;
}

void to_nhwc_inplace(Tensor& t) {
    if (t.nhwc) return;
    int N = static_cast<int>(t.shape[0]);
    int C = static_cast<int>(t.shape[1]);
    int H = static_cast<int>(t.shape[2]);
    int W = static_cast<int>(t.shape[3]);
    FloatBuf tmp(t.f.size());
    nchw_to_nhwc(t.f.data(), tmp.data(), N, C, H, W);
    t.f.swap(tmp);
    t.nhwc = true;
}

__attribute__((target("avx2,fma")))
void vec_copy_scale_add(const float* in, float* out, const float* mul, const float* add, int C, int64_t pixels) {
    for (int64_t p = 0; p < pixels; p++) {
        const float* ip = in + p * C;
        float* op = out + p * C;
        int c = 0;
        for (; c + 8 <= C; c += 8) {
            __m256 v = _mm256_loadu_ps(ip + c);
            __m256 m = _mm256_loadu_ps(mul + c);
            __m256 a = _mm256_loadu_ps(add + c);
            _mm256_storeu_ps(op + c, _mm256_fmadd_ps(v, m, a));
        }
        for (; c < C; c++) op[c] = ip[c] * mul[c] + add[c];
    }
}

__attribute__((target("avx2,fma")))
void vec_binary_same(const float* a, const float* b, float* o, size_t n, char op) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 r;
        if (op == '+') r = _mm256_add_ps(va, vb);
        else if (op == '-') r = _mm256_sub_ps(va, vb);
        else if (op == '*') r = _mm256_mul_ps(va, vb);
        else r = _mm256_div_ps(va, vb);
        _mm256_storeu_ps(o + i, r);
    }
    for (; i < n; i++) {
        if (op == '+') o[i] = a[i] + b[i];
        else if (op == '-') o[i] = a[i] - b[i];
        else if (op == '*') o[i] = a[i] * b[i];
        else o[i] = a[i] / b[i];
    }
}

__attribute__((target("avx2,fma")))
void vec_scalar_rhs(const float* a, float bv, float* o, size_t n, char op) {
    __m256 vb = _mm256_set1_ps(bv);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 r;
        if (op == '+') r = _mm256_add_ps(va, vb);
        else if (op == '-') r = _mm256_sub_ps(va, vb);
        else if (op == '*') r = _mm256_mul_ps(va, vb);
        else r = _mm256_div_ps(va, vb);
        _mm256_storeu_ps(o + i, r);
    }
    for (; i < n; i++) {
        if (op == '+') o[i] = a[i] + bv;
        else if (op == '-') o[i] = a[i] - bv;
        else if (op == '*') o[i] = a[i] * bv;
        else o[i] = a[i] / bv;
    }
}

// 标量在左：o[i] = bv op a[i]（当前只用于 '-' 与 '/'）。
// 与原先的标量循环逐位一致（IEEE 逐元素运算与向量宽度无关）。
__attribute__((target("avx2,fma")))
void vec_scalar_lhs(const float* a, float bv, float* o, size_t n, char op) {
    __m256 vb = _mm256_set1_ps(bv);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 r;
        if (op == '-') r = _mm256_sub_ps(vb, va);
        else r = _mm256_div_ps(vb, va);
        _mm256_storeu_ps(o + i, r);
    }
    for (; i < n; i++) {
        if (op == '-') o[i] = bv - a[i];
        else o[i] = bv / a[i];
    }
}

// ---- 融合元素级链的内核 ----------------------------------------------------
// 注意：AVX2 循环体必须放在带 target 属性的独立 static 函数里，
//       __attribute__((target(...))) 对 lambda 不生效。

// always_inline：避免 GCC 为这些 AVX2 函数生成"未启用 AVX"的外联副本（-Wpsabi 误报）
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 fusedBinOp(__m256 a, __m256 b, char op) {
    if (op == '+') return _mm256_add_ps(a, b);
    if (op == '-') return _mm256_sub_ps(a, b);
    if (op == '*') return _mm256_mul_ps(a, b);
    return _mm256_div_ps(a, b);
}

__attribute__((target("avx2,fma")))
static inline float fusedBinOpF(float a, float b, char op) {
    if (op == '+') return a + b;
    if (op == '-') return a - b;
    if (op == '*') return a * b;
    return a / b;
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 fusedApplyVec(const FusedStep& s, __m256 v, const float* tptr) {
    switch (s.kind) {
    case FK_SCALAR: {
        __m256 b = _mm256_set1_ps(s.scalar);
        return s.operandLeft ? fusedBinOp(b, v, static_cast<char>(s.op))
                             : fusedBinOp(v, b, static_cast<char>(s.op));
    }
    case FK_TENSOR: {
        __m256 b = _mm256_loadu_ps(tptr);
        return s.operandLeft ? fusedBinOp(b, v, static_cast<char>(s.op))
                             : fusedBinOp(v, b, static_cast<char>(s.op));
    }
    case FK_CLIP:
        return _mm256_max_ps(_mm256_set1_ps(s.lo), _mm256_min_ps(_mm256_set1_ps(s.hi), v));
    default:
        return v;
    }
}

__attribute__((target("avx2,fma")))
static inline float fusedApplyF(const FusedStep& s, float v, const float* tptr, size_t i) {
    switch (s.kind) {
    case FK_SCALAR:
        return s.operandLeft ? fusedBinOpF(s.scalar, v, static_cast<char>(s.op))
                             : fusedBinOpF(v, s.scalar, static_cast<char>(s.op));
    case FK_TENSOR: {
        float b = tptr[i];
        return s.operandLeft ? fusedBinOpF(b, v, static_cast<char>(s.op))
                             : fusedBinOpF(v, b, static_cast<char>(s.op));
    }
    case FK_CLIP:
        // 与 clipRowAvx2 的标量尾部逐位一致
        return std::min(s.hi, std::max(s.lo, v));
    default:
        return v;
    }
}

// 融合链主循环：[i0,i1) 为本线程分块，tailStart 之后走标量尾部
// （分界按整张量 n%8，与原 Clip 实现的分界一致）。
__attribute__((target("avx2,fma")))
static void fusedChainAvx2(const FusedStep* steps, int nSteps, const float* base, float* out,
                           const float* const* tptrs, float* const* matPtrs,
                           size_t i0, size_t i1, size_t tailStart) {
    for (size_t i = i0; i < i1;) {
        size_t vEnd = std::min(i1, tailStart);
        if (i + 8 <= vEnd) {
            __m256 rbase = _mm256_loadu_ps(base + i);
            __m256 v = rbase;
            for (int k = 0; k < nSteps; k++) {
                const FusedStep& s = steps[k];
                if (s.kind == FK_REPLAY) {
                    __m256 t = rbase;
                    for (int q = 0; q <= s.replayTo; q++) {
                        const FusedStep& sq = steps[q];
                        const float* tq = (sq.kind == FK_TENSOR && tptrs[q]) ? tptrs[q] + i : nullptr;
                        t = fusedApplyVec(sq, t, tq);
                    }
                    v = s.operandLeft ? fusedBinOp(t, v, static_cast<char>(s.op))
                                      : fusedBinOp(v, t, static_cast<char>(s.op));
                } else {
                    const float* tk = (s.kind == FK_TENSOR && tptrs[k]) ? tptrs[k] + i : nullptr;
                    v = fusedApplyVec(s, v, tk);
                }
                if (s.matSlot >= 0) _mm256_storeu_ps(matPtrs[k] + i, v);
            }
            _mm256_storeu_ps(out + i, v);
            i += 8;
            continue;
        }
        float v = base[i];
        for (int k = 0; k < nSteps; k++) {
            const FusedStep& s = steps[k];
            if (s.kind == FK_REPLAY) {
                float t = base[i];
                for (int q = 0; q <= s.replayTo; q++) t = fusedApplyF(steps[q], t, tptrs[q], i);
                v = s.operandLeft ? fusedBinOpF(t, v, static_cast<char>(s.op))
                                  : fusedBinOpF(v, t, static_cast<char>(s.op));
            } else {
                v = fusedApplyF(s, v, tptrs[k], i);
            }
            if (s.matSlot >= 0) matPtrs[k][i] = v;
        }
        out[i] = v;
        i++;
    }
}

__attribute__((target("avx2,fma")))
void dw_conv_nhwc_pixel(const float* inBase, float* outRow, const float* dwW, const float* bias,
                        int C, int H, int W, int kh, int kw, int sh, int sw, int p0, int p1,
                        int oy, int ox, int OH, int OW) {
    (void)OH; (void)OW;
    int c = 0;
    for (; c + 8 <= C; c += 8) _mm256_storeu_ps(outRow + c, _mm256_loadu_ps(bias + c));
    for (; c < C; c++) outRow[c] = bias[c];
    for (int ky = 0; ky < kh; ky++) {
        int iy = oy * sh + ky - p0;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < kw; kx++) {
            int ix = ox * sw + kx - p1;
            if (ix < 0 || ix >= W) continue;
            const float* ip = inBase + ((size_t)iy * W + ix) * C;
            const float* wp = dwW + (size_t)(ky * kw + kx) * C;
            int cc = 0;
            for (; cc + 8 <= C; cc += 8) {
                __m256 acc = _mm256_loadu_ps(outRow + cc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(ip + cc), _mm256_loadu_ps(wp + cc), acc);
                _mm256_storeu_ps(outRow + cc, acc);
            }
            for (; cc < C; cc++) outRow[cc] += ip[cc] * wp[cc];
        }
    }
}

// Depthwise 寄存器累加版：每个 16 通道向量只读 1 次 bias、在寄存器内跨全部 tap 累加、最后写回 1 次。
// 每个通道的 FMA 顺序严格保持 ky 升序、kx 升序（与 dw_conv_nhwc_pixel 完全一致），结果逐位不变。
__attribute__((target("avx2,fma")))
void dw_conv_nhwc_pixel_reg(const float* inBase, float* outRow, const float* dwW, const float* bias,
                            int C, int H, int W, int kh, int kw, int sh, int sw, int p0, int p1,
                            int oy, int ox, int OH, int OW) {
    (void)OH; (void)OW;
    int cc = 0;
    for (; cc + 16 <= C; cc += 16) {
        __m256 a0 = _mm256_loadu_ps(bias + cc);
        __m256 a1 = _mm256_loadu_ps(bias + cc + 8);
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * sh + ky - p0;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * sw + kx - p1;
                if (ix < 0 || ix >= W) continue;
                const float* ip = inBase + ((size_t)iy * W + ix) * C + cc;
                const float* wp = dwW + (size_t)(ky * kw + kx) * C + cc;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wp), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ip + 8), _mm256_loadu_ps(wp + 8), a1);
            }
        }
        _mm256_storeu_ps(outRow + cc, a0);
        _mm256_storeu_ps(outRow + cc + 8, a1);
    }
    for (; cc + 8 <= C; cc += 8) {
        __m256 a0 = _mm256_loadu_ps(bias + cc);
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * sh + ky - p0;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * sw + kx - p1;
                if (ix < 0 || ix >= W) continue;
                const float* ip = inBase + ((size_t)iy * W + ix) * C + cc;
                const float* wp = dwW + (size_t)(ky * kw + kx) * C + cc;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ip), _mm256_loadu_ps(wp), a0);
            }
        }
        _mm256_storeu_ps(outRow + cc, a0);
    }
    for (; cc < C; cc++) {
        float acc = bias[cc];
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * sh + ky - p0;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * sw + kx - p1;
                if (ix < 0 || ix >= W) continue;
                acc = std::fma(inBase[(static_cast<size_t>(iy) * W + ix) * C + cc],
                               dwW[static_cast<size_t>(ky * kw + kx) * C + cc], acc);
            }
        }
        outRow[cc] = acc;
    }
}

__attribute__((target("avx2,fma")))
void mm_small_2d(const float* A, const float* B, float* C, int M, int K, int N) {
    int j = 0;
    for (; j + 8 <= N; j += 8) {
        for (int i = 0; i < M; i++) {
            __m256 acc = _mm256_setzero_ps();
            const float* a = A + i * K;
            const float* b = B + j;
            for (int k = 0; k < K; k++) {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(a[k]), _mm256_loadu_ps(b + k * N), acc);
            }
            _mm256_storeu_ps(C + i * N + j, acc);
        }
    }
    for (; j < N; j++) {
        for (int i = 0; i < M; i++) {
            float s = 0.f;
            for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
    }
}


__attribute__((target("avx2,fma")))
static void gap_nhwc_impl(const float* in, float* out, int N, int spatial, int C) {
    for (int n = 0; n < N; n++) {
        const float* ip = in + static_cast<size_t>(n) * spatial * C;
        float* op = out + static_cast<size_t>(n) * C;
        int c = 0;
        for (; c + 8 <= C; c += 8) _mm256_storeu_ps(op + c, _mm256_setzero_ps());
        for (; c < C; c++) op[c] = 0.f;
        for (int s = 0; s < spatial; s++) {
            const float* row = ip + static_cast<size_t>(s) * C;
            int cc = 0;
            for (; cc + 8 <= C; cc += 8) {
                _mm256_storeu_ps(op + cc, _mm256_add_ps(_mm256_loadu_ps(op + cc), _mm256_loadu_ps(row + cc)));
            }
            for (; cc < C; cc++) op[cc] += row[cc];
        }
        float inv = 1.f / spatial;
        for (c = 0; c < C; c++) op[c] *= inv;
    }
}


__attribute__((target("avx2,fma")))
static void hardSigmoidRowFma(const float* in, float* out, size_t n, float alpha, float beta) {
    // 与 executeNode 的 HardSigmoid 分支（同 target 属性、同 -O3）保持完全一致的指令生成
    for (size_t i = 0; i < n; i++) out[i] = std::min(1.f, std::max(0.f, alpha * in[i] + beta));
}

static void gap_nhwc_dispatch(const float* in, float* out, int N, int spatial, int C, ThreadPool* tp) {
    int Tn = tp ? tp->thread_count() : 1;
    if (!tp || Tn <= 1 || N <= 1) { gap_nhwc_impl(in, out, N, spatial, C); return; }
    int jobs = std::min(N, Tn);
    tp->run(jobs, [&, jobs](int job, int) {
        int n0 = N * job / jobs, n1 = N * (job + 1) / jobs;
        gap_nhwc_impl(in + static_cast<size_t>(n0) * spatial * C, out + static_cast<size_t>(n0) * C, n1 - n0, spatial, C);
    });
}

// HardSwish epilogue 标量尾部（与 epilogueVec8 的非 FMA 运算顺序一致）
static inline float epilogueScalarF(float x, const ConvEpilogueParams& ep) {
    float a = x * ep.s;
    asm("" : "+x"(a));
    const float b = a + ep.t;
    const float c = b + ep.three;
    const float d = std::min(ep.hi, std::max(ep.lo, c));
    const float e = b * d;
    const float f = e / ep.six;
    float g = f * ep.m;
    asm("" : "+x"(g));
    return g + ep.b2;
}

__attribute__((target("avx2,fma")))
static void applyEpilogueRowAvx2(float* p, int n, const ConvEpilogueParams& ep) {
    const __m256 vs = _mm256_set1_ps(ep.s), vt = _mm256_set1_ps(ep.t), vthree = _mm256_set1_ps(ep.three);
    const __m256 vlo = _mm256_set1_ps(ep.lo), vhi = _mm256_set1_ps(ep.hi), vsix = _mm256_set1_ps(ep.six);
    const __m256 vm = _mm256_set1_ps(ep.m), vb2 = _mm256_set1_ps(ep.b2);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(p + i), vs);
        asm("" : "+x"(a));
        __m256 b = _mm256_add_ps(a, vt);
        __m256 c = _mm256_add_ps(b, vthree);
        __m256 d = _mm256_max_ps(vlo, _mm256_min_ps(vhi, c));
        __m256 e = _mm256_mul_ps(b, d);
        __m256 f = _mm256_div_ps(e, vsix);
        __m256 g = _mm256_mul_ps(f, vm);
        asm("" : "+x"(g));
        _mm256_storeu_ps(p + i, _mm256_add_ps(g, vb2));
    }
    for (; i < n; i++) p[i] = epilogueScalarF(p[i], ep);
}

struct ConvEpiloguePlan {
    ConvEpilogueParams ep;
    int outSlot = -1; // 链末（Conv+8）的输出槽，Conv 直接写回这里
};

// SE（Squeeze-and-Excitation）门控输入侧直通计划：
// 静态匹配 GAP -> Conv1x1 -> Relu -> Conv1x1 -> HardSigmoid -> Mul(T, gate) -> 消费 1x1 Conv。
// 运行时只算 N*C 量级的门控向量，Mul 的大张量不物化；门控在下游 Conv 激活量化前逐通道乘入。
struct SeGatePlan {
    bool enabled = false;
    int tSlot = -1;          // 被门控的原始特征图槽（上游正常物化，物理 NHWC）
    int firstNode = -1;      // GAP 节点下标（SE 段起点）
    int lastSeNode = -1;     // Mul 节点下标（SE 段终点）
    int fc1Node = -1, fc2Node = -1, hsNode = -1;
    int mulOutSlot = -1;     // 原 Mul 输出槽（跳过物化）
    int c = 0;               // 通道数 C（门控长度）
    float alpha = 0.2f, beta = 0.5f;
};

struct Engine {
    std::shared_ptr<ModelWeights> mw;
    std::unique_ptr<ThreadPool> pool;
    std::vector<Tensor> slots;
    std::vector<int> lastUse;
    // 融合链辅助
    std::vector<std::vector<int>> slotConsumers; // 每个槽的消费者（节点下标，升序）
    std::vector<int> slotProducer;               // 每个槽的生产节点（-1 = 外部/常量）
    std::vector<char> fusedCovered;               // 本次运行中已被融合链执行的节点
    std::vector<int64_t> fusedElemCount;          // 融合链中间结果的元素数（仅诊断输出用）
    std::vector<ConvEpiloguePlan> convEpilogue;   // 每个 Conv 节点可选的 epilogue（默认 disabled）
    std::vector<SeGatePlan> seGatePlan;           // 按下游消费 Conv 节点下标索引的 SE 门控计划
    std::vector<int> seSkipNodes;                 // 被 SE 门控直通接管的 SE 内部节点
    FloatBuf seScratch;                           // SE 小向量临时缓冲（仅 N*C 量级）
    // 分类头 GEMM 写回即在线 Softmax-Argmax 计划（outputMode==2 且 INT8 时生效）
    int smGemmNode = -1, smAddNode = -1, smSoftmaxNode = -1;
    int smBiasSlot = -1, smMulOutIgnored = -1, smAddOutSlot = -1;
    int quantMode = 0;
    int outputMode = 0;
    std::mutex runMu;
    std::vector<float> compactOut;
    FloatBuf im2colBuf;
    std::vector<FloatBuf> poolBufs;
    std::map<std::string, double> profOpMs;
    std::map<int, double> profNodeMs;
    double profTotalMs = 0;

    size_t poolBufBytes = 0;
    static constexpr size_t MAX_POOL_BYTES = 4096ULL * 1024 * 1024; // 复用池缓存上限 4GB（按需驻留，避免大特征图反复释放触发缺页）

    void acquireF(Tensor& t, size_t n) {
        t.isInt = false;
        if (t.f.capacity() >= n) { t.f.resize(n); return; }
        size_t best = poolBufs.size();
        for (size_t i = 0; i < poolBufs.size(); i++) {
            if (poolBufs[i].capacity() >= n) {
                if (best == poolBufs.size() || poolBufs[i].capacity() < poolBufs[best].capacity()) best = i;
            }
        }
        if (best != poolBufs.size()) {
            poolBufBytes -= poolBufs[best].capacity() * sizeof(float);
            t.f = std::move(poolBufs[best]);
            poolBufs[best] = std::move(poolBufs.back());
            poolBufs.pop_back();
            t.f.resize(n);
            return;
        }
        t.f.resize(n);
    }

    void releaseTensorBuf(Tensor& t) {
        t.f.clear();
        if (t.i.capacity() > 1024) std::vector<int64_t>().swap(t.i); else t.i.clear();
        t.nhwc = false;
        t.isInt = false;
        if (t.f.capacity() * sizeof(float) >= 32768) {
            if (poolBufBytes + t.f.capacity() * sizeof(float) <= MAX_POOL_BYTES) {
                poolBufBytes += t.f.capacity() * sizeof(float);
                poolBufs.push_back(std::move(t.f));
                t.f.clear();
            } else {
                FloatBuf().swap(t.f); // 真正释放内存给系统
            }
        }
    }

    void releaseIfLast(int s, int nodeIdx) {
        if (s < 0 || s == mw->outSlot || mw->isConstSlot[s] || lastUse[s] != nodeIdx) return;
        releaseTensorBuf(slots[s]);
    }

    // 槽 -> 生产者/消费者索引（每次 init 一次）
    void buildSlotIndex() {
        lastUse.assign(mw->numSlots, -1);
        slotProducer.assign(mw->numSlots, -1);
        slotConsumers.assign(mw->numSlots, std::vector<int>());
        for (size_t i = 0; i < mw->nodes.size(); i++) {
            for (int is : mw->nodes[i].inSlots) {
                if (is < 0) continue;
                lastUse[is] = static_cast<int>(i);
                slotConsumers[is].push_back(static_cast<int>(i));
            }
            for (int os : mw->nodes[i].outSlots) {
                if (os < 0) continue;
                if (slotProducer[os] < 0) slotProducer[os] = static_cast<int>(i);
            }
        }
        fusedCovered.assign(mw->nodes.size(), 0);
        fusedElemCount.assign(mw->numSlots, -1);
        buildConvEpilogues();
        buildWritebackFusions();
    }

    // 静态识别「Conv 紧跟 8 节点 HardSwish 纯逐元素链」并生成 epilogue 计划。
    // 全部条件在初始化时校验；任何一条不满足就保持 disabled，回退到原有逐节点/融合链执行。
    // 不改动 ModelWeights（多实例共享只读），也不改动 slotProducer/slotConsumers 拓扑索引。
    void buildConvEpilogues() {
        convEpilogue.assign(mw->nodes.size(), ConvEpiloguePlan());
        static const bool noFusion = (getenv("SI_NO_FUSION") != nullptr);
        if (noFusion) return;
        const int nn = static_cast<int>(mw->nodes.size());
        auto constScalar = [&](int s, float& v) -> bool {
            if (s < 0 || s >= mw->numSlots) return false;
            if (!mw->isConstSlot[s] || slots[s].isInt || slots[s].f.size() != 1) return false;
            v = slots[s].f[0];
            return std::isfinite(v);
        };
        // 二元算子：primary 槽为链上主输入，另一个操作数必须是常量标量（* 和 + 可交换，但记录顺序无关）
        auto commScalarOp = [&](int u, const char* opName, int primarySlot, float& val) -> bool {
            if (u >= nn || mw->nodes[u].raw.op != opName) return false;
            const auto& ins = mw->nodes[u].inSlots;
            if (ins.size() != 2) return false;
            if (ins[0] == primarySlot && ins[1] != primarySlot) return constScalar(ins[1], val);
            if (ins[1] == primarySlot && ins[0] != primarySlot) return constScalar(ins[0], val);
            return false;
        };
        int coveredUntil = -1;
        int matched = 0;
        for (int i = 0; i + 8 < nn; i++) {
            if (i <= coveredUntil) continue;
            const NodePlan& cn = mw->nodes[i];
            if (cn.raw.op != "Conv" || cn.outSlots.size() != 1) continue;
            const int convOut = cn.outSlots[0];
            if (convOut < 0 || convOut >= mw->numSlots || convOut == mw->outSlot || mw->isConstSlot[convOut]) continue;
            // Conv 输出只能被链首（Conv+1）消费
            if (slotConsumers[convOut].size() != 1 || slotConsumers[convOut][0] != i + 1) continue;

            static const char* expOps[8] = {"Mul", "Add", "Add", "Clip", "Mul", "Div", "Mul", "Add"};
            bool ok = true;
            for (int k = 1; k <= 8; k++) {
                const NodePlan& mn = mw->nodes[i + k];
                if (mn.raw.op != expOps[k - 1] || mn.outSlots.size() != 1) { ok = false; break; }
                int os = mn.outSlots[0];
                if (os < 0 || os >= mw->numSlots || os == mw->outSlot || mw->isConstSlot[os]) { ok = false; break; }
                if (os == convOut || slotProducer[os] != i + k) { ok = false; break; }
            }
            if (!ok) continue;

            float s = 1.f, t = 0.f, three = 3.f, lo = 0.f, hi = 6.f, six = 6.f, m = 1.f, b2 = 0.f;
            const int o1 = mw->nodes[i + 1].outSlots[0];
            const int o2 = mw->nodes[i + 2].outSlots[0];
            const int o3 = mw->nodes[i + 3].outSlots[0];
            const int o4 = mw->nodes[i + 4].outSlots[0];
            const int o5 = mw->nodes[i + 5].outSlots[0];
            const int o6 = mw->nodes[i + 6].outSlots[0];
            const int o7 = mw->nodes[i + 7].outSlots[0];
            const int o8 = mw->nodes[i + 8].outSlots[0];
            // 链内 8 个输出槽两两不同
            {
                int outs8[8] = {o1, o2, o3, o4, o5, o6, o7, o8};
                for (int a = 0; a < 8 && ok; a++) {
                    for (int b = a + 1; b < 8; b++) {
                        if (outs8[a] == outs8[b]) { ok = false; break; }
                    }
                }
            }
            if (!ok) continue;

            // 1: Mul(x, s) -> a
            if (!commScalarOp(i + 1, "Mul", convOut, s)) continue;
            // 2: Add(a, t) -> b
            if (!commScalarOp(i + 2, "Add", o1, t)) continue;
            // 3: Add(b, 3) -> c
            if (!commScalarOp(i + 3, "Add", o2, three)) continue;
            // 4: Clip(c, lo, hi) -> d
            {
                const NodePlan& clipN = mw->nodes[i + 4];
                const auto& ins = clipN.inSlots;
                if (ins.empty() || ins[0] != o3) continue;
                if (ins.size() > 1 && ins[1] >= 0) { if (!constScalar(ins[1], lo)) continue; }
                else lo = clipN.raw.getF("min", -1e30f);
                if (ins.size() > 2 && ins[2] >= 0) { if (!constScalar(ins[2], hi)) continue; }
                else hi = clipN.raw.getF("max", 1e30f);
                if (!std::isfinite(lo) || !std::isfinite(hi)) continue;
            }
            // 5: Mul(b, d) -> e：两个输入必须恰好是 o2 与 o4（无外部残差）
            {
                const auto& ins = mw->nodes[i + 5].inSlots;
                if (ins.size() != 2) continue;
                if (!((ins[0] == o2 && ins[1] == o4) || (ins[0] == o4 && ins[1] == o2))) continue;
            }
            // 6: Div(e, 6) -> f：必须 e 在左、标量除数在右（保证除法而非乘倒数）
            {
                const auto& ins = mw->nodes[i + 6].inSlots;
                if (ins.size() != 2 || ins[0] != o5) continue;
                if (!constScalar(ins[1], six) || six == 0.f) continue;
            }
            // 7: Mul(f, m) -> g
            if (!commScalarOp(i + 7, "Mul", o6, m)) continue;
            // 8: Add(g, b2) -> h
            if (!commScalarOp(i + 8, "Add", o7, b2)) continue;

            // 中间结果（含 Conv 原始输出与链内 o1..o7）不得被链外任何节点消费
            int interm[8] = {convOut, o1, o2, o3, o4, o5, o6, o7};
            for (int k = 0; k < 8 && ok; k++) {
                for (int c : slotConsumers[interm[k]]) {
                    if (c <= i || c > i + 8) { ok = false; break; }
                }
            }
            // 链末输出不能被被跳过的链内节点消费
            if (!ok) continue;
            for (int c : slotConsumers[o8]) {
                if (c <= i + 8) { ok = false; break; }
            }
            if (!ok) continue;

            ConvEpiloguePlan plan;
            plan.ep.enabled = true;
            plan.ep.s = s; plan.ep.t = t; plan.ep.three = three;
            plan.ep.lo = lo; plan.ep.hi = hi; plan.ep.six = six;
            plan.ep.m = m; plan.ep.b2 = b2;
            plan.outSlot = o8;
            convEpilogue[i] = std::move(plan);
            coveredUntil = i + 8;
            matched++;
        }
        if (getenv("SI_DEBUG") != nullptr) {
            std::fprintf(stderr, "[epilogue] matched Conv epilogue chains=%d\n", matched);
            std::fflush(stderr);
        }
    }

    // 写回即归约 / 输入侧门控直通 计划构建。全部静态校验失败即保持 disabled，回退原逐节点路径。
    // 开关：
    //   SI_NO_FUSION=1     关闭全部融合（含原 Conv epilogue）
    //   SI_NO_SM_FUSION=1  仅关闭分类头写回即在线 Softmax-Argmax
    //   SI_NO_SE_FUSION=1  仅关闭 SE 门控输入侧直通
    void buildWritebackFusions() {
        seGatePlan.assign(mw->nodes.size(), SeGatePlan());
        smGemmNode = smAddNode = smSoftmaxNode = smBiasSlot = -1;
        smAddOutSlot = -1;
        seSkipNodes.clear();
        static const bool noFusion = (getenv("SI_NO_FUSION") != nullptr);
        if (noFusion) return;
        const int nn = static_cast<int>(mw->nodes.size());

        // ---- 1) 分类头 MatMul -> Add([N] const bias) -> Softmax(last) ----
        if (getenv("SI_NO_SM_FUSION") == nullptr) {
            int lastSm = mw->lastSoftmaxNodeIdx;
            if (lastSm >= 2 && lastSm < nn && mw->nodes[lastSm].raw.op == "Softmax" &&
                mw->nodes[lastSm].inSlots.size() == 1 && mw->nodes[lastSm].outSlots.size() == 1 &&
                mw->nodes[lastSm].outSlots[0] == mw->outSlot) {
                int addOut = mw->nodes[lastSm].inSlots[0];
                int addIdx = slotProducer[addOut];
                if (addIdx >= 1 && addIdx == lastSm - 1 && mw->nodes[addIdx].raw.op == "Add" &&
                    mw->nodes[addIdx].outSlots.size() == 1 &&
                    slotConsumers[addOut].size() == 1 && slotConsumers[addOut][0] == lastSm) {
                    const auto& aIns = mw->nodes[addIdx].inSlots;
                    int mmOut = -1, bSlot = -1;
                    for (int k = 0; k < 2; k++) {
                        int s = aIns[k];
                        if (s >= 0 && s < mw->numSlots && mw->isConstSlot[s] && !slots[s].isInt) bSlot = s;
                    }
                    if (bSlot >= 0) {
                        for (int k = 0; k < 2; k++) {
                            int s = aIns[k];
                            if (s != bSlot) mmOut = s;
                        }
                    }
                    int mmIdx = mmOut >= 0 ? slotProducer[mmOut] : -1;
                    if (mmIdx >= 0 && mmIdx == addIdx - 1 && mw->nodes[mmIdx].raw.op == "MatMul" &&
                        mw->nodes[mmIdx].isLinear && mw->nodes[mmIdx].outSlots.size() == 1 &&
                        mw->nodes[mmIdx].outSlots[0] == mmOut &&
                        slotConsumers[mmOut].size() == 1 && slotConsumers[mmOut][0] == addIdx) {
                        int nCls = mw->nodes[mmIdx].pwI8.N;
                        if (nCls > 0 && static_cast<int>(slots[bSlot].f.size()) == nCls) {
                            smGemmNode = mmIdx; smAddNode = addIdx; smSoftmaxNode = lastSm;
                            smBiasSlot = bSlot; smAddOutSlot = addOut;
                        }
                    }
                }
            }
        }

        // ---- 2) SE 门控子图：GAP -> Conv1x1 -> Relu -> Conv1x1 -> HardSigmoid -> Mul(T, hs) -> 1x1 Conv ----
        if (getenv("SI_NO_SE_FUSION") == nullptr) {
            std::vector<char> seNodeUsed(nn, 0);
            auto singleInternal = [&](int s, int prod, int nextCons) -> bool {
                if (s < 0 || s >= mw->numSlots || mw->isConstSlot[s] || s == mw->outSlot) return false;
                if (slotProducer[s] != prod) return false;
                const auto& cs = slotConsumers[s];
                return cs.size() == 1 && cs[0] == nextCons;
            };
            for (int g = 0; g + 6 < nn; g++) {
                if (seNodeUsed[g]) continue;
                const NodePlan& gn = mw->nodes[g];
                if (gn.raw.op != "GlobalAveragePool" || gn.inSlots.size() != 1 || gn.outSlots.size() != 1) continue;
                int tSlot = gn.inSlots[0];
                if (tSlot < 0 || tSlot >= mw->numSlots || mw->isConstSlot[tSlot] || tSlot == mw->outSlot) continue;
                // T 的消费者必须恰好是 GAP(g) 与链末 Mul(g+5)
                const auto& tc = slotConsumers[tSlot];
                if (tc.size() != 2 || tc[0] != g || tc[1] != g + 5) continue;

                const NodePlan& c1 = mw->nodes[g + 1];
                const NodePlan& rl = mw->nodes[g + 2];
                const NodePlan& c2 = mw->nodes[g + 3];
                const NodePlan& hs = mw->nodes[g + 4];
                const NodePlan& ml = mw->nodes[g + 5];
                if (c1.raw.op != "Conv" || !c1.isGemmConv || c1.group != 1 || c1.outSlots.size() != 1) continue;
                if (rl.raw.op != "Relu" || rl.inSlots.size() != 1 || rl.outSlots.size() != 1) continue;
                if (c2.raw.op != "Conv" || !c2.isGemmConv || c2.group != 1 || c2.outSlots.size() != 1) continue;
                if (hs.raw.op != "HardSigmoid" || hs.inSlots.size() != 1 || hs.outSlots.size() != 1) continue;
                if (ml.raw.op != "Mul" || ml.inSlots.size() != 2 || ml.outSlots.size() != 1) continue;
                int gapOut = gn.outSlots[0], c1Out = c1.outSlots[0], rOut = rl.outSlots[0];
                int c2Out = c2.outSlots[0], hsOut = hs.outSlots[0], mulOut = ml.outSlots[0];
                if (!singleInternal(gapOut, g, g + 1)) continue;
                if (rl.inSlots[0] != c1Out || !singleInternal(c1Out, g + 1, g + 2)) continue;
                if (c2.inSlots[0] != rOut || !singleInternal(rOut, g + 2, g + 3)) continue;
                if (hs.inSlots[0] != c2Out || !singleInternal(c2Out, g + 3, g + 4)) continue;
                if (!((ml.inSlots[0] == tSlot && ml.inSlots[1] == hsOut) ||
                      (ml.inSlots[1] == tSlot && ml.inSlots[0] == hsOut))) continue;
                if (mulOut < 0 || mulOut >= mw->numSlots || mw->isConstSlot[mulOut] || mulOut == mw->outSlot) continue;
                if (slotProducer[mulOut] != g + 5) continue;

                const auto& mc = slotConsumers[mulOut];
                if (mc.size() != 1) continue;
                int cons = mc[0];
                if (cons <= g + 5 || cons >= nn || seGatePlan[cons].enabled) continue;
                const NodePlan& cn = mw->nodes[cons];
                if (cn.raw.op != "Conv" || !cn.isGemmConv || cn.group != 1 || cn.inSlots.empty() || cn.inSlots[0] != mulOut) continue;

                int C = c1.pwI8.K;
                int M1 = c1.Mout, K2 = c2.pwI8.K, M2 = c2.Mout;
                if (C <= 0 || C != cn.Cin || M1 <= 0 || M2 != C || K2 != M1) continue;

                SeGatePlan p;
                p.enabled = true;
                p.tSlot = tSlot; p.firstNode = g; p.lastSeNode = g + 5;
                p.fc1Node = g + 1; p.fc2Node = g + 3; p.hsNode = g + 4;
                p.mulOutSlot = mulOut; p.c = C;
                p.alpha = hs.raw.getF("alpha", 0.2f); p.beta = hs.raw.getF("beta", 0.5f);
                seGatePlan[cons] = p;
                // T 原本在 Mul(g+5) 被释放，推迟到最后一次实际读取 T 的消费 Conv(cons) 之后
                lastUse[tSlot] = std::max(lastUse[tSlot], cons);
                for (int u = g; u <= g + 5; u++) { seNodeUsed[u] = 1; seSkipNodes.push_back(u); }
            }
        }

        if (getenv("SI_DEBUG") != nullptr) {
            std::fprintf(stderr, "[writeback] smGemm=%d smAdd=%d smSoftmax=%d seConsumers=%zu\n",
                         smGemmNode, smAddNode, smSoftmaxNode, seSkipNodes.size() / 6);
            std::fflush(stderr);
        }
    }

    // 该槽能否被原地写入（它的最后一个消费者就是当前节点）
    bool canInPlace(int slot, int nodeIdx, size_t nOut) const {
        if (slot < 0 || slot >= static_cast<int>(slots.size())) return false;
        if (slot == mw->outSlot) return false;      // 不能覆盖模型输出
        if (mw->isConstSlot[slot]) return false;    // 不能改写常量（权重）
        if (lastUse[slot] != nodeIdx) return false; // 还有其他消费者
        const Tensor& t = slots[slot];
        if (t.isInt) return false;
        if (t.f.capacity() < nOut) return false;
        return true;
    }

    static bool isElemWiseOp(const std::string& op) {
        return op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Clip";
    }
    static char elemWiseChar(const std::string& op) {
        return op == "Add" ? '+' : op == "Sub" ? '-' : op == "Mul" ? '*' : '/';
    }

    // 以 nodeIdx 为链首构建融合链。失败返回 false（调用方回落到逐节点执行）。
    bool buildFusedProg(int nodeIdx, FusedProg& p) {
        static const bool noFusion = (getenv("SI_NO_FUSION") != nullptr);
        if (noFusion) return false;
        p = FusedProg();
        if (nodeIdx < 0 || nodeIdx >= static_cast<int>(mw->nodes.size())) return false;
        const std::string& op0 = mw->nodes[nodeIdx].raw.op;
        if (!isElemWiseOp(op0)) return false;
        if (mw->nodes[nodeIdx].outSlots.size() != 1) return false;

        // 1) 沿数据流收集链成员（静态拓扑）
        std::vector<int> members;
        int cur = nodeIdx;
        for (;;) {
            members.push_back(cur);
            int os = mw->nodes[cur].outSlots[0];
            int next = -1;
            for (int c : slotConsumers[os]) {
                if (c <= cur) continue;
                if (!isElemWiseOp(mw->nodes[c].raw.op)) continue;
                if (mw->nodes[c].outSlots.size() != 1) continue;
                next = c;
                break;
            }
            if (next < 0) break;
            cur = next;
        }
        if (members.size() < 2) return false;

        auto slotElems = [&](int s) -> size_t {
            if (s < 0 || s >= static_cast<int>(slots.size())) return 0;
            const Tensor& t = slots[s];
            return t.isInt ? t.i.size() : t.f.size();
        };
        // 外部操作数必须已经在链首节点之前算好（否则链内提前执行会读到过期值）
        auto externOperandReady = [&](int s) -> bool {
            if (s < 0 || s >= static_cast<int>(slotProducer.size())) return false;
            int prod = slotProducer[s];
            if (prod < 0) return true; // 常量 / 外部输入
            return prod < nodeIdx;     // 已在链首之前执行完毕
        };

        // 2) 判定链首的基准张量（数据输入）
        int baseSlot = -1;
        if (op0 == "Clip") {
            if (mw->nodes[nodeIdx].inSlots.empty()) return false;
            baseSlot = mw->nodes[nodeIdx].inSlots[0];
        } else {
            if (mw->nodes[nodeIdx].inSlots.size() < 2) return false;
            int s0 = mw->nodes[nodeIdx].inSlots[0];
            int s1 = mw->nodes[nodeIdx].inSlots[1];
            size_t n0 = slotElems(s0), n1 = slotElems(s1);
            if (n0 == 1 && n1 > 1) baseSlot = s1;
            else if (n1 == 1 && n0 > 1) baseSlot = s0;
            else if (n0 > 1 && n0 == n1) baseSlot = s0;
            else return false;
        }
        const Tensor& bt = slots[baseSlot];
        if (bt.isInt || bt.f.empty()) return false;
        if (!externOperandReady(baseSlot)) return false;
        if (bt.nhwc && bt.shape.size() != 4) return false;
        size_t n = bt.f.size();

        // 3) 逐成员构造步骤（失败则把链截断到该成员之前）
        std::vector<FusedStep> steps;
        int prevOut = -1;
        for (size_t j = 0; j < members.size(); j++) {
            const NodePlan& mn = mw->nodes[members[j]];
            const std::string& mop = mn.raw.op;
            FusedStep st;
            if (mop == "Clip") {
                if (mn.inSlots.empty()) { members.resize(j); steps.resize(j); break; }
                int primary = (j == 0) ? baseSlot : prevOut;
                if (mn.inSlots[0] != primary) { members.resize(j); steps.resize(j); break; }
                float lo = -1e30f, hi = 1e30f;
                if (mn.inSlots.size() > 1 && mn.inSlots[1] >= 0) {
                    if (!externOperandReady(mn.inSlots[1])) { members.resize(j); steps.resize(j); break; }
                    const Tensor& t = slots[mn.inSlots[1]];
                    if (t.isInt) {
                        if (t.i.empty()) { members.resize(j); steps.resize(j); break; }
                        lo = static_cast<float>(t.i[0]);
                    } else {
                        if (t.f.size() != 1) { members.resize(j); steps.resize(j); break; }
                        lo = t.f[0];
                    }
                } else if (mn.raw.attrF.count("min")) lo = mn.raw.getF("min", lo);
                if (mn.inSlots.size() > 2 && mn.inSlots[2] >= 0) {
                    if (!externOperandReady(mn.inSlots[2])) { members.resize(j); steps.resize(j); break; }
                    const Tensor& t = slots[mn.inSlots[2]];
                    if (t.isInt) {
                        if (t.i.empty()) { members.resize(j); steps.resize(j); break; }
                        hi = static_cast<float>(t.i[0]);
                    } else {
                        if (t.f.size() != 1) { members.resize(j); steps.resize(j); break; }
                        hi = t.f[0];
                    }
                } else if (mn.raw.attrF.count("max")) hi = mn.raw.getF("max", hi);
                st.kind = FK_CLIP;
                st.lo = lo;
                st.hi = hi;
            } else {
                if (mn.inSlots.size() < 2) { members.resize(j); steps.resize(j); break; }
                int s0 = mn.inSlots[0], s1 = mn.inSlots[1];
                int primary = (j == 0) ? baseSlot : prevOut;
                int operandSlot;
                if (s0 == primary && s1 != primary) operandSlot = s1;
                else if (s1 == primary && s0 != primary) operandSlot = s0;
                else { members.resize(j); steps.resize(j); break; }
                char oc = elemWiseChar(mop);
                // 操作数若由组内成员产生 -> 重放该成员之后的值（不落内存）
                int prod = (operandSlot >= 0 && operandSlot < static_cast<int>(slotProducer.size()))
                               ? slotProducer[operandSlot] : -1;
                int refIdx = -1;
                if (prod >= 0) {
                    for (size_t q = 0; q < j; q++) {
                        if (members[q] == prod) { refIdx = static_cast<int>(q); break; }
                    }
                    if (refIdx < 0) { members.resize(j); steps.resize(j); break; }
                    bool nested = false;
                    for (size_t q = 0; q <= static_cast<size_t>(refIdx) && q < steps.size(); q++) {
                        if (steps[q].kind == FK_REPLAY) { nested = true; break; }
                    }
                    if (nested) { members.resize(j); steps.resize(j); break; }
                    st.kind = FK_REPLAY;
                    st.replayTo = refIdx;
                    st.op = static_cast<uint8_t>(oc);
                    st.operandLeft = (operandSlot == s0) ? 1 : 0;
                } else {
                    const Tensor& ot = slots[operandSlot];
                    if (!externOperandReady(operandSlot)) { members.resize(j); steps.resize(j); break; }
                    if (ot.isInt) { members.resize(j); steps.resize(j); break; } // 原实现走 runBinaryInt
                    if (ot.f.size() == 1) {
                        st.kind = FK_SCALAR;
                        st.scalar = ot.f[0];
                        st.op = static_cast<uint8_t>(oc);
                        // 原实现对标量广播：'+'/'*' 归一化为标量在右，'-'/'/' 保留左标量语义
                        st.operandLeft = ((operandSlot == s0) && (oc == '-' || oc == '/')) ? 1 : 0;
                    } else if (ot.f.size() == n) {
                        st.kind = FK_TENSOR;
                        st.slot = operandSlot;
                        st.op = static_cast<uint8_t>(oc);
                        st.operandLeft = (operandSlot == s0) ? 1 : 0;
                    } else {
                        members.resize(j); steps.resize(j); break;
                    }
                }
            }
            steps.push_back(st);
            prevOut = mn.outSlots[0];
        }
        if (members.size() < 2) return false;

        // 4) 组内成员的输出若还有组外消费者，必须落盘（值与逐节点执行一致）
        for (size_t j = 0; j + 1 < members.size(); j++) {
            int os = mw->nodes[members[j]].outSlots[0];
            bool outside = false;
            for (int c : slotConsumers[os]) {
                bool inGroup = false;
                for (size_t q = 0; q < members.size(); q++) {
                    if (members[q] == c) { inGroup = true; break; }
                }
                if (!inGroup) { outside = true; break; }
            }
            if (outside) steps[j].matSlot = os;
        }

        // 5) 校验所有参与张量的形状/布局一致
        //    （否则原实现会做广播或 NHWC/NCHW 转换，融合结果就不等价）
        auto sameAsBase = [&](int s) -> bool {
            if (s < 0 || s >= static_cast<int>(slots.size())) return false;
            const Tensor& t = slots[s];
            if (t.isInt) return false;
            if (t.f.size() != n) return false;
            if (t.nhwc != bt.nhwc) return false;
            if (t.shape != bt.shape) return false;
            return true;
        };
        if (!sameAsBase(baseSlot)) return false;
        for (const FusedStep& st : steps) {
            if (st.kind == FK_TENSOR && !sameAsBase(st.slot)) return false;
        }

        p.firstNode = members.front();
        p.lastNode = members.back();
        p.baseSlot = baseSlot;
        p.outSlot = mw->nodes[members.back()].outSlots[0];
        p.n = n;
        p.members = members;
        p.steps = steps;

        // 6) 原地写回：基准张量的最后一个消费者就是链首时，直接写回它的缓冲
        static const bool noInplace = (getenv("SI_NO_INPLACE") != nullptr);
        p.inPlace = false;
        if (!noInplace && baseSlot != p.outSlot && baseSlot != mw->outSlot && !mw->isConstSlot[baseSlot] &&
            lastUse[baseSlot] == p.firstNode && slots[baseSlot].f.capacity() >= n) {
            bool conflict = false;
            for (const FusedStep& st : steps) {
                if (st.kind == FK_TENSOR && st.slot == baseSlot) conflict = true;
            }
            if (!conflict) p.inPlace = true;
        }
        return true;
    }

    // 执行融合链。任何校验失败都在写任何数据之前返回 false。
    bool runFusedProg(const FusedProg& p) {
        if (p.steps.size() < 2 || p.baseSlot < 0 || p.outSlot < 0) return false;
        const Tensor& bt = slots[p.baseSlot];
        size_t n = p.n;
        if (bt.isInt || bt.f.size() != n) return false;

        std::vector<const float*> tptrs(p.steps.size(), nullptr);
        for (size_t k = 0; k < p.steps.size(); k++) {
            if (p.steps[k].kind != FK_TENSOR) continue;
            const Tensor& ot = slots[p.steps[k].slot];
            if (ot.isInt || ot.f.size() != n || ot.shape != bt.shape || ot.nhwc != bt.nhwc) return false;
            tptrs[k] = ot.f.data();
            if (!tptrs[k]) return false;
        }
        const float* basePtr = bt.f.data();
        if (!basePtr) return false;

        // 需要落盘的中间结果
        std::vector<float*> matPtrs(p.steps.size(), nullptr);
        for (size_t k = 0; k < p.steps.size(); k++) {
            int ms = p.steps[k].matSlot;
            if (ms < 0) continue;
            Tensor& mt = slots[ms];
            mt.shape = bt.shape;
            mt.nhwc = bt.nhwc;
            mt.isInt = false;
            acquireF(mt, n);
            matPtrs[k] = mt.f.data();
            if (!matPtrs[k]) return false;
        }

        // 输出缓冲（可能原地复用基准槽的缓冲）
        Tensor& out = slots[p.outSlot];
        out.shape = bt.shape;
        out.nhwc = bt.nhwc;
        out.isInt = false;
        float* outPtr = nullptr;
        if (p.inPlace) {
            Tensor& src = slots[p.baseSlot];
            out.f = std::move(src.f);
            out.f.resize(n);
            outPtr = out.f.data();
        } else {
            acquireF(out, n);
            outPtr = out.f.data();
        }
        if (!outPtr) return false;

        // 组内中间结果只更新元信息（不分配缓冲），元素数记录下来供诊断输出
        for (size_t j = 0; j + 1 < p.members.size(); j++) {
            int os = mw->nodes[p.members[j]].outSlots[0];
            Tensor& it = slots[os];
            it.shape = bt.shape;
            it.nhwc = bt.nhwc;
            it.isInt = false;
            if (os >= 0 && os < static_cast<int>(fusedElemCount.size())) fusedElemCount[os] = static_cast<int64_t>(n);
        }

        const FusedStep* steps = p.steps.data();
        int nSteps = static_cast<int>(p.steps.size());
        const float* const* tp = tptrs.data();
        float* const* mp = matPtrs.data();
        size_t tailStart = n - (n % 8);
        int T = pool ? pool->thread_count() : 1;
        int jobs = (n >= 131072 && T > 1) ? std::min<int>(T * 4, static_cast<int>(n / 32768) + 1) : 1;
        if (jobs > 1) {
            pool->run(jobs, [=](int job, int) {
                size_t i0 = n * static_cast<size_t>(job) / jobs;
                size_t i1 = n * static_cast<size_t>(job + 1) / jobs;
                fusedChainAvx2(steps, nSteps, basePtr, outPtr, tp, mp, i0, i1, tailStart);
            });
        } else {
            fusedChainAvx2(steps, nSteps, basePtr, outPtr, tp, mp, 0, n, tailStart);
        }
        return true;
    }

    void runBinaryInt(const NodePlan& np, char op) {
        Tensor& a0 = slots[np.inSlots[0]];
        Tensor& b0 = slots[np.inSlots[1]];
        auto asIntVec = [](const Tensor& t) {
            if (t.isInt) return t.i;
            std::vector<int64_t> v(t.f.size());
            for (size_t i = 0; i < t.f.size(); i++) v[i] = static_cast<int64_t>(std::llround(t.f[i]));
            return v;
        };
        std::vector<int64_t> va = asIntVec(a0), vb = asIntVec(b0);
        const std::vector<int64_t>& pa = a0.shape;
        const std::vector<int64_t>& pb = b0.shape;
        size_t R = std::max(pa.size(), pb.size());
        std::vector<int64_t> po(R, 1), sa(R, 1), sb(R, 1), ostride(R, 1);
        for (size_t i = 0; i < R; i++) {
            int64_t da = i >= R - pa.size() ? pa[i - (R - pa.size())] : 1;
            int64_t db = i >= R - pb.size() ? pb[i - (R - pb.size())] : 1;
            if (da != 1 && db != 1 && da != db) throw std::runtime_error("int广播维度不匹配");
            po[i] = std::max(da, db);
        }
        int64_t acc = 1;
        for (int i = static_cast<int>(R) - 1; i >= 0; i--) {
            int64_t da = i >= static_cast<int>(R) - static_cast<int>(pa.size()) ? pa[i - (static_cast<int>(R) - static_cast<int>(pa.size()))] : 1;
            int64_t db = i >= static_cast<int>(R) - static_cast<int>(pb.size()) ? pb[i - (static_cast<int>(R) - static_cast<int>(pb.size()))] : 1;
            sa[i] = (da == 1 && po[i] > 1) ? 0 : acc;
            ostride[i] = acc;
            acc *= po[i];
        }
        acc = 1;
        for (int i = static_cast<int>(R) - 1; i >= 0; i--) {
            int64_t db = i >= static_cast<int>(R) - static_cast<int>(pb.size()) ? pb[i - (static_cast<int>(R) - static_cast<int>(pb.size()))] : 1;
            sb[i] = (db == 1 && po[i] > 1) ? 0 : acc;
            acc *= po[i];
        }
        Tensor& out = slots[np.outSlots[0]];
        int64_t nOut = numel_of(po);
        out.shape = po; out.nhwc = false; out.isInt = true;
        out.f.clear();
        out.i.resize(static_cast<size_t>(nOut));
        std::vector<int64_t> coord(R, 0);
        int64_t iA = 0, iB = 0;
        for (int64_t lin = 0; lin < nOut; lin++) {
            int64_t x = va[static_cast<size_t>(iA)], y = vb[static_cast<size_t>(iB)];
            int64_t r = 0;
            if (op == '+') r = x + y; else if (op == '-') r = x - y; else if (op == '*') r = x * y;
            else { if (y == 0) throw std::runtime_error("int除零"); r = x / y; }
            out.i[lin] = r;
            for (int i = static_cast<int>(R) - 1; i >= 0; i--) {
                coord[i]++; iA += sa[i]; iB += sb[i];
                if (coord[i] < po[i]) break;
                iA -= sa[i] * po[i]; iB -= sb[i] * po[i];
                coord[i] = 0;
            }
        }
    }

    __attribute__((target("avx2,fma")))
    static __m256 binVec8(__m256 x, __m256 y, char op) {
        if (op == '+') return _mm256_add_ps(x, y);
        if (op == '-') return _mm256_sub_ps(x, y);
        if (op == '*') return _mm256_mul_ps(x, y);
        return _mm256_div_ps(x, y);
    }

    __attribute__((target("avx2,fma")))
    static void binInnerRow(const float* ar, const float* br, float* orow, int D, int sa, int sb, char op) {
        int k = 0;
        if (sa == 1 && sb == 1) {
            for (; k + 8 <= D; k += 8) _mm256_storeu_ps(orow + k, binVec8(_mm256_loadu_ps(ar + k), _mm256_loadu_ps(br + k), op));
            for (; k < D; k++) { float x = ar[k], y = br[k]; orow[k] = op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y; }
        } else if (sa == 1 && sb == 0) {
            __m256 vb = _mm256_set1_ps(br[0]);
            for (; k + 8 <= D; k += 8) _mm256_storeu_ps(orow + k, binVec8(_mm256_loadu_ps(ar + k), vb, op));
            for (; k < D; k++) { float x = ar[k], y = br[0]; orow[k] = op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y; }
        } else if (sa == 0 && sb == 1) {
            __m256 va = _mm256_set1_ps(ar[0]);
            for (; k + 8 <= D; k += 8) _mm256_storeu_ps(orow + k, binVec8(va, _mm256_loadu_ps(br + k), op));
            for (; k < D; k++) { float x = ar[0], y = br[k]; orow[k] = op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y; }
        } else {
            float x = ar[0], y = br[0];
            float v = op == '+' ? x + y : op == '-' ? x - y : op == '*' ? x * y : x / y;
            __m256 vv = _mm256_set1_ps(v);
            for (; k + 8 <= D; k += 8) _mm256_storeu_ps(orow + k, vv);
            for (; k < D; k++) orow[k] = v;
        }
    }

    static std::vector<int64_t> physShapeOf(const Tensor& X) {
        if (X.shape.size() == 4 && X.nhwc) return {X.shape[0], X.shape[2], X.shape[3], X.shape[1]};
        return X.shape;
    }

    void runBinary(const NodePlan& np, char op, int nodeIdx) {
        Tensor& a0 = slots[np.inSlots[0]];
        Tensor& b0 = slots[np.inSlots[1]];
        if (a0.isInt || b0.isInt) { runBinaryInt(np, op); return; }
        int rankA = static_cast<int>(a0.shape.size()), rankB = static_cast<int>(b0.shape.size());
        int R = std::max(rankA, rankB);
        std::vector<int64_t> logOut(R, 1);
        for (int i = 0; i < R; i++) {
            int64_t da = i >= R - rankA ? a0.shape[i - (R - rankA)] : 1;
            int64_t db = i >= R - rankB ? b0.shape[i - (R - rankB)] : 1;
            if (da != 1 && db != 1 && da != db) {
                throw std::runtime_error("Binary 广播维度不兼容: " + std::to_string(da) + " vs " + std::to_string(db));
            }
            logOut[i] = std::max(da, db);
        }

        bool is4 = (logOut.size() == 4);
        bool preferNhwc = is4 && ((rankA == 4 && a0.nhwc) || (rankB == 4 && b0.nhwc));
        std::vector<int64_t> po, pxA, pxB;
        Tensor& out = slots[np.outSlots[0]];
        FloatBuf tmpA, tmpB;

        auto toNhwcVec = [](const Tensor& X, FloatBuf& dst, std::vector<int64_t>& physOut) {
            int rk = static_cast<int>(X.shape.size());
            int64_t ls[4] = {1, 1, 1, 1};
            for (int i = 0; i < rk; i++) ls[4 - rk + i] = X.shape[i];
            int64_t st[4] = {0, 0, 0, 0};
            int64_t cur = 1;
            for (int i = rk - 1; i >= 0; i--) { st[i + (4 - rk)] = cur; cur *= X.shape[i]; }
            physOut = {ls[0], ls[2], ls[3], ls[1]};
            size_t n = static_cast<size_t>(cur);
            dst.resize(n);
            size_t idx = 0;
            for (int64_t n0 = 0; n0 < ls[0]; n0++)
                for (int64_t h0 = 0; h0 < ls[2]; h0++)
                    for (int64_t w0 = 0; w0 < ls[3]; w0++)
                        for (int64_t c0 = 0; c0 < ls[1]; c0++) {
                            size_t off = static_cast<size_t>(n0 * st[0] + c0 * st[1] + h0 * st[2] + w0 * st[3]);
                            dst[idx++] = X.f[off];
                        }
        };

        if (preferNhwc) {
            po = {logOut[0], logOut[2], logOut[3], logOut[1]};
            // 检查每个输入能否直接映射到 NHWC 物理布局
            bool okA = a0.nhwc || (rankA == 4 && a0.shape[2] == 1 && a0.shape[3] == 1) || numel_of(a0.shape) <= 131072;
            bool okB = b0.nhwc || (rankB == 4 && b0.shape[2] == 1 && b0.shape[3] == 1) || numel_of(b0.shape) <= 131072;
            if (!okA || !okB) preferNhwc = false;
        }
        if (preferNhwc) {
            out.shape = logOut;
            out.nhwc = true;
            if (a0.nhwc) pxA = {a0.shape[0], a0.shape[2], a0.shape[3], a0.shape[1]};
            else if (rankA == 4 && a0.shape[2] == 1 && a0.shape[3] == 1) pxA = {a0.shape[0], 1, 1, a0.shape[1]};
            else toNhwcVec(a0, tmpA, pxA);
            if (b0.nhwc) pxB = {b0.shape[0], b0.shape[2], b0.shape[3], b0.shape[1]};
            else if (rankB == 4 && b0.shape[2] == 1 && b0.shape[3] == 1) pxB = {b0.shape[0], 1, 1, b0.shape[1]};
            else toNhwcVec(b0, tmpB, pxB);
        } else {
            if (rankA == 4) ensure_nchw(a0);
            if (rankB == 4) ensure_nchw(b0);
            out.shape = logOut;
            out.nhwc = false;
            po = logOut;
            pxA = a0.shape;
            pxB = b0.shape;
        }

        size_t nOut = static_cast<size_t>(numel_of(po));
        out.shape = preferNhwc ? std::vector<int64_t>{po[0], po[3], po[1], po[2]} : po;
        out.nhwc = preferNhwc;
        // 原地输出：数据输入的最后一个消费者就是本节点时，复用它的缓冲。
        // 只在"下标空间与布局完全一致"的路径上成立：
        //   * 标量广播路径：O[i] 只依赖 A[i]；
        //   * 同形状逐元素路径：O[i] 只依赖 A[i] 与 B[i]；
        // 通用广播路径会把 A 的元素重排后写出，原地会破坏后续读取，故排除。
        int ipSlot = -1;
        if (numel_of(pxB) == 1 && pxA == po && tmpA.empty()) ipSlot = np.inSlots[0];
        else if (numel_of(pxA) == 1 && pxB == po && tmpB.empty()) ipSlot = np.inSlots[1];
        else if (pxA == po && pxB == po && tmpA.empty() && tmpB.empty()) ipSlot = np.inSlots[0];
        // 源指针必须在原地搬移之前取好：原地会把输入槽的缓冲 move 走，
        // 之后再取 a0.f.data()/b0.f.data() 会拿到空指针（访问违例）。
        // 搬移只转移所有权，原指针指向的内存仍然有效，只是改由 out.f 持有。
        const float* A = tmpA.empty() ? a0.f.data() : tmpA.data();
        const float* B = tmpB.empty() ? b0.f.data() : tmpB.data();

        if (ipSlot >= 0 && canInPlace(ipSlot, nodeIdx, nOut)) {
            Tensor& src = slots[ipSlot];
            out.f = std::move(src.f);
            out.f.resize(nOut);
            out.isInt = false;
        } else {
            acquireF(out, nOut);
        }
        float* O = out.f.data();

        if (pxA == po && pxB == po) {
            int T = pool ? pool->thread_count() : 1;
            int jobs = (nOut >= 2097152 && T > 1) ? std::min<int>(T * 4, static_cast<int>(nOut / 32768) + 1) : 1;
            auto body = [&, jobs](int job, int) {
                size_t i0 = (nOut * job) / jobs, i1 = (nOut * (job + 1)) / jobs;
                binInnerRow(A + i0, B + i0, O + i0, static_cast<int>(i1 - i0), 1, 1, op);
            };
            if (jobs > 1) pool->run(jobs, body); else body(0, 0);
            return;
        }
        // 标量广播：一个输入 numel==1，另一个是整块张量。
        // AVX2 内核 + 线程池分块并行；逐元素运算与单线程实现逐位一致。
        if (numel_of(pxB) == 1) {
            float bv = B[0];
            int T = pool ? pool->thread_count() : 1;
            size_t nv = static_cast<size_t>(numel_of(pxA));
            if (T > 1 && nv == nOut && nOut >= kScalarBroadcastMinElems) {
                int jobs = scalarBroadcastJobs(nOut, T);
                pool->run(jobs, [&, jobs, bv](int job, int) {
                    size_t i0 = (nOut * job) / jobs, i1 = (nOut * (job + 1)) / jobs;
                    vec_scalar_rhs(A + i0, bv, O + i0, i1 - i0, op);
                });
            } else {
                vec_scalar_rhs(A, bv, O, nOut, op);
            }
            return;
        }
        if (numel_of(pxA) == 1) {
            float av = A[0];
            int T = pool ? pool->thread_count() : 1;
            size_t nv = static_cast<size_t>(numel_of(pxB));
            bool lhsScalar = (op == '-' || op == '/');
            if (T > 1 && nv == nOut && nOut >= kScalarBroadcastMinElems) {
                int jobs = scalarBroadcastJobs(nOut, T);
                pool->run(jobs, [&, jobs, av, lhsScalar](int job, int) {
                    size_t i0 = (nOut * job) / jobs, i1 = (nOut * (job + 1)) / jobs;
                    if (lhsScalar) vec_scalar_lhs(B + i0, av, O + i0, i1 - i0, op);
                    else vec_scalar_rhs(B + i0, av, O + i0, i1 - i0, op);
                });
            } else if (lhsScalar) {
                for (size_t i = 0; i < nOut; i++) O[i] = op == '-' ? av - B[i] : av / B[i];
            } else {
                vec_scalar_rhs(B, av, O, nOut, op);
            }
            return;
        }

        // 通用广播：预计算外层行偏移，内层连续维 AVX2，多线程并行
        int64_t strideA[8] = {0}, strideB[8] = {0};
        int64_t curA = 1, curB = 1;
        for (int i = static_cast<int>(po.size()) - 1; i >= 0; i--) {
            int rA = i - (static_cast<int>(po.size()) - static_cast<int>(pxA.size()));
            int rB = i - (static_cast<int>(po.size()) - static_cast<int>(pxB.size()));
            int64_t da = rA >= 0 ? pxA[rA] : 1;
            int64_t db = rB >= 0 ? pxB[rB] : 1;
            strideA[i] = (da == 1 && po[i] > 1) ? 0 : curA;
            strideB[i] = (db == 1 && po[i] > 1) ? 0 : curB;
            curA *= da;
            curB *= db;
        }
        int D = static_cast<int>(po[po.size() - 1]);
        size_t outer = nOut / D;
        static thread_local std::vector<int64_t> tlsOffA, tlsOffB;
        tlsOffA.resize(outer); tlsOffB.resize(outer);
        int64_t coord[8] = {0}, cA = 0, cB = 0;
        for (size_t r = 0; r < outer; r++) {
            tlsOffA[r] = cA; tlsOffB[r] = cB;
            for (int i = static_cast<int>(po.size()) - 2; i >= 0; i--) {
                coord[i]++;
                cA += strideA[i]; cB += strideB[i];
                if (coord[i] < po[i]) break;
                cA -= strideA[i] * po[i]; cB -= strideB[i] * po[i];
                coord[i] = 0;
            }
        }
        int sa = static_cast<int>(strideA[po.size() - 1]);
        int sb = static_cast<int>(strideB[po.size() - 1]);
        int T = pool ? pool->thread_count() : 1;
        if (nOut >= 2097152 && T > 1 && outer >= 4) {
            int jobs = std::min<int>(T * 4, static_cast<int>(outer));
            const int64_t* oA = tlsOffA.data();
            const int64_t* oB = tlsOffB.data();
            pool->run(jobs, [&, jobs, oA, oB](int job, int) {
                size_t r0 = (outer * job) / jobs, r1 = (outer * (job + 1)) / jobs;
                for (size_t r = r0; r < r1; r++) {
                    binInnerRow(A + oA[r], B + oB[r], O + r * D, D, sa, sb, op);
                }
            });
        } else {
            for (size_t r = 0; r < outer; r++) binInnerRow(A + tlsOffA[r], B + tlsOffB[r], O + r * D, D, sa, sb, op);
        }
    }

    void runConv(const NodePlan& np, int nodeIdx) {
        const SeGatePlan* sep = (nodeIdx >= 0 && nodeIdx < static_cast<int>(seGatePlan.size()) &&
                                 seGatePlan[nodeIdx].enabled && quantMode == 0)
                                    ? &seGatePlan[nodeIdx] : nullptr;
        // 命中 SE 门控直通时直接读上游 T 张量（门控在量化前乘入），不读未物化的 Mul 输出槽
        Tensor& in = slots[sep ? sep->tSlot : np.inSlots[0]];
        to_nhwc_inplace(in);
        int N = static_cast<int>(in.shape[0]);
        int C = static_cast<int>(in.shape[1]);
        int H = static_cast<int>(in.shape[2]);
        int W = static_cast<int>(in.shape[3]);
        int OH = (H + np.p0 + np.p2 - np.kh) / np.sh + 1;
        int OW = (W + np.p1 + np.p3 - np.kw) / np.sw + 1;
        // 命中 epilogue 时直接写回链末输出槽，Conv 原始输出与链中间槽不落内存
        const ConvEpiloguePlan* cep = (nodeIdx >= 0 && nodeIdx < static_cast<int>(convEpilogue.size()) &&
                                       convEpilogue[nodeIdx].ep.enabled)
                                          ? &convEpilogue[nodeIdx] : nullptr;
        const ConvEpilogueParams* ep = cep ? &cep->ep : nullptr;
        Tensor& out = slots[ep ? cep->outSlot : np.outSlots[0]];
        out.shape = {N, np.Mout, OH, OW};
        out.nhwc = true;
        out.isInt = false;
        acquireF(out, static_cast<size_t>(N) * np.Mout * OH * OW);
        const float* inP = in.f.data();
        float* outP = out.f.data();
        ThreadPool* tp = pool.get();
        int T = tp->thread_count();

        if (np.isGemmConv) {
            if (quantMode == 0) {
                if (sep) {
                    // 现场计算 SE 门控向量（小缓冲，N*C 量级）：各步直接复用原 GAP / INT8 Conv / Relu / HardSigmoid 算子
                    const int cGate = sep->c;
                    const int m1 = mw->nodes[sep->fc1Node].Mout;
                    const int m2 = mw->nodes[sep->fc2Node].Mout;
                    const size_t nGap = static_cast<size_t>(N) * cGate;
                    const size_t nC1 = static_cast<size_t>(N) * m1;
                    const size_t nGate = static_cast<size_t>(N) * m2;
                    seScratch.resize(nGap + nC1 + nGate + nGate);
                    float* pGap = seScratch.data();
                    float* pC1 = pGap + nGap;
                    float* pC2 = pC1 + nC1;
                    float* pGate = pC2 + nGate;
                    gap_nhwc_dispatch(inP, pGap, N, H * W, cGate, pool.get());
                    const NodePlan& fc1 = mw->nodes[sep->fc1Node];
                    const NodePlan& fc2 = mw->nodes[sep->fc2Node];
                    gemm_i8_vnni(pGap, N, fc1.pwI8.K, fc1.pwI8, pC1, tp, nullptr);
                    reluRowAvx2(pC1, pC1, 0, nC1);
                    gemm_i8_vnni(pC1, N, fc2.pwI8.K, fc2.pwI8, pC2, tp, nullptr);
                    hardSigmoidRowFma(pC2, pGate, nGate, sep->alpha, sep->beta);
                    // 门控在激活量化读入端乘入，与「先写 Y=T*gate 再量化 Y」逐位一致
                    gemm_i8_vnni(inP, N * H * W, C, np.pwI8, outP, tp, ep, pGate, H * W);
                } else {
                    gemm_i8_vnni(inP, N * H * W, C, np.pwI8, outP, tp, ep);
                }
            } else {
                gemm_f32_avx2(inP, N * H * W, C, np.pwF32, outP, tp, ep);
            }
        } else if (np.isDw) {
            int totalRows = N * OH;
            int jobs = std::min(totalRows, std::max(1, T * 4));
            static const bool noDwReg = (getenv("SI_NO_DW_REG") != nullptr);
            pool->run(jobs, [&, jobs, ep](int job, int) {
                int r0 = static_cast<int>((static_cast<long long>(totalRows) * job) / jobs);
                int r1 = static_cast<int>((static_cast<long long>(totalRows) * (job + 1)) / jobs);
                for (int r = r0; r < r1; r++) {
                    int n = r / OH, oy = r % OH;
                    const float* inN = inP + static_cast<size_t>(n) * H * W * C;
                    float* outN = outP + static_cast<size_t>(r) * OW * C;
                    for (int ox = 0; ox < OW; ox++) {
                        float* outRow = outN + static_cast<size_t>(ox) * C;
                        if (noDwReg) {
                            dw_conv_nhwc_pixel(inN, outRow, np.dwW.data(), np.bias.data(),
                                               C, H, W, np.kh, np.kw, np.sh, np.sw, np.p0, np.p1, oy, ox, OH, OW);
                        } else {
                            dw_conv_nhwc_pixel_reg(inN, outRow, np.dwW.data(), np.bias.data(),
                                                   C, H, W, np.kh, np.kw, np.sh, np.sw, np.p0, np.p1, oy, ox, OH, OW);
                        }
                        if (ep) applyEpilogueRowAvx2(outRow, C, *ep); // C 个值刚写在 L1 内，原地覆写无额外访存往返
                    }
                }
            });
        } else {
            // im2col: 每行 token=(n,oy,ox)，按 (ky,kx,c) 顺序展开 Kcol
            int tokens = N * OH * OW;
            int Kcol = C * np.kh * np.kw;
            im2colBuf.resize(static_cast<size_t>(tokens) * Kcol);
            float* col = im2colBuf.data();
            int jobs = std::min(tokens, std::max(1, T * 4));
            pool->run(jobs, [&, jobs](int job, int) {
                int t0 = static_cast<int>((static_cast<long long>(tokens) * job) / jobs);
                int t1 = static_cast<int>((static_cast<long long>(tokens) * (job + 1)) / jobs);
                for (int t = t0; t < t1; t++) {
                    int n = t / (OH * OW);
                    int rem = t % (OH * OW);
                    int oy = rem / OW, ox = rem % OW;
                    float* dst = col + static_cast<size_t>(t) * Kcol;
                    for (int ky = 0; ky < np.kh; ky++) {
                        int iy = oy * np.sh + ky - np.p0;
                        for (int kx = 0; kx < np.kw; kx++) {
                            int ix = ox * np.sw + kx - np.p1;
                            float* seg = dst + (ky * np.kw + kx) * C;
                            if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                                std::memset(seg, 0, sizeof(float) * C);
                            } else {
                                std::memcpy(seg, inP + ((static_cast<size_t>(n) * H + iy) * W + ix) * C, sizeof(float) * C);
                            }
                        }
                    }
                }
            });
            if (quantMode == 0) gemm_i8_vnni(im2colBuf.data(), tokens, Kcol, np.pwI8, outP, tp, ep);
            else gemm_f32_avx2(im2colBuf.data(), tokens, Kcol, np.pwF32, outP, tp, ep);
        }

        if (ep) {
            // 链内 8 个节点后续 executeNode 会直接提前 return；标记 covered 防止重复执行。
            for (int m = nodeIdx + 1; m <= nodeIdx + 8; m++) fusedCovered[m] = 1;
            // 未落盘的槽只同步元信息并保证缓冲 size 为 0（releaseIfLast / SI_CHECK_NAN 均安全）。
            auto tagSkipped = [&](int s) {
                if (s < 0 || s >= mw->numSlots) return;
                Tensor& t = slots[s];
                t.shape = out.shape;
                t.nhwc = true;
                t.isInt = false;
                t.f.clear();
                if (s < static_cast<int>(fusedElemCount.size())) fusedElemCount[s] = static_cast<int64_t>(out.f.size());
            };
            tagSkipped(np.outSlots[0]);
            for (int k = 1; k <= 7; k++) tagSkipped(mw->nodes[nodeIdx + k].outSlots[0]);
        }
        if (sep) {
            Tensor& t = slots[sep->mulOutSlot];
            t.shape = in.shape; t.nhwc = true; t.isInt = false; t.f.clear();
            if (sep->mulOutSlot >= 0 && sep->mulOutSlot < static_cast<int>(fusedElemCount.size())) {
                fusedElemCount[sep->mulOutSlot] = static_cast<int64_t>(out.f.size());
            }
        }
    }

    void runBatchedMatMul(Tensor& a, Tensor& b, Tensor& out) {
        ensure_nchw(a);
        ensure_nchw(b);
        int ra = static_cast<int>(a.shape.size()), rb = static_cast<int>(b.shape.size());
        int rank = std::max(ra, rb);
        int mDim = static_cast<int>(a.shape[ra - 2]);
        int kDim = static_cast<int>(a.shape[ra - 1]);
        int nDim = static_cast<int>(b.shape[rb - 1]);
        if (static_cast<int>(b.shape[rb - 2]) != kDim) {
            throw std::runtime_error("MatMul K 维不匹配: " + std::to_string(kDim) + " vs " + std::to_string(b.shape[rb - 2]));
        }
        int br = rank - 2;
        int ba = ra - 2, bb = rb - 2;
        std::vector<int64_t> outShape(br, 1), sA(br, 0), sB(br, 0);
        // 元素级完整行主序步长
        std::vector<int64_t> fa(ra, 1), fb(rb, 1);
        for (int i = ra - 2; i >= 0; i--) fa[i] = fa[i + 1] * a.shape[i + 1];
        for (int i = rb - 2; i >= 0; i--) fb[i] = fb[i + 1] * b.shape[i + 1];
        for (int j = 0; j < br; j++) {
            int ia = j - (br - ba);
            int ib = j - (br - bb);
            int64_t da = ia >= 0 ? a.shape[ia] : 1;
            int64_t db = ib >= 0 ? b.shape[ib] : 1;
            if (da != 1 && db != 1 && da != db) throw std::runtime_error("MatMul batch 广播不匹配");
            outShape[j] = std::max(da, db);
            sA[j] = (ia < 0 || da == 1) ? 0 : fa[ia];
            sB[j] = (ib < 0 || db == 1) ? 0 : fb[ib];
        }
        outShape.push_back(mDim);
        outShape.push_back(nDim);
        out.shape = outShape;
        out.nhwc = false;
        size_t batchCount = static_cast<size_t>(numel_of(outShape)) / (mDim * nDim);
        acquireF(out, batchCount * mDim * nDim);
        std::vector<int64_t> idxListA(batchCount), idxListB(batchCount);
        int64_t offA = 0, offB = 0;
        std::vector<int64_t> coord(br, 0);
        for (size_t bi = 0; bi < batchCount; bi++) {
            idxListA[bi] = offA; idxListB[bi] = offB;
            for (int i = br - 1; i >= 0; i--) {
                coord[i]++;
                offA += sA[i]; offB += sB[i];
                if (coord[i] < outShape[i]) break;
                offA -= sA[i] * outShape[i]; offB -= sB[i] * outShape[i];
                coord[i] = 0;
            }
        }
        int jobs = std::min(static_cast<int>(batchCount), std::max(1, pool->thread_count() * 2));
        if (jobs <= 1) {
            for (size_t bi = 0; bi < batchCount; bi++) {
                mm_small_2d(a.f.data() + idxListA[bi], b.f.data() + idxListB[bi],
                            out.f.data() + bi * mDim * nDim, mDim, kDim, nDim);
            }
        } else {
            pool->run(jobs, [&, jobs](int job, int) {
                size_t b0 = batchCount * job / jobs, b1 = batchCount * (job + 1) / jobs;
                for (size_t bi = b0; bi < b1; bi++) {
                    mm_small_2d(a.f.data() + idxListA[bi], b.f.data() + idxListB[bi],
                                out.f.data() + bi * mDim * nDim, mDim, kDim, nDim);
                }
            });
        }
        
    }

    __attribute__((target("avx2,fma")))
    static void clipRowAvx2(const float* cp, float* op, size_t i, size_t end, float lo, float hi) {
        __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
        for (; i + 8 <= end; i += 8) {
            __m256 v = _mm256_max_ps(vlo, _mm256_min_ps(vhi, _mm256_loadu_ps(cp + i)));
            _mm256_storeu_ps(op + i, v);
        }
        for (; i < end; i++) op[i] = std::min(hi, std::max(lo, cp[i]));
    }
    __attribute__((target("avx2,fma")))
    static void reluRowAvx2(const float* ip, float* outp, size_t i, size_t end) {
        __m256 z = _mm256_setzero_ps();
        for (; i + 8 <= end; i += 8) _mm256_storeu_ps(outp + i, _mm256_max_ps(z, _mm256_loadu_ps(ip + i)));
        for (; i < end; i++) outp[i] = ip[i] > 0.f ? ip[i] : 0.f;
    }

    __attribute__((target("avx2,fma")))
    void executeNode(int nodeIdx, bool isFinalShortcut) {
        // 已由上游 Conv epilogue 或元素级融合链执行过的节点必须立即返回，绝不重复执行
        if (fusedCovered[nodeIdx]) return;
        NodePlan& np = mw->nodes[nodeIdx];
        const std::string& op = np.raw.op;

        if (op == "Conv") { runConv(np, nodeIdx); return; }

        if (op == "BatchNormalization") {
            Tensor& in = slots[np.inSlots[0]];
            Tensor& out = slots[np.outSlots[0]];
            out.shape = in.shape; out.nhwc = in.nhwc;
            int C = static_cast<int>(in.shape[1]);
            size_t total = in.f.size();
            acquireF(out, total);
            if (in.nhwc) {
                vec_copy_scale_add(in.f.data(), out.f.data(), np.bnMul.data(), np.bnAdd.data(), C, total / C);
            } else {
                int N = static_cast<int>(in.shape[0]);
                int64_t S = total / (N * C);
                for (int n = 0; n < N; n++) {
                    for (int c = 0; c < C; c++) {
                        const float* ip = in.f.data() + (static_cast<size_t>(n) * C + c) * S;
                        float* op = out.f.data() + (static_cast<size_t>(n) * C + c) * S;
                        float m = np.bnMul[c], a = np.bnAdd[c];
                        for (int64_t s = 0; s < S; s++) op[s] = ip[s] * m + a;
                    }
                }
            }
            return;
        }

        if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
            char c = op == "Add" ? '+' : op == "Sub" ? '-' : op == "Mul" ? '*' : '/';
            // 已由前一条融合链执行过：绝不能重复执行（输入缓冲可能已被原地搬走/回收）
            if (fusedCovered[nodeIdx]) return;
            // 优先走融合链：连续的元素级节点合并为一次全张量遍历
            {
                FusedProg fp;
                if (buildFusedProg(nodeIdx, fp) && runFusedProg(fp)) {
                    for (int m : fp.members) if (m != nodeIdx) fusedCovered[m] = 1;
                    return;
                }
            }
            runBinary(np, c, nodeIdx);
            return;
        }

        if (op == "Clip") {
            if (fusedCovered[nodeIdx]) return; // 已由融合链执行过
            // 优先走融合链
            {
                FusedProg fp;
                if (buildFusedProg(nodeIdx, fp) && runFusedProg(fp)) {
                    for (int m : fp.members) if (m != nodeIdx) fusedCovered[m] = 1;
                    return;
                }
            }
            Tensor& in = slots[np.inSlots[0]];
            float lo = -1e30f, hi = 1e30f;
            if (np.inSlots.size() > 1 && np.inSlots[1] >= 0) {
                Tensor& t = slots[np.inSlots[1]];
                lo = t.isInt ? static_cast<float>(t.i[0]) : t.f[0];
            } else if (np.raw.attrF.count("min")) lo = np.raw.getF("min", lo);
            if (np.inSlots.size() > 2 && np.inSlots[2] >= 0) {
                Tensor& t = slots[np.inSlots[2]];
                hi = t.isInt ? static_cast<float>(t.i[0]) : t.f[0];
            } else if (np.raw.attrF.count("max")) hi = np.raw.getF("max", hi);
            Tensor& out = slots[np.outSlots[0]];
            out.shape = in.shape; out.nhwc = in.nhwc;
            size_t n = in.f.size();
            // 原地输出：Clip 是逐元素的，输入的最后一个消费者就是本节点时可复用其缓冲
            bool clipIp = canInPlace(np.inSlots[0], nodeIdx, n);
            if (clipIp) {
                out.f = std::move(in.f);
                out.f.resize(n);
                out.isInt = false;
            } else {
                acquireF(out, n);
            }
            const float* cp = clipIp ? out.f.data() : in.f.data();
            float* op = out.f.data();
            int T = pool ? pool->thread_count() : 1;
            int jobs = (n >= 131072 && T > 1) ? std::min<int>(T * 4, static_cast<int>(n / 32768) + 1) : 1;
            auto body = [&, jobs, cp, op, n, lo, hi](int job, int) {
                clipRowAvx2(cp, op, (n * job) / jobs, (n * (job + 1)) / jobs, lo, hi);
            };
            if (jobs > 1) pool->run(jobs, body); else body(0, 0);
            return;
        }

        if (op == "Pow") {
            Tensor& in = slots[np.inSlots[0]];
            Tensor& e = slots[np.inSlots[1]];
            float p = e.isInt ? static_cast<float>(e.i[0]) : e.f[0];
            Tensor& out = slots[np.outSlots[0]];
            out.shape = in.shape; out.nhwc = in.nhwc;
            size_t n = in.f.size();
            acquireF(out, n);
            if (p == 2.0f) {
                for (size_t i = 0; i < n; i++) out.f[i] = in.f[i] * in.f[i];
            } else {
                for (size_t i = 0; i < n; i++) out.f[i] = std::pow(in.f[i], p);
            }
            return;
        }

        if (op == "Relu" || op == "Sqrt" || op == "Sigmoid" || op == "HardSigmoid") {
            Tensor& in = slots[np.inSlots[0]];
            Tensor& out = slots[np.outSlots[0]];
            out.shape = in.shape; out.nhwc = in.nhwc;
            size_t n = in.f.size();
            acquireF(out, n);
            const float* ip = in.f.data();
            float* outp = out.f.data();
            if (op == "Relu") {
                int T = pool ? pool->thread_count() : 1;
                int jobs = (n >= 131072 && T > 1) ? std::min<int>(T * 4, static_cast<int>(n / 32768) + 1) : 1;
                auto body = [&, jobs, ip, outp, n](int job, int) {
                    reluRowAvx2(ip, outp, (n * job) / jobs, (n * (job + 1)) / jobs);
                };
                if (jobs > 1) pool->run(jobs, body); else body(0, 0);
            } else if (op == "Sqrt") {
                for (size_t i = 0; i < n; i++) outp[i] = std::sqrt(in.f[i]);
            } else if (op == "Sigmoid") {
                sigmoid_vec(ip, outp, n);
            } else {
                float alpha = np.raw.getF("alpha", 0.2f), beta = np.raw.getF("beta", 0.5f);
                for (size_t i = 0; i < n; i++) outp[i] = std::min(1.f, std::max(0.f, alpha * in.f[i] + beta));
            }
            return;
        }

        if (op == "GlobalAveragePool") {
            Tensor& in = slots[np.inSlots[0]];
            int N = static_cast<int>(in.shape[0]), C = static_cast<int>(in.shape[1]);
            int H = static_cast<int>(in.shape[2]), W = static_cast<int>(in.shape[3]);
            Tensor& out = slots[np.outSlots[0]];
            out.shape = {N, C, 1, 1};
            acquireF(out, static_cast<size_t>(N) * C);
            if (in.nhwc) {
                out.nhwc = true;
                gap_nhwc_dispatch(in.f.data(), out.f.data(), N, H * W, C, pool.get());
            } else {
                out.nhwc = false;
                for (int n = 0; n < N; n++) {
                    for (int c = 0; c < C; c++) {
                        const float* p = in.f.data() + (static_cast<size_t>(n) * C + c) * H * W;
                        float s = 0.f;
                        for (int i = 0; i < H * W; i++) s += p[i];
                        out.f[static_cast<size_t>(n) * C + c] = s / (H * W);
                    }
                }
            }
            return;
        }

        if (op == "AveragePool") {
            Tensor& in = slots[np.inSlots[0]];
            if (!in.nhwc) to_nhwc_inplace(in);
            int N = static_cast<int>(in.shape[0]), C = static_cast<int>(in.shape[1]);
            int H = static_cast<int>(in.shape[2]), W = static_cast<int>(in.shape[3]);
            auto ks = np.raw.attrIs.count("kernel_shape") ? np.raw.attrIs.at("kernel_shape") : std::vector<int64_t>{1, 1};
            auto st = np.raw.attrIs.count("strides") ? np.raw.attrIs.at("strides") : std::vector<int64_t>{1, 1};
            auto pd = np.raw.attrIs.count("pads") ? np.raw.attrIs.at("pads") : std::vector<int64_t>{0, 0, 0, 0};
            int kh = ks[0], kw = ks[1], sh = st[0], sw = st[1];
            int p0 = pd.size() == 4 ? pd[0] : 0, p1 = pd.size() == 4 ? pd[1] : 0;
            int p2 = pd.size() == 4 ? pd[2] : 0, p3 = pd.size() == 4 ? pd[3] : 0;
            int OH = (H + p0 + p2 - kh) / sh + 1, OW = (W + p1 + p3 - kw) / sw + 1;
            Tensor& out = slots[np.outSlots[0]];
            out.shape = {N, C, OH, OW}; out.nhwc = true;
            acquireF(out, static_cast<size_t>(N) * OH * OW * C);
            for (int n = 0; n < N; n++) {
                for (int oy = 0; oy < OH; oy++) {
                    for (int ox = 0; ox < OW; ox++) {
                        float* op = out.f.data() + ((static_cast<size_t>(n) * OH + oy) * OW + ox) * C;
                        std::fill(op, op + C, 0.f);
                        int cnt = 0;
                        for (int ky = 0; ky < kh; ky++) {
                            int iy = oy * sh + ky - p0;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < kw; kx++) {
                                int ix = ox * sw + kx - p1;
                                if (ix < 0 || ix >= W) continue;
                                const float* ip = in.f.data() + ((static_cast<size_t>(n) * H + iy) * W + ix) * C;
                                for (int c = 0; c < C; c++) op[c] += ip[c];
                                cnt++;
                            }
                        }
                        for (int c = 0; c < C; c++) op[c] /= cnt;
                    }
                }
            }
            return;
        }

        if (op == "Shape") {
            Tensor& in = slots[np.inSlots[0]];
            Tensor& out = slots[np.outSlots[0]];
            out.shape = {static_cast<int64_t>(in.shape.size())};
            out.nhwc = false;
            out.isInt = true;
            out.i = in.shape;
            return;
        }

        if (op == "Cast") {
            Tensor& in = slots[np.inSlots[0]];
            Tensor& out = slots[np.outSlots[0]];
            int64_t to = np.raw.getI("to", 7);
            out.shape = in.shape; out.nhwc = false;
            if (to == 1 || to == 10 || to == 11) {
                // FLOAT / FLOAT16 / DOUBLE -> float32 表示
                acquireF(out, in.f.empty() ? in.i.size() : in.f.size());
                if (in.isInt) {
                    for (size_t i = 0; i < in.i.size(); i++) out.f[i] = static_cast<float>(in.i[i]);
                } else if (out.f.data() != in.f.data()) {
                    std::memcpy(out.f.data(), in.f.data(), out.f.size() * sizeof(float));
                }
            } else {
                out.isInt = true; out.f.clear();
                size_t n = in.isInt ? in.i.size() : in.f.size();
                out.i.resize(n);
                if (in.isInt) out.i = in.i;
                else for (size_t i = 0; i < n; i++) out.i[i] = static_cast<int64_t>(std::llround(in.f[i]));
            }
            return;
        }

        if (op == "Slice") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            Tensor& out = slots[np.outSlots[0]];
            const auto& starts = slots[np.inSlots[1]].i;
            const auto& ends = slots[np.inSlots[2]].i;
            std::vector<int64_t> axes;
            if (np.inSlots.size() > 3 && np.inSlots[3] >= 0) axes = slots[np.inSlots[3]].i;
            else for (size_t i = 0; i < starts.size(); i++) axes.push_back(static_cast<int64_t>(i));
            std::vector<int64_t> st(in.shape.size()), en(in.shape.size());
            for (size_t i = 0; i < in.shape.size(); i++) { st[i] = 0; en[i] = in.shape[i]; }
            for (size_t i = 0; i < starts.size(); i++) {
                int a = norm_axis(static_cast<int>(axes[i]), static_cast<int>(in.shape.size()));
                int64_t s0 = starts[i], e0 = ends[i], D = in.shape[a];
                if (s0 < 0) s0 += D;
                if (e0 < 0) e0 += D;
                if (s0 < 0) s0 = 0; if (s0 > D) s0 = D;
                if (e0 < s0) e0 = s0; if (e0 > D) e0 = D;
                st[a] = s0; en[a] = e0;
            }
            out.shape.resize(in.shape.size());
            for (size_t i = 0; i < in.shape.size(); i++) out.shape[i] = en[i] - st[i];
            out.nhwc = false;
            if (in.isInt) {
                out.isInt = true;
                size_t n = static_cast<size_t>(numel_of(out.shape));
                out.i.resize(n);
                size_t rank = in.shape.size();
                std::vector<int64_t> cIn(rank), sIn(rank);
                for (size_t i = 0; i < rank; i++) cIn[i] = st[i];
                int64_t acc = 1;
                for (int i = (int)rank - 1; i >= 0; i--) { sIn[i] = acc; acc *= in.shape[i]; }
                for (size_t lin = 0; lin < n; lin++) {
                    int64_t off = 0;
                    for (size_t i = 0; i < rank; i++) off += cIn[i] * sIn[i];
                    out.i[lin] = in.i[off];
                    for (int i = (int)rank - 1; i >= 0; i--) {
                        cIn[i]++;
                        if (cIn[i] < en[i]) break;
                        cIn[i] = st[i];
                    }
                }
            } else {
                acquireF(out, static_cast<size_t>(numel_of(out.shape)));
                size_t rank = in.shape.size();
                std::vector<int64_t> cIn(rank), sIn(rank);
                for (size_t i = 0; i < rank; i++) { cIn[i] = st[i]; }
                int64_t acc = 1;
                for (int i = (int)rank - 1; i >= 0; i--) { sIn[i] = acc; acc *= in.shape[i]; }
                for (size_t lin = 0; lin < out.f.size(); lin++) {
                    int64_t off = 0;
                    for (size_t i = 0; i < rank; i++) off += cIn[i] * sIn[i];
                    out.f[lin] = in.f[off];
                    for (int i = (int)rank - 1; i >= 0; i--) {
                        cIn[i]++;
                        if (cIn[i] < en[i]) break;
                        cIn[i] = st[i];
                    }
                }
            }
            return;
        }

        if (op == "Concat") {
            int axis = static_cast<int>(np.raw.getI("axis", 0));
            bool allInt = true;
            for (int s : np.inSlots) if (!slots[s].isInt) allInt = false;
            Tensor& out = slots[np.outSlots[0]];
            out.nhwc = false;
            if (allInt) {
                out.isInt = true;
                out.i.clear();
                for (int s : np.inSlots) for (int64_t v : slots[s].i) out.i.push_back(v);
                out.shape = {static_cast<int64_t>(out.i.size())};
                return;
            }
            // 检查是否所有 4D NHWC 且 axis=1（通道维）
            bool allNhwc4 = true;
            for (int s : np.inSlots) if (slots[s].shape.size() != 4 || !slots[s].nhwc) allNhwc4 = false;
            if (allNhwc4 && axis == 1) {
                int N = static_cast<int>(slots[np.inSlots[0]].shape[0]);
                int H = static_cast<int>(slots[np.inSlots[0]].shape[2]);
                int W = static_cast<int>(slots[np.inSlots[0]].shape[3]);
                int totalC = 0;
                for (int s : np.inSlots) totalC += static_cast<int>(slots[s].shape[1]);
                out.shape = {N, totalC, H, W};
                out.nhwc = true;
                acquireF(out, static_cast<size_t>(N) * H * W * totalC);
                for (int64_t pix = 0; pix < static_cast<int64_t>(N) * H * W; pix++) {
                    float* dst = out.f.data() + pix * totalC;
                    int off = 0;
                    for (int s : np.inSlots) {
                        int c = static_cast<int>(slots[s].shape[1]);
                        std::memcpy(dst + off, slots[s].f.data() + pix * c, sizeof(float) * c);
                        off += c;
                    }
                }
                return;
            }
            for (int s : np.inSlots) ensure_nchw(slots[s]);
            Tensor& first = slots[np.inSlots[0]];
            int rank = static_cast<int>(first.shape.size());
            axis = norm_axis(axis, rank);
            out.shape = first.shape;
            for (size_t i = 1; i < np.inSlots.size(); i++) out.shape[axis] += slots[np.inSlots[i]].shape[axis];
            acquireF(out, static_cast<size_t>(numel_of(out.shape)));
            int64_t inner = 1, outer = 1;
            for (int i = axis + 1; i < rank; i++) inner *= out.shape[i];
            for (int i = 0; i < axis; i++) outer *= out.shape[i];
            int64_t outC = out.shape[axis];
            for (int64_t o = 0; o < outer; o++) {
                int64_t off = 0;
                for (int s : np.inSlots) {
                    int64_t c = slots[s].shape[axis];
                    std::memcpy(out.f.data() + (o * outC + off) * inner,
                                slots[s].f.data() + o * c * inner, sizeof(float) * c * inner);
                    off += c;
                }
            }
            return;
        }

        if (op == "Reshape") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            const auto& tShape = slots[np.inSlots[1]].i;
            std::vector<int64_t> ns(tShape.begin(), tShape.end());
            int neg = -1;
            int64_t prod = 1;
            for (size_t i = 0; i < ns.size(); i++) {
                if (ns[i] == -1) neg = static_cast<int>(i);
                else if (ns[i] == 0 && i < in.shape.size()) { ns[i] = in.shape[i]; prod *= ns[i]; }
                else prod *= ns[i];
            }
            if (neg >= 0 && prod != 0) ns[neg] = numel_of(in.shape) / prod;
            if (numel_of(ns) != numel_of(in.shape)) {
                std::string m = "Reshape 元素数不匹配: inName=" + (np.raw.ins.size() > 0 ? np.raw.ins[0] : "") + " shapeName=" + (np.raw.ins.size() > 1 ? np.raw.ins[1] : "") + " tShape=[";
                for (size_t k = 0; k < tShape.size(); k++) { m += std::to_string(tShape[k]); if (k + 1 < tShape.size()) m += ","; }
                m += "] tShapeIsInt=" + std::to_string(slots[np.inSlots[1]].isInt ? 1 : 0) +
                     " inNumel=" + std::to_string(numel_of(in.shape)) + " outShapeNumel=" + std::to_string(numel_of(ns)) + " inFsz=" + std::to_string(in.f.size());
                throw std::runtime_error(m);
            }
            Tensor& out = slots[np.outSlots[0]];
            out.shape = ns;
            out.nhwc = false;
            if (in.isInt) {
                out.isInt = true;
                out.f.clear();
                out.i = in.i;
            } else {
                acquireF(out, in.f.size());
                if (out.f.data() != in.f.data()) std::memcpy(out.f.data(), in.f.data(), in.f.size() * sizeof(float));
            }
            return;
        }

        if (op == "Squeeze") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            std::vector<int64_t> axes = np.raw.attrIs.count("axes") ? np.raw.attrIs.at("axes") : std::vector<int64_t>{};
            if (axes.empty() && np.inSlots.size() > 1 && np.inSlots[1] >= 0) axes = slots[np.inSlots[1]].i;
            std::set<int> drop;
            for (auto a : axes) drop.insert(norm_axis(static_cast<int>(a), static_cast<int>(in.shape.size())));
            std::vector<int64_t> ns;
            for (size_t i = 0; i < in.shape.size(); i++) if (!drop.count(i)) ns.push_back(in.shape[i]);
            Tensor& out = slots[np.outSlots[0]];
            out.shape = ns; out.nhwc = false;
            if (in.isInt) {
                out.isInt = true; out.f.clear(); out.i = in.i;
            } else {
                acquireF(out, in.f.size());
                if (out.f.data() != in.f.data()) std::memcpy(out.f.data(), in.f.data(), in.f.size() * sizeof(float));
            }
            return;
        }

        if (op == "Transpose") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            auto permV = np.raw.attrIs.count("perm") ? np.raw.attrIs.at("perm") : std::vector<int64_t>{};
            int rank = static_cast<int>(in.shape.size());
            std::vector<int> perm(rank);
            if (permV.empty()) for (int i = 0; i < rank; i++) perm[i] = rank - 1 - i;
            else for (int i = 0; i < rank; i++) perm[i] = static_cast<int>(permV[i]);
            std::vector<int64_t> outShape(rank), inS(rank), permInS(rank);
            int64_t acc = 1;
            for (int i = rank - 1; i >= 0; i--) { inS[i] = acc; acc *= in.shape[i]; }
            for (int i = 0; i < rank; i++) { outShape[i] = in.shape[perm[i]]; permInS[i] = inS[perm[i]]; }
            Tensor& out = slots[np.outSlots[0]];
            out.shape = outShape; out.nhwc = false;
            size_t total = in.f.size();
            if (in.isInt) {
                out.isInt = true; out.f.clear();
                out.i.resize(in.i.size());
                std::vector<int64_t> coord(rank, 0);
                int64_t srcOff = 0;
                for (size_t lin = 0; lin < out.i.size(); lin++) {
                    out.i[lin] = in.i[srcOff];
                    for (int i = rank - 1; i >= 0; i--) {
                        coord[i]++; srcOff += permInS[i];
                        if (coord[i] < outShape[i]) break;
                        srcOff -= permInS[i] * outShape[i]; coord[i] = 0;
                    }
                }
            } else {
                acquireF(out, total);
                std::vector<int64_t> coord(rank, 0);
                int64_t srcOff = 0;
                for (size_t lin = 0; lin < out.f.size(); lin++) {
                    out.f[lin] = in.f[srcOff];
                    for (int i = rank - 1; i >= 0; i--) {
                        coord[i]++; srcOff += permInS[i];
                        if (coord[i] < outShape[i]) break;
                        srcOff -= permInS[i] * outShape[i]; coord[i] = 0;
                    }
                }
            }
            return;
        }

        if (op == "ReduceMean") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            int rank = static_cast<int>(in.shape.size());
            auto axes = np.raw.attrIs.count("axes") ? np.raw.attrIs.at("axes") : std::vector<int64_t>{};
            bool keep = np.raw.getI("keepdims", 1) != 0;
            std::vector<bool> red(rank, false);
            for (auto a : axes) red[norm_axis(static_cast<int>(a), rank)] = true;
            std::vector<int64_t> outShape;
            for (int i = 0; i < rank; i++) {
                if (red[i]) { if (keep) outShape.push_back(1); }
                else outShape.push_back(in.shape[i]);
            }
            Tensor& out = slots[np.outSlots[0]];
            out.shape = outShape; out.nhwc = false;
            // 快速路径：单连续归约轴
            int axCount = 0, axIdx = -1;
            for (int i = 0; i < rank; i++) if (red[i]) { axCount++; axIdx = i; }
            if (axCount == 1) {
                int64_t outer = 1, inner = 1;
                for (int i = 0; i < axIdx; i++) outer *= in.shape[i];
                for (int i = axIdx + 1; i < rank; i++) inner *= in.shape[i];
                int64_t dim = in.shape[axIdx];
                acquireF(out, static_cast<size_t>(outer * inner));
                const float* ip = in.f.data();
                float* op = out.f.data();
                for (int64_t o = 0; o < outer; o++) {
                    const float* base = ip + o * dim * inner;
                    for (int64_t i = 0; i < inner; i++) {
                        float s = 0.f;
                        for (int64_t k = 0; k < dim; k++) s += base[k * inner + i];
                        op[o * inner + i] = s / dim;
                    }
                }
            } else {
                // 通用：全部均值
                size_t nIn = in.f.size();
                float s = 0.f;
                for (size_t i = 0; i < nIn; i++) s += in.f[i];
                acquireF(out, static_cast<size_t>(numel_of(outShape)));
                std::fill(out.f.begin(), out.f.end(), s / std::max<size_t>(1, nIn));
            }
            return;
        }

        if (op == "MatMul") {
            Tensor& a = slots[np.inSlots[0]];
            Tensor& b = slots[np.inSlots[1]];
            static const bool debugMM = (getenv("SI_DEBUG_TRACE") != nullptr);
            if (debugMM) {
                auto sz = [](const Tensor& t) {
                    std::string s;
                    for (auto d : t.shape) s += std::to_string(d) + "x";
                    return s + " fsz=" + std::to_string(t.f.size()) + " isz=" + std::to_string(t.i.size());
                };
                fprintf(stderr, "  [mm] isLinear=%d A=[%s] B=[%s] inShape=%s\n", np.isLinear ? 1 : 0, sz(a).c_str(), sz(b).c_str(), sz(a).c_str());
                fflush(stderr);
            }
            Tensor& out = slots[np.outSlots[0]];
            if (np.isLinear) {
                ensure_nchw(a);
                int K = np.pwI8.K;
                int Nout = np.pwI8.N;
                int64_t mGemm = numel_of(a.shape) / K;
                out.shape = a.shape;
                out.shape.back() = Nout;
                out.nhwc = false;
                if (nodeIdx == smGemmNode && smGemmNode >= 0 && quantMode == 0 && outputMode == 2) {
                    int rank = static_cast<int>(a.shape.size());
                    int64_t axis = mw->nodes[smSoftmaxNode].raw.getI("axis", -1);
                    if (rank >= 1 && norm_axis(static_cast<int>(axis), rank) == rank - 1 &&
                        mGemm > 0 && mGemm % a.shape[0] == 0) {
                        compactOut.resize(static_cast<size_t>(mGemm) * 2);
                        gemm_i8_vnni_compact_sm(a.f.data(), static_cast<int>(mGemm), K, np.pwI8,
                                                slots[smBiasSlot].f.data(), compactOut.data(), pool.get());
                        // logits 与 Add 输出槽不落盘；Softmax 已被 fusedCovered 跳过，compactOut 由它独占写入
                        auto tagSmSkipped = [&](int s) {
                            if (s < 0 || s >= mw->numSlots) return;
                            Tensor& t = slots[s];
                            t.shape = out.shape; t.nhwc = false; t.isInt = false; t.f.clear();
                            if (s < static_cast<int>(fusedElemCount.size())) fusedElemCount[s] = static_cast<int64_t>(mGemm) * Nout;
                        };
                        tagSmSkipped(np.outSlots[0]);
                        tagSmSkipped(smAddOutSlot);
                        tagSmSkipped(mw->nodes[smSoftmaxNode].outSlots[0]);
                        return;
                    }
                    // 运行时形状/轴不满足预期：撤销跳过标记，回退原逐节点路径
                    fusedCovered[smAddNode] = 0;
                    fusedCovered[smSoftmaxNode] = 0;
                }
                acquireF(out, static_cast<size_t>(mGemm) * Nout);
                if (quantMode == 0) gemm_i8_vnni(a.f.data(), static_cast<int>(mGemm), K, np.pwI8, out.f.data(), pool.get());
                else gemm_f32_avx2(a.f.data(), static_cast<int>(mGemm), K, np.pwF32, out.f.data(), pool.get());
            } else {
                runBatchedMatMul(a, b, out);
            }
            return;
        }

        if (op == "Softmax") {
            Tensor& in = slots[np.inSlots[0]];
            ensure_nchw(in);
            if (isFinalShortcut && outputMode == 2) {
                runCompactArgmax(in);
                return;
            }
            int rank = static_cast<int>(in.shape.size());
            int axis = norm_axis(static_cast<int>(np.raw.getI("axis", -1)), rank);
            Tensor& out = slots[np.outSlots[0]];
            out.shape = in.shape; out.nhwc = false;
            acquireF(out, in.f.size());
            if (axis == rank - 1) {
                softmax_last(in.f.data(), out.f.data(), static_cast<int>(in.f.size() / in.shape[axis]), static_cast<int>(in.shape[axis]), pool.get());
            } else {
                softmax_general(in.f.data(), out.f.data(), in.shape, axis);
            }
            return;
        }

        throw std::runtime_error("未实现算子：" + op);
    }

public:
    void init(const std::string& wbinPath, const std::string& graphPath, int threads,
              const std::vector<int>& cpuIds, int qm, int om) {
        quantMode = qm;
        outputMode = om;
        mw = load_model(wbinPath, graphPath, qm);
        pool.reset(new ThreadPool(threads, cpuIds));
        slots.resize(mw->numSlots);
        for (int s = 0; s < mw->numSlots; s++) {
            if (mw->isConstSlot[s]) slots[s] = mw->constInit[s];
        }
        buildSlotIndex();
    }

    static void sigmoid_vec(const float* in, float* out, size_t n) { sigmoid_vec_impl(in, out, n); }

    __attribute__((target("avx2,fma")))
    static void sigmoid_vec_impl(const float* in, float* out, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 x = _mm256_loadu_ps(in + i);
            __m256 e = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
            __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.f), e);
            _mm256_storeu_ps(out + i, _mm256_div_ps(_mm256_set1_ps(1.f), denom));
        }
        for (; i < n; i++) out[i] = 1.f / (1.f + std::exp(-in[i]));
    }

    __attribute__((target("avx2,fma")))
    void runCompactArgmax(Tensor& logits) {
        int N = static_cast<int>(logits.shape[0]);
        int dim = static_cast<int>(logits.shape.back());
        size_t rows = static_cast<size_t>(numel_of(logits.shape)) / dim;
        compactOut.resize(rows * 2);
        ThreadPool* tp = pool.get();
        int Tn = tp->thread_count();
        auto body = [&](size_t r0, size_t r1) __attribute__((target("avx2,fma"))) {
            for (size_t r = r0; r < r1; r++) {
                const float* p = logits.f.data() + r * dim;
                int alignedDim = (dim / 8) * 8;
                __m256 vmax = _mm256_set1_ps(-1e30f);
                for (int j = 0; j < alignedDim; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p + j));
                alignas(32) float mv[8];
                _mm256_store_ps(mv, vmax);
                float maxv = mv[0];
                for (int q = 1; q < 8; q++) if (mv[q] > maxv) maxv = mv[q];
                for (int j = alignedDim; j < dim; j++) if (p[j] > maxv) maxv = p[j];

                __m256 vsum = _mm256_setzero_ps();
                __m256 vm = _mm256_set1_ps(maxv);
                int bestIdx = -1;
                for (int k = 0; k < alignedDim; k += 8) {
                    __m256 x = _mm256_loadu_ps(p + k);
                    vsum = _mm256_add_ps(vsum, exp256_ps(_mm256_sub_ps(x, vm)));
                    if (bestIdx < 0) {
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(x, vm, _CMP_EQ_OQ));
                        if (mask) bestIdx = k + __builtin_ctz(static_cast<unsigned>(mask));
                    }
                }
                float s = hsum256_ps(vsum);
                for (int k = alignedDim; k < dim; k++) {
                    s += std::exp(p[k] - maxv);
                    if (bestIdx < 0 && p[k] == maxv) bestIdx = k;
                }
                compactOut[2 * r] = 1.0f / s;
                compactOut[2 * r + 1] = static_cast<float>(bestIdx < 0 ? 0 : bestIdx);
            }
        };
        if (Tn <= 1 || rows < 16) {
            body(0, rows);
        } else {
            int jobs = std::min(static_cast<int>(rows), Tn * 4);
            pool->run(jobs, [&, jobs, rows](int job, int) {
                body(rows * job / jobs, rows * (job + 1) / jobs);
            });
        }
    }

    __attribute__((target("avx2,fma")))
    static void softmax_last(const float* in, float* out, int rows, int dim, ThreadPool* tp) {
        auto body = [&](int r0, int r1) __attribute__((target("avx2,fma"))) {
            for (int r = r0; r < r1; r++) {
                const float* ip = in + static_cast<size_t>(r) * dim;
                float* op = out + static_cast<size_t>(r) * dim;
                int alignedDim = (dim / 8) * 8;
                __m256 vmax = _mm256_set1_ps(-1e30f);
                for (int j = 0; j < alignedDim; j += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(ip + j));
                alignas(32) float mv[8];
                _mm256_store_ps(mv, vmax);
                float maxv = mv[0];
                for (int q = 1; q < 8; q++) if (mv[q] > maxv) maxv = mv[q];
                for (int j = alignedDim; j < dim; j++) if (ip[j] > maxv) maxv = ip[j];

                __m256 vsum = _mm256_setzero_ps();
                __m256 vm = _mm256_set1_ps(maxv);
                for (int k = 0; k < alignedDim; k += 8) {
                    __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + k), vm));
                    _mm256_storeu_ps(op + k, e);
                    vsum = _mm256_add_ps(vsum, e);
                }
                float s = hsum256_ps(vsum);
                for (int k = alignedDim; k < dim; k++) { float e = std::exp(ip[k] - maxv); op[k] = e; s += e; }
                float inv = 1.f / s;
                __m256 vinv = _mm256_set1_ps(inv);
                for (int k = 0; k < alignedDim; k += 8) _mm256_storeu_ps(op + k, _mm256_mul_ps(_mm256_loadu_ps(op + k), vinv));
                for (int k = alignedDim; k < dim; k++) op[k] *= inv;
            }
        };
        int Tn = tp ? tp->thread_count() : 1;
        if (!tp || Tn <= 1 || rows < 8) {
            body(0, rows);
        } else {
            int jobs = std::min(rows, Tn * 4);
            tp->run(jobs, [&, jobs](int job, int) { body(rows * job / jobs, rows * (job + 1) / jobs); });
        }
    }

    void softmax_general(const float* in, float* out, const std::vector<int64_t>& shape, int axis) {
        int64_t dim = shape[axis], inner = 1, outer = 1;
        for (size_t i = axis + 1; i < shape.size(); i++) inner *= shape[i];
        for (int i = 0; i < axis; i++) outer *= shape[i];
        std::vector<float> row(dim);
        for (int64_t o = 0; o < outer; o++) {
            for (int64_t i = 0; i < inner; i++) {
                float m = -1e30f;
                for (int64_t d = 0; d < dim; d++) { float v = in[(o * dim + d) * inner + i]; if (v > m) m = v; row[d] = v; }
                float s = 0.f;
                for (int64_t d = 0; d < dim; d++) { float e = std::exp(row[d] - m); row[d] = e; s += e; }
                for (int64_t d = 0; d < dim; d++) out[(o * dim + d) * inner + i] = row[d] / s;
            }
        }
    }

public:
    void init(const std::string& wbinPath, const std::string& graphPath, std::shared_ptr<ModelWeights> weights,
              int threads, const std::vector<int>& cpuIds, int qm, int om) {
        quantMode = qm;
        outputMode = om;
        mw = weights;
        (void)wbinPath; (void)graphPath;
        pool.reset(new ThreadPool(threads, cpuIds));
        slots.resize(mw->numSlots);
        for (int s = 0; s < mw->numSlots; s++) {
            if (mw->isConstSlot[s]) slots[s] = mw->constInit[s];
        }
        buildSlotIndex();
    }

    void setAffinity(const std::vector<int>& cpuIds) { pool->set_affinity(cpuIds); }

    const float* run(const float* input, int N, int C, int H, int W, std::vector<int64_t>& outDims) {
        std::lock_guard<std::mutex> lk(runMu);
        for (int s = 0; s < mw->numSlots; s++) {
            if (!mw->isConstSlot[s] && slots[s].f.capacity() > 0) releaseTensorBuf(slots[s]);
        }
        fusedCovered.assign(mw->nodes.size(), 0);
        if (quantMode == 0) {
            for (int u : seSkipNodes) fusedCovered[u] = 1;
        }
        if (quantMode == 0 && outputMode == 2 && smGemmNode >= 0) {
            fusedCovered[smAddNode] = 1;
            fusedCovered[smSoftmaxNode] = 1;
        }
        fusedElemCount.assign(mw->numSlots, -1);
        Tensor& inSlot = slots[mw->inSlot];
        inSlot.shape = {N, C, H, W};
        inSlot.nhwc = true;
        inSlot.isInt = false;
        acquireF(inSlot, static_cast<size_t>(N) * C * H * W);
        nchw_to_nhwc(input, inSlot.f.data(), N, C, H, W);

        for (size_t i = 0; i < mw->nodes.size(); i++) {
            bool isFinalSc = (static_cast<int>(i) == mw->lastSoftmaxNodeIdx && outputMode == 2);
            try {
                static const bool debugTrace = (getenv("SI_DEBUG_TRACE") != nullptr);
                if (debugTrace) {
                    fprintf(stderr, "[trace] node#%zu op=%s in=%s\n", i, mw->nodes[i].raw.op.c_str(), mw->nodes[i].raw.ins.size() > 0 ? mw->nodes[i].raw.ins[0].c_str() : "");
                    fflush(stderr);
                }
                static const bool debugProf = (getenv("SI_PROFILE") != nullptr);
                if (debugProf) {
                    auto tA = std::chrono::steady_clock::now();
                    executeNode(static_cast<int>(i), isFinalSc);
                    auto tB = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(tB - tA).count();
                    profOpMs[mw->nodes[i].raw.op] += ms;
                    profNodeMs[i] += ms;
                    profTotalMs += ms;
                } else {
                    executeNode(static_cast<int>(i), isFinalSc);
                }
                static const bool debugShapeWin = (getenv("SI_DEBUG_SHAPES") != nullptr);
                if (debugShapeWin) {
                    auto dumpT = [&](const Tensor& t, int slotIdx) {
                        std::string s = "(";
                        for (size_t k = 0; k < t.shape.size(); k++) { s += std::to_string(t.shape[k]); if (k+1 < t.shape.size()) s += ","; }
                        size_t fsz = t.f.size();
                        // 融合链的中间结果不落缓冲，元素数另行记录（诊断输出保持可读）
                        if (fsz == 0 && slotIdx >= 0 && slotIdx < static_cast<int>(fusedElemCount.size()) && fusedElemCount[slotIdx] > 0) {
                            fsz = static_cast<size_t>(fusedElemCount[slotIdx]);
                        }
                        s += ") fsz=" + std::to_string(fsz) + (t.isInt ? " i=[" : "");
                        if (t.isInt) { for (size_t k = 0; k < t.i.size(); k++) { s += std::to_string(t.i[k]); if (k+1 < t.i.size()) s += ","; } s += "]"; }
                        return s;
                    };
                    std::string line = "[shape] #" + std::to_string(i) + " " + mw->nodes[i].raw.op + " out=" + (mw->nodes[i].outSlots.empty() ? "" : dumpT(slots[mw->nodes[i].outSlots[0]], mw->nodes[i].outSlots[0]));
                    if (mw->nodes[i].raw.op == "Slice" || mw->nodes[i].raw.op == "Mul" || mw->nodes[i].raw.op == "Add" || mw->nodes[i].raw.op == "Sub" || mw->nodes[i].raw.op == "Div" || mw->nodes[i].raw.op == "Clip") {
                        for (size_t k = 0; k < mw->nodes[i].inSlots.size(); k++) line += " | in" + std::to_string(k) + "=" + dumpT(slots[mw->nodes[i].inSlots[k]], mw->nodes[i].inSlots[k]);
                    }
                    fprintf(stderr, "%s\n", line.c_str());
                    fflush(stderr);
                }
            } catch (const std::exception& e) {
                std::string msg = "node#" + std::to_string(i) + " op=" + mw->nodes[i].raw.op + " in=[";
                for (size_t j = 0; j < mw->nodes[i].inSlots.size(); j++) {
                    int is = mw->nodes[i].inSlots[j];
                    if (is < 0) { msg += "nil"; continue; }
                    const Tensor& t = slots[is];
                    msg += std::to_string(is) + ":(";
                    for (size_t k = 0; k < t.shape.size(); k++) {
                        msg += std::to_string(t.shape[k]);
                        if (k + 1 < t.shape.size()) msg += ",";
                    }
                    msg += ")fsz=" + std::to_string(t.f.size()) + ",isz=" + std::to_string(t.i.size());
                    if (j + 1 < mw->nodes[i].inSlots.size()) msg += "; ";
                }
                msg += "] err=" + std::string(e.what());
                throw std::runtime_error(msg);
            }
            static const bool checkNan = (getenv("SI_CHECK_NAN") != nullptr);
            if (checkNan) {
                for (int os : mw->nodes[i].outSlots) {
                    if (os < 0 || slots[os].isInt) continue;
                    const auto& vf = slots[os].f;
                    double maxAbs = 0; size_t badIdx = SIZE_MAX; float badVal = 0;
                    for (size_t k = 0; k < vf.size(); k++) {
                        float v = vf[k];
                        if (std::isnan(v) || std::isinf(v)) { badIdx = k; badVal = v; break; }
                        if (std::fabs(v) > maxAbs) maxAbs = std::fabs(v);
                    }
                    if (badIdx != SIZE_MAX || maxAbs > 1e6) {
                        std::string m = "[nan-check] node#" + std::to_string(i) + " op=" + mw->nodes[i].raw.op +
                            " outSlot=" + std::to_string(os) + " maxAbs=" + std::to_string(maxAbs) +
                            (badIdx != SIZE_MAX ? " BAD at " + std::to_string(badIdx) + " val=" + std::to_string(badVal) : " (>1e6)");
                        m += "\n  inputs:";
                        for (size_t ii = 0; ii < mw->nodes[i].inSlots.size(); ii++) {
                            int is = mw->nodes[i].inSlots[ii];
                            if (is < 0) continue;
                            const Tensor& tt = slots[is];
                            m += " slot" + std::to_string(is) + (mw->isConstSlot[is] ? "(const)" : "(act)") + " shape=[";
                            for (size_t k = 0; k < tt.shape.size(); k++) m += std::to_string(tt.shape[k]) + ",";
                            m += "] nhwc=" + std::to_string(tt.nhwc) + " isInt=" + std::to_string(tt.isInt) + " vals=[";
                            for (size_t k = 0; k < tt.f.size() && k < 4; k++) m += std::to_string(tt.f[k]) + ",";
                            m += "]";
                        }
                        fprintf(stderr, "%s\n", m.c_str());
                        fflush(stderr);
                        if (badIdx != SIZE_MAX) throw std::runtime_error("NaN/Inf detected by SI_CHECK_NAN at node#" + std::to_string(i) + " op=" + mw->nodes[i].raw.op);
                    }
                }
            }
            for (int is : mw->nodes[i].inSlots) {
                if (is < 0) continue;
                bool alsoOut = false;
                for (int os : mw->nodes[i].outSlots) if (os == is) { alsoOut = true; break; }
                if (!alsoOut) releaseIfLast(is, static_cast<int>(i));
            }
            static const bool debugHeap = (getenv("SI_DEBUG_HEAP") != nullptr);
            if (debugHeap && GetProcessHeap()) {
                if (!HeapValidate(GetProcessHeap(), 0, NULL)) {
                    throw std::runtime_error("Heap corrupted right after node#" + std::to_string(i) + " op=" + mw->nodes[i].raw.op);
                }
            }
        }
        if (profTotalMs > 0) {
            std::vector<std::pair<double, std::string>> v;
            for (auto& kv : profOpMs) v.push_back({kv.second, kv.first});
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            fprintf(stderr, "[prof] total=%.1f ms byOp:", profTotalMs);
            for (size_t k = 0; k < v.size() && k < 12; k++) fprintf(stderr, " %s=%.1f", v[k].second.c_str(), v[k].first);
            fprintf(stderr, "\n[prof] topNodes:");
            std::vector<std::pair<double, int>> vn;
            for (auto& kv : profNodeMs) vn.push_back({kv.second, kv.first});
            std::sort(vn.begin(), vn.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            // 默认只打印 Top10（与原有行为一致）；SI_PROFILE_NODES=1 时逐节点全量打印，便于做路径归因。
            static const bool profAllNodes = (getenv("SI_PROFILE_NODES") != nullptr);
            size_t kMax = profAllNodes ? vn.size() : std::min<size_t>(vn.size(), 10);
            for (size_t k = 0; k < kMax; k++) {
                int ni = vn[k].second;
                if (profAllNodes) fprintf(stderr, "\n[node] #%d %s %.2f", ni, mw->nodes[ni].raw.op.c_str(), vn[k].first);
                else fprintf(stderr, " #%d(%s)=%.1f", ni, mw->nodes[ni].raw.op.c_str(), vn[k].first);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
            profOpMs.clear(); profNodeMs.clear(); profTotalMs = 0;
        }
        if (outputMode == 2) {
            int Tt = static_cast<int>(compactOut.size() / 2 / std::max(1, N));
            outDims = {N, Tt, 2};
            return compactOut.data();
        }
        Tensor& out = slots[mw->outSlot];
        outDims = out.shape;
        return out.f.data();
    }
};

std::mutex g_modelCacheMu;
std::map<std::string, std::weak_ptr<ModelWeights>> g_modelCache;

std::shared_ptr<ModelWeights> get_cached_model(const std::string& wbinPath, const std::string& graphPath) {
    std::lock_guard<std::mutex> lk(g_modelCacheMu);
    std::string key = wbinPath + "|" + graphPath;
    auto it = g_modelCache.find(key);
    if (it != g_modelCache.end()) {
        if (auto sp = it->second.lock()) return sp;
    }
    auto sp = load_model(wbinPath, graphPath, 0);
    g_modelCache[key] = sp;
    return sp;
}

} // namespace
} // namespace selfinfer

using namespace selfinfer;

extern "C" {

int si_cpu_info(int* buf, int bufLen) {
    TopologyInfo t = detect_topology();
    int need = 5 + static_cast<int>(t.pCoreLogical.size() + t.pCoreSMT.size() + t.eCoreLogical.size());
    if (!buf || bufLen < need) return -need;
    int k = 0;
    buf[k++] = t.logicalCount;
    buf[k++] = t.pCoreCount;
    buf[k++] = t.eCoreCount;
    buf[k++] = has_avx2() ? 1 : 0;
    buf[k++] = has_avxvnni() ? 1 : 0;
    for (int v : t.pCoreLogical) buf[k++] = v;
    for (int v : t.pCoreSMT) buf[k++] = v;
    for (int v : t.eCoreLogical) buf[k++] = v;
    return k;
}

void* si_create(const char* wbinPath, const char* graphPath, int threads,
                const int* cpuIds, int nCpu, int quantMode, int outputMode,
                char* err, int errLen) {
    try {
        auto mw = get_cached_model(wbinPath, graphPath);
        std::vector<int> cpus;
        for (int i = 0; i < nCpu; i++) cpus.push_back(cpuIds[i]);
        auto* eng = new Engine();
        eng->init(wbinPath, graphPath, mw, std::max(1, threads), cpus, quantMode, outputMode);
        return eng;
    } catch (const std::exception& e) {
        set_err(err, errLen, e.what());
        return nullptr;
    } catch (...) {
        set_err(err, errLen, "未知异常");
        return nullptr;
    }
}

int si_set_affinity(void* handle, const int* cpuIds, int nCpu, char* err, int errLen) {
    if (!handle) { set_err(err, errLen, "空句柄"); return -1; }
    try {
        std::vector<int> cpus;
        for (int i = 0; i < nCpu; i++) cpus.push_back(cpuIds[i]);
        static_cast<Engine*>(handle)->setAffinity(cpus);
        return 0;
    } catch (const std::exception& e) {
        set_err(err, errLen, e.what());
        return -1;
    }
}

long long si_run(void* handle, const float* input, int N, int C, int H, int W,
                 float** outPtr, int64_t* outShape, int maxDims,
                 char* err, int errLen) {
    if (!handle || !outPtr) { set_err(err, errLen, "参数无效"); return -1; }
    try {
        std::vector<int64_t> dims;
        const float* res = static_cast<Engine*>(handle)->run(input, N, C, H, W, dims);
        long long cnt = 1;
        for (size_t i = 0; i < dims.size(); i++) {
            if (i < maxDims) outShape[i] = dims[i];
            cnt *= dims[i];
        }
        float* copy = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(cnt)));
        if (!copy) { set_err(err, errLen, "输出内存分配失败"); return -1; }
        std::memcpy(copy, res, sizeof(float) * static_cast<size_t>(cnt));
        *outPtr = copy;
        return cnt;
    } catch (const std::exception& e) {
        set_err(err, errLen, e.what());
        return -1;
    } catch (...) {
        set_err(err, errLen, "推理未知异常");
        return -1;
    }
}

void si_free_output(float* p) { std::free(p); }

void si_destroy(void* handle) {
    if (handle) delete static_cast<Engine*>(handle);
}

int si_bench_gemm(int M, int K, int N, int threads, const int* cpuIds, int nCpu,
                  int quantMode, int iters, double* msOut, double* gflopsOut,
                  char* err, int errLen) {
    try {
        std::vector<float> A(static_cast<size_t>(M) * K);
        std::vector<float> W(static_cast<size_t>(K) * N);
        uint32_t seed = 12345u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return ((seed >> 8) & 0xFFFF) / 65535.0f - 0.5f; };
        for (auto& v : A) v = rnd();
        for (auto& v : W) v = rnd();
        std::vector<float> C(static_cast<size_t>(M) * N, 0.f);
        std::vector<int> cpus;
        for (int i = 0; i < nCpu; i++) cpus.push_back(cpuIds[i]);
        ThreadPool tp(std::max(1, threads), cpus);
        double elapsedMs = 0.0;
        LARGE_INTEGER freq, t0, t1;
        QueryPerformanceFrequency(&freq);

        if (quantMode == 0) {
            PackedWeightI8 pw;
                        // MatMul 布局 W 为 [K, N]
            quantize_pack_weight_i8(W.data(), K, N, false, nullptr, pw);
            for (int i = 0; i < 3; i++) gemm_i8_vnni(A.data(), M, K, pw, C.data(), &tp);
            QueryPerformanceCounter(&t0);
            for (int i = 0; i < iters; i++) gemm_i8_vnni(A.data(), M, K, pw, C.data(), &tp);
            QueryPerformanceCounter(&t1);
            elapsedMs = 1000.0 * (t1.QuadPart - t0.QuadPart) / freq.QuadPart / iters;
        } else {
            PackedWeightF32 pw;
            pack_weight_f32(W.data(), K, N, false, nullptr, pw);
            for (int i = 0; i < 3; i++) gemm_f32_avx2(A.data(), M, K, pw, C.data(), &tp);
            QueryPerformanceCounter(&t0);
            for (int i = 0; i < iters; i++) gemm_f32_avx2(A.data(), M, K, pw, C.data(), &tp);
            QueryPerformanceCounter(&t1);
            elapsedMs = 1000.0 * (t1.QuadPart - t0.QuadPart) / freq.QuadPart / iters;
        }
        *msOut = elapsedMs;
        *gflopsOut = (2.0 * M * K * N) / (elapsedMs * 1e-3) / 1e9;
        return 0;
    } catch (const std::exception& e) {
        set_err(err, errLen, e.what());
        return -1;
    }
}

}
