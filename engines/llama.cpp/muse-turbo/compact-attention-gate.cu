// Standalone correctness and throughput gate. Run with the model server idle.
#define MUSE_PREFILL_GATE
#include "muse-wide-prefill.cuh"
#ifdef GGML_USE_HIP
#define cudaEventCreate hipEventCreate
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// The standalone gate does not link the dynamically loaded HIP backend.
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "%s:%d %s: %s failed: %s\n", file, line, func, stmt, msg);
    std::exit(2);
}

#define CHECK(x) do { if (cudaError_t err = (x); err != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); std::exit(2); } } while (0)

template <class T>
struct gpu {
    T * p = nullptr;
    explicit gpu(size_t n) { if (n) CHECK(cudaMalloc((void **) &p, n*sizeof(T))); }
    ~gpu() { if (p) (void)cudaFree(p); }
    void write(const std::vector<T> & v) { CHECK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    void read(std::vector<T> & v) const { CHECK(cudaMemcpy(v.data(), p, v.size()*sizeof(T), cudaMemcpyDeviceToHost)); }
};

using namespace muse_prefill;

struct experiment {
    std::vector<float> q, ref;
    std::vector<f16> k, v, mask;
    std::vector<int32_t> positions;
    int nq, nkv;
    float scale = 1.0f/std::sqrt(float(D));

    experiment(int nq0, int nkv0, bool correctness, bool compact = false) :
        q((size_t)nq0*KH*H*D), k((size_t)nkv0*KH*D), v(k.size()), mask((size_t)nq0*nkv0), nq(nq0), nkv(nkv0) {
        std::mt19937 rng(452);
        std::normal_distribution<float> dist(0.0f, 0.8f);
        for (auto & x : q) x = dist(rng);
        for (auto & x : k) x = (f16)dist(rng);
        for (auto & x : v) x = (f16)dist(rng);
        for (int t = 0; t < nq; ++t) {
            for (int c = 0; c < nkv; ++c) {
                float val = c > nkv - nq + t ? -INFINITY : 0.0f;
                if (correctness) {
                    if (t == 0 || (t < 7 && c > nkv/2) || (c+t)%13 == 0) {
                        val = -INFINITY;
                    } else if ((c*3+t)%11 == 0) {
                        val = -0.25f;
                    }
                }
                mask[(size_t)t*nkv+c] = (f16)val;
            }
        }
        if (compact) {
            positions.resize(nkv+nq);
            for (int c = 0; c < nkv; ++c) {
                // Include holes and reordered physical positions in the correctness gate.
                positions[c] = correctness && c%13 == 0 ? -1 : correctness ? (c^1) : c;
            }
            for (int t = 0; t < nq; ++t) {
                positions[nkv+t] = t == 0 && correctness ? -1 : nkv-nq+t;
                for (int c = 0; c < nkv; ++c) {
                    mask[(size_t)t*nkv+c] = f16(positions[c] >= 0 && positions[c] <= positions[nkv+t] ? 0.0f : -INFINITY);
                }
            }
        }
        if (correctness) reference();
    }

    void reference() {
        ref.resize(q.size());
        for (int t = 0; t < nq; ++t) {
            for (int h = 0; h < KH*H; ++h) {
                const float * qr = q.data() + (t*KH*H+h)*D;
                std::vector<double> scores(nkv, -INFINITY);
                double m = -INFINITY, s = 0.0, o[D]{};
                for (int c = 0; c < nkv; ++c) {
                    const float mask_c = mask[(size_t)t*nkv+c];
                    if (mask_c == -INFINITY) continue;
                    const f16 * kr = k.data() + (c*KH+h/H)*D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double)qr[d]*(double)(float)kr[d];
                    scores[c] = dot*scale + mask_c;
                    m = std::max(m, scores[c]);
                }
                for (int c = 0; c < nkv && std::isfinite(m); ++c) {
                    if (!std::isfinite(scores[c])) continue;
                    const double p = std::exp(scores[c] - m);
                    const f16 * vr = v.data() + (c*KH+h/H)*D;
                    s += p;
                    for (int d = 0; d < D; ++d) o[d] += p*(double)(float)vr[d];
                }
                for (int d = 0; d < D; ++d) ref[((size_t)t*KH*H+h)*D+d] = s > 0.0 ? o[d]/s : 0.0;
            }
        }
    }
};

template <int W, int C>
bool run(const experiment & e, int np, bool check) {
    gpu<float> q(e.q.size()), out(e.q.size()), parts(np > 1 ? np*e.q.size() : 0);
    gpu<f16> k(e.k.size()), v(e.v.size()), mask(e.positions.empty() ? e.mask.size() : 0);
    gpu<int32_t> positions(e.positions.size());
    gpu<int> bounds((e.nq+W-1)/W);
    gpu<float2> meta(np > 1 ? (size_t)np*e.nq*KH*H : 0);
    q.write(e.q); k.write(e.k); v.write(e.v);
    if (e.positions.empty()) mask.write(e.mask); else positions.write(e.positions);
    const args a { q.p, k.p, v.p, mask.p, KH*H*D, D, KH*D, D, KH*D, D, e.nkv,
        bounds.p, out.p, parts.p, meta.p, e.nq, e.nkv, np, e.scale, positions.p };
    launch<W,C>(a, nullptr);
    CHECK(cudaDeviceSynchronize());
    printf("W%d C%d nq%d nkv%d parts%d ", W, C, e.nq, e.nkv, np);
    if (check) {
        std::vector<float> got(e.q.size());
        out.read(got);
        double d2=0, r2=0, max_abs=0;
        for (size_t i=0; i<got.size(); ++i) {
            if (!std::isfinite(got[i])) {
                printf("nonfinite at %zu: FAIL\n", i);
                return false;
            }
            const double d = double(got[i])-e.ref[i];
            d2 += d*d;
            r2 += double(e.ref[i])*e.ref[i];
            max_abs = std::max(max_abs, std::abs(d));
        }
        const double rms = std::sqrt(d2/std::max(r2, 1e-30));
        printf("rel_rms=%.7g max_abs=%.7g %s\n", rms, max_abs, rms < 0.002 ? "PASS" : "FAIL");
        return rms < 0.002;
    }
    cudaEvent_t s,t;
    CHECK(cudaEventCreate(&s)); CHECK(cudaEventCreate(&t));
    CHECK(cudaEventRecord(s));
    launch<W,C>(a, nullptr);
    CHECK(cudaEventRecord(t)); CHECK(cudaEventSynchronize(t));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,s,t)); CHECK(cudaEventDestroy(s)); CHECK(cudaEventDestroy(t));
    const double ops = 4.0*e.nq*(e.nkv-0.5*(e.nq-1))*KH*H*D;
    printf("%.3f ms %.2f TFLOP/s\n", ms, ops/(ms*1e9));
    return true;
}

int main(int argc, char **argv) {
    CHECK(cudaSetDevice(0));
    bool ok=true;
    if (argc == 3) {
        const int nq=atoi(argv[1]), nkv=atoi(argv[2]);
        if (nq <= 0 || nkv < nq || nkv%256) return 2;
        const experiment e(nq,nkv,false,true);
#if defined(GGML_USE_HIP)
        ok &= run<8,64>(e,1,false);
#else
        ok &= run<4,64>(e,1,false);
        ok &= run<8,32>(e,1,false);
#endif
    } else {
        const experiment small(17,256,true,true), deep(32,1024,true,true);
#if defined(GGML_USE_HIP)
        ok &= run<8,64>(small,1,true);
        ok &= run<8,64>(small,7,true);
        ok &= run<8,64>(deep,3,true);
#else
        ok &= run<4,64>(small,1,true);
        ok &= run<4,64>(small,7,true);
        ok &= run<4,64>(deep,3,true);
        ok &= run<8,32>(deep,3,true);
#endif
    }
    return ok ? 0 : 1;
}
