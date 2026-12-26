// RX 7900 XTX. Q8_0 keeps a separate FP16 weight scale for every 32 inputs.
// Keep activation scales in FP32 so a small block cannot underflow to zero.
struct I8Args {
    const u32x4 *w;
    const f16 *ws;
    const void *x;
    void *y;
    u32 *q;
    f32 *xs;
    int tokens, k, rows, activate;
};

template<class F> DEV void pack_i8(I8Args a) {
    const int i = gid() * 128 + tid();
    if (i >= a.tokens * a.k / 4) return;
    const F v = ((const F*)a.x)[i];
    f32 m = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) m = __builtin_fmaxf(m, __builtin_fabsf((f32)v[j]));
    m = __builtin_fmaxf(m, as_f32(xmask<1>(as_u32(m))));
    m = __builtin_fmaxf(m, as_f32(xmask<2>(as_u32(m))));
    m = __builtin_fmaxf(m, as_f32(xmask<4>(as_u32(m))));
    const f32 scale = m / 127.0f;
    if ((i & 7) == 0) a.xs[i / 8] = scale;
    const f32 inv = m > 0 ? 127.0f / m : 0.0f;
    u32 q = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const i32 z = (i32)__builtin_rintf((f32)v[j] * inv);
        q |= (u32)(u8)z << (8 * j);
    }
    a.q[i] = q;
}
KERNEL WG(128) void p_i8_pack(I8Args a) { pack_i8<f16x4>(a); }
KERNEL WG(128) void d_i8_pack(I8Args a) { pack_i8<f32x4>(a); }

// One wave per output row. All tokens in the verification window share weight reads.
template<int T> DEV void mv_i8(I8Args a) {
    const int lane = tid() & 31, r = gid() * 4 + (tid() >> 5), blocks = a.k / 32;
    if (r >= a.rows) return;
    f32 sum[T] = {};
    const u32x4* x = (const u32x4*)a.q;
    for (int b = lane; b < blocks; b += 32) {
        const int wi = r * blocks + b;
        const u32x4 lo = a.w[2 * wi], hi = a.w[2 * wi + 1];
        const f32 s = a.ws[wi];
#pragma unroll
        for (int t = 0; t < T; t++) {
            const int xi = t * blocks + b;
            const u32x4 x0 = x[2 * xi], x1 = x[2 * xi + 1];
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                dot = __builtin_amdgcn_sudot4(true, lo[j], true, x0[j], dot, false);
                dot = __builtin_amdgcn_sudot4(true, hi[j], true, x1[j], dot, false);
            }
            sum[t] += (f32)dot * (s * a.xs[xi]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const f32 v = lane_sum<32>(sum[t]);
        if (lane == 0) ((f32*)a.y)[t * a.rows + r] = v;
    }
}
#define I8_MV(T) KERNEL WG(128) void d_i8_t##T(I8Args a) { mv_i8<T>(a); }
PER_T(I8_MV)

// Each 64 x 64 tile uses two signed 16-wide products per Q8_0 block.
// Dequantize before accumulating across blocks with different scales.
using I4v = int __attribute__((ext_vector_type(4)));
using I8v = int __attribute__((ext_vector_type(8)));
KERNEL WG(128) void p_i8(I8Args a) {
    LDS I4v tile[2][128];
    LDS f32 scales[128];
    const int l = tid(), lane = l & 15, wave = l / 32, blocks = a.k / 32;
    const int tx = gid() * 64, ry = gidy() * 64;
    const int t0 = (wave & 1) * 32, r0 = (wave >> 1) * 32;
    f32x8 acc[2][2] = {};
    for (int b = 0; b < blocks; b++) {
        const int row = l < 64 ? tx + l : ry + l - 64;
        const int i = row * blocks + b;
        const I4v *data = (const I4v*)(l < 64 ? (const void*)a.q : (const void*)a.w);
        if (row < (l < 64 ? a.tokens : a.rows)) {
            tile[0][l] = data[i * 2];
            tile[1][l] = data[i * 2 + 1];
            scales[l] = l < 64 ? a.xs[i] : (f32)a.ws[i];
        } else {
            tile[0][l] = tile[1][l] = I4v{};
            scales[l] = 0;
        }
        barrier();
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int t = t0 + j * 16;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int r = 64 + r0 + h * 16 + lane;
                I8v dots = {};
#pragma unroll
                for (int k = 0; k < 2; k++)
                    dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, tile[k][t + lane], true, tile[k][r], dots, false);
#pragma unroll
                for (int v = 0; v < 8; v++)
                    acc[j][h][v] += (f32)dots[v] * (scales[r] * scales[mm_token(t, l & 31, v)]);
            }
        }
        barrier();
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int v = 0; v < 8; v++) {
                const int row = ry + r0 + 16 * h + lane;
                const int t = tx + mm_token(t0 + 16 * j, l & 31, v);
                const f32 val = acc[j][h][v];
                if (t < a.tokens && row < a.rows)
                    ((f16*)a.y)[t * a.rows + row] = (f16)(a.activate ? act(val) : val);
            }
}
