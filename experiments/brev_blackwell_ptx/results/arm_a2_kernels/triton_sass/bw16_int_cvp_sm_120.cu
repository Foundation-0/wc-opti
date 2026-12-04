
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void bw16_int_cvp_kernel(
    const float* __restrict__ x_ptr,
    const float* __restrict__ g_scale_ptr,
    float* __restrict__ out_ptr,
    float* __restrict__ z_out_ptr,
    int M,
    int K,
    int save_z
) {
    const int n_groups = K >> 4;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_groups = (int64_t)M * (int64_t)n_groups;
    if (tid >= total_groups) return;

    const int row = (int)(tid / n_groups);
    const int grp = (int)(tid - (int64_t)row * n_groups);
    const int64_t base = (int64_t)row * (int64_t)K + ((int64_t)grp << 4);
    const float r_lat = 11.772549813552003f; // exact 7.0 * 2^(12/16)
    const float g_s = g_scale_ptr[row];

    float xb[16];
    float b_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = x_ptr[base + j];
        xb[j] = v;
        float av = fabsf(v);
        if (av > b_amax) b_amax = av;
    }

    float s_raw = __fdiv_rn(b_amax, r_lat * g_s);
    if (s_raw < 0.0f) s_raw = 0.0f;
    if (s_raw > 448.0f) s_raw = 448.0f;
    __nv_fp8_e4m3 s_fp8_val(s_raw);
    float eff_s = static_cast<float>(s_fp8_val) * g_s;
    if (eff_s < 1e-12f) eff_s = 1e-12f;

    float y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = __fdiv_rn(xb[j], eff_s);
        if (v < -r_lat) v = -r_lat;
        if (v > r_lat) v = r_lat;
        y[j] = v;
    }

    float best_dist = 1e30f;
    float best_cand[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) best_cand[j] = 0.0f;

    for (int mask = 0; mask < 32; ++mask) {
        float f_arr[16];
        float u_arr[16];
        float cw_arr[16];
        int parity = 0;
        int idx_max = 0;
        float max_err = -1.0f;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int cw_bit = ((mask >> 0) & 1)
                       ^ (((mask >> 1) & 1) & ((j >> 0) & 1))
                       ^ (((mask >> 2) & 1) & ((j >> 1) & 1))
                       ^ (((mask >> 3) & 1) & ((j >> 2) & 1))
                       ^ (((mask >> 4) & 1) & ((j >> 3) & 1));
            float cw = (float)cw_bit;
            cw_arr[j] = cw;
            float u = (y[j] - cw) * 0.5f;
            u_arr[j] = u;
            float f = rintf(u);
            f_arr[j] = f;
            parity ^= ((int)f) & 1;
            float err = fabsf(u - f);
            if (err > max_err) {
                max_err = err;
                idx_max = j;
            }
        }
        if (parity != 0) {
            f_arr[idx_max] += (u_arr[idx_max] >= f_arr[idx_max]) ? 1.0f : -1.0f;
        }
        float dist = 0.0f;
        float cand[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float c = 2.0f * f_arr[j] + cw_arr[j];
            cand[j] = c;
            float d = y[j] - c;
            dist = fmaf(d, d, dist);
        }
        if (dist < best_dist) {
            best_dist = dist;
            #pragma unroll
            for (int j = 0; j < 16; ++j) best_cand[j] = cand[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        out_ptr[base + j] = best_cand[j] * eff_s;
        if (save_z) z_out_ptr[base + j] = best_cand[j];
    }
}
