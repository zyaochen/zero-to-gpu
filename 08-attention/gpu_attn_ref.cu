/*
 * FlashAttention CUDA 内核参考框架（教学用）
 *
 * 本文件是代码框架，未在本仓库真卡复测，公开实测参考来自原论文 [1]-[4]。
 * 环境需求：NVIDIA CUDA Compute Capability 8.0+（A100 / H100 / B200），CUDA 12.0+
 *
 * 核心思路（Dao et al. 2022 / Dao 2023）：
 *   - 外层 block：处理一个 Q 块（BLOCK_M, d），输出 O 驻留片上最后只写回 HBM 一次
 *   - 内层循环：扫 K/V 块（BLOCK_N, d），逐块更新在线 softmax 状态
 *   - 在线 softmax：m（行最大）、l（行和），换块时用 exp(m_old - m_new) 重缩放旧累积值
 *
 * 参考论文与公开实测：
 *   [1] Dao et al. (2022) "FlashAttention" (arXiv:2205.14135): IO Θ(N²d²/M)
 *   [2] Milakov & Gimelshein (2019) "Online normalizer calculation for softmax"
 *   [3] Dao (2023) "FlashAttention-2" (arXiv:2307.08691): A100 50%-73%，H100 ~35%
 *   [4] Shah et al. (2024) "FlashAttention-3" (arXiv:2407.08608): H100 FP16 740 TFLOPs/s (75%)
 */

#include <cuda.h>
#include <cuda_bf16.h>
#include <float.h>

/* 块配置 */
#define BLOCK_M 128   /* Q 块行数 */
#define BLOCK_N 128   /* K/V 块行数 */
#define BLOCK_D 64    /* 头维度 */
#define WARP_SIZE 32

/* 共享内存预算（H100 单 block 动态 opt-in 上限 227 KiB；A100 163 KiB；静态默认 48 KiB）：
 *   smem_Q: 128 × 64 × 2 B (BF16)  = 16 KiB
 *   smem_K: 128 × 64 × 2 B (BF16)  = 16 KiB
 *   smem_V: 128 × 64 × 2 B (BF16)  = 16 KiB
 *   smem_S: 128 × 128 × 4 B (FP32) = 64 KiB
 *   总计 = 112 KiB（超过 48 KiB 静态默认，启动前需 cudaFuncSetAttribute 申请 opt-in）
 */

extern "C" __global__ void flash_attn_fwd(
    const __nv_bfloat16 *Q,      /* (batch × heads × seq_len, d) */
    const __nv_bfloat16 *K,      /* (batch × heads × seq_len, d) */
    const __nv_bfloat16 *V,      /* (batch × heads × seq_len, d) */
    __nv_bfloat16 *O,            /* (batch × heads × seq_len, d) 输出 */
    int seqlen,                  /* 序列长度 N */
    int d) {                     /* 头维度 */

    /* 声明动态共享内存缓冲 */
    extern __shared__ uint8_t smem[];

    __nv_bfloat16 *smem_Q = (__nv_bfloat16 *)smem;
    __nv_bfloat16 *smem_K = smem_Q + BLOCK_M * BLOCK_D;
    __nv_bfloat16 *smem_V = smem_K + BLOCK_N * BLOCK_D;
    float *smem_S = (float *)(smem_V + BLOCK_N * BLOCK_D);

    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;

    int q_row_start = bid * BLOCK_M;
    int q_row = q_row_start + warp_id;

    if (q_row >= seqlen) return;

    float m = -FLT_MAX;
    float l = 0.0f;
    float O_row[BLOCK_D];

    #pragma unroll
    for (int j = 0; j < BLOCK_D; j++) {
        O_row[j] = 0.0f;
    }

    for (int k_block_start = 0; k_block_start < seqlen; k_block_start += BLOCK_N) {
        int k_len = min(BLOCK_N, seqlen - k_block_start);

        /* 计算 S = Q[q_row] @ K.T (1, k_len)（教学框架省略加载与向量点乘细节） */
        float s_row[BLOCK_N];
        #pragma unroll
        for (int k_col = 0; k_col < k_len; k_col++) {
            s_row[k_col] = 0.0f;
        }

        float m_new = m;
        #pragma unroll
        for (int k_col = 0; k_col < k_len; k_col++) {
            m_new = fmaxf(m_new, s_row[k_col]);
        }

        float scale = expf(m - m_new);
        l *= scale;
        #pragma unroll
        for (int j = 0; j < BLOCK_D; j++) {
            O_row[j] *= scale;
        }

        float sum_row = 0.0f;
        #pragma unroll
        for (int k_col = 0; k_col < k_len; k_col++) {
            float exp_s = expf(s_row[k_col] - m_new);
            sum_row += exp_s;
        }

        l += sum_row;
        m = m_new;
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < BLOCK_D; j++) {
        O_row[j] /= l;
    }

    if (q_row < seqlen) {
        #pragma unroll
        for (int j = 0; j < BLOCK_D; j++) {
            O[q_row * d + j] = __float2bfloat16(O_row[j]);
        }
    }
}

/*
 * 启动配置示例（总动态共享内存 112 KiB，需先 opt-in）：
 *   size_t smem_size = (BLOCK_M + BLOCK_N + BLOCK_N) * BLOCK_D * sizeof(__nv_bfloat16)
 *                    + BLOCK_M * BLOCK_N * sizeof(float);  // 114,688 B = 112 KiB
 *   cudaFuncSetAttribute(flash_attn_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
 *   flash_attn_fwd<<<grid, block, smem_size>>>(Q, K, V, O, seqlen, d);
 */
