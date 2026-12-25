// PKM 读值 kernels（块2专家PKM化保真验收，resident引擎用）。
// 键已 L2 归一 fp32 [N,2048]；值 fp32 [N,2048]。
// pkm_scores: sim[T,N] = mixed_norm[T,2048] @ keys[N,2048]^T（fp32 GEMM，64 lane/wg，GR行）。
// pkm_topk_w: 每 token 在 sim 行上取 top-k（k<=64），softmax(sharp*score) 权重。
// pkm_read: out[T,2048] = Σ_j w[t,j] * values[idx[t,j], :]。

#define PKM_GR 8

__kernel void pkm_norm(__global const float* x, __global float* y, const int T){
  // 行 L2 归一 [T,2048]；wg per token, 64 lanes
  int t = get_group_id(0);
  int lane = get_local_id(0);
  __global const float* xr = x + (long)t*2048;
  __local float red[64];
  float acc = 0.0f;
  for (int i = lane; i < 2048; i += 64){ float v = xr[i]; acc += v*v; }
  red[lane] = acc; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  float inv = rsqrt(red[0] + 1e-12f);
  for (int i = lane; i < 2048; i += 64) y[(long)t*2048 + i] = xr[i] * inv;
}

__kernel void pkm_scores(__global const float* Xn, __global const char4* Keys,
                         __global const float* Ksc, __global float* Sim,
                         const int T, const int N){
  // Sim[t, n] = (Xn[t,:] . Keys_int8[n,:]) * Ksc[n]；键 int8+行scale（源量化格式同数学）。
  int grp = get_group_id(0);
  int t = get_group_id(1);
  int lane = get_local_id(0);
  __local float4 xs4[512];
  __global const float4* x4 = (__global const float4*)(Xn + (long)t*2048);
  for (int i = lane; i < 512; i += 64) xs4[i] = x4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[PKM_GR];
  for (int r = 0; r < PKM_GR; ++r) acc[r] = 0.0f;
  int row0 = grp * PKM_GR;
  for (int i = lane; i < 512; i += 64){
    float4 xx = xs4[i];
    for (int r = 0; r < PKM_GR; ++r){
      int row = row0 + r; if (row >= N) row = N - 1;
      char4 q = Keys[(long)row*512 + i];
      acc[r] += xx.x*(float)q.x + xx.y*(float)q.y + xx.z*(float)q.z + xx.w*(float)q.w;
    }
  }
  __local float red[PKM_GR][64];
  for (int r = 0; r < PKM_GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < PKM_GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < PKM_GR && row0 + lane < N)
    Sim[(long)t*N + row0 + lane] = red[lane][0] * Ksc[row0 + lane];
}

__kernel void pkm_topk_w(__global const float* Sim, __global int* Idx,
                         __global float* W, const int T, const int N,
                         const int K, const float sharp){
  // 每 token 取 top-K（K<=256，串行 K 轮 argmax，256 lane 归约）；softmax(sharp*top) 权重。
  int t = get_group_id(0);
  int lane = get_local_id(0);   // 256 lanes
  __global const float* sc = Sim + (long)t*N;
  __local float red[256];
  __local int redi[256];
  __local float tops[256];
  __local int topi[256];
  // 每 lane 先求自己扫描段的候选（分段最大值 + 索引），再迭代排除已选。
  // 简化：K 轮全局 argmax；每轮 256 lane 扫 N/256 元素取段最大，再树归约。
  for (int r = 0; r < K; ++r){
    float bv = -1e30f; int bi = 0;
    for (int i = lane; i < N; i += 256){
      float v = sc[i];
      int tk = 0;
      for (int j = 0; j < r; ++j) if (topi[j] == i) tk = 1;
      if (tk) v = -1e30f;
      if (v > bv){ bv = v; bi = i; }
    }
    red[lane] = bv; redi[lane] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1){
      if (lane < s){
        if (red[lane+s] > red[lane]){ red[lane] = red[lane+s]; redi[lane] = redi[lane+s]; }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0){ tops[r] = red[0]; topi[r] = redi[0]; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // softmax(sharp * tops)
  if (lane == 0){
    float mx = tops[0];
    for (int j = 1; j < K; ++j) mx = fmax(mx, tops[j]);
    float sum = 0.0f;
    for (int j = 0; j < K; ++j){ tops[j] = exp(sharp*(tops[j]-mx)); sum += tops[j]; }
    float inv = 1.0f / sum;
    for (int j = 0; j < K; ++j){
      W[(long)t*K + j] = tops[j] * inv;
      Idx[(long)t*K + j] = topi[j];
    }
  }
}

__kernel void pkm_read(__global const float* Values, __global const int* Idx,
                       __global const float* W, __global float* Out,
                       const int T, const int K){
  // Out[t,:] = Σ_j W[t,j] Values[Idx[t,j],:]；wg=(256, T)
  int d = get_global_id(0);      // 0..2047
  int t = get_group_id(1);
  if (d >= 2048) return;
  float acc = 0.0f;
  for (int j = 0; j < K; ++j){
    int row = Idx[(long)t*K + j];
    acc += W[(long)t*K + j] * Values[(long)row*2048 + d];
  }
  Out[(long)t*2048 + d] = acc;
}