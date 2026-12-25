// ============================================================================
// kernels_resident.cl -- whole-step GPU residency for the compiled 35B chain.
// fp32 activations; int8 weights (per-row scale) consumed directly by GEMV
// kernels (fp32 dot, scale after reduction -- same math as dequant-then-matmul,
// only fp32 summation order differs). Reuses kernels.cl / kernels_ext.cl
// (atomic_add_f etc). New kernels are fusion/state glue only.
//
// Buffer conventions:
//  - Per-layer state (S/conv hist/KT/VT) lives in ONE big buffer per kind;
//    kernels take a float-element offset (int) for the layer slice.
//  - zall rows are [qkv 12288 | ba 64] = 12352 wide; gdn_conv reads the first
//    8192 cols with src_stride=12352, beta/eg reads cols 12288..12351.
//  - attn qkv rows are [q 8192 | k 512 | v 512] = 9216 wide.
// ============================================================================

#define GR 8

// ---------------------------------------------------------------------------
// int8 GEMV: y[N] = (Q[N,K] . x[K]) * sc[N]; 8 rows per 64-lane group.
// x staged in local float4 (K <= 8192, K%4==0). Guarded tail rows.
// ---------------------------------------------------------------------------
__kernel void gemv_i8(__global const float* x, __global const char4* Q,
                      __global const float* sc, __global float* y,
                      const int N, const int K4){
  int grp = get_group_id(0);
  int lane = get_local_id(0);
  __local float4 xs4[2048];
  __global const float4* x4 = (__global const float4*)x;
  for (int i = lane; i < K4; i += 64) xs4[i] = x4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  for (int i = lane; i < K4; i += 64){
    float4 xx = xs4[i];
    for (int r = 0; r < GR; ++r){
      int row = row0 + r; if (row >= N) row = N - 1;
      char4 q = Q[(long)row * K4 + i];
      acc[r] += xx.x*(float)q.x + xx.y*(float)q.y + xx.z*(float)q.z + xx.w*(float)q.w;
    }
  }
  __local float red[GR][64];
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR && row0 + lane < N)
    y[row0 + lane] = red[lane][0] * sc[row0 + lane];
}

// int8 GEMM prefill: Y[T,N] = (X[T,K] . Q[N,K]^T) * sc[N].
__kernel void gemm_i8(__global const float* X, __global const char4* Q,
                      __global const float* sc, __global float* Y,
                      const int T, const int N, const int K4){
  int grp = get_group_id(0);
  int t = get_group_id(1);
  int lane = get_local_id(0);
  __local float4 xs4[2048];
  __global const float4* x4 = (__global const float4*)(X + (long)t * K4 * 4);
  for (int i = lane; i < K4; i += 64) xs4[i] = x4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  for (int i = lane; i < K4; i += 64){
    float4 xx = xs4[i];
    for (int r = 0; r < GR; ++r){
      int row = row0 + r; if (row >= N) row = N - 1;
      char4 q = Q[(long)row * K4 + i];
      acc[r] += xx.x*(float)q.x + xx.y*(float)q.y + xx.z*(float)q.z + xx.w*(float)q.w;
    }
  }
  __local float red[GR][64];
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR && row0 + lane < N)
    Y[(long)t*N + row0 + lane] = red[lane][0] * sc[row0 + lane];
}

// dequant int8 rows to f32 (tests / optional paths).
__kernel void dequant_rows(__global const char* Q, __global const float* sc,
                           __global float* W, const int N, const int K){
  long i = get_global_id(0);
  long total = (long)N * K;
  if (i < total){
    int row = (int)(i / K);
    W[i] = (float)Q[i] * sc[row];
  }
}

// strided row copy: dst[T,dc] = src[T,ss] cols [c0, c0+dc).
__kernel void copy_cols(__global const float* src, __global float* dst,
                        const int T, const int ss, const int dc, const int c0){
  long i = get_global_id(0);
  if (i < (long)T*dc){
    int t = (int)(i / dc), c = (int)(i % dc);
    dst[i] = src[(long)t*ss + c0 + c];
  }
}

// ---------------------------------------------------------------------------
// HC norm: xn[T*4,2048] = rmsnorm(R rows) * gamma[4,2048]. wg per row, 256 lanes.
// ---------------------------------------------------------------------------
__kernel void hc_norm(__global const float* R, __global const float* gamma,
                      __global float* xn, const int T){
  int row = get_group_id(0);
  int lane = get_local_id(0);
  int s = row % 4;
  __global const float* r = R + (long)row * 2048;
  __global float* o = xn + (long)row * 2048;
  __global const float* g = gamma + (long)s * 2048;
  __local float red[256];
  float part = 0.0f;
  float vals[8];
  for (int j = 0; j < 8; ++j){
    int i = lane + j*256;
    vals[j] = r[i];
    part += vals[j]*vals[j];
  }
  red[lane] = part;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int st = 128; st > 0; st >>= 1){
    if (lane < st) red[lane] += red[lane+st];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float rs = rsqrt(red[0] / 2048.0f + 1e-6f);
  for (int j = 0; j < 8; ++j){
    int i = lane + j*256;
    o[i] = vals[j] * rs * g[i];
  }
}

// hc lo: lo[T,256] = silu(li[T,260][:, :256]/4)  (prefill staging)
__kernel void hc_lo(__global const float* li, __global float* lo, const int T){
  int i = get_global_id(0);
  if (i < T*256){
    int t = i / 256, j = i % 256;
    float v = li[t*260 + j] * 0.25f;
    lo[i] = v / (1.0f + exp(-v));
  }
}

// hc up GEMV decode with inline silu staging: gate[8192] = (silu(li[:256]/4) . Up^T)*sc
__kernel void hc_up(__global const float* li, __global const char4* Q,
                    __global const float* sc, __global float* gate){
  int grp = get_group_id(0);
  int lane = get_local_id(0);
  __local float xs[256];
  __local float red[GR][64];
  if (lane < 64){
    for (int j = 0; j < 4; ++j){
      int i = lane + j*64;
      float v = li[i] * 0.25f;
      xs[i] = v / (1.0f + exp(-v));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  for (int i = lane; i < 64; i += 64){
    float xx = xs[i*4], xy = xs[i*4+1], xz = xs[i*4+2], xw = xs[i*4+3];
    for (int r = 0; r < GR; ++r){
      char4 q = Q[(long)(row0 + r) * 64 + i];
      acc[r] += xx*(float)q.x + xy*(float)q.y + xz*(float)q.z + xw*(float)q.w;
    }
  }
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR)
    gate[row0 + lane] = red[lane][0] * sc[row0 + lane];
}

// hc_mix finish (decode): mixed[2048] = mean_s(xn*sig(gate)); inj[4] = li[256:260]/4.
__kernel void hc_mix_fin(__global const float* xn, __global const float* gate,
                         __global const float* li, __global float* mixed,
                         __global float* inj){
  int lane = get_local_id(0);
  if (lane < 4) inj[lane] = li[256 + lane] * 0.25f;
  for (int j = 0; j < 8; ++j){
    int d = lane + j*256;
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s){
      long base = (long)s*2048 + d;
      float g = gate[base];
      acc += xn[base] * (1.0f / (1.0f + exp(-g)));
    }
    mixed[d] = acc * 0.25f;
  }
}

// hc_mix finish prefill: mixed[T,2048], inj[T,4]; wg per token.
__kernel void hc_mix_fin_pf(__global const float* xn, __global const float* gate,
                            __global const float* li, __global float* mixed,
                            __global float* inj, const int T){
  int t = get_group_id(0);
  int lane = get_local_id(0);
  if (lane < 4) inj[t*4 + lane] = li[t*260 + 256 + lane] * 0.25f;
  for (int j = 0; j < 8; ++j){
    int d = lane + j*256;
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s){
      long base = (long)t*8192 + s*2048 + d;
      float g = gate[base];
      acc += xn[base] * (1.0f / (1.0f + exp(-g)));
    }
    mixed[(long)t*2048 + d] = acc * 0.25f;
  }
}

// hc_combine: R[T,4,2048] += 2*sig(inj[T,4]) * out[T,2048].
__kernel void hc_combine(__global float* R, __global const float* out,
                         __global const float* inj, const int T){
  long i = get_global_id(0);
  long total = (long)T * 8192;
  if (i < total){
    int t = (int)(i / 8192);
    int s = (int)((i % 8192) / 2048);
    int d = (int)(i % 2048);
    float g = 2.0f / (1.0f + exp(-inj[t*4 + s]));
    R[i] += g * out[(long)t*2048 + d];
  }
}

// ---------------------------------------------------------------------------
// GDN conv+silu (decode T=1). hist[3,8192] slice at float offset hoff.
// mix = zall[:, :8192] with row stride 12352. co[8192] output.
// In-place hist shift (same buffer read+write, lane owns channel c).
// ---------------------------------------------------------------------------
__kernel void gdn_conv(__global const float* zall, __global const float* convw,
                       __global float* co, __global float* hist, const int hoff){
  int c = get_group_id(0)*256 + get_local_id(0);
  if (c >= 8192) return;
  __global float* h = hist + hoff;
  float w0 = convw[c*4+0], w1 = convw[c*4+1], w2 = convw[c*4+2], w3 = convw[c*4+3];
  float m = zall[c];
  float acc = h[0*8192+c]*w0 + h[1*8192+c]*w1 + h[2*8192+c]*w2 + m*w3;
  h[0*8192+c] = h[1*8192+c];
  h[1*8192+c] = h[2*8192+c];
  h[2*8192+c] = m;
  co[c] = acc / (1.0f + exp(-acc));
}

// GDN conv+silu prefill: mix[T,8192] stride ss; hist updated from last 3 rows.
__kernel void gdn_conv_pf(__global const float* mix, __global const float* convw,
                          __global float* co, __global float* hist, const int hoff,
                          const int T, const int ss){
  int t = get_group_id(1);
  int c = get_group_id(0)*256 + get_local_id(0);
  if (c >= 8192) return;
  __global float* h = hist + hoff;
  float w0 = convw[c*4+0], w1 = convw[c*4+1], w2 = convw[c*4+2], w3 = convw[c*4+3];
  float v0 = (t >= 3) ? mix[(long)(t-3)*ss+c] : h[(t+0)*8192+c];
  float v1 = (t >= 2) ? mix[(long)(t-2)*ss+c] : h[(t+1)*8192+c];
  float v2 = (t >= 1) ? mix[(long)(t-1)*ss+c] : h[(t+2)*8192+c];
  float v3 = mix[(long)t*ss+c];
  float acc = v0*w0 + v1*w1 + v2*w2 + v3*w3;
  if (t == T-1){
    h[0*8192+c] = (T >= 3) ? mix[(long)(T-3)*ss+c] : h[(3-T)*8192+c];
    h[1*8192+c] = (T >= 2) ? mix[(long)(T-2)*ss+c] : h[(4-T)*8192+c];
    h[2*8192+c] = mix[(long)(T-1)*ss+c];
  }
  co[(long)t*8192 + c] = acc / (1.0f + exp(-acc));
}

// qk L2 norm: co[T,8192] -> qk[T,32,128]; heads 0..15 = q (cols 0..2047),
// heads 16..31 = k (cols 2048..4095). wg per (t,head), 128 lanes.
__kernel void gdn_qknorm(__global const float* co, __global float* qk, const int T){
  int t = get_group_id(1);
  int h = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[128];
  int src = (h < 16 ? 0 : 2048) + (h % 16) * 128;
  float x = co[(long)t*8192 + src + lane];
  red[lane] = x*x;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 64; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float inv = rsqrt(red[0] + 1e-6f);
  qk[((long)t*32 + h)*128 + lane] = x * inv;
}

// v copy: co[T,8192] cols 4096..8191 -> v[T,4096].
__kernel void gdn_vcopy(__global const float* co, __global float* v, const int T){
  long i = get_global_id(0);
  if (i < (long)T*4096){
    int t = (int)(i / 4096), j = (int)(i % 4096);
    v[i] = co[(long)t*8192 + 4096 + j];
  }
}

// beta/eg from zall ba cols [12288..12351], stride 12352.
__kernel void gdn_beta_eg(__global const float* zall, __global const float* dt,
                          __global const float* A, __global float* beta,
                          __global float* eg, const int T){
  int i = get_global_id(0);
  if (i < T*32){
    int t = i / 32, h = i % 32;
    float b = zall[(long)t*12352 + 12288 + h];
    float a = zall[(long)t*12352 + 12288 + 32 + h];
    beta[i] = 1.0f / (1.0f + exp(-b));
    float u = a + dt[h];
    float sp = (u > 20.0f) ? u : log(1.0f + exp(u));
    eg[i] = exp(sp * A[h]);
  }
}

// GDN recursive step decode: ALL 30 layers x 32 heads in ONE launch.
// S[30,32,128,128]; qk[32,128] (q heads 0..15, k heads 16..31); v/beta/eg[32].
// wg per (layer,head), 128 lanes; lane j owns column j.
// NOTE: layers run in PARALLEL here -- each layer's S is independent, and the
// per-layer inputs (qk/v/beta/eg) are staged per layer by the host loop? NO:
// this kernel is launched once per layer with that layer's qk/v/beta/eg and
// soff = layer_index*32*128*128. (30 launches, one per GDN layer.)
__kernel void gdn_step(__global float* S, __global const float* qk,
                       __global const float* v, __global const float* beta,
                       __global const float* eg, __global float* outs,
                       const int soff){
  int h = get_group_id(0);
  int j = get_local_id(0);
  int kh = h % 16;
  __local float kk[128], qq[128];
  kk[j] = qk[(16 + kh)*128 + j];
  qq[j] = qk[kh*128 + j];
  barrier(CLK_LOCAL_MEM_FENCE);
  float vj = v[h*128 + j];
  float e = eg[h], b = beta[h];
  __global float* Sh = S + soff + (long)h*128*128;
  float kv = 0.0f;
  for (int i = 0; i < 128; ++i){
    float s = Sh[i*128 + j] * e;
    Sh[i*128 + j] = s;
    kv += s * kk[i];
  }
  float delta = (vj - kv) * b;
  float o = 0.0f;
  for (int i = 0; i < 128; ++i){
    float s = Sh[i*128 + j] + kk[i] * delta;
    Sh[i*128 + j] = s;
    o += s * qq[i];
  }
  outs[h*128 + j] = o * 0.08838834764831845f;
}

// GDN prefill: sequential T inside kernel, wg per head, soff layer offset.
__kernel void gdn_seq(__global float* S, __global const float* qk,
                      __global const float* v, __global const float* beta,
                      __global const float* eg, __global float* outs,
                      const int T, const int soff){
  int h = get_group_id(0);
  int j = get_local_id(0);
  int kh = h % 16;
  __local float kk[128], qq[128];
  __global float* Sh = S + soff + (long)h*128*128;
  for (int t = 0; t < T; ++t){
    kk[j] = qk[((long)t*32 + 16 + kh)*128 + j];
    qq[j] = qk[((long)t*32 + kh)*128 + j];
    barrier(CLK_LOCAL_MEM_FENCE);
    float vj = v[((long)t*32 + h)*128 + j];
    float e = eg[t*32 + h], b = beta[t*32 + h];
    float kv = 0.0f;
    for (int i = 0; i < 128; ++i){
      float s = Sh[i*128 + j] * e;
      Sh[i*128 + j] = s;
      kv += s * kk[i];
    }
    float delta = (vj - kv) * b;
    float o = 0.0f;
    for (int i = 0; i < 128; ++i){
      float s = Sh[i*128 + j] + kk[i] * delta;
      Sh[i*128 + j] = s;
      o += s * qq[i];
    }
    outs[((long)t*32 + h)*128 + j] = o * 0.08838834764831845f;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// GDN output norm+gate: fin[T,4096] = rms(outs[T,32,128])*gamma[128]*sig(z)
// z = zall cols 8192..12287 (stride 12352). wg per (t,head), 128 lanes.
__kernel void gdn_normgate(__global const float* outs, __global const float* zall,
                           __global const float* gamma, __global float* fin,
                           const int T){
  int t = get_group_id(1);
  int h = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[128];
  long base = ((long)t*32 + h)*128;
  float x = outs[base + lane];
  red[lane] = x*x;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 64; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float rs = rsqrt(red[0] / 128.0f + 1e-6f);
  float zz = zall[(long)t*12352 + 8192 + h*128 + lane];
  fin[base + lane] = x * rs * gamma[lane] * (1.0f / (1.0f + exp(-zz)));
}

// ---------------------------------------------------------------------------
// Attention. qkv rows [q 8192 | k 512 | v 512] = 9216.
// qnorm+rope: wg per (t,head16), 256 lanes. cs/sn[T,32] host f64->f32.
// ---------------------------------------------------------------------------
__kernel void attn_qnorm_rope(__global const float* qkv, __global const float* gq,
                              __global const float* cs, __global const float* sn,
                              __global float* qn, const int T){
  int t = get_group_id(1);
  int h = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[256];
  __local float ys[256];
  float x = qkv[(long)t*9216 + h*512 + lane];
  red[lane] = x*x;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float rs = rsqrt(red[0] / 256.0f + 1e-6f);
  float y = x * rs * gq[lane];
  ys[lane] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 32){
    float c = cs[t*32 + lane], s = sn[t*32 + lane];
    float a = ys[lane], b = ys[lane+32];
    qn[((long)t*16 + h)*256 + lane] = a*c - b*s;
    qn[((long)t*16 + h)*256 + lane + 32] = a*s + b*c;
  } else if (lane >= 64){
    qn[((long)t*16 + h)*256 + lane] = y;
  }
}

__kernel void attn_knorm_rope(__global const float* qkv, __global const float* gk,
                              __global const float* cs, __global const float* sn,
                              __global float* kn, const int T){
  int t = get_group_id(1);
  int h = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[256];
  __local float ys[256];
  float x = qkv[(long)t*9216 + 8192 + h*256 + lane];
  red[lane] = x*x;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float rs = rsqrt(red[0] / 256.0f + 1e-6f);
  float y = x * rs * gk[lane];
  ys[lane] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < 32){
    float c = cs[t*32 + lane], s = sn[t*32 + lane];
    float a = ys[lane], b = ys[lane+32];
    kn[((long)t*2 + h)*256 + lane] = a*c - b*s;
    kn[((long)t*2 + h)*256 + lane + 32] = a*s + b*c;
  } else if (lane >= 64){
    kn[((long)t*2 + h)*256 + lane] = y;
  }
}

// v extract: qkv cols 8704..9215 -> vv[T,512].
__kernel void attn_vcopy(__global const float* qkv, __global float* vv, const int T){
  long i = get_global_id(0);
  if (i < (long)T*512){
    int t = (int)(i / 512), j = (int)(i % 512);
    vv[i] = qkv[(long)t*9216 + 8704 + j];
  }
}

// append kn/vv [T,2,256] into transposed KT/VT layer slices at position p0.
// koff/voff float offsets; cap row stride.
__kernel void kv_append(__global const float* kn, __global const float* vv,
                        __global float* KT, __global float* VT,
                        const int koff, const int voff,
                        const int T, const int p0, const int cap){
  int i = get_global_id(0);
  if (i < T*512){
    int t = i / 512, r = i % 512;
    int h = r / 256, d = r % 256;
    long dst = ((long)h*256 + d)*cap + p0 + t;
    KT[koff + dst] = kn[i];
    VT[voff + dst] = vv[i];
  }
}

// decode scores: q[16,256], KT layer slice; wg per (head, n-block64).
__kernel void attn_scores(__global const float* q, __global const float* KT,
                          __global float* scores, const int koff,
                          const int NK, const int cap){
  int h = get_group_id(0);
  int nb = get_group_id(1);
  int lane = get_local_id(0);
  int kvh = h / 8;
  int n = nb*64 + lane;
  __local float qs[256];
  for (int i = lane; i < 256; i += 64) qs[i] = q[h*256+i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (n < NK){
    float acc = 0.0f;
    __global const float* kt = KT + koff + (long)kvh*256*cap + n;
    for (int i = 0; i < 256; ++i) acc += qs[i] * kt[(long)i*cap];
    scores[h*NK + n] = acc * 0.0625f;
  }
}

__kernel void attn_probs(__global const float* scores, __global float* probs,
                         const int NK){
  int h = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[256];
  float m = -1e30f;
  for (int n = lane; n < NK; n += 256) m = fmax(m, scores[h*NK+n]);
  red[lane] = m; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] = fmax(red[lane], red[lane+s]); barrier(CLK_LOCAL_MEM_FENCE); }
  float mx = red[0];
  float sum = 0.0f;
  for (int n = lane; n < NK; n += 256) sum += exp(scores[h*NK+n] - mx);
  red[lane] = sum; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  float inv = 1.0f / red[0];
  for (int n = lane; n < NK; n += 256) probs[h*NK+n] = exp(scores[h*NK+n] - mx) * inv;
}

__kernel void attn_av(__global const float* probs, __global const float* VT,
                      __global float* out, const int voff,
                      const int NK, const int cap){
  int h = get_group_id(0);
  int i = get_group_id(1);
  int lane = get_local_id(0);
  int kvh = h / 8;
  float acc = 0.0f;
  __global const float* v = VT + voff + ((long)kvh*256 + i)*cap;
  __global const float* p = probs + h*NK;
  for (int n = lane; n < NK; n += 64) acc += p[n] * v[n];
  __local float red[64];
  red[lane] = acc; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  if (lane == 0) out[h*256+i] = red[0];
}

// attn gate: gated[T,4096] = out[T,16,256] * sig(qkv gate cols h*512+256+d).
__kernel void attn_gate(__global const float* out, __global const float* qkv,
                        __global float* gated, const int T){
  long i = get_global_id(0);
  if (i < (long)T*4096){
    int t = (int)(i / 4096), r = (int)(i % 4096);
    int h = r / 256, d = r % 256;
    float g = qkv[(long)t*9216 + h*512 + 256 + d];
    gated[i] = out[i] * (1.0f / (1.0f + exp(-g)));
  }
}

// prefill scores with causal mask: q[T,16,256]; scores[T,16,NK], NK=p0+T.
__kernel void attn_scores_pf(__global const float* q, __global const float* KT,
                             __global float* scores, const int koff,
                             const int T, const int p0,
                             const int NK, const int cap){
  int h = get_group_id(0);
  int nb = get_group_id(1);
  int t = get_group_id(2);
  int lane = get_local_id(0);
  int kvh = h / 8;
  int n = nb*64 + lane;
  __local float qs[256];
  for (int i = lane; i < 256; i += 64) qs[i] = q[((long)t*16 + h)*256+i];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (n < NK){
    float acc;
    if (n > p0 + t){
      acc = -1e30f;
    } else {
      acc = 0.0f;
      __global const float* kt = KT + koff + (long)kvh*256*cap + n;
      for (int i = 0; i < 256; ++i) acc += qs[i] * kt[(long)i*cap];
      acc *= 0.0625f;
    }
    scores[((long)t*16 + h)*NK + n] = acc;
  }
}

__kernel void attn_probs_pf(__global const float* scores, __global float* probs,
                            const int T, const int NK){
  int h = get_group_id(0);
  int t = get_group_id(1);
  int lane = get_local_id(0);
  __global const float* sc = scores + ((long)t*16 + h)*NK;
  __global float* pr = probs + ((long)t*16 + h)*NK;
  __local float red[256];
  float m = -1e30f;
  for (int n = lane; n < NK; n += 256) m = fmax(m, sc[n]);
  red[lane] = m; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] = fmax(red[lane], red[lane+s]); barrier(CLK_LOCAL_MEM_FENCE); }
  float mx = red[0];
  float sum = 0.0f;
  for (int n = lane; n < NK; n += 256) sum += exp(sc[n] - mx);
  red[lane] = sum; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  float inv = 1.0f / red[0];
  for (int n = lane; n < NK; n += 256) pr[n] = exp(sc[n] - mx) * inv;
}

__kernel void attn_av_pf(__global const float* probs, __global const float* VT,
                         __global float* out, const int voff,
                         const int T, const int NK, const int cap){
  int h = get_group_id(0);
  int i = get_group_id(1);
  int t = get_group_id(2);
  int lane = get_local_id(0);
  int kvh = h / 8;
  float acc = 0.0f;
  __global const float* v = VT + voff + ((long)kvh*256 + i)*cap;
  __global const float* p = probs + ((long)t*16 + h)*NK;
  for (int n = lane; n < NK; n += 64) acc += p[n] * v[n];
  __local float red[64];
  red[lane] = acc; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  if (lane == 0) out[((long)t*16 + h)*256+i] = red[0];
}

// ---------------------------------------------------------------------------
// MoE decode. Router GEMV (gemv_i8) -> moe_route -> slot LRU (host) ->
// moe_gate_up / silu_mul8 / moe_down (slot indexed) + shared expert.
// ---------------------------------------------------------------------------
// top8 + softmax renorm: scores[T,256] -> idx[T,8], w[T,8]. wg per token.
__kernel void moe_route(__global const float* scores, __global int* idx,
                        __global float* w, const int T){
  int t = get_group_id(0);
  int lane = get_local_id(0);
  __global const float* sc = scores + (long)t*256;
  __local float vals[256];
  __local int taken[8];
  __local float red[256];
  __local int redi[256];
  __local float wtmp[8];
  vals[lane] = sc[lane];
  if (lane < 8) taken[lane] = -1;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = 0; r < 8; ++r){
    float v = vals[lane];
    int tk = 0;
    for (int j = 0; j < r; ++j) if (taken[j] == lane) tk = 1;
    if (tk) v = -1e30f;
    red[lane] = v; redi[lane] = lane;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1){
      if (lane < s){
        if (red[lane+s] > red[lane]){ red[lane] = red[lane+s]; redi[lane] = redi[lane+s]; }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0){ taken[r] = redi[0]; idx[t*8 + r] = redi[0]; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  float m = vals[lane];
  red[lane] = m; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] = fmax(red[lane], red[lane+s]); barrier(CLK_LOCAL_MEM_FENCE); }
  float mx = red[0];
  float e = exp(sc[lane] - mx);
  red[lane] = e; barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1){ if (lane < s) red[lane] += red[lane+s]; barrier(CLK_LOCAL_MEM_FENCE); }
  float inv = 1.0f / red[0];
  if (lane < 8){
    wtmp[lane] = exp(sc[idx[t*8 + lane]] - mx) * inv;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0){
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) sum += wtmp[j];
    for (int j = 0; j < 8; ++j) w[t*8 + j] = wtmp[j] / sum;
  }
}

// slot-indexed gate+up GEMV: hout[E,1024]. Qgu[NS,1024,2048], sgu[NS,1024].
__kernel void moe_gate_up(__global const float* x, __global const char4* Qgu,
                          __global const float* sgu, __global const int* slot_ids,
                          __global float* hout, const int E){
  int e = get_group_id(1);
  int grp = get_group_id(0);
  int lane = get_local_id(0);
  int slot = slot_ids[e];
  __local float4 xs4[512];
  __local float red[GR][64];
  __global const float4* x4 = (__global const float4*)x;
  for (int i = lane; i < 512; i += 64) xs4[i] = x4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  __global const char4* Q = Qgu + (long)slot * 1024 * 512;
  for (int i = lane; i < 512; i += 64){
    float4 xx = xs4[i];
    for (int r = 0; r < GR; ++r){
      char4 q = Q[(long)(row0 + r) * 512 + i];
      acc[r] += xx.x*(float)q.x + xx.y*(float)q.y + xx.z*(float)q.z + xx.w*(float)q.w;
    }
  }
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR){
    int row = row0 + lane;
    hout[(long)e*1024 + row] = red[lane][0] * sgu[(long)slot*1024 + row];
  }
}

__kernel void silu_mul8(__global const float* gu, __global float* h, const int E){
  int i = get_global_id(0);
  if (i < E*512){
    int e = i / 512, j = i % 512;
    float g = gu[(long)e*1024 + j], u = gu[(long)e*1024 + 512 + j];
    h[i] = (g / (1.0f + exp(-g))) * u;
  }
}

// slot-indexed down GEMV + weighted atomic accumulate into out[2048].
__kernel void moe_down(__global const float* h, __global const char4* Qd,
                       __global const float* sd, __global const float* w,
                       __global const int* slot_ids,
                       __global float* out, const int E){
  int e = get_group_id(1);
  int grp = get_group_id(0);
  int lane = get_local_id(0);
  int slot = slot_ids[e];
  __local float4 hs4[128];
  __local float red[GR][64];
  __global const float4* h4 = (__global const float4*)(h + (long)e*512);
  for (int i = lane; i < 128; i += 64) hs4[i] = h4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  __global const char4* Q = Qd + (long)slot * 2048 * 128;
  for (int i = lane; i < 128; i += 64){
    float4 hh = hs4[i];
    for (int r = 0; r < GR; ++r){
      char4 q = Q[(long)(row0 + r) * 128 + i];
      acc[r] += hh.x*(float)q.x + hh.y*(float)q.y + hh.z*(float)q.z + hh.w*(float)q.w;
    }
  }
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR){
    int row = row0 + lane;
    atomic_add_f(&out[row], w[e] * red[lane][0] * sd[(long)slot*2048 + row]);
  }
}

// shared expert silu_mul (decode): gu[1024] -> h[512].
__kernel void silu_mul1(__global const float* gu, __global float* h){
  int i = get_global_id(0);
  if (i < 512){
    float g = gu[i], u = gu[512 + i];
    h[i] = (g / (1.0f + exp(-g))) * u;
  }
}

// moe final decode: out = routed + sh*sig(gi_dot); gi_dot from gemv on gi row.
__kernel void moe_fin(__global const float* routed, __global const float* sh,
                      __global const float* gi_dot, __global float* out){
  int i = get_global_id(0);
  if (i < 2048){
    float g = 1.0f / (1.0f + exp(-gi_dot[0]));
    out[i] = routed[i] + sh[i] * g;
  }
}

__kernel void zero_f(__global float* y, const int n){
  int i = get_global_id(0);
  if (i < n) y[i] = 0.0f;
}

// dot2048 decode: y[0] = x[2048] . g[2048]; one wg 64 lanes.
__kernel void dot2048(__global const float* x, __global const float* g,
                      __global float* y){
  int lane = get_local_id(0);
  __local float red[64];
  float acc = 0.0f;
  for (int i = lane; i < 2048; i += 64) acc += x[i] * g[i];
  red[lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0) y[0] = red[0];
}

// dot2048 prefill: y[T] rows; wg per token, 64 lanes.
__kernel void dot2048_pf(__global const float* x, __global const float* g,
                         __global float* y, const int T){
  int t = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[64];
  float acc = 0.0f;
  __global const float* xr = x + (long)t*2048;
  for (int i = lane; i < 2048; i += 64) acc += xr[i] * g[i];
  red[lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) red[lane] += red[lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0) y[t] = red[0];
}

// shared expert silu_mul prefill: gu[T,1024] -> h[T,512].
__kernel void silu_mul_pf1(__global const float* gu, __global float* h, const int T){
  int i = get_global_id(0);
  if (i < T*512){
    int t = i / 512, j = i % 512;
    float g = gu[(long)t*1024 + j], u = gu[(long)t*1024 + 512 + j];
    h[i] = (g / (1.0f + exp(-g))) * u;
  }
}

// moe final prefill: out[T,2048] = routed + sh*sig(gi_dot[T]).
__kernel void moe_fin_pf(__global const float* routed, __global const float* sh,
                         __global const float* gi_dot, __global float* out,
                         const int T){
  long i = get_global_id(0);
  if (i < (long)T*2048){
    int t = (int)(i / 2048);
    float g = 1.0f / (1.0f + exp(-gi_dot[t]));
    out[i] = routed[i] + sh[i] * g;
  }
}

// ---------------------------------------------------------------------------
// MoE prefill: per-token top8 (moe_route T), host groups unique experts,
// slot LRU upload, then per-slot batched GEMM over that expert's token rows.
// Gather rows: XE[E,T,2048] built by gather kernel from mixed[T,2048] using
// per-expert row lists (host uploads row_idx[E*T] + counts[E]).
// Simpler dense variant: for each unique expert e with token list, launch
// gemm over gathered rows. Gather kernel:
//   xe[e, j, :] = mixed[row_idx[e,j], :]  (j < cnt[e])
// ---------------------------------------------------------------------------
__kernel void moe_gather(__global const float* mixed, __global const int* row_idx,
                         __global const int* cnt, __global float* xe,
                         const int Tmax, const int E){
  int e = get_group_id(1);
  int j = get_group_id(0);
  int lane = get_local_id(0);
  if (j >= cnt[e]) return;
  int t = row_idx[e*Tmax + j];
  for (int d = lane; d < 2048; d += 256)
    xe[((long)e*Tmax + j)*2048 + d] = mixed[(long)t*2048 + d];
}

// per-slot gate+up GEMM: xe[E,Tmax,2048] -> gu[E,Tmax,1024] (rows j<cnt[e]).
__kernel void moe_gate_up_pf(__global const float* xe, __global const char4* Qgu,
                             __global const float* sgu, __global const int* slot_ids,
                             __global const int* cnt, __global float* gu,
                             const int Tmax, const int E){
  int grp = get_group_id(0);
  int ej = get_group_id(1);
  int e = ej / Tmax;
  int j = ej % Tmax;
  int lane = get_local_id(0);
  if (j >= cnt[e]) return;
  int slot = slot_ids[e];
  __local float4 xs4[512];
  __local float red[GR][64];
  __global const float4* x4 = (__global const float4*)(xe + ((long)e*Tmax + j)*2048);
  for (int i = lane; i < 512; i += 64) xs4[i] = x4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  __global const char4* Q = Qgu + (long)slot * 1024 * 512;
  for (int i = lane; i < 512; i += 64){
    float4 xx = xs4[i];
    for (int r = 0; r < GR; ++r){
      char4 q = Q[(long)(row0 + r) * 512 + i];
      acc[r] += xx.x*(float)q.x + xx.y*(float)q.y + xx.z*(float)q.z + xx.w*(float)q.w;
    }
  }
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR){
    int row = row0 + lane;
    gu[((long)e*Tmax + j)*1024 + row] = red[lane][0] * sgu[(long)slot*1024 + row];
  }
}

__kernel void silu_mul_pf(__global const float* gu, __global float* h,
                          __global const int* cnt, const int Tmax, const int E){
  int e = get_group_id(1);
  int j = get_group_id(0);
  int lane = get_local_id(0);
  if (j >= cnt[e]) return;
  long base = ((long)e*Tmax + j)*1024;
  for (int d = lane; d < 512; d += 256){
    float g = gu[base + d], u = gu[base + 512 + d];
    h[((long)e*Tmax + j)*512 + d] = (g / (1.0f + exp(-g))) * u;
  }
}

__kernel void moe_down_pf(__global const float* h, __global const char4* Qd,
                          __global const float* sd, __global const int* slot_ids,
                          __global const int* cnt, __global float* yd,
                          const int Tmax, const int E){
  int grp = get_group_id(0);
  int ej = get_group_id(1);
  int e = ej / Tmax;
  int j = ej % Tmax;
  int lane = get_local_id(0);
  if (j >= cnt[e]) return;
  int slot = slot_ids[e];
  __local float4 hs4[128];
  __local float red[GR][64];
  __global const float4* h4 = (__global const float4*)(h + ((long)e*Tmax + j)*512);
  for (int i = lane; i < 128; i += 64) hs4[i] = h4[i];
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[GR];
  for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
  int row0 = grp * GR;
  __global const char4* Q = Qd + (long)slot * 2048 * 128;
  for (int i = lane; i < 128; i += 64){
    float4 hh = hs4[i];
    for (int r = 0; r < GR; ++r){
      char4 q = Q[(long)(row0 + r) * 128 + i];
      acc[r] += hh.x*(float)q.x + hh.y*(float)q.y + hh.z*(float)q.z + hh.w*(float)q.w;
    }
  }
  for (int r = 0; r < GR; ++r) red[r][lane] = acc[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1){
    if (lane < s) for (int r = 0; r < GR; ++r) red[r][lane] += red[r][lane+s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < GR){
    int row = row0 + lane;
    yd[((long)e*Tmax + j)*2048 + row] = red[lane][0] * sd[(long)slot*2048 + row];
  }
}

// scatter-add: out[T,2048] = sum_e w[e,j]*yd[e,j,:] where row_idx[e,j]==t.
// wg per (t, dim-block); each lane scans all E*Tmax entries (E<=256, Tmax<=64
// => 16k scans per dim too slow). Instead: atomic add from expert side.
__kernel void moe_scatter_pf(__global const float* yd, __global const float* w,
                             __global const int* row_idx, __global const int* cnt,
                             __global float* out, const int Tmax, const int E){
  int e = get_group_id(1);
  int j = get_group_id(0);
  int lane = get_local_id(0);
  if (j >= cnt[e]) return;
  int t = row_idx[e*Tmax + j];
  float ww = w[(long)e*Tmax + j];
  for (int d = lane; d < 2048; d += 256)
    atomic_add_f(&out[(long)t*2048 + d], ww * yd[((long)e*Tmax + j)*2048 + d]);
}

// ---------------------------------------------------------------------------
// PLE (layer 1).
// ---------------------------------------------------------------------------
__kernel void ple_gate(__global const float* kn, __global const float* qn,
                       __global float* gate, const int T){
  int t = get_group_id(1);
  int s = get_group_id(0);
  int lane = get_local_id(0);
  __local float red[256];
  long base = ((long)t*4 + s)*2048;
  float part = 0.0f;
  for (int j = 0; j < 8; ++j){
    int i = lane + j*256;
    part += kn[base+i] * qn[base+i];
  }
  red[lane] = part; barrier(CLK_LOCAL_MEM_FENCE);
  for (int st = 128; st > 0; st >>= 1){
    if (lane < st) red[lane] += red[lane+st];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0){
    float sc = red[0] * 0.02209708691f;
    float a = fabs(sc);
    float r = sqrt(fmax(a, 1e-6f));
    float sg = (sc > 0.0f) ? r : ((sc < 0.0f) ? -r : 0.0f);
    gate[(long)t*4 + s] = 1.0f / (1.0f + exp(-sg));
  }
}

__kernel void ple_gated(__global const float* val, __global const float* gate,
                        __global float* gated, const int T){
  long i = get_global_id(0);
  if (i < (long)T*8192){
    int t = (int)(i / 8192), s = (int)((i % 8192) / 2048), d = (int)(i % 2048);
    gated[i] = val[(long)t*2048 + d] * gate[t*4 + s];
  }
}

// PLE dilated conv decode (T=1): hist[9,8192] at poff; normed[8192];
// R[8192] += gated + silu(co). Lags 9,6,3,0 -> hist rows 0,3,6 + normed.
// After one token hist shifts by 1: new hist = old[1..8] + normed.
__kernel void ple_conv(__global const float* normed, __global const float* convw,
                       __global const float* gated, __global float* R,
                       __global float* hist, const int poff){
  int c = get_group_id(0)*256 + get_local_id(0);
  if (c >= 8192) return;
  __global float* h = hist + poff;
  float acc = h[0*8192+c]*convw[c*4+0] + h[3*8192+c]*convw[c*4+1]
            + h[6*8192+c]*convw[c*4+2] + normed[c]*convw[c*4+3];
  for (int r = 0; r < 8; ++r) h[r*8192+c] = h[(r+1)*8192+c];
  h[8*8192+c] = normed[c];
  float s = acc / (1.0f + exp(-acc));
  R[c] += gated[c] + s;
}

// PLE conv prefill: hist shift by T at end.
__kernel void ple_conv_pf(__global const float* normed, __global const float* convw,
                          __global const float* gated, __global float* R,
                          __global float* hist, const int poff, const int T){
  int t = get_group_id(1);
  int c = get_group_id(0)*256 + get_local_id(0);
  if (c >= 8192) return;
  __global float* h = hist + poff;
  float acc = 0.0f;
  for (int k = 0; k < 4; ++k){
    int lag = (3-k)*3;
    int src_t = t - lag;
    float v = (src_t >= 0) ? normed[(long)src_t*8192 + c]
                           : h[(9 + src_t)*8192 + c];
    acc += v * convw[c*4 + k];
  }
  if (t == T-1){
    for (int r = 0; r < 9; ++r){
      int src_t = T - 9 + r;
      h[r*8192+c] = (src_t >= 0) ? normed[(long)src_t*8192 + c]
                                 : h[(9 + src_t)*8192 + c];
    }
  }
  float s = acc / (1.0f + exp(-acc));
  long idx = (long)t*8192 + c;
  R[idx] += gated[idx] + s;
}

// ---------------------------------------------------------------------------
// output head
// ---------------------------------------------------------------------------
__kernel void out_lo(__global const float* li, __global float* lo, const int T){
  int i = get_global_id(0);
  if (i < T*256){
    float v = li[i] * 0.25f;
    lo[i] = v / (1.0f + exp(-v));
  }
}

__kernel void out_fin(__global const float* xn, __global const float* gate,
                      __global float* rn, const int T){
  int t = get_group_id(0);
  int lane = get_local_id(0);
  for (int j = 0; j < 8; ++j){
    int d = lane + j*256;
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s){
      long base = (long)t*8192 + s*2048 + d;
      float g = gate[base];
      acc += xn[base] * (1.0f / (1.0f + exp(-g)));
    }
    rn[(long)t*2048 + d] = acc * 0.25f;
  }
}

// embedding gather int8: emb[T,2048]; wg per token, 256 lanes.
__kernel void emb_i8(__global const char* Q, __global const float* sc,
                     __global const int* idx, __global float* emb, const int T){
  int t = get_group_id(0);
  int lane = get_local_id(0);
  int id = idx[t];
  __global const char* row = Q + (long)id*2048;
  float s = sc[id];
  for (int j = 0; j < 8; ++j){
    int d = lane + j*256;
    emb[(long)t*2048 + d] = (float)row[d] * s;
  }
}

// hc_init: R[T,4,2048] = emb broadcast.
__kernel void hc_init(__global const float* emb, __global float* R, const int T){
  long i = get_global_id(0);
  if (i < (long)T*8192){
    int t = (int)(i / 8192), d = (int)(i % 2048);
    R[i] = emb[(long)t*2048 + d];
  }
}