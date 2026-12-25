// 16x16 分块矩阵乘 C[M,N]=A[M,K]·B[K,N]；边界补零，任意尺寸可用。
#define TS 16
__kernel void mm_tiled(__global const float* A, __global const float* B, __global float* C,
                       const int M, const int N, const int K) {
    __local float As[TS][TS], Bs[TS][TS];
    int lr = get_local_id(1), lc = get_local_id(0);
    int gr = get_global_id(1), gc = get_global_id(0);
    float acc = 0.0f;
    for (int t = 0; t < (K + TS - 1) / TS; ++t) {
        As[lr][lc] = (gr < M && t * TS + lc < K) ? A[gr * K + t * TS + lc] : 0.0f;
        Bs[lr][lc] = (t * TS + lr < K && gc < N) ? B[(t * TS + lr) * N + gc] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = 0; i < TS; ++i) acc += As[lr][i] * Bs[i][lc];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (gr < M && gc < N) C[gr * N + gc] = acc;
}
// out[N,M] = in[M,N]
__kernel void transpose(__global const float* in, __global float* out, const int M, const int N) {
    int n = get_global_id(0), m = get_global_id(1);
    if (m < M && n < N) out[n * M + m] = in[m * N + n];
}

// ---- 逐元素算子（正/反向）----
__kernel void ew_silu(__global const float* x, __global float* y, const int n){int i=get_global_id(0);if(i<n){float v=x[i];y[i]=v/(1.0f+exp(-v));}}
__kernel void ew_silu_g(__global const float* x,__global const float* dy,__global float* dx,const int n){int i=get_global_id(0);if(i<n){float v=x[i];float s=1.0f/(1.0f+exp(-v));dx[i]=dy[i]*s*(1.0f+v*(1.0f-s));}}
__kernel void ew_exp(__global const float* x,__global float* y,const int n){int i=get_global_id(0);if(i<n)y[i]=exp(x[i]);}
__kernel void ew_exp_g(__global const float* y,__global const float* dy,__global float* dx,const int n){int i=get_global_id(0);if(i<n)dx[i]=dy[i]*y[i];}
__kernel void ew_add(__global const float* a,__global const float* b,__global float* y,const int n){int i=get_global_id(0);if(i<n)y[i]=a[i]+b[i];}
__kernel void ew_mul(__global const float* a,__global const float* b,__global float* y,const int n){int i=get_global_id(0);if(i<n)y[i]=a[i]*b[i];}
__kernel void ew_mul_g(__global const float* a,__global const float* b,__global const float* dy,__global float* da,__global float* db,const int n){int i=get_global_id(0);if(i<n){da[i]=dy[i]*b[i];db[i]=dy[i]*a[i];}}
// ---- RMSNorm：y = x / sqrt(mean(x^2)+eps) * w ----
__kernel void rmsnorm(__global const float* x,__global const float* w,__global float* y,__global float* rstd,const int D,const float eps){
  int r=get_global_id(0); float s=0.0f;
  for(int i=0;i<D;++i){float v=x[r*D+i];s+=v*v;}
  float rs=rsqrt(s/D+eps); rstd[r]=rs;
  for(int i=0;i<D;++i)y[r*D+i]=x[r*D+i]*rs*w[i];
}
// ---- softmax（按行）----
__kernel void softmax(__global const float* x,__global float* y,const int D){
  int r=get_global_id(0); float m=-1e30f;
  for(int i=0;i<D;++i)m=fmax(m,x[r*D+i]);
  float s=0.0f; for(int i=0;i<D;++i){y[r*D+i]=exp(x[r*D+i]-m);s+=y[r*D+i];}
  for(int i=0;i<D;++i)y[r*D+i]/=s;
}
// ---- 前代法解 (I-A)·T=I，A 严格下三角；稳定，不用幂零乘积 ----
__kernel void solve_tri(__global const float* A,__global float* T,const int C){
  int col=get_global_id(0); // 解第 col 列
  for(int i=0;i<C;++i){
    float acc = (i==col)?1.0f:0.0f;
    for(int j=0;j<i;++j) acc += A[i*C+j]*T[j*C+col];
    T[i*C+col]=acc; // (I-A)T=I → T[i]=rhs+sum_{j<i}A[i,j]T[j]
  }
}
// ---- sigmoid（正/反向）----
__kernel void ew_sigmoid(__global const float* x,__global float* y,const int n){int i=get_global_id(0);if(i<n)y[i]=1.0f/(1.0f+exp(-x[i]));}
__kernel void ew_sigmoid_g(__global const float* y,__global const float* dy,__global float* dx,const int n){int i=get_global_id(0);if(i<n)dx[i]=dy[i]*y[i]*(1.0f-y[i]);}
// ---- RMSNorm 反向：dx = rstd*w*dy − (Σ dy*w*x)*rstd^3*x/D；dw 按列累加 ----
__kernel void rmsnorm_bwd(__global const float* x,__global const float* w,__global const float* dy,__global const float* rstd,__global float* dx,const int D){
  int r=get_global_id(0); float rs=rstd[r]; float c=0.0f;
  for(int i=0;i<D;++i)c+=dy[r*D+i]*w[i]*x[r*D+i];
  float k=rs*rs*rs/D;
  for(int i=0;i<D;++i)dx[r*D+i]=rs*w[i]*dy[r*D+i]-c*k*x[r*D+i];
}
__kernel void rmsnorm_dw(__global const float* dy,__global const float* x,__global const float* rstd,__global float* dw,const int R,const int D){
  int i=get_global_id(0); float s=0.0f;
  for(int r=0;r<R;++r)s+=dy[r*D+i]*x[r*D+i]*rstd[r];
  dw[i]=s;
}
// ---- softmax 反向：dx = y*(dy − Σ dy*y) ----
__kernel void softmax_bwd(__global const float* y,__global const float* dy,__global float* dx,const int D){
  int r=get_global_id(0); float dot=0.0f;
  for(int i=0;i<D;++i)dot+=dy[r*D+i]*y[r*D+i];
  for(int i=0;i<D;++i)dx[r*D+i]=y[r*D+i]*(dy[r*D+i]-dot);
}
// ---- cross_entropy（逐行 nll = lse − x[t]；反向 dx = (softmax − onehot)*dn）----
__kernel void ce_fwd(__global const float* x,__global const int* t,__global float* nll,const int V){
  int n=get_global_id(0); float m=-1e30f;
  for(int v=0;v<V;++v)m=fmax(m,x[n*V+v]);
  float s=0.0f; for(int v=0;v<V;++v)s+=exp(x[n*V+v]-m);
  nll[n]=m+log(s)-x[n*V+t[n]];
}
__kernel void ce_bwd(__global const float* x,__global const int* t,__global const float* dn,__global float* dx,const int V){
  int n=get_global_id(0); float m=-1e30f;
  for(int v=0;v<V;++v)m=fmax(m,x[n*V+v]);
  float s=0.0f; for(int v=0;v<V;++v)s+=exp(x[n*V+v]-m);
  float g=dn[n]/s; float d=dn[n]; int tt=t[n];
  for(int v=0;v<V;++v)dx[n*V+v]=exp(x[n*V+v]-m)*g-(v==tt?d:0.0f);
}
