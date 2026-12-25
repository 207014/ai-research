// 13号§3.2 待做算子补齐：RoPE/cumsum/normalize/embedding/topk/gather/einsum/注意力掩码。
// 全部 fp32；RoPE 角度用 double 可选（cl_khr_fp64）——本卡 fp32 内核，角度在 host 用 float64 算好传入。

// ---- cumsum（按行， inclusive）：y[r,i] = Σ_{j<=i} x[r,j] ----
__kernel void cumsum_rows(__global const float* x, __global float* y, const int D){
  int r=get_global_id(0); float s=0.0f;
  for(int i=0;i<D;++i){ s+=x[r*D+i]; y[r*D+i]=s; }
}
// 反向：dx[r,i] = Σ_{j>=i} dy[r,j]（后缀和）
__kernel void cumsum_bwd(__global const float* dy, __global float* dx, const int D){
  int r=get_global_id(0); float s=0.0f;
  for(int i=D-1;i>=0;--i){ s+=dy[r*D+i]; dx[r*D+i]=s; }
}

// ---- F.normalize（按行 L2）：y = x / max(||x||, eps) ----
__kernel void l2norm(__global const float* x, __global float* y, __global float* nrm, const int D, const float eps){
  int r=get_global_id(0); float s=0.0f;
  for(int i=0;i<D;++i){ float v=x[r*D+i]; s+=v*v; }
  float n=sqrt(s); float inv=1.0f/fmax(n,eps); nrm[r]=n;
  for(int i=0;i<D;++i)y[r*D+i]=x[r*D+i]*inv;
}
// 反向：dx = (dy − y·(Σ dy·y)) / max(n,eps)
__kernel void l2norm_bwd(__global const float* y,__global const float* dy,__global const float* nrm,__global float* dx,const int D,const float eps){
  int r=get_global_id(0); float dot=0.0f;
  for(int i=0;i<D;++i)dot+=dy[r*D+i]*y[r*D+i];
  float inv=1.0f/fmax(nrm[r],eps);
  for(int i=0;i<D;++i)dx[r*D+i]=(dy[r*D+i]-y[r*D+i]*dot)*inv;
}

// fp32 原子加（OpenCL 1.2 无原生 float atomic，用 CAS 循环）
inline void atomic_add_f(__global float* addr, float val){
  union { unsigned int u; float f; } old, newv, cur;
  cur.f = *addr;
  do {
    old.u = cur.u;
    newv.f = old.f + val;
    cur.u = atomic_cmpxchg((__global volatile unsigned int*)addr, old.u, newv.u);
  } while (cur.u != old.u);
}

// ---- embedding gather：y[n,D] = V[idx[n],D]（idx<0 取零行，调用方保证 clamp）----
__kernel void emb_fwd(__global const float* V,__global const int* idx,__global float* y,const int D){
  int n=get_global_id(0); int id=idx[n];
  for(int i=0;i<D;++i)y[n*D+i]=V[id*D+i];
}
// 反向（稠密原子累加；小批量读行少，原子冲突低）：dV[idx[n],:] += dy[n,:]
__kernel void emb_bwd(__global const float* dy,__global const int* idx,__global float* dV,const int D){
  int n=get_global_id(0); int id=idx[n];
  for(int i=0;i<D;++i){
    atomic_add_f(&dV[id*D+i], dy[n*D+i]);
  }
}

// ---- topk（按行取前 k 大，返回 val/idx；选择排序 k 轮，k<=64 小）----
__kernel void topk(__global const float* x,__global float* ov,__global int* oi,const int D,const int k){
  int r=get_global_id(0);
  // 每行：k 轮选最大。用局部标记数组（D<=4096 限制：用全局临时更稳，这里 D 小走寄存器循环）
  for(int t=0;t<k;++t){
    float best=-1e30f; int bi=-1;
    for(int i=0;i<D;++i){
      float v=x[r*D+i];
      int taken=0;
      for(int j=0;j<t;++j) if(oi[r*k+j]==i){taken=1;break;}
      if(!taken && v>best){best=v;bi=i;}
    }
    ov[r*k+t]=best; oi[r*k+t]=bi;
  }
}
// topk 反向：dx[r, idx[r,t]] += dy[r,t]（idx 唯一，无冲突）
__kernel void topk_bwd(__global const float* dy,__global const int* oi,__global float* dx,const int D,const int k){
  int r=get_global_id(0);
  for(int i=0;i<D;++i)dx[r*D+i]=0.0f;
  for(int t=0;t<k;++t)dx[r*D+oi[r*k+t]]=dy[r*k+t];
}

// ---- gather（按行索引取行）：y[n,:] = x[idx[n],:]；反向散射回（idx 可重复⇒原子）----
__kernel void gather_rows(__global const float* x,__global const int* idx,__global float* y,const int D){
  int n=get_global_id(0); int id=idx[n];
  for(int i=0;i<D;++i)y[n*D+i]=x[id*D+i];
}
__kernel void gather_rows_bwd(__global const float* dy,__global const int* idx,__global float* dx,const int D){
  int n=get_global_id(0); int id=idx[n];
  for(int i=0;i<D;++i)atomic_add_f(&dx[id*D+i], dy[n*D+i]);
}

// ---- 批缩并 einsum "bhd,hnd->bhn"（每 (b,h) 一个点积向量）----
__kernel void bmm_bhd_hnd(__global const float* q,__global const float* k,__global float* s,
                          const int B,const int H,const int N,const int D){
  int b=get_global_id(0), h=get_global_id(1);
  for(int n=0;n<N;++n){
    float acc=0.0f;
    for(int d=0;d<D;++d)acc+=q[(b*H+h)*D+d]*k[(h*N+n)*D+d];
    s[(b*H+h)*N+n]=acc;
  }
}
// 反向：dq[b,h,d]=Σ_n ds[b,h,n]*k[h,n,d]；dk[h,n,d]=Σ_b ds[b,h,n]*q[b,h,d]
__kernel void bmm_bhd_hnd_bwd(__global const float* ds,__global const float* q,__global const float* k,
                              __global float* dq,__global float* dk,
                              const int B,const int H,const int N,const int D){
  int b=get_global_id(0), h=get_global_id(1);
  for(int d=0;d<D;++d){
    float acc=0.0f;
    for(int n=0;n<N;++n)acc+=ds[(b*H+h)*N+n]*k[(h*N+n)*D+d];
    dq[(b*H+h)*D+d]=acc;
  }
  for(int n=0;n<N;++n){
    for(int d=0;d<D;++d){
      float acc=0.0f;
      for(int bb=0;bb<B;++bb)acc+=ds[(bb*H+h)*N+n]*q[(bb*H+h)*D+d];
      // 多 b 写同一 dk ⇒ 原子
      atomic_add_f(&dk[(h*N+n)*D+d], acc);
    }
  }
}

// ---- RoPE：角度 host 算好（float64 精度）传 cos/sin [B,T,hf]；x [B,T,H,dh] ----
__kernel void rope_fwd(__global const float* x,__global const float* cs,__global const float* sn,
                       __global float* y,const int T,const int H,const int hf){
  int b=get_global_id(0), t=get_global_id(1);
  for(int h=0;h<H;++h){
    for(int i=0;i<hf;++i){
      float c=cs[(b*T+t)*hf+i], s=sn[(b*T+t)*hf+i];
      int base=((b*T+t)*H+h)*2*hf;
      float x1=x[base+i], x2=x[base+hf+i];
      y[base+i]=x1*c-x2*s;
      y[base+hf+i]=x1*s+x2*c;
    }
  }
}
// 反向：dx1=dy1*c+dy2*s；dx2=−dy1*s+dy2*c（旋转置逆）
__kernel void rope_bwd(__global const float* dy,__global const float* cs,__global const float* sn,
                       __global float* dx,const int T,const int H,const int hf){
  int b=get_global_id(0), t=get_global_id(1);
  for(int h=0;h<H;++h){
    for(int i=0;i<hf;++i){
      float c=cs[(b*T+t)*hf+i], s=sn[(b*T+t)*hf+i];
      int base=((b*T+t)*H+h)*2*hf;
      float d1=dy[base+i], d2=dy[base+hf+i];
      dx[base+i]=d1*c+d2*s;
      dx[base+hf+i]=-d1*s+d2*c;
    }
  }
}

// ---- 注意力分数掩码 + 缩放：sc = sc*scale，mask=0 处 −inf ----
__kernel void mask_scale(__global const float* sc,__global const int* mask,__global float* y,
                         const int n,const float scale){
  int i=get_global_id(0);
  if(i<n)y[i]=mask[i]?sc[i]*scale:-1e30f;
}
// ---- 无原子散射归约：dx[r,:] = Σ_{n: idx[n]==r} dy[n,:]。确定、无竞态；N 小（在线 B=1）扫得起 ----
__kernel void scatter_reduce(__global const float* dy,__global const int* idx,__global float* dx,const int N,const int D){
  int r=get_global_id(0);
  for(int i=0;i<D;++i){
    float s=0.0f;
    for(int n=0;n<N;++n) if(idx[n]==r) s+=dy[n*D+i];
    dx[r*D+i]=s;
  }
}
// einsum dk 归约版：dk[h,n,d] = Σ_b ds[b,h,n]*q[b,h,d]；每 (h,n) 一个 work-item
__kernel void bmm_dk_reduce(__global const float* ds,__global const float* q,__global float* dk,
                            const int B,const int H,const int N,const int D){
  int h=get_global_id(0), n=get_global_id(1);
  for(int d=0;d<D;++d){
    float s=0.0f;
    for(int b=0;b<B;++b)s+=ds[(b*H+h)*N+n]*q[(b*H+h)*D+d];
    dk[(h*N+n)*D+d]=s;
  }
}
