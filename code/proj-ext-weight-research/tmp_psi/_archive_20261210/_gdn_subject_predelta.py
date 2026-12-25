import numpy as np, glob
A=r"C:\权重研究\reverse_35b\activations"
def load(nm):
    fs=glob.glob(f"{A}/*_{nm}_0.f32")
    return np.fromfile(fs[0],dtype=np.float32).astype(np.float64) if fs else None
q=load("q_conv_predelta"); k=load("k_conv_predelta")
# ne[128,16,9]→numpy(9,16,128)
T=q.size//(16*128); q=q.reshape(T,16,128); k=k.reshape(T,16,128)
print(f"q/k_conv_predelta ({T}token,16头,128)")
np.set_printoptions(precision=2,suppress=True)
for h in [0,1,2,3]:
    qn=q[:,h]/(np.linalg.norm(q[:,h],axis=1,keepdims=True)+1e-9)
    kn=k[:,h]/(np.linalg.norm(k[:,h],axis=1,keepdims=True)+1e-9)
    att=qn@kn.T
    print(f"头{h} q@k.T(行query列key):\n{att}")
    print(f"  每query最匹配key: {att.argmax(1)}")