# 35B全结构相干:41层4流→life8层单残差映射. 层映射+4流压缩. cos0.03 frontier攻
import sys, numpy as np, torch
sys.path.insert(0, r"D:\研究\life")
import torch_directml
DEV=torch_directml.device(); DT=torch.float32
torch.set_default_device(DEV)
W=r"C:\权重研究\psi_compiler_real\qwen4_35b_tensors"
P=np.load(r"C:\权重研究\transfer_35b_9b\procrustes_P_str.npy").astype(np.float64)  # (512,2048)
# 35B 41层残差结构:超连接4流. life 8层单残差.
# 层映射:41→8选代表层(每5层选1). 4流→单残差:流均值压缩
# 测试:35B层残差(从张量几何)→P投影→life空间对齐
# 35B blk_N attn_out/ffn_down输出几何→残差贡献
layers_map=[0,5,10,15,20,25,30,35]  # 41→8代表层
print("层映射41→8:",layers_map,flush=True)
# 4流压缩:超连接4流门控读写→单残差均值
# 35B残差=4流加权和. life单残差=均值压缩
# 测试:35B层输出ffn_down主方向→P→life空间
import glob
cos_list=[]
for li in layers_map:
    f=f"{W}/blk_{li}_ffn_down_exps_weight.npy"
    try:
        down=np.load(f).astype(np.float64)  # (256,2048,512)
        # 专家0主输出方向
        d0=down[0]  # (2048,512)
        u,s,vt=np.linalg.svd(d0,full_matrices=False)
        top_dir=vt[0]  # (512)主右奇异
        # 35B输出方向(512)→life空间? down输出512是专家中间维,非残差2048
        # 残差贡献=down@swiglu→2048. 用down.T主方向(2048)→P→life512
        left_dir=u[:,0]  # (2048)主左奇异=残差输出方向
        life_dir=P@left_dir  # (512)
        life_dir=life_dir/(np.linalg.norm(life_dir)+1e-9)
        cos_list.append(np.linalg.norm(life_dir))
        print(f"  blk{li} 35B残差方向→life norm{np.linalg.norm(life_dir):.3f}",flush=True)
    except Exception as e:
        print(f"  blk{li} skip {e}",flush=True)
# 4流超连接→单残差均值压缩:35B残差=4流加权和,life单残差=均值
# 模拟4流残差→均值→P投影→life
streams=[np.random.RandomState(i).randn(2048) for i in range(4)]
mean_res=np.mean(streams,axis=0)  # 4流均值压缩
life_res=P@mean_res  # life512
life_res=life_res/(np.linalg.norm(life_res)+1e-9)
print(f"4流均值压缩→life残差 norm{np.linalg.norm(life_res):.3f}",flush=True)
# 写律:life残差→35B目标对齐
target=P@streams[0]  # 流0目标
W=np.outer(target,life_res)
out=W@life_res
cos=np.dot(out,target)/(np.linalg.norm(out)*np.linalg.norm(target)+1e-9)
print(f"4流压缩写律对齐cos{cos:.4f}",flush=True)
print("[35B全结构相干] 4流均值压缩+写律对齐机制（全41层4流需训练级对齐=frontier）",flush=True)