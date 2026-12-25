# Write modified 9B GGUF: replace token_embd with transferred embeddings (F32), copy other tensors.
import os, sys
sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType

SRC = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf"
DST = r"C:\aimodels\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M-transfer.gguf"
S_NEW = r"C:\权重研究\transfer_35b_9b\S_new.npy"


def main():
    print("loading modified embeddings...", flush=True)
    S_new = np.load(S_NEW).astype(np.float32)   # [248320, 4096]
    print("reading original GGUF...", flush=True)
    rd = GGUFReader(SRC)
    w = GGUFWriter(DST, arch="qwen35")
    # copy metadata
    for key in rd.fields:
        if key.startswith("GGUF."):
            continue
        f = rd.fields[key]
        vt = f.types[0]
        val = f.contents()
        if vt == GGUFValueType.ARRAY:
            sub = f.types[-1]
            w.add_key_value(key, list(val), vt, sub_type=sub)
        else:
            w.add_key_value(key, val, vt)
    # copy tensors, replace token_embd
    for t in rd.tensors:
        if t.name == "token_embd.weight":
            # S_new is [vocab, dim]=[248320,4096]; GGUF raw_shape numpy order -> ne=[4096,248320]
            data = S_new.copy()
            w.add_tensor(t.name, data, raw_shape=data.shape, raw_dtype=GGMLQuantizationType.F32)
            print(f"  replaced {t.name} with transferred F32 {data.shape}", flush=True)
        else:
            raw = np.asarray(t.data)
            w.add_tensor(t.name, raw, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
    print("writing GGUF (large, ~9GB)...", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"DONE: {DST}", flush=True)
    print(f"size: {os.path.getsize(DST)/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()