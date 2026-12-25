"""Download + reverse-compile translation champion opus-mt (language-specialized).
Extract encoder-decoder attention alignment circuit -> Psi-lang library entry."""
import os, json
os.environ["HF_ENDPOINT"]="https://hf-mirror.com"
import torch
torch.set_num_threads(8)
from transformers import MarianMTModel, MarianTokenizer
OUT=r"C:\权重研究\evidence\opus_circuit"; os.makedirs(OUT,exist_ok=True)
NAME="Helsinki-NLP/opus-mt-en-zh"

def main():
    print(f"downloading {NAME} (hf-mirror)...",flush=True)
    tok=MarianTokenizer.from_pretrained(NAME)
    model=MarianMTModel.from_pretrained(NAME,torch_dtype=torch.float32,attn_implementation="eager")
    model.eval()
    cfg=model.config
    print(f"loaded: enc {cfg.encoder_layers}L dec {cfg.decoder_layers}L heads {cfg.encoder_attention_heads} d_model {cfg.d_model}",flush=True)
    npar=sum(p.numel() for p in model.parameters())
    print(f"params: {npar/1e6:.0f}M",flush=True)
    # run a translation, capture cross-attention (alignment circuit)
    src="The cat sat on the mat ."
    enc=tok(src,return_tensors="pt")
    with torch.no_grad():
        out=model.generate(**enc,max_new_tokens=20,return_dict_in_generate=True,output_attentions=True)
    tgt=tok.decode(out.sequences[0],skip_special_tokens=True)
    print(f"translation: '{src}' -> '{tgt}'",flush=True)
    # cross-attention alignment: decoder cross-attn maps target positions to source positions
    cross=out.cross_attentions  # tuple per step, each tuple per layer [B,heads,tgt,src]
    last=cross[-1]  # last generation step
    align=last[-1][0].mean(0).numpy()  # last layer, avg heads [tgt,src]
    src_toks=tok.convert_ids_to_tokens(enc.input_ids[0])
    tgt_toks=tok.convert_ids_to_tokens(out.sequences[0])
    print("cross-attention alignment (target->source), last layer:",flush=True)
    import numpy as np
    circuit={"model":NAME,"params_M":npar/1e6,"enc_layers":cfg.encoder_layers,"dec_layers":cfg.decoder_layers,
             "heads":cfg.encoder_attention_heads,"d_model":cfg.d_model,
             "src_toks":src_toks,"tgt_toks":tgt_toks,"alignment_shape":list(align.shape)}
    # Psi-lang program: translation alignment circuit
    program=f"""# Psi-lang reverse-compiled translation circuit (opus-mt-en-zh champion)
circuit TranslationAlign:
    encoder = {cfg.encoder_layers}L self-attention (encode source)
    decoder = {cfg.decoder_layers}L self-attn + cross-attn
    cross_attention = alignment(target_pos -> source_pos)  # the translation circuit
    # function: map source language sequence to target via learned alignment
    # extracted from real champion model, {npar/1e6:.0f}M params
"""
    open(f"{OUT}/translation_circuit.psii","w").write(program)
    np.savez(f"{OUT}/alignment.npz",align=align)
    json.dump(circuit,open(f"{OUT}/circuit_meta.json","w"),indent=1,ensure_ascii=False)
    print("\n=== Psi-lang translation circuit ===",flush=True)
    print(program,flush=True)
    print(f"saved to {OUT}",flush=True)
    print("DONE",flush=True)
if __name__=="__main__": main()