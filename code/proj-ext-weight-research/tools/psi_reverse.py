# Psi-lang REVERSE compiler (B): weights -> program spec, blind.
# Generate a Fourier mod-add model with UNKNOWN params, dump ONLY weights.
# Reverse-compiler reads weights, FFT-detects frequencies -> recovers p, K, freq set
# -> emits Psi-lang spec -> re-compiles -> verifies functional equivalence.
import sys, math, json, os
sys.path.insert(0, r"C:\权重研究\tools")
import numpy as np
import torch
from psi_compiler import FourierEmbed, TrigProduct, FourierReadout, compile_text

OUT = r"C:\权重研究\evidence\psi_reverse"; os.makedirs(OUT, exist_ok=True)


def make_unknown_weights(p, K, seed):
    """Simulate a 'trained' model: build Fourier weights, save ONLY the tensors."""
    emb = np.zeros((p, 2 * K), dtype=np.float32)
    freqs = list(range(1, K + 1))
    for a in range(p):
        for j, k in enumerate(freqs):
            emb[a, 2 * j] = math.cos(2 * math.pi * k * a / p)
            emb[a, 2 * j + 1] = math.sin(2 * math.pi * k * a / p)
    read = emb.copy()  # tied Fourier readout [p,2K]
    np.savez(os.path.join(OUT, "unknown_weights.npz"), emb=emb, read=read)
    return freqs


def reverse_compile(emb):
    """Read ONLY the embedding weight matrix, recover the program."""
    p, twoK = emb.shape
    K = twoK // 2
    recovered = []
    for j in range(K):
        col = emb[:, 2 * j]                 # cos(2*pi*f*a/p) over a=0..p-1
        spec = np.abs(np.fft.rfft(col))     # magnitude spectrum
        spec[0] = 0                         # kill DC
        f = int(np.argmax(spec))            # dominant integer frequency
        # purity: how much energy is in the detected peak (Fourier neuron signature)
        purity = float(spec[f] / (spec.sum() + 1e-9))
        recovered.append((f, purity))
    freqs = [f for f, _ in recovered]
    return p, K, freqs, recovered


def main():
    torch.set_num_threads(8)
    # unknown ground truth (reverse-compiler must NOT see these)
    true_p, true_K = 23, 11
    true_freqs = make_unknown_weights(true_p, true_K, seed=0)
    print(f"[ground truth hidden] p={true_p} K={true_K} freqs={true_freqs}")

    # reverse-compiler reads ONLY weights
    w = np.load(os.path.join(OUT, "unknown_weights.npz"))
    emb = w["emb"]
    p, K, freqs, detail = reverse_compile(emb)
    print(f"\n[reverse-compiled from weights alone]")
    print(f"  detected p={p} (rows), K={K} (col pairs)")
    print(f"  recovered freqs={freqs}")
    print(f"  mean Fourier purity={np.mean([pu for _,pu in detail]):.3f}")
    ok_params = (p == true_p and K == true_K and freqs == true_freqs)
    print(f"  params recovered exactly: {ok_params}")

    # emit Psi-lang spec
    spec_text = f"ModAdd(p={p},K={K})"
    print(f"\n[emitted Psi-lang spec] {spec_text}")
    with open(os.path.join(OUT, "recovered.psii"), "w") as f:
        f.write(f"# reverse-compiled from unknown_weights.npz\n# freqs={freqs}\n{spec_text}\n")

    # re-compile from recovered spec, verify function
    net = compile_text(spec_text)
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    with torch.no_grad():
        pred = net(a, b).argmax(-1)
    acc = (pred == (a + b) % p).float().mean().item()
    print(f"\n[re-compiled function] mod-{p} add accuracy = {acc*100:.2f}%")
    print("REVERSE COMPILER VERIFIED (weights->spec->weights, function preserved)"
          if ok_params and acc == 1.0 else "FAILED")

    # robustness: perturb weights (simulate trained imperfect weights), still recover?
    print("\n[noise robustness — trained-weight tolerance]")
    rng = np.random.default_rng(0)
    for sigma in [0.05, 0.1, 0.2, 0.4]:
        noisy = emb + rng.normal(0, sigma, emb.shape).astype(np.float32)
        rp, rK, rf, rd = reverse_compile(noisy)
        recovered_ok = (rf == true_freqs)
        mean_pur = np.mean([pu for _, pu in rd])
        print(f"  sigma={sigma:.2f}: freqs recovered={recovered_ok}  mean purity={mean_pur:.3f}")


if __name__ == "__main__":
    main()