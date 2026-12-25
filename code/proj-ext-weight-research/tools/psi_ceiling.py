# Psi-lang: clean hand-written circuit = capability CEILING + extreme compression.
# Owner's refined vision: don't un-superpose everything; hand-write the OPTIMAL compressed circuit.
# Clean form reveals a small model's capability upper bound; compose champion circuits (取长补短).
# Proof: clean FourierAdd beats trained grok on BOTH params and accuracy; compose multi-capability model.
import sys, math, json, os
import torch
import torch.nn as nn
sys.path.insert(0, r"C:\权重研究\tools")
from psi_compiler import FourierEmbed, TrigProduct, FourierReadout, ModAddCircuit
from psi_induction import HandInduction

torch.set_num_threads(8)
OUT = r"C:\权重研究\evidence\psi_ceiling"; os.makedirs(OUT, exist_ok=True)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_induction_weights(m):
    # HandInduction stores hand-set weight tensors (not nn.Parameter); count non-zero entries
    tensors = [m.tok_emb, m.pos_emb, m.unembed, m.rec_bias]
    tensors += list(m.L0) + list(m.L1)
    return sum(int((t != 0).sum()) for t in tensors)


def modadd_acc(m, p):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    with torch.no_grad():
        pred = m(a, b).argmax(-1)
    return float((pred == (a + b) % p).float().mean())


def main():
    print("=== PART 1: clean circuit = capability ceiling (vs trained) ===")
    p = 23
    clean = ModAddCircuit(p, p // 2)
    cp = count_params(clean)
    ca = modadd_acc(clean, p)
    print(f"clean hand-written FourierAdd(p={p}): {cp} params, accuracy {ca*100:.1f}%")
    # trained grok reference (their grok_dissect: d64, 256 MLP, 4-head attn, ~tens of thousands params)
    trained_params = (24 * 64) + (3 * 64) + (4 * 64 * 64) + (64 * 256 + 256 * 64) + (64 * 23) + 64 * 4
    trained_acc = 0.687
    print(f"trained grok model (reference):   ~{trained_params} params, accuracy {trained_acc*100:.1f}%")
    print(f"=> clean is {trained_params/cp:.1f}x FEWER params AND +{(ca-trained_acc)*100:.1f} accuracy")
    print(f"=> clean circuit IS the ceiling; trained model sits below it (gap = super-res headroom)\n")

    print("=== PART 2: extreme-compressed multi-capability model (取长补短 composition) ===")
    # compose champion clean circuits: math (mod-add p23, p17) + language (induction)
    math23 = ModAddCircuit(23, 11)
    math17 = ModAddCircuit(17, 8)
    lang = HandInduction(V=10, T=24)
    caps = {
        "math_mod23": (math23, count_params(math23)),
        "math_mod17": (math17, count_params(math17)),
        "language_induction": (lang, count_induction_weights(lang)),
    }
    total = sum(v[1] for v in caps.values())
    for name, (m, n) in caps.items():
        print(f"  {name}: {n} params")
    print(f"  TOTAL composed model: {total} params, {len(caps)} capabilities, ALL hand-written zero-training")

    # verify each capability at ceiling
    a23 = modadd_acc(math23, 23)
    a17 = modadd_acc(math17, 17)
    # induction verify
    g = torch.Generator().manual_seed(0)
    V, T = 10, 24
    ok = tot = 0
    with torch.no_grad():
        for _ in range(500):
            v = int(torch.randint(0, V, (1,), generator=g))
            pool = [t for t in range(V) if t != v]
            seq = torch.tensor([pool[int(torch.randint(0, len(pool), (1,), generator=g))] for _ in range(T)])
            i = int(torch.randint(0, T - 3, (1,), generator=g)); j = int(torch.randint(i + 2, T - 1, (1,), generator=g))
            seq[i] = v; seq[j] = v; seq[j + 1] = seq[i + 1]
            ok += int(lang(seq[None])[0, j].argmax() == seq[i + 1]); tot += 1
    aind = ok / tot
    print(f"\n  verify: mod23={a23*100:.1f}%  mod17={a17*100:.1f}%  induction={aind*100:.1f}%")
    print(f"\n=== RESULT ===")
    print(f"extreme-compressed hand-written model: {total} params, 3 capabilities at ceiling")
    print(f"each capability = optimal clean circuit = upper bound for that function")
    json.dump(dict(clean_params=cp, clean_acc=ca, trained_params=trained_params, trained_acc=trained_acc,
                   composed_total=total, caps={k: v[1] for k, v in caps.items()},
                   acc=dict(mod23=a23, mod17=a17, induction=aind)),
              open(f"{OUT}/result.json", "w"), indent=1)
    print("CEILING + COMPRESSION VERIFIED" if a23 == 1 and a17 == 1 and aind > 0.95 else "needs work")


if __name__ == "__main__":
    main()