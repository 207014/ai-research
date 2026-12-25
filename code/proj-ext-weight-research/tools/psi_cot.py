# Psi-lang: hand-written CHAIN-OF-THOUGHT reasoning circuit (zero training).
# CoT essence = multi-step composition + self-verification. We hand-write both.
# Problem (a+b)+c: step1=a+b, step2=(a+b)+c, verify=a+(b+c), check step2==verify -> answer.
# Mimics big model's CoT (decompose -> compute -> verify), all hand-written weights.
import sys
sys.path.insert(0, r"C:\权重研究\tools")
import torch
from psi_compiler import ModAddCircuit

torch.set_num_threads(8)


class HandCoT(torch.nn.Module):
    """Hand-written reasoning: compose add circuits + verification branch."""
    def __init__(self, p):
        super().__init__()
        self.p = p
        self.add1 = ModAddCircuit(p, p // 2)   # step circuits
        self.add2 = ModAddCircuit(p, p // 2)
        self.add3 = ModAddCircuit(p, p // 2)   # verification branch
        self.add4 = ModAddCircuit(p, p // 2)

    def forward(self, a, b, c):
        # main chain: (a+b)+c
        s1 = self.add1(a, b).argmax(-1)          # step1 = a+b
        s2 = self.add2(s1, c).argmax(-1)         # step2 = (a+b)+c
        # verification chain: a+(b+c)
        v1 = self.add3(b, c).argmax(-1)          # b+c
        v2 = self.add4(a, v1).argmax(-1)         # a+(b+c)
        verified = (s2 == v2)                     # self-check
        return s1, s2, v1, v2, verified


def main():
    p = 23
    m = HandCoT(p)
    print("=== hand-written CoT reasoning (zero training) ===")
    print(f"problem: (a+b)+c mod {p}, with self-verification a+(b+c)\n")
    cases = [(5, 7, 3), (10, 15, 8), (20, 20, 20), (1, 2, 3), (17, 19, 21)]
    ok = 0
    with torch.no_grad():
        for a, b, c in cases:
            A = torch.tensor([a]); B = torch.tensor([b]); C = torch.tensor([c])
            s1, s2, v1, v2, ver = m(A, B, C)
            s1, s2, v1, v2 = int(s1), int(s2), int(v1), int(v2)
            truth = (a + b + c) % p
            good = (s2 == truth) and bool(ver)
            ok += good
            print(f"  ({a}+{b})+{c}:")
            print(f"    step1 {a}+{b}={s1} | step2 {s1}+{c}={s2}")
            print(f"    verify {b}+{c}={v1}, {a}+{v1}={v2} | match={bool(ver)} | answer={s2} {'✓' if good else '✗'}")
    print(f"\n{ok}/{len(cases)} reasoned+verified correctly")
    # exhaustive
    with torch.no_grad():
        aa, bb, cc = torch.meshgrid(torch.arange(p), torch.arange(p), torch.arange(p), indexing="ij")
        aa, bb, cc = aa.flatten(), bb.flatten(), cc.flatten()
        s1, s2, v1, v2, ver = m(aa, bb, cc)
        truth = (aa + bb + cc) % p
        ex = int(((s2 == truth) & ver).sum())
    print(f"exhaustive {p}^3={p**3}: {ex} correct+verified ({ex/p**3*100:.1f}%)")
    print("HAND-WRITTEN COT VERIFIED" if ex == p**3 else "needs work")


if __name__ == "__main__":
    main()