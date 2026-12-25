# Psi-lang COMPOSITION: a DSL that chains circuits into a program, compiled to weights.
# Program: t1=add(a,b); t2=add(t1,c); out=readout(t2)  ->  (a+b+c) mod p.
# Each add = TrigProduct composing rotations (angle addition); readout = FourierReadout.
import sys, math, re
sys.path.insert(0, r"C:\权重研究\tools")
import torch
import torch.nn as nn
import torch.nn.functional as F
from psi_compiler import FourierEmbed, TrigProduct, FourierReadout


def parse_program(text):
    # returns (params, ops) where ops = [(outvar, op, args)]
    params = {}
    ops = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"program\s+\w+\((.*)\):", line)
        if m:
            for kv in m.group(1).split(","):
                k, v = kv.split("="); params[k.strip()] = int(v)
            continue
        m = re.match(r"(\w+)\s*=\s*(\w+)\((.*)\)", line)
        if m:
            outvar, op, args = m.group(1), m.group(2), [a.strip() for a in m.group(3).split(",")]
            ops.append((outvar, op, args))
    return params, ops


class ComposedNet(nn.Module):
    def __init__(self, p, K, inputs, ops):
        super().__init__()
        self.p, self.K = p, K
        self.inputs = inputs
        self.ops = ops
        self.embeds = nn.ModuleDict({v: FourierEmbed(p, K) for v in inputs})
        self.prods = nn.ModuleList()
        self.readout = None
        for outvar, op, args in ops:
            if op == "add":
                self.prods.append(TrigProduct())
            elif op == "readout":
                self.readout = FourierReadout(p, K)

    def forward(self, vals):
        reps = {v: self.embeds[v](vals[v]) for v in self.inputs}  # each [B,2K] interleaved
        pi = 0
        out = None
        for outvar, op, args in self.ops:
            if op == "add":
                reps[outvar] = self.prods[pi](reps[args[0]], reps[args[1]]); pi += 1
            elif op == "readout":
                out = self.readout(reps[args[0]])
        return out


def compile_program(text):
    params, ops = parse_program(text)
    p = params["p"]
    K = params.get("K", p // 2)
    inputs = sorted({a for _, op, args in ops if op == "add" for a in args} -
                    {o for o, _, _ in ops})
    net = ComposedNet(p, K, inputs, ops)
    return net, p, inputs


def main():
    torch.set_num_threads(14)
    prog = """
program Sum3(p=23, K=11):
  t1 = add(a, b)
  t2 = add(t1, c)
  out = readout(t2)
"""
    print("=== Psi-lang program ===")
    print(prog)
    net, p, inputs = compile_program(prog)
    print(f"compiled: inputs={inputs}, p={p}")
    # test all (a,b,c) triples mod p
    import itertools
    correct = total = 0
    with torch.no_grad():
        # sample 2000 random triples (full p^3=12167 also feasible)
        g = torch.Generator().manual_seed(0)
        A = torch.randint(0, p, (4000,), generator=g)
        B = torch.randint(0, p, (4000,), generator=g)
        C = torch.randint(0, p, (4000,), generator=g)
        vals = {"a": A, "b": B, "c": C}
        pred = net(vals).argmax(-1)
        truth = (A + B + C) % p
        correct = int((pred == truth).sum()); total = len(A)
    print(f"(a+b+c) mod {p}: {correct}/{total} = {correct/total*100:.2f}%")
    # also exhaustively verify
    with torch.no_grad():
        aa, bb, cc = torch.meshgrid(torch.arange(p), torch.arange(p), torch.arange(p), indexing="ij")
        aa, bb, cc = aa.flatten(), bb.flatten(), cc.flatten()
        pred = net({"a": aa, "b": bb, "c": cc}).argmax(-1)
        truth = (aa + bb + cc) % p
        ex = int((pred == truth).sum())
    print(f"exhaustive all {p}^3={p**3}: {ex}/{p**3} = {ex/p**3*100:.2f}%")
    print("COMPOSITION COMPILED + VERIFIED" if ex == p**3 else "FAILED")

    # generality: arbitrary-length chain, different p
    prog5 = """
program Sum5(p=17, K=8):
  s1 = add(a, b)
  s2 = add(s1, c)
  s3 = add(s2, d)
  s4 = add(s3, e)
  out = readout(s4)
"""
    net5, p5, in5 = compile_program(prog5)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        V = {v: torch.randint(0, p5, (5000,), generator=g) for v in in5}
        pred = net5(V).argmax(-1)
        truth = sum(V.values()) % p5
        acc = (pred == truth).float().mean().item()
    print(f"\nSum5 (a+b+c+d+e) mod {p5}, 5-stage chain: {acc*100:.2f}%  inputs={in5}")


if __name__ == "__main__":
    main()