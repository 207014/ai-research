import json, math, sys

life = json.load(open('life.json', encoding='utf-8'))
data = open('tmp/win64.bin', 'rb').read()
n = life['n_hid']
W1 = life['W1']; b1 = life['b1']; W2 = life['W2']; b2 = life['b2']
Wd = life['Wd']; Wr = life['Wr']; Wc = life['Wc']
gate = life['gate']; theta = life['theta']; rho = life['rho']; phase = life['phase']
h = life['h'][:]

# in-adjacency (edges sorted by target == Wr)
in_start = [0] * (n + 1)
for t in Wr: in_start[t + 1] += 1
for i in range(n): in_start[i + 1] += in_start[i]
in_src = Wc  # parallel to edges in target order

def sigmoid(s):
    if s >= 0: return 1.0 / (1.0 + math.exp(-s))
    e = math.exp(s); return e / (1.0 + e)

T = 63
y_ref = []
hp_ref = [h[:]]
for t in range(T):
    byte = data[t]
    x = [(((byte >> d) & 1) * 2 - 1) for d in range(8)]
    hn = h[:]
    fired = 0
    for i in range(n):
        r = max(rho[i], 1)
        if (t + phase[i]) % r != 0: continue
        d = b1[i]
        for q in range(in_start[i], in_start[i + 1]):
            d += Wd[q] * h[in_src[q]]
        for k in range(8):
            d += W1[i][k] * x[k]
        if abs(d) > theta[i]:
            hn[i] = gate[i] * math.tanh(d); fired += 1
    h = hn
    hp_ref.append(h[:])
    y = []
    for o in range(8):
        s = b2[o]
        for i in range(n):
            s += W2[o][i] * h[i]
        y.append(sigmoid(s))
    y_ref.append(y)
    if t < 3 or t == T - 1:
        print(f't={t} fired={fired} y0={y[0]:.6f} hmax={max(abs(v) for v in h):.4f}')

dbg = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'tmp/gpudbg.json', encoding='utf-8'))
gy = dbg['y']; ghp = dbg['hp']
print('--- compare GPU vs ref ---')
for t in [0, 1, 2, 30, 62]:
    for o in range(8):
        rv = y_ref[t][o]; gv = gy[t * 8 + o]
        if abs(rv - gv) > 1e-4:
            print(f'y t={t} o={o} ref={rv:.6f} gpu={gv:.6f} diff={rv-gv:.3e}')
            break
# hp row compare
for t in [0, 1, 2, 63]:
    row_ref = hp_ref[t]
    row_gpu = ghp[t * n:(t + 1) * n]
    md = max(abs(a - b) for a, b in zip(row_ref, row_gpu))
    print(f'hp row {t}: maxdiff={md:.3e} gpu_max={max(abs(v) for v in row_gpu):.4f}')