import json, sys

def load(p):
    return json.load(open(p, encoding='utf-8'))

a = load(sys.argv[1])
b = load(sys.argv[2])

def flat(x):
    if isinstance(x, list) and x and isinstance(x[0], list):
        return [v for row in x for v in row]
    return x

for key in ['W1', 'b1', 'W2', 'b2', 'Wd', 'h', 'contrib']:
    va, vb = flat(a[key]), flat(b[key])
    if len(va) != len(vb):
        print(key, 'LEN DIFF', len(va), len(vb)); continue
    md = max(abs(x - y) for x, y in zip(va, vb))
    rel = md / max(1e-12, max(abs(x) for x in va))
    print(f'{key}: max_abs={md:.3e} rel={rel:.3e}')
print('steps', a['steps'], b['steps'])
print('loss_sum', a['loss_sum'], b['loss_sum'])