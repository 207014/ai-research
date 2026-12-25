import sys, pathlib, json, copy
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.machine import _prepare
from mind_seed.schema import sha256_json

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
core = rt.core
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
mach = art['certificate']['proof']['machine']
target = [m for m in mach if m.get('used') == 116]
print('116-step witnesses:', len(target))
b = target[0]['binding']
print('binding:', b)

code = core.rules['selection']
print('rule length:', len(code))

# Try to reproduce the binding with various fuels and input sets.
# The selection rule inputs at runtime include observations, states, goals,
# current/neighbor values, samples and parameters.
def try_bind(fuel, inputs, context):
    try:
        frame, _, _, _ = _prepare(code, inputs, memory=None, fuel=fuel,
                                  capacity=core.config.memory_capacity, context=context)
    except Exception as exc:
        return None
    return sha256_json({"program": code, "inputs": dict(inputs),
                        "options": {"state": None, "memory": None, "fuel": fuel,
                                    "capacity": core.config.memory_capacity,
                                    "bits": 4096},
                        "initial": frame})

# The binding recorded in the proof includes options WITHOUT context but the
# initial frame includes the base64 context. So context matters.
ctx = core.retained_context()
print('retained context bytes:', len(ctx))
for fuel in (64, 116, 128, 256, 512):
    r = try_bind(fuel, {}, ctx)
    print('fuel', fuel, '->', r)
print('target binding:', b)
