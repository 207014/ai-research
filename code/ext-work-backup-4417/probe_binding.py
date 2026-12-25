import sys, pathlib, json, copy
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import sha256_json
from mind_seed.machine import _prepare

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
core = rt.core
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
code = art['operations'][0]['code']
mach = art['certificate']['proof']['machine']
recorded = [m['binding'] for m in mach if 'transitions' in m]
print('recorded bindings (first 3):', recorded[:3])

# Rebuild the binding the way ExecutionProof.invoke does, for various fuels.
def binding_for(fuel, inputs, context):
    frame, _, _, _ = _prepare(code, inputs, memory=None, fuel=fuel,
                              capacity=core.config.memory_capacity, context=context)
    return sha256_json({"program": code, "inputs": dict(inputs),
                        "options": {"state": None, "memory": None, "fuel": fuel,
                                    "capacity": core.config.memory_capacity,
                                    "bits": 4096, "context": context},
                        "initial": frame})

# The selection rule's inputs at runtime are complex; instead check which fuel
# reproduces a recorded binding by brute force over the observed witness set.
hits = {f: 0 for f in (64, 116, 128, 256, 512)}
for m in mach:
    if 'transitions' not in m:
        continue
    b = m['binding']
    print('witness transitions', len(m['transitions']), 'binding', b[:16])
    if len(m['transitions']) == 116:
        print('   -> this is the 116-step selection execution; binding', b)
    break
