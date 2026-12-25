import sys, pathlib, json, copy
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.machine import execute

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
core = rt.core
print('machine_fuel =', core.config.machine_fuel)
for name, code in core.rules.items():
    print('rule', name, 'instructions', len(code))
    for fuel in (64, 116, 256):
        try:
            res = execute(code, {}, fuel=fuel, capacity=core.config.memory_capacity)
            print('   fuel', fuel, '->', res.status, 'used', res.used)
        except Exception as exc:
            print('   fuel', fuel, '-> EXC', type(exc).__name__, exc)
