import sys, pathlib, json
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.machine import execute

for name in ('character_subject', 'acceptance_replica_20261105'):
    R = pathlib.Path('work')/name
    rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
    rt.restore_latest()
    core = rt.core
    print('===', name, 'step', core.step_index, 'fuel', core.config.machine_fuel)
    for rname, code in core.rules.items():
        res = execute(code, {}, fuel=core.config.machine_fuel,
                      capacity=core.config.memory_capacity)
        print('   rule', rname, len(code), 'instr ->', res.status, res.used)
    try:
        rt.tick()
        print('   tick OK')
    except Exception as exc:
        print('   tick FAILED:', type(exc).__name__, exc)
