import sys, pathlib, json
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
mach = art['certificate']['proof']['machine']
print('witness count', len(mach))
for i, m in enumerate(mach[:3]):
    print('--- witness', i, 'keys', sorted(m))
    for k, v in m.items():
        if k == 'transitions':
            print('   transitions', len(v))
            print('   first:', json.dumps(v[0])[:300])
            print('   last :', json.dumps(v[-1])[:300])
        else:
            print('   ', k, json.dumps(v)[:400])
