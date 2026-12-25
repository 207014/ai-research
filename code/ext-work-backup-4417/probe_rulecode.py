import sys, pathlib, json
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
core = rt.core
code = core.rules['selection']
from collections import Counter
print('ops:', Counter(i[0] for i in code))
print('jump targets:', [i[1] for i in code if i[0] in ('jump', 'jz')][:20])
for i, ins in enumerate(code):
    if ins[0] in ('jump', 'jz'):
        print('   at', i, ins)
print('node programs:')
for n in core.nodes:
    print('  node', n.node_id, len(n.program), Counter(i[0] for i in n.program))
print('learning_program:', len(core.learning_program) if core.learning_program else None)
