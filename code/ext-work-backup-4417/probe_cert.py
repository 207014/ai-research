import sys, pathlib, json, copy, traceback
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import sha256_json

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
ops = art['operations']
cert = art['certificate']
print('runtime.future set:', rt.future is not None, 'goal.history:', rt.goal.history is not None)
print('core digest now   ', rt.core.state_digest())
print('cert base_digest  ', cert['base_digest'])
print('cert cand_digest  ', cert['candidate_digest'])
print('proposal digest   ', sha256_json(ops))
print('cert ctx digest   ', cert['context_digest'])
from mind_seed.schema import sha256_json as sj
print('now ctx digest    ', sj(rt.rewrite_certificate_context()))
