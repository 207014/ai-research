import sys, pathlib, json, copy, traceback
sys.path.insert(0, '.')
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.gate import check_rewrite

R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
ops, cert = art['operations'], art['certificate']
proposal = rt.core.propose_rewrite(ops, source='external')
contract = rt._rewrite_context()
print('contract entry:', contract.entry, 'fuel', contract.fuel, 'capacity', contract.capacity,
      'samples', len(contract.samples))
try:
    out = check_rewrite(rt.core, proposal, contract, cert,
                        context=rt.rewrite_certificate_context())
    print('check_rewrite OK steps=', out['proof_steps'])
except Exception as exc:
    print('check_rewrite FAILED:', type(exc).__name__, exc)
