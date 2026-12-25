from brain3.foundation_corpus import record_text, partition_fingerprint, fingerprint


def test_explicit_recipe_enforces_token_budgets_and_blocked_paths(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pytest
    from types import SimpleNamespace
    from brain3 import foundation_corpus as corpus
    category = tmp_path/'01_中文语料'
    category.mkdir()
    (category/'训练白名单.json').write_text(json.dumps({
        'approved_main_sources':['main'], 'blocked':['main/dev']}), encoding='utf-8')
    files=[]
    for family in ['a','b']:
        path=category/'main'/family/'train.jsonl';path.parent.mkdir(parents=True)
        path.write_text(''.join(json.dumps({'text':family*50+str(i)})+'\n'
                                for i in range(2000)), encoding='utf-8')
        files.append(path.relative_to(category).as_posix())
    recipe={'domains':{'chinese':[
        {'name':'a','files':[files[0]],'share':.25},
        {'name':'b','files':[files[1]],'share':.75}]}}
    monkeypatch.setattr(corpus, 'RECIPE', recipe)
    class Tokens:
        def encode_batch(self, rows, **kwargs):
            return [SimpleNamespace(ids=[ord(row[0])]*511+[int(row[50:])]) for row in rows]
    sink=np.empty((64,4096),dtype=np.int32)
    arrays,info=corpus.build_domain(tmp_path,'chinese',Tokens(),2,sink,64,1,42)
    assert info['source_families']['a']['blocks']==16
    assert info['source_families']['b']['blocks']==48
    assert arrays['dev'].shape == arrays['confirm'].shape == (1,4096)
    assert all(entry['passes_used']==1 for entry in info['source_families'].values())
    bad=category/'main/dev/hidden.jsonl';bad.parent.mkdir(parents=True);bad.write_text('{}\n')
    recipe['domains']['chinese'][0]['files']=[bad.relative_to(category).as_posix()]
    with pytest.raises(ValueError,match='heldout/candidate'):
        corpus.discover(tmp_path,'chinese')


def test_r1_content_answer_is_not_lost_or_replaced_by_reasoning():
    row = {"input": "给我讲个故事", "content": "小船沿着河流向前。", "reasoning_content": "内部推理"}
    assert record_text(row) == "给我讲个故事\n\n小船沿着河流向前。"
    assert partition_fingerprint(row, record_text(row)) == fingerprint(row['input'])


def test_ready_text_and_conversation_have_one_representation():
    assert record_text({"text": "正文", "content": "重复内容"}) == "正文"
    assert record_text({"messages": [{"role": "system", "content": "包装"},
                                     {"role": "user", "content": "问题"},
                                     {"role": "assistant", "content": "回答"}]}) == "问题\n\n回答"
