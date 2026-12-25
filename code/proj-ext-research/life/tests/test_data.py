"""数据管线：切句修复（clean_text）、事件边界分隔（make_stream 用 <空>）、对话流（make_dialogue_stream）、BPE 词表。"""
from pathlib import Path
import pytest
from life.model import vocab as V
from life.train.data import clean_text, dialogue_turns, make_dialogue_stream, make_stream, real_time_tokens, time_item

SP = V.SPECIAL_ID


def test_clean_text_removes_markdown_not_sentences():
    md = "# 标题\n\n> 引用\n- 列表 **粗体** [链接](http://x)\n1. 有序 `code` ~~删~~\n```py\ncode\n```\n正文一句。第二句！"
    t = clean_text(md)
    for junk in ("#", ">", "- ", "**", "](http", "1. ", "```", "~~", "`"):
        assert junk not in t, junk
    assert "正文一句。第二句！" in t and "链接" in t and "粗体" in t           # 文字留、句末标点留
    assert "\n\n" not in t and "\r" not in t


def test_make_stream_separates_docs_with_empty():
    voc = V.Vocab.build("abcd。", 400)
    mk = make_stream(["abc。", "def。"], voc)
    ids, tg = mk(__import__("random").Random(0))
    assert tg == [] and SP["<空>"] in ids                                   # 文档之间用 <空>（事件边界）隔开
    assert ids.count(SP["<空>"]) >= 1


def test_dialogue_turns_structured_and_prefixed():
    assert dialogue_turns({"dialogue": ["a", "", "b"]}) == ["a", "b"]
    assert dialogue_turns({"text": "甲：一\n乙：二\n三行续\n丙：四"}) == ["一", "二 三行续", "四"]
    assert dialogue_turns({"text": "没有前缀的一行"}) == []


def test_dialogue_stream_shape_and_learning_target():
    """一拍 = <外>对方<止><自><说>自己<止>；奇数轮末句只听不回（<静>）；对话间 <空>。"""
    voc = V.Vocab.build("你好最近好吗我很好谢谢再见拜拜", 400)
    recs = [{"dialogue": ["你好", "我很好", "最近好吗", "谢谢"]}, {"dialogue": ["再见", "拜拜", "嗯"]}]
    mk = make_dialogue_stream(recs, voc)
    ids, _ = mk(__import__("random").Random(1))
    W, S, SAY, STOP, EMPTY, SILENT = (SP[k] for k in ("<外>", "<自>", "<说>", "<止>", "<空>", "<静>"))
    # 找第一个完整拍
    a = ids.index(W)
    b = ids.index(STOP, a)
    assert ids[b + 1: b + 3] == [S, SAY] and ids[ids.index(STOP, b + 3) + 1] in (W, EMPTY)
    # 奇数轮那条：最后一轮只听不回
    assert any(ids[i] == S and ids[i + 1] == SILENT for i in range(len(ids) - 1))
    assert EMPTY in ids


BPE_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "tokenizer"


@pytest.mark.skipif(not (BPE_DIR / "vocab.json").exists(), reason="先 python -m life.train.train_bpe checkpoints/tokenizer")
def test_bpe_vocab_roundtrip_and_specials():
    """BPE 词表与字符级同接口：往返、特殊 token 独立 id、句末符永远单独、表外字字节回退、压缩率 > 1.4 字/token。"""
    from life.model.vocab import BPEVocab, FIRST_CHAR, N_SPECIAL
    v = BPEVocab.from_file(str(BPE_DIR / "vocab.json"))
    for s in ("今天天气真好，我们去公园吧。", "甲：你好。\n乙：你最近好吗？", "Hello world 2026！", "𠀋 rare"):
        assert v.decode(v.encode(s)) == s, s
    e = v.encode("<外>你好<止><自><说>我好<止>")
    assert e.count(SP["<外>"]) == 1 and e.count(SP["<止>"]) == 2 and e.count(SP["<自>"]) == 1 and e.count(SP["<说>"]) == 1
    assert all(i >= 2 for i in e)
    for s in ("好。", "好！", "好？", "好；", "好\n"):
        assert v.encode(s)[-1] in v.end_ids, s
    assert all(N_SPECIAL <= i < FIRST_CHAR for i in v.encode("𠀋"))
    text = "今天天气真好，我们去公园吧。他昨天去了公园。"
    assert len(text) / len(v.encode(text)) > 1.4


@pytest.mark.skipif(not (BPE_DIR / "vocab.json").exists(), reason="先 python -m life.train.train_bpe checkpoints/tokenizer")
def test_dialogue_stream_works_with_bpe_vocab():
    """对话流用 BPE 词表也成立：结构 token 不变，内容被合并。"""
    from life.model.vocab import BPEVocab
    v = BPEVocab.from_file(str(BPE_DIR / "vocab.json"))
    mk = make_dialogue_stream([{"dialogue": ["今天天气真好", "我们去公园吧", "好的"]}], v)
    ids, _ = mk(__import__("random").Random(0))
    W, S, SAY = SP["<外>"], SP["<自>"], SP["<说>"]
    a = ids.index(W)
    assert ids[ids.index(S, a) + 1] == SAY
    assert any(i >= 300 for i in ids)                     # 有 BPE token（id 远超字符级范围）


def test_real_time_is_continuous_external_perception():
    """现实时间编码：确定时刻可往返、随时间变化、来源是外部感知（<时>）而非自生成。"""
    from datetime import datetime, timedelta, timezone
    voc = V.Vocab.build("0123456789:-", 400)
    bj = timezone(timedelta(hours=8))
    t1 = datetime(2026, 12, 2, 23, 45, tzinfo=bj)
    t2 = datetime(2026, 12, 2, 23, 46, tzinfo=bj)
    e1 = real_time_tokens(voc, t1)
    assert voc.decode(e1) == "23:45"                      # 往返
    assert e1 == real_time_tokens(voc, t1)                # 同一时刻确定
    assert real_time_tokens(voc, t2) != e1                # 时间流逝 → 感知变化（持续接地）
    typ, content = time_item(voc, t1)
    assert typ == "<时>" and content == e1
    assert V.SRC_OF_ID[V.SPECIAL_ID[typ]] == V.SRC_TIME   # 外部时间感知，不是自生成
    assert V.SRC_TIME not in (V.SRC_SAID, V.SRC_THOUGHT)
