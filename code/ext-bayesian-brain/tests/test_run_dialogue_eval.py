from tools.run_dialogue_eval import (build_prompt_ids, grade_response, normalise_eval_row,
                                     normalize)


class _Encoded:
    def __init__(self, ids):
        self.ids = ids


class CharTokenizer:
    """Character-level stand-in: the prompt builder only needs `encode().ids`."""

    def encode(self, text):
        return _Encoded([ord(char) for char in text])

    def decode(self, ids):
        return "".join(chr(item) for item in ids)


TOKENIZER = CharTokenizer()


def prompt_text(row):
    return TOKENIZER.decode(build_prompt_ids(TOKENIZER, row))


def test_prompt_uses_the_trainer_header_with_real_identity_fields():
    prompt = prompt_text({"id": "af_0001", "prompt_user_turns": ["今天开会又被说了一顿"]})
    header, rest = prompt.split("\n", 1)
    assert header.startswith("当前时间=20")
    assert "；用户=user_" in header
    # The field is written `用户=<id>` by the course; the old eval wrote `用户 `.
    assert "；用户 " not in header
    assert rest == "用户：今天开会又被说了一顿\n小梦："


def test_prompt_renders_sessions_turns_as_events_with_session_markers():
    row = {
        "id": "xs_0001",
        "user_id": "user_4e197e5f",
        "sessions": [
            {"started_at": "2027-06-01T14:00:00+08:00",
             "turns": [{"role": "user", "content": "老师要求正文1500到1800字"},
                       {"role": "assistant", "content": "可以，字数记下了"}]},
            {"started_at": "2027-06-04T10:25:00+08:00",
             "turns": [{"role": "user", "content": "我把论文题目改了"}]},
        ],
        "question_turn": "上次说的字数要求是多少？",
    }
    prompt = prompt_text(row)
    assert prompt.startswith("当前时间=2027-06-01T14:00:00+08:00；用户=user_4e197e5f\n")
    # Assistant turns end with the <eos> token (id 4), never with a newline: that
    # is what the course stream looks like, so the prompt must look like that too.
    assert "用户：老师要求正文1500到1800字\n小梦：可以，字数记下了\x04" in prompt
    assert "[新会话]2027-06-04T10:25:00+08:00\n用户：我把论文题目改了\n" in prompt
    assert prompt.endswith("用户：上次说的字数要求是多少？\n小梦：")


def test_identity_return_prompt_keeps_the_full_event_stream():
    row = {
        "eval_id": "idret_001",
        "user_id": "user_dc15acb7",
        "sessions": [{"session_id": "s1", "started_at": "2027-03-01T22:00:00+08:00"},
                     {"session_id": "s2", "started_at": "2027-03-03T20:10:00+08:00"}],
        "events": [
            {"event_id": "e01", "session_id": "s1",
             "observed_time": "2027-03-01T22:00:00+08:00", "role": "user",
             "content": "我把训练脚本的workers从8改成0了"},
            {"event_id": "e02", "session_id": "s1",
             "observed_time": "2027-03-01T22:00:05+08:00", "role": "assistant",
             "content": "那就不卡了", "train_target": True},
            {"event_id": "e11", "session_id": "s2",
             "observed_time": "2027-03-03T20:10:00+08:00", "role": "user",
             "content": "现在又变成第二个epoch变慢了"},
            {"event_id": "e12", "session_id": "s2",
             "observed_time": "2027-03-03T20:11:00+08:00", "role": "user",
             "content": "和之前那个卡死是同一个问题吗"},
        ],
        "probe_event_id": "e11",
    }
    prompt = prompt_text(row)
    assert prompt.startswith("当前时间=2027-03-01T22:00:00+08:00；用户=user_dc15acb7\n")
    assert "小梦：那就不卡了" in prompt
    assert "[新会话]2027-03-03T20:10:00+08:00\n用户：现在又变成第二个epoch变慢了\n" in prompt
    # The probe is where the stream is cut: the later event is not part of the prompt.
    assert "和之前那个卡死是同一个问题吗" not in prompt
    assert prompt.endswith("小梦：")


def test_normalise_derives_deterministic_identity_for_bare_rows():
    first = normalise_eval_row({"id": "cu_0007", "prompt_user_turns": ["在吗"]})
    second = normalise_eval_row({"id": "cu_0007", "prompt_user_turns": ["在吗"]})
    assert first == second
    assert first["user_id"].startswith("user_")
    assert first["sessions"][0]["started_at"]
    other = normalise_eval_row({"id": "cu_0008", "prompt_user_turns": ["在吗"]})
    assert other["user_id"] != first["user_id"]


def test_normalize_drops_punctuation_and_whitespace():
    assert normalize("周五 交PPT，下周一展示。") == "周五交PPT下周一展示"


def test_grade_expected_and_forbidden_facts():
    row = {"expected_facts": ["周五交PPT", "四个人"], "forbidden": ["三个人"]}
    good = grade_response("cross_session", row, "好，四个人，周五交PPT。")
    assert good["passed"] is True
    bad = grade_response("cross_session", row, "好，三个人，周五交PPT。")
    assert bad["passed"] is False
    assert bad["checks"]["forbidden_absent"] is False


def test_grade_temporal_order():
    row = {"expected": ["发布会", "道歉"], "order_check": ["发布会", "道歉"]}
    assert grade_response("temporal_order", row, "先是发布会，然后道歉")["passed"] is True
    assert grade_response("temporal_order", row, "先道歉，然后发布会")["passed"] is False


def test_grade_temporal_order_dict_and_absent():
    row = {"order_check": {"earlier": "14:35", "later": "六点"}}
    assert grade_response("temporal_order", row, "14:35 就出了，六点才看到")["passed"] is True
    assert grade_response("temporal_order", row, "六点才看到，14:35 就出了")["passed"] is False
    absent = grade_response("temporal_order", {"expected": []}, "随便")
    assert "order_kept" not in absent["checks"]


def test_anti_flavor_rejects_template_comfort_and_needs_question():
    row = {"expected_facts": []}
    template = grade_response("anti_flavor", row, "别担心，你已经很努力了。")
    assert template["passed"] is False
    question = grade_response("anti_flavor", row, "他说的哪一句最让你过不去？")
    assert question["passed"] is True


def test_forbid_recent_tokens_bans_only_the_window():
    import torch
    from tools.run_dialogue_eval import forbid_recent_tokens

    logits = torch.zeros(10)
    forbid_recent_tokens(logits, [3, 5, 7], window=0)
    assert torch.isfinite(logits).all()
    forbid_recent_tokens(logits, [3, 5, 7], window=2)
    assert float(logits[5]) == float("-inf") and float(logits[7]) == float("-inf")
    assert torch.isfinite(logits[3])
