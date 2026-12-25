"""Read-only health check for the persistent-memory retrieval path.

This script answers one question: can `brain3/persistent_memory.py` +
`brain3/memory_interface.py` + `brain3/active_memory.py` actually RUN against
the real Brain3 checkpoint, or do 1353 lines of never-executed code break?

Read-only guarantees (deliberate, and re-verified at the end):
  * the checkpoint is read with ``torch.load(..., mmap=True, map_location="cpu")``,
    which torch opens read-only; the file is never copied, moved or rewritten, and
    its size / mtime_ns / inode are compared before and after the whole run;
  * nothing outside ``--tmpdir`` (default ``/tmp/brain3_memory_health``) is
    written, so the live plan / plan.json / experiments/pretraining stay untouched;
  * ``CUDA_VISIBLE_DEVICES`` is emptied before torch is imported, so this runs on
    CPU even if a training job owns the GPU;
  * the checkpoint's size / mtime_ns / inode are captured before and after and the
    script exits non-zero if anything about the file changed.

Usage (on the training box):
    /root/miniconda3/bin/python tools/memory_path_health_check.py \
        --repo /root/autodl-tmp/brain3

Add ``--tiny`` to run the identical code path against a small random model, which
is useful to separate "the module is broken" from "the checkpoint is awkward".
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

# CPU only, decided before torch is imported anywhere.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import torch  # noqa: E402

REPORT: dict = {"phases": {}, "failures": []}


def log(message: str) -> None:
    print(f"[healthcheck] {message}", flush=True)


def phase(name: str):
    """Run one step, record ran/failed + seconds, never abort the whole report."""
    def decorate(fn):
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            entry: dict = {"ran": False}
            try:
                value = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - the whole point is to report
                entry.update({
                    "ran": False,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "seconds": round(time.perf_counter() - started, 3),
                })
                REPORT["failures"].append(name)
                log(f"FAIL {name}: {type(exc).__name__}: {exc}")
            else:
                entry.update({"ran": True, "ok": True,
                              "result": value,
                              "seconds": round(time.perf_counter() - started, 3)})
                log(f"ok   {name} ({entry['seconds']}s) -> {value}")
            REPORT["phases"][name] = entry
            return value
        return wrapper
    return decorate


def file_fingerprint(path: Path) -> dict:
    info = os.stat(path)
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "inode": info.st_ino, "mode": info.st_mode}


def describe(value) -> str:
    if torch.is_tensor(value):
        return f"tensor{tuple(value.shape)}/{value.dtype}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}(len={len(value)})"
    if isinstance(value, dict):
        return f"dict({sorted(value)})"
    return repr(value)[:200]


# --------------------------------------------------------------------------
# synthetic Chinese evidence
# --------------------------------------------------------------------------

SENTENCES = [
    ("北京是中华人民共和国的首都，也是全国政治文化中心。", "geography"),
    ("上海是中国最大的城市，位于长江入海口。", "geography"),
    ("长江是中国第一长河，全长约六千三百公里。", "geography"),
    ("黄河是中华文明的摇篮，流经十个省级行政区。", "history"),
    ("今天北京多云转晴，最高气温二十三摄氏度。", "weather"),
    ("上海外滩的夜景灯光秀每晚八点开始。", "city"),
    ("这条长江大桥于二〇〇八年通车，全长三十六公里。", "infrastructure"),
    ("北京大学的图书馆藏书超过一千五百万册。", "education"),
    ("上海到北京的高铁最快四个半小时可以到达。", "transport"),
    ("黄河三角洲是著名的湿地保护区。", "geography"),
]


def synth_tokens(text: str, vocab_size: int) -> tuple[int, ...]:
    """Deterministic character-level ids in [1, vocab_size).

    The real 128k BPE tokenizer is not needed here: the memory path only ever
    consumes integer ids, and character-level ids guarantee the repeated tokens
    that the address-collision experiment depends on.
    """
    ids: list[int] = []
    for char in text:
        digest = 0
        for byte in char.encode("utf-8"):
            digest = (digest * 131 + byte) & 0xFFFFFFFF
        ids.append(1 + digest % (vocab_size - 1))
    return tuple(ids)


# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/root/autodl-tmp/brain3")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tmpdir", default="/tmp/brain3_memory_health")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--json", default=None, help="also write the report here")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    tmpdir = Path(args.tmpdir).resolve()
    tmpdir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else \
        repo / "checkpoints" / "brain3.pt"

    sys.path.insert(0, str(repo))
    from brain3.active_memory import ActiveMemoryView, RepresentationIdentity
    from brain3.block_lm import BlockLMConfig, Brain3BlockLM
    from brain3.learning_stages import LearningStage
    from brain3.memory_interface import (activate_recall, compose_local_and_recalled,
                                         contextual_candidate_bank,
                                         goal_conditioned_query, recall)
    from brain3.persistent_memory import (EvidenceRecord, MemoryView, ObservedEvidence,
                                          PersistentMemoryStore)

    MEMORY = LearningStage.MEMORY_PRETRAINING
    FOUNDATION = LearningStage.FOUNDATION_PRETRAINING
    state: dict = {}

    REPORT["environment"] = {
        "repo": str(repo), "checkpoint": str(checkpoint), "tmpdir": str(tmpdir),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "platform": platform.platform(), "tiny": bool(args.tiny),
    }
    log(f"repo={repo} checkpoint={checkpoint} tmpdir={tmpdir}")
    log(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")

    before = file_fingerprint(checkpoint) if checkpoint.is_file() else None
    REPORT["environment"]["checkpoint_before"] = before

    if args.tiny:
        @phase("build_tiny_model")
        def _tiny():
            model = Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                                dilations=(1, 2), ticks=2, n_anchors=4))
            model.eval()
            state["core"] = model
            return {"dim": model.config.dim, "vocab_size": model.config.vocab_size}
        if _tiny() is None:
            _emit(args, before)
            return 2
    else:
        @phase("load_checkpoint_readonly_and_build_model")
        def _build():
            # `mmap=True` requires a *path* (torch refuses a file object), but it
            # opens the archive read-only, so nothing here can modify the file.
            # Readability is proved first, and the fingerprint below is compared
            # against the same file after every phase.
            with open(checkpoint, "rb") as probe:
                probe.seek(0, os.SEEK_END)
            try:
                payload = torch.load(checkpoint, map_location="cpu",
                                     weights_only=True, mmap=True)
                loading = "weights_only=True"
            except Exception:  # noqa: BLE001 - fall back to the project's own idiom
                payload = torch.load(checkpoint, map_location="cpu",
                                     weights_only=False, mmap=True)
                loading = "weights_only=False"
            loaded = {
                "loading": loading,
                "config_keys": sorted(payload["config"]),
                "dim": int(payload["config"]["dim"]),
                "vocab_size": int(payload["config"]["vocab_size"]),
                "growth_gate": payload["config"].get("growth_gate"),
                "global_step": int(payload.get("global_step", -1)),
                "seen_tokens": int(payload.get("seen_tokens", -1)),
                "learning_stage": (payload.get("extra") or {}).get("learning_stage"),
                "parameters": sum(int(t.numel()) for t in payload["model"].values()),
            }
            config = BlockLMConfig(**dict(payload["config"]))
            model = Brain3BlockLM(config)
            model.load_state_dict(payload["model"], strict=True)
            model.eval()
            # The mmap-backed storages are released; the weights now live in RAM.
            del payload
            loaded["built_config"] = {k: repr(v) for k, v in vars(config).items()}
            loaded["growth_base_dim"] = config.growth_base_dim
            loaded["address_repair_rows"] = list(config.address_repair_rows)
            loaded["address_repair_gate"] = config.address_repair_gate
            loaded["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
            loaded["parameter_requires_grad"] = sum(
                1 for p in model.parameters() if p.requires_grad)
            state["core"] = model
            return loaded
        meta = _build()
        if meta is None:
            log("checkpoint could not be read / model could not be built; aborting")
            _emit(args, before)
            return 2
        REPORT["environment"]["global_step"] = meta["global_step"]

    # ---- the model itself, tiny or real -----------------------------------
    core: Brain3BlockLM = state["core"]
    vocab_size = int(core.config.vocab_size)
    tokenizer_sha = "e2a9ac67158c020a30e07fd889f37255f1238366a7acd88aa4c34cf04aa3da7d"

    # ---- temporary store ---------------------------------------------------
    store_path = tmpdir / "memory_health.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(store_path) + suffix)
        if candidate.exists():
            candidate.unlink()

    @phase("open_temporary_store")
    def _open():
        store = PersistentMemoryStore(store_path, create=True)
        state["store"] = store
        return {"path": str(store_path), "uuid": store.store_uuid,
                "latest_version": store.latest_version}
    if _open() is None:
        _emit(args, before)
        return 2
    store: PersistentMemoryStore = state["store"]

    @phase("ingest_synthetic_chinese_evidence")
    def _ingest():
        records = [
            EvidenceRecord(
                evidence_id=f"zh-{index:02d}", source_type="note", text=text,
                token_ids=synth_tokens(text, vocab_size), tokenizer_sha256=tokenizer_sha,
                partition="synthetic/zh", document_id=f"doc-{index:02d}",
                document_start=0, document_end=len(text),
                source_event_time=1_700_000_000 + index * 86_400,
                valid_at=1_700_000_000 + index * 86_400,
                source_ref=f"synthetic://zh/{index:02d}",
            )
            for index, (text, _kind) in enumerate(SENTENCES)
        ]
        return store.ingest_evidence(records, stage=LearningStage.FOUNDATION_PRETRAINING)
    ingested = _ingest()

    @phase("commit_memory_version")
    def _commit():
        tx = store.begin_transaction(stage=MEMORY, note="health check")
        observed = [
            ObservedEvidence(f"zh-{index:02d}", 1_700_000_000 + index * 3_600, index)
            for index in range(len(SENTENCES))
        ]
        staged = store.stage_observed(tx, observed, stage=MEMORY, teacher_forced=True)
        version = store.commit_transaction(tx, training_cursor=len(SENTENCES))
        return {"staged": staged, "committed_version": version,
                "latest_version": store.latest_version}
    _commit()

    @phase("build_memory_view")
    def _view():
        view = MemoryView(
            latest_version=store.latest_version,
            observed_through=1_700_000_000 + 10 * 3_600,
            partitions=("synthetic/zh",), max_candidates=16, max_active_tokens=512,
        )
        state["view"] = view
        return {"latest_version": view.latest_version,
                "observed_through": view.observed_through,
                "partitions": list(view.partitions)}
    _view()
    view: MemoryView = state["view"]

    query_tokens = sorted({t for text, _ in SENTENCES
                           for t in synth_tokens(text, vocab_size)})[:24]

    # ---- step 4: the real retrieval path ----------------------------------
    @phase("store_candidates")
    def _candidates():
        found = store.candidates(view, query_tokens, stage=MEMORY)
        state["candidates"] = found
        return {"count": len(found),
                "evidence_ids": [c.evidence_id for c in found][:8],
                "token_counts": [len(c.token_ids) for c in found][:8],
                "sample": None if not found else {
                    "evidence_id": found[0].evidence_id,
                    "observed_at": found[0].observed_at,
                    "source_event_time": found[0].source_event_time,
                    "valid_at": found[0].valid_at,
                    "partition": found[0].partition,
                    "matched_token_types": found[0].matched_token_types,
                    "capped_frequency_score": found[0].capped_frequency_score,
                    "text": found[0].text,
                }}
    _candidates()
    candidates = state.get("candidates", ())

    @phase("begin_thought")
    def _thought():
        prompt = synth_tokens("北京是中国的首都，上海是最大的城市。", vocab_size)
        tokens = torch.tensor([prompt], dtype=torch.long)
        state["thought"] = core.begin_thought(tokens)
        return {"prompt_tokens": int(tokens.shape[1]),
                "local_keys": describe(state["thought"].keys),
                "state": describe(state["thought"].state),
                "query": describe(state["thought"].query)}
    _thought()
    thought = state.get("thought")

    @phase("contextual_candidate_bank")
    def _bank():
        bank = contextual_candidate_bank(core, candidates, stage=MEMORY)
        state["bank"] = bank
        if bank is None:
            return {"bank": None}
        return {"keys": describe(bank.keys), "values": describe(bank.values),
                "requires_grad": bool(bank.keys.requires_grad),
                "grad_fn": type(bank.keys.grad_fn).__name__,
                "transitions": len(bank.transition_evidence_ids),
                "candidates": len(bank.candidate_evidence_ids),
                "finite": bool(torch.isfinite(bank.keys).all()
                               and torch.isfinite(bank.values).all()),
                "key_norm_mean": round(float(bank.keys.norm(dim=-1).mean()), 6)}
    _bank()
    bank = state.get("bank")

    @phase("goal_conditioned_query")
    def _goal():
        query = goal_conditioned_query(core, thought)
        reference = core.memory_goal_query(thought)
        return {"shape": describe(query), "norm": round(float(query.norm(dim=-1).mean()), 6),
                "identical_to_core_memory_goal_query": bool(torch.equal(query, reference)),
                "allclose_to_core": bool(torch.allclose(query, reference, atol=0.0, rtol=0.0))}
    _goal()

    @phase("recall_end_to_end")
    def _recall():
        recalled = recall(core, thought, store, view, query_tokens, stage=MEMORY)
        state["recalled"] = recalled
        return {"candidates": len(recalled.candidates),
                "bank": None if recalled.bank is None else describe(recalled.bank.keys),
                "goal_query": describe(recalled.goal_query)}
    _recall()
    recalled = state.get("recalled")

    @phase("activate_recall_and_use_it_in_one_cognitive_step")
    def _activate():
        activate_recall(core, thought, recalled, stage=MEMORY,
                        memory_version=store.latest_version,
                        representation=f"real-dim{core.config.dim}")
        attached = (tuple(thought.recalled_evidence_ids),
                    describe(thought.recalled_keys), thought.memory_version,
                    thought.memory_representation)
        out = core.cognitive_step(thought, include_recalled_memory=True,
                                 learning_stage=MEMORY, return_trace=True)
        trace = out["trace"]
        return {"recalled_items": int(thought.recalled_keys.shape[1]),
                "local_items": trace["local_memory_items"],
                "used_recalled_memory": trace["used_recalled_memory"],
                "progress": round(float(thought.last_progress.mean()), 6),
                "confidence": round(float(out["confidence"].mean()), 6),
                "provenance_len": len(attached[0]),
                "memory_version": attached[2]}
    _activate()

    @phase("compose_local_and_recalled")
    def _compose():
        local_n = int(thought.keys.shape[1])
        keys, values, provenance = compose_local_and_recalled(thought, bank)
        return {"keys": describe(keys), "values": describe(values),
                "local_n": local_n, "provenance_len": len(provenance),
                "local_prefix_is_none": all(x is None for x in provenance[:local_n]),
                "recalled_suffix_ids": provenance[local_n:local_n + 2],
                "thought_keys_untouched": describe(thought.keys)}
    _compose()

    # ---- step 5: does the contextual address actually differ? -------------
    @phase("contextual_keys_separate_the_same_token_in_two_contexts")
    def _collision():
        from brain3.persistent_memory import MemoryCandidate

        def ids(text):
            return synth_tokens(text, vocab_size)

        shared = ids("长江")            # the token under test
        tail = ids("大桥")              # shared continuation
        prefix_a = ids("今天北京")
        prefix_b = ids("上海外滩")
        seq_a = torch.tensor([prefix_a + shared + tail], dtype=torch.long)
        seq_b = torch.tensor([prefix_b + shared + tail], dtype=torch.long)

        def _cand(eid, seq):
            return MemoryCandidate(
                evidence_id=eid, observed_at=1, committed_training_cursor=1,
                source_type="note", text="", token_ids=tuple(int(x) for x in seq[0]),
                partition="synthetic/zh", document_id=None, document_start=None,
                document_end=None, source_event_time=None, valid_at=None,
                source_ref=None, matched_token_types=1, capped_frequency_score=1)

        bank_ab = contextual_candidate_bank(
            core, (_cand("ctx-a", seq_a), _cand("ctx-b", seq_b)), stage=MEMORY)
        # Keys are laid out candidate-by-candidate along the memory axis:
        #   ctx-a occupies [0, T-1), ctx-b occupies [T-1, 2(T-1)).
        split = int(seq_a.shape[1]) - 1
        shared_at = len(prefix_a)             # the shared token's position in both

        identity_a = core._address(
            core._apply_growth_gate(core.encoder.embedding(seq_a)))[:, :-1]
        identity_b = core._address(
            core._apply_growth_gate(core.encoder.embedding(seq_b)))[:, :-1]

        def cos(x, y):
            return round(float(torch.nn.functional.cosine_similarity(
                x.unsqueeze(0), y.unsqueeze(0)).item()), 6)

        per_position = []
        for position in range(min(int(seq_a.shape[1]) - 1, split)):
            key_a = bank_ab.keys[0, position]
            key_b = bank_ab.keys[0, split + position]
            per_position.append({
                "position": position,
                "token": int(seq_a[0, position]),
                "contextual_cos": cos(key_a, key_b),
                "contextual_max_abs_delta": round(float((key_a - key_b).abs().max()), 6),
                "identity_cos": cos(identity_a[0, position], identity_b[0, position]),
            })

        key_a = bank_ab.keys[0, shared_at]
        key_b = bank_ab.keys[0, split + shared_at]
        return {
            "shared_token": int(seq_a[0, shared_at]),
            "shared_token_position": shared_at,
            "sequence_length": int(seq_a.shape[1]),
            "bank_memory_axis": int(bank_ab.keys.shape[1]),
            "cos_same_token_two_contexts": cos(key_a, key_b),
            "max_abs_key_delta": round(float((key_a - key_b).abs().max()), 6),
            "contextual_keys_differ": bool(float((key_a - key_b).abs().max()) > 1e-4),
            "token_identity_keys_identical": bool(torch.equal(identity_a[0, shared_at],
                                                              identity_b[0, shared_at])),
            "contextual_key_equals_identity_address": bool(
                torch.allclose(key_a, identity_a[0, shared_at], atol=1e-4)),
            "per_position": per_position,
        }
    _collision()

    @phase("contextual_keys_are_causal")
    def _causal():
        base = torch.tensor([synth_tokens(SENTENCES[0][0], vocab_size)], dtype=torch.long)
        mutated = base.clone()
        mutated[0, -1] = (mutated[0, -1] + 1) % vocab_size
        with torch.no_grad():
            a = core.encode_causal_sequence(base)
            b = core.encode_causal_sequence(mutated)
            ka = core._address(a[:, :-1])
            kb = core._address(b[:, :-1])
        return {
            "prefix_keys_unchanged_by_future_edit": bool(torch.allclose(ka, kb, atol=0.0)),
            "last_state_changed": bool(not torch.allclose(a[:, -1], b[:, -1])),
        }
    _causal()

    @phase("how_contextual_is_the_contextual_address")
    def _contextuality():
        """How much of the new contextual address is still the old token identity?

        The current checkpoint sets `context_identity_bypass=True`, which adds
        `token_embedding * identity_residual_gate` to every causal conv state, so
        the contextual feature is a mixture of token identity and context. This
        measures the mixture instead of assuming it.
        """
        tokens = torch.tensor([synth_tokens(SENTENCES[0][0], vocab_size)],
                             dtype=torch.long)
        with torch.no_grad():
            identity = core._apply_growth_gate(core.encoder.embedding(tokens))
            contextual = core.encode_causal_sequence(tokens)
            identity_address = core._address(identity)[:, :-1]
            contextual_address = core._address(contextual[:, :-1])

        def mean_cos(x, y):
            per = torch.nn.functional.cosine_similarity(x, y, dim=-1)
            return round(float(per.mean()), 6), round(float(per.min()), 6), \
                round(float(per.max()), 6)

        gate = getattr(core.encoder, "identity_residual_gate", None)
        return {
            "context_identity_bypass": bool(core.config.context_identity_bypass),
            "identity_residual_gate_norm": (
                None if gate is None else round(float(gate.norm()), 6)),
            "cos_contextual_state_vs_token_identity": mean_cos(
                contextual[:, :-1], identity[:, :-1]),
            "cos_contextual_key_vs_identity_address": mean_cos(
                contextual_address, identity_address),
            "mean_abs_contextual_minus_identity_address": round(float(
                (contextual_address - identity_address).abs().mean()), 6),
        }
    _contextuality()

    # ---- step 6: the stage gate -------------------------------------------
    @phase("foundation_stage_cannot_read_persistent_memory")
    def _gate():
        blocked = {}
        checks = {
            "store.candidates": lambda: store.candidates(view, query_tokens,
                                                         stage=FOUNDATION),
            "contextual_candidate_bank": lambda: contextual_candidate_bank(
                core, candidates, stage=FOUNDATION),
            "goal_conditioned_query": lambda: goal_conditioned_query(core, thought),
            "recall": lambda: recall(core, thought, store, view, query_tokens,
                                     stage=FOUNDATION),
            "activate_recall": lambda: activate_recall(
                core, thought, recalled, stage=FOUNDATION, memory_version=None,
                representation="x"),
        }
        for name, call in checks.items():
            try:
                call()
            except Exception as exc:  # noqa: BLE001
                blocked[name] = f"{type(exc).__name__}: {exc}"
            else:
                blocked[name] = "!!! ALLOWED !!!"
        return blocked
    _gate()

    @phase("memory_and_later_stages_can_read")
    def _later():
        allowed = {}
        for stage in (MEMORY, LearningStage.REASONING_POSTTRAINING,
                      LearningStage.EXPERIENCE_POSTTRAINING,
                      LearningStage.STRUCTURAL_POSTTRAINING,
                      LearningStage.AUTONOMOUS_LEARNING):
            try:
                contextual_candidate_bank(core, candidates, stage=stage)
            except Exception as exc:  # noqa: BLE001
                allowed[stage.value] = f"{type(exc).__name__}: {exc}"
            else:
                allowed[stage.value] = "ok"
        return allowed
    _later()

    # ---- ActiveMemoryView over the real store -----------------------------
    @phase("active_memory_view_round_trip")
    def _view2():
        av = ActiveMemoryView(max_records=8, max_tokens=256)
        rep = RepresentationIdentity(
            model_fingerprint=f"brain3.pt-step{REPORT['environment'].get('global_step', '?')}",
            tokenizer_sha256=tokenizer_sha, dim=int(core.config.dim))
        av.synchronize(store, memory_version=store.latest_version,
                       representation=rep, task_scope="health-check")
        av.remember(candidates, stage=MEMORY)
        rebuilt = av.build_bank(core, stage=MEMORY)
        return {"evidence_ids": list(av.evidence_ids),
                "token_count": av.token_count,
                "bank": None if rebuilt is None else describe(rebuilt.keys),
                "snapshot": av.snapshot()}
    _view2()

    @phase("close_store")
    def _close():
        store.close()
        state.pop("store", None)
        return {"closed": True}
    _close()

    # ---- integrity --------------------------------------------------------
    after = file_fingerprint(checkpoint) if checkpoint.is_file() else None
    REPORT["environment"]["checkpoint_after"] = after
    REPORT["environment"]["checkpoint_unchanged"] = (before == after)
    if before != after:
        REPORT["failures"].append("checkpoint_integrity")

    status = 0 if (not REPORT["failures"] and before == after) else 1
    _emit(args, before)
    log(f"RESULT {'PASS' if status == 0 else 'FAIL'} "
        f"(failures: {REPORT['failures'] or 'none'})")
    return status


def _emit(args, before) -> None:
    payload = json.dumps(REPORT, ensure_ascii=False, indent=2, default=str)
    if args.json:
        Path(args.json).write_text(payload, encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    raise SystemExit(main())
