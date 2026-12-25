"""Bounded runs and character experience for the same persistent core."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checkpoint import CheckpointError
from .core import CoreConfig, SeedCore
from .gate import BirthSpec, GoalSpec, GateError, FiniteContract
from .organ import ToySignalOrgan, CharacterOrgan
from .runtime import SeedRuntime, DEFAULT_TRIAL_FEEDBACKS
from .schema import sha256_json
from .future import PriorSpec, FutureQuantum


def _count(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _nonnegative_count(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return result


def cmd_demo(args: argparse.Namespace) -> int:
    init_names = (
        "seed", "nodes", "edges", "learning_rate", "exploration",
        "checkpoint_every", "budget", "signal", "drift", "gain",
    )
    if args.resume and any(getattr(args, key) is not None for key in init_names):
        raise ValueError("--resume restores saved configuration; omit initialization options")
    config_fields = {
        "seed": "seed", "nodes": "initial_nodes", "edges": "initial_edges",
        "learning_rate": "learning_rate", "exploration": "exploration",
    }
    core = SeedCore(CoreConfig(**{
        field: getattr(args, arg) for arg, field in config_fields.items()
        if getattr(args, arg) is not None
    }))
    organ_fields = {"signal": "signal", "drift": "drift", "gain": "action_gain"}
    organ = ToySignalOrgan(**{
        field: getattr(args, arg) for arg, field in organ_fields.items()
        if getattr(args, arg) is not None
    })
    runtime = SeedRuntime.local(
        core, organ, checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every if args.checkpoint_every is not None else 32,
        budget=args.budget if args.budget is not None else 1000.0,
    )
    if args.resume:
        if not runtime.restore_latest():
            raise CheckpointError("no checkpoint to resume")
        if runtime.halted is not None:
            raise RuntimeError(f"saved runtime is halted: {runtime.halted}")
    elif runtime.checkpoints is not None and runtime.checkpoints.latest() is not None:
        raise CheckpointError("checkpoint already exists; use --resume or an empty directory")
    if args.target is not None:
        runtime.set_goals({"obs.signal": args.target})
    start_step = runtime.core.step_index
    start_digest = runtime.state_digest()
    try:
        for _ in range(args.steps):
            record = runtime.tick()
            if not args.quiet:
                print(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False))
            if record.get("status") == "WAITING_AUTHORIZATION":
                break
    finally:
        runtime.save_checkpoint()
    summary = {
        "kind": "summary", "start_step": start_step, "end_step": runtime.core.step_index,
        "start_runtime_digest": start_digest, "runtime_digest": runtime.state_digest(),
        "core_digest": runtime.core.state_digest(), "budget": str(runtime.remaining_budget),
        "nodes": runtime.core.node_count, "edges": runtime.core.edge_count,
        "rewrites": runtime.core.rewrite_count, "search_cursor": runtime.core.search_cursor,
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


def _parameter_digest(core: SeedCore) -> str:
    state = core.state_dict()
    parameters = {key: state[key] for key in (
        "input_weights", "gate_weights", "prediction_weights", "prediction_bias",
        "observation_effects", "action_effects", "conditional_effects",
    )}
    parameters["edges"] = [[edge[key] for key in ("source", "target", "weight")]
                           for edge in state["edges"]]
    parameters["node_biases"] = [node["bias"] for node in state["nodes"]]
    return sha256_json(parameters)


def cmd_teach(args: argparse.Namespace) -> int:
    if args.resume and (args.seed is not None or args.budget is not None):
        raise ValueError("--resume inherits the saved seed and budget")
    if args.resume and args.birth is not None and not args.adopt_birth:
        raise ValueError("--resume inherits its saved birth; --adopt-birth explicitly migrates old state")
    if args.adopt_birth and not args.resume:
        raise ValueError("--adopt-birth requires --resume")
    data = b""
    if args.text is not None:
        data = args.text.encode("utf-8")
    elif args.file is not None:
        with args.file.open("rb") as source:
            data = source.read(4097)
    elif not args.resume and args.steps is None:
        raise ValueError("supply --text, --file, --steps, or --resume")
    organ = CharacterOrgan()
    core = SeedCore(CoreConfig(**({"seed": args.seed} if args.seed is not None else {})))
    options = {"checkpoint_dir": args.checkpoint_dir,
               "budget": 1000.0 if args.budget is None else args.budget}
    runtime = (SeedRuntime(core, organ, birth=BirthSpec(**json.loads(args.birth.read_text(encoding="utf-8"))),
                           **options) if args.birth is not None else
               SeedRuntime.local(core, organ, **options))
    if args.resume:
        if not runtime.restore_latest(adopt_birth=args.adopt_birth):
            raise CheckpointError("no checkpoint to resume")
        if runtime.halted is not None or runtime.pending_effect is not None:
            raise RuntimeError("saved external outcome requires reconciliation before teaching")
    elif runtime.checkpoints.latest() is not None:
        raise CheckpointError("state exists; use --resume or an empty directory")
    pending_before = max(0, len(getattr(organ, "queue", []))
                         - int(getattr(organ, "cursor", 0)))
    if data:
        # Reject oversized input before any command below can persist a new lesson,
        # goal, resource grant, or evaluation.
        organ.feed(data)
    if args.add_budget is not None or args.capacities is not None:
        if not args.grant_id:
            raise ValueError("resource supply requires a unique --grant-id")
        capacities = (json.loads(args.capacities.read_text(encoding="utf-8"))
                      if args.capacities is not None else {})
        runtime.grant_resources(args.grant_id, args.add_budget or 0.0, capacities, authority="owner")
    elif args.grant_id:
        raise ValueError("--grant-id requires a resource supply")
    if args.goal_feedback:
        if runtime.goal != GoalSpec.feedback():
            runtime.set_goal(GoalSpec.feedback(), authority="owner")
    elif args.goal_file is not None:
        runtime.set_goal(GoalSpec(**json.loads(args.goal_file.read_text(encoding="utf-8"))),
                         authority="owner")
    if args.future_file is not None:
        future = json.loads(args.future_file.read_text(encoding="utf-8"))
        if not isinstance(future, dict) or set(future) != {"prior", "quantum"}:
            raise ValueError("future authorization requires prior and quantum")
        runtime.authorize_future(PriorSpec(**future["prior"]), FutureQuantum(**future["quantum"]),
                                 authority="owner")
    if args.feedback is not None:
        evaluation = json.loads(args.feedback.read_text(encoding="utf-8"))
        allowed = {"evaluation_id", "value", "command_id", "lesson_id"}
        if (not isinstance(evaluation, dict) or set(evaluation) - allowed
                or "evaluation_id" not in evaluation or "value" not in evaluation):
            raise ValueError("feedback requires evaluation_id, value, and one command_id or lesson_id")
        runtime.feedback(**evaluation, authority="owner", trial_feedbacks=args.trial_feedbacks)

    current_settled = (runtime._lesson_has_evaluation(runtime.lesson_id)
                       or not runtime._lesson_is_contiguous(runtime.lesson_id))
    will_step = (args.steps > 0 if args.steps is not None
                 else not (args.feedback is not None and not data))
    selected_lesson = None
    if args.lesson_id is not None:
        selected_lesson = args.lesson_id
    elif (data and not (pending_before and runtime.lesson_id is not None
                        and not current_settled)):
        selected_lesson = f"lesson.{runtime.sequence + 1}"
    elif will_step and (runtime.lesson_id is None or current_settled):
        selected_lesson = f"lesson.{runtime.sequence + 1}"
    if selected_lesson is not None:
        runtime.begin_lesson(selected_lesson)
    # Save accepted input before any output; recovery never re-feeds a lesson.
    runtime.save_checkpoint()
    start_step = runtime.core.step_index
    before = _parameter_digest(runtime.core)
    output_bytes = bytearray()
    if args.steps is not None:
        steps = args.steps
    elif args.feedback is not None and not data:
        steps = 0
    else:
        steps = max(1, len(organ.queue) - organ.cursor)
    record = None
    try:
        for _ in range(steps):
            next_record = runtime.tick()
            if next_record.get("status") == "WAITING_AUTHORIZATION":
                if not args.quiet:
                    print(json.dumps(next_record, ensure_ascii=False, sort_keys=True, allow_nan=False))
                break
            record = next_record
            actions = record["actions"]
            emitted = b""
            if actions.get("write.present", -1.0) > 0.0:
                emitted = bytes([sum(
                    1 << i for i in range(8)
                    if actions.get(f"write.bit.{i}", -1.0) > 0.0
                )])
            output_bytes.extend(emitted)
            if not args.quiet:
                print(json.dumps({
                    "kind": "experience", "step": record["step"],
                    "bytes_read_total": organ.bytes_read,
                    "output_hex": emitted.hex(),
                    "prediction_error": record["error"],
                }, ensure_ascii=False, sort_keys=True, allow_nan=False))
    finally:
        runtime.save_checkpoint()
    command_ids = runtime.lesson_command_ids()
    summary = {
        "kind": "summary", "start_step": start_step, "end_step": runtime.core.step_index,
        "runtime_digest": runtime.state_digest(), "core_digest": runtime.core.state_digest(),
        "parameter_digest": _parameter_digest(runtime.core),
        "parameters_changed": before != _parameter_digest(runtime.core),
        "bytes_read_total": organ.bytes_read, "bytes_pending": len(organ.queue) - organ.cursor,
        "output_hex": bytes(output_bytes).hex(),
        "prediction_error_last": record["error"] if record else None,
        "budget": str(runtime.remaining_budget), "authorized_goals": runtime.goals,
        "goal_kind": runtime.goal.kind, "goal_digest": runtime.goal.digest,
        "goal_epoch": runtime.goal_epoch, "goal_role": runtime.goal.role,
        "history_goal_authorized": runtime.goal.history is not None,
        "causal_prior_authorized": runtime.future is not None,
        "rewrite_status": runtime.rewrite_status.get("status") if runtime.rewrite_status else None,
        "evaluations": len(runtime.evaluations),
        "grants": len(runtime.grants),
        "lesson_id": runtime.lesson_id,
        "first_command_id": (command_ids[0] if command_ids else None),
        "last_command_id": (command_ids[-1] if command_ids else
                             (record["command_id"] if record else None)),
        "lesson_command_count": len(command_ids),
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


def cmd_life(args: argparse.Namespace) -> int:
    """Give the existing character subject a finite internal working period."""
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=args.checkpoint_dir)
    if not runtime.restore_latest():
        raise CheckpointError("existing subject checkpoint required")
    result = runtime.run_life(opportunities=args.opportunities,
                              resource_limit=args.resource_limit,
                              trial_feedbacks=args.trial_feedbacks)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m mind_seed.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="run a bounded numeric organ, or resume its saved state")
    demo.add_argument("--steps", type=_count, default=256, help="additional steps to execute")
    demo.add_argument("--resume", action="store_true")
    demo.add_argument("--quiet", action="store_true", help="print only the final summary")
    demo.add_argument("--seed", type=int)
    demo.add_argument("--nodes", type=_count)
    demo.add_argument("--edges", type=int)
    demo.add_argument("--learning-rate", type=float)
    demo.add_argument("--exploration", type=float)
    demo.add_argument("--target", type=float, help="numeric observation goal in [-1, 1]")
    demo.add_argument("--signal", type=float)
    demo.add_argument("--drift", type=float)
    demo.add_argument("--gain", type=float)
    demo.add_argument("--budget", type=float)
    demo.add_argument("--checkpoint-dir", default="work/demo_checkpoints")
    demo.add_argument("--checkpoint-every", type=_count)
    demo.set_defaults(func=cmd_demo)
    teach = sub.add_parser("teach", help="feed raw UTF-8 bytes without resetting the core")
    source = teach.add_mutually_exclusive_group()
    source.add_argument("--text", help="encode exactly this text as UTF-8; add no delimiters")
    source.add_argument("--file", type=Path, help="read at most 4096 raw bytes from a file")
    teach.add_argument("--steps", type=_nonnegative_count,
                       help="finite compute ticks; default: consume pending bytes")
    teach.add_argument("--future-file", type=Path,
                       help="explicit authorized causal PriorSpec and finite proof work limits")
    teach.add_argument("--resume", action="store_true")
    teach.add_argument("--quiet", action="store_true", help="print only the final JSON summary")
    teach.add_argument("--seed", type=int)
    teach.add_argument("--budget", type=float)
    teach.add_argument("--birth", type=Path, help="explicit bounded birth contract for a new subject")
    teach.add_argument("--adopt-birth", action="store_true",
                       help="explicitly adopt a schema 1/2 subject under the selected birth contract")
    task = teach.add_mutually_exclusive_group()
    task.add_argument("--goal-feedback", action="store_true",
                      help="authorize the owner's evaluations as the current task")
    task.add_argument("--goal-file", type=Path, help="authorize a GoalSpec with optional history definition and pi_G")
    teach.add_argument("--feedback", type=Path, help="trusted local evaluation of an actual command")
    teach.add_argument("--trial-feedbacks", type=_count, default=DEFAULT_TRIAL_FEEDBACKS,
                       help="new actual feedback samples before evaluating a structural trial")
    teach.add_argument("--lesson-id", help="persistent identity for this teaching segment")
    teach.add_argument("--add-budget", type=float, help="explicit additional logical resources")
    teach.add_argument("--capacities", type=Path, help="JSON resource capacity increases")
    teach.add_argument("--grant-id", help="idempotent resource supply identity")
    teach.add_argument("--checkpoint-dir", type=Path, default=Path("work/character_subject"))
    teach.set_defaults(func=cmd_teach)
    life = sub.add_parser("life", help="give an existing subject bounded internal compute and growth opportunities")
    life.add_argument("--checkpoint-dir", type=Path, required=True)
    life.add_argument("--opportunities", type=_count, required=True)
    life.add_argument("--resource-limit", required=True,
                      help="maximum logical resource spend; never grants additional resources")
    life.add_argument("--trial-feedbacks", type=_count, default=DEFAULT_TRIAL_FEEDBACKS)
    life.set_defaults(func=cmd_life)
    contract = sub.add_parser("contract", help="run the same core under an explicit finite contract")
    contract.add_argument("--contract", type=Path)
    contract.add_argument("--resume", action="store_true")
    contract.add_argument("--steps", type=_count, default=32)
    contract.add_argument("--budget", type=float, default=1000.0)
    contract.add_argument("--checkpoint-dir", type=Path, required=True)
    contract.set_defaults(func=cmd_contract)
    return parser


def cmd_contract(args):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                          ToySignalOrgan(), budget=args.budget, checkpoint_dir=args.checkpoint_dir)
    if args.resume:
        if args.contract is not None:
            raise ValueError("resume inherits the saved authorized contract")
        if not runtime.restore_latest():
            raise CheckpointError("no checkpoint to resume")
    else:
        if runtime.checkpoints.latest() is not None:
            raise CheckpointError("state exists; use --resume")
        if args.contract is None:
            raise ValueError("a new organism needs an explicit contract file")
        runtime.authorize_contract(FiniteContract(**json.loads(args.contract.read_text(encoding="utf-8"))))
    accepted = 0
    for _ in range(args.steps):
        result = runtime.search_once()
        accepted += int(result["accepted"])
    print(json.dumps({"steps": args.steps, "accepted_rewrites": accepted,
                      "search_cursor": runtime.core.search_cursor,
                      "rewrites": runtime.core.rewrite_count,
                      "runtime_digest": runtime.state_digest()}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (CheckpointError, GateError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
