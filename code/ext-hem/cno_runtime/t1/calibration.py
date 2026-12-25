"""C0/C3/C4/C4b/C6/C7 判据执行与 receipt 生成。

三分支固定（预注册）：通过 = C0..C8 全过；失败 = 任一 C4/C4b/C6 不成立；
不可判定 = 任一 C0/C3/C7 不成立。C1/C2/C5/C8 由 world / identifiability / continuity / trivial 各自报告，
由 runner 合并成最终三分支。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import instrument, spec
from .world import KIND_KNOWN_POSITIVE, KIND_NULL, World


@dataclass
class Criterion:
    name: str
    ok: bool
    detail: str


@dataclass
class CalibrationRun:
    world_kind: str
    seeds: list[int]
    floors: dict[str, float]
    per_seed: dict[str, dict] = field(default_factory=dict)
    criteria: list[Criterion] = field(default_factory=list)
    verdict: str = "INCONCLUSIVE"

    def to_dict(self) -> dict:
        return {
            "world_kind": self.world_kind,
            "seeds": self.seeds,
            "floors": self.floors,
            "per_seed": self.per_seed,
            "criteria": [asdict(c) for c in self.criteria],
            "verdict": self.verdict,
        }


def _seed_stats(run: dict) -> dict:
    return {arm: {"final_ce": result.per_block_ce[-1] if result.per_block_ce else None,
                  "tail_ce": instrument.tail_mean(result.per_block_ce, 64)} for arm, result in run.items()}


def calibrate(kind: str, seeds: list[int], episodes: int, block_steps: int,
              resamples: int = 5000, bootstrap_seed: int = 20261101,
              tail: int = 64) -> CalibrationRun:
    th = spec.thresholds()
    tol = th["C0_floor_tolerance_nats"]
    world0 = World(seed=seeds[0], kind=kind)
    cells = instrument.build_grid(world0)
    floors = instrument.exact_floors(world0)
    instrument.check_floors_against_manifest(world0, floors)

    out = CalibrationRun(world_kind=kind, seeds=list(seeds), floors=floors)
    delta_nn: list[float] = []
    delta_rand: list[float] = []
    delta_frozen: list[float] = []
    tvs: list[float] = []
    c0_bad: list[str] = []
    for seed in seeds:
        world = World(seed=seed, kind=kind)
        run = instrument.run_all_arms(world, episodes=episodes, block_steps=block_steps)
        stats = _seed_stats(run)
        out.per_seed[str(seed)] = stats
        for arm, floor in (("learning", floors["learning"]),
                           ("random_action", floors["learning"]),
                           ("no_next_action", floors["no_next_action"]),
                           ("frozen_learning", floors["frozen_learning"])):
            gap_floor = abs(stats[arm]["tail_ce"] - floor)
            if gap_floor > tol:
                c0_bad.append(f"seed{seed}/{arm}: |{stats[arm]['tail_ce']:.6f} - {floor:.6f}| = {gap_floor:.6f}")
        delta_nn.append(stats["no_next_action"]["tail_ce"] - stats["learning"]["tail_ce"])
        delta_rand.append(stats["random_action"]["tail_ce"] - stats["learning"]["tail_ce"])
        delta_frozen.append(stats["frozen_learning"]["tail_ce"] - stats["learning"]["tail_ce"])
        tvs.append(instrument.weighted_tv(run["learning"].final_pred,
                                         run["random_action"].final_pred, cells))

    def aggregate(values: list[float]) -> dict:
        point = sum(values) / len(values)
        lo, hi = instrument.cluster_bootstrap(values, resamples, bootstrap_seed)
        return {"point": point, "lo": lo, "hi": hi, "half_width": instrument.half_width(lo, hi),
                "sd": instrument.stdev(values), "values": values}

    agg_nn = aggregate(delta_nn)
    agg_rand = aggregate(delta_rand)
    agg_frozen = aggregate(delta_frozen)

    out.criteria.append(Criterion(
        "C0_floor_precondition", not c0_bad,
        "all four arms within floor tolerance" if not c0_bad else "; ".join(c0_bad[:4])))
    out.criteria.append(Criterion(
        "C7_precision", agg_nn["half_width"] <= th["C7_half_width_max_nats"]
        and agg_nn["sd"] <= spec.statistics()["sd_bound_nats"],
        f"half_width={agg_nn['half_width']:.6f} sd={agg_nn['sd']:.6f}"))

    if kind == KIND_KNOWN_POSITIVE:
        out.criteria.append(Criterion(
            "C4_control_information",
            agg_nn["point"] >= th["C4_threshold_nats"] and agg_nn["lo"] > th["C4_threshold_nats"],
            f"delta(no_next) point={agg_nn['point']:.6f} lo={agg_nn['lo']:.6f} "
            f"threshold={th['C4_threshold_nats']}"))
        mean_gap_random = abs(
            sum(x["random_action"]["tail_ce"] - x["learning"]["tail_ce"]
                for x in out.per_seed.values()) / len(out.per_seed))
        out.criteria.append(Criterion(
            "C4b_cross_distribution",
            max(tvs) <= th["C4b_tv_max"] and mean_gap_random <= th["C4b_abs_max"],
            f"max TV={max(tvs):.6f} (<= {th['C4b_tv_max']}); "
            f"mean|e_cond(random) - e_cond(learning)|={mean_gap_random:.6f} "
            f"(<= {th['C4b_abs_max']})"))
        out.criteria.append(Criterion(
            "C6_frozen_control",
            agg_frozen["point"] >= th["C6_threshold_nats"] and agg_frozen["lo"] > th["C6_threshold_nats"],
            f"delta(frozen) point={agg_frozen['point']:.6f} lo={agg_frozen['lo']:.6f}"))
    else:
        out.criteria.append(Criterion(
            "C3_null_calibration",
            abs(agg_nn["point"]) <= th["C3_null_abs_point_max"]
            and agg_nn["half_width"] <= th["C7_half_width_max_nats"],
            f"delta(no_next) point={agg_nn['point']:.6f} half_width={agg_nn['half_width']:.6f}"))

    hard_fail_names = {"C4_control_information", "C4b_cross_distribution", "C6_frozen_control"}
    failed = [c.name for c in out.criteria if not c.ok]
    if any(name in hard_fail_names for name in failed):
        out.verdict = "FAIL"
    elif failed:
        out.verdict = "INCONCLUSIVE"
    else:
        out.verdict = "PASS"
    return out