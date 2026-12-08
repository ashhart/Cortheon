"""Cortheon Climb — Automated Closed-Loop Pareto Hill-Climber (`cortheon climb`).

Unifies Cortheon's verified runtime (`FlashForge` / `ReasonForge v5` with SSE streaming
cancellation, speculative sandbox execution, and adaptive compute), `SkillForge`
(ACE/GEPA counterexample-guided rules & hygiene guards), `flywheel.jsonl`, and
`Evolve v2` (weighted contrastive curriculum + exact McNemar/Wilson statistics) into
one closed-loop self-improvement engine:

  1. **Strict Train / Holdout Split (`load_climb_suite`, `split_train_holdout`):**
     Failures and Wave-2 rescues are mined strictly from `train` tasks; candidate
     mutations are gated strictly on the frozen `holdout` split (anti-overfitting).
  2. **Multi-Objective Fail-Closed Pareto Gate (`compare_pareto`):**
     Promotes a candidate ONLY if it strictly improves holdout accuracy (with bounded
     regressions and optional exact McNemar p-value threshold) OR maintains exact
     holdout accuracy (`n10 == 0`) while strictly improving wall-clock speedup or
     complete-usage token cost. Incomplete token counts from cancelled calls
     (`usage_complete=False`) can NEVER masquerade as token-efficiency wins.
  3. **Targeted Mutation Generators (`propose_climb_mutations`):**
     - Counterexample-guided ACE operational rules (`reflect_trace_delta` + `audit_bullet_hygiene`)
     - Rule pruning (eliminates context rot when older rules stop paying rent)
     - Runtime & compute policy tuning (`stream`, `speculative`, `adaptive_compute`,
       `max_pal_repairs`, `streams`, `deep`, `card_free`)
     - Optional weight-level `Evolve v2` LoRA generation when `trainer_cmd` is provided
       and enough verified flywheel pairs have been harvested.
  4. **Crash-Resumable Ledger & PII-Scrubbed Receipt (`ClimbLedger`, `ClimbReceipt`):**
     Atomically persists the active champion strategy, iteration ledger, harvested
     `flywheel.jsonl` pairs, and a reproducible before->after receipt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import shlex
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence

from .client import TensorFoldClient
from .engine import FlashForge, ForgeConfig, ForgeResult
from .evolve import _mcnemar_exact_p, _paired_contingency, _wilson_ci_95, export_weighted_curriculum
from .flywheel import FlywheelPair, harvest_from_results_dir, record_live_trace, scrub_pii
from .reason_forge import _answers_equivalent, normalize_answer
from .sandbox import extract_python_code, run_python
from .skill_forge import audit_bullet_hygiene, reflect_trace_delta

TaskDomain = Literal["math", "code", "auto"]
SplitName = Literal["train", "holdout"]


# ---------------------------------------------------------------------------
# Built-in Smoke Suite (6 crisp math + code tasks, 3 train / 3 holdout)
# ---------------------------------------------------------------------------

BUILTIN_SMOKE_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "smoke_math_tr1",
        "domain": "math",
        "split": "train",
        "prompt": "Find the number of unordered pairs of distinct integers from 1 to 15 whose sum is divisible by 5. End with `ANSWER: <integer>`.",
        "expected": "21",
    },
    {
        "task_id": "smoke_math_tr2",
        "domain": "math",
        "split": "train",
        "prompt": "Find the remainder when 7^100 is divided by 100. End with `ANSWER: <integer>`.",
        "expected": "1",
    },
    {
        "task_id": "smoke_code_tr3",
        "domain": "code",
        "split": "train",
        "prompt": "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges all overlapping or touching closed intervals `[a, b]` and returns them sorted.",
        "test_code": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(1, 3), (3, 5), (7, 8)]) == [(1, 5), (7, 8)]\n"
            "assert merge_intervals([(5, 6), (1, 4), (2, 3)]) == [(1, 4), (5, 6)]\n"
        ),
    },
    {
        "task_id": "smoke_math_ho1",
        "domain": "math",
        "split": "holdout",
        "prompt": "Find the sum of all positive integers n <= 100 that are divisible by 3 or 5 but not both. End with `ANSWER: <integer>`.",
        "expected": "2103",
    },
    {
        "task_id": "smoke_math_ho2",
        "domain": "math",
        "split": "holdout",
        "prompt": "How many 4-digit positive integers have strictly increasing digits from left to right? End with `ANSWER: <integer>`.",
        "expected": "126",
    },
    {
        "task_id": "smoke_code_ho3",
        "domain": "code",
        "split": "holdout",
        "prompt": "Write a Python function `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.",
        "test_code": (
            "assert longest_unique_substring('') == 0\n"
            "assert longest_unique_substring('abcabcbb') == 3\n"
            "assert longest_unique_substring('bbbbb') == 1\n"
            "assert longest_unique_substring('pwwkew') == 3\n"
        ),
    },
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class ClimbTask:
    task_id: str
    prompt: str
    domain: TaskDomain = "math"
    expected: str = ""
    test_code: str = ""
    split: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClimbStrategy:
    """Immutable, content-addressed runtime + prompt/playbook champion configuration."""

    streams: int = 4
    deep: bool = False
    stream: bool = False
    speculative: bool = False
    adaptive_compute: bool = False
    max_pal_repairs: int = 1
    card_free: bool = False
    active_repl_probe: bool = False
    extra_rules: list[str] = field(default_factory=list)
    adapter_path: Optional[str] = None
    label: str = "baseline"

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "streams": int(self.streams),
            "deep": bool(self.deep),
            "stream": bool(self.stream),
            "speculative": bool(self.speculative),
            "adaptive_compute": bool(self.adaptive_compute),
            "max_pal_repairs": int(self.max_pal_repairs),
            "card_free": bool(self.card_free),
            "active_repl_probe": bool(self.active_repl_probe),
            "extra_rules": [str(r).strip() for r in self.extra_rules if str(r).strip()],
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
        }

    def strategy_hash(self) -> str:
        blob = json.dumps(self.canonical_dict(), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def clone(self, **overrides: Any) -> "ClimbStrategy":
        data = asdict(self)
        data["extra_rules"] = list(self.extra_rules)
        data.update(overrides)
        return ClimbStrategy(**data)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["hash"] = self.strategy_hash()
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClimbStrategy":
        return cls(
            streams=int(raw.get("streams", 4)),
            deep=bool(raw.get("deep", False)),
            stream=bool(raw.get("stream", False)),
            speculative=bool(raw.get("speculative", False)),
            adaptive_compute=bool(raw.get("adaptive_compute", False)),
            max_pal_repairs=int(raw.get("max_pal_repairs", 1)),
            card_free=bool(raw.get("card_free", False)),
            active_repl_probe=bool(raw.get("active_repl_probe", False)),
            extra_rules=list(raw.get("extra_rules") or []),
            adapter_path=raw.get("adapter_path") or None,
            label=str(raw.get("label") or "loaded"),
        )


@dataclass
class TaskOutcome:
    task_id: str
    split: str
    domain: str
    passed: bool
    answer: str = ""
    code: str = ""
    error: str = ""
    wall_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cancelled_calls: int = 0
    usage_complete: bool = True
    partial_completion_tokens: int = 0
    spec_hits: int = 0
    verified: bool = False
    wave2_triggered: bool = False
    failed_code: str = ""
    failed_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateEval:
    strategy_hash: str
    label: str
    split: str
    outcomes: list[TaskOutcome] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def passed(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def accuracy(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 0.0

    @property
    def avg_wall_s(self) -> float:
        return (sum(o.wall_s for o in self.outcomes) / self.total) if self.total > 0 else 0.0

    @property
    def avg_tokens(self) -> float:
        return (sum(o.total_tokens for o in self.outcomes) / self.total) if self.total > 0 else 0.0

    @property
    def usage_complete_rate(self) -> float:
        return (sum(1 for o in self.outcomes if o.usage_complete) / self.total) if self.total > 0 else 1.0

    @property
    def total_spec_hits(self) -> int:
        return sum(o.spec_hits for o in self.outcomes)

    def outcome_map(self) -> dict[str, bool]:
        return {o.task_id: bool(o.passed) for o in self.outcomes}

    def summary_dict(self) -> dict[str, Any]:
        ci_lo, ci_hi = _wilson_ci_95(self.passed, self.total)
        return {
            "strategy_hash": self.strategy_hash,
            "label": self.label,
            "split": self.split,
            "passed": self.passed,
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
            "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "avg_wall_s": round(self.avg_wall_s, 4),
            "avg_tokens": round(self.avg_tokens, 2),
            "usage_complete_rate": round(self.usage_complete_rate, 4),
            "spec_hits": self.total_spec_hits,
        }


@dataclass
class ParetoVerdict:
    promoted: bool
    decision: str
    reason: str
    n: int
    n11: int
    n01: int
    n10: int
    n00: int
    baseline_accuracy: float
    candidate_accuracy: float
    delta_accuracy: float
    mcnemar_p: float
    baseline_avg_tokens: float
    candidate_avg_tokens: float
    token_reduction_pct: float
    baseline_avg_wall_s: float
    candidate_avg_wall_s: float
    wall_speedup: float
    baseline_usage_complete_rate: float
    candidate_usage_complete_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClimbStep:
    iteration: int
    mutation_kind: str
    candidate_label: str
    candidate_hash: str
    holdout_summary: dict[str, Any]
    verdict: dict[str, Any]
    promoted: bool
    flywheel_harvested: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClimbConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: Optional[str] = None
    api_key: Optional[str] = None
    max_iters: int = 4
    candidates_per_iter: int = 3
    patience: int = 2
    holdout_fraction: float = 0.4
    split_seed: int = 42
    sandbox_timeout_s: float = 15.0
    work_dir: Path = field(default_factory=lambda: Path(".cortheon") / "climb")
    out_path: Optional[Path] = None
    max_regressions: int = 0
    require_significance: bool = False
    max_mcnemar_p: float = 0.05
    min_token_reduction_pct: float = 10.0
    min_wall_speedup_gain: float = 0.15
    enable_rule_mutations: bool = True
    enable_runtime_mutations: bool = True
    trainer_cmd: Optional[str] = None
    min_flywheel_pairs: int = 8
    initial_strategy: Optional[ClimbStrategy] = None


@dataclass
class ClimbReceipt:
    suite: str
    model: str
    train_count: int
    holdout_count: int
    iterations_run: int
    promoted_count: int
    rejected_count: int
    flywheel_pairs_harvested: int
    baseline_holdout: dict[str, Any]
    champion_holdout: dict[str, Any]
    overall_verdict: dict[str, Any]
    champion_strategy: dict[str, Any]
    steps: list[dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Suite Loading & Stratified Anti-Leakage Split
# ---------------------------------------------------------------------------


def _normalize_task_record(raw: dict[str, Any], idx: int) -> ClimbTask:
    tid = str(
        raw.get("task_id")
        or raw.get("id")
        or (f"prob_{raw['problem_idx']}" if "problem_idx" in raw else f"task_{idx + 1:03d}")
    )
    prompt = str(raw.get("prompt") or raw.get("problem") or raw.get("question") or "").strip()
    if not prompt:
        raise ValueError(f"Task {tid!r} is missing a non-empty 'prompt'/'problem' field")
    test_code = str(raw.get("test_code") or raw.get("tests") or "").strip()
    exp_raw = raw.get("expected") if "expected" in raw else raw.get("answer", "")
    expected = "" if exp_raw is None else str(exp_raw).strip()
    dom_raw = str(raw.get("domain") or "").strip().lower()
    if dom_raw in ("math", "code", "auto"):
        domain: TaskDomain = dom_raw  # type: ignore[assignment]
    elif test_code:
        domain = "code"
    else:
        domain = "math"
    split_raw = str(raw.get("split") or "").strip().lower()
    split = split_raw if split_raw in ("train", "holdout") else ""
    return ClimbTask(
        task_id=tid,
        prompt=prompt,
        domain=domain,
        expected=expected,
        test_code=test_code,
        split=split,
    )


def load_climb_suite(suite_ref: str | Path) -> list[ClimbTask]:
    """Load tasks from `builtin:smoke` or a local JSON/JSONL benchmark file."""
    ref_str = str(suite_ref).strip()
    if ref_str == "builtin:smoke":
        return [_normalize_task_record(dict(r), i) for i, r in enumerate(BUILTIN_SMOKE_TASKS)]

    path = Path(ref_str).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Climb suite file not found: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Climb suite file is empty: {path}")

    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for ln_no, ln in enumerate(text.splitlines(), 1):
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {ln_no} in {path} is not a JSON object")
            records.append(obj)
    else:
        data = json.loads(text)
        if isinstance(data, list):
            records = [r for r in data if isinstance(r, dict)]
        elif isinstance(data, dict):
            for key in ("tasks", "problems", "items", "rows", "data"):
                if isinstance(data.get(key), list):
                    records = [r for r in data[key] if isinstance(r, dict)]
                    break
        if not records:
            raise ValueError(f"No task objects found in {path}")

    tasks = [_normalize_task_record(r, i) for i, r in enumerate(records)]
    seen_ids: set[str] = set()
    for t in tasks:
        if t.task_id in seen_ids:
            raise ValueError(f"Duplicate task_id {t.task_id!r} in climb suite {path}")
        seen_ids.add(t.task_id)
    return tasks


def split_train_holdout(
    tasks: Sequence[ClimbTask],
    *,
    holdout_fraction: float = 0.4,
    seed: int = 42,
) -> tuple[list[ClimbTask], list[ClimbTask]]:
    """Deterministic stratified train/holdout split with zero ID overlap."""
    if len(tasks) < 2:
        raise ValueError(f"Climb requires at least 2 tasks (1 train + 1 holdout), got {len(tasks)}")

    explicit_train = [t for t in tasks if t.split == "train"]
    explicit_holdout = [t for t in tasks if t.split == "holdout"]
    unassigned = [t for t in tasks if t.split not in ("train", "holdout")]

    if not unassigned and explicit_train and explicit_holdout:
        return list(explicit_train), list(explicit_holdout)

    rng = random.Random(seed)
    by_domain: dict[str, list[ClimbTask]] = {}
    for t in unassigned:
        by_domain.setdefault(t.domain, []).append(t)

    train: list[ClimbTask] = list(explicit_train)
    holdout: list[ClimbTask] = list(explicit_holdout)
    frac = min(0.8, max(0.1, float(holdout_fraction)))
    for dom in sorted(by_domain.keys()):
        bucket = list(by_domain[dom])
        rng.shuffle(bucket)
        n_ho = max(1, int(round(len(bucket) * frac))) if len(bucket) >= 2 else 0
        if n_ho >= len(bucket):
            n_ho = len(bucket) - 1
        for i, item in enumerate(bucket):
            if i < n_ho:
                holdout.append(ClimbTask(**{**item.to_dict(), "split": "holdout"}))
            else:
                train.append(ClimbTask(**{**item.to_dict(), "split": "train"}))

    # Guarantee non-empty holdout and train even on tiny 2-task single-domain suites
    if not holdout and len(train) >= 2:
        moved = train.pop()
        holdout.append(ClimbTask(**{**moved.to_dict(), "split": "holdout"}))
    if not train and len(holdout) >= 2:
        moved = holdout.pop()
        train.append(ClimbTask(**{**moved.to_dict(), "split": "train"}))
    return train, holdout


# ---------------------------------------------------------------------------
# Strict Anti-Cheat Pareto Frontier Gate
# ---------------------------------------------------------------------------


def compare_pareto(
    baseline: CandidateEval,
    candidate: CandidateEval,
    *,
    max_regressions: int = 0,
    require_significance: bool = False,
    max_mcnemar_p: float = 0.05,
    min_token_reduction_pct: float = 10.0,
    min_wall_speedup_gain: float = 0.15,
) -> ParetoVerdict:
    """Compare candidate vs baseline on the exact shared holdout task set."""
    b_map = baseline.outcome_map()
    c_map = candidate.outcome_map()
    cont = _paired_contingency(b_map, c_map)
    n = cont["n"]
    n11, n01, n10, n00 = cont["n11"], cont["n01"], cont["n10"], cont["n00"]
    p_val = _mcnemar_exact_p(n01, n10)

    b_acc = (cont["baseline_passed"] / n) if n > 0 else 0.0
    c_acc = (cont["treatment_passed"] / n) if n > 0 else 0.0
    delta_acc = c_acc - b_acc

    b_tok = baseline.avg_tokens
    c_tok = candidate.avg_tokens
    tok_red_pct = ((b_tok - c_tok) / b_tok * 100.0) if b_tok > 0 else 0.0

    b_wall = baseline.avg_wall_s
    c_wall = candidate.avg_wall_s
    wall_speedup = (b_wall / c_wall) if (b_wall > 0 and c_wall > 0) else 1.0

    b_uc = baseline.usage_complete_rate
    c_uc = candidate.usage_complete_rate

    def _verdict(promoted: bool, decision: str, reason: str) -> ParetoVerdict:
        return ParetoVerdict(
            promoted=promoted,
            decision=decision,
            reason=reason,
            n=n,
            n11=n11,
            n01=n01,
            n10=n10,
            n00=n00,
            baseline_accuracy=round(b_acc, 4),
            candidate_accuracy=round(c_acc, 4),
            delta_accuracy=round(delta_acc, 4),
            mcnemar_p=round(p_val, 6),
            baseline_avg_tokens=round(b_tok, 2),
            candidate_avg_tokens=round(c_tok, 2),
            token_reduction_pct=round(tok_red_pct, 2),
            baseline_avg_wall_s=round(b_wall, 4),
            candidate_avg_wall_s=round(c_wall, 4),
            wall_speedup=round(wall_speedup, 4),
            baseline_usage_complete_rate=round(b_uc, 4),
            candidate_usage_complete_rate=round(c_uc, 4),
        )

    if n == 0:
        return _verdict(False, "reject_empty", "No shared holdout tasks to compare.")

    if cont["treatment_passed"] < cont["baseline_passed"] or n10 > max_regressions:
        return _verdict(
            False,
            "reject_regression",
            f"Holdout regression: {cont['baseline_passed']}/{n} -> {cont['treatment_passed']}/{n} "
            f"(fixed={n01}, regressed={n10} > max_regressions={max_regressions}).",
        )

    if cont["treatment_passed"] > cont["baseline_passed"]:
        if require_significance and p_val > max_mcnemar_p:
            return _verdict(
                False,
                "reject_not_significant",
                f"Accuracy +{delta_acc * 100:.1f}pp (n01={n01}, n10={n10}) did not meet McNemar p<={max_mcnemar_p} (p={p_val:.4f}).",
            )
        return _verdict(
            True,
            "promote_accuracy",
            f"Holdout accuracy improved {cont['baseline_passed']}/{n} -> {cont['treatment_passed']}/{n} "
            f"(+{delta_acc * 100:.1f}pp, n01={n01}, n10={n10}, McNemar p={p_val:.4f}).",
        )

    # Equal accuracy (require zero paired regressions on efficiency promotions!)
    if n10 > 0:
        return _verdict(
            False,
            "reject_churn",
            f"Equal accuracy with {n10} regression(s) swapped for {n01} fix(es); rejecting churn.",
        )

    if wall_speedup >= (1.0 + min_wall_speedup_gain):
        return _verdict(
            True,
            "promote_efficiency_wall",
            f"Equal holdout accuracy ({cont['treatment_passed']}/{n}, 0 regressions) with {wall_speedup:.2f}x wall-clock speedup.",
        )

    if tok_red_pct >= min_token_reduction_pct:
        if c_uc < 1.0 or c_uc < b_uc:
            return _verdict(
                False,
                "reject_incomplete_usage",
                f"Apparent {tok_red_pct:.1f}% token drop rejected because candidate usage_complete_rate={c_uc:.2f} < 1.0 "
                f"(cancelled calls omit unbilled/partial tokens).",
            )
        return _verdict(
            True,
            "promote_efficiency_tokens",
            f"Equal holdout accuracy ({cont['treatment_passed']}/{n}, 0 regressions) with -{tok_red_pct:.1f}% tokens (usage 100% complete).",
        )

    return _verdict(
        False,
        "reject_no_pareto_gain",
        f"No strict Pareto improvement (acc {cont['treatment_passed']}/{n}, tok {tok_red_pct:+.1f}%, wall {wall_speedup:.2f}x).",
    )


# ---------------------------------------------------------------------------
# Mechanical Task Grading & Default FlashForge Evaluator
# ---------------------------------------------------------------------------


def grade_task_result(
    task: ClimbTask,
    result: ForgeResult,
    *,
    sandbox_timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Mechanically grade a ForgeResult against a ClimbTask (exact math or sandboxed tests)."""
    if task.test_code:
        code = (result.code or "").strip() or extract_python_code(result.answer or "")
        if not code:
            return False, "No Python code extracted for coding task"
        script = f"{code}\n\n{task.test_code}\n"
        exec_res = run_python(script, timeout_s=sandbox_timeout_s)
        if exec_res.ok:
            return True, ""
        return False, exec_res.short_error(400)

    if task.expected:
        pred = normalize_answer(result.answer or "")
        exp = normalize_answer(task.expected)
        if pred and _answers_equivalent(pred, exp):
            return True, ""
        return False, f"Expected {exp!r}, got {pred!r}"

    if result.verified:
        return True, ""
    return False, "Unverified output"


def _extract_failure_details(result: ForgeResult) -> tuple[bool, str, str]:
    """Pull wave2_triggered and the first failing Wave-1 snippet/error from raw_trace if present."""
    raw = result.raw_trace
    if raw is None:
        return False, "", ""
    w2 = bool(getattr(raw, "wave2_triggered", False))
    for attr in ("wave1_outcomes", "wave1_candidates"):
        items = getattr(raw, attr, None)
        if not items:
            continue
        for item in items:
            err = str(getattr(item, "error", "") or getattr(item, "syntax_error", "") or getattr(item, "fatal_error", "") or "")
            if not err and getattr(item, "failed_tests", None):
                err = ", ".join(str(x) for x in item.failed_tests[:3])
            code = str(getattr(item, "code", "") or getattr(item, "raw_content", "") or "")
            if err:
                return w2, code[:2400], err[:600]
    return w2, "", ""


async def evaluate_strategy_flash_forge(
    strategy: ClimbStrategy,
    tasks: Sequence[ClimbTask],
    config: ClimbConfig,
    *,
    split: str,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> CandidateEval:
    """Evaluate a ClimbStrategy on a task split using FlashForge with isolated temporary playbook."""
    outcomes: list[TaskOutcome] = []
    with tempfile.TemporaryDirectory(prefix="cortheon_climb_eval_") as tmp_dir:
        tmp_playbook = Path(tmp_dir) / "playbook.json"
        cfg = ForgeConfig(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            num_streams=strategy.streams,
            deep=strategy.deep,
            enable_memory=False,
            sandbox_timeout_s=config.sandbox_timeout_s,
            record_flywheel=False,
            enable_skill_forge=strategy.card_free,
            card_free=strategy.card_free,
            active_repl_probe=strategy.active_repl_probe,
            playbook_path=tmp_playbook,
            stream=strategy.stream,
            speculative=strategy.speculative,
            adaptive_compute=strategy.adaptive_compute,
            max_pal_repairs=strategy.max_pal_repairs,
            extra_rules=list(strategy.extra_rules),
        )
        async with FlashForge(cfg) as ff:
            for task in tasks:
                force_mode = "code" if task.domain == "code" else ("reason" if task.domain == "math" else None)
                task_prompt = task.prompt
                if force_mode == "code" and strategy.extra_rules:
                    rules_txt = "\n".join(f"- {r}" for r in strategy.extra_rules[:6])
                    task_prompt = f"{task.prompt}\n\nOPERATIONAL RULES:\n{rules_txt}"
                t0 = time.perf_counter()
                res = await ff.solve(
                    task_prompt,
                    force_mode=force_mode,  # type: ignore[arg-type]
                    learn=False,
                )
                wall_s = time.perf_counter() - t0
                passed, grade_err = await asyncio.to_thread(
                    grade_task_result,
                    task,
                    res,
                    sandbox_timeout_s=config.sandbox_timeout_s,
                )
                w2_trig, fail_code, fail_err = _extract_failure_details(res)
                pt = int(res.token_stats.get("prompt_tokens", 0))
                ct = int(res.token_stats.get("completion_tokens", 0))
                out = TaskOutcome(
                    task_id=task.task_id,
                    split=split,
                    domain=task.domain,
                    passed=passed,
                    answer=str(res.answer or ""),
                    code=str(res.code or ""),
                    error=grade_err,
                    wall_s=round(wall_s, 4),
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=pt + ct,
                    calls=int(res.token_stats.get("calls", 0)),
                    cancelled_calls=int(res.cancelled_calls),
                    usage_complete=bool(res.usage_complete),
                    partial_completion_tokens=int(res.partial_completion_tokens),
                    spec_hits=int(res.spec_hits),
                    verified=bool(res.verified),
                    wave2_triggered=w2_trig,
                    failed_code=fail_code,
                    failed_error=fail_err or grade_err,
                )
                outcomes.append(out)
                if on_event is not None:
                    try:
                        on_event({
                            "engine": "climb",
                            "event": "climb_task",
                            "label": strategy.label,
                            "split": split,
                            "task_id": task.task_id,
                            "passed": passed,
                            "wall_s": out.wall_s,
                            "tokens": out.total_tokens,
                        })
                    except Exception:
                        pass
    return CandidateEval(
        strategy_hash=strategy.strategy_hash(),
        label=strategy.label,
        split=split,
        outcomes=outcomes,
    )


# ---------------------------------------------------------------------------
# Targeted Mutation Generators (ACE Rules + Pruning + Runtime + Optional LoRA)
# ---------------------------------------------------------------------------


def _harvest_train_rescues(
    train_tasks: Sequence[ClimbTask],
    train_eval: CandidateEval,
    flywheel_path: Path,
    model_name: str,
) -> int:
    """Record verified Wave-2 / TIR rescues from train into PII-scrubbed flywheel.jsonl."""
    by_id = {t.task_id: t for t in train_tasks}
    recorded = 0
    for out in train_eval.outcomes:
        if not out.passed:
            continue
        if not (out.wave2_triggered or out.failed_error):
            continue
        task = by_id.get(out.task_id)
        if task is None:
            continue
        chosen = (out.code or out.answer).strip()
        rejected = (out.failed_code or "").strip()
        if not chosen or chosen == rejected:
            continue
        record_live_trace(
            flywheel_path,
            prompt=task.prompt,
            chosen=chosen,
            rejected=rejected,
            domain=task.domain,
            model=model_name,
            chosen_verified=True,
            rejected_reason=out.failed_error or "train_wave1_failure",
            source="cortheon_climb",
            metadata={"task_id": task.task_id, "strategy_hash": train_eval.strategy_hash},
        )
        recorded += 1
    return recorded


async def _propose_ace_rule_mutation(
    champion: ClimbStrategy,
    train_tasks: Sequence[ClimbTask],
    train_eval: CandidateEval,
    client: Optional[TensorFoldClient],
) -> Optional[tuple[str, ClimbStrategy]]:
    """Mine one hygiene-verified counterexample rule from train failures/rescues."""
    if client is None or len(champion.extra_rules) >= 6:
        return None
    by_id = {t.task_id: t for t in train_tasks}
    candidates = [o for o in train_eval.outcomes if not o.passed] or [
        o for o in train_eval.outcomes if o.wave2_triggered and o.failed_error
    ]
    if not candidates:
        return None

    target = candidates[0]
    task = by_id.get(target.task_id)
    if task is None:
        return None

    repaired_hint = (
        (target.code or target.answer)
        if target.passed
        else (f"# Expected outcome: {task.expected}" if task.expected else "# Must satisfy unit tests")
    )
    try:
        delta = await reflect_trace_delta(
            client,
            domain=task.domain,
            problem=task.prompt,
            failed_code=target.failed_code or target.code or target.answer or "(no code)",
            failure_error=target.failed_error or target.error or "wrong answer",
            repaired_code=repaired_hint,
            source_stage="climb_train_failure",
        )
    except Exception:
        return None

    if not isinstance(delta, dict) or str(delta.get("action", "")).upper() not in ("ADD", "REFINE"):
        return None

    rule = scrub_pii(str(delta.get("rule", "")).strip())
    anti = scrub_pii(str(delta.get("anti_pattern", "")).strip())
    helper = scrub_pii(str(delta.get("helper_code", "")).strip())
    ok_hygiene, _ = audit_bullet_hygiene(rule, anti, helper)
    if not ok_hygiene or not rule:
        return None
    if any(r.lower() == rule.lower() for r in champion.extra_rules):
        return None

    mutated = champion.clone(
        extra_rules=[*champion.extra_rules, rule],
        label=f"ace_rule_{len(champion.extra_rules) + 1}",
    )
    return "ace_rule", mutated


def _propose_runtime_mutations(
    champion: ClimbStrategy,
    train_eval: CandidateEval,
) -> list[tuple[str, ClimbStrategy]]:
    """Propose deterministic accuracy-climbing and efficiency-climbing runtime mutations."""
    proposals: list[tuple[str, ClimbStrategy]] = []
    acc = train_eval.accuracy
    has_crash_or_timeout = any(
        (not o.passed) and any(k in (o.error + " " + o.failed_error).lower() for k in ("timeout", "error", "no python", "syntax"))
        for o in train_eval.outcomes
    )

    # 1. Accuracy-first mutations when train has remaining misses
    if acc < 1.0:
        if has_crash_or_timeout and champion.max_pal_repairs < 2:
            proposals.append((
                "runtime_tune",
                champion.clone(max_pal_repairs=2, label="tir_repairs_2"),
            ))
        if champion.streams < 4:
            proposals.append((
                "runtime_tune",
                champion.clone(streams=4, label="streams_4"),
            ))
        elif champion.streams < 8 and not champion.deep:
            proposals.append((
                "runtime_tune",
                champion.clone(deep=True, label="deep_budget"),
            ))
        if not champion.card_free:
            proposals.append((
                "runtime_tune",
                champion.clone(card_free=True, label="skillforge_card_free"),
            ))
        if champion.streams < 8:
            proposals.append((
                "runtime_tune",
                champion.clone(streams=8, label="streams_8"),
            ))

    # 2. Efficiency & latency mutations (always explore streaming + speculation + adaptive compute!)
    if not (champion.stream and champion.speculative):
        proposals.append((
            "runtime_tune",
            champion.clone(stream=True, speculative=True, label="stream_speculative"),
        ))
    if not champion.adaptive_compute:
        proposals.append((
            "runtime_tune",
            champion.clone(adaptive_compute=True, label="adaptive_compute"),
        ))
    if acc >= 0.8 and champion.streams > 2:
        proposals.append((
            "runtime_tune",
            champion.clone(streams=2, max_pal_repairs=max(1, champion.max_pal_repairs), label="lean_streams_2"),
        ))
    if acc >= 0.8 and champion.deep:
        proposals.append((
            "runtime_tune",
            champion.clone(deep=False, label="standard_budget"),
        ))

    # 3. Rule pruning to prevent context rot
    if len(champion.extra_rules) >= 2:
        proposals.append((
            "prune_rule",
            champion.clone(extra_rules=champion.extra_rules[1:], label="prune_oldest_rule"),
        ))

    return proposals


def _maybe_run_lora_mutation(
    champion: ClimbStrategy,
    config: ClimbConfig,
    flywheel_path: Path,
    iteration: int,
) -> Optional[tuple[str, ClimbStrategy]]:
    """Optional Evolve v2 LoRA mutation when trainer_cmd is configured and enough pairs exist."""
    if not config.trainer_cmd or not flywheel_path.is_file():
        return None
    pairs: list[FlywheelPair] = harvest_from_results_dir(flywheel_path)
    if len(pairs) < config.min_flywheel_pairs:
        return None

    gen_dir = config.work_dir / f"gen_{iteration:02d}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = gen_dir / "adapter"
    _, summary = export_weighted_curriculum(flywheel_log=flywheel_path, out_dir=gen_dir)

    argv = [
        tok.replace("{train_jsonl}", str(summary.sft_path))
        .replace("{dpo_jsonl}", str(summary.dpo_path))
        .replace("{out_dir}", str(adapter_out))
        for tok in shlex.split(config.trainer_cmd)
    ]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return None
    return (
        "lora_evolve",
        champion.clone(adapter_path=str(adapter_out), label=f"lora_gen_{iteration:02d}"),
    )


async def propose_climb_mutations(
    champion: ClimbStrategy,
    train_tasks: Sequence[ClimbTask],
    train_eval: CandidateEval,
    *,
    config: ClimbConfig,
    tried_hashes: set[str],
    flywheel_path: Path,
    iteration: int,
    reflector_client: Optional[TensorFoldClient] = None,
) -> list[tuple[str, ClimbStrategy]]:
    """Generate up to `config.candidates_per_iter` novel, untried candidate mutations."""
    raw_candidates: list[tuple[str, ClimbStrategy]] = []

    if config.enable_rule_mutations and reflector_client is not None:
        rule_mut = await _propose_ace_rule_mutation(champion, train_tasks, train_eval, reflector_client)
        if rule_mut is not None:
            raw_candidates.append(rule_mut)

    if config.enable_runtime_mutations:
        raw_candidates.extend(_propose_runtime_mutations(champion, train_eval))

    if config.trainer_cmd:
        lora_mut = await asyncio.to_thread(_maybe_run_lora_mutation, champion, config, flywheel_path, iteration)
        if lora_mut is not None:
            raw_candidates.append(lora_mut)

    novel: list[tuple[str, ClimbStrategy]] = []
    seen_batch: set[str] = set(tried_hashes)
    for kind, strat in raw_candidates:
        h = strat.strategy_hash()
        if h in seen_batch:
            continue
        seen_batch.add(h)
        novel.append((kind, strat))
        if len(novel) >= max(1, config.candidates_per_iter):
            break
    return novel


# ---------------------------------------------------------------------------
# Atomic Crash-Resumable Ledger
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".climb_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ClimbLedger:
    """Atomic JSON persistence for champion strategy and iteration trajectory."""

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.work_dir / "climb_ledger.json"
        self.champion_path = self.work_dir / "champion_strategy.json"
        self.flywheel_path = self.work_dir / "flywheel.jsonl"

    def save_champion(self, strategy: ClimbStrategy) -> None:
        _write_json_atomic(self.champion_path, strategy.to_dict())

    def load_champion(self) -> Optional[ClimbStrategy]:
        if not self.champion_path.is_file():
            return None
        return ClimbStrategy.from_dict(json.loads(self.champion_path.read_text(encoding="utf-8")))

    def save_receipt(self, receipt: ClimbReceipt) -> None:
        _write_json_atomic(self.ledger_path, receipt.to_dict())


# ---------------------------------------------------------------------------
# Main Closed-Loop Hill-Climber Orchestrator
# ---------------------------------------------------------------------------

EvalFn = Callable[[ClimbStrategy, Sequence[ClimbTask], str], Awaitable[CandidateEval]]


async def run_climb(
    suite: str | Path | Sequence[ClimbTask],
    config: Optional[ClimbConfig] = None,
    *,
    eval_fn: Optional[EvalFn] = None,
    reflector_client: Optional[TensorFoldClient] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> ClimbReceipt:
    """Run closed-loop Pareto hill-climbing over a task suite and return a ClimbReceipt."""
    cfg = config or ClimbConfig()
    t0 = time.perf_counter()

    def _emit(ev: dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(ev)
        except Exception:
            pass

    if isinstance(suite, (str, Path)):
        suite_name = str(suite)
        tasks = load_climb_suite(suite)
    else:
        suite_name = "in_memory"
        tasks = list(suite)

    train_tasks, holdout_tasks = split_train_holdout(
        tasks,
        holdout_fraction=cfg.holdout_fraction,
        seed=cfg.split_seed,
    )

    ledger = ClimbLedger(cfg.work_dir)
    champion = (cfg.initial_strategy or ClimbStrategy()).clone()
    ledger.save_champion(champion)

    model_label = cfg.model or "auto"

    async def _eval(strat: ClimbStrategy, split_tasks: Sequence[ClimbTask], split_name: str) -> CandidateEval:
        if eval_fn is not None:
            return await eval_fn(strat, split_tasks, split_name)
        return await evaluate_strategy_flash_forge(
            strat,
            split_tasks,
            cfg,
            split=split_name,
            on_event=on_event,
        )

    _emit({
        "engine": "climb",
        "event": "climb_start",
        "suite": scrub_pii(suite_name),
        "train": len(train_tasks),
        "holdout": len(holdout_tasks),
        "max_iters": cfg.max_iters,
    })

    # Baseline evaluation on BOTH train (for failure diagnosis) and holdout (frozen gate!)
    champ_train = await _eval(champion, train_tasks, "train")
    baseline_holdout = await _eval(champion, holdout_tasks, "holdout")
    champ_holdout = baseline_holdout

    total_harvested = _harvest_train_rescues(train_tasks, champ_train, ledger.flywheel_path, model_label)
    tried_hashes: set[str] = {champion.strategy_hash()}
    steps: list[ClimbStep] = []
    promoted_count = 0
    rejected_count = 0
    stale_rounds = 0

    _emit({
        "engine": "climb",
        "event": "climb_baseline",
        "label": champion.label,
        "train_acc": round(champ_train.accuracy, 4),
        "holdout_acc": round(champ_holdout.accuracy, 4),
        "avg_tokens": round(champ_holdout.avg_tokens, 1),
        "avg_wall_s": round(champ_holdout.avg_wall_s, 3),
    })

    owns_reflector = False
    active_reflector = reflector_client
    if active_reflector is None and eval_fn is None and cfg.enable_rule_mutations:
        active_reflector = TensorFoldClient(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key=cfg.api_key,
        )
        owns_reflector = True

    iterations_run = 0
    try:
        for it in range(1, max(0, cfg.max_iters) + 1):
            iterations_run = it
            mutations = await propose_climb_mutations(
                champion,
                train_tasks,
                champ_train,
                config=cfg,
                tried_hashes=tried_hashes,
                flywheel_path=ledger.flywheel_path,
                iteration=it,
                reflector_client=active_reflector,
            )
            if not mutations:
                break

            best_round: Optional[tuple[str, ClimbStrategy, CandidateEval, ParetoVerdict, ClimbStep]] = None
            for mut_kind, cand_strat in mutations:
                tried_hashes.add(cand_strat.strategy_hash())
                _emit({
                    "engine": "climb",
                    "event": "climb_mutation",
                    "iteration": it,
                    "mutation_kind": mut_kind,
                    "label": cand_strat.label,
                    "hash": cand_strat.strategy_hash(),
                })
                cand_holdout = await _eval(cand_strat, holdout_tasks, "holdout")
                verdict = compare_pareto(
                    champ_holdout,
                    cand_holdout,
                    max_regressions=cfg.max_regressions,
                    require_significance=cfg.require_significance,
                    max_mcnemar_p=cfg.max_mcnemar_p,
                    min_token_reduction_pct=cfg.min_token_reduction_pct,
                    min_wall_speedup_gain=cfg.min_wall_speedup_gain,
                )
                step = ClimbStep(
                    iteration=it,
                    mutation_kind=mut_kind,
                    candidate_label=cand_strat.label,
                    candidate_hash=cand_strat.strategy_hash(),
                    holdout_summary=cand_holdout.summary_dict(),
                    verdict=verdict.to_dict(),
                    promoted=False,
                )
                steps.append(step)

                if verdict.promoted:
                    if best_round is None:
                        best_round = (mut_kind, cand_strat, cand_holdout, verdict, step)
                    else:
                        _, _, prev_eval, prev_v, _ = best_round
                        # Prefer higher accuracy first, then higher wall speedup / token reduction
                        cand_rank = (cand_holdout.passed, verdict.wall_speedup, verdict.token_reduction_pct)
                        prev_rank = (prev_eval.passed, prev_v.wall_speedup, prev_v.token_reduction_pct)
                        if cand_rank > prev_rank:
                            rejected_count += 1
                            best_round = (mut_kind, cand_strat, cand_holdout, verdict, step)
                        else:
                            rejected_count += 1
                else:
                    rejected_count += 1
                    _emit({
                        "engine": "climb",
                        "event": "climb_reject",
                        "iteration": it,
                        "label": cand_strat.label,
                        "decision": verdict.decision,
                        "reason": verdict.reason,
                    })

            if best_round is not None:
                _, new_champ, new_holdout, win_verdict, win_step = best_round
                win_step.promoted = True
                champion = new_champ
                champ_holdout = new_holdout
                promoted_count += 1
                stale_rounds = 0
                ledger.save_champion(champion)
                # Refresh train diagnosis on the new champion so next round mines fresh failures!
                champ_train = await _eval(champion, train_tasks, "train")
                newly_harvested = _harvest_train_rescues(
                    train_tasks, champ_train, ledger.flywheel_path, model_label
                )
                total_harvested += newly_harvested
                win_step.flywheel_harvested = newly_harvested
                _emit({
                    "engine": "climb",
                    "event": "climb_promote",
                    "iteration": it,
                    "label": champion.label,
                    "hash": champion.strategy_hash(),
                    "decision": win_verdict.decision,
                    "reason": win_verdict.reason,
                    "holdout_acc": round(champ_holdout.accuracy, 4),
                    "avg_tokens": round(champ_holdout.avg_tokens, 1),
                    "avg_wall_s": round(champ_holdout.avg_wall_s, 3),
                })
            else:
                stale_rounds += 1
                if cfg.patience > 0 and stale_rounds >= cfg.patience:
                    break
    finally:
        if owns_reflector and active_reflector is not None:
            await active_reflector.close()

    overall = compare_pareto(
        baseline_holdout,
        champ_holdout,
        max_regressions=cfg.max_regressions,
        require_significance=cfg.require_significance,
        max_mcnemar_p=cfg.max_mcnemar_p,
        min_token_reduction_pct=cfg.min_token_reduction_pct,
        min_wall_speedup_gain=cfg.min_wall_speedup_gain,
    )
    receipt = ClimbReceipt(
        suite=scrub_pii(suite_name),
        model=scrub_pii(model_label),
        train_count=len(train_tasks),
        holdout_count=len(holdout_tasks),
        iterations_run=iterations_run,
        promoted_count=promoted_count,
        rejected_count=rejected_count,
        flywheel_pairs_harvested=total_harvested,
        baseline_holdout=baseline_holdout.summary_dict(),
        champion_holdout=champ_holdout.summary_dict(),
        overall_verdict=overall.to_dict(),
        champion_strategy=champion.to_dict(),
        steps=[s.to_dict() for s in steps],
        wall_s=round(time.perf_counter() - t0, 3),
    )
    ledger.save_receipt(receipt)
    if cfg.out_path is not None:
        _write_json_atomic(Path(cfg.out_path), receipt.to_dict())

    _emit({
        "engine": "climb",
        "event": "climb_done",
        "promoted": promoted_count,
        "rejected": rejected_count,
        "baseline_acc": baseline_holdout.summary_dict()["accuracy"],
        "champion_acc": champ_holdout.summary_dict()["accuracy"],
        "wall_s": receipt.wall_s,
    })
    return receipt


def format_climb_summary(receipt: ClimbReceipt) -> str:
    """Render a crisp terminal summary of a completed Cortheon Climb run."""
    b = receipt.baseline_holdout
    c = receipt.champion_holdout
    v = receipt.overall_verdict
    lines = [
        f"Cortheon Climb Receipt ({receipt.suite} | model={receipt.model})",
        f"  Split     : train={receipt.train_count}, holdout={receipt.holdout_count} | iters={receipt.iterations_run} "
        f"(promoted={receipt.promoted_count}, rejected={receipt.rejected_count})",
        f"  Holdout   : {b['passed']}/{b['total']} ({b['accuracy']*100:.1f}%) -> "
        f"{c['passed']}/{c['total']} ({c['accuracy']*100:.1f}%) "
        f"[n01={v['n01']}, n10={v['n10']}, McNemar p={v['mcnemar_p']:.4f}]",
        f"  Efficiency: tokens {b['avg_tokens']:.0f} -> {c['avg_tokens']:.0f} ({v['token_reduction_pct']:+.1f}%) | "
        f"wall {b['avg_wall_s']:.2f}s -> {c['avg_wall_s']:.2f}s ({v['wall_speedup']:.2f}x)",
        f"  Champion  : {receipt.champion_strategy.get('label')} ({receipt.champion_strategy.get('hash')}) | "
        f"flywheel_harvested={receipt.flywheel_pairs_harvested} | total={receipt.wall_s:.2f}s",
    ]
    return "\n".join(lines)
