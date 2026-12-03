"""Cortheon AutoForge (`cortheon auto`) — Unified Autonomous Verification Pipeline.

Chains Cortheon's full execution-verified stack in a single deterministic, fail-closed pipeline:
  1. **SkillForge Discovery** (0 LLM calls): OS-sandboxed AST call-graph, packages, toolchains, `llms.txt`.
  2. **RepoForge v2** (optional `--task`): Multi-file patch racing in ephemeral OS-sandboxed git worktrees.
  3. **Cortheon Guard** (optional `--guard`): Zero-FP polyglot adversarial diff breaker blocking regressions.
  4. **PerfForge** (optional `--perf-file` + `--perf-harness`): Polyglot 100x bit-exact speedup racing.
  5. **PruneForge** (optional `--prune`): Polyglot hierarchical `ddmin` dead-code deletion + guard rollback.
  6. **ChronicleForge** (optional `--chronicle`): Git bug history -> dual-proven randomized property tests.
  7. **InvariantForge** (optional `--invariants-file`): Implicit invariants -> Z3 SMT proofs or real counterexamples.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .client import TensorFoldClient
from .dev_agent import RepoForgeResult, run_repo_forge
from .god_mode import (
    ChronicleForgeResult,
    InvariantForgeResult,
    PerfForgeResult,
    PruneForgeResult,
    run_chronicle_forge,
    run_invariant_forge,
    run_perf_forge,
    run_prune_forge,
)
from .guard import GuardReport, run_guard
from .hardware import HardwareProfile, build_parallelism_policy, infer_hardware_profile
from .memory import EpisodicMemory
from .sandbox import sandbox_backend
from .skill_forge import DiscoveryReport, SkillForge, discover_environment
from .skill_loader import SkillPack


@dataclass
class AutoForgeConfig:
    repo_dir: str | Path = "."
    verify_cmd: str = "pytest -q"
    task: Optional[str] = None
    enable_guard: bool = True
    perf_file: Optional[str | Path] = None
    perf_harness: Optional[str | Path] = None
    perf_language: str = "auto"
    enable_prune: bool = False
    prune_no_llm: bool = False
    enable_chronicle: bool = False
    chronicle_max_commits: int = 5
    chronicle_pathspec: Optional[str] = None
    chronicle_out: Optional[str | Path] = None
    invariants_file: Optional[str | Path] = None
    invariants_max: int = 5
    num_streams: int = 0  # 0 = hardware-aware auto sizing via hardware.py
    hardware_profile: HardwareProfile = "auto"
    apply: bool = False
    card_free: bool = True
    enable_thinking: bool = False
    strict_sandbox: bool = False


@dataclass
class AutoForgeResult:
    ok: bool
    stages_run: list[str] = field(default_factory=list)
    blocked_reason: str = ""
    discovery: Optional[dict[str, Any]] = None
    hardware_policy: Optional[dict[str, Any]] = None
    repo_fix: Optional[dict[str, Any]] = None
    guard: Optional[dict[str, Any]] = None
    perf: Optional[dict[str, Any]] = None
    prune: Optional[dict[str, Any]] = None
    chronicle: Optional[dict[str, Any]] = None
    invariants: Optional[dict[str, Any]] = None
    applied_files: list[str] = field(default_factory=list)
    wall_s: float = 0.0
    sandbox_backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _emit(on_event: Optional[Callable[[dict[str, Any]], None]], payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception:
        pass


async def run_auto_forge(
    client: Optional[TensorFoldClient],
    config: AutoForgeConfig,
    *,
    skills: Optional[SkillPack] = None,
    memory: Optional[EpisodicMemory] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> AutoForgeResult:
    """Execute the unified Cortheon AutoForge verification pipeline."""
    t0 = time.perf_counter()
    repo = Path(config.repo_dir).resolve()
    sb = sandbox_backend()
    stages: list[str] = []
    applied_files: list[str] = []
    blocked_reason = ""

    _emit(on_event, {"engine": "auto", "event": "start", "repo": str(repo), "sandbox": sb})

    # Resolve hardware-aware parallelism policy (adapted from Maxrio9/loopcd-cortheon)
    base_url = getattr(client, "base_url", "http://127.0.0.1:8080/v1") if client is not None else "http://127.0.0.1:8080/v1"
    is_tf = bool(getattr(client, "_is_tensorfold", True)) if client is not None else True
    resolved_prof = infer_hardware_profile(base_url, config.hardware_profile, is_tensorfold=is_tf)
    hw_policy = build_parallelism_policy(resolved_prof, num_streams=config.num_streams or 4)
    repo_streams = config.num_streams if config.num_streams > 0 else hw_policy.code_streams
    perf_streams = config.num_streams if config.num_streams > 0 else hw_policy.god_perf_streams

    # Stage 1: SkillForge Live JIT Discovery (0 LLM calls, always runs!)
    disc: DiscoveryReport = await asyncio.to_thread(
        discover_environment,
        config.task or "",
        repo_dir=repo,
    )
    stages.append("skill_discover")
    _emit(
        on_event,
        {
            "engine": "auto",
            "event": "stage_done",
            "stage": "skill_discover",
            "compilers": len(disc.compilers),
            "ast_files": len(disc.ast_map),
        },
    )

    # Up-front configuration validation (fail closed before running any stage!)
    if bool(config.perf_file) != bool(config.perf_harness):
        blocked_reason = "perf stage requires both perf_file and perf_harness"
    elif config.enable_guard and client is None:
        blocked_reason = "guard stage requires an active LLM client (or set enable_guard=False)"
    if blocked_reason:
        wall = round(time.perf_counter() - t0, 3)
        return AutoForgeResult(
            ok=False,
            stages_run=stages,
            blocked_reason=blocked_reason,
            discovery=disc.to_dict(),
            hardware_policy=hw_policy.to_dict(),
            wall_s=wall,
            sandbox_backend=sb,
        )

    repo_res: Optional[RepoForgeResult] = None
    guard_res: Optional[GuardReport] = None
    perf_res: Optional[PerfForgeResult] = None
    prune_res: Optional[PruneForgeResult] = None
    chron_res: Optional[ChronicleForgeResult] = None
    inv_res: Optional[InvariantForgeResult] = None

    # Stage 2: RepoForge v2 multi-file patch racing (when a task is requested)
    if config.task:
        if client is None:
            return AutoForgeResult(
                ok=False,
                stages_run=stages,
                blocked_reason="task requires an active LLM client",
                discovery=disc.to_dict(),
                wall_s=round(time.perf_counter() - t0, 3),
                sandbox_backend=sb,
            )
        sf = SkillForge(repo_dir=repo)
        repo_res = await run_repo_forge(
            client=client,
            skills=skills or SkillPack(),
            memory=memory or EpisodicMemory(),
            repo_dir=repo,
            task=config.task,
            verify_cmd=config.verify_cmd,
            num_streams=repo_streams,
            apply_winner=False,  # Gate application on Stage 3 `cortheon guard`!
            strict_sandbox=config.strict_sandbox,
            enable_thinking=config.enable_thinking,
            skill_forge=sf,
            on_event=on_event,
        )
        stages.append("repo_fix")
        _emit(on_event, {"engine": "auto", "event": "stage_done", "stage": "repo_fix", "ok": repo_res.ok})

        if repo_res.ok and repo_res.diff_text:
            # Stage 3: Zero-FP Guard Gate on the candidate diff BEFORE applying to repo!
            guard_ok = True
            if config.enable_guard:
                guard_res = await run_guard(
                    client,
                    repo,
                    diff_text=repo_res.diff_text,
                    num_adversaries=2,
                    verify_baseline=True,
                    on_event=on_event,
                )
                stages.append("guard")
                _emit(
                    on_event,
                    {
                        "engine": "auto",
                        "event": "stage_done",
                        "stage": "guard",
                        "proven_bugs": len(guard_res.proven_bugs),
                    },
                )
                if guard_res.proven_bugs:
                    guard_ok = False
                    blocked_reason = f"cortheon guard blocked apply: {len(guard_res.proven_bugs)} proven bug(s)"

            if config.apply and guard_ok:
                # Apply complete winning file contents directly (supports new files and avoids display-diff truncation!)
                if repo_res.patched_contents:
                    for rel_path, new_text in repo_res.patched_contents.items():
                        dst = repo / rel_path
                        if dst.is_symlink():
                            blocked_reason = f"refusing to write through symlink: {rel_path}"
                            break
                        try:
                            dst.resolve().relative_to(repo)
                        except ValueError:
                            blocked_reason = f"refusing path traversal outside repo: {rel_path}"
                            break
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(new_text, encoding="utf-8")
                        applied_files.append(rel_path)
                else:
                    import subprocess

                    p = subprocess.run(
                        ["git", "apply", "--whitespace=nowarn", "-"],
                        cwd=str(repo),
                        input=repo_res.diff_text,
                        text=True,
                        capture_output=True,
                    )
                    if p.returncode == 0:
                        applied_files.extend(repo_res.touched_files)
                    else:
                        blocked_reason = f"git apply failed: {p.stderr[:240]}"
        elif not repo_res.ok:
            blocked_reason = "RepoForge v2 found no passing patch"
    elif config.enable_guard and client is not None:
        # Even without --task, guard any uncommitted working-tree diff if present
        guard_res = await run_guard(
            client,
            repo,
            num_adversaries=2,
            verify_baseline=True,
            on_event=on_event,
        )
        stages.append("guard")
        _emit(
            on_event,
            {
                "engine": "auto",
                "event": "stage_done",
                "stage": "guard",
                "proven_bugs": len(guard_res.proven_bugs),
            },
        )
        if guard_res.proven_bugs:
            blocked_reason = f"cortheon guard found {len(guard_res.proven_bugs)} proven bug(s) in working tree"

    # FAIL-CLOSED: If RepoForge or `cortheon guard` blocked the pipeline, halt immediately
    # before running any downstream mutating stages (PerfForge, PruneForge, ChronicleForge)!
    if blocked_reason:
        wall = round(time.perf_counter() - t0, 3)
        _emit(on_event, {"engine": "auto", "event": "blocked", "reason": blocked_reason, "stages": stages, "wall_s": wall})
        return AutoForgeResult(
            ok=False,
            stages_run=stages,
            blocked_reason=blocked_reason,
            discovery=disc.to_dict(),
            hardware_policy=hw_policy.to_dict(),
            repo_fix=repo_res.to_dict() if repo_res is not None else None,
            guard=guard_res.to_dict() if guard_res is not None else None,
            applied_files=sorted(set(applied_files)),
            wall_s=wall,
            sandbox_backend=sb,
        )

    # Stage 4: Polyglot PerfForge (when perf_file + perf_harness supplied)
    if config.perf_file and config.perf_harness:
        if client is None:
            blocked_reason = "perf stage requires an active LLM client"
        else:
            pf = Path(config.perf_file)
            ph = Path(config.perf_harness)
            perf_res = await run_perf_forge(
                client,
                pf.read_text(encoding="utf-8"),
                ph.read_text(encoding="utf-8"),
                language=config.perf_language,
                file_path=str(pf),
                num_streams=perf_streams,
                hardware_profile=config.hardware_profile,
                enable_thinking=config.enable_thinking,
                on_event=on_event,
            )
            stages.append("perf")
            _emit(on_event, {"engine": "auto", "event": "stage_done", "stage": "perf", "ok": perf_res.ok, "speedup": perf_res.speedup})
            if not perf_res.ok:
                blocked_reason = f"PerfForge found no verified speedup (winner={perf_res.winner_name})"
            elif config.apply and perf_res.winner_code:
                pf.write_text(perf_res.winner_code, encoding="utf-8")
                applied_files.append(str(pf))

    # Stage 5: Polyglot PruneForge (when enable_prune=True)
    if config.enable_prune and not blocked_reason:
        prune_client = None if config.prune_no_llm else client
        if not config.prune_no_llm and prune_client is None:
            blocked_reason = "prune stage with LLM consolidation requires an active LLM client (or set prune_no_llm=True)"
        else:
            prune_res = await run_prune_forge(
                repo,
                config.verify_cmd,
                client=prune_client,
                apply_winner=config.apply,
                enable_semantic_consolidation=not config.prune_no_llm,
                enable_guard_check=config.enable_guard and prune_client is not None,
                strict_sandbox=config.strict_sandbox,
                enable_thinking=config.enable_thinking,
                on_event=on_event,
            )
            stages.append("prune")
            _emit(
                on_event,
                {
                    "engine": "auto",
                    "event": "stage_done",
                    "stage": "prune",
                    "ok": prune_res.ok,
                    "reduction_pct": prune_res.reduction_pct,
                },
            )
            if config.apply and prune_res.ok:
                applied_files.extend(prune_res.touched_files)

    # Stage 6: ChronicleForge (when enable_chronicle=True)
    if config.enable_chronicle and not blocked_reason:
        if client is None:
            blocked_reason = "chronicle stage requires an active LLM client"
        else:
            chron_res = await run_chronicle_forge(
                client,
                repo,
                max_commits=config.chronicle_max_commits,
                pathspec=config.chronicle_pathspec,
                enable_thinking=config.enable_thinking,
                on_event=on_event,
            )
            stages.append("chronicle")
            _emit(
                on_event,
                {
                    "engine": "auto",
                    "event": "stage_done",
                    "stage": "chronicle",
                    "ok": chron_res.ok,
                    "proven": len(chron_res.proven_properties),
                },
            )
            if config.chronicle_out and chron_res.combined_test_file:
                out_p = Path(config.chronicle_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(chron_res.combined_test_file, encoding="utf-8")
                applied_files.append(str(out_p))

    # Stage 7: InvariantForge (when invariants_file supplied)
    if config.invariants_file and not blocked_reason:
        if client is None:
            blocked_reason = "invariants stage requires an active LLM client"
        else:
            inv_path = Path(config.invariants_file)
            inv_res = await run_invariant_forge(
                client,
                inv_path.read_text(encoding="utf-8"),
                max_invariants=config.invariants_max,
                enable_thinking=config.enable_thinking,
                on_event=on_event,
            )
            stages.append("invariants")
            _emit(
                on_event,
                {
                    "engine": "auto",
                    "event": "stage_done",
                    "stage": "invariants",
                    "proven": len(inv_res.proven),
                    "refuted": len(inv_res.refuted),
                },
            )

    overall_ok = not blocked_reason
    if repo_res is not None and not repo_res.ok:
        overall_ok = False
    if perf_res is not None and not perf_res.ok:
        overall_ok = False
    if prune_res is not None and not prune_res.verify_ok:
        overall_ok = False
    if chron_res is not None and not chron_res.ok:
        overall_ok = False
    if inv_res is not None and not inv_res.ok:
        overall_ok = False

    wall = round(time.perf_counter() - t0, 3)
    _emit(on_event, {"engine": "auto", "event": "done", "ok": overall_ok, "stages": stages, "wall_s": wall})
    return AutoForgeResult(
        ok=overall_ok,
        stages_run=stages,
        blocked_reason=blocked_reason,
        discovery=disc.to_dict(),
        hardware_policy=hw_policy.to_dict(),
        repo_fix=repo_res.to_dict() if repo_res is not None else None,
        guard=guard_res.to_dict() if guard_res is not None else None,
        perf=perf_res.to_dict() if perf_res is not None else None,
        prune=prune_res.to_dict() if prune_res is not None else None,
        chronicle=chron_res.to_dict() if chron_res is not None else None,
        invariants=inv_res.to_dict() if inv_res is not None else None,
        applied_files=sorted(set(applied_files)),
        wall_s=wall,
        sandbox_backend=sb,
    )
