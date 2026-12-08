"""Cortheon — Unified Consensus & Verification Runtime for Frozen Local Models."""

__version__ = "2.11.0"

from flash_forge.auto_forge import AutoForgeConfig, AutoForgeResult, run_auto_forge
from flash_forge.climb import (
    CandidateEval,
    ClimbConfig,
    ClimbLedger,
    ClimbReceipt,
    ClimbStep,
    ClimbStrategy,
    ClimbTask,
    ParetoVerdict,
    TaskOutcome,
    compare_pareto,
    format_climb_summary,
    load_climb_suite,
    run_climb,
    split_train_holdout,
)

from flash_forge.client import CompletionResult, ModelCapabilities, TensorFoldClient, UsageScope
from flash_forge.code_forge import CodeCandidate, CodeForgeTrace, check_python_hygiene, detect_target_language
from flash_forge.dev_agent import DevForgeResult, RepoForgeResult, run_dev_forge, run_repo_forge
from flash_forge.engine import FlashForge as Cortheon
from flash_forge.engine import ForgeConfig as CortheonConfig
from flash_forge.engine import ForgeResult as CortheonResult
from flash_forge.evolve import (
    AdapterMergeAudit,
    CurriculumSummary,
    EvolutionLedger,
    FuseAudit,
    GateConfig,
    GateDecision,
    RepairCurriculumSummary,
    RepairTrajectory,
    WeightedExample,
    build_repair_trajectory_curriculum,
    build_weighted_curriculum,
    evaluate_generation_gate,
    export_repair_trajectories_jsonl,
    export_weighted_curriculum,
    fuse_mlx_adapter,
    merge_adapter_weights,
    merge_npz_adapters,
    run_evolution_loop,
)
from flash_forge.god_mode import (
    ChronicleForgeResult,
    ChronicleProperty,
    InvariantFinding,
    InvariantForgeResult,
    PerfCandidate,
    PerfForgeResult,
    PruneForgeResult,
    detect_perf_language,
    run_chronicle_forge,
    run_invariant_forge,
    run_perf_forge,
    run_prune_forge,
    verify_invariant_z3_sandbox,
)
from flash_forge.guard import GuardReport, ProvenBug, format_guard_sarif, install_git_hook, run_guard
from flash_forge.hardware import (
    HardwareProfile,
    ParallelismPolicy,
    ScalingCurve,
    build_parallelism_policy,
    infer_hardware_profile,
    probe_live_scaling,
)
from flash_forge.stray_rescue import StrayRescueResult, rescue_stray_tool_calls
from flash_forge.integrations import install_commands, install_mcp
from flash_forge.lean_verify import (
    LeanCandidate,
    LeanCheckResult,
    LeanVerifyTrace,
    check_lean_cheat_tokens,
    is_lean_prompt,
    solve_lean,
    verify_lean_proof,
)
from flash_forge.reason_forge import ReasonForgeTrace
from flash_forge.replica_agent import ReplicaAgent, ReplicaConfig, ReplicaResult
from flash_forge.showdown import run_showdown
from flash_forge.skill_forge import (
    DiscoveryReport,
    ParetoGateVerdict,
    PlaybookStore,
    ReplayBank,
    ReplayCase,
    SkillBullet,
    SkillForge,
    audit_bullet_hygiene,
    discover_environment,
    extract_ast_callgraph,
    pareto_gate_bullet,
    reflect_trace_delta,
    run_active_repl_probe,
)
from flash_forge.spec_verify import SpecVerifyTrace, solve_spec_verify
from flash_forge.think_forge import ThinkForgeTrace

#: Names that require the optional ``proxy`` extra (FastAPI/uvicorn).
#: Resolved on first access so the CLI, the solvers, and the stdio MCP server
#: import without the web stack -- the point of shipping a drop-in MCP server.
_LAZY_WEB_EXPORTS = {
    "create_app": ("flash_forge.proxy", "create_app"),
    "CockpitBus": ("flash_forge.cockpit", "CockpitBus"),
    "create_cockpit_router": ("flash_forge.cockpit", "create_cockpit_router"),
}


def __getattr__(name: str):
    """Import a web-surface export on first use."""
    target = _LAZY_WEB_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    try:
        value = getattr(importlib.import_module(target[0]), target[1])
    except ImportError as exc:
        raise ImportError(
            f"cortheon.{name} needs the proxy extra: pip install 'cortheon[proxy]'"
        ) from exc
    globals()[name] = value
    return value


__all__ = [
    "__version__",
    "Cortheon",
    "CortheonConfig",
    "CortheonResult",
    "TensorFoldClient",
    "UsageScope",
    "ModelCapabilities",
    "CompletionResult",
    "CockpitBus",
    "create_cockpit_router",
    "CodeCandidate",
    "CodeForgeTrace",
    "check_python_hygiene",
    "detect_target_language",
    "ReasonForgeTrace",
    "ThinkForgeTrace",
    "SpecVerifyTrace",
    "solve_spec_verify",
    "GuardReport",
    "ProvenBug",
    "run_guard",
    "format_guard_sarif",
    "install_git_hook",
    "install_commands",
    "install_mcp",
    "DevForgeResult",
    "RepoForgeResult",
    "run_dev_forge",
    "run_repo_forge",
    "LeanCandidate",
    "LeanCheckResult",
    "LeanVerifyTrace",
    "check_lean_cheat_tokens",
    "is_lean_prompt",
    "solve_lean",
    "verify_lean_proof",
    "ReplicaAgent",
    "ReplicaConfig",
    "ReplicaResult",
    "create_app",
    "run_showdown",
    "AdapterMergeAudit",
    "CurriculumSummary",
    "EvolutionLedger",
    "FuseAudit",
    "GateConfig",
    "GateDecision",
    "RepairCurriculumSummary",
    "RepairTrajectory",
    "WeightedExample",
    "build_repair_trajectory_curriculum",
    "build_weighted_curriculum",
    "evaluate_generation_gate",
    "export_repair_trajectories_jsonl",
    "export_weighted_curriculum",
    "fuse_mlx_adapter",
    "merge_adapter_weights",
    "merge_npz_adapters",
    "run_evolution_loop",
    "DiscoveryReport",
    "ParetoGateVerdict",
    "PlaybookStore",
    "ReplayBank",
    "ReplayCase",
    "SkillBullet",
    "SkillForge",
    "audit_bullet_hygiene",
    "discover_environment",
    "extract_ast_callgraph",
    "pareto_gate_bullet",
    "reflect_trace_delta",
    "run_active_repl_probe",
    "PerfCandidate",
    "PerfForgeResult",
    "PruneForgeResult",
    "ChronicleProperty",
    "ChronicleForgeResult",
    "InvariantFinding",
    "InvariantForgeResult",
    "run_perf_forge",
    "run_prune_forge",
    "run_chronicle_forge",
    "run_invariant_forge",
    "verify_invariant_z3_sandbox",
    "detect_perf_language",
    "AutoForgeConfig",
    "AutoForgeResult",
    "run_auto_forge",
    "HardwareProfile",
    "ParallelismPolicy",
    "ScalingCurve",
    "build_parallelism_policy",
    "infer_hardware_profile",
    "probe_live_scaling",
    "StrayRescueResult",
    "rescue_stray_tool_calls",
    "CandidateEval",
    "ClimbConfig",
    "ClimbLedger",
    "ClimbReceipt",
    "ClimbStep",
    "ClimbStrategy",
    "ClimbTask",
    "ParetoVerdict",
    "TaskOutcome",
    "compare_pareto",
    "format_climb_summary",
    "load_climb_suite",
    "run_climb",
    "split_train_holdout",
]
