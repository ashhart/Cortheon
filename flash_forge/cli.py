"""FlashForge command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional


from .auto_forge import AutoForgeConfig, run_auto_forge
from .climb import ClimbConfig, ClimbStrategy, format_climb_summary, run_climb
from .client import TensorFoldClient
from .code_forge import CodeForgeTrace
from .dev_agent import run_dev_forge
from .doctor import format_doctor_report, run_doctor
from .duel import DUEL_PRESETS, run_duel
from .engine import FlashForge, ForgeConfig
from .evolve import (
    GateConfig,
    evaluate_generation_gate,
    export_repair_trajectories_jsonl,
    export_weighted_curriculum,
    format_curriculum_plan,
    format_gate_decision,
    format_repair_curriculum_plan,
    fuse_mlx_adapter,
    load_outcomes_from_eval_json,
    load_repair_trajectories,
    load_task_ids_from_eval_json,
    merge_npz_adapters,
)
from .flywheel import export_dpo_jsonl, export_sft_jsonl, format_export_summary, harvest_from_results_dir
from .god_mode import (
    run_chronicle_forge,
    run_invariant_forge,
    run_perf_forge,
    run_prune_forge,
)
from .guard import (
    SUPPORTED_RUNNERS,
    format_guard_report,
    format_guard_sarif,
    install_git_hook,
    run_guard,
    uninstall_git_hook,
)
from .integrations import ALL_HARNESSES, MCP_HARNESSES, install_commands, install_mcp
from .lean_verify import LeanVerifyTrace
from .mcp_server import run_stdio_server
from .memory import EpisodicMemory
from .progress import make_progress_callback
from .reason_forge import ReasonForgeTrace
from .replica_agent import ReplicaAgent, ReplicaConfig
from .showdown import run_showdown
from .skill_forge import SkillForge, discover_environment, format_playbook_table
from .skill_loader import SkillPack
from .spec_verify import solve_spec_verify
from .think_forge import ThinkForgeTrace

_VERSION = "2.11.0"

_STREAMS_HELP = (
    "Parallel verification streams (2, 4, or 8): "
    "2=fast sanity check ~2-3 calls, 4=balanced default ~4-7 calls, 8=max diversity"
)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="cortheon", description="Cortheon — Unified consensus & verification runtime for frozen local models")
    parser.add_argument("-V", "--version", action="version", version=f"cortheon {_VERSION}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser(
        "doctor",
        help="Run local diagnostics (OS sandbox, solver stack, harnesses, backend capabilities & live fast-route probe)",
    )
    p_doc.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible backend URL to probe")
    p_doc.add_argument("--api-key", default=None, help="Optional Bearer API key for the backend")
    p_doc.add_argument("--model", default=None, help="Optional model ID override when backend serves multiple models")
    p_doc.add_argument("--skip-live", action="store_true", help="Skip the live fast-route completion & throughput probe")
    p_doc.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON diagnostics report")

    p_solve = sub.add_parser("solve", help="Solve any hard math, logic, coding, debugging, or open-ended architecture/design problem")
    p_solve.add_argument("prompt", help="Problem statement (or @path/to/file.txt)")
    p_solve.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_solve.add_argument("--model", default=None, help="Optional model ID override when backend serves multiple models")
    p_solve.add_argument("--referee-url", default=None, help="Optional second model URL for Cross-Model Referee/Critic")
    p_solve.add_argument("--mode", choices=["auto", "code", "reason", "think", "fast", "lean"], default="auto")
    p_solve.add_argument("--streams", type=int, default=4, help=_STREAMS_HELP)
    p_solve.add_argument("--deep", action="store_true")
    p_solve.add_argument("--no-memory", action="store_true")
    p_solve.add_argument("--card-free", action="store_true", help="Bypass static prompt cards; use SkillForge JIT discovery + ACE/GEPA self-curated playbook")
    p_solve.add_argument("--active-probe", action="store_true", help="Allow model-directed live sandbox REPL API/environment probing before solving")
    p_solve.add_argument("--stream", action="store_true", help="Stream SSE tokens from upstream for socket-level early-abort cancellation")
    p_solve.add_argument("--speculative", action="store_true", help="Speculatively execute closed Python code fences in sandbox while streaming")
    p_solve.add_argument("--adaptive", action="store_true", help="Enable difficulty-aware adaptive thinking budgets")
    p_solve.add_argument("--record-flywheel", action="store_true", help="Auto-record verified Wave-2 rescue pairs to ~/.cortheon/flywheel.jsonl")
    p_solve.add_argument("--flywheel-path", default=None, help="Optional custom JSONL path for --record-flywheel")
    p_solve.add_argument("-q", "--quiet", action="store_true", help="Suppress live per-slot progress lines on stderr")

    p_proxy = sub.add_parser("proxy", help="Start drop-in OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) proxy")
    p_proxy.add_argument("--upstream", default="http://127.0.0.1:8080/v1")
    p_proxy.add_argument("--model", default=None, help="Optional upstream model ID or advertised alias override")
    p_proxy.add_argument("--referee-url", default=None)
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=18652)
    p_proxy.add_argument("--streams", type=int, default=4, help=_STREAMS_HELP)
    p_proxy.add_argument("--stream", action="store_true", help="Stream upstream completions for instant socket cancellation and speculative execution")
    p_proxy.add_argument("--adaptive", action="store_true", help="Enable difficulty-aware adaptive thinking budgets")
    p_proxy.add_argument("--no-auto-rescue", action="store_true", help="Disable automatic B=3 death-spiral rescue on tool-calling loops")
    p_proxy.add_argument("--record-flywheel", action="store_true", help="Auto-record verified Wave-2 rescue pairs to ~/.cortheon/flywheel.jsonl")
    p_proxy.add_argument("--flywheel-path", default=None, help="Optional custom JSONL path for --record-flywheel")

    p_climb = sub.add_parser(
        "climb",
        help="Closed-loop Pareto hill-climber: train failure mining -> ACE/runtime/LoRA mutations -> frozen holdout gate",
    )
    p_climb.add_argument("--suite", default="builtin:smoke", help="Benchmark suite JSON/JSONL path or 'builtin:smoke'")
    p_climb.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible backend URL")
    p_climb.add_argument("--model", default=None, help="Optional model ID or alias override")
    p_climb.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p_climb.add_argument("--iters", type=int, default=4, help="Maximum hill-climbing iterations (default: 4)")
    p_climb.add_argument("--candidates", type=int, default=3, help="Max candidate mutations evaluated per iteration")
    p_climb.add_argument("--patience", type=int, default=2, help="Stop early after N non-improving iterations")
    p_climb.add_argument("--holdout", type=float, default=0.4, help="Holdout split fraction when tasks have no explicit split")
    p_climb.add_argument("--seed", type=int, default=42, help="Deterministic train/holdout split seed")
    p_climb.add_argument("--streams", type=int, default=4, help="Initial champion stream width (default: 4)")
    p_climb.add_argument("--stream", action="store_true", help="Start champion with SSE streaming enabled")
    p_climb.add_argument("--speculative", action="store_true", help="Start champion with speculative sandbox execution enabled")
    p_climb.add_argument("--adaptive", action="store_true", help="Start champion with adaptive compute budgets enabled")
    p_climb.add_argument("--work-dir", default=".cortheon/climb", help="Directory for atomic ledger, champion JSON, and flywheel.jsonl")
    p_climb.add_argument("--out", default=None, help="Optional output path for final ClimbReceipt JSON")
    p_climb.add_argument("--trainer-cmd", default=None, help="Optional local LoRA trainer command with {train_jsonl} and {out_dir}")
    p_climb.add_argument("--max-regressions", type=int, default=0, help="Max allowed holdout regressions (default: 0)")
    p_climb.add_argument("--require-significance", action="store_true", help="Require exact McNemar p <= 0.05 for accuracy promotion")
    p_climb.add_argument("--json", dest="as_json", action="store_true", help="Print full ClimbReceipt JSON")
    p_climb.add_argument("-q", "--quiet", action="store_true", help="Suppress live progress lines on stderr")

    p_show = sub.add_parser("showdown", help="Run a live 60-second Vanilla vs Cortheon knockout on your local model")
    p_show.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_show.add_argument("--referee-url", default=None)
    p_show.add_argument("--streams", type=int, default=4, help=_STREAMS_HELP)

    p_duel = sub.add_parser("duel", help="Live side-by-side split-screen race: Vanilla (B=1) vs Cortheon v2 (B=4 early-abort)")
    p_duel.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_duel.add_argument("--preset", choices=list(DUEL_PRESETS.keys()), default="ring")
    p_duel.add_argument("--prompt", default=None, help="Custom prompt instead of a built-in preset")
    p_duel.add_argument("--expected", default="", help="Optional exact expected answer for custom prompt")
    p_duel.add_argument("--streams", type=int, default=4, help=_STREAMS_HELP)

    p_repo = sub.add_parser("repo-fix", help="Patch a repository file verified in ephemeral git worktrees")
    p_repo.add_argument("--repo", required=True)
    p_repo.add_argument("--file", required=True)
    p_repo.add_argument("--verify", required=True)
    p_repo.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_repo.add_argument("--apply", action="store_true", help="Write winning verified patch back to the repo")
    p_repo.add_argument("task")

    p_dev = sub.add_parser("dev", help="Autonomous multi-file RepoForge v2 agent with OS-sandboxed ephemeral git worktree racing")
    p_dev.add_argument("--repo", required=True)
    p_dev.add_argument("--verify", required=True)
    p_dev.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_dev.add_argument("--streams", type=int, default=4, help=_STREAMS_HELP)
    p_dev.add_argument("--apply", action="store_true", help="Apply winning verified multi-file patch to repo")
    p_dev.add_argument("-q", "--quiet", action="store_true", help="Suppress live per-slot progress lines on stderr")
    p_dev.add_argument("task")

    p_agent = sub.add_parser("agent", help="Run full autonomous ReplicaAgent (BrainState + tools + B=3 forks + Referee Gate)")
    p_agent.add_argument("--workspace", default=".")
    p_agent.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_agent.add_argument("--referee-url", default=None, help="Optional second model URL (e.g. http://127.0.0.1:8081/v1) for cross-model Referee Gate")
    p_agent.add_argument("--max-turns", type=int, default=24)
    p_agent.add_argument("--read-only", action="store_true")
    p_agent.add_argument("--no-fork", action="store_true")
    p_agent.add_argument("--no-referee", action="store_true")
    p_agent.add_argument("goal")

    p_mem = sub.add_parser("memory", help="Inspect episodic reflexion memory")
    p_mem.add_argument("--limit", type=int, default=20)

    p_skills = sub.add_parser(
        "skills",
        help="SkillForge: run live JIT OS-sandboxed API/AST/docs discovery or inspect/prune the ACE/GEPA self-curated playbook",
    )
    p_skills.add_argument("action", choices=["list", "discover", "prune"], default="list", nargs="?")
    p_skills.add_argument("--prompt", default="", help="Optional prompt/module reference for `discover`")
    p_skills.add_argument("--repo", default=None, help="Optional repo path for AST/llms.txt discovery or repo playbook")
    p_skills.add_argument("--domain", default=None, help="Optional domain filter (math, code, repo, lean)")
    p_skills.add_argument("--bullet-id", default=None, help="Bullet ID to prune when action=prune")
    p_skills.add_argument("--playbook", default=None, help="Optional custom playbook JSON path")
    p_skills.add_argument("--json", dest="as_json", action="store_true")

    p_inst = sub.add_parser(
        "install-commands",
        help="Install /cortheon slash command & tool across OMP, Pi, OpenCode, Claude Code, Cursor, and Codex",
    )
    p_inst.add_argument(
        "--harness",
        default="all",
        help=f"Comma-separated list or 'all' ({', '.join(ALL_HARNESSES)})",
    )
    p_inst.add_argument("--project", default=None, help="Install project-locally into this directory instead of $HOME")
    p_inst.add_argument("--profile", default=None, help="Optional OMP profile name (e.g. cortheon)")
    p_inst.add_argument("--url", default="http://127.0.0.1:18651/v1", help="Default Cortheon endpoint URL for markdown commands")

    p_imcp = sub.add_parser(
        "install-mcp",
        help="Non-destructively register Cortheon's stdio MCP server in Claude Code, Cursor, OpenCode, Codex, and Windsurf",
    )
    p_imcp.add_argument(
        "--harness",
        default="all",
        help=f"Comma-separated list or 'all' ({', '.join(MCP_HARNESSES)})",
    )
    p_imcp.add_argument("--url", default="http://127.0.0.1:8080/v1", help="Default upstream OpenAI-compatible URL")
    p_imcp.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p_imcp.add_argument("--project", default=None, help="Install project-locally into this directory instead of $HOME")

    p_spec = sub.add_parser(
        "spec",
        help="Speculative Execution-Verification: draft solvers on a tiny fast model, wake big model ONLY on sandbox falsification",
    )
    p_spec.add_argument("prompt", help="Problem statement (or @path/to/file.txt)")
    p_spec.add_argument("--drafter-url", required=True, help="Fast small drafter OpenAI-compatible URL (e.g. 2B-9B local model)")
    p_spec.add_argument("--verifier-url", default="http://127.0.0.1:8080/v1", help="Big fallback verifier URL")
    p_spec.add_argument("--drafter-api-key", default=None)
    p_spec.add_argument("--verifier-api-key", default=None)
    p_spec.add_argument("--drafter-model", default=None)
    p_spec.add_argument("--verifier-model", default=None)
    p_spec.add_argument("--drafter-streams", type=int, default=3)
    p_spec.add_argument("--verifier-streams", type=int, default=4, help=_STREAMS_HELP)
    p_spec.add_argument("--deep", action="store_true")
    p_spec.add_argument("-q", "--quiet", action="store_true", help="Suppress live per-slot progress lines on stderr")
    p_spec.add_argument("--json", dest="as_json", action="store_true")

    p_guard = sub.add_parser(
        "guard",
        help="Zero-false-positive polyglot proof-carrying git diff breaker (Python/Node/TS/Go/Shell + SARIF 2.1.0)",
    )
    p_guard.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_guard.add_argument("--api-key", default=None)
    p_guard.add_argument("--model", default=None)
    p_guard.add_argument("--repo", default=".", help="Path to git repository (default: current directory)")
    p_guard.add_argument("--base-ref", default="HEAD", help="Git ref to diff against (default: HEAD)")
    p_guard.add_argument("--runner", choices=("auto",) + tuple(SUPPORTED_RUNNERS), default="auto", help="Reproducer runtime (default: auto)")
    p_guard.add_argument("--adversaries", type=int, default=3, help="Number of clean-context adversarial breakers (default: 3)")
    p_guard.add_argument("--no-baseline", action="store_true", help="Skip baseline verification on base-ref")
    p_guard.add_argument("--auto-fix", action="store_true", help="Race surgical patches in an isolated worktree until reproducers pass")
    p_guard.add_argument("--test-cmd", default=None, help="Optional test command that --auto-fix patches must also pass")
    p_guard.add_argument("--timeout", type=float, default=15.0, help="Per-reproducer sandbox timeout in seconds")
    p_guard.add_argument("--sarif", default=None, help="Write SARIF 2.1.0 report to path (or '-' for stdout)")
    p_guard.add_argument("-q", "--quiet", action="store_true", help="Suppress live per-slot progress lines on stderr")
    p_guard.add_argument("--json", dest="as_json", action="store_true")

    p_web_guard = sub.add_parser(
        "web-guard",
        help="Deterministic Three.js / WebGL headless Chromium guard (CPU SwiftShader)",
    )
    p_web_guard.add_argument("html_files", nargs="+", help="One or more self-contained HTML scene files to verify")
    p_web_guard.add_argument("--allow-addons", action="store_true", help="Allow examples/jsm and three/addons imports")
    p_web_guard.add_argument("--static-only", action="store_true", help="Run Check 1 (static HTML/JS) only")
    p_web_guard.add_argument("--settle-ms", type=int, default=3500, help="Post-load settle wait in ms (default: 3500)")
    p_web_guard.add_argument("--width", type=int, default=1024, help="Viewport width (default: 1024)")
    p_web_guard.add_argument("--height", type=int, default=768, help="Viewport height (default: 768)")
    p_web_guard.add_argument("--output-dir", default=None, help="Save default/bare/orbited PNGs into this directory")
    p_web_guard.add_argument("--chromium", default=None, help="Explicit Chromium executable path")
    p_web_guard.add_argument("--out-json", default=None, help="Write structured JSON report to this path")
    p_web_guard.add_argument("--json", dest="as_json", action="store_true")

    p_hooks = sub.add_parser(
        "install-hooks",
        help="Non-destructively install (or uninstall) a git pre-push hook running `cortheon guard`",
    )
    p_hooks.add_argument("--repo", default=".", help="Path to git repository (default: current directory)")
    p_hooks.add_argument("--url", default="http://127.0.0.1:8080/v1", help="Backend URL for `cortheon guard`")
    p_hooks.add_argument("--hook-name", default="pre-push", help="Git hook name (default: pre-push)")
    p_hooks.add_argument("--non-blocking", action="store_true", help="Warn on proven bugs without blocking git push")
    p_hooks.add_argument("--force", action="store_true", help="Overwrite an existing non-Cortheon hook")
    p_hooks.add_argument("--uninstall", action="store_true", help="Remove an installed Cortheon git hook")

    p_mcp = sub.add_parser(
        "mcp",
        help="Run zero-dependency stdio MCP server exposing cortheon_verify, cortheon_guard, cortheon_spec_verify, cortheon_discover, cortheon_god, cortheon_auto, and cortheon_doctor",
    )
    p_mcp.add_argument("--url", default=None, help="Default upstream OpenAI-compatible URL (or set CORTHEON_URL)")
    p_mcp.add_argument("--api-key", default=None)
    p_mcp.add_argument("--model", default=None)

    p_god = sub.add_parser(
        "god",
        help="Polyglot God-Mode Suite: perf (Python/C++/C/Rust/Go 100x racing), prune (polyglot safe deletion), chronicle (git bugs -> property tests), invariants (Z3 proofs/counterexamples)",
    )
    p_god.add_argument("action", choices=["perf", "prune", "chronicle", "invariants"])
    p_god.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_god.add_argument("--api-key", default=None)
    p_god.add_argument("--model", default=None)
    p_god.add_argument("--file", default=None, help="Target source file (for `perf` and `invariants`)")
    p_god.add_argument("--harness", default=None, help="Equivalence + benchmark harness file (for `perf`)")
    p_god.add_argument("--lang", choices=["auto", "python", "cpp", "c", "rust", "go"], default="auto", help="Language override (for `perf`)")
    p_god.add_argument("--repo", default=".", help="Target git repository (for `prune` and `chronicle`)")
    p_god.add_argument("--verify", default="pytest -q", help="Verification shell command (for `prune`)")
    p_god.add_argument("--ext", nargs="+", default=None, help="Optional file extensions to prune (e.g. .cpp .hpp .rs .go .py)")
    p_god.add_argument("--pathspec", default=None, help="Optional git pathspec filter (for `chronicle`)")
    p_god.add_argument("--streams", type=int, default=0, help="Parallel streams for `perf` (0 = hardware-aware auto)")
    p_god.add_argument("--hardware-profile", choices=["auto", "single_gpu", "multi_gpu", "api"], default="auto", help="Hardware topology profile for auto concurrency sizing")
    p_god.add_argument("--trials", type=int, default=5, help="Benchmark timing trials (for `perf`)")
    p_god.add_argument("--max-commits", type=int, default=8, help="Max historical bug-fix commits to mine (for `chronicle`)")
    p_god.add_argument("--max-invariants", type=int, default=5, help="Max implicit invariants to prove/refute (for `invariants`)")
    p_god.add_argument("--no-llm", action="store_true", help="Phase-1 deterministic polyglot delta-debugging only (for `prune`)")
    p_god.add_argument("--guard", action="store_true", help="Also run `cortheon guard` adversarial equivalence check (for `prune`)")
    p_god.add_argument("--apply", action="store_true", help="Apply proven winner back to disk (for `perf` and `prune`)")
    p_god.add_argument("--out", default=None, help="Write generated output file (e.g. property test suite for `chronicle`)")
    p_god.add_argument("--thinking", action="store_true", help="Allow reasoning/thinking tokens on hybrid thinking backends")
    p_god.add_argument("-q", "--quiet", action="store_true")
    p_god.add_argument("--json", dest="as_json", action="store_true")

    p_auto = sub.add_parser(
        "auto",
        help="Unified autonomous pipeline chaining SkillForge -> RepoForge v2 -> Guard -> Polyglot God-Mode",
    )
    p_auto.add_argument("--repo", default=".", help="Target git repository path")
    p_auto.add_argument("--verify", default="pytest -q", help="Shell verification command")
    p_auto.add_argument("--task", default=None, help="Optional RepoForge v2 multi-file engineering task")
    p_auto.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p_auto.add_argument("--api-key", default=None)
    p_auto.add_argument("--model", default=None)
    p_auto.add_argument("--no-guard", action="store_true", help="Skip `cortheon guard` adversarial diff gate")
    p_auto.add_argument("--perf-file", default=None, help="Optional source file for PerfForge speedup stage")
    p_auto.add_argument("--perf-harness", default=None, help="Optional harness file for PerfForge speedup stage")
    p_auto.add_argument("--perf-lang", choices=["auto", "python", "cpp", "c", "rust", "go"], default="auto")
    p_auto.add_argument("--prune", action="store_true", help="Run polyglot PruneForge dead-code deletion stage")
    p_auto.add_argument("--prune-no-llm", action="store_true", help="Deterministic AST/brace prune only")
    p_auto.add_argument("--chronicle", action="store_true", help="Run ChronicleForge git-history property test synthesis")
    p_auto.add_argument("--chronicle-max-commits", type=int, default=5)
    p_auto.add_argument("--chronicle-pathspec", default=None)
    p_auto.add_argument("--chronicle-out", default=None)
    p_auto.add_argument("--invariants-file", default=None, help="Optional Python file for Z3 InvariantForge stage")
    p_auto.add_argument("--invariants-max", type=int, default=5)
    p_auto.add_argument("--streams", type=int, default=0, help="Parallel streams override (0 = hardware-aware auto)")
    p_auto.add_argument("--hardware-profile", choices=["auto", "single_gpu", "multi_gpu", "api"], default="auto")
    p_auto.add_argument("--apply", action="store_true", help="Apply guard-verified edits to disk")
    p_auto.add_argument("--thinking", action="store_true")
    p_auto.add_argument("-q", "--quiet", action="store_true")
    p_auto.add_argument("--json", dest="as_json", action="store_true")

    p_dpo = sub.add_parser(
        "export-dpo",
        help="Self-Play Verification Flywheel: harvest mechanically verified (chosen, rejected) DPO pairs into JSONL",
    )
    p_dpo.add_argument("--results-dir", default="results", help="Directory containing Cortheon result JSONs / flywheel.jsonl")
    p_dpo.add_argument("--datasets-dir", default="bench/datasets", help="Optional dataset dir for prompt joining")
    p_dpo.add_argument("--out", required=True, help="Output DPO JSONL path")

    p_sft = sub.add_parser(
        "export-sft",
        help="Self-Play Verification Flywheel: export mechanically verified SFT traces into chat JSONL",
    )
    p_sft.add_argument("--results-dir", default="results", help="Directory containing Cortheon result JSONs / flywheel.jsonl")
    p_sft.add_argument("--datasets-dir", default="bench/datasets", help="Optional dataset dir for prompt joining")
    p_sft.add_argument("--out", required=True, help="Output SFT JSONL path")

    p_evo = sub.add_parser(
        "evolve",
        help="Cortheon Evolve: oracle-free weighted curriculum builder, dual-regime McNemar gate, and sign-consensus adapter soup",
    )
    p_evo.add_argument("--results-dir", default="results", help="Directory containing Cortheon result JSONs")
    p_evo.add_argument("--flywheel-log", default=None, help="Optional live flywheel.jsonl path")
    p_evo.add_argument("--datasets-dir", default="bench/datasets", help="Optional dataset dir for prompt joining")
    p_evo.add_argument("--out-dir", default="evolve_out", help="Output directory for weighted DPO/SFT curriculum")
    p_evo.add_argument("--gate-base", default=None, help="Baseline eval JSON for dual-regime statistical gating")
    p_evo.add_argument("--gate-cand", default=None, help="Candidate eval JSON for dual-regime statistical gating")
    p_evo.add_argument("--gate-arm", default=None, help="Optional single-shot arm name if eval JSON is multi-arm")
    p_evo.add_argument("--gate-verified-base", default=None, help="Optional verified-consensus baseline JSON")
    p_evo.add_argument("--gate-verified-cand", default=None, help="Optional verified-consensus candidate JSON")
    p_evo.add_argument("--gate-verified-arm", default=None, help="Optional verified-regime arm name (defaults to --gate-arm)")
    p_evo.add_argument("--min-gain", type=int, default=1, help="Minimum net single-shot problems fixed (default: 1)")
    p_evo.add_argument("--max-regressions", type=int, default=2, help="Maximum allowed single-shot regressions (default: 2)")
    p_evo.add_argument("--repair-trajectories", default=None, help="JSON/JSONL of multi-turn repair trajectories to export for mlx-lm/TRL")
    p_evo.add_argument("--exclude-ids-from", nargs="+", default=None, help="Held-out eval JSON(s) whose task IDs are strictly excluded from training")
    p_evo.add_argument("--clean-only", action="store_true", help="Only keep warning-clean (Tests+Clean) repair trajectories")
    p_evo.add_argument("--merge-adapters", nargs="+", default=None, help="Two or more .npz adapter files to merge")
    p_evo.add_argument("--weights", nargs="+", type=float, default=None, help="Optional weights matching --merge-adapters")
    p_evo.add_argument("--no-sign-consensus", action="store_true", help="Use plain weighted average instead of sign-consensus")
    p_evo.add_argument("--trim-density", type=float, default=1.0, help="Fraction of top-magnitude weights kept per tensor (0, 1]")
    p_evo.add_argument("--out", default=None, help="Output .npz path when using --merge-adapters")
    p_evo.add_argument("--fuse-base-model", default=None, help="Base MLX model directory for verified mlx_lm.fuse")
    p_evo.add_argument("--fuse-adapter", default=None, help="LoRA adapter dir or TIES .npz soup to fuse into base model")
    p_evo.add_argument("--fuse-adapter-config", default=None, help="Optional adapter_config.json path when fusing a .npz soup")
    p_evo.add_argument("--fuse-out", default=None, help="Output fused MLX model directory")
    p_evo.add_argument("--json", dest="as_json", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "mcp":
        run_stdio_server(default_url=args.url, api_key=args.api_key, model=args.model)
        return

    if args.cmd == "evolve":
        if args.fuse_base_model or args.fuse_adapter or args.fuse_out:
            if not (args.fuse_base_model and args.fuse_adapter and args.fuse_out):
                raise SystemExit("`cortheon evolve --fuse-*` requires --fuse-base-model, --fuse-adapter, and --fuse-out")
            audit = fuse_mlx_adapter(
                Path(args.fuse_base_model),
                Path(args.fuse_adapter),
                Path(args.fuse_out),
                adapter_config_path=Path(args.fuse_adapter_config) if args.fuse_adapter_config else None,
            )
            if args.as_json:
                print(json.dumps(audit.to_dict(), indent=2))
            else:
                print(
                    f"[Cortheon Evolve] Verified MLX fuse: {audit.changed_tensors}/{audit.total_tensors} tensors modified "
                    f"-> {audit.save_path}\n  sha256: {audit.sha256}"
                )
            return

        if args.repair_trajectories:
            excl_ids: set[str] = set()
            for ep in (args.exclude_ids_from or []):
                excl_ids.update(load_task_ids_from_eval_json(Path(ep)))
            trajs = load_repair_trajectories(Path(args.repair_trajectories))
            _, r_summary = export_repair_trajectories_jsonl(
                trajs,
                Path(args.out_dir),
                exclude_ids=excl_ids,
                clean_only=bool(args.clean_only),
            )
            if args.as_json:
                print(json.dumps(r_summary.to_dict(), indent=2))
            else:
                print(format_repair_curriculum_plan(r_summary))
            return

        if args.merge_adapters:
            if not args.out:
                raise SystemExit("`cortheon evolve --merge-adapters` requires `--out merged.npz`")
            audit = merge_npz_adapters(
                [Path(p) for p in args.merge_adapters],
                Path(args.out),
                weights=args.weights,
                sign_consensus=not args.no_sign_consensus,
                trim_density=args.trim_density,
            )
            if args.as_json:
                print(json.dumps(audit.to_dict(), indent=2))
            else:
                print(
                    f"[Cortheon Evolve] Merged {audit.num_adapters} adapters ({audit.num_tensors} tensors, "
                    f"weights={audit.normalized_weights}, sign_consensus={audit.sign_consensus}) -> {audit.out_path}\n"
                    f"  sha256: {audit.sha256}"
                )
            return

        if args.gate_base and args.gate_cand:
            ver_arm = args.gate_verified_arm or args.gate_arm
            base_s = load_outcomes_from_eval_json(Path(args.gate_base), arm=args.gate_arm)
            cand_s = load_outcomes_from_eval_json(Path(args.gate_cand), arm=args.gate_arm)
            base_v = (
                load_outcomes_from_eval_json(Path(args.gate_verified_base), arm=ver_arm)
                if args.gate_verified_base
                else None
            )
            cand_v = (
                load_outcomes_from_eval_json(Path(args.gate_verified_cand), arm=ver_arm)
                if args.gate_verified_cand
                else None
            )
            decision = evaluate_generation_gate(
                base_single_shot=base_s,
                cand_single_shot=cand_s,
                base_verified=base_v,
                cand_verified=cand_v,
                config=GateConfig(
                    min_single_shot_net_gain=args.min_gain,
                    max_single_shot_regressions=args.max_regressions,
                ),
            )
            if args.as_json:
                print(json.dumps(decision.to_dict(), indent=2))
            else:
                print(format_gate_decision(decision))
            if not decision.accepted:
                sys.exit(2)
            return

        ds_dir = Path(args.datasets_dir) if args.datasets_dir and Path(args.datasets_dir).exists() else None
        fw_log = Path(args.flywheel_log) if args.flywheel_log else None
        _, summary = export_weighted_curriculum(
            results_dir=Path(args.results_dir) if args.results_dir else None,
            flywheel_log=fw_log,
            datasets_dir=ds_dir,
            out_dir=Path(args.out_dir),
        )
        if args.as_json:
            print(json.dumps(summary.to_dict(), indent=2))
        else:
            print(format_curriculum_plan(summary))
        return

    if args.cmd in ("export-dpo", "export-sft"):
        ds_dir = Path(args.datasets_dir) if args.datasets_dir and Path(args.datasets_dir).exists() else None
        pairs = harvest_from_results_dir(args.results_dir, datasets_dir=ds_dir)
        stats = export_dpo_jsonl(pairs, args.out) if args.cmd == "export-dpo" else export_sft_jsonl(pairs, args.out)
        print(format_export_summary(stats))
        return

    if args.cmd == "install-hooks":
        if args.uninstall:
            removed = uninstall_git_hook(args.repo, hook_name=args.hook_name, force=args.force)
            print(f"[Cortheon] {'Removed' if removed else 'No Cortheon'} `{args.hook_name}` hook in {args.repo}")
        else:
            hook_path = install_git_hook(
                args.repo,
                url=args.url,
                hook_name=args.hook_name,
                block_on_bug=not args.non_blocking,
                force=args.force,
            )
            print(f"[Cortheon] Installed `{args.hook_name}` guard hook -> {hook_path}")
        return

    if args.cmd == "guard":
        async def _run_guard() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet or args.as_json or args.sarif == "-")
            async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                report = await run_guard(
                    client,
                    args.repo,
                    base_ref=args.base_ref,
                    runner=args.runner,
                    num_adversaries=args.adversaries,
                    verify_baseline=not args.no_baseline,
                    auto_fix=args.auto_fix,
                    test_cmd=args.test_cmd,
                    timeout_s=args.timeout,
                    on_event=on_event,
                )
            if args.sarif:
                sarif_json = json.dumps(format_guard_sarif(report), indent=2) + "\n"
                if args.sarif == "-":
                    print(sarif_json, end="")
                else:
                    Path(args.sarif).write_text(sarif_json, encoding="utf-8")
                    if not args.as_json:
                        print(f"[Cortheon Guard] Wrote SARIF 2.1.0 report -> {args.sarif}", file=sys.stderr)
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            elif args.sarif != "-":
                print(format_guard_report(report))
            if not report.clean:
                sys.exit(1)

        asyncio.run(_run_guard())
        return

    if args.cmd == "web-guard":
        from .web_guard import evaluate_html_batch, format_web_guard_report

        reports = evaluate_html_batch(
            args.html_files,
            core_only=not args.allow_addons,
            viewport=(args.width, args.height),
            settle_ms=args.settle_ms,
            output_dir=args.output_dir,
            chromium_path=args.chromium,
            static_only=args.static_only,
        )
        payload = reports[0].to_dict() if len(reports) == 1 else [r.to_dict() for r in reports]
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            for rep in reports:
                print(format_web_guard_report(rep))
        if not all(r.passed for r in reports):
            sys.exit(1)
        return

    if args.cmd == "spec":
        prompt = args.prompt
        if prompt.startswith("@"):
            prompt = Path(prompt[1:]).read_text(encoding="utf-8")

        async def _run_spec() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet or args.as_json)
            skills = SkillPack()
            mem = EpisodicMemory(enabled=False)
            async with (
                TensorFoldClient(base_url=args.drafter_url, api_key=args.drafter_api_key, model=args.drafter_model) as drafter,
                TensorFoldClient(base_url=args.verifier_url, api_key=args.verifier_api_key, model=args.verifier_model) as verifier,
            ):
                trace = await solve_spec_verify(
                    drafter,
                    verifier,
                    skills,
                    mem,
                    prompt,
                    drafter_streams=args.drafter_streams,
                    verifier_streams=args.verifier_streams,
                    deep=args.deep,
                    on_event=on_event,
                )
            if args.as_json:
                out = {
                    "answer": trace.answer,
                    "accepted_by_drafter": trace.accepted_by_drafter,
                    "escalated": trace.escalated,
                    "escalation_reason": trace.escalation_reason,
                    "drafter_model": trace.drafter_model,
                    "verifier_model": trace.verifier_model,
                    "drafter_consensus_count": trace.drafter_consensus_count,
                    "drafter_calls": trace.drafter_calls,
                    "drafter_tokens": trace.drafter_tokens,
                    "verifier_calls": trace.verifier_calls,
                    "verifier_tokens": trace.verifier_tokens,
                    "total_wall_s": round(trace.total_wall_s, 2),
                }
                print(json.dumps(out, indent=2))
            else:
                path = "ACCEPTED_BY_DRAFTER (0 big-model calls!)" if trace.accepted_by_drafter else f"ESCALATED ({trace.escalation_reason})"
                print(f"[SpecVerify] {path} | wall={trace.total_wall_s:.2f}s")
                print(f"  Drafter ({trace.drafter_model}): {trace.drafter_calls} calls, {trace.drafter_tokens} tok ({trace.drafter_wall_s:.2f}s)")
                print(f"  Verifier ({trace.verifier_model}): {trace.verifier_calls} calls, {trace.verifier_tokens} tok ({trace.verifier_wall_s:.2f}s)")
                print(f"ANSWER: {trace.answer}")

        asyncio.run(_run_spec())
        return

    if args.cmd == "doctor":
        report = asyncio.run(
            run_doctor(
                url=args.url,
                api_key=args.api_key,
                model=args.model,
                skip_live=args.skip_live,
            )
        )
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(format_doctor_report(report))
        if not report.ok:
            sys.exit(1)
        return

    if args.cmd == "install-commands":
        targets = ALL_HARNESSES if args.harness.strip().lower() == "all" else [x.strip() for x in args.harness.split(",") if x.strip()]
        proj_path = Path(args.project) if args.project else None
        written = install_commands(targets, project_dir=proj_path, omp_profile=args.profile, default_url=args.url)
        print(f"[Cortheon] Installed /cortheon across {len(written)} target(s):")
        for p in written:
            print(f"  - {p}")
        return

    if args.cmd == "install-mcp":
        targets = MCP_HARNESSES if args.harness.strip().lower() == "all" else [x.strip() for x in args.harness.split(",") if x.strip()]
        proj_path = Path(args.project) if args.project else None
        written = install_mcp(targets, url=args.url, api_key=args.api_key, project_dir=proj_path)
        print(f"[Cortheon] Registered MCP server across {len(written)} config(s):")
        for p in written:
            print(f"  - {p}")
        return

    if args.cmd == "proxy":
        try:
            import uvicorn

            from .proxy import create_app
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise SystemExit(
                "cortheon proxy needs the proxy extra: pip install 'cortheon[proxy]'"
            ) from exc
        cockpit_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        app = create_app(
            upstream_url=args.upstream,
            referee_url=args.referee_url,
            upstream_model=args.model,
            num_streams=args.streams,
            auto_rescue=not args.no_auto_rescue,
            record_flywheel=args.record_flywheel,
            flywheel_path=Path(args.flywheel_path) if args.flywheel_path else None,
            cockpit_url=f"http://{cockpit_host}:{args.port}/ui",
            stream=bool(args.stream),
            adaptive_compute=bool(args.adaptive),
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.cmd == "climb":
        async def _run_climb() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet)
            init_strat = ClimbStrategy(
                streams=args.streams,
                stream=bool(args.stream),
                speculative=bool(args.speculative),
                adaptive_compute=bool(args.adaptive),
                label="baseline",
            )
            cfg = ClimbConfig(
                base_url=args.url,
                model=args.model,
                api_key=args.api_key,
                max_iters=args.iters,
                candidates_per_iter=args.candidates,
                patience=args.patience,
                holdout_fraction=args.holdout,
                split_seed=args.seed,
                work_dir=Path(args.work_dir),
                out_path=Path(args.out) if args.out else None,
                max_regressions=args.max_regressions,
                require_significance=bool(args.require_significance),
                trainer_cmd=args.trainer_cmd,
                initial_strategy=init_strat,
            )
            receipt = await run_climb(args.suite, cfg, on_event=on_event)
            if args.as_json:
                print(json.dumps(receipt.to_dict(), indent=2))
            else:
                print(format_climb_summary(receipt))

        asyncio.run(_run_climb())
        return

    if args.cmd == "showdown":
        asyncio.run(run_showdown(args.url, referee_url=args.referee_url, streams=args.streams))
        return

    if args.cmd == "duel":
        asyncio.run(
            run_duel(
                args.url,
                preset=args.preset,
                custom_prompt=args.prompt,
                expected=args.expected,
                streams=args.streams,
            )
        )
        return

    if args.cmd == "memory":
        mem = EpisodicMemory()
        lessons = mem.list_recent(args.limit)
        print(f"Total lessons stored: {mem.count()}")
        for l in lessons:
            print(f"#{l.id} (hits={l.hits}) {l.format_compact()}")
        mem.close()
        return

    if args.cmd == "skills":
        sf = SkillForge(playbook_path=args.playbook, repo_dir=args.repo)
        if args.action == "discover":
            disc = discover_environment(args.prompt, repo_dir=args.repo)
            if args.as_json:
                print(json.dumps(disc.to_dict(), indent=2))
            else:
                print(disc.format_prompt_block(max_chars=4000) or "(no live environment symbols discovered)")
            return
        if args.action == "prune":
            if not args.bullet_id:
                raise SystemExit("`cortheon skills prune` requires `--bullet-id <id>`")
            ok = sf.playbook.prune_bullet(args.bullet_id)
            if args.as_json:
                print(json.dumps({"pruned": ok, "bullet_id": args.bullet_id}))
            else:
                print(f"[SkillForge] Pruned {args.bullet_id}: {ok}")
            return
        bullets = sf.playbook.list_bullets(domain=args.domain)
        if args.as_json:
            print(json.dumps([b.to_dict() for b in bullets], indent=2))
        else:
            print(format_playbook_table(bullets))
        return

    if args.cmd == "god":
        async def _run_god() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet)
            if args.action == "perf":
                if not (args.file and args.harness):
                    raise SystemExit("`cortheon god perf` requires `--file <module.py>` and `--harness <harness.py>`")
                base_src = Path(args.file).read_text(encoding="utf-8")
                harn_src = Path(args.harness).read_text(encoding="utf-8")
                async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                    await client.probe()
                    res = await run_perf_forge(
                        client,
                        base_src,
                        harn_src,
                        language=args.lang,
                        file_path=args.file,
                        num_streams=args.streams if args.streams > 0 else None,
                        hardware_profile=args.hardware_profile,
                        trials=args.trials,
                        enable_thinking=args.thinking,
                        on_event=on_event,
                    )
                if args.apply and res.ok and res.winner_code:
                    Path(args.file).write_text(res.winner_code, encoding="utf-8")
                if args.as_json:
                    print(json.dumps(res.to_dict(), indent=2))
                else:
                    print(
                        f"[PerfForge:{res.language}] ok={res.ok} speedup={res.speedup:.2f}x "
                        f"({res.baseline_ms:.3f}ms -> {res.winner_ms:.3f}ms) "
                        f"winner={res.winner_name} wall={res.wall_s:.2f}s sandbox={res.sandbox_backend}"
                    )
                if not res.ok:
                    sys.exit(1)
                return

            if args.action == "prune":
                if args.no_llm:
                    res = await run_prune_forge(
                        args.repo,
                        args.verify,
                        client=None,
                        extensions=args.ext,
                        apply_winner=args.apply,
                        enable_semantic_consolidation=False,
                        enable_guard_check=False,
                        on_event=on_event,
                    )
                else:
                    async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                        await client.probe()
                        res = await run_prune_forge(
                            args.repo,
                            args.verify,
                            client=client,
                            extensions=args.ext,
                            apply_winner=args.apply,
                            enable_semantic_consolidation=True,
                            enable_guard_check=args.guard,
                            enable_thinking=args.thinking,
                            on_event=on_event,
                        )
                if args.as_json:
                    print(json.dumps(res.to_dict(), indent=2))
                else:
                    print(
                        f"[PruneForge] ok={res.ok} sloc={res.baseline_sloc}->{res.final_sloc} "
                        f"(-{res.lines_deleted} lines, -{res.reduction_pct:.1f}%) "
                        f"verify_ok={res.verify_ok} guard_bugs={res.guard_bugs_found} wall={res.wall_s:.2f}s"
                    )
                if not res.verify_ok:
                    sys.exit(1)
                return

            if args.action == "chronicle":
                async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                    await client.probe()
                    res = await run_chronicle_forge(
                        client,
                        args.repo,
                        max_commits=args.max_commits,
                        pathspec=args.pathspec,
                        enable_thinking=args.thinking,
                        on_event=on_event,
                    )
                if args.out and res.combined_test_file:
                    out_p = Path(args.out)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(res.combined_test_file, encoding="utf-8")
                if args.as_json:
                    print(json.dumps(res.to_dict(), indent=2))
                else:
                    print(
                        f"[ChronicleForge] ok={res.ok} dual_proven={len(res.proven_properties)}/{res.commits_scanned} "
                        f"rejected={len(res.rejected_properties)} wall={res.wall_s:.2f}s"
                    )
                    for p in res.proven_properties:
                        print(f"  + {p.commit_sha[:8]} {p.test_name}: {p.commit_subject}")
                if not res.ok:
                    sys.exit(1)
                return

            if args.action == "invariants":
                if not args.file:
                    raise SystemExit("`cortheon god invariants` requires `--file <module.py>`")
                src = Path(args.file).read_text(encoding="utf-8")
                async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                    await client.probe()
                    res = await run_invariant_forge(
                        client,
                        src,
                        max_invariants=args.max_invariants,
                        enable_thinking=args.thinking,
                        on_event=on_event,
                    )
                if args.as_json:
                    print(json.dumps(res.to_dict(), indent=2))
                else:
                    print(
                        f"[InvariantForge] ok={res.ok} proven={len(res.proven)} "
                        f"refuted={len(res.refuted)} unproven={len(res.unproven)} wall={res.wall_s:.2f}s"
                    )
                    for f in res.proven:
                        print(f"  [PROVEN]  {f.name}: {f.statement}")
                    for f in res.refuted:
                        print(f"  [REFUTED] {f.name}: {f.counterexample}")
                return

        asyncio.run(_run_god())
        return

    if args.cmd == "auto":
        async def _run_auto() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet)
            cfg = AutoForgeConfig(
                repo_dir=args.repo,
                verify_cmd=args.verify,
                task=args.task,
                enable_guard=not args.no_guard,
                perf_file=args.perf_file,
                perf_harness=args.perf_harness,
                perf_language=args.perf_lang,
                enable_prune=bool(args.prune),
                prune_no_llm=bool(args.prune_no_llm),
                enable_chronicle=bool(args.chronicle),
                chronicle_max_commits=args.chronicle_max_commits,
                chronicle_pathspec=args.chronicle_pathspec,
                chronicle_out=args.chronicle_out,
                invariants_file=args.invariants_file,
                invariants_max=args.invariants_max,
                num_streams=args.streams,
                hardware_profile=args.hardware_profile,
                apply=bool(args.apply),
                enable_thinking=bool(args.thinking),
            )
            needs_llm = bool(
                args.task
                or (not args.no_guard)
                or (args.perf_file and args.perf_harness)
                or (args.prune and not args.prune_no_llm)
                or args.chronicle
                or args.invariants_file
            )
            if needs_llm:
                async with TensorFoldClient(base_url=args.url, api_key=args.api_key, model=args.model) as client:
                    await client.probe()
                    res = await run_auto_forge(client, cfg, on_event=on_event)
            else:
                res = await run_auto_forge(None, cfg, on_event=on_event)
            if args.as_json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                print(
                    f"[AutoForge] ok={res.ok} stages={','.join(res.stages_run)} "
                    f"applied={len(res.applied_files)} wall={res.wall_s:.2f}s"
                    + (f" blocked={res.blocked_reason}" if res.blocked_reason else "")
                )
            if not res.ok:
                sys.exit(1)

        asyncio.run(_run_auto())
        return

    if args.cmd == "solve":
        prompt = args.prompt
        if prompt.startswith("@"):
            prompt = Path(prompt[1:]).read_text(encoding="utf-8")

        async def _run() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet)
            cfg = ForgeConfig(
                base_url=args.url,
                referee_url=args.referee_url,
                model=args.model,
                num_streams=args.streams,
                deep=args.deep,
                enable_memory=not args.no_memory,
                card_free=bool(args.card_free),
                active_repl_probe=bool(args.active_probe),
                stream=bool(args.stream or args.speculative),
                speculative=bool(args.speculative) if args.speculative else None,
                adaptive_compute=bool(args.adaptive),
                record_flywheel=args.record_flywheel,
                flywheel_path=Path(args.flywheel_path) if args.flywheel_path else None,
            )
            async with FlashForge(cfg) as ff:
                force = None if args.mode == "auto" else args.mode
                res = await ff.solve(prompt, force_mode=force, on_event=on_event)
                print(f"[Cortheon] mode={res.mode} wall={res.wall_s:.2f}s stats={res.token_stats}")
                if isinstance(res.raw_trace, ReasonForgeTrace):
                    print(f"[ReasonForge] consensus={res.raw_trace.consensus_type} wave2={res.raw_trace.wave2_triggered}")
                    print(res.raw_trace.final_explanation)
                elif isinstance(res.raw_trace, CodeForgeTrace):
                    print(
                        f"[CodeForge] winner={res.raw_trace.winner_name} "
                        f"aborted={res.raw_trace.early_aborted_slots} "
                        f"redteam_kills={len(res.raw_trace.redteam_valid_kills)} wave2={res.raw_trace.wave2_triggered}"
                    )
                    print(res.answer)
                elif isinstance(res.raw_trace, LeanVerifyTrace):
                    print(
                        f"[LeanVerify] verified={res.raw_trace.verified} clean={res.raw_trace.winner_clean} "
                        f"winner={res.raw_trace.winner_name} aborted={res.raw_trace.early_aborted_slots} "
                        f"repairs={res.raw_trace.repairs_used}"
                    )
                    print(res.answer)
                else:
                    print(res.answer)
                if res.flywheel_recorded:
                    print("[Flywheel] Recorded verified Wave-2 rescue pair for DPO export.")
                if res.lesson_learned:
                    print(f"[EpisodicMemory] Learned: {res.lesson_learned}")

        asyncio.run(_run())
        return

    if args.cmd == "agent":
        async def _run_agent() -> None:
            async with FlashForge(ForgeConfig(base_url=args.url)) as ff:
                ref_client = None
                if args.referee_url:
                    ref_client = TensorFoldClient(base_url=args.referee_url)
                    await ref_client.probe()
                try:
                    rcfg = ReplicaConfig(
                        max_turns=args.max_turns,
                        read_only=args.read_only,
                        enable_strategic_fork=not args.no_fork,
                        enable_referee=not args.no_referee,
                        verbose=True,
                    )
                    agent = ReplicaAgent(
                        client=ff.client,
                        skills=ff.skills,
                        memory=ff.memory,
                        workspace=args.workspace,
                        config=rcfg,
                        referee_client=ref_client,
                    )
                    res = await agent.run(args.goal)
                finally:
                    if ref_client:
                        await ref_client.close()
                print(
                    f"\n[ReplicaAgent DONE] ok={res.ok} referee_confirmed={res.confirmed_by_referee} "
                    f"turns={res.turns_used} forks={res.strategic_forks} ref_rejects={res.referee_rejections} "
                    f"wall={res.wall_s:.1f}s files={res.modified_files}"
                )
                print("\n--- FINAL SUMMARY ---\n" + res.summary)
                if not res.ok:
                    sys.exit(1)

        asyncio.run(_run_agent())
        return

    if args.cmd == "dev":
        async def _run_dev() -> None:
            _, on_event = make_progress_callback(quiet=args.quiet)
            async with FlashForge(ForgeConfig(base_url=args.url, num_streams=args.streams)) as ff:
                res = await run_dev_forge(
                    client=ff.client,
                    skills=ff.skills,
                    memory=ff.memory,
                    repo_dir=args.repo,
                    task=args.task,
                    verify_cmd=args.verify,
                    num_streams=args.streams,
                    apply_winner=args.apply,
                    on_event=on_event,
                )
                print(
                    f"[RepoForge v2] ok={res.ok} clean={res.winner_clean} winner={res.winner_name} "
                    f"files={res.touched_files} aborted={res.early_aborted_slots} "
                    f"repairs={res.repairs_used} wave2={res.wave2_triggered} "
                    f"rt_kills={len(res.redteam_kills)} wall={res.wall_s:.1f}s"
                )
                if res.diff_text:
                    print(res.diff_text[:3000])
                if not res.ok:
                    sys.exit(1)

        asyncio.run(_run_dev())
        return

    if args.cmd == "repo-fix":
        async def _run_repo() -> None:
            async with FlashForge(ForgeConfig(base_url=args.url)) as ff:
                out = await ff.solve_repo_file(args.repo, args.file, args.task, args.verify)
                print(json.dumps({k: v for k, v in out.items() if k != "code"}, indent=2))
                if out["ok"] and args.apply and out["code"]:
                    (Path(args.repo) / args.file).write_text(out["code"], encoding="utf-8")
                    print(f"Applied verified patch from {out['winner']} to {args.file}")
                elif not out["ok"]:
                    sys.exit(1)

        asyncio.run(_run_repo())


if __name__ == "__main__":
    main()
