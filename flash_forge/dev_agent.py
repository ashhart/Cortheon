"""RepoForge v2 (DevForge): Parallel OS-Sandboxed Multi-File Worktree Patch Racer.

Brings CodeForge v9's streaming consensus + compiler/test TIR self-repair loop to real
multi-file git repositories (Python, Rust, Go, C/C++, Fortran, TypeScript/JS):

  Phase 1 — Grounded Polyglot Recon (Deterministic):
    Build compact repo map + run baseline `verify_cmd` inside an OS-sandboxed worktree.
  Phase 2 — Surgical Plan & Polyglot File Slicing (libtfgrammar JSON when available):
    Select relevant files across Python/C/C++/Fortran/Rust/Go/TS/JS + search queries.
  Phase 3 — Streaming Parallel Multi-File Worktree Racing + Inline TIR Self-Repair:
    Spawns B diverse engineers concurrently (`minimal_surgical`, `first_principles`,
    `edge_skeptic`, `alt_architecture`), applies & verifies each patch in its OWN
    isolated ephemeral git worktree (OS-sandboxed via macOS Seatbelt / Linux bwrap),
    repairs failing apply/test branches in-place (`max_repairs=1`, budgeted), and
    early-aborts lagging GPU slots the moment >=2 clean worktrees pass all tests!
  Phase 4 — Clean-Context Adversarial Regression Gate (Python repos, optional):
    Fresh-context red-teamer probes the leader's git diff; confirmed spec-breaking tests
    trigger Wave 2.
  Phase 5 — Hybrid Graveyard-Tracked Wave 2 (Continuations + Clean HEAD Resets):
    Races incremental repairs on the best Wave-1 worktree alongside clean HEAD rewrites.
  Phase 6 — Diff Hygiene Gate + Pairwise Diff Tournament + Multi-Turn Evolve Trajectories.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .client import CallSpec, TensorFoldClient
from .code_forge import check_python_hygiene
from .memory import EpisodicMemory
from .repo_index import (
    PatchOp,
    apply_patch_ops,
    build_repo_map,
    git_diff_worktree,
    list_repo_files,
    parse_patch_ops,
    read_numbered_slice,
    rg_search,
)
from .sandbox import (
    ExecResult,
    _build_macos_seatbelt_profile,
    check_syntax,
    extract_python_code,
    register_sandbox_proc,
    sandbox_backend,
    unregister_sandbox_proc,
)
from .skill_loader import SkillPack


_SOURCE_EXTS = frozenset({
    ".py", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp",
    ".f", ".f90", ".f95", ".f03", ".f08",
    ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".sh",
})

RECON_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "files_to_read": {"type": "array", "items": {"type": "string"}},
        "search_queries": {"type": "array", "items": {"type": "string"}},
        "hypotheses": {"type": "array", "items": {"type": "string"}},
        "invariants": {"type": "array", "items": {"type": "string"}},
        "edge_cases": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["files_to_read", "search_queries", "hypotheses", "invariants", "edge_cases"],
    "additionalProperties": False,
}


@dataclass
class WorktreeCandidate:
    name: str
    wave: int
    ops: list[PatchOp] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    patched_contents: dict[str, str] = field(default_factory=dict)
    diff_text: str = ""
    apply_error: str = ""
    verify_ok: bool = False
    verify_output: str = ""
    redteam_ok: bool = True
    redteam_output: str = ""
    elapsed_s: float = 0.0
    clean_warnings: list[str] = field(default_factory=list)
    is_clean: bool = True


@dataclass
class DevForgeResult:
    ok: bool
    winner_name: str
    touched_files: list[str]
    patched_contents: dict[str, str]
    diff_text: str
    wave2_triggered: bool
    redteam_kills: list[str]
    graveyard: list[str]
    wall_s: float
    token_stats: dict[str, int]
    verify_output: str = ""
    lesson_learned: Optional[str] = None
    winner_clean: bool = True
    early_aborted_slots: int = 0
    repairs_used: int = 0
    sandbox_backend_used: str = ""
    repair_trajectories: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


# Public RepoForge v2 alias (100% backward compatible with DevForgeResult)
RepoForgeResult = DevForgeResult


def _emit_event(on_event: Optional[Callable[[dict[str, Any]], None]], payload: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        on_event(payload)
    except Exception:
        pass


def _extract_compiler_warnings(output: str) -> list[str]:
    warns: list[str] = []
    for ln in (output or "").splitlines():
        low = ln.lower()
        if ("warning:" in low or "warning #" in low or "[-w" in low) and "error:" not in low and "pytest" not in low:
            s = ln.strip()
            if s and s not in warns:
                warns.append(s[:200])
    return warns[:10]


def _check_worktree_hygiene(patched_contents: dict[str, str], verify_output: str) -> list[str]:
    issues: list[str] = []
    for rel, code in patched_contents.items():
        if rel.endswith(".py"):
            for w in check_python_hygiene(code):
                issues.append(f"{rel}: {w}")
    issues.extend(_extract_compiler_warnings(verify_output))
    return issues[:12]


def _worktree_rank_key(c: WorktreeCandidate) -> tuple[int, int, int, int, int, float]:
    """Strict non-regressive worktree ranking: tests + redteam > apply > warning-clean > compact diff > fast."""
    return (
        1 if (c.verify_ok and c.redteam_ok) else 0,
        1 if c.verify_ok else 0,
        1 if not c.apply_error else 0,
        1 if c.is_clean else 0,
        -len(c.diff_text) if c.diff_text else -10**9,
        -float(c.elapsed_s or 0.0),
    )


_SECRET_ENV_RE = re.compile(
    r"(?:API_KEY|ACCESS_KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_KEY|AUTH|COOKIE|SESSION_ID)",
    re.IGNORECASE,
)


def _scrub_shell_env(base_env: dict[str, str]) -> dict[str, str]:
    """Strip credentials/secrets from subprocess env while keeping toolchain/runtime paths intact."""
    clean: dict[str, str] = {}
    for k, v in base_env.items():
        if _SECRET_ENV_RE.search(k):
            continue
        clean[k] = v
    return clean


def _run_shell(
    cmd: str,
    cwd: Path,
    timeout_s: float = 30.0,
    *,
    sandbox: bool = True,
    writable_root: Optional[Path] = None,
    strict_sandbox: bool = False,
) -> ExecResult:
    """Execute a verification shell command inside an ephemeral worktree, OS-sandboxed by default."""
    t0 = time.perf_counter()
    backend = sandbox_backend(unsafe_no_sandbox=not sandbox)
    work_root = (writable_root or cwd).resolve()

    env = _scrub_shell_env(dict(os.environ))
    tmp_sub = work_root / ".cortheon_wt_tmp"
    tmp_sub.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp_sub)
    env["TEMP"] = str(tmp_sub)
    env["TMP"] = str(tmp_sub)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("GOMAXPROCS", "1")

    argv: list[str] = ["sh", "-c", cmd]
    sb_profile_path: Optional[Path] = None
    if backend == "macos-seatbelt":
        profile_text = _build_macos_seatbelt_profile(work_root)
        sb_profile_path = tmp_sub / ".wt_seatbelt.sb"
        sb_profile_path.write_text(profile_text, encoding="utf-8")
        argv = ["/usr/bin/sandbox-exec", "-f", str(sb_profile_path), "sh", "-c", cmd]
    elif backend == "linux-bwrap":
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin:
            argv = [
                bwrap_bin,
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--proc", "/proc",
                "--bind", str(work_root), str(work_root),
                "--tmpfs", "/tmp",
                "--unshare-net",
                "--die-with-parent",
                "--chdir", str(cwd.resolve()),
                "sh", "-c", cmd,
            ]
        elif strict_sandbox:
            return ExecResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr="Strict OS sandbox requested but `bwrap` binary is unavailable.",
                elapsed_s=time.perf_counter() - t0,
            )
    elif strict_sandbox and sandbox:
        return ExecResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr=f"Strict OS sandbox required but backend is `{backend}`.",
            elapsed_s=time.perf_counter() - t0,
        )

    def _exec_argv(run_argv: list[str]) -> ExecResult:
        proc: Optional[subprocess.Popen[str]] = None
        try:
            proc = subprocess.Popen(
                run_argv,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            register_sandbox_proc(proc)
            stdout, stderr = proc.communicate(timeout=timeout_s)
            return ExecResult(
                ok=(proc.returncode == 0),
                returncode=int(proc.returncode or 0),
                stdout=(stdout or "")[:12000],
                stderr=(stderr or "")[:12000],
                elapsed_s=time.perf_counter() - t0,
            )
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except OSError:
                    proc.kill()
                out_p, err_p = proc.communicate()
            else:
                out_p, err_p = "", ""
            return ExecResult(
                ok=False,
                returncode=-1,
                stdout=(out_p or "")[:6000],
                stderr=(err_p or "")[:6000],
                elapsed_s=time.perf_counter() - t0,
                timed_out=True,
            )
        finally:
            if proc is not None:
                unregister_sandbox_proc(proc)

    try:
        res = _exec_argv(argv)
        # On restricted Linux containers where bwrap cannot create user/net namespaces, degrade cleanly
        # ONLY when `strict_sandbox=False` (MCP / untrusted callers set `strict_sandbox=True` to fail closed!).
        if (
            not strict_sandbox
            and backend == "linux-bwrap"
            and not res.ok
            and ("bwrap:" in res.stderr or "Creating new namespace failed" in res.stderr)
        ):
            res = _exec_argv(["sh", "-c", cmd])
        return res
    finally:
        if sb_profile_path is not None:
            sb_profile_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_sub, ignore_errors=True)


def _eval_candidate_in_worktree(
    repo_dir: Path,
    cand: WorktreeCandidate,
    verify_cmd: str,
    extra_test_code: Optional[str] = None,
    timeout_s: float = 30.0,
    *,
    sandbox: bool = True,
    strict_sandbox: bool = False,
    enable_clean_gate: bool = True,
) -> None:
    """Apply candidate's PatchOps inside a fresh detached git worktree and run OS-sandboxed verify_cmd."""
    wt = Path(tempfile.mkdtemp(prefix="ff_dev_wt_"))
    try:
        add = subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(wt), "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if add.returncode != 0:
            cand.apply_error = f"git worktree add failed: {add.stderr}"
            cand.is_clean = False
            return

        if not cand.ops:
            cand.apply_error = "No valid <<<EDIT>>> or <<<FILE>>> patch blocks found in reply."
            cand.is_clean = False
            return

        ok_apply, err_msg, touched = apply_patch_ops(wt, cand.ops)
        cand.touched_files = touched
        if not ok_apply:
            cand.apply_error = err_msg
            cand.is_clean = False
            return
        cand.apply_error = ""

        # Snapshot final patched file contents + git diff
        cand.patched_contents = {rel: (wt / rel).read_text(encoding="utf-8") for rel in touched if (wt / rel).is_file()}
        cand.diff_text = git_diff_worktree(wt)

        # Run repository verify command inside the OS sandbox
        res = _run_shell(verify_cmd, wt, timeout_s=timeout_s, sandbox=sandbox, writable_root=wt, strict_sandbox=strict_sandbox)
        cand.verify_ok = res.ok
        cand.elapsed_s = res.elapsed_s
        combined_out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        cand.verify_output = combined_out[-1600:] if len(combined_out) > 1600 else combined_out

        if enable_clean_gate:
            cand.clean_warnings = _check_worktree_hygiene(cand.patched_contents, combined_out)
            cand.is_clean = len(cand.clean_warnings) == 0

        # Optionally run promoted Red-Team regression test inside the SAME sandboxed worktree!
        if cand.verify_ok and extra_test_code and extra_test_code.strip():
            rt_file = wt / "_ff_redteam_test.py"
            rt_file.write_text(extra_test_code, encoding="utf-8")
            rt_cmd = f"{sys.executable} -m pytest -q _ff_redteam_test.py"
            rt_res = _run_shell(rt_cmd, wt, timeout_s=min(20.0, timeout_s), sandbox=sandbox, writable_root=wt, strict_sandbox=strict_sandbox)
            cand.redteam_ok = rt_res.ok
            rt_out = ((rt_res.stdout or "") + "\n" + (rt_res.stderr or "")).strip()
            cand.redteam_output = rt_out[-1200:] if len(rt_out) > 1200 else rt_out
            rt_file.unlink(missing_ok=True)
    finally:
        subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(wt)],
            capture_output=True,
            timeout=20,
        )
        shutil.rmtree(wt, ignore_errors=True)


def _is_python_repo(all_files: list[str], verify_cmd: str) -> bool:
    if "pytest" in verify_cmd or "unittest" in verify_cmd or "python" in verify_cmd:
        return True
    py_cnt = sum(1 for f in all_files if f.endswith(".py"))
    other_cnt = sum(1 for f in all_files if Path(f).suffix.lower() in (_SOURCE_EXTS - {".py"}))
    return py_cnt > 0 and py_cnt >= other_cnt


def _select_repo_files(all_files: list[str], plan_files: list[str]) -> list[str]:
    """Select polyglot source files named by recon, falling back cleanly across Python/C/C++/Rust/Go/Fortran/JS."""
    requested = [f for f in plan_files if f in all_files]
    src_files = [f for f in all_files if Path(f).suffix.lower() in _SOURCE_EXTS]
    if not requested:
        requested = src_files[:8]
    if len(src_files) <= 10:
        for f in src_files:
            if f not in requested:
                requested.append(f)
    return requested[:10]


async def run_dev_forge(
    client: TensorFoldClient,
    skills: SkillPack,
    memory: EpisodicMemory,
    repo_dir: str | Path,
    task: str,
    verify_cmd: str,
    *,
    num_streams: int = 4,
    apply_winner: bool = False,
    timeout_s: float = 30.0,
    sandbox: bool = True,
    strict_sandbox: bool = False,
    max_repairs: int = 1,
    max_wave1_repairs_total: int = 2,
    early_abort_on_consensus: bool = True,
    enable_clean_gate: bool = True,
    enable_redteam: bool = True,
    enable_thinking: bool = True,
    skill_forge: Optional[Any] = None,
    on_event: Optional[Callable[[dict[str, Any]], None]] = None,
) -> DevForgeResult:
    """Run RepoForge v2: streaming parallel OS-sandboxed multi-file worktree racing + TIR self-repair."""
    t0 = time.perf_counter()
    if callable(getattr(client, "reset_stats", None)):
        client.reset_stats()
    if callable(getattr(client, "probe", None)):
        await client.probe()

    repo = Path(repo_dir).resolve()
    repo_map = build_repo_map(repo)
    all_files = list_repo_files(repo)
    py_repo = _is_python_repo(all_files, verify_cmd)
    sb_used = sandbox_backend(unsafe_no_sandbox=not sandbox)

    _emit_event(on_event, {"engine": "repo", "event": "start", "streams": num_streams, "sandbox": sb_used})

    # ------------------------------------------------------------------
    # PHASE 1: Deterministic Recon (Repo Map + Baseline Verify Status in disposable worktree)
    # ------------------------------------------------------------------
    def _run_baseline_disposable() -> ExecResult:
        wt_base = Path(tempfile.mkdtemp(prefix="ff_repo_base_"))
        try:
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_base), "HEAD"],
                cwd=str(repo),
                check=True,
                capture_output=True,
            )
            return _run_shell(verify_cmd, wt_base, timeout_s, sandbox=sandbox, writable_root=wt_base, strict_sandbox=strict_sandbox)
        except Exception as exc:
            if strict_sandbox:
                return ExecResult(
                    ok=False,
                    returncode=-1,
                    stdout="",
                    stderr=f"Strict sandbox baseline worktree failed: {exc}",
                    elapsed_s=0.0,
                )
            return _run_shell(verify_cmd, repo, timeout_s, sandbox=sandbox, writable_root=repo, strict_sandbox=strict_sandbox)
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt_base)], cwd=str(repo), capture_output=True)
            shutil.rmtree(wt_base, ignore_errors=True)

    baseline_res = await asyncio.to_thread(_run_baseline_disposable)
    baseline_summary = (
        f"BASELINE `{verify_cmd}` -> exit={baseline_res.returncode}\n"
        + ((baseline_res.stdout + "\n" + baseline_res.stderr).strip()[-1400:])
    )

    lessons_block = memory.format_prompt_block(task, domain="code", limit=3)
    sf_block = ""
    try:
        from .skill_forge import SkillForge, discover_local_docs, extract_ast_callgraph

        if skill_forge is not None and getattr(skill_forge, "enabled", False):
            _, sf_block, _ = await skill_forge.prepare_context(task, domain="repo", repo_dir=repo)
        else:
            # Deterministic 0-LLM AST symbol/call-graph + local llms.txt/AGENTS.md/README discovery
            ast_map = extract_ast_callgraph(repo)
            local_docs = discover_local_docs(repo)
            extra_parts: list[str] = []
            if ast_map.get("files"):
                ast_lines = ["LIVE REPO AST SYMBOL & CALL GRAPH:"]
                for fe in ast_map["files"][:12]:
                    syms = "; ".join((fe.get("symbols") or [])[:10])
                    imps = f" [imports: {', '.join((fe.get('imports') or [])[:6])}]" if fe.get("imports") else ""
                    ast_lines.append(f"  - {fe['path']}{imps}: {syms}")
                extra_parts.append("\n".join(ast_lines))
            if local_docs:
                doc_lines = ["LOCAL PROJECT DOCS / llms.txt:"]
                for ld in local_docs[:2]:
                    doc_lines.append(f"  [{ld['path']}]\n{ld['excerpt'][:400]}")
                extra_parts.append("\n".join(doc_lines))
            sf_block = "\n\n".join(extra_parts)
    except Exception:
        sf_block = ""

    shared_sys = (
        "You are a principal software engineer inside RepoForge, an automated OS-sandboxed multi-file worktree runtime.\n"
        "You NEVER guess file contents—you read exact code slices, identify cross-file invariants, emit exact multi-file "
        "<<<EDIT: path>>> / <<<FILE: path>>> patches, and satisfy tests with clean, warning-free diffs."
    )
    if lessons_block:
        shared_sys += "\n\n" + lessons_block
    if sf_block:
        shared_sys += "\n\n" + sf_block

    # ------------------------------------------------------------------
    # PHASE 2: Structured Recon & Polyglot Context Slicing
    # ------------------------------------------------------------------
    recon_prompt = (
        f"TASK:\n{task.strip()}\n\n"
        f"{repo_map}\n\n"
        f"{baseline_summary}\n\n"
        "Identify EVERY relevant file to read (up to 8 files), useful search queries, root-cause hypotheses, "
        "cross-file invariants, and edge cases. Return strict JSON."
    )
    recon_res = await client.complete(
        CallSpec(
            messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": recon_prompt}],
            tag="dev_recon",
            max_tokens=1100,
            temperature=0.1,
            enable_thinking=enable_thinking,
            thinking_budget=450,
            json_schema=RECON_PLAN_SCHEMA,
            schema_name="recon_plan",
            grammar_budget=True,
        )
    )
    plan = recon_res.json_payload() if hasattr(recon_res, "json_payload") else {}
    plan = plan or {}

    requested_files = _select_repo_files(all_files, list(plan.get("files_to_read", [])))
    slices = [read_numbered_slice(repo, f, max_lines=220) for f in requested_files]
    search_blocks: list[str] = []
    for q in plan.get("search_queries", [])[:3]:
        if isinstance(q, str) and len(q.strip()) >= 2:
            search_blocks.append(f"SEARCH `{q}`:\n{rg_search(repo, q, max_hits=12)}")

    patch_format_instructions = (
        "PATCH FORMAT (follow EXACTLY):\n"
        "PREFER <<<FILE: relative/path>>> complete-file blocks for files under 150 lines (zero search-mismatch risk):\n"
        "<<<FILE: relative/path>>>\n"
        "<complete file contents>\n"
        "<<<END_FILE>>>\n\n"
        "Or use compact <<<EDIT: relative/path>>> SEARCH/REPLACE blocks for surgical edits in large files:\n"
        "<<<EDIT: relative/path>>>\n"
        "<<<SEARCH>>>\n"
        "<exact existing lines from the file>\n"
        "<<<REPLACE>>>\n"
        "<replacement lines>\n"
        "<<<END_EDIT>>>\n"
        "You MUST patch EVERY affected file in one reply (double-check callers, imports, types, and models!). "
        "Emit ONLY patch blocks (no prose outside blocks)."
    )

    shared_dev_context = (
        f"TASK:\n{task.strip()}\n\n"
        f"{baseline_summary}\n\n"
        f"ENGINEERING PLAN:\n```json\n{json.dumps(plan, indent=2)[:1600]}\n```\n\n"
        + "\n\n".join(slices)
        + ("\n\n" + "\n\n".join(search_blocks) if search_blocks else "")
        + "\n\n"
        + patch_format_instructions
        + "\n"
    )

    if callable(getattr(client, "warm_prefix", None)):
        await client.warm_prefix(
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": shared_dev_context}],
            enable_thinking=enable_thinking,
        )

    # ------------------------------------------------------------------
    # PHASE 3: Streaming Parallel Multi-File Worktree Racing + Inline TIR Repair
    # ------------------------------------------------------------------
    w1_roles = [
        ("minimal_surgical", "Make the smallest surgical cross-file fix addressing every requirement and invariant.", 0.20, 101, 1000),
        ("first_principles", "Reason from cross-file invariants and dataflow first; ensure every module stays consistent.", 0.50, 202, 1300),
        ("edge_skeptic", "Assume naive fixes miss subtle edge cases (atomicity, validation, ties, immutability, empty states). Guard EVERY one.", 0.40, 303, 1200),
        ("alt_architecture", "Consider an alternative cleaner design or factoring across modules that eliminates the entire bug class.", 0.65, 404, 1200),
    ][: max(1, num_streams)]

    w1_specs = [
        CallSpec(
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": shared_dev_context + f"\nROLE ({name}): {role_note}"},
            ],
            tag=f"dev_w1_{name}",
            max_tokens=min(tb + 3200, 4200),
            temperature=temp,
            seed=seed,
            enable_thinking=enable_thinking,
            thinking_budget=tb,
            loop_guard=True,
        )
        for name, role_note, temp, seed, tb in w1_roles
    ]

    w1_state = {"green_clean": 0, "green_any": 0, "repairs": 0}
    early_aborted_slots = 0
    repair_trajectories: list[dict[str, Any]] = []
    graveyard: list[str] = []

    async def _run_w1_worktree_slot(
        idx: int,
        role_tuple: tuple[str, str, float, int, int],
        spec: CallSpec,
    ) -> tuple[int, WorktreeCandidate, list[dict[str, Any]]]:
        name = role_tuple[0]
        local_trajs: list[dict[str, Any]] = []
        try:
            res = await client.complete(spec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return idx, WorktreeCandidate(name=name, wave=1, apply_error=f"LLM_ERROR: {exc}", is_clean=False), local_trajs

        ops = parse_patch_ops(res.content if res.ok else "")
        cand = WorktreeCandidate(name=name, wave=1, ops=ops)
        await asyncio.to_thread(
            _eval_candidate_in_worktree,
            repo,
            cand,
            verify_cmd,
            None,
            timeout_s,
            sandbox=sandbox,
            strict_sandbox=strict_sandbox,
            enable_clean_gate=enable_clean_gate,
        )
        if cand.verify_ok:
            w1_state["green_any"] += 1
            if cand.is_clean:
                w1_state["green_clean"] += 1

        # Inline Wave-1 Executable TIR Self-Repair (fixes apply errors, failing tests, or dirty warnings!)
        needs_fix = (not cand.verify_ok) or (enable_clean_gate and not cand.is_clean)
        can_repair = (
            max_repairs > 0
            and needs_fix
            and w1_state["green_clean"] < 2
            and (max_wave1_repairs_total <= 0 or w1_state["repairs"] < max_wave1_repairs_total)
        )
        if can_repair:
            w1_state["repairs"] += 1
            if cand.apply_error:
                fb = f"PATCH APPLY ERROR:\n{cand.apply_error[:800]}"
                stage = "compiler_tir_repair"
            elif not cand.verify_ok:
                fb = f"VERIFY COMMAND `{verify_cmd}` FAILED:\n{cand.verify_output[-1200:]}"
                stage = "compiler_tir_repair"
            else:
                fb = "STATIC / COMPILER WARNINGS IN PATCHED FILES:\n" + "\n".join(cand.clean_warnings[:8])
                stage = "compiler_clean_repair"
            fix_prompt = (
                f"{shared_dev_context}\n"
                f"YOUR PREVIOUS ATTEMPT (`{name}`) FAILED WITH:\n```\n{fb}\n```\n"
                + (f"\nPREVIOUS DIFF:\n```diff\n{cand.diff_text[:3000]}\n```\n" if cand.diff_text else "")
                + "\nTASK: Emit a COMPLETE replacement set of <<<EDIT: path>>> / <<<FILE: path>>> blocks from clean HEAD "
                "that fixes every apply error, test failure, and warning cleanly. Emit ONLY patch blocks."
            )
            try:
                fix_res = await client.complete(
                    CallSpec(
                        messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": fix_prompt}],
                        tag=f"{spec.tag}_fix1",
                        max_tokens=3800,
                        temperature=0.15,
                        seed=int(spec.seed or 0) + 1000,
                        enable_thinking=enable_thinking,
                        thinking_budget=700,
                        loop_guard=True,
                    )
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                fix_res = None
            if fix_res is not None and fix_res.ok:
                rep_ops = parse_patch_ops(fix_res.content)
                rep = WorktreeCandidate(name=name, wave=1, ops=rep_ops)
                await asyncio.to_thread(
                    _eval_candidate_in_worktree,
                    repo,
                    rep,
                    verify_cmd,
                    None,
                    timeout_s,
                    sandbox=sandbox,
                    enable_clean_gate=enable_clean_gate,
                )
                if _worktree_rank_key(rep) > _worktree_rank_key(cand):
                    if rep.verify_ok:
                        if not cand.verify_ok:
                            w1_state["green_any"] += 1
                        if rep.is_clean and not (cand.verify_ok and cand.is_clean):
                            w1_state["green_clean"] += 1
                        local_trajs.append({
                            "stage": stage,
                            "language": "python" if py_repo else "repo",
                            "problem": f"REPO TASK: {task.strip()[:3000]}\nVERIFY: {verify_cmd}",
                            "initial_code": cand.diff_text or (res.content[:3000] if res.ok else ""),
                            "feedback": fb[:1800],
                            "repaired_code": rep.diff_text or fix_res.content[:4000],
                            "initial_passed": cand.verify_ok,
                            "repaired_passed": rep.verify_ok,
                            "initial_clean": cand.is_clean,
                            "repaired_clean": rep.is_clean,
                        })
                    cand = rep
        return idx, cand, local_trajs

    can_stream = callable(getattr(client, "complete", None))
    w1_cands: list[WorktreeCandidate] = []
    if can_stream and len(w1_specs) >= 2:
        tasks = [asyncio.create_task(_run_w1_worktree_slot(i, r, s)) for i, (r, s) in enumerate(zip(w1_roles, w1_specs))]
        task_to_name = {t: r[0] for t, r in zip(tasks, w1_roles)}
        ordered: list[Optional[WorktreeCandidate]] = [None] * len(w1_roles)
        pending: set[asyncio.Task[Any]] = set(tasks)
        try:
            while pending:
                done_set, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for dt in done_set:
                    idx, cand, trajs = dt.result()
                    ordered[idx] = cand
                    repair_trajectories.extend(trajs)
                    _emit_event(
                        on_event,
                        {
                            "engine": "repo",
                            "event": "slot_done",
                            "wave": 1,
                            "slot": cand.name,
                            "verify_ok": cand.verify_ok,
                            "clean": cand.is_clean,
                            "touched": len(cand.touched_files),
                            "elapsed_s": round(cand.elapsed_s, 2),
                        },
                    )
                if early_abort_on_consensus and w1_state["green_clean"] >= 2 and pending:
                    cancelled = [task_to_name[lag] for lag in pending]
                    for lag in pending:
                        lag.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    early_aborted_slots = len(pending)
                    _emit_event(
                        on_event,
                        {
                            "engine": "repo",
                            "event": "early_abort",
                            "wave": 1,
                            "early_aborted_slots": early_aborted_slots,
                            "cancelled_slots": cancelled,
                        },
                    )
                    break
        except BaseException:
            for lag in pending:
                lag.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise
        w1_cands = [c for c in ordered if c is not None]
    else:
        w1_res = await client.batch(w1_specs)
        for (name, _, _, _, _), res in zip(w1_roles, w1_res):
            ops = parse_patch_ops(res.content if res.ok else "")
            cand = WorktreeCandidate(name=name, wave=1, ops=ops)
            await asyncio.to_thread(
                _eval_candidate_in_worktree,
                repo,
                cand,
                verify_cmd,
                None,
                timeout_s,
                sandbox=sandbox,
                enable_clean_gate=enable_clean_gate,
            )
            w1_cands.append(cand)

    for cand in w1_cands:
        if cand.apply_error:
            graveyard.append(f"[{cand.name}] PATCH APPLY ERROR: {cand.apply_error[:240]}")
        elif not cand.verify_ok:
            graveyard.append(f"[{cand.name}] VERIFY FAILED:\n{cand.verify_output[-350:]}")

    passing_w1 = [c for c in w1_cands if c.verify_ok]
    redteam_kills: list[str] = []
    promoted_rt_test = ""

    # ------------------------------------------------------------------
    # PHASE 4: Clean-Context Diff Red-Teamer (Python repos only; skipped on early-abort consensus!)
    # ------------------------------------------------------------------
    if enable_redteam and py_repo and passing_w1 and not early_aborted_slots:
        leader = max(passing_w1, key=_worktree_rank_key)
        rt_prompt = (
            f"TASK SPECIFICATION:\n{task.strip()}\n\n"
            f"REPO MAP:\n{repo_map}\n\n"
            f"CANDIDATE GIT DIFF (`{leader.name}` — passed existing tests):\n```diff\n{leader.diff_text[:4500]}\n```\n\n"
            "You are an adversarial code reviewer in a FRESH context.\n"
            "Try to BREAK this patch on subtle requirements or edge cases NOT covered by the existing test suite!\n"
            "Write 3 to 5 surgical pytest functions (`def test_rt_...():`) importing directly from the repo modules "
            "that assert 100%-spec-required edge cases (do NOT invent speculative requirements not in the task!).\n"
            "Output ONLY one fenced ```python``` block."
        )
        rt_res = await client.complete(
            CallSpec(
                messages=[{"role": "system", "content": "You are a ruthless adversarial software auditor."}, {"role": "user", "content": rt_prompt}],
                tag="dev_redteam",
                max_tokens=2000,
                temperature=0.3,
                seed=808,
                enable_thinking=enable_thinking,
                thinking_budget=800,
                loop_guard=True,
            )
        )
        rt_code = extract_python_code(rt_res.content, salvage_truncated_tests=True) if rt_res.ok else ""
        if rt_code and check_syntax(rt_code) is None:
            await asyncio.gather(
                *(
                    asyncio.to_thread(
                        _eval_candidate_in_worktree,
                        repo,
                        c,
                        verify_cmd,
                        rt_code,
                        timeout_s,
                        sandbox=sandbox,
                        enable_clean_gate=enable_clean_gate,
                    )
                    for c in passing_w1
                )
            )
            if not leader.redteam_ok and callable(getattr(client, "decide_choice", None)):
                arb_prompt = (
                    f"TASK SPECIFICATION:\n{task.strip()}\n\n"
                    f"ADVERSARIAL TEST:\n```python\n{rt_code[:2200]}\n```\n\n"
                    f"FAILURE ON PATCH:\n{leader.redteam_output[:800]}\n\n"
                    "Does this failing test strictly enforce a requirement explicitly stated or implied by the TASK SPECIFICATION "
                    "(not a hallucinated API or bogus expectation)? Reply VALID or INVALID."
                )
                verdict, _ = await client.decide_choice(arb_prompt, ["VALID", "INVALID"], tag="dev_rt_arbiter")
                if verdict == "VALID":
                    promoted_rt_test = rt_code
                    redteam_kills.append(f"{leader.name}: {leader.redteam_output[:260]}")
                    graveyard.append(f"[{leader.name}] KILLED BY RED-TEAM:\n{leader.redteam_output[-350:]}")
                else:
                    for c in passing_w1:
                        c.redteam_ok = True

    green_w1 = [c for c in passing_w1 if c.redteam_ok]

    # ------------------------------------------------------------------
    # PHASE 5: Hybrid Wave 2 (Continuations on Best W1 + Clean HEAD Resets)
    # ------------------------------------------------------------------
    wave2_triggered = not bool(green_w1)
    w2_cands: list[WorktreeCandidate] = []

    if wave2_triggered:
        _emit_event(on_event, {"engine": "repo", "event": "wave2_start", "reason": "no_green_w1"})
        applied_w1 = [c for c in w1_cands if not c.apply_error and c.patched_contents]
        best_base: Optional[WorktreeCandidate] = None
        if passing_w1:
            best_base = passing_w1[0]
        elif applied_w1:
            best_base = max(applied_w1, key=lambda c: len(c.touched_files))

        w2_reset_context = (
            f"TASK:\n{task.strip()}\n\n"
            f"GRAVEYARD OF WAVE-1 FAILURES (HEAD RESET — DO NOT REPEAT THESE MISTAKES):\n"
            + "\n---\n".join(graveyard[:4])
            + (
                f"\n\nADVERSARIAL REGRESSION TEST YOUR PATCH MUST ALSO PASS:\n```python\n{promoted_rt_test[:2200]}\n```"
                if promoted_rt_test
                else ""
            )
            + "\n\nCURRENT SOURCE FILES (CLEAN HEAD):\n"
            + "\n\n".join(slices)
            + "\n\n"
            + patch_format_instructions
            + "\n"
        )

        w2_cont_context = w2_reset_context
        if best_base is not None:
            base_err = best_base.redteam_output if (best_base.verify_ok and not best_base.redteam_ok) else best_base.verify_output
            post_slices: list[str] = []
            for rel in requested_files[:10]:
                if rel in best_base.patched_contents:
                    raw_lines = best_base.patched_contents[rel].splitlines()
                    numbered = "\n".join(f"{i:4d} | {ln}" for i, ln in enumerate(raw_lines, 1))
                    post_slices.append(f"=== FILE (PATCHED BY W1): {rel} ===\n{numbered}")
                else:
                    post_slices.append(read_numbered_slice(repo, rel, max_lines=220))
            w2_cont_context = (
                f"TASK:\n{task.strip()}\n\n"
                f"YOUR WAVE-1 PATCH (`{best_base.name}`) IS ALREADY APPLIED. IT FAILED ONLY ON:\n"
                f"```\n{base_err[-1200:]}\n```\n"
                + (
                    f"\nADVERSARIAL REGRESSION TEST IT MUST PASS:\n```python\n{promoted_rt_test[:2000]}\n```\n"
                    if promoted_rt_test
                    else ""
                )
                + "\nCURRENT WORKTREE FILES (WITH WAVE-1 ALREADY APPLIED):\n"
                + "\n\n".join(post_slices)
                + "\n\nEmit ONLY the incremental <<<EDIT: path>>> or <<<FILE: path>>> blocks needed to fix the remaining failure "
                "(do NOT repeat already-correct unchanged files!).\n"
                + patch_format_instructions
                + "\n"
            )

        w2_specs_meta: list[tuple[str, str, Optional[WorktreeCandidate], float, int, int]] = [
            ("w2_continue_surgical", w2_cont_context + "\nROLE: Fix the exact remaining error surgically on top of the applied Wave-1 worktree.", best_base, 0.20, 1101, 1100),
            ("w2_continue_skeptic", w2_cont_context + "\nROLE: Fix the remaining error AND audit every cross-file caller/edge case on top of Wave-1.", best_base, 0.45, 1202, 1200),
            ("w2_reset_rewrite", w2_reset_context + "\nROLE: Start fresh from HEAD and write a clean cross-file fix avoiding all graveyard errors.", None, 0.35, 1303, 1300),
            ("w2_reset_alt", w2_reset_context + "\nROLE: Start fresh from HEAD with a distinct clean design across all affected files.", None, 0.60, 1404, 1300),
        ][: max(1, num_streams)]

        w2_specs = [
            CallSpec(
                messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": ctx}],
                tag=f"dev_{name}",
                max_tokens=min(tb + 3200, 4200),
                temperature=temp,
                seed=seed,
                enable_thinking=enable_thinking,
                thinking_budget=tb,
                loop_guard=True,
            )
            for name, ctx, _, temp, seed, tb in w2_specs_meta
        ]
        if callable(getattr(client, "batch", None)):
            w2_res = await client.batch(w2_specs)
        else:
            w2_res = list(await asyncio.gather(*(client.complete(s) for s in w2_specs)))

        w2_cands_pre: list[tuple[WorktreeCandidate, Optional[WorktreeCandidate]]] = []
        for (name, _, base_cand, _, _, _), res in zip(w2_specs_meta, w2_res):
            delta_ops = parse_patch_ops(res.content if res.ok else "")
            combined_ops = (list(base_cand.ops) + delta_ops) if (base_cand is not None and delta_ops) else delta_ops
            w2_cands_pre.append((WorktreeCandidate(name=name, wave=2, ops=combined_ops), base_cand))

        await asyncio.gather(
            *(
                asyncio.to_thread(
                    _eval_candidate_in_worktree,
                    repo,
                    cand,
                    verify_cmd,
                    promoted_rt_test or None,
                    timeout_s,
                    sandbox=sandbox,
                    enable_clean_gate=enable_clean_gate,
                )
                for cand, _ in w2_cands_pre
            )
        )
        for cand, base_cand in w2_cands_pre:
            w2_cands.append(cand)
        # Fast Wave-2 TIR repair if all Wave-2 candidates failed by a minor compile/test error
        if max_repairs > 0 and not any(c.verify_ok and c.redteam_ok for c in w2_cands):
            w2_applied = [c for c in w2_cands if not c.apply_error and c.patched_contents]
            if w2_applied:
                best_w2 = max(w2_applied, key=lambda c: len(c.touched_files))
                w1_state["repairs"] += 1
                w2_err = best_w2.redteam_output if (best_w2.verify_ok and not best_w2.redteam_ok) else best_w2.verify_output
                w2_post_slices: list[str] = []
                for rel in requested_files[:10]:
                    if rel in best_w2.patched_contents:
                        raw_l = best_w2.patched_contents[rel].splitlines()
                        w2_post_slices.append(
                            f"=== FILE (CURRENT WORKTREE): {rel} ===\n"
                            + "\n".join(f"{i:4d} | {ln}" for i, ln in enumerate(raw_l, 1))
                        )
                    else:
                        w2_post_slices.append(read_numbered_slice(repo, rel, max_lines=220))
                w2_fix_prompt = (
                    f"TASK:\n{task.strip()}\n\n"
                    f"YOUR PATCH (`{best_w2.name}`) FAILED `{verify_cmd}` WITH:\n```\n{w2_err[-1200:]}\n```\n\n"
                    "CURRENT WORKTREE FILES:\n" + "\n\n".join(w2_post_slices) + "\n\n"
                    "Fix ONLY the failing file(s) using <<<FILE: relative/path>>> complete-file blocks so "
                    f"`{verify_cmd}` passes with ZERO errors and ZERO warnings. Emit ONLY patch blocks."
                )
                try:
                    w2_fix_res = await client.complete(
                        CallSpec(
                            messages=[{"role": "system", "content": shared_sys}, {"role": "user", "content": w2_fix_prompt}],
                            tag="dev_w2_tir_fix",
                            max_tokens=3800,
                            temperature=0.15,
                            seed=2501,
                            enable_thinking=enable_thinking,
                            thinking_budget=600,
                            loop_guard=True,
                        )
                    )
                except Exception:
                    w2_fix_res = None
                if w2_fix_res is not None and w2_fix_res.ok:
                    fix_ops = parse_patch_ops(w2_fix_res.content)
                    if fix_ops:
                        fix_cand = WorktreeCandidate(name=f"{best_w2.name}_fix1", wave=2, ops=list(best_w2.ops) + fix_ops)
                        await asyncio.to_thread(
                            _eval_candidate_in_worktree,
                            repo,
                            fix_cand,
                            verify_cmd,
                            promoted_rt_test or None,
                            timeout_s,
                            sandbox=sandbox,
                            enable_clean_gate=enable_clean_gate,
                        )
                        w2_cands.append(fix_cand)
                        if fix_cand.verify_ok and fix_cand.redteam_ok:
                            repair_trajectories.append({
                                "stage": "compiler_tir_repair",
                                "language": "python" if py_repo else "polyglot",
                                "problem": task.strip()[:4000],
                                "initial_code": best_w2.diff_text[:4000],
                                "feedback": w2_err[-1800:],
                                "repaired_code": fix_cand.diff_text[:4000],
                                "initial_passed": False,
                                "repaired_passed": True,
                                "initial_clean": best_w2.is_clean,
                                "repaired_clean": fix_cand.is_clean,
                            })
            if cand.verify_ok and cand.redteam_ok and base_cand is not None and base_cand.diff_text:
                repair_trajectories.append({
                    "stage": "disagreement_rescue",
                    "language": "python" if py_repo else "repo",
                    "problem": f"REPO TASK: {task.strip()[:3000]}\nVERIFY: {verify_cmd}",
                    "initial_code": base_cand.diff_text,
                    "feedback": (base_cand.redteam_output if (base_cand.verify_ok and not base_cand.redteam_ok) else base_cand.verify_output)[:1800],
                    "repaired_code": cand.diff_text,
                    "initial_passed": False,
                    "repaired_passed": True,
                    "initial_clean": base_cand.is_clean,
                    "repaired_clean": cand.is_clean,
                })
            elif cand.apply_error:
                graveyard.append(f"[{cand.name}] PATCH APPLY ERROR: {cand.apply_error[:200]}")
            elif not cand.verify_ok:
                graveyard.append(f"[{cand.name}] VERIFY FAILED:\n{cand.verify_output[-300:]}")
            elif not cand.redteam_ok:
                graveyard.append(f"[{cand.name}] RED-TEAM FAILED:\n{cand.redteam_output[-300:]}")

    # ------------------------------------------------------------------
    # PHASE 6: Clean-First Ranking + Order-Swapped Pairwise Diff Tournament
    # ------------------------------------------------------------------
    all_cands = w1_cands + w2_cands
    full_green = [c for c in all_cands if c.verify_ok and c.redteam_ok]

    winner: Optional[WorktreeCandidate] = None
    if full_green:
        uniq: list[WorktreeCandidate] = []
        seen_diffs: set[str] = set()
        for c in sorted(full_green, key=_worktree_rank_key, reverse=True):
            if c.diff_text not in seen_diffs:
                seen_diffs.add(c.diff_text)
                uniq.append(c)
        winner = uniq[0]
        # Never let a dirty challenger hijack a clean winner!
        same_clean_challengers = [c for c in uniq[1:3] if c.is_clean == winner.is_clean]
        if callable(getattr(client, "pairwise_vote", None)):
            for challenger in same_clean_challengers:
                p_ab = (
                    f"TASK:\n{task.strip()}\n\n"
                    f"PATCH A (`{winner.name}`):\n```diff\n{winner.diff_text[:5000]}\n```\n\n"
                    f"PATCH B (`{challenger.name}`):\n```diff\n{challenger.diff_text[:5000]}\n```\n\n"
                    "Both passed all tests. Which patch is cleaner, more complete on hidden edge cases, and strictly faithful to the task? Reply A or B."
                )
                p_ba = (
                    f"TASK:\n{task.strip()}\n\n"
                    f"PATCH A (`{challenger.name}`):\n```diff\n{challenger.diff_text[:5000]}\n```\n\n"
                    f"PATCH B (`{winner.name}`):\n```diff\n{winner.diff_text[:5000]}\n```\n\n"
                    "Both passed all tests. Which patch is cleaner, more complete on hidden edge cases, and strictly faithful to the task? Reply A or B."
                )
                if await client.pairwise_vote(p_ab, p_ba, tag_prefix="dev_judge") == "B":
                    winner = challenger

    if winner and apply_winner:
        repo_resolved = repo.resolve()
        for rel, content in winner.patched_contents.items():
            dest = (repo_resolved / rel).resolve()
            if not dest.is_relative_to(repo_resolved):
                raise ValueError(f"Refusing path outside repo: {rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

    wall_s = time.perf_counter() - t0
    ok_final = bool(winner and winner.verify_ok and winner.redteam_ok)
    _emit_event(
        on_event,
        {
            "engine": "repo",
            "event": "done",
            "ok": ok_final,
            "winner_name": winner.name if winner else "none",
            "clean": bool(winner.is_clean) if winner else False,
            "early_aborted_slots": early_aborted_slots,
            "wall_s": round(wall_s, 3),
        },
    )

    return DevForgeResult(
        ok=ok_final,
        winner_name=winner.name if winner else "none",
        touched_files=winner.touched_files if winner else [],
        patched_contents=winner.patched_contents if winner else {},
        diff_text=winner.diff_text if winner else "",
        wave2_triggered=wave2_triggered,
        redteam_kills=redteam_kills,
        graveyard=graveyard,
        wall_s=wall_s,
        token_stats=client.stats_dict() if callable(getattr(client, "stats_dict", None)) else {},
        verify_output=winner.verify_output if winner else (graveyard[-1] if graveyard else ""),
        winner_clean=bool(winner.is_clean) if winner else False,
        early_aborted_slots=early_aborted_slots,
        repairs_used=w1_state["repairs"],
        sandbox_backend_used=sb_used,
        repair_trajectories=repair_trajectories,
    )


# Alias for RepoForge v2 callers
run_repo_forge = run_dev_forge
