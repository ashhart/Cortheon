"""SkillForge — Unified Card-Free JIT Environment Discovery, ACE Self-Curating Playbook & GEPA Pareto Gate.

Unifies three cutting-edge paradigms into Cortheon's zero-cloud, OS-sandboxed local runtime so models
bypass hand-authored static prompt cards (`_skill/cards/*.md`) and acquire, verify, and curate their
own operational knowledge autonomously:

  1. **Just-In-Time Active Environment Discovery (`discover_environment`, `run_active_repl_probe`):**
     - Deterministic sub-second OS-sandboxed Python introspection (`inspect.signature`, `dir()`,
       `__doc__`, installed package versions) for libraries/modules referenced in the prompt or repo.
     - Polyglot toolchain detection (`clang++`, `g++`, `gfortran`, `rustc`, `go`, `lean`, `pytest`).
     - AST symbol & cross-file call-graph extraction (`extract_ast_callgraph`) for Python & C/C++ repos.
     - Read-only local documentation discovery (`llms.txt`, `AGENTS.md`, `CLAUDE.md`, `SKILL.md`, `README.md`).
     - Optional model-directed **Active REPL Probe** where the model writes its own short read-only
       introspection snippet, runs it inside Cortheon's OS sandbox, and reads live ground truth before coding.

  2. **ACE Self-Curating Playbook (`PlaybookStore`, `reflect_trace_delta`):**
     - Atomic JSON playbook (`~/.cortheon/playbook.json` + optional repo-local `.cortheon/playbook.json`).
     - Generator -> Reflector -> Curator loop reading RAW compiler/sandbox/test failure traces and
       emitting incremental `ADD` / `REFINE` / `PRUNE` deltas (never rewriting from scratch -> zero
       context collapse).
     - Strict deterministic hygiene guard blocking generic platitudes, memorized task constants,
       oversized bullets, duplicates, and PII.
     - Token-budgeted Pareto-weighted retrieval (`top_k <= 4`, `<= 360` tokens -> zero context rot)
       plus live helpful/harmful attribution with automatic eviction of harmful rules.

  3. **GEPA / `gskill` Pareto Replay Gate (`pareto_gate_bullet`, `run_gepa_evolve_cycle`, `synthesize_repo_skill`):**
     - Rolling `ReplayBank` storing real mechanical failure traces (code + failing check + verified repair).
     - Mechanically replays candidate playbook mutations inside Cortheon's OS sandbox against past
       failures: promotes to `active` ONLY on strict Pareto improvement (`wins >= 1`, `regressions == 0`),
       and rejects/prunes any regressive or placebo rule immediately.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, Sequence

from .client import CallSpec, TensorFoldClient
from .sandbox import extract_python_code, run_python

DEFAULT_PLAYBOOK_PATH = Path.home() / ".cortheon" / "playbook.json"
DEFAULT_REPLAY_BANK_PATH = Path.home() / ".cortheon" / "replay_bank.jsonl"

BulletStatus = Literal["probation", "active", "pruned"]

# Deterministic platitude / filler blocker (prevents useless vague rules polluting context)
_PLATITUDE_RE = re.compile(
    r"^\s*(?:always\s+)?(?:"
    r"be\s+careful|double[\s-]check(?:\s+your\s+(?:answer|work|solution|code))?|"
    r"check\s+(?:all\s+)?edge\s+cases|"
    r"read\s+the\s+problem\s+carefully|think\s+step\s+by\s+step|"
    r"verify\s+your\s+(?:answer|solution|code)|test\s+your\s+code|"
    r"make\s+sure\s+(?:your\s+)?(?:code|answer)\s+is\s+correct|"
    r"handle\s+edge\s+cases|avoid\s+(?:bugs|mistakes|errors)"
    r")[.!?\s]*$",
    re.IGNORECASE,
)

# Problem-specific constant leakage guard (e.g. "return 835", "the answer is 42")
_CONSTANT_LEAK_RE = re.compile(
    r"\b(?:the\s+(?:final\s+)?answer\s+is\s+-?\d+|always\s+return\s+-?\d+(?:/\d+)?|"
    r"for\s+this\s+(?:specific\s+)?problem\s+output\s+-?\d+)\b",
    re.IGNORECASE,
)

_PII_RE = re.compile(
    r"(?:192\.168\.|10\.80\.|/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|"
    r"/private/var/folders|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})"
)

_STOP_TOKENS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "return", "write",
    "function", "python", "given", "find", "what", "how", "should", "must",
    "each", "when", "where", "which", "have", "into", "your", "there", "their",
    "always", "never", "using", "avoid", "check", "ensure", "make", "sure",
    "code", "script", "output", "value", "result", "error", "problem",
})

_COMMON_STDLIB_SKIP = frozenset({
    "os", "sys", "re", "json", "math", "time", "typing", "pathlib", "collections",
    "itertools", "functools", "fractions", "decimal", "heapq", "bisect", "random",
    "dataclasses", "enum", "abc", "copy", "io", "csv", "unittest", "logging",
    "subprocess", "tempfile", "shutil", "hashlib", "datetime", "statistics",
})

_DOC_FILENAMES = ("llms.txt", "AGENTS.md", "CLAUDE.md", "SKILL.md", "README.md")

ACE_DELTA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["ADD", "REFINE", "PRUNE", "NOOP"]},
        "target_bullet_id": {"type": "string"},
        "rule": {"type": "string"},
        "anti_pattern": {"type": "string"},
        "trigger_tags": {"type": "array", "items": {"type": "string"}},
        "helper_code": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["action", "rule", "anti_pattern", "trigger_tags", "reason"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class DiscoveryReport:
    """Verified live ground-truth discovered inside Cortheon's OS sandbox (zero static cards)."""

    python_version: str = ""
    packages: dict[str, str] = field(default_factory=dict)
    compilers: dict[str, str] = field(default_factory=dict)
    symbol_probes: list[dict[str, Any]] = field(default_factory=list)
    ast_map: dict[str, Any] = field(default_factory=dict)
    local_docs: list[dict[str, str]] = field(default_factory=list)
    repl_probe_code: str = ""
    repl_probe_output: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_prompt_block(self, max_chars: int = 2400) -> str:
        """Render verified live discovery facts into a tight, zero-fluff context block."""
        parts: list[str] = []
        if self.python_version or self.packages:
            pkg_str = ", ".join(f"{k}={v}" for k, v in sorted(self.packages.items())[:14])
            header = f"Runtime: Python {self.python_version}" if self.python_version else "Runtime:"
            if pkg_str:
                header += f" | Packages: {pkg_str}"
            parts.append(header)
        if self.compilers:
            comp_str = ", ".join(f"{k}({v})" if v else k for k, v in sorted(self.compilers.items()))
            parts.append(f"Toolchains: {comp_str}")
        if self.symbol_probes:
            probe_lines = ["LIVE INTROSPECTED API SIGNATURES (sandbox-verified):"]
            for sp in self.symbol_probes[:6]:
                mod = sp.get("module", "")
                if sp.get("error"):
                    probe_lines.append(f"  - {mod}: unavailable ({sp['error'][:120]})")
                    continue
                sigs = sp.get("signatures") or []
                doc = (sp.get("doc") or "").strip()
                line = f"  - `{mod}`"
                if doc:
                    line += f" — {doc[:140]}"
                probe_lines.append(line)
                for s in sigs[:14]:
                    probe_lines.append(f"      * {s}")
            parts.append("\n".join(probe_lines))
        if self.ast_map and self.ast_map.get("files"):
            ast_lines = ["LIVE REPO AST SYMBOL & CALL GRAPH:"]
            for f_entry in self.ast_map["files"][:12]:
                rel = f_entry["path"]
                syms = f_entry.get("symbols") or []
                imps = f_entry.get("imports") or []
                sym_s = "; ".join(syms[:10])
                imp_s = f" [imports: {', '.join(imps[:6])}]" if imps else ""
                ast_lines.append(f"  - {rel}{imp_s}: {sym_s}")
            parts.append("\n".join(ast_lines))
        if self.local_docs:
            doc_lines = ["LOCAL PROJECT DOCS / llms.txt:"]
            for ld in self.local_docs[:3]:
                doc_lines.append(f"  [{ld['path']}]\n{ld['excerpt'][:450]}")
            parts.append("\n".join(doc_lines))
        if self.repl_probe_output:
            parts.append(
                "MODEL-DIRECTED SANDBOX REPL PROBE RESULT:\n"
                f"```text\n{self.repl_probe_output[:700]}\n```"
            )
        text = "\n\n".join(p for p in parts if p.strip()).strip()
        if not text:
            return ""
        if len(text) > max_chars:
            text = text[: max_chars - 20].rstrip() + "\n...[truncated]"
        return "LIVE SANDBOX DISCOVERY (verified ground truth):\n" + text


@dataclass
class SkillBullet:
    """Single atomic rule / executable recipe inside Cortheon's ACE/GEPA self-curating playbook."""

    bullet_id: str
    domain: str
    rule: str
    anti_pattern: str = ""
    trigger_tags: list[str] = field(default_factory=list)
    helper_code: str = ""
    status: BulletStatus = "probation"
    helpful_count: int = 0
    harmful_count: int = 0
    replay_wins: int = 0
    replay_regressions: int = 0
    verified_by_replay: bool = False
    token_cost: int = 0
    source_stage: str = "tir_repair"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.token_cost <= 0:
            self.token_cost = _approx_tokens(self.format_compact())

    @property
    def net_score(self) -> int:
        return (self.helpful_count + 2 * self.replay_wins) - (2 * self.harmful_count + 4 * self.replay_regressions)

    @property
    def pareto_efficiency(self) -> float:
        return round(self.net_score / max(10, self.token_cost), 4)

    def format_compact(self) -> str:
        tag = f"[{self.domain}]"
        body = f"- {tag} {self.rule}"
        if self.anti_pattern:
            body += f" (avoids: {self.anti_pattern})"
        if self.helper_code:
            snippet = self.helper_code.strip().splitlines()
            if len(snippet) <= 5:
                body += "\n  Recipe: `" + " ; ".join(s.strip() for s in snippet if s.strip())[:220] + "`"
        return body

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillBullet":
        return cls(
            bullet_id=str(data["bullet_id"]),
            domain=str(data.get("domain", "general")),
            rule=str(data["rule"]),
            anti_pattern=str(data.get("anti_pattern", "")),
            trigger_tags=[str(t) for t in (data.get("trigger_tags") or [])],
            helper_code=str(data.get("helper_code", "")),
            status=data.get("status", "probation"),
            helpful_count=int(data.get("helpful_count", 0)),
            harmful_count=int(data.get("harmful_count", 0)),
            replay_wins=int(data.get("replay_wins", 0)),
            replay_regressions=int(data.get("replay_regressions", 0)),
            verified_by_replay=bool(data.get("verified_by_replay", False)),
            token_cost=int(data.get("token_cost", 0)),
            source_stage=str(data.get("source_stage", "tir_repair")),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
        )


@dataclass
class ReplayCase:
    """Mechanically verifiable past failure trace stored for GEPA Pareto replay gating."""

    case_id: str
    domain: str
    prompt: str
    failed_code: str
    failure_error: str
    repaired_code: str = ""
    verify_code: str = ""
    expected_answer: str = ""
    language: str = "python"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplayCase":
        return cls(
            case_id=str(data["case_id"]),
            domain=str(data.get("domain", "code")),
            prompt=str(data["prompt"]),
            failed_code=str(data.get("failed_code", "")),
            failure_error=str(data.get("failure_error", "")),
            repaired_code=str(data.get("repaired_code", "")),
            verify_code=str(data.get("verify_code", "")),
            expected_answer=str(data.get("expected_answer", "")),
            language=str(data.get("language", "python")),
            created_at=float(data.get("created_at", time.time())),
        )


@dataclass
class ParetoGateVerdict:
    """Result of GEPA Pareto gating a candidate SkillBullet on sandbox replays."""

    accepted: bool
    reason: str
    bullet_id: str
    wins: int = 0
    regressions: int = 0
    cases_tested: int = 0
    token_cost: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers & Hygiene Guard
# ---------------------------------------------------------------------------


def _approx_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4)


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z][a-z0-9_]{2,}", (text or "").lower())
        if tok not in _STOP_TOKENS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def make_bullet_id(domain: str, rule: str) -> str:
    norm = re.sub(r"\s+", " ", f"{domain.strip().lower()}::{rule.strip().lower()}")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def audit_bullet_hygiene(rule: str, anti_pattern: str = "", helper_code: str = "") -> tuple[bool, str]:
    """Deterministic hygiene gate: block platitudes, memorized task answers, oversized text, and PII."""
    r = (rule or "").strip()
    ap = (anti_pattern or "").strip()
    hc = (helper_code or "").strip()
    if len(r) < 16:
        return False, "Rule too short (< 16 chars) to be actionable."
    if len(r) > 260:
        return False, "Rule too long (> 260 chars); keep atomic to avoid context rot."
    if _PLATITUDE_RE.match(r):
        return False, f"Rejected generic platitude: {r!r}"
    if _CONSTANT_LEAK_RE.search(r) or _CONSTANT_LEAK_RE.search(ap):
        return False, "Rejected rule containing problem-specific memorized answer constant."
    for chunk in (r, ap, hc):
        if chunk and _PII_RE.search(chunk):
            return False, "Rejected rule containing host path, private IP, or secret token."
    if len(hc) > 600:
        return False, "Helper code snippet exceeds 600 chars."
    return True, ""


# ---------------------------------------------------------------------------
# Layer 1: Just-In-Time OS-Sandboxed Environment & AST Discovery
# ---------------------------------------------------------------------------


def extract_candidate_modules(prompt: str, repo_dir: Optional[Path] = None) -> list[str]:
    """Extract Python module/package names referenced in the prompt or present in repo_dir."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        clean = name.strip().split(".")[0]
        if not clean or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{1,40}", clean):
            return
        if clean in seen:
            return
        seen.add(clean)
        found.append(clean)

    # 1. Explicit `import X` / `from X import ...`
    for m in re.finditer(r"\b(?:from|import)\s+([A-Za-z_][A-Za-z0-9_.]*)", prompt or ""):
        _add(m.group(1))
    # 2. Explicit `module.func(` or backticked `` `pkg_name` `` references
    for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_]{2,32})(?:\.[A-Za-z_][A-Za-z0-9_]*)*`", prompt or ""):
        cand = m.group(1)
        if cand.lower() not in _STOP_TOKENS and cand not in {"None", "True", "False", "int", "str", "float", "list", "dict", "set", "tuple"}:
            _add(cand)
    # 3. Direct top-level packages / modules in repo_dir
    if repo_dir is not None and repo_dir.is_dir():
        for p in sorted(repo_dir.iterdir()):
            if p.name.startswith(".") or p.name in {"tests", "test", "docs", "build", "dist", "__pycache__", "node_modules"}:
                continue
            if p.is_dir() and (p / "__init__.py").is_file():
                _add(p.name)
            elif p.is_file() and p.suffix == ".py" and p.stem not in {"setup", "conftest"}:
                _add(p.stem)
    return found[:12]


_SANDBOX_INTROSPECT_DRIVER = r'''from __future__ import annotations
import importlib, importlib.metadata, inspect, json, platform, sys

CFG = __CFG_JSON__
for extra in CFG.get("extra_paths", []):
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)

base_pkgs = ["sympy", "z3", "numpy", "scipy", "mpmath", "networkx", "pytest"]
packages = {}
for name in base_pkgs:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", None)
        if not ver and hasattr(mod, "get_version_string"):
            try:
                ver = str(mod.get_version_string())
            except Exception:
                ver = None
        if not ver:
            try:
                ver = importlib.metadata.version(name)
            except Exception:
                ver = "installed"
        packages[name] = str(ver)
    except Exception:
        pass

probes = []
for mod_name in CFG.get("probe_modules", []):
    entry = {"module": mod_name, "signatures": [], "doc": "", "error": ""}
    try:
        mod = importlib.import_module(mod_name)
        doc = inspect.getdoc(mod) or ""
        entry["doc"] = " ".join(doc.splitlines()[:2]).strip()[:180]
        sigs = []
        exported = getattr(mod, "__all__", None)
        names = list(exported) if isinstance(exported, (list, tuple)) else sorted(
            n for n in dir(mod) if not n.startswith("_")
        )
        for attr_name in names[:28]:
            try:
                obj = getattr(mod, attr_name)
            except Exception:
                continue
            # Prefer symbols defined in this module (or explicitly in __all__)
            obj_mod = getattr(obj, "__module__", "") or ""
            if exported is None and obj_mod and not obj_mod.startswith(mod_name):
                continue
            if inspect.isclass(obj):
                init_sig = ""
                try:
                    init_sig = str(inspect.signature(obj))
                except Exception:
                    init_sig = "(...)"
                methods = []
                for mname, mobj in inspect.getmembers(obj, predicate=lambda x: inspect.isfunction(x) or inspect.ismethod(x)):
                    if mname.startswith("_"):
                        continue
                    try:
                        msig = str(inspect.signature(mobj))
                    except Exception:
                        msig = "(...)"
                    mdoc = (inspect.getdoc(mobj) or "").splitlines()
                    mhint = f" # {mdoc[0][:70]}" if mdoc else ""
                    methods.append(f".{mname}{msig}{mhint}")
                cdoc = (inspect.getdoc(obj) or "").splitlines()
                chint = f" — {cdoc[0][:80]}" if cdoc else ""
                sigs.append(f"class {attr_name}{init_sig}{chint}")
                for mline in methods[:8]:
                    sigs.append(f"  {attr_name}{mline}")
            elif inspect.isfunction(obj) or inspect.isbuiltin(obj) or callable(obj):
                try:
                    fsig = str(inspect.signature(obj))
                except Exception:
                    fsig = "(...)"
                fdoc = (inspect.getdoc(obj) or "").splitlines()
                fhint = f" # {fdoc[0][:90]}" if fdoc else ""
                sigs.append(f"def {attr_name}{fsig}{fhint}")
            elif isinstance(obj, (int, float, str, bool, tuple, list, dict)):
                rep = repr(obj)
                if len(rep) <= 80:
                    sigs.append(f"{attr_name} = {rep}")
        entry["signatures"] = sigs[:24]
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
    if entry["signatures"] or entry["doc"]:
        probes.append(entry)

print("__FF_DISCOVER_JSON__:" + json.dumps({
    "python_version": platform.python_version(),
    "packages": packages,
    "symbol_probes": probes,
}))
'''


def extract_ast_callgraph(repo_dir: Path, max_files: int = 24) -> dict[str, Any]:
    """Deterministic polyglot AST/header symbol & import map for a repository (0 LLM calls)."""
    root = Path(repo_dir).resolve()
    if not root.is_dir():
        return {"files": []}

    skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist", ".pytest_cache", "target"}
    file_entries: list[dict[str, Any]] = []

    py_files: list[Path] = []
    cpp_headers: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith("."))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix == ".py":
                py_files.append(p)
            elif p.suffix in {".hpp", ".h", ".hh"}:
                cpp_headers.append(p)

    for p in py_files[:max_files]:
        rel = str(p.relative_to(root))
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=rel)
        except Exception:
            continue
        imports: list[str] = []
        symbols: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = "." * node.level + (node.module or "")
                imports.append(mod)
            elif isinstance(node, ast.ClassDef):
                methods = [
                    f"{n.name}({', '.join(a.arg for a in n.args.args if a.arg != 'self')})"
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("__")
                ]
                m_part = f" [{', '.join(methods[:6])}]" if methods else ""
                symbols.append(f"class {node.name}{m_part}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = ", ".join(a.arg for a in node.args.args)
                symbols.append(f"def {node.name}({args})")
        if symbols or imports:
            file_entries.append({"path": rel, "imports": imports[:8], "symbols": symbols[:12]})

    # Lightweight C/C++ header declaration scan
    cpp_decl_re = re.compile(
        r"^\s*(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)|"
        r"^\s*(?:[\w:<>~*&]+\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?;",
        re.MULTILINE,
    )
    for p in cpp_headers[: max(0, max_files - len(file_entries))]:
        rel = str(p.relative_to(root))
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        syms = []
        for m in cpp_decl_re.finditer(src):
            line = m.group(0).strip().replace("\n", " ")
            syms.append(re.sub(r"\s+", " ", line)[:90])
        if syms:
            file_entries.append({"path": rel, "imports": [], "symbols": syms[:12]})

    return {"files": file_entries}


def discover_local_docs(repo_dir: Optional[Path]) -> list[dict[str, str]]:
    """Discover local `llms.txt`, `AGENTS.md`, `CLAUDE.md`, `SKILL.md`, or `README.md` (read-only, bounded)."""
    if repo_dir is None or not Path(repo_dir).is_dir():
        return []
    root = Path(repo_dir).resolve()
    docs: list[dict[str, str]] = []
    for fname in _DOC_FILENAMES:
        for cand in (root / fname, root / ".cortheon" / fname, root / "docs" / fname):
            if cand.is_file():
                try:
                    txt = cand.read_text(encoding="utf-8", errors="replace").strip()
                except Exception:
                    continue
                if txt:
                    rel = str(cand.relative_to(root))
                    docs.append({"path": rel, "excerpt": txt[:600]})
                    break
        if len(docs) >= 3:
            break
    return docs


def discover_environment(
    prompt: str = "",
    *,
    repo_dir: Optional[str | Path] = None,
    extra_python_paths: Optional[Sequence[str | Path]] = None,
    probe_modules: Optional[Sequence[str]] = None,
    timeout_s: float = 5.0,
) -> DiscoveryReport:
    """Run deterministic sub-second OS-sandboxed environment, API, AST & local-docs discovery."""
    t0 = time.perf_counter()
    report = DiscoveryReport()
    rdir = Path(repo_dir).resolve() if repo_dir else None

    # 1. Gather modules to introspect (skip noisy stdlib unless explicitly requested)
    raw_mods = list(probe_modules) if probe_modules is not None else extract_candidate_modules(prompt, repo_dir=rdir)
    mods_to_probe = [m for m in raw_mods if m not in _COMMON_STDLIB_SKIP][:8]

    extra_paths: list[str] = []
    if rdir is not None:
        extra_paths.append(str(rdir))
    for ep in (extra_python_paths or []):
        p_str = str(Path(ep).resolve())
        if p_str not in extra_paths:
            extra_paths.append(p_str)

    # 2. Run OS-sandboxed Python introspection
    cfg = {"extra_paths": extra_paths, "probe_modules": mods_to_probe}
    driver = _SANDBOX_INTROSPECT_DRIVER.replace("__CFG_JSON__", json.dumps(cfg))
    res = run_python(driver, timeout_s=timeout_s)
    for ln in reversed((res.stdout or "").splitlines()):
        if ln.startswith("__FF_DISCOVER_JSON__:"):
            try:
                payload = json.loads(ln[len("__FF_DISCOVER_JSON__:") :])
                report.python_version = str(payload.get("python_version", ""))
                report.packages = dict(payload.get("packages") or {})
                report.symbol_probes = list(payload.get("symbol_probes") or [])
            except Exception:
                pass
            break

    # 3. Local toolchain probe (zero subprocesses — fast shutil.which)
    for tool in ("clang++", "g++", "gcc", "gfortran", "rustc", "go", "lean", "lake", "pytest"):
        found = shutil.which(tool)
        if found:
            report.compilers[tool] = Path(found).name

    # 4. Repo AST symbol map & local docs (`llms.txt`, `AGENTS.md`, `README.md`)
    if rdir is not None:
        report.ast_map = extract_ast_callgraph(rdir)
        report.local_docs = discover_local_docs(rdir)

    report.elapsed_s = round(time.perf_counter() - t0, 3)
    return report


async def run_active_repl_probe(
    client: TensorFoldClient,
    prompt: str,
    discovery: DiscoveryReport,
    *,
    extra_python_paths: Optional[Sequence[str | Path]] = None,
    timeout_s: float = 5.0,
    enable_thinking: bool = False,
) -> DiscoveryReport:
    """Model-directed Active REPL Probe: let the LLM itself inspect live APIs/behavior in the OS sandbox."""
    sys_msg = (
        "You are performing a fast read-only live environment probe inside an OS sandbox before solving a task.\n"
        "If the task references an unfamiliar library, class, API, or tricky behavior, emit a short (<=15 lines) "
        "Python snippet inside ```python ... ``` that imports it and prints `inspect.signature`, `__doc__`, "
        "return types, or a quick sanity check.\n"
        "If standard math/algorithms need NO environment probing, reply exactly `NO_PROBE`."
    )
    user_msg = (
        f"TASK:\n{prompt[:2400]}\n\n"
        f"{discovery.format_prompt_block(max_chars=1200) or '(no prior probe)'}\n\n"
        "Emit ONLY a tiny ```python``` inspection script (or `NO_PROBE`)."
    )
    try:
        res = await client.complete(
            CallSpec(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                tag="skillforge_repl_probe",
                max_tokens=320,
                temperature=0.0,
                seed=7,
                enable_thinking=enable_thinking,
            )
        )
    except Exception:
        return discovery

    if not res.ok or "NO_PROBE" in (res.content or "").upper():
        return discovery
    probe_code = extract_python_code(res.content)
    if not probe_code or len(probe_code) > 1500:
        return discovery

    prefix_lines = ["import sys"]
    for ep in (extra_python_paths or []):
        prefix_lines.append(f"sys.path.insert(0, {str(Path(ep).resolve())!r})")
    full_script = "\n".join(prefix_lines) + "\n" + probe_code
    exec_res = await asyncio.to_thread(run_python, full_script, timeout_s)
    combined = (exec_res.stdout or "").strip()
    if not exec_res.ok and exec_res.stderr:
        combined = (combined + "\n" + exec_res.short_error(280)).strip()
    if combined:
        discovery.repl_probe_code = probe_code
        discovery.repl_probe_output = combined[:900]
    return discovery


# ---------------------------------------------------------------------------
# Layer 2: ACE Self-Curating Playbook Store & Replay Bank
# ---------------------------------------------------------------------------


class PlaybookStore:
    """Atomic JSON-backed ACE Playbook with Pareto-weighted budgeted retrieval & auto-pruning."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        *,
        repo_path: Optional[str | Path] = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.path = Path(path) if path else DEFAULT_PLAYBOOK_PATH
        self.repo_path = Path(repo_path) if repo_path else None
        self._bullets: dict[str, SkillBullet] = {}
        if self.enabled:
            self._load()

    def _load_file(self, fp: Path) -> None:
        if not fp.is_file():
            return
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            rows = data.get("bullets", []) if isinstance(data, dict) else []
            for row in rows:
                b = SkillBullet.from_dict(row)
                self._bullets[b.bullet_id] = b
        except Exception:
            pass

    def _load(self) -> None:
        self._bullets.clear()
        self._load_file(self.path)
        if self.repo_path is not None:
            self._load_file(self.repo_path)

    def save(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "updated_at": round(time.time(), 3),
            "bullets": [b.to_dict() for b in self._bullets.values()],
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def list_bullets(self, *, status: Optional[BulletStatus] = None, domain: Optional[str] = None) -> list[SkillBullet]:
        items = list(self._bullets.values())
        if status is not None:
            items = [b for b in items if b.status == status]
        if domain is not None:
            items = [b for b in items if b.domain == domain]
        items.sort(key=lambda b: (1 if b.verified_by_replay else 0, b.net_score, b.pareto_efficiency, b.updated_at), reverse=True)
        return items

    def get(self, bullet_id: str) -> Optional[SkillBullet]:
        return self._bullets.get(bullet_id)

    def upsert_bullet(self, bullet: SkillBullet) -> tuple[bool, str, SkillBullet]:
        """Hygiene-check, deduplicate/merge, and persist a SkillBullet atomically."""
        ok, err = audit_bullet_hygiene(bullet.rule, bullet.anti_pattern, bullet.helper_code)
        if not ok:
            return False, err, bullet

        new_toks = _tokenize(bullet.rule + " " + bullet.anti_pattern)
        # Semantic-token deduplication within same domain
        for existing in self._bullets.values():
            if existing.domain != bullet.domain or existing.status == "pruned":
                continue
            ex_toks = _tokenize(existing.rule + " " + existing.anti_pattern)
            if existing.bullet_id == bullet.bullet_id or _jaccard(new_toks, ex_toks) >= 0.55:
                # Merge cleanly without growing context size
                merged_tags = sorted(set(existing.trigger_tags) | set(bullet.trigger_tags))[:12]
                existing.trigger_tags = merged_tags
                if bullet.helper_code and not existing.helper_code:
                    existing.helper_code = bullet.helper_code
                if bullet.verified_by_replay:
                    existing.verified_by_replay = True
                    existing.status = "active"
                existing.replay_wins = max(existing.replay_wins, bullet.replay_wins)
                existing.helpful_count += bullet.helpful_count
                existing.updated_at = time.time()
                existing.token_cost = _approx_tokens(existing.format_compact())
                self.save()
                return True, "merged_duplicate", existing

        self._bullets[bullet.bullet_id] = bullet
        self.save()
        return True, "added", bullet

    def refine_bullet(self, bullet_id: str, *, new_rule: str, new_anti_pattern: str = "", new_tags: Optional[list[str]] = None) -> tuple[bool, str]:
        target = self._bullets.get(bullet_id)
        if target is None:
            return False, f"Bullet {bullet_id!r} not found."
        ok, err = audit_bullet_hygiene(new_rule, new_anti_pattern, target.helper_code)
        if not ok:
            return False, err
        target.rule = new_rule.strip()
        if new_anti_pattern.strip():
            target.anti_pattern = new_anti_pattern.strip()
        if new_tags:
            target.trigger_tags = sorted(set(target.trigger_tags) | set(new_tags))[:12]
        target.token_cost = _approx_tokens(target.format_compact())
        target.updated_at = time.time()
        self.save()
        return True, "refined"

    def prune_bullet(self, bullet_id: str) -> bool:
        target = self._bullets.get(bullet_id)
        if target is None:
            return False
        target.status = "pruned"
        target.updated_at = time.time()
        self.save()
        return True

    def record_outcome(self, bullet_ids: Sequence[str], *, succeeded: bool) -> list[str]:
        """Attribute live task outcomes to injected bullets and auto-evict harmful ones."""
        pruned_ids: list[str] = []
        changed = False
        for bid in bullet_ids:
            b = self._bullets.get(bid)
            if b is None or b.status == "pruned":
                continue
            changed = True
            if succeeded:
                b.helpful_count += 1
                if b.status == "probation" and b.helpful_count >= 2 and b.harmful_count == 0:
                    b.status = "active"
            else:
                b.harmful_count += 1
                # Auto-eviction on repeated degradation (prevents context rot!)
                if b.harmful_count >= 3 and b.harmful_count > b.helpful_count:
                    b.status = "pruned"
                    pruned_ids.append(bid)
            b.updated_at = time.time()
        if changed:
            self.save()
        return pruned_ids

    def retrieve(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        limit: int = 4,
        max_tokens: int = 360,
        include_probation: bool = False,
    ) -> list[SkillBullet]:
        """Select highest Pareto-utility bullets matching the prompt within a strict token budget."""
        if not self.enabled or not self._bullets:
            return []
        q_toks = _tokenize(query)
        scored: list[tuple[float, SkillBullet]] = []
        for b in self._bullets.values():
            if b.status == "pruned":
                continue
            if b.status == "probation" and not include_probation:
                continue
            if domain and b.domain not in {domain, "general"}:
                continue
            b_toks = _tokenize(b.rule + " " + b.anti_pattern + " " + " ".join(b.trigger_tags))
            overlap = len(q_toks & b_toks)
            tag_hits = sum(2.0 for t in b.trigger_tags if t.lower() in (query or "").lower())
            # Verified active domain bullets get a small baseline prior even on partial keyword overlap
            prior = 1.2 if b.status == "active" else 0.4
            if overlap == 0 and tag_hits == 0 and b.status != "active":
                continue
            pareto_bonus = max(-2.0, min(4.0, b.net_score * 0.35 + b.pareto_efficiency * 6.0))
            score = overlap * 1.5 + tag_hits + prior + pareto_bonus
            scored.append((score, b))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen: list[SkillBullet] = []
        used_tokens = 0
        for _, b in scored:
            if len(chosen) >= limit:
                break
            if used_tokens + b.token_cost > max_tokens and chosen:
                continue
            chosen.append(b)
            used_tokens += b.token_cost
        return chosen

    def format_prompt_block(
        self,
        query: str,
        *,
        domain: Optional[str] = None,
        limit: int = 4,
        max_tokens: int = 360,
    ) -> tuple[str, list[str]]:
        chosen = self.retrieve(query, domain=domain, limit=limit, max_tokens=max_tokens)
        if not chosen:
            return "", []
        lines = ["SELF-CURATED VERIFIED PLAYBOOK (learned from real execution traces):"]
        for b in chosen:
            lines.append(b.format_compact())
        return "\n".join(lines), [b.bullet_id for b in chosen]


class ReplayBank:
    """Rolling JSONL store of real verified mechanical failures for GEPA Pareto replay gating."""

    def __init__(self, path: Optional[str | Path] = None, max_cases: int = 120) -> None:
        self.path = Path(path) if path else DEFAULT_REPLAY_BANK_PATH
        self.max_cases = max_cases

    def load(self, *, domain: Optional[str] = None, limit: int = 50) -> list[ReplayCase]:
        if not self.path.is_file():
            return []
        cases: list[ReplayCase] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                c = ReplayCase.from_dict(json.loads(line))
                if domain is None or c.domain == domain:
                    cases.append(c)
            except Exception:
                continue
        return cases[-limit:]

    def append(self, case: ReplayCase) -> None:
        # Scrub PII before persisting
        if _PII_RE.search(case.prompt) or _PII_RE.search(case.failure_error):
            return
        existing = self.load(limit=self.max_cases)
        if any(c.case_id == case.case_id for c in existing):
            return
        existing.append(case)
        trimmed = existing[-self.max_cases :]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in trimmed), encoding="utf-8")
        tmp.replace(self.path)


# ---------------------------------------------------------------------------
# Layer 3: ACE Reflector + GEPA Pareto Replay Curator
# ---------------------------------------------------------------------------


async def reflect_trace_delta(
    client: TensorFoldClient,
    *,
    domain: str,
    problem: str,
    failed_code: str,
    failure_error: str,
    repaired_code: str,
    existing_bullets: Sequence[SkillBullet] = (),
    source_stage: str = "tir_repair",
    enable_thinking: bool = False,
) -> Optional[dict[str, Any]]:
    """ACE Reflector: read RAW execution trace & propose one surgical incremental playbook delta."""
    existing_str = "\n".join(
        f"  [{b.bullet_id}] ({b.status}, score={b.net_score}) {b.rule}"
        for b in existing_bullets[:8]
    ) or "  (playbook empty)"
    prompt = (
        f"DOMAIN: {domain}\n"
        f"TASK SUMMARY:\n{problem[:700]}\n\n"
        f"FAILED CODE:\n```\n{failed_code[:1400]}\n```\n\n"
        f"EXACT EXECUTION / COMPILER ERROR:\n```\n{failure_error[:900]}\n```\n\n"
        f"VERIFIED WORKING FIX:\n```\n{repaired_code[:1400]}\n```\n\n"
        f"CURRENT PLAYBOOK BULLETS:\n{existing_str}\n\n"
        "You are the ACE Reflector. Extract ONE concise, GENERALIZABLE engineering/API/compiler rule "
        "that would prevent this exact failure class on FUTURE tasks (NEVER mention task-specific numbers or answers, "
        "NEVER output generic advice like 'be careful' or 'check edge cases').\n"
        "Choose action:\n"
        "- ADD: genuinely new reusable rule (<= 220 chars) + optional short <=4-line helper_code recipe.\n"
        "- REFINE: sharpen an existing bullet (provide target_bullet_id).\n"
        "- PRUNE: existing bullet caused/contradicted the fix (provide target_bullet_id).\n"
        "- NOOP: failure was purely problem-specific with no generalizable rule.\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"action": "ADD", "target_bullet_id": "", "rule": "<concise generalizable rule>", '
        '"anti_pattern": "<bug class prevented>", "trigger_tags": ["tag1", "tag2"], '
        '"helper_code": "<optional 1-3 line recipe>", "reason": "<brief rationale>"}'
    )
    res = await client.complete(
        CallSpec(
            messages=[
                {"role": "system", "content": "Output strict JSON only. Keep rules razor-sharp, generalizable, and non-generic."},
                {"role": "user", "content": prompt},
            ],
            tag="skillforge_reflect",
            max_tokens=380,
            temperature=0.0,
            seed=42,
            enable_thinking=enable_thinking,
            json_schema=ACE_DELTA_SCHEMA,
            schema_name="ace_delta",
        )
    )
    payload = res.json_payload() if hasattr(res, "json_payload") else None
    if not isinstance(payload, dict):
        return None
    payload["domain"] = domain
    payload["source_stage"] = source_stage
    return payload


async def pareto_gate_bullet(
    bullet: SkillBullet,
    replay_cases: Sequence[ReplayCase],
    *,
    evaluate_case_fn: Callable[[ReplayCase, Optional[SkillBullet]], Awaitable[bool]],
    min_wins: int = 1,
    max_regressions: int = 0,
) -> ParetoGateVerdict:
    """GEPA Pareto Gate: mechanically test a candidate SkillBullet on past ReplayCases.

    Runs each ReplayCase WITHOUT the candidate bullet vs WITH the candidate bullet using
    `evaluate_case_fn` (inside Cortheon's OS sandbox). Accepts ONLY if `wins >= min_wins`
    and `regressions <= max_regressions` (strict Pareto dominance, zero regressions!).
    """
    ok_h, err_h = audit_bullet_hygiene(bullet.rule, bullet.anti_pattern, bullet.helper_code)
    if not ok_h:
        return ParetoGateVerdict(accepted=False, reason=f"hygiene_failed: {err_h}", bullet_id=bullet.bullet_id, token_cost=bullet.token_cost)

    if not replay_cases:
        return ParetoGateVerdict(
            accepted=False,
            reason="no_replay_cases_available",
            bullet_id=bullet.bullet_id,
            token_cost=bullet.token_cost,
        )

    wins = 0
    regressions = 0
    for case in replay_cases:
        base_ok = await evaluate_case_fn(case, None)
        cand_ok = await evaluate_case_fn(case, bullet)
        if (not base_ok) and cand_ok:
            wins += 1
        elif base_ok and (not cand_ok):
            regressions += 1

    accepted = (wins >= min_wins) and (regressions <= max_regressions)
    bullet.replay_wins += wins
    bullet.replay_regressions += regressions
    if accepted:
        bullet.verified_by_replay = True
        bullet.status = "active"
        reason = f"PARETO_ACCEPTED: +{wins} wins, -{regressions} regressions across {len(replay_cases)} replays ({bullet.token_cost} tok)"
    else:
        if regressions > max_regressions:
            bullet.status = "pruned"
        reason = f"PARETO_REJECTED: +{wins} wins (<{min_wins} or -{regressions} regressions > {max_regressions}) across {len(replay_cases)} replays"
    return ParetoGateVerdict(
        accepted=accepted,
        reason=reason,
        bullet_id=bullet.bullet_id,
        wins=wins,
        regressions=regressions,
        cases_tested=len(replay_cases),
        token_cost=bullet.token_cost,
    )


# ---------------------------------------------------------------------------
# Unified Facade: SkillForge
# ---------------------------------------------------------------------------


class SkillForge:
    """Unified Card-Free JIT Discovery + ACE Playbook + GEPA Pareto Gate coordinator."""

    def __init__(
        self,
        *,
        playbook_path: Optional[str | Path] = None,
        replay_bank_path: Optional[str | Path] = None,
        repo_dir: Optional[str | Path] = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.repo_dir = Path(repo_dir).resolve() if repo_dir else None
        repo_pb = (self.repo_dir / ".cortheon" / "playbook.json") if self.repo_dir else None
        self.playbook = PlaybookStore(path=playbook_path, repo_path=repo_pb, enabled=enabled)
        self.replay_bank = ReplayBank(path=replay_bank_path)

    async def prepare_context(
        self,
        prompt: str,
        *,
        domain: str,
        client: Optional[TensorFoldClient] = None,
        repo_dir: Optional[str | Path] = None,
        extra_python_paths: Optional[Sequence[str | Path]] = None,
        active_repl_probe: bool = False,
        enable_thinking: bool = False,
        max_playbook_bullets: int = 4,
    ) -> tuple[DiscoveryReport, str, list[str]]:
        """Discover live environment ground truth + retrieve Pareto-curated playbook bullets.

        Returns `(discovery_report, combined_prompt_block, used_bullet_ids)`.
        """
        rdir = Path(repo_dir).resolve() if repo_dir else self.repo_dir
        disc = await asyncio.to_thread(
            discover_environment,
            prompt,
            repo_dir=rdir,
            extra_python_paths=extra_python_paths,
        )
        if active_repl_probe and client is not None:
            disc = await run_active_repl_probe(
                client,
                prompt,
                disc,
                extra_python_paths=extra_python_paths,
                enable_thinking=enable_thinking,
            )

        pb_block, used_ids = self.playbook.format_prompt_block(
            prompt,
            domain=domain,
            limit=max_playbook_bullets,
        )
        disc_block = disc.format_prompt_block()
        combined = "\n\n".join(x for x in (disc_block, pb_block) if x.strip())
        return disc, combined, used_ids

    def record_replay_case(
        self,
        *,
        domain: str,
        prompt: str,
        failed_code: str,
        failure_error: str,
        repaired_code: str = "",
        verify_code: str = "",
        expected_answer: str = "",
        language: str = "python",
    ) -> ReplayCase:
        cid = hashlib.sha256(f"{domain}::{prompt[:200]}::{failure_error[:160]}".encode("utf-8")).hexdigest()[:12]
        case = ReplayCase(
            case_id=cid,
            domain=domain,
            prompt=prompt[:4000],
            failed_code=failed_code[:4000],
            failure_error=failure_error[:1500],
            repaired_code=repaired_code[:4000],
            verify_code=verify_code[:3000],
            expected_answer=expected_answer[:200],
            language=language,
        )
        if self.enabled:
            self.replay_bank.append(case)
        return case

    async def curate_from_trace(
        self,
        client: TensorFoldClient,
        *,
        domain: str,
        problem: str,
        failed_code: str,
        failure_error: str,
        repaired_code: str,
        source_stage: str = "tir_repair",
        verify_code: str = "",
        expected_answer: str = "",
        evaluate_case_fn: Optional[Callable[[ReplayCase, Optional[SkillBullet]], Awaitable[bool]]] = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Run the full ACE Reflector -> Hygiene -> optional GEPA Pareto Gate -> Curator update."""
        if not self.enabled:
            return {"action": "DISABLED"}

        case = self.record_replay_case(
            domain=domain,
            prompt=problem,
            failed_code=failed_code,
            failure_error=failure_error,
            repaired_code=repaired_code,
            verify_code=verify_code,
            expected_answer=expected_answer,
        )
        existing = self.playbook.list_bullets(domain=domain)
        delta = await reflect_trace_delta(
            client,
            domain=domain,
            problem=problem,
            failed_code=failed_code,
            failure_error=failure_error,
            repaired_code=repaired_code,
            existing_bullets=existing,
            source_stage=source_stage,
            enable_thinking=enable_thinking,
        )
        if not delta:
            return {"action": "NOOP", "reason": "reflector_no_json"}

        default_action = "ADD" if str(delta.get("rule", "")).strip() else "NOOP"
        action = str(delta.get("action") or default_action).upper()
        if action == "NOOP":
            return {"action": "NOOP", "reason": str(delta.get("reason", ""))}

        if action == "PRUNE":
            tid = str(delta.get("target_bullet_id", "")).strip()
            ok = self.playbook.prune_bullet(tid) if tid else False
            return {"action": "PRUNE", "pruned": ok, "target_bullet_id": tid}

        if action == "REFINE":
            tid = str(delta.get("target_bullet_id", "")).strip()
            if tid and self.playbook.get(tid):
                ok, msg = self.playbook.refine_bullet(
                    tid,
                    new_rule=str(delta.get("rule", "")),
                    new_anti_pattern=str(delta.get("anti_pattern", "")),
                    new_tags=[str(t) for t in (delta.get("trigger_tags") or [])],
                )
                return {"action": "REFINE", "ok": ok, "reason": msg, "target_bullet_id": tid}

        # ADD (or REFINE fallback if target not found)
        rule = str(delta.get("rule", "")).strip()
        anti = str(delta.get("anti_pattern", "")).strip()
        tags = [str(t).strip().lower() for t in (delta.get("trigger_tags") or []) if str(t).strip()][:10]
        helper = str(delta.get("helper_code", "")).strip()
        bid = make_bullet_id(domain, rule)
        cand = SkillBullet(
            bullet_id=bid,
            domain=domain,
            rule=rule,
            anti_pattern=anti,
            trigger_tags=tags,
            helper_code=helper,
            status="probation",
            source_stage=source_stage,
        )

        # Optional GEPA Pareto replay verification on source + recent failure cases
        verdict: Optional[ParetoGateVerdict] = None
        if evaluate_case_fn is not None:
            cases_for_gate = [case] + [c for c in self.replay_bank.load(domain=domain, limit=5) if c.case_id != case.case_id][:3]
            verdict = await pareto_gate_bullet(cand, cases_for_gate, evaluate_case_fn=evaluate_case_fn)
            if not verdict.accepted:
                return {"action": "REJECTED_BY_PARETO", "verdict": verdict.to_dict(), "rule": rule}

        ok_u, msg_u, stored = self.playbook.upsert_bullet(cand)
        return {
            "action": "ADD" if ok_u else "REJECTED_BY_HYGIENE",
            "reason": msg_u,
            "bullet_id": stored.bullet_id,
            "status": stored.status,
            "rule": stored.rule,
            "pareto_verdict": verdict.to_dict() if verdict else None,
        }


def format_playbook_table(bullets: Sequence[SkillBullet]) -> str:
    """Crisp CLI formatter for `cortheon skills list`."""
    if not bullets:
        return "[SkillForge] Playbook is empty — run solves or `cortheon skills discover` to build verified skills."
    lines = [
        f"Cortheon SkillForge Playbook ({len(bullets)} bullets)",
        "-" * 78,
    ]
    for b in bullets:
        badge = {"active": "ACTIVE", "probation": "PROB  ", "pruned": "PRUNED"}.get(b.status, b.status)
        ver = " [GEPA-VERIFIED]" if b.verified_by_replay else ""
        lines.append(
            f"  [{badge}] {b.bullet_id} ({b.domain}) score={b.net_score:+d} "
            f"H={b.helpful_count}/X={b.harmful_count} replay=+{b.replay_wins}/-{b.replay_regressions} "
            f"~{b.token_cost}tok{ver}"
        )
        lines.append(f"           {b.rule}")
        if b.anti_pattern:
            lines.append(f"           avoids: {b.anti_pattern}")
    return "\n".join(lines)
