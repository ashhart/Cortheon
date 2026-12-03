"""Offline tests for SkillForge: JIT OS-Sandboxed Discovery, ACE Playbook, GEPA Pareto Gate, Card-Free Solve, CLI & MCP."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

import cortheon
from flash_forge.cli import main as cli_main
from flash_forge.client import CompletionResult
from flash_forge.mcp_server import MCPServer
from flash_forge.memory import EpisodicMemory
from flash_forge.reason_forge import solve_reasoning
from flash_forge.skill_forge import (
    DiscoveryReport,
    PlaybookStore,
    ReplayCase,
    SkillBullet,
    SkillForge,
    audit_bullet_hygiene,
    discover_environment,
    extract_ast_callgraph,
    make_bullet_id,
    pareto_gate_bullet,
    run_active_repl_probe,
)


def _mk_res(content: str, *, tag: str = "") -> CompletionResult:
    return CompletionResult(
        content=content,
        reasoning="",
        finish_reason="stop",
        prompt_tokens=80,
        completion_tokens=60,
        reasoning_tokens=0,
        cached_tokens=0,
        latency_s=0.01,
        tag=tag,
    )


def test_jit_sandbox_discovery_ast_and_llms_txt(tmp_path: Path) -> None:
    """SkillForge dynamically introspects unfamiliar custom Python APIs, C++ headers, AST & llms.txt inside OS sandbox."""
    pkg = tmp_path / "hypervault"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        '"""HyperVault exact ledger primitives."""\n'
        "def seal_batch(items: list[int], salt: str = 'v2', strict: bool = True) -> int:\n"
        '    """Compute deterministic salted batch digest."""\n'
        "    return sum(items) + len(salt)\n"
        "\n"
        "class VaultLedger:\n"
        '    """Append-only deterministic vault."""\n'
        "    def __init__(self, shard_id: int) -> None:\n"
        "        self.shard_id = shard_id\n"
        "    def commit(self, key: str, amount: int) -> bool:\n"
        '        """Commit an integer balance delta."""\n'
        "        return amount > 0\n",
        encoding="utf-8",
    )
    inc = tmp_path / "include"
    inc.mkdir()
    (inc / "engine.hpp").write_text(
        "struct RingStat { int count; };\n"
        "int fast_crc32(const char* buf, int len);\n",
        encoding="utf-8",
    )
    (tmp_path / "llms.txt").write_text(
        "# HyperVault Agent Guide\nAlways pass strict=True to seal_batch.\n",
        encoding="utf-8",
    )

    prompt = "Use `hypervault` to call `seal_batch` and `VaultLedger.commit`."
    disc = discover_environment(prompt, repo_dir=tmp_path)

    assert disc.python_version
    assert "sympy" in disc.packages
    assert len(disc.symbol_probes) >= 1
    hv_probe = next(p for p in disc.symbol_probes if p["module"] == "hypervault")
    sigs_joined = "\n".join(hv_probe["signatures"])
    assert "seal_batch(items: list[int], salt: str = 'v2', strict: bool = True) -> int" in sigs_joined
    assert "VaultLedger.commit(self, key: str, amount: int) -> bool" in sigs_joined

    # AST map covers BOTH Python & C++ header!
    ast_paths = {f["path"] for f in disc.ast_map["files"]}
    assert "hypervault/__init__.py" in ast_paths
    assert "include/engine.hpp" in ast_paths

    # Local llms.txt discovered automatically
    assert any(d["path"] == "llms.txt" and "strict=True" in d["excerpt"] for d in disc.local_docs)

    rendered = disc.format_prompt_block()
    assert "LIVE SANDBOX DISCOVERY" in rendered
    assert "seal_batch" in rendered
    assert "llms.txt" in rendered


def test_model_directed_active_repl_probe(tmp_path: Path) -> None:
    """Model itself writes a live Python REPL inspection snippet and receives verified OS-sandbox stdout."""
    (tmp_path / "mystery_api.py").write_text(
        "MAGIC_OFFSET = 77\n"
        "def transform(x: int, *, mode: str = 'invert') -> int:\n"
        "    return (MAGIC_OFFSET - x) if mode == 'invert' else (x + MAGIC_OFFSET)\n",
        encoding="utf-8",
    )

    class _ProbeClient:
        async def complete(self, spec: Any) -> CompletionResult:
            return _mk_res(
                "```python\n"
                "import inspect, mystery_api\n"
                "print('SIG:', inspect.signature(mystery_api.transform))\n"
                "print('SAMPLE:', mystery_api.transform(10))\n"
                "```",
                tag=spec.tag,
            )

    disc = DiscoveryReport()
    updated = asyncio.run(
        run_active_repl_probe(
            _ProbeClient(),  # type: ignore[arg-type]
            "Compute mystery_api.transform(25)",
            disc,
            extra_python_paths=[tmp_path],
        )
    )
    assert "SIG: (x: int, *, mode: str = 'invert') -> int" in updated.repl_probe_output
    assert "SAMPLE: 67" in updated.repl_probe_output
    assert "MODEL-DIRECTED SANDBOX REPL PROBE RESULT" in updated.format_prompt_block()


def test_ace_playbook_hygiene_dedup_budget_and_auto_pruning(tmp_path: Path) -> None:
    """PlaybookStore rejects platitudes/constants/PII, deduplicates near-matches, budgets tokens, and auto-evicts harmful rules."""
    # Hygiene rejections
    assert audit_bullet_hygiene("Check edge cases.")[0] is False
    assert audit_bullet_hygiene("Always double check your answer!")[0] is False
    assert audit_bullet_hygiene("The final answer is 835 for this problem.")[0] is False
    assert audit_bullet_hygiene("Use helper from /Users/alice/secret.py when solving.")[0] is False
    assert audit_bullet_hygiene("Short")[0] is False
    assert audit_bullet_hygiene("Use fractions.Fraction instead of binary float when summing exact probabilities.")[0] is True

    pb_path = tmp_path / "playbook.json"
    store = PlaybookStore(path=pb_path)

    b1 = SkillBullet(
        bullet_id=make_bullet_id("math", "Use fractions.Fraction instead of float for exact rational probabilities."),
        domain="math",
        rule="Use fractions.Fraction instead of float for exact rational probabilities.",
        anti_pattern="floating point rounding drift",
        trigger_tags=["probability", "fraction", "rational"],
        status="probation",
    )
    ok, msg, saved = store.upsert_bullet(b1)
    assert ok is True and msg == "added"

    # Near-duplicate merges cleanly instead of bloating playbook
    b1_dup = SkillBullet(
        bullet_id=make_bullet_id("math", "Use fractions.Fraction instead of float for exact rational probabilities!"),
        domain="math",
        rule="Use fractions.Fraction instead of float for exact rational probabilities!",
        anti_pattern="floating point rounding drift",
        trigger_tags=["sympy"],
        status="probation",
    )
    ok2, msg2, _ = store.upsert_bullet(b1_dup)
    assert ok2 is True and msg2 == "merged_duplicate"
    assert len(store.list_bullets()) == 1
    assert "sympy" in store.get(saved.bullet_id).trigger_tags  # type: ignore[union-attr]

    # Live helpful attribution promotes probation -> active after 2 clean wins
    store.record_outcome([saved.bullet_id], succeeded=True)
    assert store.get(saved.bullet_id).status == "probation"  # type: ignore[union-attr]
    store.record_outcome([saved.bullet_id], succeeded=True)
    assert store.get(saved.bullet_id).status == "active"  # type: ignore[union-attr]

    # Harmful bullet auto-pruned after 3 failures exceeding helpfulness
    b_bad = SkillBullet(
        bullet_id=make_bullet_id("math", "Replace integer division with round() in modular combinatorics."),
        domain="math",
        rule="Replace integer division with round() in modular combinatorics.",
        trigger_tags=["modular", "combinatorics"],
        status="active",
    )
    store.upsert_bullet(b_bad)
    for _ in range(3):
        store.record_outcome([b_bad.bullet_id], succeeded=False)
    assert store.get(b_bad.bullet_id).status == "pruned"  # type: ignore[union-attr]

    # Retrieval excludes pruned bullets and respects persistence across reload
    reloaded = PlaybookStore(path=pb_path)
    hits = reloaded.retrieve("Find exact rational probability using modular combinatorics", domain="math")
    assert [h.bullet_id for h in hits] == [saved.bullet_id]


def test_gepa_pareto_gate_and_ace_curate_from_trace(tmp_path: Path) -> None:
    """GEPA Pareto gate accepts strictly non-regressive bullets, rejects regressive/placebo ones, and persists curated deltas."""
    cases = [
        ReplayCase(case_id="c1", domain="code", prompt="p1", failed_code="x", failure_error="TypeError"),
        ReplayCase(case_id="c2", domain="code", prompt="p2", failed_code="y", failure_error="ValueError"),
    ]

    good_bullet = SkillBullet(
        bullet_id="good0001",
        domain="code",
        rule="Cast Decimal inputs via Decimal(str(x)) rather than Decimal(float(x)) to prevent binary drift.",
        trigger_tags=["decimal", "money"],
    )
    regressive_bullet = SkillBullet(
        bullet_id="bad00001",
        domain="code",
        rule="Always convert numeric inputs with float() before comparing currency totals.",
        trigger_tags=["decimal", "money"],
    )
    placebo_bullet = SkillBullet(
        bullet_id="noop0001",
        domain="code",
        rule="Name temporary loop index variables with descriptive prefixes inside ledger helpers.",
        trigger_tags=["ledger"],
    )

    async def _eval_case(case: ReplayCase, cand: Optional[SkillBullet]) -> bool:
        if cand is None:
            return case.case_id == "c2"  # baseline fails c1, passes c2
        if cand.bullet_id == "good0001":
            return True  # fixes c1 (+1), keeps c2 (0 regressions)
        if cand.bullet_id == "bad00001":
            return case.case_id == "c1"  # fixes c1 (+1), breaks c2 (-1 regression!)
        return case.case_id == "c2"  # placebo: 0 wins, 0 regressions

    v_good = asyncio.run(pareto_gate_bullet(good_bullet, cases, evaluate_case_fn=_eval_case))
    assert v_good.accepted is True and v_good.wins == 1 and v_good.regressions == 0
    assert good_bullet.status == "active" and good_bullet.verified_by_replay is True

    v_bad = asyncio.run(pareto_gate_bullet(regressive_bullet, cases, evaluate_case_fn=_eval_case))
    assert v_bad.accepted is False and v_bad.regressions == 1
    assert regressive_bullet.status == "pruned"

    v_noop = asyncio.run(pareto_gate_bullet(placebo_bullet, cases, evaluate_case_fn=_eval_case))
    assert v_noop.accepted is False and v_noop.wins == 0

    # End-to-end SkillForge.curate_from_trace with mocked Reflector JSON + GEPA gate
    class _ReflectClient:
        async def complete(self, spec: Any) -> CompletionResult:
            return _mk_res(
                json.dumps({
                    "action": "ADD",
                    "rule": "Include <cstdint> and use __int128 or long double Welford accumulation to prevent int64_t overflow.",
                    "anti_pattern": "signed 64-bit integer sum overflow under -Wall -Wextra -Werror",
                    "trigger_tags": ["cpp", "int64_t", "overflow"],
                    "helper_code": "long double mean = 0.0L;",
                    "reason": "Fixes UB overflow in stats aggregator.",
                }),
                tag=spec.tag,
            )

    sf = SkillForge(playbook_path=tmp_path / "pb.json", replay_bank_path=tmp_path / "replays.jsonl")

    async def _gate_fix(_case: ReplayCase, cand: Optional[SkillBullet]) -> bool:
        return cand is not None

    out = asyncio.run(
        sf.curate_from_trace(
            _ReflectClient(),  # type: ignore[arg-type]
            domain="cpp",
            problem="Compute overflow-safe mean of int64_t values",
            failed_code="int64_t sum = 0; for (auto v : vals) sum += v;",
            failure_error="runtime error: signed integer overflow",
            repaired_code="__int128 sum = 0; for (auto v : vals) sum += v;",
            evaluate_case_fn=_gate_fix,
        )
    )
    assert out["action"] == "ADD"
    assert out["status"] == "active"
    assert out["pareto_verdict"]["accepted"] is True
    assert len(sf.playbook.list_bullets(status="active", domain="cpp")) == 1
    assert len(sf.replay_bank.load(domain="cpp")) == 1


def test_card_free_reason_forge_bypasses_static_cards_and_mcp_discover(tmp_path: Path, capsys: Any) -> None:
    """In card_free=True mode, ReasonForge NEVER loads static `_skill/cards/*.md` and injects SkillForge context instead."""
    sf = SkillForge(playbook_path=tmp_path / "pb.json", replay_bank_path=tmp_path / "rb.jsonl")
    b = SkillBullet(
        bullet_id=make_bullet_id("math", "Use sympy.divisors for exact divisor counts on large powers."),
        domain="math",
        rule="Use sympy.divisors for exact divisor counts on large powers.",
        trigger_tags=["divisors", "power"],
        status="active",
        verified_by_replay=True,
    )
    sf.playbook.upsert_bullet(b)

    class _PoisonSkillPack:
        def card(self, name: str) -> str:
            raise AssertionError(f"card_free=True must NOT read static card {name!r}!")

        def match_exemplars(self, phase: str, query: str, limit: int = 1) -> str:
            raise AssertionError("card_free=True must NOT read static exemplars!")

    seen_systems: list[str] = []

    class _MathClient:
        async def complete(self, spec: Any) -> CompletionResult:
            seen_systems.append(spec.messages[0]["content"])
            return _mk_res("```python\nprint('ANSWER: 42')\n```", tag=spec.tag)

        async def batch(self, specs: list[Any]) -> list[CompletionResult]:
            return [await self.complete(s) for s in specs]

    trace = asyncio.run(
        solve_reasoning(
            _MathClient(),  # type: ignore[arg-type]
            _PoisonSkillPack(),  # type: ignore[arg-type]
            EpisodicMemory(db_path=tmp_path / "m.db", enabled=False),
            "Find the count of divisors of a power.",
            num_wave1_streams=2,
            enable_wave2=False,
            skill_forge=sf,
            card_free=True,
        )
    )
    assert trace.card_free is True
    assert trace.final_answer == "42"
    assert trace.used_bullet_ids == [b.bullet_id]
    assert any("LIVE SANDBOX DISCOVERY" in s and "sympy.divisors" in s for s in seen_systems)

    # MCP `cortheon_discover` tool works end-to-end
    srv = MCPServer(default_url="http://127.0.0.1:8080/v1")
    resp = asyncio.run(
        srv.handle_request({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "cortheon_discover", "arguments": {"prompt": "Use sympy", "repo_path": str(tmp_path)}},
        })
    )
    assert resp is not None and resp["result"]["isError"] is False
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert "sympy" in payload["discovery"]["packages"]
    assert "LIVE SANDBOX DISCOVERY" in payload["formatted"]

    # CLI `cortheon skills discover --json` & `list`
    cli_main(["skills", "discover", "--repo", str(tmp_path), "--json"])
    cli_out = json.loads(capsys.readouterr().out)
    assert "python_version" in cli_out
    assert cortheon.__version__ == "2.10.0"
    assert hasattr(cortheon, "SkillForge")
