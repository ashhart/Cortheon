# Changelog

All notable changes to Cortheon are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Streaming Cancellation, Speculative Sandbox Execution & Adaptive Compute (`flash_forge/client.py`, `flash_forge/reason_forge.py`, `flash_forge/engine.py`, `flash_forge/proxy.py`, `flash_forge/cli.py`):**
  - Added SSE streaming (`TensorFoldClient(..., stream=True)`, `--stream` on `cortheon solve` / `cortheon proxy` / `cortheon climb`) with automatic `stream_options` fallback, immediate socket-level cancellation on `asyncio.CancelledError`, and exact `partial_completion_tokens` accounting on cancelled calls.
  - Added speculative background sandbox execution (`--speculative` / `speculative=True`) inside `ReasonForge` (`Stage-1A`, `Stage-1B`, `Wave-2`, `Wave-3`, inline TIR self-repair, and Stage-4 arbiter), launching sandbox verification as soon as a fenced Python block closes while trailing prose still streams (`trace.spec_hits`, `ForgeResult.spec_hits`).
  - Added zero-LLM difficulty-aware adaptive compute allocation (`--adaptive` / `adaptive_compute=True`) that tightens thinking budgets on easy tasks and scales budgets up automatically on competition/hard tasks.
- **Closed-Loop Pareto Hill-Climber (`cortheon climb`, `flash_forge/climb.py`, SDK `cortheon.run_climb`, MCP `cortheon_climb`):**
  - Unifies `FlashForge`, `SkillForge` (`reflect_trace_delta` + `audit_bullet_hygiene`), `flywheel.jsonl`, and `Evolve v2` (`export_weighted_curriculum` + exact McNemar/Wilson stats) into an automated train->mutate->holdout-gate loop with deterministic anti-leakage `train`/`holdout` splits and a built-in `builtin:smoke` suite.
  - Enforces a fail-closed multi-objective Pareto gate (`compare_pareto`) that rejects regressions, rejects noisy churn, and blocks fake token-efficiency wins when `usage_complete_rate < 1.0`, while persisting atomic crash-resumable `climb_ledger.json`, `champion_strategy.json`, PII-scrubbed `flywheel.jsonl`, and `ClimbReceipt` artifacts.

## [2.11.0] - 2026-12-08

### Added
- **First-Class Qwen4 Compatibility (Python & Rust Clients, [#24](https://github.com/ashhart/Cortheon/pull/24) by `@Droptops`):**
  - Detects `qwen4` model IDs as reasoners, maps budgets/efforts strictly to Qwen4's `{xhigh, high, low, off}` effort set (never sending `medium`/`minimal`), avoids poisoning persistent `reasoning_effort`/`chat_template_kwargs` rejection flags on transient effort-value or conflict HTTP 400s, strips conflicting thinking-on `reasoning_effort` on `enable_thinking=false` calls, falls back from empty `reasoning_content: ""` to `reasoning`, and supports Qwen4 `--sampling-json` overrides (`presence_penalty`, `repetition_penalty`, `chat_template_kwargs`).
- **Full ReasonForge v5 Port & Upstream Client Parity in `cortheon-rs` ([#24](https://github.com/ashhart/Cortheon/pull/24) by `@Droptops`):**
  - Ported Stage-1A Fast Pair, inline zero-anchoring TIR self-repair (`--max-pal-repairs`), Stage-1B streaming early-abort, unanchored Wave-2 falsifiers, Wave-3 numeric/deep recovery, the 1-call Executable Verification Arbiter, v5 format/bounds validation, live sandbox package hints, and Rust client parity (exact TensorFold capability keys, loopback no-proxy, `llama.cpp` `reasoning_budget_tokens` with headroom fallback, model alias selection, and `cancelled_calls` in `Stats::snapshot()`).
  - Un-ignored both `reasonforge_v5_solver_parity` and `reasonforge_v5_all_aime_arms_parity` in `rust/tests/solver_parity.rs` (`50/50` Rust tests passing, `0` ignored).

### Fixed
- **Per-Solve Usage Isolation for Concurrent Requests ([#21](https://github.com/ashhart/Cortheon/issues/21), reported by `@DonnieFi`):** Added `contextvars`-scoped `UsageScope` (`TensorFoldClient.usage_scope()`) so concurrent `FlashForge.solve()` / `solve_repo_file()` / proxy requests and all child `asyncio` tasks report isolated per-solve token & call counts while sharing one pooled `TensorFoldClient` and semaphore.
- **Explicit Model Override Matching & Fail-Closed Probing ([#22](https://github.com/ashhart/Cortheon/issues/22), reported by `@DonnieFi`):** `TensorFoldClient.probe()` now matches explicit `model` overrides against exact `/v1/models` `id` first, then advertised `aliases`/`alias`, and raises `RuntimeError` listing available models/aliases instead of silently falling back to `data[0]`. Also exposed `--model` on `cortheon proxy`.
- **Incomplete-Usage Telemetry for Cancelled In-Flight Calls ([#23](https://github.com/ashhart/Cortheon/issues/23), reported by `@DonnieFi`):** Track genuinely cancelled in-flight inference calls (`cancelled_calls`, `usage_complete`, and optional `partial_completion_tokens`) across `TensorFoldClient`, `ReasonForgeTrace`, `ForgeResult`, proxy `x_flash_forge` (OpenAI JSON/SSE + Anthropic), Cockpit records, MCP `cortheon_verify`, and `cortheon-rs`, while keeping semaphore-queued cancellations and unlaunched Stage-1B branches flagged as complete.

## [2.10.0] - 2026-12-03

### Added
- **Polyglot God-Mode Suite (Python + C++20 + C + Rust + Go) (`flash_forge/god_mode.py`, `tests/test_polyglot_god_and_auto.py`):**
  - **Polyglot `PerfForge` (`--lang auto|python|cpp|c|rust|go`):** Compiles & executes native C++20 (`clang++`/`g++ -std=c++20 -O2`), C (`clang`/`gcc -O2`), Rust (`rustc -O`), and Go (`go build`) kernels paired with a compiled harness inside Cortheon's OS sandbox (`macos-seatbelt` / `linux-bwrap`), enforcing identical `EQ_DIGEST` + `BENCH_OUT` across every single trial, rejecting duplicate/non-positive/non-finite `BENCH_MS` or protocol-marker spoofing, and racing 4 compiled systems optimization strategies with inline compiler/mismatch TIR repair.
  - **Polyglot `PruneForge` (Python + C/C++/Rust/Go/JS/TS):** Adds string/comment-aware character-offset brace-block extraction (safely pruning `int dead() { ... }` even when sharing a line with `int live() { ... }`), NUL-delimited `git status --porcelain -z -uall` working-tree snapshotting (preserving deletions and uncommitted tests without polluting the user's repo), symlink/path-traversal refusal, and source-only Phase-2 consolidation gating.
  - **Real-OSS `ChronicleForge` (`--pathspec`):** Uses `git log --no-merges`, filters non-test source diffs, auto-adds `src/` + `.` to `sys.path`, injects compact `HEAD` module/signature context, and requires structured execution evidence (`__FF_CHRONICLE_START__` + real exception/assertion) so checkout/import/sandbox errors can never falsely count as historical regressions.
  - **Hardened `InvariantForge`:** Enforces `_z3_sat_calls >= 1` + real target execution for `REFUTED` and `_z3_add_calls >= 1` + `_z3_unsat_calls >= 1` for `PROVEN`, plus Z3 `m.eval(var, model_completion=True).as_long()` guidance.
- **Unified Autonomous Pipeline (`cortheon auto`, `flash_forge/auto_forge.py`, SDK `run_auto_forge`, MCP `cortheon_auto`):**
  - Chains `SkillForge` JIT discovery → hardware-aware concurrency policy → `RepoForge v2` multi-file patch racing → `cortheon guard` zero-FP diff gate (fail-closed before any downstream stage or file write) → Polyglot `PerfForge`, `PruneForge`, `ChronicleForge`, and Z3 `InvariantForge` in one command.
- **Hardware-Aware Concurrency Routing & Stray Tool-Call Rescue (`flash_forge/hardware.py`, `flash_forge/stray_rescue.py`, adapted with credit from [`Maxrio9/loopcd-cortheon`](https://github.com/Maxrio9/loopcd-cortheon) by `@Maxrio9` and TensorFold Patch 0050 by `@CaryPalmerr`, MIT):**
  - Adds `ScalingCurve`, `ParallelismPolicy`, `infer_hardware_profile`, `build_parallelism_policy`, and `probe_live_scaling` (`--hardware-profile auto|single_gpu|multi_gpu|api`) sizing `PerfForge` and `cortheon auto` streams automatically to avoid saturating single local GPUs.
  - Adds defense-in-depth `rescue_stray_tool_calls` across `TensorFoldClient` and Polyglot God-Mode code extraction (recovering `<tool_call>` blocks, inline tool JSON envelopes, leaked Inkling control tokens, and glued Python while preserving existing fenced blocks and structured JSON replies).
- **Adversarial Security & Soundness Hardening (audited across 3 rounds with `codex-cli 0.169.0`):**
  - Scrubs secret/credential env vars in `_run_shell` (`flash_forge/dev_agent.py`), adds fail-closed `strict_sandbox=True` propagation across MCP `RepoForge v2` / `PruneForge` / `AutoForge`, pins `CORTHEON_URL` and blocks non-loopback unpinned per-call URL overrides across all MCP tools, and enforces a strict bare-runner allowlist + flag denylist on MCP `verify_cmd`.
- **Live Real-OSS + Polyglot C++20 + `cortheon auto` Battle-Test Receipt (`results/god_mode_v210_real_oss_and_polyglot_qwen36_35b.json`, `Qwen3.6-35B-A3B-MLX-4bit`, `macos-seatbelt`, `301.9s` total):**
  - *Real OSS `pypa/packaging@1eb66ee` (`ChronicleForge`):* Dual-proven upstream commit `0efe21aa` (`parent 46167dcd`, `1/5` proven, `0` FP), generated `pytest` suite `PASS` on `HEAD`.
  - *Polyglot C++20 `PerfForge` (`clang++ -std=c++20 -O2`, `N=18,000`):* **`1,799.02×` proven bit-exact speedup** (`37.984ms → 0.021ms`, `4/4` equivalent streams, 5-trial deterministic verification; `algo_drop` `320.24×`, `math_closed_form` `1,799.02×`).
  - *Polyglot C++20 `PruneForge` (`0` LLM calls):* **`30 → 6 SLOC` (`−80.0%`, `−24` lines)** in `2.62s`, safely pruning a same-line dead function while preserving its live neighbor.
  - *Unified `cortheon auto` (`vault_auto`):* **`ok=True`** across all 5 stages (`skill_discover → repo_fix → guard [0 bugs] → prune [−52.2%] → invariants [2 Z3 PROVEN]`) with `single_gpu` hardware policy auto-sizing.

## [2.9.0] - 2026-12-03

### Added
- **Cortheon God-Mode Suite — Four Mechanically-Verified Autonomous Engineering Engines (`flash_forge/god_mode.py`, `tests/test_god_mode.py`, CLI `cortheon god perf|prune|chronicle|invariants`, SDK `cortheon.run_*_forge`, MCP `cortheon_god`):**
  Every engine executes strictly inside Cortheon's OS sandbox (`macos-seatbelt` / `linux-bwrap`) and ephemeral `git worktree`s, refusing unverified claims:
  1. **`PerfForge` (`cortheon god perf`, `run_perf_forge`) — *"Make this 100× faster"*:** Profiles baseline median wall-clock time + `cProfile` hotspots inside the OS sandbox, locks 100% bit-exact behavioral equivalence across deterministic + randomized fuzz cases AND the full benchmark input, and races 4 parallel optimization streams (`algo_drop`, `vectorize_numpy`, `math_closed_form`, `micro_tight`) with inline TIR self-repair, promoting ONLY exact equivalent speedups (`speedup > 1.0x`).
  2. **`PruneForge` (`cortheon god prune`, `run_prune_forge`) — *"Delete half the codebase without breaking anything"*:** Phase 1 (0 LLM calls) runs hierarchical AST delta-debugging (`ddmin`) deleting dead functions/classes + Phase 1b orphaned dead-import sweep (preserving `from __future__ import ...`) inside ephemeral OS-sandboxed worktrees gated on `verify_cmd`; Phase 2 (optional LLM) performs semantic consolidation of live code gated on BOTH `verify_cmd` AND `cortheon guard` adversarial equivalence verification against the Phase-1 snapshot, automatically rolling back Phase 2 if `cortheon guard` proves any live-code regression.
  3. **`ChronicleForge` (`cortheon god chronicle`, `run_chronicle_forge`) — *"Turn every bug we've ever fixed into a property test"*:** Mines `git log` historical bug-fix commits (`parent_sha -> fix_sha`), synthesizes generalized 100-input randomized property tests per fix with inline TIR repair, and dual-proves inside OS-sandboxed detached worktrees that EVERY emitted test **FAILS cleanly on `parent_sha`** (catches the real historical bug) AND **PASSES on `HEAD`**, assembling a ready-to-commit pytest suite.
  4. **`InvariantForge` (`cortheon god invariants`, `run_invariant_forge`, `verify_invariant_z3_sandbox`) — *"Find all implicit invariants, formally prove them or find counterexamples"*:** Discovers implicit invariants and encodes each in **Z3 SMT** inside the OS sandbox with mechanical anti-cheat instrumentation on `z3.Solver.check` / `z3.Optimize.check` and live target callables: `PROVEN` requires genuine `z3.unsat`, and `REFUTED` requires `z3.sat` PLUS concrete execution confirmation against the real Python target (`verified_against_real_code=True`, zero-FP enforcement), with inline Z3 TIR self-repair.
  - **Live 4-Engine End-to-End Receipt (`results/god_mode_live_proof_qwen36_35b.json`, `Qwen3.6-35B-A3B-MLX-4bit`, `macos-seatbelt`, `289.5s` total):**
    - *`PerfForge`:* **`385.03×`** bit-exact speedup on `subarray_sum_k` (`65.86ms → 0.17ms`, `11.6s`) and **`257.52×`** bit-exact speedup on `range_sum_queries` (`40.77ms → 0.16ms`, `9.6s`), `4/4` equivalent streams each.
    - *`PruneForge`:* **`85 → 40 SLOC` (`−52.94%`, `−45 lines`)**, `verify_ok=True`; live `cortheon guard` caught `2` subtle regressions in Phase-2 LLM consolidation and cleanly rolled back to the verified Phase-1 AST+dead-import prune (`0` regressions in applied tree).
    - *`ChronicleForge`:* **`3/4` dual-proven** generalized property tests (`FAIL on buggy parent` + `PASS on HEAD`), assembled pytest suite `PASS` on `HEAD` (`49.5s`).
    - *`InvariantForge`:* **`3 PROVEN` (`z3_unsat`: conservation, idempotency, coupon bounds) + `1 REFUTED` (`z3_sat_exec_confirmed`, `verified_real=True`: concrete counterexample `transfer_cents(0, -1, 0) -> (0, -1)`) + `1 UNPROVEN` (`0` false positives)** (`63.0s`).

## [2.8.0] - 2026-12-03

### Added
- **`SkillForge` — Unified Card-Free JIT Environment Discovery, ACE Self-Curating Playbook & GEPA Pareto Gate (`flash_forge/skill_forge.py`, `tests/test_skill_forge.py`):**
  - Lets local models **bypass static hand-authored prompt cards (`_skill/cards/*.md`)** and discover live ground-truth APIs, toolchains, AST symbol graphs, and curated recipes themselves inside Cortheon's OS sandbox (`macos-seatbelt` / `linux-bwrap`):
    1. **Just-In-Time Active Environment Discovery (`discover_environment`, `extract_ast_callgraph`, `run_active_repl_probe`):** Sub-second OS-sandboxed Python introspection (`inspect.signature`, `dir()`, `__doc__`, installed package versions), polyglot compiler/toolchain detection, Python + C/C++ header AST call-graph extraction, read-only local `llms.txt` / `AGENTS.md` / `CLAUDE.md` / `README.md` discovery, and optional model-directed Active REPL probing (`--active-probe`).
    2. **ACE Self-Curating Playbook (`PlaybookStore`, `reflect_trace_delta`):** Atomic JSON playbook (`~/.cortheon/playbook.json` + repo-local `.cortheon/playbook.json`) updated via incremental `ADD` / `REFINE` / `PRUNE` deltas from raw execution traces — never rewriting from scratch, with deterministic hygiene guards (blocking platitudes, memorized task answers, oversized rules, and PII), token-Jaccard deduplication (`>=0.55`), token-budgeted Pareto retrieval (`<=4` active bullets, `<=360` tokens), and live helpful/harmful outcome attribution with automatic eviction of degrading rules.
    3. **GEPA Pareto Replay Gate (`pareto_gate_bullet`, `ReplayBank`):** Replays candidate playbook bullets against real stored sandbox failures and promotes to `status="active"` strictly on Pareto improvement (`wins >= 1`, `regressions == 0`), keeping un-verified `probation` bullets out of default inference prompts.
  - Wired across `ReasonForge`, `CodeForge v9`, `RepoForge v2`, `FlashForge` (`ForgeConfig.card_free`, `enable_skill_forge`, `active_repl_probe`), CLI (`cortheon solve --card-free --active-probe`, `cortheon skills list|discover|prune`), Python SDK (`cortheon.SkillForge`, etc.), and native MCP (`cortheon_discover` tool + `card_free` param on `cortheon_verify`).
  - **Live Card-Free vs Static Cards Ablation Receipt (`results/skillforge_card_free_ablation_qwen25_7b.json`, `Qwen2.5-7B-Instruct-4bit`, `macos-seatbelt`):**
    - *Zero-Prior Unfamiliar API Discovery (`chronoforge`, `n=16`):* `vanilla_blind` `5/16 (31.3%)` & `static_cards_only` `5/16 (31.3%)` → **`skillforge_card_free` `14/16 (87.5%)`** (`+10/−1`, exact McNemar **`p = 0.0117*`**; pure JIT discovery without un-gated probation bullets reached **`15/16 = 93.8%`**, `+10/−0`, **`p = 0.00195**`** — motivating strict `active`-only default retrieval).
    - *Official `EleutherAI/hendrycks_math` Level 3–5 (`n=30` held-out):* `static_cards` `16/30 (53.3%)` (`3.83` calls, `12.83s`) → **100% Card-Free `skillforge_card_free` `20/30 (66.7%)`** (`2.87` calls, `8.10s` — **`1.58×` faster**, `+13.3 pts`, `+7/−3`, `p = 0.3438`).
    - *Pooled Card-Free vs Static Cards (`n=46`):* **`21/46 (45.7%) → 34/46 (73.9%)` (`+28.3 pts`, paired `+17 / −4`, exact McNemar `p = 0.0072**`)** with zero hand-authored static cards.

## [2.7.0] - 2026-12-03

### Added
- **`RepoForge v2` — OS-Sandboxed Streaming Multi-File Repo Racing & TIR Self-Repair (`flash_forge/dev_agent.py`, `flash_forge/repo_index.py`, `tests/test_repo_forge_v2.py`):**
  - Upgrades multi-file repository patching (`cortheon dev`, `run_repo_forge` / `RepoForgeResult`) with OS-sandboxed ephemeral `git worktree` verification (`macos-seatbelt` / `linux-bwrap`), polyglot source slicing (`.py`, `.c`/`.h`/`.cpp`/`.hpp`, `.f90`, `.rs`, `.go`, `.ts`/`.js`), streaming `asyncio.wait(FIRST_COMPLETED)` Wave-1 racing with early-abort once `>=2` warning-clean green worktrees pass, budgeted inline Wave-1 & Wave-2 compiler/test TIR self-repair, non-regressive clean-diff hygiene ranking (`check_python_hygiene` + compiler warnings), universal `on_event` streaming, `enable_thinking` toggle for generic `mlx-lm`/OpenAI backends, and structured `repair_trajectories` logging.
  - Hardens `flash_forge/repo_index.py` with relative-indentation-preserving unique `<<<SEARCH>>>` matching, whitespace-tolerant delimiters, and safe markdown-header fenced-block fallback (with path-traversal refusal).
  - **Live 6-Task Multi-File Polyglot Receipt (`results/repoforge_v2_multifile_qwen36_35b.json`):** Across 4 Python + 2 C++20 `-Wall -Wextra -Werror` multi-file git repos (graded by hidden test suites, `6/6` planted controls verified) on `Qwen3.6-35B-A3B-MLX-4bit` (`enable_thinking=False`), `RepoForge v2` tripled single-shot pass rate from **`1/6 (16.7%)` → `3/6 (50.0%)` (`+33.3 pts`, zero regressions `+2/−0`, directional `p = 0.5000`)**, with `3/3` warning-clean winners, `4` early-aborted slots, and `6` TIR repairs. *(Honest small-model boundary: on 4-bit 7B `Qwen2.5-7B-Instruct-4bit`, both Vanilla and RepoForge v2 scored `0/6` on 5–6-file hidden suites.)*
- **Sandboxed Lean 4 Formal Proof Verifier (`flash_forge/lean_verify.py`, `mode="lean"`, `tests/test_lean_verify.py`):**
  - Adds deterministic Lean 4 prompt routing (`flash_forge/router.py`), OS-sandboxed `lean` / `lake env lean` kernel verification (`flash_forge/engine.py`, `cortheon solve --mode lean`, MCP `cortheon_verify(mode="lean")`, `cortheon doctor` optional `lean4` probe), comment-aware zero-cheat auditing (rejecting `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, `@[extern`), verbatim theorem/lemma signature locking, parallel tactic racing with early-abort on the first clean kernel-checked proof, and compiler-feedback TIR tactic repair emitting `repair_trajectories`.
- **200-Task Zero-Leakage Pure Self-Play `Cortheon Evolve v2` Dual-Regime Win (`results/official_math_evolve2_scale200_qwen25_7b.json`):**
  - Scaled oracle-free pure self-play on official `EleutherAI/hendrycks_math` Level 3–5 (`counting_and_probability` + `number_theory`, `200` disjoint train / `50` locked test, `0` ID/text overlap, `0` teacher model, `0` oracle labels during harvest): harvested `148/200 (74.0%)` mechanically verified `>=2`-PAL tasks + `16` verified multi-turn TIR repairs (`188` train / `16` valid rows, `dropped_leakage=0`).
  - **Causal Over-Training vs. Early-Stopping Ablation & Dual-Regime Gate (`Qwen2.5-7B-Instruct-4bit`):**
    - *Gen-1a (`118` iters, over-trained past `iter=25` `val_loss` min `0.084 → 0.104`, TIES `sha256: 6a3bbe05`, `168/735` tensors fused):* `pal_b1` dipped `27/50 → 25/50` (`+4/−6`), `reasonforge_w1` held `33/50 → 33/50` (`+3/−3`) → automatically **`REJECTED`** by `cortheon evolve` (`composite = −43.0`).
    - *Gen-1b (`25` iters, val-loss early-stopped `0.245 → 0.084 / 0.086`, TIES `sha256: 76581a52`, `168/735` tensors fused):* lifted **BOTH** `pal_b1` (`27/50 → 29/50`, `54.0% → 58.0%`, `+4/−2`) **AND** `reasonforge_w1` (`33/50 → 35/50`, `66.0% → 70.0%`, `+3/−1`, `27%` faster `558.1s → 408.0s`) → **`ACCEPTED`** by `cortheon evolve`'s dual-regime gate!
    - **Full End-to-End Stack (`Gen-0 pal_b1` → `Gen-1b reasonforge_w1`):** **`27/50 (54.0%) → 35/50 (70.0%)` (`+16.0 pts`, paired `+10 / −2`, exact McNemar `p = 0.0386*`)**; pooled runtime consensus lift across all 3 checkpoints (`n=150`): **`81/150 (54.0%) → 101/150 (67.3%)` (`+26 / −6`, `p = 0.000535***`)**.
  - Added `arms[arm]["results"]` schema support to `load_outcomes_from_eval_json` (`flash_forge/evolve.py`).
- **PyPI Packaging Metadata & OIDC Publishing Checklist (`pyproject.toml`, `PUBLISH_PYPI.md`):** Added complete PyPI classifiers, keywords, license, author, and project URLs verified cleanly via `pyproject-build` + `twine check`, alongside a 30-second PyPI OIDC Trusted Publisher activation guide.

## [2.6.1] - 2026-12-03

### Fixed
- **Fail-Closed `mode="think"` & `ForgeResult.verified` Propagation (`flash_forge/engine.py`, `tests/test_guard_and_mcp.py`):** Explicitly propagates `bool(ttrace.quant_verified)` into `ForgeResult.verified` for `mode="think"` (matching the `"done"` completion event) and changes `ForgeResult.verified`'s default from `True` to `False` (fail-closed), so MCP `cortheon_verify` callers no longer receive `verified: true` when a `think` quantitative check failed or was skipped.
- **Polyglot Code-Block Fence Tag in `FlashForge.solve` (`flash_forge/engine.py`):** Formats compiled `CodeForge v9` answers with `trace.target_language` (e.g. `cpp`, `rust`, `fortran`, `c`, `go`) instead of hardcoding `python`.

## [2.6.0] - 2026-12-01

### Added
- **CodeForge v9 — Polyglot Compiler-Feedback + Warning-Clean ("Tests + Clean") TIR Gate & Smart Brute-Fuzz (`flash_forge/code_forge.py`, `tests/test_code_forge_v9.py`):**
  - Adds first-class OS-sandboxed compiled-language support for **C, C++20, Fortran (including OpenMP), Rust, and Go** (`detect_target_language`, `_solve_compiled_code`) compiling with strict warning/sanitizer flags (`-Wall -Wextra -Wpedantic`, `-fsanitize=address,undefined` with graceful fallback, `gfortran`/`ifx`, `rustc -O`, `go build` + `go vet`), feeding exact compiler errors, warning lines, sanitizer traps, and sample diffs back into inline TIR self-repair.
  - Adds a zero-dependency **Python Static Hygiene Gate** (`check_python_hygiene`) catching `SyntaxWarning`, bare `except:`, mutable default args, wildcard imports, duplicate dict keys, and tuple assertions with strictly non-regressive clean-code tiebreaking and optional surgical clean-up (`max_clean_repairs=1`, 0% pass-rate regression guarantee).
  - Adds **Smart-Triggered Sound Brute-Fuzzing** (`brute_fuzz_mode="smart"`) and **Budgeted Wave-1 Inline TIR Repair** (`max_wave1_repairs_total=2`) to cut redundant calls on easy unanimous multi-sample problems while keeping zero-regression counterexample protection on fragile/thin-sample/Wave-2 tasks.
  - Emits structured multi-turn `repair_trajectories` across both `CodeForge v9` and `ReasonForge v5` (`flash_forge/reason_forge.py`).
  - **Live Polyglot C++20 `"Tests + Clean"` & Evolve v2 Receipt (`results/official_cpp20_codeforge_v9_evolve2_qwen25_7b.json`):** Across 20 held-out C++20 tasks on `Qwen2.5-7B-Instruct-4bit` (`clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -fsanitize=address,undefined`, hidden judge tests), `CodeForge v9` lifted `vanilla_b1` from `7/20 → 10/20` (`35% → 50%`, `+15.0 pts` Tests + Clean, `9/20 → 12/20` Passes Tests), beating compute-matched `blind_retry_b2` (`8/20 = 40%` Clean / `10/20` Tests) by `+10.0 pts`; pooled across Base + Gen-1 (`n=40`), `CodeForge v9` achieved `17/40 → 24/40` Passes Tests (`+8/−1`, exact McNemar `p = 0.039*`) and `13/40 → 19/40` Tests + Clean (`+7/−1`).
- **Cortheon Evolve v2 — Multi-Turn Repair-Trajectory Curriculum, Verified `mlx_lm.fuse` & Dual-Regime CLI Gate (`flash_forge/evolve.py`, `flash_forge/cli.py`, `tests/test_evolve.py`):**
  - Adds `RepairTrajectory`, `export_repair_trajectories_jsonl`, and `cortheon evolve --repair-trajectories --exclude-ids-from <eval.json> --clean-only` exporting 4-tier weighted (`3.5×` counterexample repair, `3.0×` disagreement rescue, `2.5×` compiler/clean TIR repair, `1.0×` fast distill), PII-scrubbed, zero-leakage multi-turn chat JSONL for `mlx-lm --mask-prompt` / TRL.
  - Adds `fuse_mlx_adapter()` (`cortheon evolve --fuse-base-model --fuse-adapter --fuse-out`) mechanically asserting `changed_tensors > 0` post-fuse so inference servers can never silently bypass LoRA adapters.
  - Adds `--gate-verified-arm` to `cortheon evolve` for distinct single-shot + runtime-verified dual-regime McNemar gating (verified live: caught a silent overfit on 16-task C++20 training despite a `63%` val-loss drop `0.317 → 0.116`, rolling back automatically with `composite=-41.25`).
- **First-Class C, C++, Fortran, OpenMP, and MPI Support in `cortheon guard` & `tools` (PR `#18` by `@BonkusCheemus`):** Adds native OS-sandboxed compiled reproducers and syntax checks (`gcc`/`clang`/`g++`/`clang++`/`gfortran`/`ifx`/`mpicc`/`mpicxx`/`mpif90`/`mpirun`, OpenMP & MPI flags) in `flash_forge/guard.py` and `flash_forge/tools.py`.
- **`llama.cpp` Native Per-Request `reasoning_budget_tokens` (PR `#13` by `@DonnieFi`, closes `#10`):** Sends `reasoning_budget_tokens` to `llama-server` (`owned_by == "llamacpp"`) with graceful 400/422 fallback and adds `gemma-4` / `bonsai` to `_REASONING_MODEL_ID_RE`.
- **Optional Rust ReasonForge CLI (PR `#7` by `@Droptops`):** Adds an optional Rust orchestrator (`rust/`) with early-stop AIME voting, per-slot progress streaming, and CI parity + bubblewrap isolation checks.

### Fixed
- **Loopback Proxy Bypass (PR `#12` by `@DonnieFi`, closes `#9`):** `localhost`, IPv4 loopback, and IPv6 loopback (`[::1]`) bypass `HTTP_PROXY` / `HTTPS_PROXY` in `flash_forge/client.py` and `flash_forge/proxy.py`, while remote upstreams still trust environment proxies.
- **Non-Dict `/v1/models` `capabilities` Probe Crash (PR `#11` by `@ivanfioravanti`):** Guards list/non-dict `capabilities`, `reasoning`, `supported_efforts`, and `meta` in `TensorFoldClient.probe()` and tightens TensorFold native detection to TensorFold-specific keys.
- **Unverified `mode="fast"` Reporting & MCP Contract (PRs `#14` & `#15` by `@JordiPosthumus`):** Sets `verified=False` for single-pass `mode="fast"` results in `flash_forge/engine.py` and clarifies `cortheon_verify`'s single-question verbatim falsifier contract in `flash_forge/mcp_server.py`.
- **`diff_probe` Isolation & Tempdir Normalization (PR `#16` by `@Mikehutu`):** Runs `diff_probe()` inside a fresh `.sb_dp` subdirectory pinned under the sandbox root so coarse filesystem timestamps and test artifacts never mask `__created_files__`.

## [2.5.0] - 2026-11-28

### Added
- **CodeForge v8 — Inline Wave-1 TIR Self-Repair & Sound-Oracle Brute-Force Differential Fuzzer (`flash_forge/code_forge.py`, `tests/test_code_forge_v8.py`):**
  - Adds inline Wave-1 Executable TIR Self-Repair (`max_code_repairs=1`) feeding exact failing public-sample diffs back into the failing branch in-place without discarding sound algorithms.
  - Adds Stage-3.5 Sound-Oracle Brute-Force Differential Fuzzer & Minimal Counterexample TIR Repair (`enable_brute_fuzz=True`): synthesizes an independent `solve_brute(inp)` + `gen_tests()`, **strictly gated on 100% pass of verbatim official public samples** (0% false positives), promotes correct siblings or discovers the minimal proven counterexample `(inp, expected, got)` to repair subtle boundary/algorithm bugs (`v8_ce_surgical` / `v8_ce_rewrite`).
  - **Official 32/32 LiveCodeBench v6 Hard Receipt (`results/official_lcb_v6_hard_codeforge_v8_glm53.json`):** Reached **`23/32 (71.9%)`** `[54.6, 84.4]` on `GLM-5.3-Flash-TFQ3`, beating Vanilla (`12/32`) by **`+34.4 pts` with ZERO REGRESSIONS (`+11 / −0`, exact McNemar `p = 0.000977***`)**, beating `CodeForge v6` (`16/32`) by **`+21.9 pts` (`+8/−1`, `p = 0.039*`)**, eliminating `v7`'s lone regression (`abc394_f` → AC 43/43), and rescuing live hidden-test bugs via `v8_ce_rewrite` on `abc393_e` and `abc398_d` (AC 43/43 each). *(Honest compute tradeoff vs `v7`: `8.28` vs `6.19` avg calls and `244.9s` vs `165.3s` avg wall for zero-regression brute-force counterexample protection.)*
- **First Live End-to-End Zero-Leakage `Cortheon Evolve` Closed-Loop LoRA Receipt (`results/official_aime2025_evolve_qwen25_7b.json`):**
  - Harvested `38/40` oracle-free `>=2`-PAL verified Python scripts from disjoint Gauntlet-I + Gauntlet-II Math+Logic (`0%` AIME overlap; `disagreement_rescue: 3` @ `3×`, `crash_rescue: 17` @ `2×`, `fast_distill: 18` @ `1×` → `51` weighted train + `7` valid rows), trained dual-seed `mlx-lm` LoRA adapters on `Qwen2.5-7B-Instruct-4bit` (`50` iters, `11.53M` params, val loss `1.076 → 0.777 / 0.707`), merged via `cortheon evolve --merge-adapters` pure-NumPy TIES sign-consensus (`224` tensors, `sha256: c4c0f5b4`), and direct-fused `336/735` 4-bit tensors.
  - On held-out 30/30 `MathArena/aime_2025` (`temp=0.0`), **`vanilla_b1`** rose **`0/30 → 3/30 (+10.0 pts, +3/−0, ACCEPTED by the McNemar gate; directional at n=30, p=0.2500)`** demonstrating zero-shot prose transfer from disjoint Python-verified traces, while **`pal_b1`** stayed flat at **`2/30 → 2/30 (+1/−1, p=1.0000)`** and was cleanly **`REJECTED`** by Cortheon Evolve's non-regression gate.
- **Independent 30/30 `ReasonForge v5` AIME 2025 Replication:** Re-running full 30/30 `MathArena/aime_2025` on `GLM-5.3-Flash-TFQ3` with the empty-zero fast-exit sentinel guard replicated `25/30 (83.3%)` on the exact same 25/30 problems (`0` flips, `115.9s` avg, `8.13` calls).

### Fixed
- **Pi Print-Mode `/cortheon` Extension Guard (PR `#8` by `@frankekn`):** Added `ctx.hasUI` guards around `ctx.ui.*` calls in the generated Pi `/cortheon` extension (`flash_forge/install_commands.py`) so invoking `/cortheon` in non-interactive Pi print mode (`pi -p`) no longer crashes.

## [2.4.0] - 2026-11-28

### Added
- **ReasonForge v5 — Fast Pair, Zero-Anchoring Executable TIR Self-Repair & 50-Digit Numerical Wave 2/3 (`flash_forge/reason_forge.py`):**
  - **2-Call Fast Pair Stage 1A (`pal_exact` + `pal_skeptic`)** with full Stage-1B completion (`pal_alt_z3` + `analytical`) whenever Stage 1A does not reach consensus, plus streaming early-abort across Wave 1, Wave 2, and Wave 3.
  - **Zero-Anchoring Executable TIR Self-Repair (`max_pal_repairs=1`, `2` in Wave-3 0-PAL rescue):** Feeds a failing script's *own* sanitized stdout/stderr/format-gate rejection back into a fast surgical debug turn (`tb=450`) without ever leaking other slots' answers—rescuing 1-line typos, missing-package imports, timeouts, and out-of-range answers in-place.
  - **Dynamic Sandbox Package Awareness, Bounded-Range Format Gate & Empty-Zero Sentinel Guard:** Probes installed scientific packages at load time (preventing `ModuleNotFoundError: scipy/shapely`), enforces prompt-stated integer/remainder bounds, rejects rambling prose dumps in `extract_answer_from_prose`, and prevents `sum([]) == 0` empty-search false consensus on non-remainder problems.
  - **Strictly Unanchored Wave-2/Wave-3 Numerical Verification + 1-Call Executable Arbiter:** Unlocks 50-digit `mpmath`/`numpy` coordinate/optimization/radical-snap verification on nonlinear Olympiad problems and replaces 3-call blind text `pairwise_vote` with a 1-call `reason_exec_arbiter` (with TIR repair).
  - **Official 30/30 AIME 2025 Benchmark Receipt (`results/official_aime2025_reasonforge_v5_glm53.json`):** New all-time `GLM-5.3-Flash-TFQ3` record of **`25/30 (83.3%)`** `[66.4, 92.7]` at **`107.8s` avg (`1.63×` faster than `v2`'s `175.8s`)**, beating `vanilla_b1` and `Maj@4` by **`+30.0 pts` (`+10/−1`, `p = 0.0117*`)**, beating `cortheon_w1` with **zero regressions (`+6/−0`, `p = 0.0313*`)**, and beating `Maj@8` by **`+20.0 pts` (`+8/−2`)** at lower wall time (`107.8s` vs `110.0s`) and fewer calls (`7.67` vs `8.00`).
- **Cortheon Evolve — Oracle-Free Closed-Loop Self-Improvement (`flash_forge/evolve.py`, `cortheon evolve`):**
  - 3-tier execution-verified contrastive curriculum weighting (`disagreement_rescue=3.0`, `crash_rescue=2.0`, `fast_distill=1.0`, unverified dropped), exact self-contained dual-regime McNemar promotion/rollback gate (`single_shot` + `verified` + `anchor`), pure-NumPy shape-verified TIES sign-consensus `.npz` adapter merging with SHA-256 audit, and persistent `EvolutionLedger`.

### Fixed
- **Linux CI Cold Go Compilation Timeout (`flash_forge/guard.py`):** Added `GOMAXPROCS=1` and a `45s` floor in `_run_go_reproducer_in_sandbox` so multi-core cold Go stdlib compilation never exhausts thread-summed `RLIMIT_CPU` on GitHub Actions runners.

## [2.3.1] - 2026-11-27

### Added
- **Live MCP Progress & Task/Sandbox Cancellation (`#6`, reported by `@JordiPosthumus`):** `cortheon mcp` now reads `_meta.progressToken` and streams strictly increasing `notifications/progress` events from Cortheon's universal `on_event` hooks across `cortheon_verify`, `cortheon_guard`, and `cortheon_spec_verify`. Stdio `tools/call` runs in tracked concurrent `asyncio.Task`s scoped via `sandbox_scope()` so `notifications/cancelled` and closed client stdout pipes cancel in-flight verifications immediately and SIGKILL orphaned sandbox subprocess groups.
- **`--model` Flag on `cortheon solve` (PR `#4` by `@JordiPosthumus`):** Passes explicit model ID overrides through `ForgeConfig.model` for multi-model backends (LM Studio, vLLM).
- **Published 32/32 `CodeForge v7` LiveCodeBench v6 Hard & 30/30 AIME 2025 `SpecVerify` Receipts:** Committed PII-scrubbed `results/official_lcb_v6_hard_ablation_glm53.json` (`12/32 → 23/32 = 71.9%`, `+34.4 pts`, `p = 0.0034**`, `+5/−0` vs `best4_sample`, `+7/−0` vs `CodeForge v6` at `2.75×` fewer calls) and `results/official_aime2025_spec_verify_inkling_glm53.json` (`20/30`, `9/9 = 100.0%` drafter precision, `30%` zero-verifier bypass).

### Security
- **Agent-Harness Home Directory Sandbox Hardening (PR `#3` by `@JordiPosthumus`):** Added `~/.dsh`, `~/.claude`, `~/.codex`, and `~/.cursor` to macOS Seatbelt `sensitive_dirs` with regression tests preventing credential and transcript exfiltration.

### Fixed
- **Lazy FastAPI/Uvicorn Web Surface Loading (PR `#5` by `@JordiPosthumus`):** Deferred `fastapi`/`uvicorn` imports in `flash_forge/cli.py` and `cortheon/__init__.py` (via PEP 562 `__getattr__`) so minimal installs without the web stack still run `cortheon mcp` and `cortheon solve`, while keeping `fastapi`/`uvicorn` in default dependencies so Quick Start `cortheon proxy` continues to work out of the box.
- **Always-On Reasoning Model Fast-Route Recovery (`flash_forge/client.py`):** Added `reasoning_optional=False` handling (e.g. `inkling-2-mini`) so `enable_thinking=False` caps thinking budget/effort and adapts cleanly without thinking starvation.
- **SARIF `informationUri` & Cold CI Timeout Polish:** Pointed SARIF `informationUri` to `https://github.com/ashhart/Cortheon` and raised `clang -fsyntax-only` syntax-check timeout from `8s` to `25s` in `flash_forge/tools.py`.

## [2.3.0] - 2026-11-27

### Added
- **Live Web Cockpit (`/ui`) & Real-Time SSE Event Bus (`flash_forge/cockpit.py`):** Mounted directly onto `cortheon proxy` (`http://127.0.0.1:18652/ui`) — zero external CDNs, dark terminal-scientific UI streaming live parallel slot races, early-aborts, death-spiral rescues, SpecVerify savings, proven diff bugs, recent runs, and 1-click PII-scrubbed DPO JSONL export (`/v1/cortheon/flywheel/export`).
- **Polyglot `cortheon guard`, SARIF 2.1.0 & Git Hook Installer (`cortheon install-hooks`):** Auto-detects Python, Node.js/TypeScript, Go, and Shell diffs and executes adversarial reproducers inside the OS sandbox (`macos-seatbelt` / `linux-bwrap`), exports GitHub Code Scanning SARIF 2.1.0 (`--sarif`) for native PR inline diff annotations, and non-destructively installs/uninstalls `.git/hooks/pre-push` guard hooks.
- **Universal Live `on_event` Streaming:** Added fault-isolated per-slot `on_event` callbacks across `ReasonForge`, `SpecVerify`, `CodeForge v7`, and `cortheon guard`, powering both terminal progress (`flash_forge/progress.py`), OpenAI proxy SSE comment heartbeats, and the Live Web Cockpit.

## [2.2.0] - 2026-11-27

### Added
- **CodeForge v7 Streaming Sample-First Wave 1 & TLE Runtime Ranking:** Runs sample-test verification as Wave-1 candidates stream in, supports early-abort once sample-verified consensus is reached, and ranks passing candidates by measured execution runtime to reject TLE-prone solutions before Wave-2 escalation.
- **One-Command MCP Auto-Installer (`cortheon install-mcp`):** Automatically registers Cortheon's native stdio MCP server across **Claude Code**, **Cursor**, **OpenCode**, **Codex**, and **Windsurf**.
- **Live Flywheel DPO Auto-Harvesting (`--record-flywheel`):** Opt-in live recording of PII-scrubbed, mechanically verified rescue traces into the local DPO/SFT flywheel store during normal runs.
- **Live Per-Slot Progress Streaming (`flash_forge/progress.py`):** Zero-dependency, thread-safe, `NO_COLOR`-aware terminal renderer (`LiveProgressReporter`) mirroring TensorFold Native's per-slot trace (`start`, `slot_done`, `early_abort`, `wave2_start`, `drafter_accepted`, `escalated`, `bug_proven`, `done`), plus safe SSE comment heartbeat framing (`format_sse_comment`) and `make_progress_callback`.
- **CLI Version Flag (`cortheon --version`):** Reports the installed Cortheon package version for diagnostics and release verification.
- **Automated Release Packaging Workflow (`.github/workflows/release.yml`):** Tag-triggered (`v*`) and `workflow_dispatch` GitHub Actions pipeline that gates releases on the offline `pytest` suite, builds sdist and wheel distributions, validates metadata via `twine check`, smoke-tests `cortheon --version` and `cortheon --help` from the built wheel, publishes GitHub Releases with `dist/*` artifacts, and supports optional OIDC PyPI publishing gated on `vars.PUBLISH_TO_PYPI == 'true'`.

## [2.1.0] - 2026-11-27

### Added
- **`SpecVerify` (`cortheon spec`):** Speculative execution-verification engine that drafts parallel Python/SymPy/Z3 scripts on a tiny fast local model (2B–9B) inside the OS sandbox, accepts immediately on distinct-solver consensus with zero verifier calls, and escalates to the larger verifier model only on falsification (with `bench/run_spec_verify_ablation.py`).
- **Zero-False-Positive Proof-Carrying Diff Breaker (`cortheon guard`):** Spawns clean-context adversarial bug-hunters in isolated ephemeral `git worktree`s + OS sandbox, refuses prose-only reviews, reports findings only when backed by an executed failing Python reproducer (classified against `HEAD` as regression vs. pre-existing vs. new-code), and supports verified `--auto-fix` patch racing.
- **Zero-Dependency Stdio MCP Server (`cortheon mcp`):** JSON-RPC 2.0 Model Context Protocol server exposing `cortheon_verify`, `cortheon_guard`, `cortheon_spec_verify`, and `cortheon_doctor` with zero external MCP dependencies.
- **Self-Play Verification Flywheel (`cortheon export-dpo` / `cortheon export-sft`):** Harvests mechanically verified `(rejected, chosen)` hard-negative flips from benchmark results and live traces into deduplicated, PII-scrubbed JSONL datasets for local `mlx-lm` / `TRL` LoRA fine-tuning, plus CodeForge v6.1 fast unanimous Wave-1 exit.
- **Local Diagnostics (`cortheon doctor`):** 2-second environment probe checking the OS sandbox backend, Python/SymPy/Z3 solver stack, installed coding harnesses, backend capabilities, and live fast-route throughput, alongside FastAPI lifespan proxy updates and `llama.cpp`/Nemotron backend polish.
- **Compute-Matched 6-Arm AIME 2025 Ablation & LiveCodeBench Runner Upgrades:** Complete 30/30 `Maj@4` and `Maj@8` prose voting baselines vs. `pal_b1`, `cortheon_w1`, and `cortheon_full` (`results/official_aime2025_ablation_glm53.json`), plus Best-of-4 baseline, per-problem token logging, and sharding in the LiveCodeBench runner.

### Fixed
- **Generic OpenAI Reasoning-Model Headroom (PR `#2` by `@SelfHostedSI`):** Added automatic reasoning-model token headroom, `enable_thinking=False` routing, and scratchpad commit recovery across generic OpenAI-compatible backends (`oMLX`, `vLLM`, `llama.cpp`, `Ollama`).
- **Linux x86_64 CI `wilson_ci` Boundary Clamp:** Fixed floating-point clamp at exact `0.0` / `1.0` proportions in `bench/stats.py` on Linux x86_64 and made the SpecVerify ablation unit test self-contained for fresh-clone CI.

## [2.0.0] - 2026-11-26

### Added
- **Initial Cortheon v2 Runtime:** Execution-verified parallel consensus runtime for frozen local models featuring `ReasonForge` (parallel Python/SymPy/Z3 with Wave-1 streaming early-abort, hardened arbitrary-precision rational equivalence, and conditional Wave-2 falsification), `CodeForge` (parallel coding race, brute-force differential fuzzer, trace/mutation checks, and adversarial red-teaming), and `ThinkForge` (open-ended technical council), plus experimental `ReplicaAgent` and `DevForge`.
- **Default OS-Level Sandbox (`flash_forge/sandbox.py`):** Enabled `macos-seatbelt` (`sandbox-exec`) on macOS and `linux-bwrap` (`bubblewrap`) on Linux by default to block network sockets, outside-tempdir writes, and sensitive credential reads (`~/.ssh`, `~/.aws`, `~/.gnupg`, etc.), paired with POSIX rlimits and hard execution timeouts (`SECURITY.md`).
- **All-Harness `/cortheon` Installer (`cortheon install-commands`):** One-command installation of the `/cortheon` slash command and tool integration across **OMP**, **Pi**, **OpenCode**, **Claude Code**, **Cursor**, and **Codex**.
- **Live Side-by-Side Racing (`cortheon duel` & `cortheon showdown`):** Real-time Vanilla (`B=1`) vs. Cortheon (`B=4` early-abort) terminal racer and 60-second showcase presets (`CHALLENGE_PROMPTS.md`).
- **Universal Drop-In Proxy (`cortheon proxy`) & Automatic Death-Spiral Rescue:** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) proxy with transparent tool-turn passthrough and automatic `B=3` graveyard backtracking when agentic tool loops stall.
- **Fresh-Clone Reproducibility & Statistics (`bench/fetch_datasets.py`, `bench/stats.py`):** Official dataset fetcher, exact McNemar p-values, Wilson confidence intervals, and full benchmark ledger (`BENCHMARKS.md`, `GETTING_STARTED.md`).

[2.6.1]: https://github.com/ashhart/Cortheon/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/ashhart/Cortheon/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/ashhart/Cortheon/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/ashhart/Cortheon/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/ashhart/Cortheon/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/ashhart/Cortheon/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/ashhart/Cortheon/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/ashhart/Cortheon/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/ashhart/Cortheon/releases/tag/v2.0.0
