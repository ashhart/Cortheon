# Cortheon v2 — Complete Benchmark Ledger & Reproduction Guide

Every result in this ledger is backed by per-problem, PII-scrubbed JSON files in [`results/`](results/) (indexed in [`results/summary.json`](results/summary.json)).

## Methodology & Fairness Controls

- **100% Frozen Local Quantized Weights:** Every score below ran exclusively on local Apple Silicon hardware (Mac Studio M5 Ultra and Mac Studio M3 Ultra) using TensorFold — **zero fine-tuning, zero LoRA/weight updates, and zero cloud solver models**.
- **Strict Apples-to-Apples Arms:**
  - **Vanilla:** Single-stream generation against the exact same local endpoint with `thinking_budget=1500`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `seed=42`, `loop_guard=True`.
  - **Cortheon v2:** `enable_memory=False` (cold start, zero cross-problem memory leakage), `force_mode=None` (live automatic task routing), `num_streams=4`.
- **Three Independent Model Families Tested:**
  1. `deepseek-v4.1-flash-1017` (non-grammar, soft-effort server)
  2. `glm-5.3-flash-tfq3` (3-bit TFQ3 MoE + MTP drafter)
  3. `qwen3.8-flash-next-tfq3` (3-bit TFQ3 MoE with structured grammar)

---

## 1. Compute-Matched 6-Arm Ablation on Full Official `MathArena/aime_2025` (30/30, `GLM-5.3-Flash-TFQ3`)

Per-problem token-, call-, and latency-logged ablation across all 30 official AIME 2025 problems ([`results/official_aime2025_ablation_glm53.json`](results/official_aime2025_ablation_glm53.json), zero timeouts, all 8/8 streams completed on every `Maj@8` problem):

| Arm | Accuracy `k/30` `[95% Wilson CI]` | Avg Wall | Avg Calls | Avg Total Tok | Avg Reason Tok | McNemar `p` vs `vanilla_b1` | McNemar `p` vs `maj4_prose` | McNemar `p` vs `maj8_prose` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_b1` | `16/30` (**53.3%**) `[36.1, 69.8]` | `45.4s` | `1.00` | `2,781` | `1,002` | — | `1.0000` | `0.4531` |
| `maj4_prose` | `16/30` (**53.3%**) `[36.1, 69.8]` | `75.2s` | `4.00` | `6,504` | `1,821` | `1.0000` | — | `0.3750` |
| `maj8_prose` | `19/30` (**63.3%**) `[45.5, 78.1]` | `110.0s` | `8.00` | `13,314` | `3,760` | `0.4531` | `0.3750` | — |
| `pal_b1` | `8/30` (**26.7%**) `[14.2, 44.5]` | `19.4s` | `1.00` | `1,425` | `196` | `0.0386*` | `0.0215*` | `0.0034**` |
| **`cortheon_w1`** | `19/30` (**63.3%**) `[45.5, 78.1]` | **`63.4s`** | `4.07` | **`6,547`** | `1,013` | `0.5078` | `0.4531` | `1.0000` |
| **`cortheon_full`** *(effort=low)* | `21/30` (**70.0%**) `[52.1, 83.3]` | `147.9s` | `6.23` | `14,396` | `2,592` | `0.2266` | `0.2266` | `0.7744` |
| **`cortheon_full`** *(v2 default `tb=700/950`)* | `24/30` (**80.0%**) `[62.7, 90.5]` | `175.8s` | `7.20` | `13,700` | — | `0.0386*` | `0.0574` | `0.1797` |
| **`reasonforge_v5`** *(Fast Pair + TIR Self-Repair)* | **`25/30` (`83.3%`)** `[66.4, 92.7]` | **`107.8s`** | **`7.67`** | `15,721` | `2,759` | **`0.0117*`** | **`0.0117*`** | `0.1094` |

- `cortheon_w1` matches `Maj@8` (`19/30`) at **0.49× tokens** (`6,547` vs `13,314`) and **1.74× faster wall time** (`63.4s` vs `110.0s`), while outperforming same-token `Maj@4` (`6,504` tok) by `+10.0` points.
- **`ReasonForge v5`** ([`results/official_aime2025_reasonforge_v5_glm53.json`](results/official_aime2025_reasonforge_v5_glm53.json)) combines a 2-call Stage-1A fast pair (`pal_exact` + `pal_skeptic`, clearing easy problems in `2.4–12.2s`), zero-anchoring inline **Executable TIR Self-Repair** (fixing syntax/import/range errors in-place without leaking other branches' answers), dynamic sandbox package awareness, bounded-range format gating, and strictly unanchored 50-digit `mpmath`/`numpy` Wave-2/Wave-3 verification: reaching **`25/30 (83.3%)`** at **`107.8s` avg (`1.63×` faster than `v2`'s `175.8s`)**, beating `vanilla_b1` and `Maj@4` by **`+30.0 pts` (`+10/−1`, `p = 0.0117*`)**, beating `cortheon_w1` with **zero regressions (`+6/−0`, `p = 0.0313*`)**, and beating `Maj@8` by **`+20.0 pts` (`+8/−2`)** at faster wall-clock (`107.8s` vs `110.0s`) and fewer calls (`7.67` vs `8.00`). An independent 30/30 replication with the empty-zero fast-exit sentinel guard reproduced **`25/30 (83.3%)`** identically on all 30/30 problems (`0` problem flips, `115.9s` avg, `8.13` calls).

### 1b. Live 30/30 `SpecVerify` Ablation on Official `MathArena/aime_2025` (`inkling-2-mini` → `glm-5.3-flash-tfq3`)

First end-to-end live Speculative Execution-Verification run pairing a ~10× smaller local drafter (`inkling-2-mini`, 18.8 GiB BF16) with `glm-5.3-flash-tfq3` as the big verifier across all 30 official AIME 2025 problems ([`results/official_aime2025_spec_verify_inkling_glm53.json`](results/official_aime2025_spec_verify_inkling_glm53.json)):

| Arm | Accuracy `k/30` `[95% Wilson CI]` | Drafter Accept *(Precision)* | Avg Big Calls *(vs `Maj@8` / `cortheon_full`)* | Avg Big Tok *(vs `Maj@8` / `cortheon_full`)* | Avg Drafter Tok | Avg Wall |
|---|---:|---:|---:|---:|---:|---:|
| **`spec_verify`** | **`20/30` (`66.7%`)** `[48.8, 80.8]` | **`9/30 (30.0%)`** *(`9/9 = 100.0%`)* | **`4.57`** *(`−42.9%` / `−26.7%`)* | **`11,879`** *(`−10.8%` / `−17.5%`)* | `6,243` | `253.4s` *(`110.0s` on accept)* |

- **Zero-FP mechanical gate:** All `9/9` problems accepted by the smaller drafter (`AIME25_01`, `03`, `04`, `06`, `08`, `16`, `17`, `22`, `26`) matched ground truth with `0` big-model calls/tokens (`100.0%` precision); `21/30` escalated cleanly (`11/21` solved).
- **Honest speed note:** Because `inkling-2-mini` ran BF16 looped weights at ~10 tok/s (vs `glm-5.3-flash-tfq3`'s ~48 tok/s), wall-clock latency was slower than direct big-model execution (`253.4s` vs `147.9s`), even while big-model calls dropped `26.7%` vs `cortheon_full` (`effort=low`) and `42.9%` vs `Maj@8`. Pairing `SpecVerify` with a quantized 50–100+ tok/s drafter (or a metered cloud verifier) yields both cost and wall-clock reductions.

### 1c. Live Zero-Leakage `Cortheon Evolve` Closed-Loop LoRA Cycle (`Qwen2.5-7B-Instruct-4bit`, Official `MathArena/aime_2025`)

End-to-end weight-evolution proof on Apple Silicon Metal GPU ([`results/official_aime2025_evolve_qwen25_7b.json`](results/official_aime2025_evolve_qwen25_7b.json)) with **0% train/eval overlap**: harvested `38/40` oracle-free `>=2`-PAL verified Python scripts from disjoint Gauntlet-I + Gauntlet-II Math+Logic (`3×` disagreement rescues: `3`, `2×` crash rescues: `17`, `1×` fast distill: `18` → `51` weighted train + `7` valid rows), trained dual-seed `mlx-lm 0.32.2` LoRA adapters (`50` iters, `16` layers, rank `8`, `11.53M` params, `--mask-prompt`, val loss `1.076 → 0.777` seed 42 / `0.707` seed 1337 @ iter 25), merged via `cortheon evolve --merge-adapters` pure-NumPy TIES sign-consensus (`224` tensors, `trim_density=0.7`, `sha256: c4c0f5b4`), direct-fused `336/735` 4-bit tensors, and evaluated deterministically (`temp=0.0`) on held-out 30/30 `MathArena/aime_2025`:

| Held-Out AIME 2025 Arm | Gen-0 Base `k/30` `[95% CI]` | Gen-1 TIES Soup `k/30` `[95% CI]` | Delta | Paired (`+fix / −brk`) | Exact McNemar `p` | `cortheon evolve` Gate Verdict |
|---|---:|---:|---:|:---:|---:|---|
| `vanilla_b1` *(zero-shot prose, no sandbox)* | `0/30 (0.0%)` `[0.0, 11.4]` | **`3/30 (10.0%)`** `[3.5, 25.6]` | **`+10.0 pts`** | **`+3 / −0`** | `0.2500` *(directional)* | **`ACCEPTED`** (`net +3 >= +1`) |
| `pal_b1` *(single-shot Python PAL)* | `2/30 (6.7%)` `[1.9, 21.3]` | `2/30 (6.7%)` `[1.9, 21.3]` | `+0.0 pts` | `+1 / −1` | `1.0000` | **`REJECTED`** (`net +0 < +1`) |

- **Honest interpretation:** Training strictly on `38` execution-verified Python scripts from a disjoint benchmark transferred zero-shot into pure prose AIME reasoning (`0/30 → 3/30`, `+3/−0` on `AIME25_06`, `17`, `19`; directional at `n=30`, `p=0.2500`), while `pal_b1` showed no net lift (`+1/−1`) and was automatically blocked by Cortheon Evolve's non-regression gate—proving both sides of the closed loop live.

### 1d. Live 200-Task Zero-Leakage Pure Self-Play `Cortheon Evolve v2` Dual-Regime Win (`Qwen2.5-7B-Instruct-4bit`, Official `EleutherAI/hendrycks_math` Level 3–5)

Scaled `Cortheon Evolve v2` to **200 strictly disjoint official `train` problems** (`100` `counting_and_probability` + `100` `number_theory`, Level 3–5) evaluated on **50 locked official `test` problems** (`0` ID overlap, `0` text overlap, `dropped_leakage=0`, **zero teacher model**, **zero oracle labels during harvest** — [`results/official_math_evolve2_scale200_qwen25_7b.json`](results/official_math_evolve2_scale200_qwen25_7b.json)). Oracle-free `ReasonForge` harvested `148/200 (74.0%)` mechanically verified `>=2`-PAL tasks (`26` high-leverage `2×` slot-0 rescues + `122` `1×` fast distills) plus `16` verified multi-turn TIR repair trajectories (`188` train / `16` valid rows), trained dual-seed `mlx-lm 0.32.2` LoRA (`seed=42, 1337`, `--mask-prompt`, `8` layers, `5.77M` params), TIES-merged (`112` tensors, `trim_density=0.7`), and direct-fused (`168/735` tensors changed):

| Checkpoint & Training Regime | `pal_b1` *(Single-Shot)* `[95% CI]` | `reasonforge_w1` *(Verified Stack)* `[95% CI]` | Total Eval Wall | Paired vs Gen-0 (`single` / `verified`) | `cortheon evolve` Dual-Regime Gate |
|---|---:|---:|---:|---|---|
| **Gen-0 Base** (`Qwen2.5-7B-Instruct-4bit`) | `27/50 (54.0%)` `[40.4, 67.0]` | `33/50 (66.0%)` `[52.2, 77.6]` | `558.1s` | Baseline (`rf` lift `+8/−2`, `p=0.109`) | Baseline |
| **Gen-1a Over-Trained** (`118` iters, `val 0.084→0.104`, `sha256: 6a3bbe05`) | `25/50 (50.0%)` `[36.6, 63.4]` | `33/50 (66.0%)` `[52.2, 77.6]` | `413.1s` | `+4/−6` (`p=0.754`) / `+3/−3` (`p=1.00`) | **`REJECTED`** (`composite = −43.0`) |
| **Gen-1b Val Early-Stopped** (`25` iters, `val 0.245→0.084/0.086`, `sha256: 76581a52`) | **`29/50 (58.0%)`** `[44.2, 70.6]` | **`35/50 (70.0%)`** `[56.3, 80.9]` | **`408.0s`** *(`1.37×` faster!)* | **`+4/−2`** (`p=0.688`) / **`+3/−1`** (`p=0.625`) | **`ACCEPTED`** (both regimes `+4.0 pts`) |

- **Statistically Significant Full-Stack Lift (`Gen-0 pal_b1` → `Gen-1b reasonforge_w1`):** Combining weight evolution (`+4.0 pts`) + runtime verification (`+12.0 pts` stacked cleanly on Gen-1b) lifted accuracy from **`27/50 (54.0%)` → `35/50 (70.0%)` (`+16.0 pts`, paired `+10 / −2`, exact McNemar `p = 0.0386*`)** while cutting wall time `27%` (`558.1s → 408.0s`).
- **Pooled Runtime Consensus Lift (`n=150` across Gen-0 + Gen-1a + Gen-1b):** `81/150 (54.0%) → 101/150 (67.3%)` (**`+26 / −6`, exact McNemar `p = 0.000535***`**).
- **Honest Scientific Caveat:** Individual weight-only deltas on `n=50` (`+4/−2`, `p=0.688` single-shot; `+3/−1`, `p=0.625` verified) are directional rather than individually `p < 0.05` significant, while the combined weight + runtime stack reaches `p = 0.0386*`; stopping strictly at the `valid.jsonl` loss minimum (`iter=25`) proved decisive vs. over-training past it (`iter=118`, caught & rolled back by the gate).

### 1e. Live `SkillForge` Card-Free JIT Discovery + ACE/GEPA Playbook vs. Static Hand-Authored Cards (`Qwen2.5-7B-Instruct-4bit`)

Direct paired A/B testing whether **100% Card-Free `SkillForge`** (zero static `_skill/cards/*.md`, zero static exemplars — relying purely on live OS-sandboxed JIT API/environment introspection + ACE/GEPA self-curated playbook) can replace hand-maintained static cards ([`results/skillforge_card_free_ablation_qwen25_7b.json`](results/skillforge_card_free_ablation_qwen25_7b.json)):

| Suite (`Qwen2.5-7B-Instruct-4bit`, `macos-seatbelt`) | `static_cards` *(Hand-Written Cards)* `[95% CI]` | **`skillforge_card_free`** *(0 Static Cards)* `[95% CI]` | Delta | Paired (`+fix / −brk`) | Exact McNemar `p` | Avg Calls / Wall (Static → Card-Free) |
|---|---:|---:|---:|:---:|---:|---:|
| **Zero-Prior Unfamiliar API (`chronoforge`, `n=16`)** *(Vanilla: `5/16`)* | `5/16 (31.3%)` `[14.2, 55.6]` | **`14/16 (87.5%)`** `[64.0, 96.5]` *(pure JIT: `15/16 = 93.8%`)* | **`+56.3 pts`** | **`+10 / −1`** *(JIT: `+10/−0`)* | **`0.0117*`** *(`0.00195**`)* | `2.00 → 1.88` calls |
| **Official `EleutherAI/hendrycks_math` L3–5 (`n=30` held-out)** | `16/30 (53.3%)` `[36.1, 69.8]` | **`20/30 (66.7%)`** `[48.8, 80.8]` | **`+13.3 pts`** | `+7 / −3` | `0.3438` *(ns)* | `3.83 → 2.87` calls · **`12.8s → 8.1s` (`1.58×` faster!)** |
| **Pooled Card-Free vs. Static Cards (`n=46`)** | **`21/46 (45.7%)`** | **`34/46 (73.9%)`** | **`+28.3 pts`** | **`+17 / −4`** | **`0.0072**`** | Fewer calls & faster |

- **Empirical Context-Rot & Pareto-Gate Proof:** On official MATH Level 3–5, dropping static prompt cards + exemplars for lean live sandbox discovery improved accuracy by `+13.3 pts` while cutting calls `25%` (`3.83 → 2.87`) and speeding up wall time `1.58×` (`12.83s → 8.10s`). On unfamiliar `chronoforge` APIs, live un-gated 7B `probation` bullets introduced 1 slip (`CF05`, `15/16 → 14/16`), directly validating `PlaybookStore`'s default `include_probation=False` strict GEPA Pareto-active gate.

### 1f. Live End-to-End Proof of All Four `God-Mode` Engines (`Qwen3.6-35B-A3B-MLX-4bit`, `macos-seatbelt`)

Complete live proof of all four autonomous verification engines in [`results/god_mode_live_proof_qwen36_35b.json`](results/god_mode_live_proof_qwen36_35b.json) (`Qwen3.6-35B-A3B-MLX-4bit` via `mlx_lm.server`, `289.5s` total wall time, `macos-seatbelt` OS sandbox):

| God-Mode Engine | Benchmark Target | Verified Outcome | Mechanical Gate & Proof Details | Wall |
|---|---|---|---|---:|
| **`PerfForge`** (`cortheon god perf`) | `subarray_sum_k` (`O(N²)` baseline, `N=3,000`) | **`385.03×` speedup** (`65.86ms → 0.17ms`) | `4/4` bit-exact equivalent streams (15 eq cases + bench output), 5-trial median | `11.6s` |
| **`PerfForge`** (`cortheon god perf`) | `range_sum_queries` (`O(Q·N)` baseline, `N=3.5k, Q=2.5k`) | **`257.52×` speedup** (`40.77ms → 0.16ms`) | `4/4` bit-exact equivalent streams (10 eq cases + bench output), 5-trial median | `9.6s` |
| **`PruneForge`** (`cortheon god prune --guard`) | Multi-file `ledger_app` (`85` SLOC + `pytest`) | **`−52.94%` SLOC** (`85 → 40`, `−45` lines) | `pytest` green; live `cortheon guard` caught `2` Phase-2 LLM regressions & rolled back cleanly to Phase-1 | `155.4s` |
| **`ChronicleForge`** (`cortheon god chronicle`) | `billing_history` (`4` historical bug-fix commits) | **`3/4` dual-proven** property tests | Every emitted test **FAILED on buggy parent** + **PASSED on HEAD**; generated `pytest` suite passed on `HEAD` | `49.5s` |
| **`InvariantForge`** (`cortheon god invariants`) | `escrow_math` (`4` financial/cap functions) | **`3 PROVEN` + `1 REFUTED`** (`1` unproven) | `3` `z3_unsat` theorems + `1` `z3_sat_exec_confirmed` counterexample (`transfer_cents(0,-1,0)->(0,-1)`, `0` FP) | `63.0s` |

### 1g. Live `v2.10.0` Battle-Test: Real OSS (`pypa/packaging`), Polyglot C++20 & Unified `cortheon auto` (`Qwen3.6-35B-A3B-MLX-4bit`)

Live end-to-end validation of Polyglot God-Mode (compiled C++20), real-world open-source git mining (`pypa/packaging`), and the unified `cortheon auto` pipeline with `hardware.py` (`single_gpu` policy) + `stray_rescue.py` adapted from [`Maxrio9/loopcd-cortheon`](https://github.com/Maxrio9/loopcd-cortheon) ([`results/god_mode_v210_real_oss_and_polyglot_qwen36_35b.json`](results/god_mode_v210_real_oss_and_polyglot_qwen36_35b.json), `301.9s` total, `macos-seatbelt`):

| Engine / Pipeline | Target | Verified Outcome | Mechanical Gate & Proof Details | Wall |
|---|---|---|---|---:|
| **Real OSS `ChronicleForge`** | **`pypa/packaging@1eb66ee`** (`src/packaging`, `5` commits) | **`1/5` dual-proven** (`0efe21aa`, `0` FP) | Failed cleanly on PyPA parent `46167dcd` + generated `pytest` suite PASSED on PyPA `HEAD` | `119.9s` |
| **Polyglot C++20 `PerfForge`** | `count_subarrays_sum` (`clang++ -std=c++20 -O2`, `N=18,000`) | **`1,799.02×` speedup** (`37.984ms → 0.021ms`) | `4/4` bit-exact equivalent streams (`EQ_DIGEST` + `BENCH_OUT` identical across all 5 trials) | `30.1s` |
| **Polyglot C++20 `PruneForge`** | `cpp20_engine` (`clang++ -std=c++20 -O2 -Wall -Wextra`) | **`−80.0%` SLOC** (`30 → 6`, `−24` lines) | `0` LLM calls; char-span `ddmin` deleted same-line dead function while keeping live neighbor | `2.6s` |
| **Unified `cortheon auto`** | `vault_auto` (5 chained stages, `single_gpu` policy) | **`ok=True` (5/5 stages)** | `skill_discover` → `repo_fix` → `guard (0 bugs)` → `prune (−52.2%)` → `invariants (2 Z3 PROVEN)` | `148.8s` |

---

## 2. Compute-Matched `CodeForge v7` & `v8` Ablation on Official `LiveCodeBench v6 Hard` (32/32 Paired ABC Hard, `GLM-5.3-Flash-TFQ3`)

Every arm ran **oracle-free** on the exact same 32 official AtCoder ABC Hard problems (`abc387_f`–`abc398_d`, ~42 hidden judge tests each) with exact per-problem token, call, and latency logging ([`results/official_lcb_v6_hard_ablation_glm53.json`](results/official_lcb_v6_hard_ablation_glm53.json), [`results/official_lcb_v6_hard_codeforge_v8_glm53.json`](results/official_lcb_v6_hard_codeforge_v8_glm53.json)):

| Arm | Accuracy `k/32` `[95% Wilson CI]` | Avg Wall | Avg Calls | Avg Total Tok | McNemar `p` vs `vanilla` | McNemar `p` vs `codeforge_v7` |
|---|---:|---:|---:|---:|---:|---:|
| `vanilla` *(B=1, `tb=1500`)* | `12/32` (**37.5%**) `[22.9, 54.8]` | `74.9s` | `1.00` | `5,770` | — | **`0.0034**`** (`+12/−1`) |
| `codeforge_v6` *(prior architecture)* | `16/32` (**50.0%**) `[33.6, 66.4]` | `272.4s` | `17.00` | `41,936` | `0.3438` (`+7/−3`) | **`0.0156*`** (`+7/−0`) |
| `best4_sample` *(B=4 public-sample)* | `18/32` (**56.2%**) `[39.3, 71.8]` | `112.4s` | `3.81` | `11,398` | `0.1796` (`+10/−4`) | `0.0625` (`+5/−0`) |
| **`codeforge_v7`** *(sample-first + early-abort + TLE rank)* | **`23/32` (`71.9%`)** `[54.6, 84.4]` | **`165.3s`** | **`6.19`** | **`18,563`** | **`0.0034**`** (`+12/−1`) | — |
| **`codeforge_v8`** *(+ inline TIR repair + sound brute-force fuzzer)* | **`23/32` (`71.9%`)** `[54.6, 84.4]` | `244.9s` | `8.28` | `25,158` | **`0.00098***`** (**`+11/−0`**) | `1.0000` (`+1/−1`) |

- **`CodeForge v7`** strictly dominates both `CodeForge v6` (`+7/−0`, `p=0.0156*`) and compute-matched `best4_sample` (`+5/−0`, `p=0.0625`) with zero regressions, while cutting LLM calls **`2.75×`** (`17.00 → 6.19`), total tokens **`2.26×`** (`41,936 → 18,563`), and wall time **`1.65×`** (`272.4s → 165.3s`) compared to v6.
- **`CodeForge v8`** adds inline Wave-1 TIR sample-diff self-repair plus Stage-3.5 sound-oracle brute-force differential fuzzing (gated strictly on 100% pass of verbatim official public samples for 0% false positives), eliminating `v7`'s lone regression (`abc394_f` → AC 43/43) to achieve **ZERO REGRESSIONS vs Vanilla (`+11/−0`, exact McNemar `p = 0.000977***`)** and rescuing hidden-test bugs live via `v8_ce_rewrite` on `abc393_e` and `abc398_d` (AC 43/43 each), at an honest `+2.09` call / `+79.6s` wall tradeoff relative to `v7`.
- On a separate 20-problem AtCoder ARC Hard slice (`GLM-5.3-Flash-TFQ3`), ultra-hard ARC tasks remained challenging for 3-bit local weights (`0/20 → 2/20` pre-v7).

### 2b. Live Polyglot C++20 `"Tests + Clean"` (`CodeForge v9`) & `Cortheon Evolve v2` Rollback Guard (`Qwen2.5-7B-Instruct-4bit`)

20 locked held-out C++20 systems/algorithms tasks (`EV01..EV20`, 0% overlap with 20 disjoint train tasks `TR01..TR20`) graded on hidden judge tests under strict `clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -fsanitize=address,undefined` ([`results/official_cpp20_codeforge_v9_evolve2_qwen25_7b.json`](results/official_cpp20_codeforge_v9_evolve2_qwen25_7b.json)):

| Model Checkpoint & Arm | Passes Tests `k/20` `[95% CI]` | **Tests + Clean (`0` warns, `0` UB)** `[95% CI]` | Avg Calls | Avg Wall | Paired vs `vanilla_b1` (Tests / Clean) |
|---|---:|---:|---:|---:|---|
| Base `vanilla_b1` | `9/20 (45.0%)` `[25.8, 65.8]` | `7/20 (35.0%)` `[18.1, 56.7]` | `1.00` | `3.7s` | Baseline |
| Base `blind_retry_b2` *(zero compiler feedback)* | `10/20 (50.0%)` `[29.9, 70.1]` | `8/20 (40.0%)` `[21.9, 61.3]` | `2.00` | `7.7s` | `+5.0 pts` / `+5.0 pts` |
| **Base `codeforge_v9`** *(compiler + warning-clean TIR)* | **`12/20 (60.0%)`** `[38.7, 78.1]` | **`10/20 (50.0%)`** `[29.9, 70.1]` | `3.80` | `16.6s` | **`+15.0 pts`** (`+4/−1`) / **`+15.0 pts`** (`+4/−1`) |
| Gen-1 Fused `vanilla_b1` *(16-task LoRA)* | `8/20 (40.0%)` `[21.9, 61.3]` | `6/20 (30.0%)` `[14.6, 51.9]` | `1.00` | `3.4s` | Gen-1 gate: **`REJECTED`** (`+1/−2`) |
| **Gen-1 Fused `codeforge_v9`** | **`12/20 (60.0%)`** `[38.7, 78.1]` | **`9/20 (45.0%)`** `[25.8, 65.8]` | `3.65` | `12.0s` | **`+20.0 pts`** (`+4/−0`) / **`+15.0 pts`** (`+3/−0`) |
| **Pooled `codeforge_v9` vs `vanilla_b1` (`n=40`)** | **`17/40 → 24/40 (60.0%)`** | **`13/40 → 19/40 (47.5%)`** | `3.73` | `14.3s` | **`+8/−1` (`p=0.0391*`)** / **`+7/−1` (`p=0.0703`)** |

- **Honest Evolve v2 Rollback Proof:** Although dual-seed `mlx-lm` LoRA validation loss plunged `63%` (`0.317 → 0.116`, direct-fused `336/735` tensors, `sha256: 678a4db4`), training on only `16` unique tasks overfit slightly on held-out tasks (`−1` single-shot, `−1` verified). Running `cortheon evolve --gate-arm vanilla_b1 --gate-verified-arm codeforge_v9` caught the silent overfit immediately and **automatically rolled back (`REJECTED`, `composite = −41.25`)**.

---

## 3. Official Untouched External Benchmarks (200 Paired Runs Across 3 Model Families)

> **Statistical honesty:** Math gains on full AIME 2025 (`51/90 → 72/90`, `+24/−3`, exact McNemar `p = 4.92e-05`) and `CodeForge v7` on 32-problem LiveCodeBench v6 ABC Hard (`12/32 → 23/32`, `+12/−1`, `p = 0.0034**`) are statistically significant individually. Earlier pre-v7 10–30-task BigCodeBench-Hard and 20-task LCB slices below remain positive but underpowered per individual run (`p = 0.45–1.0`). Recompute all committed stats directly with `python -m bench.stats --dir results`.

| Benchmark | Split & Judge | Model Family | Vanilla | **Cortheon v2** | Delta | Paired (`+fix/−brk`, Exact McNemar `p`) | Avg Wall (V → C) | Result JSONs |
|---|---|---|---:|---:|---:|---|---:|---|
| **`MathArena/aime_2025`** | All 30/30 official problems; exact integer match | `DeepSeek-V4.1-Flash-1017` | 20/30 (66.7%) | **27/30 (90.0%)** | **+23.3 pts** | `+9 / −2` (`p=0.0654`) | `113.7s → 117.6s` | [vanilla](results/official_aime2025_deepseek_vanilla.json) · [cortheon](results/official_aime2025_deepseek_cortheon.json) |
| **`MathArena/aime_2025`** | All 30/30 official problems; exact integer match | `GLM-5.3-Flash-TFQ3` | 15/30 (50.0%) | **24/30 (80.0%)** | **+30.0 pts** *(+60% rel)* | `+10 / −1` (**`p=0.0117*`**) | `125.5s → 175.8s` | [vanilla](results/official_aime2025_glm53_vanilla.json) · [cortheon](results/official_aime2025_glm53_cortheon.json) |
| **`MathArena/aime_2025`** | All 30/30 official problems; exact integer match | `Qwen3.8-Flash-Next-TFQ3` | 16/30 (53.3%) | **21/30 (70.0%)** | **+16.7 pts** | `+5 / −0` (`p=0.0625`) | `69.2s → 80.5s` | [vanilla](results/official_aime2025_qwen38_vanilla.json) · [cortheon](results/official_aime2025_qwen38_cortheon.json) |
| **`LiveCodeBench v6 Hard`** | 20 AtCoder F/G hard problems (~43 judge tests each; **oracle-free**) | `DeepSeek-V4.1-Flash-1017` | 11/20 (55.0%) | 13/20 (65.0%) | +10.0 pts | `+2 / −0` (`p=0.5000`, ns) | `73.6s → 201.2s` | [vanilla](results/official_lcb_v6_hard_deepseek_vanilla.json) · [cortheon](results/official_lcb_v6_hard_deepseek_cortheon.json) |
| **`LiveCodeBench v6 Hard`** | 20 AtCoder F/G hard problems (~43 judge tests each; **oracle-free**) | `GLM-5.3-Flash-TFQ3` | 8/20 (40.0%) | 11/20 (55.0%) | +15.0 pts | `+5 / −2` (`p=0.4531`, ns) | `124.7s → 249.1s` | [vanilla](results/official_lcb_v6_hard_glm53_vanilla.json) · [cortheon](results/official_lcb_v6_hard_glm53_cortheon.json) |
| **`bigcode/bigcodebench-hard v0.1.4`** | 30/148 macOS-verified tasks (`complete_prompt`; **oracle-free**) | `DeepSeek-V4.1-Flash-1017` | 10/30 (33.3%) | 11/30 (36.7%) | +3.3 pts | `+2 / −1` (`p=1.0000`, ns) | `44.4s → 118.2s` | [vanilla](results/official_bcb_hard_complete_deepseek_vanilla.json) · [cortheon](results/official_bcb_hard_complete_deepseek_cortheon.json) |
| **`bigcode/bigcodebench-hard v0.1.4`** | 30/148 macOS-verified tasks (`instruct_prompt`; **oracle-free**) | `Qwen3.8-Flash-Next-TFQ3` | 6/30 (20.0%) | 8/30 (26.7%) | +6.7 pts | `+3 / −1` (`p=0.6250`, ns) | `57.9s → 85.5s` | [vanilla](results/official_bcb_hard_instruct_qwen38_vanilla.json) · [cortheon](results/official_bcb_hard_instruct_qwen38_cortheon.json) |
| **`bigcode/bigcodebench-hard v0.1.4`** | 10/148 Acid slice (`complete_prompt`, `CodeForge v5.1`; **oracle-free**) | `GLM-5.3-Flash-TFQ3` | 1/10 (10.0%) | 2/10 (20.0%) | +10.0 pts | `+1 / −0` (`p=1.0000`, ns) | `17.2s → 45.9s` | [vanilla](results/official_bcb_hard_acid10_glm53_vanilla.json) · [cortheon](results/official_bcb_hard_acid10_glm53_cortheon.json) |
| **Pooled Official Math (90 runs)** | **All 3 Model Families** | **DeepSeek + GLM-5.3 + Qwen** | **51/90 (56.7%)** | **72/90 (80.0%)** | **+23.3 pts** | **`+24 / −3` (`p=4.92e-05***`)** | — | [`results/summary.json`](results/summary.json) |
| **Pooled Official Code Slices (110 runs)** | **All 3 Model Families** | **DeepSeek + GLM-5.3 + Qwen** | **36/110 (32.7%)** | **45/110 (40.9%)** | **+8.2 pts** | **`+13 / −4` (`p=0.0490*`)** | — | [`results/summary.json`](results/summary.json) |

### Wave-1 PAL Consensus Calibration on Official `MathArena/aime_2025`

Whenever Cortheon's Wave-1 executable Python/SymPy/Z3 scripts reached consensus (fast-exiting without Wave 2):

- `DeepSeek-V4.1-Flash-1017`: **`19 / 19 (100.0%)`**
- `Qwen3.8-Flash-Next-TFQ3`: **`18 / 18 (100.0%)`**
- `GLM-5.3-Flash-TFQ3`: **`13 / 14 (92.9%)`**
- **Combined 3-Model-Family Wave-1 Calibration:** **`50 / 51 (98.0%)`**

---

## 4. Author-Authored Development & Open-Ended Suites *(Not Held-Out External Benchmarks)*

> **Honest negative result on pure open-ended prose:** In a 12-task compute-matched internal ablation of open-ended engineering/security/systems prose prompts (`GLM-5.3-Flash-TFQ3`), `vanilla_b1` scored `10/12 (83.3%)`, `Maj@4` prose self-consistency scored `11/12 (91.7%)`, and multi-stage adversarial prose falsification scored `9/12 (75.0%)` at `16.4k` tokens. We reverted that experimental prose-falsification layer rather than shipping a regression — verification gains require executable or formal invariants, not extra prose critique.

### 3a. Open-Ended Systems, Physics & Security 10 (`bench/open_ended_bench.py`)

10 natural-language principal-engineer architecture, capacity-physics, distributed-quorum, and security audit prompts — **no test suite, no `ANSWER:` tag, completely oracle-free at solve time** — evaluated objectively on exact quantitative bounds and hard physics/security trap detection on `GLM-5.3-Flash-TFQ3`:

| Arm | Pass Rate | Routing Accuracy (`mode=think`) | Executable Python Verification (`quant_verified`) | Avg Wall Time | Result JSON |
|---|---:|---:|---:|---:|---|
| **Vanilla** (`tb=1500`) | 9/10 (90.0%) *(missed `OE09` 10Gbps shuffle physics)* | — | 0/10 (0%) | `111.4s` | [vanilla](results/open_ended_10_glm53_vanilla.json) |
| **Cortheon `ThinkForge`** | **9/10 (90.0%)** *(flipped `OE09` to PASS)* | **10/10 (100%)** | **10/10 (100%)** | **`83.5s` (25% faster!)** | [cortheon](results/open_ended_10_glm53_cortheon.json) |

---

### 3b. 100-Task Multi-Domain Frontier Gauntlets *(Development Set, `Qwen3.8-Flash-Next-TFQ3`)*

100 hand-engineered hard & nightmare tasks across 5 domains (`math`, `logic`, `algo`, `debug`, `sys/sec`), including **20 planted buggy starter controls** mechanically verified failing before running (`bench/run_gauntlet50.py`, `bench/run_gauntlet2.py`):

| Suite | Track Breakdown (Cortheon) | Vanilla (`tb=1500`) | Cortheon Pass-1 | **Cortheon Final** | Delta | Result JSONs |
|---|---|---:|---:|---:|---:|---|
| **Gauntlet-I (Hard 50)** | Math `10/10` · Logic `10/10` · Algo `10/10` · Debug `10/10` · Sys/Sec `10/10` | 25/50 (50.0%) | 46/50 (92.0%) | **50/50 (100.0%)** | **+50.0 pts** | [vanilla](results/gauntlet1_hard50_qwen38_vanilla.json) · [cortheon](results/gauntlet1_hard50_qwen38_cortheon.json) |
| **Gauntlet-II (Nightmare 50)** | Math `10/10` · Logic `10/10` · Debug `10/10` · Sys/Sec `9/10` · Algo `8/10` | 19/50 (38.0%) | 45/50 (90.0%) | **47/50 (94.0%)** | **+56.0 pts** | [vanilla](results/gauntlet2_nightmare50_qwen38_vanilla.json) · [cortheon](results/gauntlet2_nightmare50_qwen38_cortheon.json) |
| **Combined 100-Task Total** | **Math `20/20` · Logic `20/20` · Debug `20/20` · Sys/Sec `19/20` · Algo `18/20`** | **44/100 (44.0%)** | **91/100 (91.0%)** | **97/100 (97.0%)** | **+53.0 pts** | — |

---

## 5. Autonomous Engineering, Multi-File Repo & Live Showdown Benchmarks

- **Autonomous Proving Ground (`bench/replica_proving_ground.py`, `ReplicaAgent` vs `VanillaReAct` on identical frozen `Qwen3.8-Flash-Next-TFQ3` weights):**
  - `PG1` Greenfield Crash-Safe CRC32 WAL KV Database (`minidb/`): Vanilla `FAIL (18 turns)` → **Cortheon `PASS 4/4 in 8 turns`** (`5/5` independent referee tests passed).
  - `PG2` Vague 3-Incident Production Debug (8-file async job queue): Vanilla `FAIL (18 turns)` → **Cortheon `PASS 3/3`**.
  - `PG3` 100k+ LOC Read-Only Zig/Metal Codebase Audit: Vanilla `FAIL (0 valid cites)` → **Cortheon `PASS (33 disk-verified cites, 0 hallucinations)`**.
  - `PG4` ARM64 NEON 4-Bit Affine GEMV Kernel (`clang -O3` exactness + benchmark): Vanilla `FAIL (never compiled)` → **Cortheon `PASS — 8.52× verified speedup (2.188ms → 0.257ms), max_err = 6.1e-5`**.
- **Frontier-Killer 16 (`bench/run_ab.py`, 3-Arm Ablation on `Qwen3.8-Flash-Next-TFQ3`):** Vanilla default `6/16 (37.5%)` · Vanilla `tb=1500` `7/16 (43.8%)` → **Cortheon `16/16 (100.0%)`**.
- **Multi-File `RepoForge v2` Polyglot Suite (4 Python + 2 C++20 `-Wall -Wextra -Werror` git repos, hidden graders, `6/6` planted controls verified — [`results/repoforge_v2_multifile_qwen36_35b.json`](results/repoforge_v2_multifile_qwen36_35b.json)):**
  - On `Qwen3.6-35B-A3B-MLX-4bit` (`enable_thinking=False`, OS-sandboxed `macos-seatbelt`, `streams=3`): Vanilla single-shot **`1/6 (16.7%)`** `[3.0, 56.4]` → **`RepoForge v2` `3/6 (50.0%)`** `[18.8, 81.2]` (**`+33.3 pts`, zero regressions `+2/−0`**, directional `p = 0.5000`), flipping `R3_quota_limiter` (`29.9s`, `clean=True`, `aborted=1`) and `R4_dag_scheduler` (`39.4s`, `clean=True`, `aborted=1`, rescuing Vanilla's `SyntaxError`) while preserving `R5_cpp20_ringbuf` (`clean=True`, rescued via Wave-2 TIR under `-Wall -Wextra -Werror`, `3/3` clean winners, `4` early-aborted slots, `6` TIR repairs).
  - *Honest small-model boundary:* On 4-bit 7B (`Qwen2.5-7B-Instruct-4bit`), both Vanilla and `RepoForge v2` scored `0/6` on these 5–6-file hidden suites (multi-file edit capacity floor, though `RepoForge v2` cleanly patched & passed smoke on `R2`'s 3 files where Vanilla hit a `SyntaxError`).
- **Multi-File `DevForge` (`bench/repo_bench.py`, 6-file `ledgerflow` repo, `Qwen3.8-Flash-Next-TFQ3`):** `2/2` (`R1` 4 interlocking bugs + `R2` 5-file atomic batch settlement feature).
- **Live Showdown (`cortheon showdown` on `DeepSeek-V4.1-Flash-1017`):** Vanilla `1/3` → **Cortheon `3/3 (100%)`**.
- **Wave-1 Early-Abort & Low-Effort PAL Latency Optimization (`GLM-5.3-Flash-TFQ3`):** On a 25-digit exact rational 7-server asymmetric Markov cover-time problem (`2630600114653531854763423 / 183488738276457059168800`), switching PAL slots to `reasoning_effort="low"` (`tb=500`), raising the exact-math sandbox timeout to `20s`, enabling atomic early-abort on `2/4` PAL consensus, and serving `--parallel 8` cut wall time **`7.5×`** (**`271s → 36s`**, `wave1_consensus (2 PAL)`, `queued=0.000s`, cancelling the 4th stream automatically).

---

## 6. Independent Community Benchmarks — Apple M5 Max (40-Core, 128 GB)

Independent end-to-end validation on a single **Apple M5 Max laptop (40-core GPU, 128 GB unified memory, default `iogpu.wired_limit_mb=0`, `524.6 GB/s` sustained Metal R+W)** running unmodified `Cortheon` (`@8b06d65`, macOS Seatbelt sandbox verified via `cortheon doctor`) across **5 official public benchmark runs** (122 paired Vanilla vs. Cortheon problems + 30-problem dual-server `SpecVerify`; see [`#19`](https://github.com/ashhart/Cortheon/issues/19)):

| Benchmark | Model & Serving Stack (M5 Max 128 GB) | Arm | Vanilla `[95% Wilson CI]` | **Cortheon** `[95% Wilson CI]` | Paired (`+fix/−brk`, Exact McNemar `p`) | Avg Wall (V → C) | Avg Calls | Result JSON |
|---|---|---|---:|---:|---|---:|---:|---|
| **`MathArena/aime_2025`** *(30/30)* | `Qwen3.8-Flash-Next oQ4e` (4-bit + MTP, `oMLX 0.8.0`, `c=4`) | `ReasonForge v5` | `14/30` (46.7%) `[30.2, 63.9]` | **`30/30` (100.0%)** `[88.7, 100.0]` | **`+16 / −0`** (`p=3.05e-05***`) | `23.2s → 137.1s` | `4.63` | [json](results/m5max_aime2025_qwen38_oq4e_reasonforge_v5.json) |
| **`MathArena/aime_2025`** *(30/30)* | **SpecVerify:** `Inkling-2-Mini EXL3` (9.4 GiB, `TensorFold`, `c=4`) → `Qwen3.8-Flash-Next oQ4e` (`oMLX 0.8.0`, `c=4`, `--memory-guard aggressive`) | `SpecVerify` | — | **`29/30` (96.7%)** `[83.3, 99.4]` | **`14/30` accepts (`14/14 = 100.0%` prec)** | **`9.13s` accept** / `161.1s` avg | `2.73` D / `4.03` V | [json](results/m5max_aime2025_spec_verify_inkling_exl3_qwen38_oq4e.json) |
| **`MathArena/aime_2025`** *(30/30)* | `Inkling-2-Mini EXL3` (`2.49 bpw @4817f552` + NVFP4 DFlash2, `TensorFold`, `9.4 GiB`, `c=8`) | `ReasonForge v5` | `9/30` (30.0%) `[16.7, 47.9]` | **`25/30` (83.3%)** `[66.4, 92.7]` | **`+16 / −0`** (`p=3.05e-05***`) | `9.2s → 61.7s` | `8.10` | [json](results/m5max_aime2025_inkling_exl3_reasonforge_v5.json) |
| **`LiveCodeBench v6 Hard`** *(32/32 AtCoder ABC Hard, oracle-free)* | `Qwen3.8-Flash-Next oQ4e` (`oMLX 0.8.0`, `c=4`) | `CodeForge v8` | `19/32` (59.4%) `[42.3, 74.5]` | **`26/32` (81.25%)** `[64.7, 91.1]` | **`+7 / −0`** (`p=0.0156*`) | `25.4s → 132.1s` | `5.62` | [json](results/m5max_lcb_v6_hard_qwen38_oq4e_codeforge_v8.json) |
| **`bigcode/bigcodebench-hard v0.1.4`** *(30/30 instruct, oracle-free)* | `Qwen3.8-Flash-Next oQ4e` (`oMLX 0.8.0`, `c=4`) | `CodeForge v8` | `7/30` (23.3%) `[11.8, 40.9]` | **`9/30` (30.0%)** `[16.7, 47.9]` | **`+2 / −0`** (`p=0.5000`, ns) | `39.1s → 97.0s` | `12.47` | [json](results/m5max_bcb_hard_instruct_qwen38_oq4e_codeforge_v8.json) |
| **Pooled M5 Max Paired Runs (122 problems)** | **4 Paired Suites** *(AIME Flash-Next + AIME Inkling + LCB-32 + BCB-30)* | **ReasonForge v5 / CodeForge v8** | **`49/122` (40.2%)** | **`90/122` (73.8%)** | **`+41 / −0`** (`p=9.09e-13***`) | — | — | — |

- **Zero regressions across all 122 paired problems (`+41 / −0`, exact McNemar `p = 9.09e-13***`):** Every individual benchmark improved monotonically without breaking a single vanilla pass (`+16/−0` AIME Flash-Next, `+16/−0` AIME Inkling EXL3, `+7/−0` LCB v6 Hard, `+2/−0` BCB-Hard fixing `BigCodeBench_147` and `BigCodeBench_777`).
- **4-bit `Qwen3.8-Flash-Next oQ4e` + `ReasonForge v5` reached `30/30 (100.0%)` on AIME 2025** (`137.1s` avg, `4.63` calls, `17,840` avg tok) and **`26/32 (81.25%)` on the exact 32-problem LiveCodeBench v6 AtCoder ABC Hard set** (`132.1s` avg, `5.62` calls — `+9.4 pts` and `1.85×` faster than 3-bit `GLM-5.3-Flash-TFQ3` v8's `23/32` in `244.9s`).
- **Quantized Dual-Server `SpecVerify` cut drafter-accept latency `12.05×` (`110.0s → 9.13s`):** Replacing the ~10 tok/s BF16 `inkling-2-mini` drafter with quantized `9.4 GiB` `Inkling-2-Mini EXL3` (`TensorFold`, `c=4`) co-resident alongside `Qwen3.8-Flash-Next oQ4e` (`oMLX 0.8.0`, `c=4`, `--no-cache --memory-guard aggressive`) on one 128 GB laptop raised `SpecVerify` accuracy from `20/30 (66.7%) → 29/30 (96.7%)`, increased drafter acceptance from `30.0% → 46.7%` (`14/14 = 100.0%` precision, `0` false accepts; `15/16` escalations solved, sole miss `AIME25_11`), and cut overall average wall time `1.57×` (`253.4s → 161.1s`, `11.94s` drafter / `149.16s` verifier).
- **Standalone `9.4 GiB` `Inkling-2-Mini EXL3` (`TensorFold`, `c=8`) jumped `9/30 → 25/30 (83.3%)` in `61.7s` (`0` macOS swapouts):** Matches 320B 3-bit `GLM-5.3-Flash-TFQ3` (`25/30`, `107.8s`) at `1.75×` lower latency in under 10 GiB of unified memory.

---

## Reproducing Every Benchmark From a Fresh Clone

Fetch official datasets cleanly into `bench/datasets/` (no extra dependencies beyond `httpx`), run `bench/stats.py` to recompute every Wilson 95% CI and exact McNemar p-value directly from `results/`, or run the 6-arm compute-matched AIME 2025 ablation on your own server:

```sh
# 0. Download official datasets into bench/datasets/ + recompute exact paired statistics
python -m bench.fetch_datasets --dataset all
python -m bench.stats --dir results

# 1. Compute-matched 6-arm AIME 2025 ablation (vanilla_b1 vs maj4_prose vs maj8_prose vs pal_b1 vs cortheon_w1 vs cortheon_full)
python -m bench.run_aime_ablation --url http://127.0.0.1:8080/v1 --dataset bench/datasets/aime_2025.json --out bench/results/aime25_ablation.json

# 2. Official MathArena/aime_2025 (30/30)
python -m bench.run_official_eval --dataset aime2025 --url http://127.0.0.1:8080/v1 --arm vanilla --out bench/results/aime25_vanilla.json
python -m bench.run_official_eval --dataset aime2025 --url http://127.0.0.1:8080/v1 --arm forge   --out bench/results/aime25_cortheon.json

# 3. Official LiveCodeBench v6 Hard (20/20 AtCoder F/G)
python -m bench.run_livecodebench --url http://127.0.0.1:8080/v1 --arm vanilla --limit 20 --out bench/results/lcb_vanilla.json
python -m bench.run_livecodebench --url http://127.0.0.1:8080/v1 --arm forge   --limit 20 --out bench/results/lcb_cortheon.json

# 4. Official bigcode/bigcodebench-hard v0.1.4 (complete_prompt)
python -m bench.run_official_eval --dataset bigcodebench_hard_complete --url http://127.0.0.1:8080/v1 --arm vanilla --out bench/results/bcb_vanilla.json
python -m bench.run_official_eval --dataset bigcodebench_hard_complete --url http://127.0.0.1:8080/v1 --arm forge   --out bench/results/bcb_cortheon.json

# 5. Live side-by-side split-screen duel
cortheon duel --url http://127.0.0.1:8080/v1 --preset ring
cortheon showdown --url http://127.0.0.1:8080/v1
```
