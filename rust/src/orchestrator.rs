//! The orchestration hot path: Rust port of ReasonForge v5 (`flash_forge/reason_forge.py`:
//! Stage-1A Fast Pair + zero-anchoring Executable TIR Self-Repair, conditional Stage-1B
//! streaming early-abort, conditional Stage-2 unanchored falsifiers, conditional Stage-3
//! 50-digit numeric/deep-proof recovery, and conditional Stage-4 1-call Executable
//! Verification Arbiter) plus the compute-matched majority-vote baseline (`maj@N`).

use crate::client::{trunc, CallSpec, CompletionResult, Endpoint, Stats};
use crate::consensus::{
    branch_weight, cluster, equiv, format_ok, format_rejection_reason, is_suspect_empty_zero,
    looks_like_concise_answer, non_anchoring_error_hint, sanitize_sandbox_diag, Outcome,
};
use crate::prompts::{
    self, Role, SkillPack, MATH_SYS, W2_NUMERIC_Z3_CARD, W2_UNANCHORED_REREAD_CARD,
    W3_ANALYTICAL_DEEP_A_CARD, W3_ANALYTICAL_DEEP_B_CARD, W3_NUMERIC_EXACT_CARD,
};
use crate::timeline::Timeline;
use crate::verifier::VerifierPool;
use anyhow::{Context, Result};
use futures::future::{BoxFuture, Fuse, FusedFuture, FutureExt, Shared};
use futures::StreamExt;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio::task::JoinSet;

pub struct Ctx {
    pub endpoints: Vec<Arc<Endpoint>>,
    pub skills: SkillPack,
    /// runs model scripts (sandboxed subprocesses)
    pub exec_pool: VerifierPool,
    /// cheap ops: code extraction, prose answers, SymPy equivalence
    pub light_pool: VerifierPool,
    pub sandbox_pkg_hint: String,
    pub sandbox_timeout_s: f64,
    pub agree: usize,
    pub max_pal_repairs: usize,
    pub speculative: bool,
    pub serial_attempts: bool,
    pub stats: Stats,
}

#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub wave1: Vec<Outcome>,
    pub wave2: Vec<Outcome>,
    pub wave2_triggered: bool,
    pub wave2_reason: String,
    pub graveyard: Vec<String>,
    pub consensus_type: String,
    pub final_answer: String,
    pub final_explanation: String,
    pub recovered_from_disagreement: bool,
    pub early_aborted: bool,
    pub verified: bool,
    pub spec_hits: usize,
    pub cancelled_calls: i64,
    pub usage_complete: bool,
}

impl Ctx {
    fn ep(&self, i: usize) -> Arc<Endpoint> {
        self.endpoints[i % self.endpoints.len()].clone()
    }
}

type ExecFut = Shared<BoxFuture<'static, Result<Arc<Value>, String>>>;

/// The stream polls this same execution that can later supply the final result.
/// Dropping its last owner cancels the worker call and closes the timing span.
fn script_execution(
    pool: VerifierPool,
    tl: Timeline,
    slot: String,
    code: String,
    timeout: f64,
) -> ExecFut {
    async move {
        let _guard = VerifyGuard::new(tl, slot, "exec");
        pool.exec(&code, timeout)
            .await
            .map(Arc::new)
            .map_err(|e| format!("{e:#}"))
    }
    .boxed()
    .shared()
}

struct VerifyGuard {
    tl: Timeline,
    slot: String,
    phase: &'static str,
}
impl VerifyGuard {
    fn new(tl: Timeline, slot: String, phase: &'static str) -> Self {
        tl.emit("verify_start", &slot, 0, phase);
        VerifyGuard { tl, slot, phase }
    }
}
impl Drop for VerifyGuard {
    fn drop(&mut self) {
        self.tl.emit("verify_end", &self.slot, 0, self.phase);
    }
}

pub(crate) struct Candidate {
    code: String,
    execution: ExecFut,
}

fn closed_fences(s: &str) -> usize {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?is)```(?:python|py)?\s*\n.*?```").unwrap())
        .find_iter(s)
        .count()
}

fn apply_exec(out: &mut Outcome, v: &Value) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Execution {
        ok: bool,
        elapsed_s: f64,
        stdout: String,
        raw_answer: String,
        norm_answer: String,
        verified_constraints: bool,
        error: String,
    }
    let result: Execution =
        serde::Deserialize::deserialize(v).context("malformed verifier exec reply")?;
    out.exec_elapsed_s = result.elapsed_s;
    out.exec_ok = Some(result.ok);
    out.exec_stdout = result.stdout;
    out.raw_answer = result.raw_answer;
    out.norm_answer = result.norm_answer;
    out.verified_constraints = result.verified_constraints;
    out.error = result.error;
    Ok(())
}

/// Port of _execute_pal_outcome, with an optional cache of speculative executions.
pub(crate) async fn execute_pal(
    ctx: &Ctx,
    tl: &Timeline,
    out: &mut Outcome,
    slot: &str,
    timeout: f64,
    candidate: Option<Candidate>,
) -> Result<bool> {
    let code = {
        let _guard = VerifyGuard::new(tl.clone(), slot.to_owned(), "extract");
        ctx.light_pool.extract(&out.raw_content).await?
    };
    // A stale candidate must release its worker before the final script queues.
    let candidate = candidate.filter(|c| c.code == code);
    out.code = code.clone();
    if code.is_empty() {
        out.error = "No valid Python code block extracted".into();
        return Ok(false);
    }
    let hit = candidate.is_some();
    let fut = match candidate {
        Some(c) => c.execution,
        None => script_execution(
            ctx.exec_pool.clone(),
            tl.clone(),
            slot.to_string(),
            code,
            timeout,
        ),
    };
    let v = fut.await.map_err(anyhow::Error::msg)?;
    apply_exec(out, &v)?;
    Ok(hit)
}

pub(crate) fn mk_outcome(
    name: &str,
    wave: i32,
    kind: &str,
    res: &CompletionResult,
    ep: &str,
) -> Outcome {
    Outcome {
        name: name.into(),
        wave,
        kind: kind.into(),
        raw_content: res.content.clone(),
        reasoning: res.reasoning.clone(),
        latency_s: res.latency_s,
        completion_tokens: res.completion_tokens,
        error: res.raw_error.clone().unwrap_or_default(),
        endpoint: ep.into(),
        ..Default::default()
    }
}

fn is_valid_pal(problem: &str, o: &Outcome) -> bool {
    o.kind == "pal"
        && o.exec_ok == Some(true)
        && o.error.is_empty()
        && !o.norm_answer.is_empty()
        && format_ok(problem, &o.norm_answer)
}

fn is_valid_any(problem: &str, o: &Outcome) -> bool {
    if o.norm_answer.is_empty() || !format_ok(problem, &o.norm_answer) {
        return false;
    }
    if o.kind == "pal" {
        is_valid_pal(problem, o)
    } else {
        o.error.is_empty()
    }
}

fn is_unanchored_w2(name: &str) -> bool {
    matches!(name, "falsifier_reread" | "falsifier_numeric_z3")
}

async fn complete_with_speculation(
    ctx: &Arc<Ctx>,
    tl: &Timeline,
    ep: &Arc<Endpoint>,
    spec: &CallSpec,
    slot: &str,
    timeout: f64,
    allow_speculative: bool,
) -> (CompletionResult, Option<Candidate>) {
    let mut candidate = None;
    let res = if allow_speculative && ctx.speculative {
        let (tx, rx) = mpsc::unbounded_channel();
        let completion = ep.complete(spec, slot, tl, &ctx.stats, Some(tx));
        tokio::pin!(completion);
        // Both futures belong to the slot. Once completion wins, its listener
        // cannot publish a late candidate or start a job behind the final script.
        tokio::select! {
            result = &mut completion => result,
            () = speculate(ctx, tl, slot, timeout, rx, &mut candidate) => completion.await,
        }
    } else {
        ep.complete(spec, slot, tl, &ctx.stats, None).await
    };
    (res, candidate)
}

#[allow(clippy::too_many_arguments)]
async fn repair_pal_outcome_inplace(
    ctx: &Arc<Ctx>,
    tl: &Timeline,
    ep: &Arc<Endpoint>,
    shared_sys: &str,
    problem: &str,
    out: &mut Outcome,
    base_tag: &str,
    exec_timeout_s: f64,
    max_repairs: usize,
    seed: i64,
) -> Result<usize> {
    let mut spec_hits = 0usize;
    for attempt in 1..=max_repairs {
        if is_valid_pal(problem, out) {
            break;
        }
        let mut diag_parts = Vec::new();
        if !out.error.is_empty() {
            diag_parts.push(format!(
                "ERROR:\n{}",
                sanitize_sandbox_diag(&out.error, 700)
            ));
        }
        if !out.exec_stdout.trim().is_empty() {
            diag_parts.push(format!(
                "STDOUT:\n{}",
                sanitize_sandbox_diag(&out.exec_stdout, 700)
            ));
        }
        if !out.norm_answer.is_empty() {
            let rej = format_rejection_reason(problem, &out.norm_answer);
            if !rej.is_empty() {
                diag_parts.push(format!("FORMAT/RANGE CHECK FAILED: {rej}"));
            }
        }
        let diag_block = if diag_parts.is_empty() {
            "Execution failed with no output.".to_owned()
        } else {
            diag_parts.join("\n\n")
        };
        let fix_user = if !out.code.is_empty() {
            format!(
                "PROBLEM:\n{}\n\nYOUR PREVIOUS PYTHON SCRIPT:\n```python\n{}\n```\n\nSANDBOX FEEDBACK:\n{}\n\nTASK: Fix the exact bug, missing import, timeout, or format/range error cleanly.\n- Environment: {}.\n- If the script timed out in slow symbolic `sympy.solve()` or huge loops, switch to fast 50-digit `mpmath`/`numpy` numerical solving (snap to exact integer/radical and verify residuals < 1e-20) or exact DP.\n- If STDOUT already printed intermediate numbers, use them to fix the final step cleanly.\n- Print `ANSWER: <exact_value>` on the LAST line of stdout. Output ONLY one complete fenced ```python``` block.",
                problem.trim(),
                trunc(&out.code, 2800),
                diag_block,
                ctx.sandbox_pkg_hint,
            )
        } else {
            format!(
                "PROBLEM:\n{}\n\nSANDBOX FEEDBACK: No fenced ```python``` code block was extracted from your previous reply.\nTASK: Write a concise (<70 lines) Python script ({}) computing and verifying the exact answer. Print `ANSWER: <exact_value>` on the LAST line of stdout. Output ONLY one fenced ```python``` block.",
                problem.trim(),
                ctx.sandbox_pkg_hint,
            )
        };
        let fix_tb = if attempt == 1 { 450 } else { 650 };
        let fix_tag = format!("{base_tag}_fix{attempt}");
        let fix_spec = CallSpec {
            messages: vec![
                ("system".into(), shared_sys.into()),
                ("user".into(), fix_user),
            ],
            tag: fix_tag.clone(),
            max_tokens: fix_tb + 2000,
            temperature: if attempt == 1 { 0.15 } else { 0.30 },
            seed: Some(seed + 1000 * (attempt as i64)),
            enable_thinking: true,
            thinking_budget: Some(fix_tb),
            reasoning_effort: None,
            loop_guard: true,
            ..Default::default()
        };
        let (fix_res, cand) =
            complete_with_speculation(ctx, tl, ep, &fix_spec, &fix_tag, exec_timeout_s, true).await;
        out.completion_tokens += fix_res.completion_tokens;
        out.latency_s += fix_res.latency_s;
        if !fix_res.ok() {
            break;
        }
        let mut repaired = mk_outcome(&out.name, out.wave, "pal", &fix_res, &ep.base_url);
        repaired.latency_s = out.latency_s;
        repaired.completion_tokens = out.completion_tokens;
        let hit = execute_pal(ctx, tl, &mut repaired, &fix_tag, exec_timeout_s, cand).await?;
        spec_hits += usize::from(hit);
        if is_valid_pal(problem, &repaired) || !repaired.code.is_empty() {
            out.raw_content = repaired.raw_content;
            out.reasoning = repaired.reasoning;
            out.code = repaired.code;
            out.exec_ok = repaired.exec_ok;
            out.exec_stdout = repaired.exec_stdout;
            out.exec_elapsed_s = repaired.exec_elapsed_s;
            out.raw_answer = repaired.raw_answer;
            out.norm_answer = repaired.norm_answer;
            out.verified_constraints = repaired.verified_constraints;
            out.error = repaired.error;
        }
    }
    Ok(spec_hits)
}

#[allow(clippy::too_many_arguments)]
async fn run_slot(
    ctx: Arc<Ctx>,
    tl: Timeline,
    idx: usize,
    name: String,
    kind: String,
    wave: i32,
    spec: CallSpec,
    shared_sys: String,
    problem: String,
    exec_timeout_s: f64,
    repairs: usize,
) -> Result<(usize, Outcome, usize, f64)> {
    let start = Instant::now();
    let ep = ctx.ep(idx);
    let slot = spec.tag.clone();
    let is_pal = kind == "pal";
    let (res, candidate) =
        complete_with_speculation(&ctx, &tl, &ep, &spec, &slot, exec_timeout_s, is_pal).await;
    let mut out = mk_outcome(&name, wave, &kind, &res, &ep.base_url);
    let mut spec_hits = 0usize;
    if res.ok() {
        if is_pal {
            let hit = execute_pal(&ctx, &tl, &mut out, &slot, exec_timeout_s, candidate).await?;
            spec_hits += usize::from(hit);
            if repairs > 0 && !is_valid_pal(&problem, &out) {
                let repair_seed = spec.seed.unwrap_or(0) + (idx as i64) + 1;
                spec_hits += repair_pal_outcome_inplace(
                    &ctx,
                    &tl,
                    &ep,
                    &shared_sys,
                    &problem,
                    &mut out,
                    &spec.tag,
                    exec_timeout_s,
                    repairs,
                    repair_seed,
                )
                .await?;
            }
        } else {
            let (raw, norm) = ctx.light_pool.prose(&res.content).await?;
            out.raw_answer = raw;
            out.norm_answer = norm;
        }
    }
    let elapsed = start.elapsed().as_secs_f64().max(out.latency_s);
    Ok((idx, out, spec_hits, elapsed))
}

fn round_seconds(s: f64) -> f64 {
    (s * 100.0).round_ties_even() / 100.0
}

fn slot_done(tl: &Timeline, idx: usize, out: &Outcome, problem: &str, elapsed: f64) {
    let valid = !out.norm_answer.is_empty() && format_ok(problem, &out.norm_answer);
    let ok = if out.kind == "pal" {
        out.exec_ok == Some(true) && out.error.is_empty() && valid
    } else {
        out.error.is_empty() && valid
    };
    let summary = if ok {
        if out.kind == "pal" {
            "PAL verified"
        } else {
            "analytical"
        }
        .to_owned()
    } else if !out.error.is_empty() {
        trunc(out.error.lines().next().unwrap_or(""), 80)
    } else if !out.norm_answer.is_empty() && !valid {
        "format gate rejected".to_owned()
    } else if out.kind == "pal" {
        "PAL failed".to_owned()
    } else {
        "no answer extracted".to_owned()
    };
    tl.progress(json!({
        "engine": "reason", "event": "slot_done", "wave": out.wave, "slot": idx + 1,
        "role": out.name, "ok": ok, "elapsed_s": round_seconds(elapsed),
        "tokens": out.completion_tokens, "answer": out.norm_answer, "summary": summary,
    }));
}

async fn speculate(
    ctx: &Ctx,
    tl: &Timeline,
    slot: &str,
    timeout: f64,
    rx: mpsc::UnboundedReceiver<String>,
    candidate: &mut Option<Candidate>,
) {
    let scripts = futures::stream::unfold((rx, 0), |(mut rx, mut seen)| async move {
        while let Some(mut snapshot) = rx.recv().await {
            while let Ok(latest) = rx.try_recv() {
                snapshot = latest;
            }
            let count = closed_fences(&snapshot);
            if count > seen {
                seen = count;
                // A speculative extraction is advisory. The final extraction
                // independently checks the complete response.
                let extraction = {
                    let _guard = VerifyGuard::new(tl.clone(), format!("spec:{slot}"), "extract");
                    ctx.light_pool.extract(&snapshot).await
                };
                if let Ok(code) = extraction {
                    return Some((code, (rx, seen)));
                }
            }
        }
        None
    });
    tokio::pin!(scripts);
    let mut running = Fuse::terminated();
    loop {
        tokio::select! {
            update = scripts.next() => {
                let Some(code) = update else { break };
                if candidate.as_ref().is_some_and(|c| c.code == code) {
                    continue;
                }
                *candidate = None;
                running = Fuse::terminated();
                if !code.is_empty() {
                    let execution = script_execution(
                        ctx.exec_pool.clone(),
                        tl.clone(),
                        format!("spec:{slot}"),
                        code.clone(),
                        timeout,
                    );
                    running = execution.clone().fuse();
                    *candidate = Some(Candidate { code, execution });
                }
            }
            _ = &mut running, if !running.is_terminated() => {}
        }
    }
}

fn spec_for(
    sys: &str,
    user: String,
    tag: String,
    role_temp: f64,
    seed: i64,
    tb: i64,
    extra: i64,
) -> CallSpec {
    CallSpec {
        messages: vec![("system".into(), sys.into()), ("user".into(), user)],
        tag,
        max_tokens: tb + extra,
        temperature: role_temp,
        seed: Some(seed),
        enable_thinking: true,
        thinking_budget: Some(tb),
        reasoning_effort: None,
        loop_guard: true,
        ..Default::default()
    }
}

fn dedup_nonempty(items: impl IntoIterator<Item = String>, limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if !item.is_empty() && seen.insert(item.clone()) {
            out.push(item);
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

async fn batch(
    ctx: &Arc<Ctx>,
    tl: &Timeline,
    specs: Vec<CallSpec>,
) -> Vec<(CompletionResult, String)> {
    let futs = specs.into_iter().enumerate().map(|(i, s)| {
        let ep = ctx.ep(i);
        let (tl, ctx) = (tl.clone(), ctx.clone());
        async move {
            let r = ep.complete(&s, &s.tag, &tl, &ctx.stats, None).await;
            (r, ep.base_url.clone())
        }
    });
    if ctx.serial_attempts {
        let mut results = Vec::new();
        for request in futs {
            results.push(request.await);
        }
        results
    } else {
        futures::future::join_all(futs).await
    }
}

/// Port of ReasonForge v5 `reason_forge.solve_reasoning` (memory disabled, as in AIME ablation).
pub async fn solve_reasoning(
    ctx: Arc<Ctx>,
    tl: &Timeline,
    problem: &str,
    n: usize,
    deep: bool,
    enable_wave2: bool,
) -> Result<Trace> {
    let start = Instant::now();
    let base_cancelled = ctx.stats.cancelled_calls.load(Ordering::SeqCst);
    let mut trace = Trace::default();
    let shared_sys = prompts::reason_shared_sys(&ctx.sandbox_pkg_hint);
    let prefix = prompts::shared_user_prefix(&ctx.skills, problem);
    let roles = prompts::wave1_roles(&ctx.skills, n, deep)?;

    tl.progress(
        json!({"engine":"reason", "event":"start", "mode":"reason", "streams":roles.len()}),
    );

    let make_w1_spec = |role: &Role, extra_note: &str| {
        let mut user = format!("{prefix}\n\nPROTOCOL ({}):\n{}", role.name, role.card);
        if !extra_note.is_empty() {
            user.push_str("\n\n");
            user.push_str(extra_note);
        }
        spec_for(
            &shared_sys,
            user,
            format!("w1_{}", role.name),
            role.temp,
            role.seed,
            role.think,
            2000,
        )
    };

    let mut ordered: Vec<Option<Outcome>> = vec![None; roles.len()];
    let pair_count = roles.len().min(2);

    // Stage 1A: Fast Pair (pal_exact + pal_skeptic) -> instant 2-call exit on verified agreement!
    if ctx.serial_attempts {
        for (i, role) in roles.iter().enumerate() {
            let spec = make_w1_spec(role, "");
            let (_, out, hits, elapsed) = run_slot(
                ctx.clone(),
                tl.clone(),
                i,
                role.name.clone(),
                role.kind.clone(),
                1,
                spec,
                shared_sys.clone(),
                problem.to_owned(),
                ctx.sandbox_timeout_s,
                ctx.max_pal_repairs,
            )
            .await?;
            slot_done(tl, i, &out, problem, elapsed);
            trace.spec_hits += hits;
            ordered[i] = Some(out);
        }
    } else {
        let mut set_1a = JoinSet::new();
        for (i, role) in roles.iter().enumerate().take(pair_count) {
            let spec = make_w1_spec(role, "");
            set_1a.spawn(run_slot(
                ctx.clone(),
                tl.clone(),
                i,
                role.name.clone(),
                role.kind.clone(),
                1,
                spec,
                shared_sys.clone(),
                problem.to_owned(),
                ctx.sandbox_timeout_s,
                ctx.max_pal_repairs,
            ));
        }
        let collect_1a: Result<()> = async {
            while let Some(j) = set_1a.join_next().await {
                let mut completed = vec![j??];
                while let Some(ready) = set_1a.try_join_next() {
                    completed.push(ready??);
                }
                completed.sort_by_key(|(idx, ..)| *idx);
                for (idx, out, hits, elapsed) in completed {
                    slot_done(tl, idx, &out, problem, elapsed);
                    trace.spec_hits += hits;
                    ordered[idx] = Some(out);
                }
            }
            Ok(())
        }
        .await;
        set_1a.shutdown().await;
        collect_1a?;

        let valid_1a: Vec<&Outcome> = ordered[..pair_count]
            .iter()
            .flatten()
            .filter(|o| is_valid_pal(problem, o))
            .collect();
        let clusters_1a = cluster(&ctx.light_pool, &valid_1a).await?;

        if valid_1a.len() >= ctx.agree
            && clusters_1a.len() == 1
            && !is_suspect_empty_zero(problem, &clusters_1a[0].0)
        {
            let skipped = roles.len() - pair_count;
            if skipped > 0 {
                let top = &clusters_1a[0].0;
                tl.emit("consensus", "", 0, top);
                trace.early_aborted = true;
                tl.progress(json!({
                    "engine":"reason", "event":"early_abort", "cancelled":skipped,
                    "elapsed_s":round_seconds(start.elapsed().as_secs_f64()),
                    "consensus_answer":top,
                    "reason":format!("{}/{} PAL consensus", valid_1a.len(), roles.len()),
                }));
            }
        } else if roles.len() > pair_count {
            // Stage 1B: Complete Wave-1 quartet (pal_alt_z3 + analytical in parallel)
            // with non-anchoring sandbox crash classes and streaming early-abort.
            let pitfalls = dedup_nonempty(
                ordered[..pair_count]
                    .iter()
                    .flatten()
                    .filter(|o| !is_valid_pal(problem, o) && !o.error.is_empty())
                    .map(|o| non_anchoring_error_hint(&o.error)),
                2,
            );
            let pal_note = if pitfalls.is_empty() {
                String::new()
            } else {
                format!("[Sandbox pitfall to avoid: {}]", pitfalls.join("; "))
            };
            let mut set_1b = JoinSet::new();
            for (i, role) in roles.iter().enumerate().skip(pair_count) {
                let note = if role.kind == "pal" {
                    pal_note.as_str()
                } else {
                    ""
                };
                let spec = make_w1_spec(role, note);
                set_1b.spawn(run_slot(
                    ctx.clone(),
                    tl.clone(),
                    i,
                    role.name.clone(),
                    role.kind.clone(),
                    1,
                    spec,
                    shared_sys.clone(),
                    problem.to_owned(),
                    ctx.sandbox_timeout_s,
                    ctx.max_pal_repairs,
                ));
            }
            let mut pal_so_far: Vec<Outcome> = valid_1a.into_iter().cloned().collect();
            let collect_1b: Result<()> = async {
                while let Some(j) = set_1b.join_next().await {
                    let mut completed = vec![j??];
                    while let Some(ready) = set_1b.try_join_next() {
                        completed.push(ready??);
                    }
                    completed.sort_by_key(|(idx, ..)| *idx);
                    for (idx, out, hits, elapsed) in completed {
                        slot_done(tl, idx, &out, problem, elapsed);
                        trace.spec_hits += hits;
                        if is_valid_pal(problem, &out) {
                            pal_so_far.push(out.clone());
                        }
                        ordered[idx] = Some(out);
                    }
                    if !set_1b.is_empty() && !pal_so_far.is_empty() {
                        let refs: Vec<&Outcome> = pal_so_far.iter().collect();
                        let cl_now = cluster(&ctx.light_pool, &refs).await?;
                        if cl_now.len() == 1
                            && cl_now[0].1.len() >= ctx.agree
                            && !is_suspect_empty_zero(problem, &cl_now[0].0)
                        {
                            let top = &cl_now[0].0;
                            let mut ana_contradicts = false;
                            for o in ordered.iter().flatten() {
                                if o.kind == "analytical"
                                    && is_valid_any(problem, o)
                                    && !equiv(&ctx.light_pool, &o.norm_answer, top).await?
                                {
                                    ana_contradicts = true;
                                }
                            }
                            if !ana_contradicts || cl_now[0].1.len() > ctx.agree {
                                tl.emit("consensus", "", 0, top);
                                trace.early_aborted = true;
                                tl.progress(json!({
                                    "engine":"reason", "event":"early_abort", "cancelled":set_1b.len(),
                                    "elapsed_s":round_seconds(start.elapsed().as_secs_f64()),
                                    "consensus_answer":top,
                                    "reason":format!("{}/{} PAL consensus", cl_now[0].1.len(), roles.len()),
                                }));
                                break;
                            }
                        }
                    }
                }
                Ok(())
            }
            .await;
            set_1b.shutdown().await;
            collect_1b?;
        }
    }

    for (i, role) in roles.iter().enumerate() {
        trace.wave1.push(ordered[i].take().unwrap_or(Outcome {
            name: role.name.clone(),
            wave: 1,
            kind: role.kind.clone(),
            error: "cancelled_early_consensus".into(),
            ..Default::default()
        }));
    }

    let valid_pal: Vec<&Outcome> = trace
        .wave1
        .iter()
        .filter(|o| is_valid_pal(problem, o))
        .collect();
    let all_valid: Vec<&Outcome> = trace
        .wave1
        .iter()
        .filter(|o| is_valid_any(problem, o))
        .collect();
    let pal_clusters = cluster(&ctx.light_pool, &valid_pal).await?;
    let all_clusters = cluster(&ctx.light_pool, &all_valid).await?;
    let mut need_wave2 = false;
    let mut w2_mode = "";
    if valid_pal.is_empty() {
        need_wave2 = true;
        w2_mode = "zero_pal";
        trace.wave2_reason = "All Wave-1 Python verification scripts failed or timed out".into();
    } else if pal_clusters.len() > 1 {
        need_wave2 = true;
        w2_mode = "disagreement";
        let s: Vec<String> = pal_clusters
            .iter()
            .map(|(a, m)| format!("{a} ({})", m.len()))
            .collect();
        trace.wave2_reason = format!("PAL script disagreement: {}", s.join(", "));
    } else if valid_pal.len() == 1 {
        if all_clusters.len() != 1 || all_valid.len() < 2 {
            need_wave2 = true;
            w2_mode = "single_pal";
            trace.wave2_reason =
                "Only 1 PAL script succeeded without independent corroboration".into();
        }
    } else if pal_clusters.len() == 1 && all_clusters.len() > 1 && valid_pal.len() < 3 {
        need_wave2 = true;
        w2_mode = "disagreement";
        trace.wave2_reason = format!(
            "PAL ({}) disagreed with analytical stream; running falsifier",
            pal_clusters[0].0
        );
    } else if pal_clusters.len() == 1
        && is_suspect_empty_zero(problem, &pal_clusters[0].0)
        && !trace
            .wave1
            .iter()
            .any(|o| o.kind == "analytical" && is_valid_any(problem, o) && o.norm_answer == "0")
    {
        need_wave2 = true;
        w2_mode = "disagreement";
        trace.wave2_reason =
            "Suspect empty-search zero (0) without analytical confirmation; running falsifier"
                .into();
    }

    for o in &trace.wave1 {
        if !o.error.is_empty() && o.error != "cancelled_early_consensus" {
            trace
                .graveyard
                .push(format!("[{}] FAILED: {}", o.name, trunc(&o.error, 240)));
        }
    }

    // Stage 2: Streaming Wave-2 Falsifiers (1 Differential + 2 Strictly Unanchored)
    if need_wave2 && enable_wave2 {
        trace.wave2_triggered = true;
        let w2_limit = if n <= 2 { 2 } else { 3 };
        let w2_tb = if deep { 1150 } else { 900 };

        let mut conflict_lines = vec![];
        for (rep, members) in &all_clusters {
            let names: Vec<&str> = members
                .iter()
                .map(|&i| all_valid[i].name.as_str())
                .collect();
            let snip = members
                .iter()
                .map(|&i| all_valid[i])
                .find(|m| !m.code.is_empty())
                .map(|m| trunc(&m.code, 750))
                .unwrap_or_default();
            conflict_lines.push(format!(
                "Candidate Answer = {rep} (from: {})\n{}",
                names.join(", "),
                if snip.is_empty() {
                    String::new()
                } else {
                    format!("Excerpt of method:\n```python\n{snip}\n```")
                }
            ));
        }
        let gy = if trace.graveyard.is_empty() {
            "(none)".to_string()
        } else {
            trace.graveyard.join("\n")
        };
        let diff_dossier = format!(
            "PROBLEM:\n{}\n\nWAVE-1 STATUS: {}\n\nCOMPETING CANDIDATES:\n{}\n\nGRAVEYARD (DO NOT REPEAT THESE BUGS):\n{gy}",
            problem.trim(),
            trace.wave2_reason,
            if conflict_lines.is_empty() {
                "(none succeeded)".to_string()
            } else {
                conflict_lines.join("\n---\n")
            }
        );

        let non_anchor_hints = dedup_nonempty(
            trace
                .wave1
                .iter()
                .filter(|o| !o.error.is_empty() && o.error != "cancelled_early_consensus")
                .map(|o| non_anchoring_error_hint(&o.error)),
            2,
        );
        let clean_pitfall_note = if non_anchor_hints.is_empty() {
            String::new()
        } else {
            format!(
                "\n\n[Sandbox pitfalls to avoid: {}]",
                non_anchor_hints.join(" | ")
            )
        };

        let bf_card = ctx.skills.card("falsifier_bruteforce")?;
        let mut w2_role_specs = vec![
            (
                "falsifier_bruteforce",
                "pal",
                spec_for(
                    &shared_sys,
                    format!("{diff_dossier}\n\nPROTOCOL (falsifier_bruteforce):\n{bf_card}"),
                    "w2_falsifier_bruteforce".into(),
                    0.25,
                    505,
                    w2_tb,
                    2200,
                ),
            ),
            (
                "falsifier_reread",
                "pal",
                spec_for(
                    &shared_sys,
                    format!(
                        "{prefix}{clean_pitfall_note}\n\nPROTOCOL (falsifier_reread):\n{W2_UNANCHORED_REREAD_CARD}"
                    ),
                    "w2_falsifier_reread".into(),
                    0.45,
                    606,
                    w2_tb,
                    2200,
                ),
            ),
            (
                "falsifier_numeric_z3",
                "pal",
                spec_for(
                    &shared_sys,
                    format!(
                        "{prefix}{clean_pitfall_note}\n\nPROTOCOL (falsifier_numeric_z3):\n{W2_NUMERIC_Z3_CARD}"
                    ),
                    "w2_falsifier_numeric_z3".into(),
                    0.40,
                    707,
                    w2_tb,
                    2200,
                ),
            ),
        ];
        w2_role_specs.truncate(w2_limit);

        tl.progress(json!({
            "engine":"reason", "event":"wave2_start",
            "reason":trace.wave2_reason, "streams":w2_role_specs.len(),
        }));

        let w2_timeout = ctx.sandbox_timeout_s + 4.0;
        let mut w2_ordered: Vec<Option<Outcome>> = vec![None; w2_role_specs.len()];
        let w1_single_ans = valid_pal.first().map(|o| o.norm_answer.clone());
        let w1_ana_answers: Vec<String> = trace
            .wave1
            .iter()
            .filter(|o| o.kind == "analytical" && is_valid_any(problem, o))
            .map(|o| o.norm_answer.clone())
            .collect();

        if ctx.serial_attempts {
            for (idx, (name, kind, spec)) in w2_role_specs.into_iter().enumerate() {
                let (_, out, hits, elapsed) = run_slot(
                    ctx.clone(),
                    tl.clone(),
                    idx,
                    name.into(),
                    kind.into(),
                    2,
                    spec,
                    shared_sys.clone(),
                    problem.to_owned(),
                    w2_timeout,
                    ctx.max_pal_repairs,
                )
                .await?;
                if !out.error.is_empty() {
                    trace.graveyard.push(format!(
                        "[{}] FAILED: {}",
                        out.name,
                        trunc(&out.error, 240)
                    ));
                }
                slot_done(tl, idx, &out, problem, elapsed);
                trace.spec_hits += hits;
                w2_ordered[idx] = Some(out);
            }
        } else {
            let total_w2 = w2_role_specs.len();
            let mut set_w2 = JoinSet::new();
            for (idx, (name, kind, spec)) in w2_role_specs.into_iter().enumerate() {
                set_w2.spawn(run_slot(
                    ctx.clone(),
                    tl.clone(),
                    idx,
                    name.into(),
                    kind.into(),
                    2,
                    spec,
                    shared_sys.clone(),
                    problem.to_owned(),
                    w2_timeout,
                    ctx.max_pal_repairs,
                ));
            }
            let mut w2_valid_pals: Vec<Outcome> = vec![];
            let collect_w2: Result<()> = async {
                while let Some(j) = set_w2.join_next().await {
                    let mut completed = vec![j??];
                    while let Some(ready) = set_w2.try_join_next() {
                        completed.push(ready??);
                    }
                    completed.sort_by_key(|(idx, ..)| *idx);
                    for (idx, out, hits, elapsed) in completed {
                        if !out.error.is_empty() {
                            trace.graveyard.push(format!(
                                "[{}] FAILED: {}",
                                out.name,
                                trunc(&out.error, 240)
                            ));
                        }
                        slot_done(tl, idx, &out, problem, elapsed);
                        trace.spec_hits += hits;
                        if is_valid_pal(problem, &out) {
                            w2_valid_pals.push(out.clone());
                        }
                        w2_ordered[idx] = Some(out);
                    }
                    if set_w2.is_empty() || w2_valid_pals.is_empty() {
                        continue;
                    }
                    let refs: Vec<&Outcome> = w2_valid_pals.iter().collect();
                    let w2_cl = cluster(&ctx.light_pool, &refs).await?;
                    let mut abort_info: Option<(String, String)> = None;
                    if let Some((top, members)) = w2_cl.first() {
                        if members.len() >= 2 {
                            abort_info =
                                Some((top.clone(), format!("2/{total_w2} Wave-2 PAL consensus")));
                        } else if w2_mode == "single_pal" && w2_cl.len() == 1 {
                            if let Some(ref w1_ans) = w1_single_ans {
                                let mut unanchored_match = false;
                                for p in &w2_valid_pals {
                                    if is_unanchored_w2(&p.name)
                                        && equiv(&ctx.light_pool, &p.norm_answer, w1_ans).await?
                                    {
                                        unanchored_match = true;
                                        break;
                                    }
                                }
                                if unanchored_match {
                                    let mut ana_contradicts = false;
                                    for a in &w1_ana_answers {
                                        if !equiv(&ctx.light_pool, a, w1_ans).await? {
                                            ana_contradicts = true;
                                            break;
                                        }
                                    }
                                    if !ana_contradicts {
                                        abort_info = Some((
                                            w1_ans.clone(),
                                            "2 independent unanchored PALs agreed in Wave 2".into(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    if let Some((ans, reason)) = abort_info {
                        tl.emit("consensus", "", 0, &ans);
                        trace.early_aborted = true;
                        tl.progress(json!({
                            "engine":"reason", "event":"early_abort", "cancelled":set_w2.len(),
                            "elapsed_s":round_seconds(start.elapsed().as_secs_f64()),
                            "consensus_answer":ans, "reason":reason,
                        }));
                        break;
                    }
                }
                Ok(())
            }
            .await;
            set_w2.shutdown().await;
            collect_w2?;
        }
        for o in w2_ordered.into_iter().flatten() {
            trace.wave2.push(o);
        }

        // Stage 3: Streaming Wave 3 (ONLY when 0 valid PALs across BOTH Wave 1 & Wave 2)
        let any_valid_pal = trace
            .wave1
            .iter()
            .chain(trace.wave2.iter())
            .any(|o| is_valid_pal(problem, o));
        if !any_valid_pal {
            wave3(&ctx, tl, &mut trace, problem, &shared_sys, deep, start).await?;
        }
    }

    adjudicate(
        &ctx,
        tl,
        &mut trace,
        problem,
        &shared_sys,
        need_wave2,
        enable_wave2,
        base_cancelled,
        start,
    )
    .await?;
    Ok(trace)
}

async fn wave3(
    ctx: &Arc<Ctx>,
    tl: &Timeline,
    trace: &mut Trace,
    problem: &str,
    shared_sys: &str,
    deep: bool,
    start: Instant,
) -> Result<()> {
    let w3_tb_pal = if deep { 1200 } else { 1000 };
    let w3_tb_deep = if deep { 2200 } else { 1800 };
    let w3_pitfalls = dedup_nonempty(
        trace
            .wave1
            .iter()
            .chain(trace.wave2.iter())
            .filter(|o| !o.error.is_empty() && o.error != "cancelled_early_consensus")
            .map(|o| non_anchoring_error_hint(&o.error)),
        3,
    );
    let w3_pitfall_note = if w3_pitfalls.is_empty() {
        String::new()
    } else {
        format!(
            "\n\n[Prior failure modes to avoid: {}]",
            w3_pitfalls.join(" | ")
        )
    };
    let w3_role_specs = vec![
        (
            "w3_pal_numeric_exact",
            "pal",
            spec_for(
                shared_sys,
                format!(
                    "PROBLEM:\n{}{}\n\nPROTOCOL (w3_pal_numeric_exact):\n{}",
                    problem.trim(),
                    w3_pitfall_note,
                    W3_NUMERIC_EXACT_CARD
                ),
                "w3_pal_numeric_exact".into(),
                0.20,
                808,
                w3_tb_pal,
                2400,
            ),
        ),
        (
            "w3_analytical_deep_a",
            "analytical",
            CallSpec {
                messages: vec![
                    ("system".into(), MATH_SYS.into()),
                    (
                        "user".into(),
                        format!(
                            "PROBLEM:\n{}\n\nPROTOCOL (w3_analytical_deep_a):\n{}",
                            problem.trim(),
                            W3_ANALYTICAL_DEEP_A_CARD
                        ),
                    ),
                ],
                tag: "w3_analytical_deep_a".into(),
                max_tokens: 4096,
                temperature: 0.20,
                seed: Some(909),
                enable_thinking: true,
                thinking_budget: Some(w3_tb_deep),
                loop_guard: true,
                ..Default::default()
            },
        ),
        (
            "w3_analytical_deep_b",
            "analytical",
            CallSpec {
                messages: vec![
                    ("system".into(), MATH_SYS.into()),
                    (
                        "user".into(),
                        format!(
                            "PROBLEM:\n{}\n\nPROTOCOL (w3_analytical_deep_b):\n{}",
                            problem.trim(),
                            W3_ANALYTICAL_DEEP_B_CARD
                        ),
                    ),
                ],
                tag: "w3_analytical_deep_b".into(),
                max_tokens: 4096,
                temperature: 0.55,
                seed: Some(1010),
                enable_thinking: true,
                thinking_budget: Some(w3_tb_deep),
                loop_guard: true,
                ..Default::default()
            },
        ),
    ];

    let w3_timeout = ctx.sandbox_timeout_s + 6.0;
    let w3_pal_repairs = if ctx.max_pal_repairs > 0 {
        ctx.max_pal_repairs.max(2)
    } else {
        0
    };
    let mut w3_ordered: Vec<Option<Outcome>> = vec![None; w3_role_specs.len()];

    if ctx.serial_attempts {
        for (idx, (name, kind, spec)) in w3_role_specs.into_iter().enumerate() {
            let repairs = if kind == "pal" { w3_pal_repairs } else { 0 };
            let (_, out, hits, elapsed) = run_slot(
                ctx.clone(),
                tl.clone(),
                idx,
                name.into(),
                kind.into(),
                3,
                spec,
                shared_sys.to_owned(),
                problem.to_owned(),
                w3_timeout,
                repairs,
            )
            .await?;
            slot_done(tl, idx, &out, problem, elapsed);
            trace.spec_hits += hits;
            w3_ordered[idx] = Some(out);
        }
    } else {
        let mut set_w3 = JoinSet::new();
        for (idx, (name, kind, spec)) in w3_role_specs.into_iter().enumerate() {
            let repairs = if kind == "pal" { w3_pal_repairs } else { 0 };
            set_w3.spawn(run_slot(
                ctx.clone(),
                tl.clone(),
                idx,
                name.into(),
                kind.into(),
                3,
                spec,
                shared_sys.to_owned(),
                problem.to_owned(),
                w3_timeout,
                repairs,
            ));
        }
        let mut w3_done_valid: Vec<Outcome> = vec![];
        let collect_w3: Result<()> = async {
            while let Some(j) = set_w3.join_next().await {
                let mut completed = vec![j??];
                while let Some(ready) = set_w3.try_join_next() {
                    completed.push(ready??);
                }
                completed.sort_by_key(|(idx, ..)| *idx);
                for (idx, out, hits, elapsed) in completed {
                    slot_done(tl, idx, &out, problem, elapsed);
                    trace.spec_hits += hits;
                    if is_valid_any(problem, &out) {
                        w3_done_valid.push(out.clone());
                    }
                    w3_ordered[idx] = Some(out);
                }
                if !set_w3.is_empty() && w3_done_valid.len() >= 2 {
                    let refs: Vec<&Outcome> = w3_done_valid.iter().collect();
                    let w3_cl = cluster(&ctx.light_pool, &refs).await?;
                    if let Some((top, members)) = w3_cl.first() {
                        if members.len() >= 2 {
                            tl.emit("consensus", "", 0, top);
                            trace.early_aborted = true;
                            tl.progress(json!({
                                "engine":"reason", "event":"early_abort", "cancelled":set_w3.len(),
                                "elapsed_s":round_seconds(start.elapsed().as_secs_f64()),
                                "consensus_answer":top, "reason":"2/3 Wave-3 consensus",
                            }));
                            break;
                        }
                    }
                }
            }
            Ok(())
        }
        .await;
        set_w3.shutdown().await;
        collect_w3?;
    }
    for o in w3_ordered.into_iter().flatten() {
        trace.wave2.push(o);
    }
    Ok(())
}

type ScoredCluster = (f64, usize, String, Vec<usize>);

async fn score_all(
    ctx: &Arc<Ctx>,
    trace: &Trace,
    problem: &str,
) -> Result<(Vec<Outcome>, Vec<ScoredCluster>)> {
    let combined: Vec<Outcome> = trace
        .wave1
        .iter()
        .chain(trace.wave2.iter())
        .cloned()
        .collect();
    let mut valid: Vec<Outcome> = combined
        .iter()
        .filter(|o| is_valid_any(problem, o))
        .cloned()
        .collect();
    if valid.is_empty() {
        valid = combined
            .iter()
            .filter(|o| !o.norm_answer.is_empty() && looks_like_concise_answer(&o.norm_answer))
            .cloned()
            .collect();
    }
    let refs: Vec<&Outcome> = valid.iter().collect();
    let clusters = cluster(&ctx.light_pool, &refs).await?;
    let mut scored: Vec<ScoredCluster> = clusters
        .into_iter()
        .map(|(rep, m)| {
            let mut w: f64 = m.iter().map(|&i| branch_weight(&valid[i])).sum();
            let pal_count = m
                .iter()
                .filter(|&&i| is_valid_pal(problem, &valid[i]))
                .count();
            let w2_pal = m
                .iter()
                .filter(|&&i| valid[i].wave == 2 && is_valid_pal(problem, &valid[i]))
                .count();
            let unanchored_pal = m
                .iter()
                .filter(|&&i| is_unanchored_w2(&valid[i].name) && is_valid_pal(problem, &valid[i]))
                .count();
            if w2_pal >= 2 {
                w += 3.5;
            }
            if unanchored_pal >= 1 {
                w += 0.35;
            }
            (w, pal_count, rep, m)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.1.cmp(&a.1))
    });
    Ok((valid, scored))
}

fn emit_done(tl: &Timeline, trace: &mut Trace, ctx: &Ctx, base_cancelled: i64, start: Instant) {
    let cc = (ctx.stats.cancelled_calls.load(Ordering::SeqCst) - base_cancelled).max(0);
    trace.cancelled_calls = cc;
    trace.usage_complete = cc == 0;
    tl.progress(json!({
        "engine":"reason", "event":"done",
        "elapsed_s":round_seconds(start.elapsed().as_secs_f64()),
        "verified":trace.verified,
        "cancelled_calls":trace.cancelled_calls,
        "usage_complete":trace.usage_complete,
        "summary":format!("{} -> {}", trace.consensus_type, trace.final_answer),
    }));
}

#[allow(clippy::too_many_arguments)]
async fn adjudicate(
    ctx: &Arc<Ctx>,
    tl: &Timeline,
    trace: &mut Trace,
    problem: &str,
    shared_sys: &str,
    need_wave2: bool,
    enable_wave2: bool,
    base_cancelled: i64,
    start: Instant,
) -> Result<()> {
    let (mut valid, mut scored) = score_all(ctx, trace, problem).await?;
    if scored.is_empty() {
        let combined: Vec<&Outcome> = trace.wave1.iter().chain(trace.wave2.iter()).collect();
        // Python len() counts Unicode characters and max() retains the first tie.
        let best = combined
            .iter()
            .rev()
            .max_by_key(|o| o.raw_content.chars().count())
            .copied();
        let work = best
            .map(|b| trunc(&b.raw_content, 3500))
            .unwrap_or_default();
        let prompt = format!("PROBLEM:\n{}\n\nWORK:\n{work}\n\nExtract ONLY the exact final answer cleanly. End with `ANSWER: <value>`.", problem.trim());
        let schema: Value = json!({
            "type": "object",
            "properties": {
                "final_answer": {"type": "string"},
                "answer_type": {"type": "string", "enum": ["integer", "fraction", "float", "boolean", "string", "expression", "list"]},
                "confidence_notes": {"type": "string"}
            },
            "required": ["final_answer", "answer_type", "confidence_notes"],
            "additionalProperties": false
        });
        let spec = CallSpec {
            messages: vec![("user".into(), prompt)],
            tag: "reason_fallback_extract".into(),
            max_tokens: 256,
            temperature: 0.0,
            enable_thinking: false,
            json_schema: Some(schema),
            schema_name: "answer_extract".into(),
            ..Default::default()
        };
        let r = ctx.endpoints[0]
            .complete(&spec, "reason_fallback_extract", tl, &ctx.stats, None)
            .await;
        if r.ok() {
            trace.final_answer = ctx.light_pool.fallback_answer(&r.content).await?;
            trace.consensus_type = "fallback_extract".into();
        } else {
            trace.final_answer.clear();
            trace.consensus_type = "fallback_extract_failed".into();
        }
        trace.final_explanation = best.map(|out| out.raw_content.clone()).unwrap_or_default();
        emit_done(tl, trace, ctx, base_cancelled, start);
        return Ok(());
    }

    let (_, winner_pals, mut winner, mut members) = scored[0].clone();
    let close_margin = if winner_pals <= 1 { 2.25 } else { 1.5 };

    // Stage 4 (conditional, 1 SINGLE call): Executable Verification Arbiter on close ties!
    if enable_wave2 && scored.len() >= 2 && (scored[0].0 - scored[1].0) <= close_margin {
        let (ans_a, mem_a) = (scored[0].2.clone(), scored[0].3.clone());
        let (ans_b, mem_b) = (scored[1].2.clone(), scored[1].3.clone());
        let code_of = |m: &[usize]| {
            trunc(
                &m.iter()
                    .map(|&i| &valid[i])
                    .find(|o| !o.code.is_empty())
                    .map(|o| o.code.clone())
                    .unwrap_or_else(|| valid[m[0]].raw_content.clone()),
                2200,
            )
        };
        let (code_a, code_b) = (code_of(&mem_a), code_of(&mem_b));
        let arb_prompt = format!(
            "PROBLEM:\n{}\n\nCANDIDATE A (Answer: {ans_a}):\n{code_a}\n\nCANDIDATE B (Answer: {ans_b}):\n{code_b}\n\nCompare Candidate A and Candidate B against EVERY word and constraint in the problem. Check for off-by-1, 2x symmetry/double-counting, or missed edge conditions. If verifiable computationally (exact Python or 50-digit `mpmath`/`numpy` — no `scipy`), output a short fenced ```python``` script printing `ANSWER: <exact_value>`; otherwise give a crisp derivation ending with `WINNER: A` or `WINNER: B` and `ANSWER: <exact_value>`.",
            problem.trim()
        );
        let arb_spec = CallSpec {
            messages: vec![
                ("system".into(), shared_sys.into()),
                ("user".into(), arb_prompt),
            ],
            tag: "reason_exec_arbiter".into(),
            max_tokens: 3200,
            temperature: 0.0,
            seed: Some(909),
            enable_thinking: true,
            thinking_budget: Some(1200),
            loop_guard: true,
            ..Default::default()
        };
        let ep = ctx.ep(0);
        let (arb_res, cand) = complete_with_speculation(
            ctx,
            tl,
            &ep,
            &arb_spec,
            "reason_exec_arbiter",
            ctx.sandbox_timeout_s,
            true,
        )
        .await;
        let mut arb_out = mk_outcome("reason_exec_arbiter", 3, "pal", &arb_res, &ep.base_url);
        if arb_res.ok() {
            let code_arb = ctx.light_pool.extract(&arb_res.content).await?;
            if !code_arb.is_empty() {
                let hit = execute_pal(
                    ctx,
                    tl,
                    &mut arb_out,
                    "reason_exec_arbiter",
                    ctx.sandbox_timeout_s,
                    cand,
                )
                .await?;
                trace.spec_hits += usize::from(hit);
                if ctx.max_pal_repairs > 0 && !is_valid_pal(problem, &arb_out) {
                    trace.spec_hits += repair_pal_outcome_inplace(
                        ctx,
                        tl,
                        &ep,
                        shared_sys,
                        problem,
                        &mut arb_out,
                        "reason_exec_arbiter",
                        ctx.sandbox_timeout_s,
                        ctx.max_pal_repairs,
                        1909,
                    )
                    .await?;
                }
            } else {
                arb_out.kind = "analytical".into();
                let (raw_arb, norm_arb) = ctx.light_pool.prose(&arb_res.content).await?;
                arb_out.raw_answer = raw_arb;
                arb_out.norm_answer = norm_arb;
            }
        }
        let arb_valid = is_valid_any(problem, &arb_out);
        let arb_pal = is_valid_pal(problem, &arb_out);
        trace.wave2.push(arb_out);

        if arb_valid {
            (valid, scored) = score_all(ctx, trace, problem).await?;
            let (_, _, w_ans, w_mem) = scored[0].clone();
            winner = w_ans;
            members = w_mem;
            trace.consensus_type = if arb_pal {
                "exec_arbiter_pal".into()
            } else {
                "exec_arbiter_proof".into()
            };
        } else if !arb_res.ok() {
            trace.consensus_type = "exec_arbiter_failed_default_A".into();
        } else if arb_res.content.to_uppercase().contains("WINNER: B") {
            winner = ans_b;
            members = mem_b;
            trace.consensus_type = "exec_arbiter_B".into();
        } else {
            trace.consensus_type = "exec_arbiter_A".into();
        }
    } else if trace.wave2_triggered {
        trace.consensus_type = format!("wave2_verified ({winner_pals} PAL)");
    } else if need_wave2 && !enable_wave2 {
        trace.consensus_type = format!("wave1_only ({winner_pals} PAL)");
    } else {
        trace.consensus_type = format!("wave1_consensus ({winner_pals} PAL)");
    }

    trace.verified = members.iter().any(|&i| is_valid_pal(problem, &valid[i]));
    if trace.wave2_triggered {
        let first_pal = trace.wave1.iter().find(|o| is_valid_pal(problem, o));
        trace.recovered_from_disagreement = match first_pal {
            Some(pal) => !equiv(&ctx.light_pool, &pal.norm_answer, &winner).await?,
            None => true,
        };
    }
    let best = members
        .iter()
        .rev()
        .map(|&i| &valid[i])
        .max_by_key(|m| (m.wave, m.verified_constraints))
        .unwrap();
    trace.final_explanation = format!(
        "Verified Answer: **{winner}**\n\nVerification: {} ({}/{} agreeing branches)\n",
        trace.consensus_type,
        members.len(),
        valid.len()
    );
    let preview = trunc(best.exec_stdout.trim(), 800);
    if !preview.is_empty() {
        trace.final_explanation.push_str(&format!(
            "\nVerification Output (`{}`):\n```\n{preview}\n```",
            best.name
        ));
    }
    trace.final_answer = winner;
    emit_done(tl, trace, ctx, base_cancelled, start);
    Ok(())
}

/// Run upstream's published temperature schedules at widths 4 and 8. Other
/// widths keep the generic maj arm's repeating four-temperature schedule.
/// Verifier errors propagate to the caller so an incomplete vote can be excluded.
pub async fn majority_vote(
    ctx: Arc<Ctx>,
    tl: &Timeline,
    prompt: &str,
    n: usize,
) -> Result<(String, Value)> {
    let temps = if n == 8 {
        &[0.20, 0.30, 0.40, 0.50, 0.35, 0.45, 0.55, 0.60][..]
    } else {
        &[0.25, 0.55, 0.45, 0.35][..]
    };
    let cfgs: Vec<(i64, f64)> = (0..n)
        .map(|i| (101 * (i as i64 + 1), temps[i % temps.len()]))
        .collect();
    let specs: Vec<CallSpec> = cfgs
        .iter()
        .enumerate()
        .map(|(i, (seed, temp))| CallSpec {
            messages: vec![("user".into(), prompt.to_string())],
            tag: format!("maj_s{i}"),
            max_tokens: 4096,
            temperature: *temp,
            top_p: 0.95,
            top_k: 20,
            seed: Some(*seed),
            enable_thinking: true,
            thinking_budget: Some(1000),
            loop_guard: true,
            ..Default::default()
        })
        .collect();
    let results = batch(&ctx, tl, specs).await;
    let mut branches = Vec::with_capacity(n);
    let mut candidates = vec![];
    let mut valid_count = 0;
    for (i, ((_, temp), (res, _))) in cfgs.iter().zip(results.iter()).enumerate() {
        let text = if res.ok() { res.content.as_str() } else { "" };
        let (norm, integer) = ctx.light_pool.aime_candidate(text).await?;
        let valid = !integer.is_empty();
        branches.push(json!({"slot": i, "temp": temp, "norm": norm, "valid_aime_int": integer}));
        if !norm.is_empty() {
            valid_count += usize::from(valid);
            candidates.push((i, *temp, if valid { integer } else { norm }, valid));
        }
    }
    // Rank by most votes, then lowest temperature, then earliest slot.
    struct Cluster {
        answer: String,
        count: usize,
        min_temp: f64,
        first_slot: usize,
    }
    let mut clusters: Vec<Cluster> = vec![];
    for (slot, temp, answer, valid) in candidates {
        if valid_count != 0 && !valid {
            continue;
        }
        let mut found = None;
        for c in &mut clusters {
            if c.answer == answer || (!valid && equiv(&ctx.light_pool, &c.answer, &answer).await?) {
                found = Some(c);
                break;
            }
        }
        if let Some(c) = found {
            c.count += 1;
            c.min_temp = c.min_temp.min(temp);
        } else {
            clusters.push(Cluster {
                answer,
                count: 1,
                min_temp: temp,
                first_slot: slot,
            });
        }
    }
    clusters.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then(a.min_temp.total_cmp(&b.min_temp))
            .then(a.first_slot.cmp(&b.first_slot))
    });
    let first = clusters.first();
    let winner_count = first.map_or(0, |c| c.count);
    let counts: serde_json::Map<_, _> = clusters
        .iter()
        .map(|c| (c.answer.clone(), json!(c.count)))
        .collect();
    Ok((
        first.map_or_else(String::new, |c| c.answer.clone()),
        json!({
            "valid_count": valid_count, "winner_count": winner_count,
            "tie_broken_by_temp": clusters.get(1).is_some_and(|c| c.count == winner_count),
            "vote_counts": counts, "per_branch": branches, "used_fallback": valid_count == 0,
        }),
    ))
}

pub(crate) async fn extract_prose_candidate(light: &VerifierPool, text: &str) -> Result<String> {
    let v = light
        .call(
            json!({"op": "aime_prose", "content": text}),
            std::time::Duration::from_secs(30),
        )
        .await?;
    v["norm"]
        .as_str()
        .map(String::from)
        .ok_or_else(|| anyhow::anyhow!("AIME answer extraction failed: {v}"))
}

pub fn aime_int(norm: &str) -> String {
    if norm.chars().all(|c| c.is_ascii_digit()) && !norm.is_empty() {
        if let Ok(v) = norm.parse::<u64>() {
            if v <= 999 {
                return v.to_string();
            }
        }
    }
    String::new()
}

/// Grade with the upstream Python routine. A grader failure returns an error.
pub async fn grade_aime(
    light: &VerifierPool,
    predicted: &str,
    expected: &str,
) -> Result<(bool, String)> {
    light.grade_aime(predicted, expected).await
}
