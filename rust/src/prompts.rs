//! Prompt construction ported from flash_forge/skill_loader.py and
//! flash_forge/reason_forge.py (cards and exemplars are read from the Cortheon
//! checkout). Use `cortheon-rs dump-prompts` to inspect the rendered messages.

use anyhow::{Context, Result};
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

pub const SHARED_SYS: &str = "You are a precision reasoning engine running inside a verified neuro-symbolic sandbox with Python 3, sympy, z3, fractions, itertools, math, and numpy available.\nNever guess arithmetic, combinatorics, or constraint satisfaction in prose when Python can compute and verify it exactly.";

pub const DEFAULT_SANDBOX_PKG_HINT: &str = "Python 3 stdlib (fractions, itertools, math, decimal, random), sympy, z3, numpy, mpmath. NOT installed (do NOT import): scipy, shapely, cvxpy, networkx";

pub const MATH_SYS: &str =
    "You are an IMO/Putnam gold-medalist mathematician. Be rigorous, concise, and exact.";

pub fn reason_shared_sys(pkg_hint: &str) -> String {
    format!(
        "You are a precision reasoning engine running inside a verified neuro-symbolic sandbox.\nEnvironment: {pkg_hint}.\nNever guess arithmetic, combinatorics, or constraint satisfaction in prose when Python can compute and verify it exactly."
    )
}

pub const W2_UNANCHORED_REREAD_CARD: &str = "Solve this problem completely fresh from first principles by re-reading EVERY sentence carefully.\nRules:\n- Quote each constraint as a `# C1: ...`, `# C2: ...` comment in Python so you cannot miss a subtle word ('at least' vs 'exactly', 'next to two other', inclusive vs exclusive, ordered vs unordered, 2x symmetry).\n- Write a clean, exact Python verification script (`int`, `fractions.Fraction`, `sympy`, `math`, `itertools`, or `z3`) that checks EVERY quoted constraint `# C1..Ck` with explicit `assert` statements.\n- Keep code compact (<85 lines). Print `VERIFIED`, then print `ANSWER: <exact_value>` on the LAST line of stdout.\n- Output ONLY one complete fenced ```python``` block.";

pub const W2_NUMERIC_Z3_CARD: &str = "Discard prior derivations and solve this problem cleanly from scratch using the fastest reliable tool in our sandbox (`z3`, `sympy`, `fractions.Fraction`, `numpy`, `mpmath` — NOTE: `scipy` is NOT installed!).\nRules:\n- Discrete / logic / LP / minimax / scheduling / exact combinatorics: use `z3` (`z3.Int`/`z3.Real`/`z3.Optimize()`) or exact DP / `Fraction` / `sympy.Matrix`.\n- Continuous geometry, coordinate placement, extrema/optimization, nonlinear/radical equations (`m + n*sqrt(p)`), or polynomial roots: DO NOT hang in symbolic `sympy.solve()`! Solve numerically to 40-50 digits with `mpmath` (`mpmath.mp.dps = 50`, `mpmath.findroot`, `mpmath.polyroots`, or pure-Python Weiszfeld / Nelder-Mead / grid-refine), verify residuals < 1e-25, snap to the exact integer / `Fraction` / `m + n*sqrt(p)` (via `mpmath.identify` or small-integer search checking residual < 1e-20), and verify all equations.\n- Geometric probability / expected values: compute exact pairwise expectation AND cross-check with a fast seeded `random.Random(42)` simulation (30000-50000 trials) to catch 2x symmetry/ordering mistakes.\n- Huge-index recurrences (e.g. n=2025): compute small exact `Fraction` terms k=1..10 first, discover & assert the exact closed-form / modular recurrence, then evaluate at large n.\n- Print `VERIFIED`, then print `ANSWER: <exact_value>` on the LAST line of stdout. Output ONLY one fenced ```python``` block.";

pub const W3_NUMERIC_EXACT_CARD: &str = "Prior symbolic or brute-force Python scripts failed or timed out. Solve this problem in a SHORT (<75 lines), ultra-fast numerical-verification Python script (`mpmath` with `mp.mp.dps = 50`, `numpy`, `fractions.Fraction`, `random`).\nCRITICAL RULES:\n- NEVER call slow symbolic `sympy.solve()` on nonlinear/geometry/radical systems and NEVER write huge brute-force loops.\n- NEVER `import scipy` (not installed — write 10 lines of pure Python / `mpmath` / `numpy` instead).\n- For geometry / optimization / roots: place coordinates numerically to 40-50 digits in `mpmath`, verify EVERY length/angle/equation residual < 1e-25, then snap the target quantity to exact integer / `Fraction` / `m + n*sqrt(p)` (residual < 1e-20).\n- For expected values / probability: combine exact symmetry/linearity of expectation with a fast `random.Random(42)` cross-check.\n- For huge-index recurrences: compute k=1..12 in exact `Fraction` to uncover & assert the closed form / period mod M.\n- Print `VERIFIED`, then print `ANSWER: <exact_value>` on the LAST line of stdout. Output ONLY one fenced ```python``` block.";

pub const W3_ANALYTICAL_DEEP_A_CARD: &str = "Solve this problem completely from first principles with a rigorous step-by-step mathematical proof (synthetic geometry, algebra, number theory, or combinatorics — do NOT write a script).\n- Check every constraint, boundary condition, symmetry factor, and arithmetic calculation twice.\n- End with `ANSWER: <exact_value>`.";

pub const W3_ANALYTICAL_DEEP_B_CARD: &str = "Solve this problem independently via an ALTERNATIVE mathematical approach (e.g. coordinate/trigonometric/algebraic if the obvious route is synthetic, or generating functions/bijection/linearity of expectation if obvious route is casework).\n- Explicitly check for off-by-2 symmetry, ordered-vs-unordered double-counting, and arithmetic slips.\n- End with `ANSWER: <exact_value>`.";

pub struct SkillPack {
    cards_dir: PathBuf,
    exemplars: Vec<Value>,
}

impl SkillPack {
    pub fn load(cortheon_src: &Path) -> Result<Self> {
        let skill = cortheon_src.join("flash_forge").join("_skill");
        let ex_path = skill.join("exemplars.json");
        let exemplars = std::fs::read_to_string(&ex_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        Ok(SkillPack {
            cards_dir: skill.join("cards"),
            exemplars,
        })
    }

    pub fn card(&self, name: &str) -> Result<String> {
        let p = self.cards_dir.join(format!("{name}.md"));
        let text = std::fs::read_to_string(&p)
            .with_context(|| format!("Missing skill micro-card: {p:?}"))?;
        // Python's read_text() applies universal newline translation to protocol cards.
        Ok(text.trim().replace("\r\n", "\n").replace('\r', "\n"))
    }

    /// Port of SkillPack.match_exemplars (stable sort, descending score).
    pub fn match_exemplars(&self, phase: &str, query: &str, limit: usize) -> String {
        static TOKENS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z0-9_]{3,}").unwrap());
        let q = query.to_lowercase();
        let q_tokens: HashSet<&str> = TOKENS.find_iter(&q).map(|m| m.as_str()).collect();
        let mut scored: Vec<(usize, &Value)> = vec![];
        for ex in &self.exemplars {
            if ex.get("phase").and_then(|p| p.as_str()) != Some(phase) {
                continue;
            }
            let tags: HashSet<String> = ex
                .get("tags")
                .and_then(|t| t.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                        .collect()
                })
                .unwrap_or_default();
            let score = q_tokens.iter().filter(|t| tags.contains(**t)).count();
            scored.push((score, ex));
        }
        if scored.is_empty() {
            return String::new();
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        scored
            .iter()
            .take(limit)
            .map(|(_, ex)| {
                format!(
                    "EXAMPLE ({}):\nInput: {}\nVerified Approach:\n{}",
                    ex.get("title").and_then(|x| x.as_str()).unwrap_or(phase),
                    ex.get("input").and_then(|x| x.as_str()).unwrap_or(""),
                    ex.get("output").and_then(|x| x.as_str()).unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

#[derive(Clone, Debug)]
pub struct Role {
    pub name: String,
    pub kind: String, // "pal" | "analytical"
    pub card: String,
    pub temp: f64,
    pub seed: i64,
    pub think: i64,
}

pub fn shared_user_prefix(skills: &SkillPack, problem: &str) -> String {
    let ex = skills.match_exemplars("pal_verify", problem, 1);
    let mut s = format!("PROBLEM:\n{}", problem.trim());
    if !ex.is_empty() {
        s.push_str("\n\n");
        s.push_str(&ex);
    }
    s
}

pub fn wave1_roles(skills: &SkillPack, n: usize, deep: bool) -> Result<Vec<Role>> {
    let think_pal = if deep { 1200 } else { 700 };
    let think_ana = if deep { 2000 } else { 1300 };
    let all = [
        ("pal_exact", "pal", "pal_exact", 0.25, 101, think_pal),
        ("pal_skeptic", "pal", "pal_skeptic", 0.45, 303, think_pal),
        ("pal_alt_z3", "pal", "pal_alt_z3", 0.60, 202, think_pal),
        (
            "analytical",
            "analytical",
            "reason_analytical",
            0.40,
            404,
            think_ana,
        ),
    ];
    all.iter()
        .take(n)
        .map(|(name, kind, card, t, s, tb)| {
            Ok(Role {
                name: name.to_string(),
                kind: kind.to_string(),
                card: skills.card(card)?,
                temp: *t,
                seed: *s,
                think: *tb,
            })
        })
        .collect()
}

pub struct AimeItem {
    pub id: String,
    pub prompt: String,
    pub expected: String,
}

const AIME_SUFFIX: &str = "\n\nNote: Every AIME answer is an integer from 000 to 999.\nEnd your final response with `ANSWER: <integer>`.";

pub(crate) fn aime_prompt(problem: &str) -> String {
    let problem = problem.trim();
    if problem.ends_with(AIME_SUFFIX) {
        problem.to_owned()
    } else {
        format!("{problem}{AIME_SUFFIX}")
    }
}

/// Port of bench/run_aime_ablation.load_aime2025.
pub fn load_aime2025(path: &Path, start: usize, end: usize) -> Result<Vec<AimeItem>> {
    let raw: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?,
    )?;
    let mut rows = Vec::with_capacity(raw.len());
    for (i, row) in raw.iter().enumerate() {
        let idx = as_i64(&row["problem_idx"])
            .with_context(|| format!("row {i}: missing or invalid problem_idx"))?;
        let answer = as_i64(&row["answer"])
            .filter(|a| (0..=999).contains(a))
            .with_context(|| format!("problem {idx}: expected an AIME answer from 0 to 999"))?;
        let problem = row["problem"]
            .as_str()
            .filter(|p| !p.trim().is_empty())
            .with_context(|| format!("problem {idx}: missing problem text"))?;
        rows.push((
            idx,
            AimeItem {
                id: format!("AIME25_{idx:02}"),
                prompt: aime_prompt(problem),
                expected: answer.to_string(),
            },
        ));
    }
    rows.sort_by_key(|(idx, _)| *idx);
    let items: Vec<_> = rows.into_iter().map(|(_, item)| item).collect();
    let e = if end == 0 {
        items.len()
    } else {
        end.min(items.len())
    };
    let s = start.min(e);
    Ok(items.into_iter().skip(s).take(e - s).collect())
}

fn as_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}
