//! Answer clustering, early-abort rule and weighting, ported from
//! flash_forge/reason_forge.py. Integer / plain-rational equivalence runs natively;
//! anything that needs SymPy goes to a Python worker running Cortheon's own
//! `_answers_equivalent`, so results match Cortheon exactly.

use crate::verifier::VerifierPool;
use regex::Regex;
use std::sync::OnceLock;

#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub name: String,
    pub wave: i32,
    pub kind: String,
    pub raw_content: String,
    pub reasoning: String,
    pub code: String,
    /// Some(ok) when the script was executed
    pub exec_ok: Option<bool>,
    pub exec_stdout: String,
    pub raw_answer: String,
    pub norm_answer: String,
    pub verified_constraints: bool,
    pub error: String,
    pub latency_s: f64,
    pub exec_elapsed_s: f64,
    pub completion_tokens: i64,
    pub endpoint: String,
}

fn re(cell: &'static OnceLock<Regex>, pat: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pat).unwrap())
}

static INT_RE: OnceLock<Regex> = OnceLock::new();
static RAT_RE: OnceLock<Regex> = OnceLock::new();
static PFRAC_RE: OnceLock<Regex> = OnceLock::new();
static INT_OR_POS_FRAC_RE: OnceLock<Regex> = OnceLock::new();
static INT_EXPECTED_RE: OnceLock<Regex> = OnceLock::new();
static COUNT_INT_RE: OnceLock<Regex> = OnceLock::new();
static NON_INT_PROMPT_RE: OnceLock<Regex> = OnceLock::new();
static MULTI_VALUE_PROMPT_RE: OnceLock<Regex> = OnceLock::new();
static MULTI_NUM_GARBAGE_RE: OnceLock<Regex> = OnceLock::new();
static INT_RANGE_RE: OnceLock<Regex> = OnceLock::new();
static REMAINDER_MOD_RE: OnceLock<Regex> = OnceLock::new();
static SANDBOX_PATH_RE: OnceLock<Regex> = OnceLock::new();
static PY_EXC_RE: OnceLock<Regex> = OnceLock::new();

pub fn is_int(s: &str) -> bool {
    re(&INT_RE, r"^-?\d+$").is_match(s)
}

pub fn looks_like_concise_answer(val: &str) -> bool {
    let s = val.trim();
    !s.is_empty()
        && s.chars().count() <= 80
        && !s.contains('?')
        && s.split_whitespace().count() <= 6
}

fn py_repr_str(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{s}\"")
    } else {
        format!("'{}'", s.replace('\'', "\\'"))
    }
}

pub fn extract_int_bounds(problem: &str) -> Option<(i128, i128)> {
    let range_re = re(
        &INT_RANGE_RE,
        r"(?i)integer\s*(?:\(\s*(-?\d+)\s*(?:to|\.\.|-)\s*(-?\d+)\s*\)|from\s+(-?\d+)\s+to\s+(-?\d+)|between\s+(-?\d+)\s+and\s+(-?\d+))",
    );
    let rem_re = re(
        &REMAINDER_MOD_RE,
        r"(?is)remainder\s+when\b.{0,120}\bdivided\s+by\s+(\d+)",
    );
    let mut lo: Option<i128> = None;
    let mut hi: Option<i128> = None;
    for caps in range_re.captures_iter(problem) {
        let vals: Vec<i128> = caps
            .iter()
            .skip(1)
            .flatten()
            .filter_map(|m| m.as_str().parse::<i128>().ok())
            .collect();
        if vals.len() == 2 && vals[0] <= vals[1] {
            lo = Some(lo.map_or(vals[0], |cur| cur.max(vals[0])));
            hi = Some(hi.map_or(vals[1], |cur| cur.min(vals[1])));
        }
    }
    for caps in rem_re.captures_iter(problem) {
        if let Some(Ok(m)) = caps.get(1).map(|m| m.as_str().parse::<i128>()) {
            if m >= 2 {
                lo = Some(lo.map_or(0, |cur| cur.max(0)));
                hi = Some(hi.map_or(m - 1, |cur| cur.min(m - 1)));
            }
        }
    }
    match (lo, hi) {
        (Some(a), Some(b)) if a <= b => Some((a, b)),
        _ => None,
    }
}

/// Port of reason_forge._format_rejection_reason.
pub fn format_rejection_reason(problem: &str, norm_answer: &str) -> String {
    if norm_answer.is_empty() {
        return "empty answer".into();
    }
    let cleaned = norm_answer.trim();
    if matches!(
        cleaned.to_ascii_lowercase().as_str(),
        "nan" | "inf" | "-inf" | "+inf" | "none" | "null"
    ) {
        return format!("invalid non-finite/null value {}", py_repr_str(cleaned));
    }
    if !looks_like_concise_answer(cleaned)
        && !re(&INT_OR_POS_FRAC_RE, r"^-?\d+(?:/\d+)?$").is_match(cleaned)
    {
        return "output looks like rambling prose instead of a concise exact value".into();
    }
    let multi_garbage = re(
        &MULTI_NUM_GARBAGE_RE,
        r"^-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?)+$",
    );
    let multi_prompt = re(
        &MULTI_VALUE_PROMPT_RE,
        r"(?i)(?:ordered\s+pair|tuple|list\s+of|comma[- ]separated|all\s+values\s+of|coordinates\s+of|two\s+numbers|space[- ]separated)",
    );
    if multi_garbage.is_match(cleaned) && !multi_prompt.is_match(problem) {
        return format!(
            "multi-number stdout dump {}; print a single exact value",
            py_repr_str(cleaned)
        );
    }
    let int_expected = re(
        &INT_EXPECTED_RE,
        r"(?is)(?:ANSWER\s*[:=]\s*<\s*int(?:eger)?\s*>|exact\s+integer|is\s+an\s+integer\b|integer\s+from\s+\d+\s+to\s+\d+|remainder\s+when\b.{0,120}\bdivided\s+by\s+\d+|greatest\s+(?:possible\s+)?(?:positive\s+)?integer|least\s+(?:possible\s+)?(?:positive\s+)?integer|smallest\s+(?:possible\s+)?(?:positive\s+)?integer|largest\s+(?:possible\s+)?(?:positive\s+)?integer|sum\s+of\s+all\s+(?:possible\s+)?(?:positive\s+)?integers|relatively\s+prime\s+positive\s+integers.{0,120}\b(?:find|compute|determine)\s+[a-z]\s*\+\s*[a-z]\b)",
    );
    let count_int = re(
        &COUNT_INT_RE,
        r"(?i)(?:\bfind\s+the\s+number\s+of\b|\bhow\s+many\b)",
    );
    let non_int = re(
        &NON_INT_PROMPT_RE,
        r"(?i)(?:\bprobability\b|\bexpected\b|\baverage\b|\bfraction\b|\brational\b|\bdecimal\b|\bratio\b|\bpercentage\b)",
    );
    let expects_int = int_expected.is_match(problem)
        || (count_int.is_match(problem) && !non_int.is_match(problem));
    if expects_int {
        if !is_int(cleaned) {
            return format!("expected an exact integer, got {}", py_repr_str(cleaned));
        }
        if let Some((lo, hi)) = extract_int_bounds(problem) {
            if let Ok(v) = cleaned.parse::<i128>() {
                if v < lo || v > hi {
                    return format!("integer {v} is outside the required range [{lo}, {hi}]");
                }
            }
        }
    }
    String::new()
}

/// Port of reason_forge._answer_satisfies_prompt_format.
pub fn format_ok(problem: &str, norm: &str) -> bool {
    format_rejection_reason(problem, norm).is_empty()
}

/// Port of reason_forge._is_suspect_empty_zero.
pub fn is_suspect_empty_zero(problem: &str, ans: &str) -> bool {
    let rem_re = re(
        &REMAINDER_MOD_RE,
        r"(?is)remainder\s+when\b.{0,120}\bdivided\s+by\s+(\d+)",
    );
    ans == "0" && !rem_re.is_match(problem)
}

/// Port of reason_forge._sanitize_sandbox_diag.
pub fn sanitize_sandbox_diag(text: &str, limit: usize) -> String {
    if text.is_empty() {
        return String::new();
    }
    let path_re = re(
        &SANDBOX_PATH_RE,
        r#"(?:/Users/[^\s'"]+|/private/var/[^\s'"]+|/tmp/[^\s'"]+|/home/[^\s'"]+)"#,
    );
    let cleaned = path_re.replace_all(text.trim(), "<sandbox>");
    let count = cleaned.chars().count();
    if count > limit {
        let start = cleaned
            .char_indices()
            .nth(count - limit)
            .map_or(0, |(idx, _)| idx);
        format!("...(truncated)...\n{}", &cleaned[start..])
    } else {
        cleaned.into_owned()
    }
}

/// Port of reason_forge._non_anchoring_error_hint.
pub fn non_anchoring_error_hint(err: &str) -> String {
    let s = err.trim();
    if s.is_empty() {
        return String::new();
    }
    if s.starts_with("TIMEOUT") {
        return "TIMEOUT (avoid slow brute-force loops or symbolic sympy.solve; use exact DP, Z3, or 50-digit mpmath/numpy)".into();
    }
    let tail = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .next_back()
        .unwrap_or(s);
    if tail.starts_with("AssertionError") {
        return "AssertionError (constraint check failed)".into();
    }
    let exc_re = re(
        &PY_EXC_RE,
        r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b",
    );
    if let Some(caps) = exc_re.captures(tail) {
        return caps[1].to_owned();
    }
    if s.contains("no ANSWER line") {
        return "Missing `ANSWER: <value>` stdout line".into();
    }
    if s.contains("No valid Python") {
        return "Missing fenced ```python``` code block".into();
    }
    "Runtime/format failure".into()
}

/// Port of reason_forge._branch_weight.
pub fn branch_weight(o: &Outcome) -> f64 {
    if o.kind == "pal" {
        if o.exec_ok == Some(true) && !o.norm_answer.is_empty() {
            return 3.0 + if o.verified_constraints { 0.25 } else { 0.0 };
        }
        return 0.0;
    }
    if !o.norm_answer.is_empty() {
        1.25
    } else {
        0.0
    }
}

fn parse_rat(s: &str) -> Option<(i128, i128)> {
    let t: String = s.chars().filter(|c| *c != ' ').collect();
    match t.split_once('/') {
        Some((a, b)) => Some((a.parse().ok()?, b.parse().ok()?)),
        None => Some((t.parse().ok()?, 1)),
    }
}

/// Native subset of `_answers_equivalent`. Returns None when SymPy is required.
pub fn fast_equiv(a: &str, b: &str) -> Option<bool> {
    if a.is_empty() || b.is_empty() {
        return Some(false);
    }
    if a.contains('\\') || a.contains('$') || b.contains('\\') || b.contains('$') {
        return None;
    }
    let prep = |s: &str| -> Option<String> {
        let t = s.trim();
        if re(&PFRAC_RE, r"^\(\s*(-?\d+)\s*\)\s*/\s*\(\s*(-?\d+)\s*\)$").is_match(t) {
            return None;
        }
        if is_int(t) {
            return t.parse::<i128>().ok().map(|v| v.to_string());
        }
        Some(t.replace('^', "**"))
    };
    let pa = prep(a)?;
    let pb = prep(b)?;
    if pa.is_empty() || pb.is_empty() {
        return Some(false);
    }
    if pa.to_lowercase() == pb.to_lowercase() {
        return Some(true);
    }
    let rat = re(&RAT_RE, r"^-?\d+(?:\s*/\s*-?\d+)?$");
    if rat.is_match(&pa) && rat.is_match(&pb) {
        let (an, ad) = parse_rat(&pa)?;
        let (bn, bd) = parse_rat(&pb)?;
        if ad == 0 || bd == 0 {
            return Some(false);
        }
        return Some(an.checked_mul(bd)? == bn.checked_mul(ad)?);
    }
    None
}

pub async fn equiv(light: &VerifierPool, a: &str, b: &str) -> anyhow::Result<bool> {
    match fast_equiv(a, b) {
        Some(x) => Ok(x),
        None => light.equiv(a, b).await,
    }
}

/// Port of reason_forge._cluster_answers. Returns (representative, member indices).
pub async fn cluster(
    light: &VerifierPool,
    outs: &[&Outcome],
) -> anyhow::Result<Vec<(String, Vec<usize>)>> {
    let mut clusters: Vec<(String, Vec<usize>)> = vec![];
    for (i, o) in outs.iter().enumerate() {
        if o.norm_answer.is_empty() {
            continue;
        }
        let mut placed = false;
        for c in clusters.iter_mut() {
            if equiv(light, &c.0, &o.norm_answer).await? {
                c.1.push(i);
                if (o.norm_answer.contains('/') || is_int(&o.norm_answer)) && c.0.contains('.') {
                    c.0 = o.norm_answer.clone();
                }
                placed = true;
                break;
            }
        }
        if !placed {
            clusters.push((o.norm_answer.clone(), vec![i]));
        }
    }
    let key = |c: &(String, Vec<usize>)| {
        (
            c.1.len(),
            c.1.iter().map(|&i| branch_weight(outs[i])).sum::<f64>(),
        )
    };
    // Python: sort(key=(len, weight), reverse=True) -- stable, descending
    clusters.sort_by(|x, y| {
        let (kx, ky) = (key(x), key(y));
        ky.0.cmp(&kx.0)
            .then(ky.1.partial_cmp(&kx.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    Ok(clusters)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_equiv_matches_python_rules() {
        assert_eq!(fast_equiv("42", "042"), Some(true));
        assert_eq!(fast_equiv("1/2", "2/4"), Some(true));
        assert_eq!(fast_equiv("1/2", "1/3"), Some(false));
        assert_eq!(fast_equiv("7", "8"), Some(false));
        assert_eq!(fast_equiv("Alice", "alice"), Some(true));
        assert_eq!(fast_equiv("1/0", "1"), Some(false));
        assert_eq!(fast_equiv("sqrt(2)", "2**(1/2)"), None);
        assert_eq!(fast_equiv("\\frac{1}{2}", "1/2"), None);
        assert_eq!(fast_equiv("", "1"), Some(false));
    }
    #[test]
    fn format_rule() {
        let p = "Note: Every AIME answer is an integer from 000 to 999.";
        assert!(format_ok(p, "42"));
        assert!(!format_ok(p, "sqrt(2)"));
        assert!(format_ok("free form", "sqrt(2)"));
    }
}
