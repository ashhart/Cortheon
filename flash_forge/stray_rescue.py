"""Defense-in-depth stray tool-call rescue for requests with no declared tools.

Adapted from `Maxrio9/loopcd-cortheon` (MIT, mirroring TensorFold Patch 0050
contributed by @CaryPalmerr) with polyglot C++/C/Rust/Go fence recognition for
Cortheon's God-Mode Suite.

Recovers stray `<tool_call>` blocks, inline tool-call JSON envelopes, leaked
Inkling control-token markup, and glued Python code into clean fenced code
blocks even when pointed at unpatched OpenAI-compatible backends.

Set ``CORTHEON_STRAY_RESCUE=0`` to disable.
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

_CODE_KEYS = ("code", "python", "script", "source", "command", "cmd", "input")
_UNAMBIGUOUS_CODE_KEYS = ("code", "python", "script", "source", "command", "cmd")
_PYTHON_NAMES = frozenset({
    "python",
    "ipython",
    "py",
    "code",
    "code_block",
    "code_interpreter",
    "execute_code",
    "run_code",
    "run_python",
    "python_exec",
    "exec",
    "execute",
    "jupyter",
    "repl",
})
_SHELL_NAMES = frozenset({
    "bash",
    "shell",
    "sh",
    "zsh",
    "terminal",
    "run_shell_command",
    "shell_command",
    "run_command",
    "execute_command",
})
_PY_STARTS = (
    "print(",
    "import ",
    "from ",
    "def ",
    "class ",
    "for ",
    "while ",
    "if ",
    "with ",
    "try:",
    "return ",
    "async ",
    "await ",
    "#",
    "@",
)
_METHOD_RECEIVER_BLOCKLIST = frozenset({
    "self",
    "cls",
    "super",
    "sys",
    "os",
    "math",
    "json",
    "re",
    "time",
    "window",
    "document",
    "console",
    "stdout",
    "stderr",
    "logger",
    "log",
})

_MARKERS = (
    ("<|message_model|>", "model"),
    ("<|message_user|>", "other"),
    ("<|message_system|>", "other"),
    ("<|message_tool|>", "other"),
    ("<|content_thinking|>", "thinking"),
    ("<|content_text|>", "content_text"),
    ("<|content_invoke_tool_text|>", "content_text"),
    ("<|content_tool_error|>", "content_text"),
    ("<|content_invoke_tool_json|>", "tool_json"),
    ("<|end_message|>", "end_message"),
    ("<|content_model_end_sampling|>", "end_sampling"),
)
_MARKER_RE = re.compile("|".join(re.escape(m) for m, _ in _MARKERS))
_MARKER_KIND = dict(_MARKERS)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_GLUED_PY_RE = re.compile(
    r"([.!?])(?=(?:print\(|import\s+[A-Za-z_]|from\s+[A-Za-z_]|def\s+[A-Za-z_]|class\s+[A-Za-z_]|for\s+[A-Za-z_]|while\s+|with\s+))"
)


@dataclass
class StrayRescueResult:
    """Result of scanning a no-tools completion for stray tool-call payloads."""

    text: str
    rescued_count: int = 0
    rescued_kinds: list[str] = field(default_factory=list)


def stray_rescue_enabled() -> bool:
    """Whether Cortheon's client-side stray-call rescue is active (default True)."""
    raw = os.environ.get("CORTHEON_STRAY_RESCUE", "").strip().lower()
    if raw in {"0", "false", "off", "no"}:
        return False
    return True


def _sep(before: str) -> str:
    if not before or before.endswith("\n\n"):
        return ""
    return "\n" if before.endswith("\n") else "\n\n"


def _fenced(before: str, lang: str, code: str) -> str:
    body = code.rstrip(" \t\r\n")
    return f"{_sep(before)}```{lang}\n{body}\n```\n"


def has_fence(text: str) -> bool:
    """True when *text* already holds a fenced block readable by a client."""
    i = 0
    while True:
        at = text.find("```", i)
        if at == -1:
            return False
        j = at + 3
        while j < len(text) and (text[j].isalnum() or text[j] in "_-+"):
            j += 1
        if j < len(text) and text[j] == "\n" and text.find("```", j) != -1:
            return True
        i = at + 3


def _dotted_end(s: str) -> int:
    i = 0
    n = len(s)
    while True:
        if i >= n or not (s[i].isalpha() or s[i] == "_"):
            return i - 1 if i > 0 and s[i - 1] == "." else i
        while i < n and (s[i].isalnum() or s[i] == "_"):
            i += 1
        if i < n and s[i] == ".":
            i += 1
        else:
            return i


def looks_python(text: str) -> bool:
    """True if the first line looks like a Python statement, call, index, or assignment."""
    first = text.split("\n", 1)[0].strip(" \t\r")
    if not first:
        return False
    if any(first.startswith(p) for p in _PY_STARTS):
        return True
    n = _dotted_end(first)
    if n == 0 or n >= len(first):
        return False
    if first[n] in ("(", "["):
        return True
    i = n
    while i < len(first) and first[i] == " ":
        i += 1
    if i + 1 < len(first) and first[i] in "+-*/%|&" and first[i + 1] == "=":
        return True
    return i < len(first) and first[i] == "=" and (i + 1 >= len(first) or first[i + 1] != "=")


def bare_call(body: str) -> bool:
    """True for a single-line call ``a.b(...)`` whose opening '(' closes at the end."""
    if "\n" in body or body.startswith("print("):
        return False
    n = _dotted_end(body)
    if n == 0 or n >= len(body) or body[n] != "(" or body[-1] != ")":
        return False
    depth = 0
    i = n
    while i < len(body):
        c = body[i]
        if c in ("'", '"'):
            i += 1
            while i < len(body) and body[i] != c:
                i += 2 if body[i] == "\\" else 1
            if i >= len(body):
                return False
            i += 1
            continue
        if c in ("(", "[", "{"):
            depth += 1
        elif c in (")", "]", "}"):
            if depth == 0:
                return False
            depth -= 1
            if depth == 0:
                return i == len(body) - 1
        i += 1
    return False


def _identifier(s: str) -> bool:
    if not s or not (s[0].isalpha() or s[0] == "_"):
        return False
    return all(c.isalnum() or c in "_-." for c in s)


def _string_after(s: str, key: str) -> Optional[str]:
    quoted = f'"{key}"'
    pos = 0
    while True:
        at = s.find(quoted, pos)
        if at == -1:
            return None
        pos = at + len(quoted)
        i = pos
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s) or s[i] != ":":
            continue
        i += 1
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s) or s[i] != '"':
            continue
        j = i + 1
        while j < len(s) and s[j] != '"':
            j += 2 if s[j] == "\\" else 1
        if j >= len(s):
            return None
        try:
            val = json.loads(s[i : j + 1])
        except json.JSONDecodeError:
            return None
        if isinstance(val, str):
            return val
    return None


def _strict_extract(payload: str, code_tool: bool) -> Optional[tuple[str, str, Optional[str]]]:
    try:
        doc = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(doc, dict):
        return None
    args = doc.get("args")
    if args is None:
        args = doc.get("arguments")
    if isinstance(args, str):
        try:
            parsed_args = json.loads(args)
            if isinstance(parsed_args, dict):
                args = parsed_args
        except json.JSONDecodeError:
            pass
    if not isinstance(args, dict):
        return None
    lang_raw = args.get("language")
    lang = lang_raw if isinstance(lang_raw, str) else None
    for k in _CODE_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return k, v, lang
    if code_tool and len(args) == 1:
        only_val = next(iter(args.values()))
        if isinstance(only_val, str) and only_val.strip():
            return "", only_val, lang
    return None


def _lenient_extract(payload: str) -> Optional[tuple[str, str, Optional[str]]]:
    lang = _string_after(payload, "language")
    for k in _CODE_KEYS:
        val = _string_after(payload, k)
        if val is not None and val.strip():
            return k, val, lang
    return None


def _pick_language(tool: str, key: str, code: str, lang: Optional[str]) -> str:
    if lang:
        low = lang.lower()
        if low in {"python", "py", "python3"}:
            return "python"
        if low in {"bash", "sh", "shell", "zsh"}:
            return "bash"
        if low in {"cpp", "c++", "cxx", "cc", "hpp"}:
            return "cpp"
        if low in {"c", "h"}:
            return "c"
        if low in {"rust", "rs"}:
            return "rust"
        if low in {"go", "golang"}:
            return "go"
    if tool.lower() in _PYTHON_NAMES:
        return "python"
    shell = tool.lower() in _SHELL_NAMES or key in {"command", "cmd"}
    return "bash" if (shell and not looks_python(code.strip(" \t\r\n"))) else "python"


def rescue_header_block(before: str, text: str) -> Optional[str]:
    """Render a header-only code block as fenced Python, or return None if not code."""
    body = text.strip(" \t\r\n")
    if "\n" in body:
        first, rest = body.split("\n", 1)
        if first.strip(" \t\r").lower() in _PYTHON_NAMES:
            body = rest.strip(" \t\r\n")
    if has_fence(body):
        return f"{_sep(before)}{body}\n"
    if body.count("```") == 1 and body.endswith("```"):
        body = body[:-3].rstrip(" \t\r\n")
    if not body or "```" in body or not looks_python(body):
        return None
    code = f"print({body})" if bare_call(body) else body
    return _fenced(before, "python", code)


def rescue_call_payload(before: str, named: str, payload: str) -> str:
    """Render a named tool-call envelope into fenced code or a noted call."""
    tool = named.strip(" \t\r\n")
    if not _identifier(tool):
        tool = _string_after(payload, "name") or ""
    note = (
        f"(tool call `{tool}` not run: this request declares no tools)\n"
        if tool
        else "(tool call not run: this request declares no tools)\n"
    )
    if has_fence(payload):
        return f"{_sep(before)}{note}{payload}\n"
    tool_low = tool.lower()
    code_tool = tool_low in _PYTHON_NAMES or tool_low in _SHELL_NAMES
    found = _strict_extract(payload, code_tool)
    if found is None:
        found = _lenient_extract(payload)
    if found is not None:
        key, code, lang = found
        if code.strip(" \t\r\n"):
            known_key = key not in ("input", "")
            if code_tool or known_key:
                return _fenced(before, _pick_language(tool, key, code, lang), code)
    return f"{_sep(before)}{note}{payload}\n"


def _rescue_inkling_markers(text: str) -> Optional[StrayRescueResult]:
    """Handle raw Inkling control-token markup if an unpatched backend leaked it into content."""
    if not _MARKER_RE.search(text):
        return None

    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _MARKER_RE.finditer(text):
        if m.start() > pos:
            tokens.append(("text", text[pos : m.start()]))
        tokens.append(("ctrl", _MARKER_KIND[m.group(0)]))
        pos = m.end()
    if pos < len(text):
        tokens.append(("text", text[pos:]))

    state = "none"
    header = 0
    messages = 0
    foreign = False
    opened = False
    content = ""
    header_text = ""
    tool_payload = ""
    named = ""
    rescued_kinds: list[str] = []

    def bare() -> bool:
        return messages == 0

    for kind, val in tokens:
        if kind == "ctrl":
            if val in ("model", "other"):
                if not foreign and (state != "none" or (bare() and bool(content))):
                    opened = True
                state = "none"
                messages += 1
                header = 1
                foreign = val == "other"
                header_text = ""
            elif val == "end_sampling":
                continue
            elif val == "end_message":
                if state == "tool_json":
                    content += rescue_call_payload(content, named, tool_payload)
                    rescued_kinds.append("marker_tool_json")
                    opened = True
                elif state == "none" and not foreign and header > 0:
                    if opened:
                        rendered = rescue_header_block(content, header_text)
                        if rendered is not None:
                            content += rendered
                            rescued_kinds.append("marker_header")
                    opened = True
                elif state != "none" and not foreign:
                    opened = True
                elif bare() and content:
                    opened = True
                state = "none"
                header = 0
                header_text = ""
                tool_payload = ""
            elif state == "none":
                if foreign:
                    state = "foreign"
                elif val == "thinking":
                    state = "thinking"
                    opened = True
                elif val == "content_text":
                    state = "content"
                    opened = True
                elif val == "tool_json":
                    state = "tool_json"
                    tool_payload = ""
                    named = header_text
                    opened = True
                header = 0
                header_text = ""
        else:
            if state == "content" or (state == "none" and bare()):
                content += val
            elif state == "tool_json":
                tool_payload += val
            elif state == "none" and not foreign and header > 0:
                header += 1
                header_text += val

    if state == "none" and not foreign and header > 0 and opened and header_text:
        rendered = rescue_header_block(content, header_text)
        if rendered is not None:
            content += rendered
            rescued_kinds.append("marker_header_unclosed")

    if not rescued_kinds:
        return None
    return StrayRescueResult(text=content, rescued_count=len(rescued_kinds), rescued_kinds=rescued_kinds)


def _rescue_tool_call_tags(text: str) -> Optional[StrayRescueResult]:
    if has_fence(text):
        return None
    matches = list(_TOOL_CALL_TAG_RE.finditer(text))
    if not matches:
        return None
    out = ""
    pos = 0
    kinds: list[str] = []
    for m in matches:
        if pos == 0:
            out = text[: m.start()].rstrip(" \t\r")
        else:
            out += text[pos : m.start()]
        out += rescue_call_payload(out, "", m.group(1).strip())
        kinds.append("tool_call_tag")
        pos = m.end()
    if pos < len(text):
        tail = text[pos:].lstrip("\r\n")
        if tail:
            out += tail
    return StrayRescueResult(text=out, rescued_count=len(kinds), rescued_kinds=kinds)


def _is_unambiguous_tool_json(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    name = obj.get("name")
    if not isinstance(name, str) or not _identifier(name):
        return False
    args = obj.get("args") if "args" in obj else obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return False
    if not isinstance(args, dict):
        return False
    name_low = name.lower()
    if name_low in _PYTHON_NAMES or name_low in _SHELL_NAMES:
        return any(isinstance(v, str) and v.strip() for v in args.values())
    return any(isinstance(args.get(k), str) and str(args[k]).strip() for k in _UNAMBIGUOUS_CODE_KEYS)


def _rescue_inline_tool_json(text: str) -> Optional[StrayRescueResult]:
    if has_fence(text) or ('"name"' not in text):
        return None
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    pieces: list[str] = []
    kinds: list[str] = []
    last = 0
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if _is_unambiguous_tool_json(obj):
            if brace > last:
                pieces.append(text[last:brace].rstrip(" \t\r"))
            current_before = "".join(pieces)
            raw_obj = text[brace:end]
            pieces.append(rescue_call_payload(current_before, obj["name"], raw_obj))
            kinds.append("json_envelope")
            last = end
            idx = end
        else:
            idx = brace + 1
    if not kinds:
        return None
    if last < n:
        tail = text[last:].lstrip("\r\n")
        if tail:
            pieces.append(tail)
    return StrayRescueResult(text="".join(pieces), rescued_count=len(kinds), rescued_kinds=kinds)


def _rescue_glued_python(text: str) -> Optional[StrayRescueResult]:
    if has_fence(text):
        return None
    for m in _GLUED_PY_RE.finditer(text):
        punct = m.group(1)
        split_at = m.end()
        prefix = text[:split_at]
        suffix = text[split_at:].strip(" \t\r\n")
        if len(prefix.strip()) < 8 or not any(ch.isspace() for ch in prefix):
            continue
        if punct == ".":
            before_dot = text[: m.start()]
            if before_dot.count("`") % 2 == 1:
                continue
            word_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", before_dot)
            if word_m and word_m.group(1).lower() in _METHOD_RECEIVER_BLOCKLIST:
                continue
        if not suffix or not looks_python(suffix):
            continue
        try:
            ast.parse(suffix)
        except SyntaxError:
            continue
        body = f"print({suffix})" if bare_call(suffix) else suffix
        rescued = prefix + _fenced(prefix, "python", body)
        return StrayRescueResult(text=rescued, rescued_count=1, rescued_kinds=["glued_python"])
    return None


def rescue_stray_tool_calls(text: str) -> StrayRescueResult:
    """Rescue stray tool-call markup, envelopes, or glued Python from a no-tools reply."""
    if not text or not stray_rescue_enabled():
        return StrayRescueResult(text=text, rescued_count=0, rescued_kinds=[])

    for fn in (_rescue_inkling_markers, _rescue_tool_call_tags, _rescue_inline_tool_json, _rescue_glued_python):
        res = fn(text)
        if res is not None:
            return res

    return StrayRescueResult(text=text, rescued_count=0, rescued_kinds=[])
