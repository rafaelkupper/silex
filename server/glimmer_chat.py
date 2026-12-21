#!/usr/bin/env python3
"""Muse-Glimmer-1.5 chat template, multi-recipient channel router, and <atem:function_calls> parser.

Reconstructs the exact formatting of the model's official `chat_template.jinja`
(Muse-Glimmer-1.5-30B-NVFP4, Meta Superintelligence Labs), including the system header,
`<atem:function_calls>` tool-definition prompt, and `# Valid recipients` instructions.
Those prompt strings are reproduced for exact model parity and remain subject to the
model's license terms (see NOTICE).

  - System header with Reasoning strength ({low:8, medium:32, high:256, xhigh:512}),
    optional <atem:function_calls> tool schemas, and # Valid recipients.
  - Multi-recipient assistant channels:
      to=self       -> OpenAI `reasoning_content`
      to=user       -> OpenAI `content`
      to=commentary -> OpenAI `content`
      to=<tool>     -> OpenAI `tool_calls` (parses <atem:function_calls>)
  - Token-ID-driven streaming parser so special tokens (<|start|>, <|message|>, <|eom|>, <|eot|>)
    never leak into content or reasoning_content.
"""
import html
import json
import math
import re
import uuid


GLIMMER_EFFORT_MAP = {
    "off": 8,
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}


def normalize_glimmer_effort(effort: str | None) -> str:
    e = (effort or "").strip().lower()
    if e in ("off", "none"):
        return "off"
    if e in ("low", "minimal"):
        return "low"
    if e in ("medium", "high", "xhigh"):
        return e
    # Silex defaults to "medium" (strength 32) for interactive latency when unspecified.
    return "medium"


_SPECIAL_TOK_RE = re.compile(
    r"<\|(?:begin_of_text|end_of_text|start|message|eom|eot|fim_prefix|fim_middle|fim_suffix|python_tag|reserved_special_token_[0-9]+)\|>"
)


def _esc(value) -> str:
    s = _SPECIAL_TOK_RE.sub(lambda m: "< |" + m.group(0)[2:], str(value))
    return s.replace("<image>", "< image>").replace("<video>", "< video>")


def _esc_header(value) -> str:
    return _esc(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value) -> str:
    return (
        _esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _encode_content_tokens(tok, vmap: dict, content, vision, sve_paths: list) -> list[int]:
    if isinstance(content, str):
        return tok.encode(_esc(content))
    if content is None:
        return []
    if not isinstance(content, list):
        raise ValueError(f"unsupported content format: {type(content).__name__}")
    IMG_START = vmap.get("<|image_start|>", 200080)
    IMG_PATCH = vmap.get("<|patch|>", 200092)
    IMG_END   = vmap.get("<|image_end|>", 200081)
    out_ids: list[int] = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError(f"invalid content part: {part!r}")
        ptype = part.get("type", "")
        if ptype in ("text", "input_text", "output_text"):
            txt = _esc(part.get("text", ""))
            if txt:
                out_ids.extend(tok.encode(txt))
        elif ptype in ("image_url", "image", "input_image"):
            if vision is None:
                raise ValueError("Glimmer vision encoder is not enabled on this server")
            url_obj = part.get("image_url") if ptype == "image_url" else (part.get("image_url") or part.get("url") or part.get("image"))
            src = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj or "")
            if not src:
                raise ValueError("image_url part is missing url")
            sve_p, n_toks = vision.encode_source(src)
            sve_paths.append(sve_p)
            out_ids.append(IMG_START)
            out_ids.extend([IMG_PATCH] * n_toks)
            out_ids.append(IMG_END)
        else:
            raise ValueError(f"Glimmer backend does not support content part type {ptype!r}")
    return out_ids


def _render_content(content) -> str:
    if isinstance(content, str):
        return _esc(content)
    if content is None:
        return ""
    if not isinstance(content, list):
        raise ValueError(f"unsupported content format: {type(content).__name__}")
    parts = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError(f"invalid content part: {part!r}")
        ptype = part.get("type", "")
        if ptype in ("text", "input_text", "output_text"):
            parts.append(_esc(part.get("text", "")))
        else:
            raise ValueError(f"Glimmer backend does not support content part type {ptype!r}")
    return "".join(parts)


def _render_atem_call(tc: dict) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = fn.get("name", "")
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            args = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        args = {}
    lines = [f'<atem:function_calls>\n<atem:invoke name="{_esc_attr(name)}">']
    for k, v in args.items():
        if isinstance(v, bool):
            val_s = "true" if v else "false"
        elif v is None:
            val_s = "null"
        elif isinstance(v, (dict, list)):
            val_s = _esc(json.dumps(v, ensure_ascii=False))
        else:
            val_s = _esc(v)
        lines.append(f'<atem:parameter name="{_esc_attr(k)}">{val_s}</atem:parameter>')
    lines.append("</atem:invoke>\n</atem:function_calls>")
    return "\n".join(lines)


def _render_tool_defs(tools: list, tool_choice=None) -> str:
    lines = [
        "In this environment you have access to a set of tools you can use to answer the user's question.",
        "",
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:',
        "<atem:function_calls>",
        '<atem:invoke name="$FUNCTION_NAME">',
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>',
        "...",
        "</atem:invoke>",
        "</atem:function_calls>",
        "",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.",
        "Here are the functions available in JSONSchema format:",
        "// Tool metadata",
        '{"name": "", "description": ""}',
        "// Function schemas",
    ]
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name", "")
        desc = fn.get("description") or ""
        params = fn.get("parameters") or {"type": "object", "properties": {}, "additionalProperties": False}
        if isinstance(params, dict) and "additionalProperties" not in params:
            params = {**params, "additionalProperties": False}
        lines.append(
            f'{{"name": {_esc(json.dumps(name, ensure_ascii=False))}, '
            f'"description": {_esc(json.dumps(desc, ensure_ascii=False))}, '
            f'"parameters": {_esc(json.dumps(params, ensure_ascii=False))}}}'
        )
    if tool_choice == "required":
        lines.append("\nYou MUST invoke at least one tool from the list above before answering.")
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        req_name = (tool_choice.get("function") or {}).get("name", "")
        if req_name:
            lines.append(f'\nYou MUST invoke the function "{_esc_header(req_name)}" using <atem:function_calls>.')
    lines.append(
        "\nTool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
        "emit them across separate messages in the same assistant turn, one per message."
    )
    return "\n".join(lines)


def _render_valid_recipients(tools: list | None) -> str:
    recipients = ['"self"', '"commentary"']
    lines = [
        "Use the appropriate recipient for each message:",
        "",
        '- "self": private reasoning and tool planning.',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, '
        "including messages sent to the user before or between tool calls.",
    ]
    if tools:
        first_fn = None
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if fn.get("name"):
                first_fn = fn["name"]
                break
        if first_fn:
            recipients.append(f'"[func_name] (e.g., {_esc_header(first_fn)})"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.')
    recipients.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed response or clarification '
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses."
    )
    lines.append(f'\n# Valid recipients: {", ".join(recipients)}.')
    return "\n".join(lines)


def build_glimmer_multimodal_prompt(tok, vmap: dict, messages: list, tools: list | None,
                                    effort: str, vision=None, tool_choice=None,
                                    concat_sve_fn=None) -> tuple[list[int], int, str, object]:
    """Build Muse-Glimmer-1.5 prompt token IDs (+ optional SVE1 vision path)."""
    BOS   = vmap.get("<|begin_of_text|>", 200000)
    START = vmap.get("<|start|>", 200022)
    MSG   = vmap.get("<|message|>", 200023)
    EOT   = vmap.get("<|eot|>", 200008)
    EOM   = vmap.get("<|eom|>", 200007)

    eff_key = normalize_glimmer_effort(effort)
    strength = GLIMMER_EFFORT_MAP[eff_key]
    has_active_tools = bool(tools) and tool_choice != "none"

    instructions = None
    rest = list(messages)
    if rest and rest[0].get("role") in ("system", "developer"):
        instructions = _render_content(rest[0].get("content", ""))
        for old, new in (
            ("Reasoning effort", "Reasoning strength"),
            ("Reasoning Effort", "Reasoning Strength"),
            ("reasoning effort", "reasoning strength"),
            ("REASONING EFFORT", "REASONING STRENGTH"),
        ):
            instructions = instructions.replace(old, new)
        rest = rest[1:]

    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
    ]
    if instructions:
        sys_parts.append(instructions)
    if tools and tool_choice != "none":
        sys_parts.append(_render_tool_defs(tools, tool_choice=tool_choice))
    if "reasoning strength:" not in (instructions or "").lower():
        sys_parts.append(f"Reasoning strength: {strength}.")
    sys_parts.append(_render_valid_recipients(tools if tool_choice != "none" else None))

    ids: list[int] = [BOS, START] + tok.encode("system") + [MSG] + tok.encode("\n\n".join(sys_parts)) + [EOT]
    sve_paths: list = []

    for idx, m in enumerate(rest):
        role = m.get("role", "user")
        same_next = (idx + 1 < len(rest) and rest[idx + 1].get("role") == role)
        end_tok = EOM if same_next else EOT

        if role in ("system", "developer"):
            ids.extend([START] + tok.encode(role) + [MSG] + tok.encode(_render_content(m.get("content", ""))) + [EOT])
        elif role == "user":
            ids.extend([START] + tok.encode("user") + [MSG] + _encode_content_tokens(tok, vmap, m.get("content", ""), vision, sve_paths) + [EOT])
        elif role == "tool":
            tname = m.get("name")
            if not tname:
                tcid = m.get("tool_call_id")
                for pm in messages:
                    for tc in (pm.get("tool_calls") or []):
                        if tcid is not None and tc.get("id") == tcid:
                            tname = (tc.get("function") or {}).get("name")
            if not tname:
                raise ValueError("tool message must specify 'name' or a 'tool_call_id' matching a prior assistant tool call")
            body = _render_content(m.get("content", ""))
            ids.extend(
                [START]
                + tok.encode("tool " + _esc_header(tname))
                + [MSG]
                + tok.encode(f'<tool_output name="{_esc_attr(tname)}">\n{body}\n</tool_output>')
                + [EOT]
            )
        elif role == "assistant":
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if reasoning:
                ids.extend([START] + tok.encode("assistant to=self") + [MSG] + tok.encode(_esc(reasoning)) + [EOM])
            body = _render_content(m.get("content"))
            tcalls = m.get("tool_calls") or []
            if tcalls:
                if body:
                    ids.extend([START] + tok.encode("assistant to=commentary") + [MSG] + tok.encode(body) + [EOM])
                for ti, tc in enumerate(tcalls):
                    fn_name = ((tc.get("function") or {}).get("name")) or "tool"
                    is_last = (ti + 1 == len(tcalls))
                    ids.extend(
                        [START]
                        + tok.encode("assistant to=" + _esc_header(fn_name))
                        + [MSG]
                        + tok.encode(_render_atem_call(tc))
                        + [end_tok if is_last else EOM]
                    )
            elif body or not reasoning:
                if same_next:
                    ids.extend([START] + tok.encode("assistant to=commentary") + [MSG] + tok.encode(body) + [EOM])
                else:
                    ids.extend([START] + tok.encode("assistant to=user") + [MSG] + tok.encode(body) + [EOT])

    # Generation prompt: steer directly to `to=user<|message|>` ONLY when effort == "off" and no tools are active!
    if eff_key == "off" and not has_active_tools:
        ids.extend([START] + tok.encode("assistant to=user") + [MSG])
    else:
        ids.extend([START] + tok.encode("assistant"))

    emb_path = "-"
    cleanup_path = None
    if len(sve_paths) == 1:
        emb_path = str(sve_paths[0])
    elif len(sve_paths) > 1:
        if concat_sve_fn is None:
            raise ValueError("multiple images require concat_sve_fn")
        cleanup_path = concat_sve_fn(sve_paths, vision.dir)
        emb_path = str(cleanup_path)
    return ids, EOT, emb_path, cleanup_path


def build_glimmer_chat_prompt(tok, vmap: dict, messages: list, tools: list | None,
                              effort: str, tool_choice=None) -> tuple[list[int], int]:
    """Build text-only Muse-Glimmer-1.5 prompt token IDs and return `(ids, eot_id)`."""
    ids, eot, _emb, _cleanup = build_glimmer_multimodal_prompt(
        tok, vmap, messages, tools, effort, vision=None, tool_choice=tool_choice
    )
    return ids, eot


_ATEM_BLOCK_RE = re.compile(r"<atem:function_calls>\s*(.*?)\s*</atem:function_calls>", re.DOTALL)
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)


_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_NUM_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


def _build_tool_param_schemas(tools: list | None) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if not tools:
        return out
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        if not isinstance(fn, dict):
            continue
        fname = str(fn.get("name") or "").strip()
        params = fn.get("parameters")
        if not fname or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if isinstance(props, dict):
            for pname, pschema in props.items():
                if isinstance(pschema, dict):
                    out[(fname, str(pname))] = pschema
    return out


def _json_type_of_value(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "string"


def _schema_types(schema: dict | None, _depth: int = 0) -> set[str]:
    if not isinstance(schema, dict) or _depth > 8:
        return set()
    out: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(str(x) for x in t)
    for comb in ("anyOf", "oneOf", "allOf"):
        subs = schema.get(comb)
        if isinstance(subs, list):
            for sub in subs:
                out.update(_schema_types(sub, _depth + 1))
    if not out:
        if "const" in schema:
            out.add(_json_type_of_value(schema["const"]))
        elif isinstance(schema.get("enum"), list) and schema["enum"]:
            for ev in schema["enum"]:
                out.add(_json_type_of_value(ev))
    return out


def _parse_finite_float(s: str):
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def _coerce_atem_param(raw: str, schema: dict | None = None):
    s = raw.strip()
    if schema is not None:
        types = _schema_types(schema)
        if not types:
            # Schema exists (e.g. $ref or untyped) -> preserve raw string safely
            return raw
        if types == {"string"}:
            return raw
        if "null" in types and s == "null":
            return None
        if "boolean" in types and s in ("true", "false"):
            return s == "true"
        if "integer" in types and _INT_RE.match(s):
            try:
                return int(s)
            except Exception:
                pass
        if "number" in types and _NUM_RE.match(s):
            if _INT_RE.match(s):
                try:
                    return int(s)
                except Exception:
                    pass
            fv = _parse_finite_float(s)
            if fv is not None:
                return fv
        if ("array" in types or "object" in types) and (
            (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))
        ):
            try:
                parsed = json.loads(s)
                if ("object" in types and isinstance(parsed, dict)) or ("array" in types and isinstance(parsed, list)):
                    return parsed
            except Exception:
                pass
        return raw
    # Fallback when no schema at all: coerce JSON literals & clean finite numbers
    if s in ("true", "false", "null") or (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            pass
    if _INT_RE.match(s):
        try:
            return int(s)
        except Exception:
            pass
    if _NUM_RE.match(s) and ("." in s or "e" in s or "E" in s):
        fv = _parse_finite_float(s)
        if fv is not None:
            return fv
    return raw


def parse_atem_tool_calls(text: str, tools: list | None = None) -> tuple[str, list[dict]]:
    param_schemas = _build_tool_param_schemas(tools)
    calls = []
    for bm in _ATEM_BLOCK_RE.finditer(text):
        for im in _ATEM_INVOKE_RE.finditer(bm.group(1)):
            fn_name = html.unescape(im.group(1)).strip()
            params = {}
            for pm in _ATEM_PARAM_RE.finditer(im.group(2)):
                pname = html.unescape(pm.group(1)).strip()
                params[pname] = _coerce_atem_param(pm.group(2), param_schemas.get((fn_name, pname)))
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(params, ensure_ascii=False, allow_nan=False),
                },
            })
    clean = _ATEM_BLOCK_RE.sub("", text)
    # Strip any truncated/unclosed <atem:function_calls>... block so raw markup never leaks
    trunc_idx = clean.find("<atem:function_calls>")
    if trunc_idx >= 0:
        clean = clean[:trunc_idx]
    return clean.strip(), calls


def _extract_recipient(header_text: str) -> str:
    s = header_text.strip()
    m_role = re.match(r"^([a-zA-Z0-9_-]+)\b", s)
    if m_role:
        role = m_role.group(1).lower()
        if role not in ("assistant", "to"):
            # Hallucinated non-assistant turn (e.g. tool/user/system) -> drop
            return "__drop__"
    m = re.search(r"\bto=([^\s<]+)", s)
    if m:
        return m.group(1).strip()
    return "user"


class GlimmerStreamRouter:
    """Token-ID-aware streaming channel router for Muse-Glimmer-1.5.

    Tracks `<|start|>assistant to=<recipient><|message|> ... <|eom|>` boundaries
    and returns `(reasoning_delta, content_delta, tool_call_deltas)` for each token ID.
    """

    def __init__(self, tok, vmap: dict, direct_user: bool = False,
                 tools: list | None = None, tool_choice=None):
        self.tok = tok
        self.tools = tools
        self.tool_choice = tool_choice
        self._allow_tool_calls = bool(tools) and tool_choice != "none"
        self._allowed_tool_names: set[str] | None = None
        if self._allow_tool_calls:
            declared = set()
            for t in (tools or []):
                fn = t.get("function", t) if isinstance(t, dict) else {}
                if isinstance(fn, dict) and fn.get("name"):
                    declared.add(str(fn["name"]).strip())
            if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                forced = str((tool_choice.get("function") or {}).get("name") or "").strip()
                self._allowed_tool_names = {forced} if forced else declared
            else:
                self._allowed_tool_names = declared

        self.START = vmap.get("<|start|>", 200022)
        self.MSG   = vmap.get("<|message|>", 200023)
        self.EOM   = vmap.get("<|eom|>", 200007)
        self.EOT   = vmap.get("<|eot|>", 200008)
        self.EOS   = vmap.get("<|end_of_text|>", 200001)

        self._in_header = not direct_user
        self._recipient = "user" if direct_user else ""
        self._header_ids: list[int] = []
        self._pending_ids: list[int] = []
        self._tool_buf: str = ""
        self.emitted_tool_calls = 0

    def _finish_channel(self) -> tuple[str, str, list[dict]]:
        r_out, c_out, t_out = "", "", []
        if self._pending_ids:
            rem = self.tok.decode(self._pending_ids)
            self._pending_ids.clear()
            if self._recipient == "__drop__":
                pass
            elif self._recipient == "self":
                r_out += rem
            elif self._recipient in ("user", "commentary"):
                c_out += rem
            else:
                self._tool_buf += rem
        if self._tool_buf:
            clean, calls = parse_atem_tool_calls(self._tool_buf, tools=self.tools)
            self._tool_buf = ""
            if self._allow_tool_calls and calls:
                for tc in calls:
                    fn_name = tc["function"]["name"]
                    if self._allowed_tool_names is not None and fn_name not in self._allowed_tool_names:
                        continue
                    t_out.append({
                        "index": self.emitted_tool_calls,
                        "id": tc["id"],
                        "type": "function",
                        "function": tc["function"],
                    })
                    self.emitted_tool_calls += 1
            elif not calls and clean and "<atem:" not in clean:
                c_out += clean
        return r_out, c_out, t_out

    def feed_token(self, tid: int) -> tuple[str, str, list[dict]]:
        if tid in (self.EOT, self.EOS):
            return self._finish_channel()

        if tid == self.EOM:
            out = self._finish_channel()
            self._in_header = True
            self._header_ids.clear()
            self._recipient = ""
            return out

        if tid == self.START:
            out = self._finish_channel()
            self._in_header = True
            self._header_ids.clear()
            self._recipient = ""
            return out

        if tid == self.MSG:
            if self._in_header:
                hdr = self.tok.decode(self._header_ids)
                self._recipient = _extract_recipient(hdr)
                self._header_ids.clear()
                self._in_header = False
            return "", "", []

        if self._in_header:
            self._header_ids.append(tid)
            return "", "", []

        # Body token
        self._pending_ids.append(tid)
        piece = self.tok.decode(self._pending_ids)
        if "\ufffd" in piece and len(self._pending_ids) < 12:
            return "", "", []
        self._pending_ids.clear()
        if not piece:
            return "", "", []

        if self._recipient == "__drop__":
            return "", "", []
        if self._recipient == "self":
            return piece, "", []
        if self._recipient in ("user", "commentary"):
            return "", piece, []
        self._tool_buf += piece
        return "", "", []

    def flush(self) -> tuple[str, str, list[dict]]:
        return self._finish_channel()
