"""Sliding-window context compactor keeping system brief and recent turns intact."""
from __future__ import annotations

_READ_TOOLS = {"read_file", "list_files", "grep_search", "get_symbols"}
_EXEC_TOOLS = {"run_probe", "run_verify"}
_FOLD_MIN_CHARS = 600


def _total_chars(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += len(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            total += len(str((tc.get("function") or {}).get("arguments") or ""))
    return total


def _first_header_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s[:120]
    return ""


class ContextManager:
    """Fold old verbose tool outputs so LLM prompt size stays bounded across long loops."""

    def __init__(
        self,
        max_context_chars: int = 90_000,
        keep_recent_turns: int = 5,
        fold_only_over_budget: bool = False,
    ):
        self.max_context_chars = max_context_chars
        self.keep_recent_turns = keep_recent_turns
        self.fold_only_over_budget = fold_only_over_budget

    def compact(self, messages: list[dict]) -> tuple[list[dict], int, int]:
        """Mutate-free compaction; returns (compacted_messages, folded_count, total_chars)."""
        out = [dict(m) for m in messages]
        total = _total_chars(out)
        if len(out) <= 2:
            return out, 0, total
        if self.fold_only_over_budget and total <= self.max_context_chars:
            return out, 0, total

        # Find indices of assistant turns to keep the last `keep_recent_turns` turns verbatim
        assistant_idxs = [i for i in range(2, len(out)) if out[i].get("role") == "assistant"]
        if len(assistant_idxs) <= self.keep_recent_turns:
            return out, 0, total

        cutoff = assistant_idxs[-self.keep_recent_turns]
        folded = 0

        # Pass 1: fold old read-heavy tool outputs beyond keep_recent_turns
        for i in range(2, cutoff):
            msg = out[i]
            if msg.get("role") != "tool":
                continue
            name = msg.get("name") or ""
            content = str(msg.get("content") or "")
            if name in _READ_TOOLS and len(content) > _FOLD_MIN_CHARS and not content.startswith("[folded "):
                hdr = _first_header_line(content)
                msg["content"] = (
                    f"[folded {name}: {hdr} ({len(content)} chars folded); re-read specific lines if needed]"
                )
                folded += 1
                if self.fold_only_over_budget:
                    total = _total_chars(out)
                    if total <= self.max_context_chars:
                        return out, folded, total

        total = _total_chars(out)
        # Pass 2: if still over budget, trim old probe/verify outputs to tail 500 chars
        if total > self.max_context_chars:
            for i in range(2, cutoff):
                msg = out[i]
                if msg.get("role") != "tool":
                    continue
                name = msg.get("name") or ""
                content = str(msg.get("content") or "")
                if name in _EXEC_TOOLS and len(content) > 700 and not content.startswith("[folded "):
                    msg["content"] = (
                        f"[folded {name}: {len(content)} chars; tail]\n{content[-500:]}"
                    )
                    folded += 1
                    total = _total_chars(out)
                    if total <= self.max_context_chars:
                        break

        return out, folded, total
