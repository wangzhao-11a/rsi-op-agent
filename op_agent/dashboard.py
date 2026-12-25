"""Standalone single-file HTML trace & attribution dashboard inspired by InferRSI."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .memory import KINDS, MemoryStore


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return rows


def build_dashboard_data(
    runs_dir: str | Path,
    ledger_path: str | Path | None = None,
    memory_root: str | Path | None = None,
) -> dict:
    rdir = Path(runs_dir)
    events = _read_jsonl(rdir / "events.jsonl")
    trajectories: list[dict] = []
    for fp in sorted(rdir.glob("inner-trajectory-*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            d["_file"] = fp.name
            trajectories.append(d)
        except (OSError, json.JSONDecodeError):
            continue

    ledger = _read_jsonl(Path(ledger_path)) if ledger_path else []
    mem_rows: list[dict] = []
    attr_stats: dict[str, dict[str, int]] = {}
    if memory_root and Path(memory_root).exists():
        store = MemoryStore(memory_root)
        attr_stats = store.attribution_stats()
        for kind in KINDS:
            for r in store.load_kind(kind):
                st = attr_stats.get(r["id"], {"uses": 0, "wins": 0, "losses": 0, "abandons": 0})
                mem_rows.append({**r, "stats": st})

    llm_turns = [e for e in events if e.get("event") == "llm_turn"]
    total_prompt = sum(int((e.get("usage") or {}).get("prompt_tokens") or 0) for e in llm_turns)
    total_completion = sum(int((e.get("usage") or {}).get("completion_tokens") or 0) for e in llm_turns)
    peak_ctx = max((int(e.get("ctx_chars") or 0) for e in llm_turns), default=0)
    max_folded = max((int(e.get("folded") or 0) for e in llm_turns), default=0)
    gate_passes = sum(1 for t in trajectories if t.get("status") == "submitted")
    verdict_counts: dict[str, int] = {}
    for row in ledger:
        v = str(row.get("verdict") or "unknown")
        verdict_counts[v] = verdict_counts.get(v, 0) + 1

    return {
        "summary": {
            "runs_dir": str(rdir),
            "trajectories": len(trajectories),
            "turns": len(llm_turns),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "peak_ctx_chars": peak_ctx,
            "max_folded": max_folded,
            "gate_passes": gate_passes,
            "ledger_verdicts": verdict_counts,
        },
        "events": events,
        "trajectories": trajectories,
        "ledger": ledger,
        "memory": mem_rows,
    }


def _esc(val) -> str:
    return html.escape(str(val if val is not None else ""))


def render_dashboard_html(data: dict) -> str:
    s = data.get("summary") or {}
    events = data.get("events") or []
    trajectories = data.get("trajectories") or []
    ledger = data.get("ledger") or []
    memory = data.get("memory") or []

    peak_ctx = max(1, int(s.get("peak_ctx_chars") or 1))
    verdict_str = ", ".join(f"{k}:{v}" for k, v in (s.get("ledger_verdicts") or {}).items()) or "—"

    phase_colors = {
        "TRIAGE": "#38bdf8",
        "PROBE": "#f59e0b",
        "IMPLEMENT": "#a78bfa",
        "VERIFY_REPAIR": "#34d399",
    }

    event_rows_html = []
    for e in events:
        ev = e.get("event")
        ph = str(e.get("phase") or e.get("to_phase") or "")
        color = phase_colors.get(ph, "#94a3b8")
        if ev == "llm_turn":
            u = e.get("usage") or {}
            ctx = int(e.get("ctx_chars") or 0)
            pct = min(100, int(100 * ctx / peak_ctx))
            detail = (
                f"dt={e.get('dt_s')}s | tok={u.get('prompt_tokens','?')}+{u.get('completion_tokens','?')} "
                f"| folded={e.get('folded',0)} | mask={e.get('allowed_tools','?')} | tools={_esc(e.get('tools'))}"
                f"<div class='bar'><div style='width:{pct}%'></div></div>"
            )
        elif ev == "phase_transition":
            detail = f"<b>{_esc(e.get('from_phase'))} → {_esc(e.get('to_phase'))}</b> (reason={_esc(e.get('reason'))})"
        elif ev == "tool_call":
            gp = e.get("gate_passed")
            gp_tag = f" | gate={'PASS' if gp else 'FAIL'}" if gp is not None else ""
            detail = f"tool={_esc(e.get('tool'))} | out={e.get('out_len',0)} chars{gp_tag}"
        elif ev == "phase_nudge":
            detail = f"nudge: {_esc(str(e.get('nudge') or '')[:180])}"
        elif ev == "length_recovery":
            detail = f"length recovery attempt #{e.get('attempt')}"
        else:
            detail = _esc(json.dumps({k: v for k, v in e.items() if k not in ("ts", "event", "phase", "turn")}, ensure_ascii=False)[:180])
        event_rows_html.append(
            f"<tr><td>{_esc(e.get('turn','—'))}</td>"
            f"<td><span class='badge' style='border-color:{color};color:{color}'>{_esc(ph or '—')}</span></td>"
            f"<td>{_esc(ev)}</td><td>{detail}</td></tr>"
        )

    traj_rows_html = []
    for t in trajectories:
        gd = t.get("gate_decision") or {}
        card = t.get("card") or {}
        traj_rows_html.append(
            f"<tr><td>{_esc(t.get('_file'))}</td><td>{_esc(t.get('status'))}</td>"
            f"<td>{_esc(t.get('steps'))}</td><td>{_esc(card.get('id') or '—')}</td>"
            f"<td>{_esc(gd.get('summary') or '—')}</td>"
            f"<td>{_esc(', '.join(card.get('cited_memory_ids') or []) or '—')}</td></tr>"
        )

    ledger_rows_html = []
    for r in ledger:
        l1 = r.get("l1") or {}
        p = ((r.get("primary") or {}).get("e2e") or {}).get("ratio")
        ratio_s = f"{p:.3f}x" if isinstance(p, (int, float)) else "—"
        ledger_rows_html.append(
            f"<tr><td>{_esc(r.get('n'))}</td><td>{_esc(r.get('id'))}</td>"
            f"<td>{_esc(r.get('verdict'))}</td><td>{_esc(r.get('stage'))}</td>"
            f"<td>{_esc(ratio_s)}</td><td>real={_esc(l1.get('real','—'))} drift={_esc(l1.get('max_drift','—'))}</td>"
            f"<td>{_esc(r.get('reason'))}</td></tr>"
        )

    mem_rows_html = []
    for m in sorted(memory, key=lambda x: (-x["stats"]["wins"], -x["stats"]["uses"], x["kind"])):
        st = m["stats"]
        mem_rows_html.append(
            f"<tr><td><code>{_esc(m.get('id'))}</code></td><td>{_esc(m.get('kind'))}</td>"
            f"<td>{_esc((m.get('scope') or {}).get('op') or '—')}</td>"
            f"<td>{st['wins']}/{st['uses']} (loss={st['losses']}, abandon={st['abandons']})</td>"
            f"<td>{_esc(m.get('summary'))}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>rsi-op-agent Search Path Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b1220; color:#e2e8f0; margin:0; padding:24px; }}
  h1, h2 {{ margin:0 0 12px 0; font-weight:600; }}
  h1 {{ font-size:22px; color:#f8fafc; }}
  h2 {{ font-size:16px; color:#93c5fd; margin-top:28px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }}
  .card .k {{ color:#94a3b8; font-size:12px; }}
  .card .v {{ font-size:22px; font-weight:700; color:#f8fafc; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#111827; border:1px solid #1f2937; border-radius:8px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1f2937; text-align:left; vertical-align:top; }}
  th {{ background:#1e293b; color:#cbd5e1; font-weight:600; }}
  .badge {{ display:inline-block; padding:1px 8px; border:1px solid; border-radius:999px; font-size:11px; font-weight:600; }}
  .bar {{ height:4px; background:#1f2937; border-radius:2px; margin-top:4px; }}
  .bar > div {{ height:4px; background:#38bdf8; border-radius:2px; }}
  code {{ color:#fbbf24; }}
</style>
</head>
<body>
  <h1>rsi-op-agent Case Trace Dashboard</h1>
  <div class="sub">Runs Dir: <code>{_esc(s.get('runs_dir'))}</code> · Offline standalone HTML</div>
  <div class="kpis">
    <div class="card"><div class="k">Trajectories</div><div class="v">{s.get('trajectories',0)}</div></div>
    <div class="card"><div class="k">LLM Turns</div><div class="v">{s.get('turns',0)}</div></div>
    <div class="card"><div class="k">Tokens (in+out)</div><div class="v">{s.get('prompt_tokens',0):,} + {s.get('completion_tokens',0):,}</div></div>
    <div class="card"><div class="k">Peak Context / Folded</div><div class="v">{s.get('peak_ctx_chars',0):,} / {s.get('max_folded',0)}</div></div>
    <div class="card"><div class="k">4-Gate Passes</div><div class="v">{s.get('gate_passes',0)}</div></div>
    <div class="card"><div class="k">Outer Verdicts</div><div class="v" style="font-size:15px">{_esc(verdict_str)}</div></div>
  </div>

  <h2>Inner Trajectories &amp; 4-Gate Results</h2>
  <table><thead><tr><th>File</th><th>Status</th><th>Steps</th><th>Card ID</th><th>Gate Summary</th><th>Cited Memory</th></tr></thead>
  <tbody>{''.join(traj_rows_html) or '<tr><td colspan="6">No trajectory files found.</td></tr>'}</tbody></table>

  <h2>Search Path &amp; Phase Timeline (events.jsonl)</h2>
  <table><thead><tr><th>Turn</th><th>Phase</th><th>Event</th><th>Details</th></tr></thead>
  <tbody>{''.join(event_rows_html) or '<tr><td colspan="4">No events.jsonl records found.</td></tr>'}</tbody></table>

  <h2>Outer Judge Verdicts (ledger.jsonl)</h2>
  <table><thead><tr><th>#</th><th>ID</th><th>Verdict</th><th>Stage</th><th>W0 E2E</th><th>L1 Replay</th><th>Reason</th></tr></thead>
  <tbody>{''.join(ledger_rows_html) or '<tr><td colspan="7">No ledger records provided.</td></tr>'}</tbody></table>

  <h2>Memory Attribution Leaderboard</h2>
  <table><thead><tr><th>ID</th><th>Kind</th><th>Op</th><th>Wins / Uses</th><th>Summary</th></tr></thead>
  <tbody>{''.join(mem_rows_html) or '<tr><td colspan="5">No memory records provided.</td></tr>'}</tbody></table>
</body>
</html>
"""
