"""Provenance-scoped JSONL memory store and rsi-infra-mini ledger ingester."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

KINDS = ("fact", "failure", "recipe", "dependency", "peer")
_FILES = {
    "fact": "facts.jsonl",
    "failure": "failures.jsonl",
    "recipe": "recipes.jsonl",
    "dependency": "dependencies.jsonl",
    "peer": "peers.jsonl",
}
_PREFIXES = {
    "fact": "fct",
    "failure": "fl",
    "recipe": "rcp",
    "dependency": "dep",
    "peer": "peer",
}
_ATTRIBUTION_FILE = "attributions.jsonl"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _stable_id(prefix: str, key: str) -> str:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{h}"


def _scope_matches(rec_scope: dict, query_scope: dict) -> bool:
    """Hard scope match: every non-empty field in record scope must match query scope."""
    for field in ("soc", "engine", "model"):
        rv = (rec_scope.get(field) or "").strip()
        qv = (query_scope.get(field) or "").strip()
        if rv and qv and rv != qv:
            return False
        if rv and not qv:
            return False
    rec_op = (rec_scope.get("op") or "").strip()
    qry_op = (query_scope.get("op") or "").strip()
    if qry_op and rec_op and rec_op != qry_op:
        return False
    return True


class MemoryStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, kind: str) -> Path:
        if kind not in _FILES:
            raise ValueError(f"Unknown memory kind {kind!r}; expected one of {KINDS}")
        return self.root / _FILES[kind]

    def load_kind(self, kind: str) -> list[dict]:
        p = self._path(kind)
        if not p.exists():
            return []
        rows: list[dict] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
        return rows

    def add(
        self,
        kind: str,
        scope: dict[str, str],
        summary: str,
        evidence: dict | None = None,
        status: str = "verified",
        dedup_key: str | None = None,
        record_id: str | None = None,
        confidence: str = "verified",
        action_type: str = "",
        invalidators: list[str] | None = None,
    ) -> dict | None:
        """Append a record if not already present (by dedup_key or id). Returns None if skipped."""
        self.root.mkdir(parents=True, exist_ok=True)
        norm_scope = {k: str(scope.get(k, "") or "") for k in ("soc", "engine", "model", "op")}
        dkey = dedup_key or f"{kind}:{json.dumps(norm_scope, sort_keys=True)}:{summary}"
        rid = record_id or _stable_id(_PREFIXES[kind], dkey)

        existing = self.load_kind(kind)
        if any(r.get("id") == rid or r.get("dedup_key") == dkey for r in existing):
            return None

        rec = {
            "id": rid,
            "kind": kind,
            "dedup_key": dkey,
            "scope": norm_scope,
            "summary": summary,
            "evidence": evidence or {},
            "status": status,
            "confidence": confidence,
            "action_type": action_type,
            "invalidators": list(invalidators or []),
            "created_at": _now_iso(),
        }
        with self._path(kind).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def promote_or_add_recipe(
        self,
        scope: dict[str, str],
        summary: str,
        evidence: dict | None = None,
        dedup_key: str | None = None,
        action_type: str = "",
    ) -> tuple[dict | None, bool]:
        """InferRSI-style two-step promotion: 1st outer PASS -> candidate, 2nd independent PASS -> verified.

        Returns (record, promoted_existing).
        """
        self.root.mkdir(parents=True, exist_ok=True)
        norm_scope = {k: str(scope.get(k, "") or "") for k in ("soc", "engine", "model", "op")}
        ev = dict(evidence or {})
        run_id = str(ev.get("run_id") or "")
        commit = str(ev.get("commit") or "")
        rows = self.load_kind("recipe")

        # Skip if exact dedup_key already ingested
        if dedup_key and any(r.get("dedup_key") == dedup_key for r in rows):
            return None, False

        # Look for an existing candidate/verified recipe with identical full scope from a different run/commit
        for idx, r in enumerate(rows):
            if r.get("scope") != norm_scope or r.get("status") != "verified":
                continue
            prev_ev = r.get("evidence") or {}
            prev_runs = set(prev_ev.get("replayed_runs") or [])
            if prev_ev.get("run_id"):
                prev_runs.add(str(prev_ev["run_id"]))
            prev_commits = set(prev_ev.get("replayed_commits") or [])
            if prev_ev.get("commit"):
                prev_commits.add(str(prev_ev["commit"]))
            is_independent = (bool(run_id) and run_id not in prev_runs) or (
                bool(commit) and commit not in prev_commits
            )
            if is_independent:
                r["confidence"] = "verified"
                if action_type and not r.get("action_type"):
                    r["action_type"] = action_type
                prev_ev["replayed_runs"] = sorted(prev_runs | ({run_id} if run_id else set()))
                prev_ev["replayed_commits"] = sorted(prev_commits | ({commit} if commit else set()))
                prev_ev["latest_summary"] = summary
                r["evidence"] = prev_ev
                r["updated_at"] = _now_iso()
                rows[idx] = r
                self._path("recipe").write_text(
                    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                    encoding="utf-8",
                )
                return r, True

        rec = self.add(
            "recipe",
            scope=norm_scope,
            summary=summary,
            evidence=ev,
            dedup_key=dedup_key,
            confidence="candidate",
            action_type=action_type,
        )
        return rec, False

    def record_attribution(
        self,
        memory_ids: list[str],
        outcome: str,
        op: str = "",
        run_id: str = "",
        details: dict | None = None,
    ) -> int:
        """Record which cited memory IDs contributed to a win / loss / abandon outcome."""
        cleaned = [str(m).strip() for m in (memory_ids or []) if str(m).strip()]
        if not cleaned:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / _ATTRIBUTION_FILE
        n = 0
        with path.open("a", encoding="utf-8") as fh:
            for mid in cleaned:
                rec = {
                    "id": mid,
                    "outcome": outcome,
                    "op": op,
                    "run_id": run_id,
                    "details": details or {},
                    "created_at": _now_iso(),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        return n

    def attribution_stats(self) -> dict[str, dict[str, int]]:
        path = self.root / _ATTRIBUTION_FILE
        stats: dict[str, dict[str, int]] = {}
        if not path.exists():
            return stats
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = str(rec.get("id") or "").strip()
            if not mid:
                continue
            slot = stats.setdefault(
                mid, {"uses": 0, "wins": 0, "losses": 0, "abandons": 0, "inconclusives": 0, "submitted": 0}
            )
            slot["uses"] += 1
            oc = rec.get("outcome")
            if oc == "win":
                slot["wins"] += 1
            elif oc == "loss":
                slot["losses"] += 1
            elif oc == "abandon":
                slot["abandons"] += 1
            elif oc == "inconclusive":
                slot["inconclusives"] += 1
            elif oc == "submitted":
                slot["submitted"] += 1
        return stats

    def query(self, scope: dict[str, str], max_items_per_kind: int = 12) -> dict[str, list[dict]]:
        stats = self.attribution_stats()
        out: dict[str, list[dict]] = {}
        for kind in KINDS:
            rows = []
            for r in self.load_kind(kind):
                if r.get("status") != "verified" or not _scope_matches(r.get("scope", {}), scope):
                    continue
                # Demote repeatedly harmful non-failure memories (InferRSI knowledge-quality feedback)
                st = stats.get(r.get("id", ""))
                if kind != "failure" and st and st["losses"] >= 3 and st["wins"] == 0:
                    continue
                rows.append(r)
            out[kind] = rows[-max_items_per_kind:][::-1]
        return out

    def render_markdown(self, scope: dict[str, str], max_items_per_kind: int = 12) -> str:
        data = self.query(scope, max_items_per_kind=max_items_per_kind)
        stats = self.attribution_stats()
        titles = {
            "fact": "已验证硬件/模型事实（Facts）",
            "failure": "失败与回放漂移黑名单（严禁重复踩坑）",
            "recipe": "已验证算子经验（Recipes）",
            "dependency": "依赖版本边界与已知坑（Dependencies）",
            "peer": "跨后端可迁移技法（Peer Techniques）",
        }
        lines = [
            f"## 溯源记忆（scope: soc={scope.get('soc')} / engine={scope.get('engine')} / model={scope.get('model')}）",
            "",
        ]
        any_rows = False
        for kind in ("failure", "recipe", "dependency", "peer", "fact"):
            rows = data[kind]
            if not rows:
                continue
            any_rows = True
            lines.append(f"### {titles[kind]}")
            for r in rows:
                op = r.get("scope", {}).get("op")
                op_tag = f"[{op}] " if op else ""
                conf = r.get("confidence")
                conf_tag = f"[{conf}] " if kind == "recipe" and conf else ""
                st = stats.get(r["id"])
                stat_tag = ""
                if st:
                    parts = [f"wins={st['wins']}/{st['uses']}"]
                    if st.get("losses"):
                        parts.append(f"losses={st['losses']}")
                    if st.get("inconclusives"):
                        parts.append(f"inconclusive={st['inconclusives']}")
                    stat_tag = " (" + ", ".join(parts) + ")"
                invs = r.get("invalidators") or []
                inv_tag = f" | invalidators: {'; '.join(invs[:2])}" if invs else ""
                lines.append(f"- `{r['id']}` {conf_tag}{op_tag}{r['summary']}{stat_tag}{inv_tag}")
            lines.append("")
        if not any_rows:
            lines.append("（当前作用域暂无历史记忆。）")
            lines.append("")
        return "\n".join(lines)


def ingest_rsi_ledger(
    store: MemoryStore,
    ledger_path: str | Path,
    base_scope: dict[str, str],
    run_id: str | None = None,
) -> dict[str, int]:
    """Ingest rsi-infra-mini ledger.jsonl entries into MemoryStore with deduplication."""
    p = Path(ledger_path)
    if not p.exists():
        return {"facts": 0, "failures": 0, "recipes": 0}
    rid = run_id or p.parent.name
    counts = {"facts": 0, "failures": 0, "recipes": 0}

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        n = e.get("n")
        commit = e.get("commit", "")
        cid = e.get("id", f"cand-{n}")
        verdict = e.get("verdict")
        stage = e.get("stage", "")
        reason = e.get("reason", "")
        changed = e.get("changed") or []
        dkey = f"ledger:{rid}:{n}:{commit}"
        scope = {**base_scope, "op": cid}

        cited = e.get("cited_memory_ids") or []
        action_type = str(e.get("action_type") or "")
        if verdict == "improve":
            e2e = (e.get("primary") or {}).get("e2e") or {}
            delta_s = f" (W0 e2e {(e2e['ratio'] - 1) * 100:+.1f}%)" if "ratio" in e2e else ""
            rec, _promoted = store.promote_or_add_recipe(
                scope=scope,
                summary=f"{cid}: {reason}{delta_s}; files={changed}",
                evidence={"run_id": rid, "n": n, "commit": commit, "primary": e.get("primary"), "l1": e.get("l1")},
                dedup_key=dkey,
                action_type=action_type,
            )
            if rec:
                counts["recipes"] += 1
            if cited:
                store.record_attribution(cited, "win", op=cid, run_id=rid, details={"stage": stage})
        elif verdict in ("rejected", "regress") and stage in ("正确性", "服务启动", "守卫负载", "主负载", "快筛"):
            l1 = e.get("l1") or {}
            l1_s = f" [L1 real={l1.get('real')} max_drift={l1.get('max_drift')}]" if l1 else ""
            rec = store.add(
                "failure",
                scope=scope,
                summary=f"{cid} ({stage}): {reason}{l1_s}; files={changed}",
                evidence={"run_id": rid, "n": n, "commit": commit, "stage": stage, "l1": l1, "guards": e.get("guards")},
                dedup_key=dkey,
                action_type=action_type,
                invalidators=[f"do not re-apply same edit on {changed} without addressing {stage} failure"],
            )
            if rec:
                counts["failures"] += 1
            if cited:
                store.record_attribution(cited, "loss", op=cid, run_id=rid, details={"stage": stage})
        elif verdict == "insufficient":
            # InferRSI 3-state rule: INCONCLUSIVE never writes a positive recipe or 'win' attribution.
            if cited:
                store.record_attribution(cited, "inconclusive", op=cid, run_id=rid, details={"stage": stage})
            e2e = (e.get("primary") or {}).get("e2e") or {}
            ratio = e2e.get("ratio")
            if isinstance(ratio, (int, float)) and abs(float(ratio) - 1.0) < 0.015:
                delta_s = f" (W0 e2e {(float(ratio) - 1.0) * 100:+.1f}%)"
                rec = store.add(
                    "failure",
                    scope=scope,
                    summary=f"[below_bar] {cid} ({stage}): {reason}{delta_s}; files={changed}",
                    evidence={"run_id": rid, "n": n, "commit": commit, "stage": stage, "primary": e.get("primary"), "subkind": "below_bar"},
                    dedup_key=f"{dkey}:below_bar",
                    action_type=action_type,
                    invalidators=["only retry if trace-proven wall share clears min_step_gain_pct and verified delta clears outer tolerance"],
                )
                if rec:
                    counts["failures"] += 1
    return counts


def seed_gb10_qwen4(store: MemoryStore) -> dict[str, int]:
    """Seed verified DGX Spark GB10 / Qwen4-35B-A3B-FP8 facts, failures, and recipes."""
    base = {"soc": "gb10-sm121", "engine": "vllm", "model": "Qwen4-35B-A3B-FP8", "op": ""}
    c = {"fact": 0, "failure": 0, "recipe": 0}

    entries = [
        ("fact", "", "GB10 (sm_121) 规格峰值带宽 273 GB/s、持续实际带宽 ~250 GB/s、L2 24 MB；冷 L2 微基准权重池必须 >= 96 MB。", {"source": "profile3"}),
        ("fact", "", "Qwen4-35B-A3B-FP8 (H=2048, V=248320, 30 GDN + 10 QSA + 256 专家) M=1 单步权重+状态读入 4.954 GB，250 GB/s 下物理下限 19.82 ms/tok。", {"source": "profile3"}),
        ("fact", "deep_gemm_moe", "GB10 DeepGEMM UE8M0 scale: w1_scale=(256,1024,4) int32 stride=(4096,1,1024); w2_scale=(256,2048,1) int32 stride=(2048,1,2048)。", {"source": "P1"}),
        ("fact", "hc_up_gate_mix", "hc_up_gate_mix_small_m CuteDSL 冷 L2 已达 18.52 us (226.5 GB/s)，Triton 重写仅快 0.38 us (-0.03 ms/tok)，无继续投入空间。", {"source": "P4-bench"}),
        ("fact", "fp8_moe_m4", "M=4 路由均匀分布平均激活 30.6 个唯一专家 (96.1 MB)，@250 GB/s 理论下限 384.5 us/layer；DeepGEMM 已达 412.9 us，空间 <7%。", {"source": "P6-bench"}),
        ("failure", "shared_down", "shared_down (2048,512) CuteSkinnyGemm plan 在 L1 64-token 贪心回放触发 real=1 (max_drift=0.467~0.80)，严禁合入。", {"run": "20261222-p3-run"}),
        ("failure", "router", "router (256,2048) CuteSkinnyGemm plan (opb=1,vw=2) 触发 L1 real=1 (max_drift=0.323)。", {"run": "20261222-p3v2-run"}),
        ("failure", "P0clean", "_skinny_gemm._PREFETCH_TILES 2->4 + hc scalar inj + hc_down_silu split_k=2 触发 L1 real=1 (max_drift=0.443)。", {"run": "20261221-005550-run"}),
        ("failure", "P5f", "K=512 2-pass .cs FP8 MoE 虽冷 L2 快 2.8 us/layer，但在真实模型 L1 回放触发 real=1 (max_drift=0.313)。", {"run": "20261222-p3v2-run"}),
        ("failure", "two_stage_lm_head", "禁止按 M=2 循环重复读 270 MB int4 权重（P2v2 在 M=8 耗时 4.30 ms 导致 HC8 -1.9%）；禁止漏预热 M=16/32（M%16==0 特化导致 180 ms JIT 尖峰）。", {"run": "hc_results"}),
        ("recipe", "gb10_small_m_fp8_moe", "P1: M<=2 融合 2-kernel Triton FP8 MoE 必须保留 e.to(tl.int64) 与 `if e < 0: store 0; return` 守卫（CUDA Graph dummy 会传 -1）。", {"commit": "b5325bc"}),
        ("recipe", "two_stage_lm_head", "P2v3: M=1/2 走 SIMT，M=3..32 走单次权重复用 Tensor-Core tl.dot（BLOCK_M=16/32），加载期预热 M in (1,2,4,16,24,32) 零 JIT 告警。", {"commit": "04274b7"}),
        ("recipe", "low_latency_gemm", "GB10 SM121 CuteSkinnyGemm 稳定配置范式为 outputs_per_block=1 + vector_width in (2,4)；shared_gate_up (1024,2048) 27.71->16.64 us。", {"commit": "1269afc"}),
    ]
    for kind, op, summary, ev in entries:
        rec = store.add(kind, {**base, "op": op}, summary, evidence=ev)
        if rec:
            c[kind] += 1
    return c
