# rsi-op-agent

脱离人工交互对话后，用于**自主完成算子级推理优化内层工程闭环**的独立仓库。继续复用 `codex exec` 作为代码编辑执行器，在其外围套上**多流 Roofline 剖析 + 溯源记忆库 + 4 道硬门控微基准沙箱 + 内层自动修复/放弃**，并通过标准 3 环境变量协议（`RSI_BRIEF` / `RSI_CONTEXT` / `RSI_CARD`）直接接入 `rsi-infra-mini` 外层统计裁判。

| 平台 | 状态 | 说明 |
|---|---|---|
| NVIDIA DGX Spark（GB10 / `sm_121`） | ✅ 已验证 | 预设 `gb10-sm121` 硬件参数、冷池阈值（`96 MB`）与已验证经验/黑名单种子 |
| 昇腾 Ascend 910B / A3 | 🟡 验证中 | 已预留 `ascend-910b` / `ascend-a3` 配置模板与 `acl_graph` 契约，待实机联调验收 |

---

## 一、核心架构（三层解耦）

```text
rsi-infra-mini（外层确定性裁判：A/A 标定 · 路径白名单 · L1 贪心回放 · 守卫/留出 · 留一消融）
      ▲ 只收干净引擎 diff + RSI_CARD                  │ 下发 RSI_BRIEF + RSI_CONTEXT (含 ledger.jsonl)
      │                                               ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ rsi-op-agent（本仓库，内层自主工程循环）                                     │
│  1. 多流 Roofline 剖析（op_agent/profiler.py）                              │
│     sweep-line 计算真实 wall_ms / solo_ms / ovlp_ms / overlap_ratio，       │
│     按 sustained_bw_gbps 标记已贴墙的 SATURATED 算子                         │
│  2. 溯源记忆库（op_agent/memory.py）                                        │
│     按 (soc, engine, model) 强匹配召回 facts / failures 黑名单 / recipes；  │
│     自动 ingest 外层 ledger.jsonl 的 L1 漂移与采纳结果                       │
│  3. 自研阶段化 Agent Loop（op_agent/agent_loop/，可选 codex.py / openai_api）│
│     TRIAGE→PROBE→IMPLEMENT→VERIFY_REPAIR 状态机 · SSE 流式重试 · 上下文折叠 │
│     AST get_symbols · 循环内 run_probe / run_verify · events.jsonl 事件流   │
│  4. 4 道强制自检门控（op_agent/sandbox.py + verify_templates.py）           │
│     ① accuracy（真实布局 + 边界 dummy -1 + cos / max_abs_diff / top2_err）  │
│     ② graph（CUDA Graph / ACLGraph 捕获与 replay 逐位一致）                 │
│     ③ jit（全档 M 首调零 JIT 尖峰，覆盖 M%16==0 等整除特化）                 │
│     ④ speedup（冷 L2 权重池达标 + 主档收益达标 + 多档 M 均不退化）           │
│  5. 自动修复 / 提前止损（op_agent/loop.py）                                 │
│     仅 speedup 不足 → 立即重置并记失败记忆切换下一个假设；                   │
│     编译/精度/Graph/JIT/高并发退化 → 把诊断喂回 Codex 内层迭代修复；          │
│     全部通过 → 清理临时 .op_agent/，留干净 diff + RSI_CARD 交外层裁判终审    │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、快速开始

### 1. 安装与离线测试

```bash
pip install -e ".[dev]"
python -m pytest -v
```

### 2. 初始化 GB10 溯源记忆种子

```bash
rsi-op-agent memory init-gb10 --root /home/admin/rsi-dgx/op-agent-memory
rsi-op-agent memory list --root /home/admin/rsi-dgx/op-agent-memory --soc gb10-sm121
```

### 3. 生成多流 Roofline 剖析报告（直接喂给任务书）

```bash
rsi-op-agent profile \
  --trace /home/admin/rsi-dgx/profile3/out/W0_xxx.pt.trace.json \
  --hardware gb10-sm121 \
  --anchor _lm_head_ \
  --out /home/admin/rsi-dgx/op-agent-memory/roofline.md
```

### 4. 构建 Codex 沙箱并接入 `rsi-infra-mini`

```bash
docker build -t rsi-agent:codex -f docker/Dockerfile.codex .

# 在 rsi-infra-mini 仓库下直接通过 --agent-cmd 接入：
python -m rsi run --config examples/vllm-dgx/task.toml \
  --agent-cmd "bash /path/to/rsi-op-agent/scripts/rsi_agent_cmd.sh /path/to/rsi-op-agent/configs/gb10_qwen4.toml"
```

---

## 三、目录结构

| 路径 | 职责 |
|---|---|
| `op_agent/backends.py` | 硬件画像（`gb10-sm121`、`ascend-910b`、`ascend-a3`、`h100-sm90`） |
| `op_agent/config.py` | TOML + Pydantic 配置校验 |
| `op_agent/profiler.py` | 多流 sweep-line 墙钟归因与 Roofline 排序 |
| `op_agent/memory.py` | 强作用域 JSONL 记忆库、`ledger.jsonl` 自动沉淀与 GB10 种子 |
| `op_agent/verify_templates.py` | 只读挂载进沙箱的 `op_agent_harness.py` 标准测速/校验辅助库 |
| `op_agent/sandbox.py` | 跨平台 `DeviceLock` 独占锁、Docker/Local/Mock 沙箱、4 道硬门控判定 |
| `op_agent/codex.py` | `codex exec` 封装（Docker / Local / Replay）与动作卡解析 |
| `op_agent/brief.py` | 组装外层任务书、Roofline、记忆黑名单、4 门控契约与修复诊断 |
| `op_agent/loop.py` | 双层循环状态机（假设切换 / 内层修复 / 越界回滚 / 轨迹落盘） |
| `op_agent/__main__.py` | `run` / `profile` / `verify` / `memory` CLI 入口 |
| `configs/` | `gb10_qwen4.toml`（✅）与 `ascend_910b.toml`（🟡 验证中） |
| `tests/` | 完全离线的单元测试与端到端 Git 闭环回放测试 |
