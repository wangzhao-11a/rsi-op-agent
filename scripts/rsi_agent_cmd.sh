#!/bin/bash
# Plug rsi-op-agent directly into rsi-infra-mini:
#   python -m rsi run --config examples/vllm-dgx/task.toml \
#     --agent-cmd "bash /path/to/rsi-op-agent/scripts/rsi_agent_cmd.sh /path/to/configs/gb10_qwen4.toml"
set -eu
CFG=${1:?usage: rsi_agent_cmd.sh <config.toml>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${RSI_OP_AGENT_PYTHON:-python3}
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m op_agent run --config "$CFG" --workspace "$PWD"
