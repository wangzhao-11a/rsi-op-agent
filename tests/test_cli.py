import json
from pathlib import Path

from op_agent.__main__ import main


def test_cli_memory_and_profile(tmp_path: Path, capsys):
    mem_root = tmp_path / "mem"
    assert main(["memory", "init-gb10", "--root", str(mem_root)]) == 0
    assert main(["memory", "list", "--root", str(mem_root), "--soc", "gb10-sm121"]) == 0
    out = capsys.readouterr().out
    assert "shared_down" in out
    assert "P2v3" in out

    trace = tmp_path / "W0.pt.trace.json"
    trace.write_text(json.dumps({
        "traceEvents": [
            {"cat": "kernel", "ph": "X", "ts": 0, "dur": 500, "tid": 7, "name": "_lm_head_q4"},
            {"cat": "kernel", "ph": "X", "ts": 500, "dur": 1000, "tid": 7, "name": "CuteSkinnyGemm"},
            {"cat": "kernel", "ph": "X", "ts": 1500, "dur": 500, "tid": 7, "name": "_lm_head_q4"},
        ]
    }), encoding="utf-8")
    md_out = tmp_path / "roofline.md"
    assert main(["profile", "--trace", str(trace), "--hardware", "gb10-sm121", "--out", str(md_out)]) == 0
    assert md_out.exists()
    assert "CuteDSL_skinny_gemm" in md_out.read_text(encoding="utf-8")
