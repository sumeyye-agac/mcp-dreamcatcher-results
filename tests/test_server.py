import sys
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import best_run, compare_to_teacher, list_runs  # noqa: E402

KD_RUN = "p2_kd_tinycnn_cbam_rr8_sk3_a0p9_t3_seed42"


def test_list_runs_returns_all_runs():
    assert len(list_runs()) == 29


def test_list_runs_filters_by_model():
    runs = list_runs(model="crnn")
    assert len(runs) == 1
    assert runs[0]["model"] == "crnn"


def test_best_run_default_uses_validation_f1():
    run = best_run()
    assert run["run_name"] == "p1_crnn_seed42"
    assert run["best_val_f1"] == 0.795672


def test_best_run_by_test_f1():
    expected = max(list_runs(), key=lambda run: run["test_f1"])
    assert best_run("test_f1")["run_name"] == expected["run_name"]


def test_best_run_rejects_unknown_metric():
    with pytest.raises(ToolError):
        best_run("bad")


def test_compare_to_teacher_difference():
    result = compare_to_teacher(KD_RUN)
    assert result["f1_diff_pp"] == -1.11


def test_compare_to_teacher_rejects_non_kd_run():
    with pytest.raises(ToolError):
        compare_to_teacher("p1_crnn_seed42")
