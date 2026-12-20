"""Tests enforcing strict separation between v4_1p proposal rows and cmd_calibrate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from p_accept.cli import main as cli_main


def _legacy_v41_row(label: int, shift: float) -> dict[str, object]:
    return {
        "y_accept": label,
        "r_overall": 0.4 + shift,
        "r_V": 0.45 + shift,
        "u_vh_harm": 0.42 + shift,
        "r_experiments": 0.5 + shift,
        "pl_margin": 0.1 + shift,
        "borda_mean": 0.45 + shift,
    }


def _legacy_rows() -> list[dict[str, object]]:
    return [
        _legacy_v41_row(0, -0.2),
        _legacy_v41_row(0, -0.1),
        _legacy_v41_row(1, 0.2),
        _legacy_v41_row(1, 0.35),
    ]


@pytest.mark.parametrize(
    "poison",
    [
        {"calibrated": False},
        {"engine": "v4_1p"},
        {"prompt_version": "v4_1p:abcdef123456"},
    ],
)
@pytest.mark.parametrize("position", ["first", "last"])
@pytest.mark.parametrize(
    "extra_args",
    [
        ["--pipeline", "auto"],
        ["--pipeline", "v4_1"],
        ["--pipeline", "v2"],
        ["--calibrator", "borda"],
    ],
)
def test_cmd_calibrate_rejects_v41p_rows_everywhere(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    poison: dict[str, object],
    position: str,
    extra_args: list[str],
) -> None:
    rows = _legacy_rows()
    bad_row = {**_legacy_v41_row(1, 0.3), **poison}
    if position == "first":
        rows.insert(0, bad_row)
    else:
        rows.append(bad_row)

    feat_path = tmp_path / "features.json"
    feat_path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    out_path = tmp_path / "weights.json"
    rc = cli_main(["calibrate", "--features-json", str(feat_path), *extra_args, "--out", str(out_path)])
    assert rc == 2
    assert not out_path.exists()
    assert "Calibration firewall blocked" in capsys.readouterr().err


def test_cmd_calibrate_preserves_legitimate_v41_and_borda_rows(tmp_path: Path) -> None:
    feat_path = tmp_path / "features.json"
    feat_path.write_text(json.dumps({"rows": _legacy_rows()}), encoding="utf-8")
    out_v41 = tmp_path / "v41_weights.json"
    rc_v41 = cli_main(["calibrate", "--features-json", str(feat_path), "--pipeline", "v4_1", "--out", str(out_v41)])
    assert rc_v41 == 0
    assert out_v41.is_file()

    out_borda = tmp_path / "borda_weights.json"
    rc_borda = cli_main(["calibrate", "--features-json", str(feat_path), "--calibrator", "borda", "--out", str(out_borda)])
    assert rc_borda == 0
    assert out_borda.is_file()
