from __future__ import annotations

from pathlib import Path

import pandas as pd

from .strategy import BacktestResult


def export_result(result: BacktestResult, output_dir: str | Path = "outputs") -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "signals": out / "signals.csv",
        "trades": out / "trades.csv",
        "performance": out / "performance.csv",
        "equity_curve": out / "equity_curve.csv",
        "weights": out / "weights.csv",
    }

    _write_csv(result.signals, paths["signals"])
    _write_csv(result.trades, paths["trades"])
    _write_csv(result.metrics.rename("value").reset_index().rename(columns={"index": "metric"}), paths["performance"])
    _write_csv(result.daily, paths["equity_curve"])
    _write_csv(result.weights, paths["weights"])
    return paths


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, encoding="utf-8-sig")
