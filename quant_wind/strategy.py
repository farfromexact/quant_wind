from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class BacktestConfig:
    start_date: str
    end_date: str
    holding_count: int = 5
    min_holding_count: int = 3
    rebalance_frequency: str = "W-FRI"
    momentum_windows: tuple[int, ...] = (20, 60, 120)
    volatility_window: int = 60
    moving_average_window: int = 120
    liquidity_window: int = 20
    min_history_days: int = 120
    min_avg_amount: float = 30_000_000.0
    volatility_penalty: float = 0.35
    transaction_cost: float = 0.00125
    partial_exposure_when_few_names: bool = True


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    weights: pd.DataFrame
    signals: pd.DataFrame
    trades: pd.DataFrame
    metrics: pd.Series
    latest_signal: pd.DataFrame


def run_rotation_backtest(
    prices: pd.DataFrame,
    amounts: pd.DataFrame,
    names: dict[str, str] | None,
    config: BacktestConfig,
) -> BacktestResult:
    _validate_config(config)
    prices = _clean_frame(prices)
    amounts = _clean_frame(amounts).reindex(index=prices.index, columns=prices.columns)
    names = names or {code: code for code in prices.columns}

    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date)
    all_dates = prices.loc[:end].index
    trading_dates = prices.loc[start:end].index
    if len(trading_dates) < 2:
        raise ValueError("Not enough trading dates in the requested backtest range.")

    returns = prices.ffill().pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    factors = _compute_factors(prices, amounts, returns, config)
    signal_dates = _select_signal_dates(trading_dates, config.rebalance_frequency)

    weights = pd.DataFrame(0.0, index=trading_dates, columns=prices.columns)
    turnover = pd.Series(0.0, index=trading_dates)
    signal_records: list[dict] = []
    trade_records: list[dict] = []

    current = pd.Series(0.0, index=prices.columns)
    targets: list[tuple[pd.Timestamp, pd.Timestamp, pd.Series, pd.DataFrame]] = []
    for signal_date in signal_dates:
        if signal_date not in all_dates:
            continue
        loc = all_dates.get_loc(signal_date)
        if isinstance(loc, slice) or loc + 1 >= len(all_dates):
            continue
        effective_date = all_dates[loc + 1]
        if effective_date < trading_dates[0] or effective_date > trading_dates[-1]:
            continue

        target, details = _target_for_date(signal_date, prices.columns, names, factors, config)
        targets.append((signal_date, effective_date, target, details))

    for idx, (signal_date, effective_date, target, details) in enumerate(targets):
        start_loc = trading_dates.get_loc(effective_date)
        next_effective = targets[idx + 1][1] if idx + 1 < len(targets) else None
        end_loc = trading_dates.get_loc(next_effective) - 1 if next_effective in trading_dates else len(trading_dates) - 1
        weights.iloc[start_loc : end_loc + 1] = target.reindex(weights.columns).fillna(0.0).to_numpy()

        one_way_turnover = float((target - current).abs().sum())
        turnover.loc[effective_date] = one_way_turnover

        details = details.copy()
        details["signal_date"] = signal_date
        details["effective_date"] = effective_date
        signal_records.extend(details.to_dict("records"))

        trade_delta = (target - current).replace(0.0, np.nan).dropna()
        for code, delta in trade_delta.items():
            trade_records.append(
                {
                    "effective_date": effective_date,
                    "code": code,
                    "name": names.get(code, code),
                    "weight_before": float(current.get(code, 0.0)),
                    "weight_after": float(target.get(code, 0.0)),
                    "weight_delta": float(delta),
                    "turnover_cost": abs(float(delta)) * config.transaction_cost,
                }
            )
        current = target

    aligned_returns = returns.reindex(index=trading_dates, columns=prices.columns).fillna(0.0)
    gross_return = (weights * aligned_returns).sum(axis=1)
    cost = turnover * config.transaction_cost
    net_return = gross_return - cost
    nav = (1.0 + net_return).cumprod()
    drawdown = nav / nav.cummax() - 1.0

    daily = pd.DataFrame(
        {
            "gross_return": gross_return,
            "cost": cost,
            "net_return": net_return,
            "nav": nav,
            "drawdown": drawdown,
            "turnover": turnover,
            "exposure": weights.sum(axis=1),
        }
    )
    metrics = _compute_metrics(daily)

    signals = pd.DataFrame(signal_records)
    if not signals.empty:
        signals = signals[
            [
                "signal_date",
                "effective_date",
                "code",
                "name",
                "target_weight",
                "score",
                "momentum",
                "volatility",
                "avg_amount",
                "reason",
            ]
        ].sort_values(["signal_date", "target_weight", "score"], ascending=[True, False, False])

    trades = pd.DataFrame(trade_records)
    if not trades.empty:
        trades = trades.sort_values(["effective_date", "code"]).reset_index(drop=True)

    latest_signal = _latest_signal(signals)
    return BacktestResult(
        daily=daily,
        weights=weights,
        signals=signals.reset_index(drop=True),
        trades=trades,
        metrics=metrics,
        latest_signal=latest_signal,
    )


def _validate_config(config: BacktestConfig) -> None:
    if config.holding_count <= 0:
        raise ValueError("holding_count must be positive.")
    if config.min_holding_count <= 0:
        raise ValueError("min_holding_count must be positive.")
    if not config.momentum_windows:
        raise ValueError("At least one momentum window is required.")
    if min(config.momentum_windows) <= 0:
        raise ValueError("Momentum windows must be positive.")
    if config.transaction_cost < 0:
        raise ValueError("transaction_cost cannot be negative.")


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    clean = frame.copy()
    clean.index = pd.to_datetime(clean.index)
    clean = clean.sort_index()
    clean = clean.loc[~clean.index.duplicated(keep="last")]
    clean.columns = [str(col).upper() for col in clean.columns]
    return clean.apply(pd.to_numeric, errors="coerce")


def _compute_factors(
    prices: pd.DataFrame,
    amounts: pd.DataFrame,
    returns: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, pd.DataFrame]:
    momentum_tables = [prices / prices.shift(window) - 1.0 for window in config.momentum_windows]
    z_momentum = [_cross_sectional_zscore(table) for table in momentum_tables]
    momentum_score = sum(z_momentum) / len(z_momentum)
    raw_momentum = sum(momentum_tables) / len(momentum_tables)

    volatility = returns.rolling(config.volatility_window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    volatility_score = _cross_sectional_zscore(volatility)
    moving_average = prices.rolling(config.moving_average_window).mean()
    avg_amount = amounts.rolling(config.liquidity_window).mean()
    history_ok = prices.notna().rolling(config.min_history_days).sum() >= config.min_history_days

    eligible = (
        history_ok
        & (prices > moving_average)
        & (raw_momentum > 0)
        & (avg_amount >= config.min_avg_amount)
        & momentum_score.notna()
    )
    score = (momentum_score - config.volatility_penalty * volatility_score).where(eligible)
    return {
        "score": score,
        "momentum": raw_momentum,
        "volatility": volatility,
        "avg_amount": avg_amount,
        "eligible": eligible.astype(float),
    }


def _cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True).replace(0.0, np.nan)
    return frame.sub(mean, axis=0).div(std, axis=0)


def _select_signal_dates(dates: pd.DatetimeIndex, frequency: str) -> list[pd.Timestamp]:
    frequency = frequency.upper()
    series = pd.Series(dates, index=dates)
    if frequency == "D":
        return list(dates)
    if frequency.startswith("W"):
        return list(series.resample("W-FRI").last().dropna())
    if frequency == "M":
        return list(series.resample("ME").last().dropna())
    raise ValueError("rebalance_frequency must be one of: D, W-FRI, M.")


def _target_for_date(
    signal_date: pd.Timestamp,
    columns: Sequence[str],
    names: dict[str, str],
    factors: dict[str, pd.DataFrame],
    config: BacktestConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    score_row = factors["score"].loc[signal_date].dropna().sort_values(ascending=False)
    selected = score_row.head(config.holding_count)

    target = pd.Series(0.0, index=columns)
    if selected.empty:
        details = pd.DataFrame(
            columns=["code", "name", "target_weight", "score", "momentum", "volatility", "avg_amount", "reason"]
        )
        return target, details

    exposure = 1.0
    if len(selected) < config.min_holding_count:
        exposure = len(selected) / config.min_holding_count if config.partial_exposure_when_few_names else 0.0
    weight = exposure / len(selected) if len(selected) else 0.0
    target.loc[selected.index] = weight

    detail_rows = []
    for code, score in selected.items():
        detail_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "target_weight": float(target.loc[code]),
                "score": float(score),
                "momentum": _safe_factor_value(factors["momentum"], signal_date, code),
                "volatility": _safe_factor_value(factors["volatility"], signal_date, code),
                "avg_amount": _safe_factor_value(factors["avg_amount"], signal_date, code),
                "reason": "top_score_trend_liquid",
            }
        )
    return target, pd.DataFrame(detail_rows)


def _safe_factor_value(frame: pd.DataFrame, date: pd.Timestamp, code: str) -> float:
    value = frame.at[date, code] if date in frame.index and code in frame.columns else np.nan
    return float(value) if pd.notna(value) else np.nan


def _compute_metrics(daily: pd.DataFrame) -> pd.Series:
    if daily.empty:
        return pd.Series(dtype=float)

    nav = daily["nav"]
    returns = daily["net_return"]
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / TRADING_DAYS_PER_YEAR)
    total_return = nav.iloc[-1] - 1.0
    annual_return = nav.iloc[-1] ** (1 / years) - 1.0
    volatility = returns.std(ddof=0) * np.sqrt(TRADING_DAYS_PER_YEAR)
    downside_returns = returns[returns < 0]
    downside_volatility = downside_returns.std(ddof=0) * np.sqrt(TRADING_DAYS_PER_YEAR)
    max_drawdown = daily["drawdown"].min()
    monthly = nav.resample("ME").last().pct_change(fill_method=None).dropna()

    return pd.Series(
        {
            "total_return": total_return,
            "annual_return": annual_return,
            "max_drawdown": max_drawdown,
            "volatility": volatility,
            "downside_volatility": downside_volatility,
            "sharpe": _safe_divide(annual_return, volatility),
            "sortino": _safe_divide(annual_return, downside_volatility),
            "calmar": _safe_divide(annual_return, abs(max_drawdown)),
            "monthly_win_rate": float((monthly > 0).mean()) if len(monthly) else np.nan,
            "annual_turnover": daily["turnover"].sum() / years,
            "avg_exposure": daily["exposure"].mean(),
            "final_nav": nav.iloc[-1],
        },
        dtype=float,
    )


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0 or pd.isna(denominator):
        return np.nan
    return numerator / denominator


def _latest_signal(signals: pd.DataFrame) -> pd.DataFrame:
    if signals.empty or "signal_date" not in signals.columns:
        return signals.copy()
    latest = signals["signal_date"].max()
    return signals[signals["signal_date"] == latest].copy().reset_index(drop=True)
