from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_UNIVERSE_PATH = Path(__file__).resolve().parents[1] / "data" / "universe_industry_etf.csv"


class WindDataError(RuntimeError):
    """Raised when WindPy cannot provide a usable data response."""


@dataclass(frozen=True)
class MarketData:
    prices: pd.DataFrame
    amounts: pd.DataFrame
    names: dict[str, str]
    source: str


def read_universe(path: str | Path = DEFAULT_UNIVERSE_PATH) -> pd.DataFrame:
    universe_path = Path(path)
    if not universe_path.exists():
        raise FileNotFoundError(f"Universe file not found: {universe_path}")

    universe = pd.read_csv(universe_path, dtype={"code": str, "name": str})
    required = {"code", "name"}
    missing = required.difference(universe.columns)
    if missing:
        raise ValueError(f"Universe file is missing columns: {sorted(missing)}")

    if "enabled" in universe.columns:
        universe = universe[universe["enabled"].astype(str).str.lower().isin({"1", "true", "yes", "y"})]

    universe = universe.dropna(subset=["code"]).copy()
    universe["code"] = universe["code"].str.strip().str.upper()
    universe["name"] = universe["name"].fillna(universe["code"]).astype(str).str.strip()
    universe = universe.drop_duplicates(subset=["code"]).sort_values("code").reset_index(drop=True)

    if universe.empty:
        raise ValueError("Universe is empty after applying enabled filters.")
    return universe


def generate_sample_market_data(
    universe: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    seed: int = 42,
) -> MarketData:
    """Create deterministic demo data so the app can be exercised without WindPy."""

    dates = pd.bdate_range(start=pd.Timestamp(start_date), end=pd.Timestamp(end_date))
    if len(dates) < 60:
        raise ValueError("Sample data needs at least 60 business days.")

    codes = universe["code"].tolist()
    names = dict(zip(universe["code"], universe["name"]))
    rng = np.random.default_rng(seed)

    n_dates = len(dates)
    n_assets = len(codes)
    time = np.linspace(0, 8 * np.pi, n_dates)

    market = 0.00015 + 0.006 * rng.standard_normal(n_dates)
    cycles = np.vstack(
        [
            0.0018 * np.sin(time + phase)
            for phase in np.linspace(0, 2 * np.pi, max(n_assets, 2), endpoint=False)
        ]
    )[:n_assets]
    noise = 0.012 * rng.standard_normal((n_assets, n_dates))
    drift = rng.normal(0.00008, 0.00018, size=(n_assets, 1))
    returns = np.clip(market + cycles + noise + drift, -0.09, 0.09)

    prices = pd.DataFrame((1 + returns).cumprod(axis=1).T * 1.0, index=dates, columns=codes)
    base_amount = rng.lognormal(mean=np.log(80_000_000), sigma=0.55, size=(1, n_assets))
    amount_noise = rng.lognormal(mean=0, sigma=0.35, size=(n_dates, n_assets))
    amounts = pd.DataFrame(base_amount * amount_noise, index=dates, columns=codes)

    return MarketData(prices=prices, amounts=amounts, names=names, source="sample")


class WindDataProvider:
    def __init__(self, universe_path: str | Path = DEFAULT_UNIVERSE_PATH):
        self.universe_path = Path(universe_path)

    def fetch_market_data(
        self,
        start_date: str | pd.Timestamp,
        end_date: str | pd.Timestamp,
        warmup_days: int = 260,
        batch_size: int = 80,
    ) -> MarketData:
        universe = read_universe(self.universe_path)
        codes = universe["code"].tolist()
        names = dict(zip(universe["code"], universe["name"]))

        wind = self._connect_wind()
        start = (pd.Timestamp(start_date) - pd.tseries.offsets.BDay(warmup_days)).strftime("%Y-%m-%d")
        end = pd.Timestamp(end_date).strftime("%Y-%m-%d")

        prices = self._fetch_wsd_field(wind, codes, "close", start, end, batch_size=batch_size)
        amounts = self._fetch_wsd_field(wind, codes, "amt", start, end, batch_size=batch_size)
        prices = prices.apply(pd.to_numeric, errors="coerce").sort_index()
        amounts = amounts.apply(pd.to_numeric, errors="coerce").reindex(prices.index).sort_index()

        if prices.dropna(how="all").empty:
            raise WindDataError("Wind returned no price data for the selected ETF universe.")

        return MarketData(prices=prices, amounts=amounts, names=names, source="wind")

    @staticmethod
    def _connect_wind():
        try:
            from WindPy import w  # type: ignore
        except ImportError as exc:
            raise WindDataError(
                "WindPy is not installed in this Python environment. "
                "Run the app from the Python environment bundled with your Wind terminal."
            ) from exc

        started = w.start()
        error_code = getattr(started, "ErrorCode", 0)
        if error_code != 0:
            raise WindDataError(f"WindPy failed to start. ErrorCode={error_code}")
        return w

    def _fetch_wsd_field(
        self,
        wind,
        codes: list[str],
        field: str,
        start_date: str,
        end_date: str,
        batch_size: int,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for batch in _chunks(codes, batch_size):
            response = wind.wsd(",".join(batch), field, start_date, end_date, "PriceAdj=F;Fill=Blank")
            error_code = getattr(response, "ErrorCode", 0)
            if error_code != 0:
                raise WindDataError(f"Wind wsd failed for field={field}, ErrorCode={error_code}")

            frame = _wind_single_field_to_frame(response, expected_codes=batch)
            frames.append(frame)

        return pd.concat(frames, axis=1).sort_index()


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(values), size):
        yield values[i : i + size]


def _wind_single_field_to_frame(response, expected_codes: list[str]) -> pd.DataFrame:
    times = pd.to_datetime(getattr(response, "Times", []))
    codes = list(getattr(response, "Codes", expected_codes) or expected_codes)
    data = list(getattr(response, "Data", []))

    if len(times) == 0:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=codes, dtype=float)

    if len(data) == len(codes):
        return pd.DataFrame({code: values for code, values in zip(codes, data)}, index=times)

    if len(codes) == 1 and len(data) == 1:
        return pd.DataFrame({codes[0]: data[0]}, index=times)

    frame = pd.DataFrame(data).T
    if frame.shape[1] != len(codes):
        raise WindDataError(
            f"Unexpected Wind data shape: rows={frame.shape[0]}, cols={frame.shape[1]}, codes={len(codes)}"
        )
    frame.index = times
    frame.columns = codes
    return frame
