from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
import io
import time
from dataclasses import dataclass
from datetime import date, timedelta
from urllib.request import Request, urlopen

import pandas as pd
import yfinance as yf


NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
EMA_SPAN = 20

EXCLUDED_NAME_TERMS = (
    " warrant",
    " warrants",
    " right",
    " rights",
    " unit",
    " units",
    " preferred",
    " preference",
    " depositary",
    " note",
    " notes",
    " bond",
    " bonds",
    " debenture",
    " etf",
    " etn",
    " fund",
)


@dataclass(frozen=True)
class ScreenResult:
    ticker: str
    latest_close: float
    ema20: float
    low_45d: float
    high_45d: float
    range_pct: float
    avg_volume_45d: float
    low_date: str
    high_date: str


@dataclass
class ScreenStats:
    scanned: int = 0
    matched: int = 0
    skipped_download: int = 0
    skipped_data: int = 0
    filtered_out: int = 0


def fetch_symbol_directory(url: str) -> pd.DataFrame:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urlopen(request, timeout=90) as response:
                text = response.read().decode("utf-8", errors="replace")
            break
        except IncompleteRead as exc:
            last_error = exc
            if attempt == 3 and exc.partial:
                print(f"Warning: using partial symbol directory after incomplete download: {url}")
                text = exc.partial.decode("utf-8", errors="replace")
                break
            if attempt == 3:
                raise RuntimeError(f"Failed to download symbol directory: {url}") from last_error
            time.sleep(attempt * 2)
        except Exception as exc:
            last_error = exc
            if attempt == 3:
                raise RuntimeError(f"Failed to download symbol directory: {url}") from last_error
            time.sleep(attempt * 2)

    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.startswith("File Creation Time")
    ]
    frame = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str)
    return frame.apply(lambda column: column.str.strip() if column.dtype == "object" else column)


def looks_like_common_stock(security_name: str) -> bool:
    normalized = f" {security_name.lower()} "
    return not any(term in normalized for term in EXCLUDED_NAME_TERMS)


def to_yahoo_symbol(symbol: object) -> str | None:
    if pd.isna(symbol) or not isinstance(symbol, str):
        return None
    symbol = symbol.strip()
    if not symbol or "$" in symbol:
        return None
    if any(character in symbol for character in ("^", " ", "/")):
        return None
    return symbol.replace(".", "-")


def load_us_stock_universe() -> list[str]:
    nasdaq = fetch_symbol_directory(NASDAQ_LISTED_URL)
    nasdaq = nasdaq[
        (nasdaq["ETF"] == "N")
        & (nasdaq["Test Issue"] == "N")
        & (nasdaq["Financial Status"] == "N")
        & nasdaq["Security Name"].map(looks_like_common_stock)
    ]
    nasdaq_symbols = nasdaq["Symbol"].tolist()

    other = fetch_symbol_directory(OTHER_LISTED_URL)
    other = other[
        other["Exchange"].isin(["N", "A"])
        & (other["ETF"] == "N")
        & (other["Test Issue"] == "N")
        & other["Security Name"].map(looks_like_common_stock)
    ]
    other_symbols = other["ACT Symbol"].tolist()

    symbols = []
    for symbol in nasdaq_symbols + other_symbols:
        yahoo_symbol = to_yahoo_symbol(symbol)
        if yahoo_symbol:
            symbols.append(yahoo_symbol)

    return sorted(set(symbols))


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def get_ticker_frame(raw: pd.DataFrame, ticker: str, batch_size: int) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    if not isinstance(raw.columns, pd.MultiIndex):
        return raw if batch_size == 1 else pd.DataFrame()

    level_0 = raw.columns.get_level_values(0)
    level_1 = raw.columns.get_level_values(1)
    if ticker in level_0:
        return raw[ticker]
    if ticker in level_1:
        return raw.xs(ticker, axis=1, level=1)
    return pd.DataFrame()


def find_best_rise(window: pd.DataFrame) -> tuple[float, float, float, object, object] | None:
    best: tuple[float, float, float, object, object] | None = None
    prior_low: float | None = None
    prior_low_date: object | None = None

    for current_date, row in window.iterrows():
        current_high = float(row["High"])
        current_low = float(row["Low"])

        if prior_low is not None and prior_low > 0:
            rise_pct = (current_high - prior_low) / prior_low * 100
            if best is None or rise_pct > best[0]:
                best = (rise_pct, prior_low, current_high, prior_low_date, current_date)

        if prior_low is None or current_low < prior_low:
            prior_low = current_low
            prior_low_date = current_date

    return best


def screen_ticker(
    ticker: str,
    prices: pd.DataFrame,
    days: int,
    min_range: float,
    min_price: float,
    min_volume: float,
) -> tuple[ScreenResult | None, str | None]:
    required_columns = {"High", "Low", "Close", "Volume"}
    if prices.empty or not required_columns.issubset(prices.columns):
        return None, "download"

    prices = prices.sort_index()
    prices = prices.dropna(subset=["High", "Low", "Close", "Volume"])
    if len(prices) < max(days, EMA_SPAN):
        return None, "data"

    window = prices.tail(days)
    if len(window) < days:
        return None, "data"

    latest_close = float(prices["Close"].iloc[-1])
    ema20 = float(prices["Close"].ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1])
    avg_volume_45d = float(window["Volume"].mean())

    best_rise = find_best_rise(window)
    if best_rise is None:
        return None, "data"
    range_pct, low_45d, high_45d, low_date_index, high_date_index = best_rise

    if (
        range_pct < min_range
        or latest_close <= min_price
        or avg_volume_45d <= min_volume
        or latest_close <= ema20
    ):
        return None, "filter"

    return (
        ScreenResult(
            ticker=ticker,
            latest_close=latest_close,
            ema20=ema20,
            low_45d=low_45d,
            high_45d=high_45d,
            range_pct=range_pct,
            avg_volume_45d=avg_volume_45d,
            low_date=pd.Timestamp(low_date_index).date().isoformat(),
            high_date=pd.Timestamp(high_date_index).date().isoformat(),
        ),
        None,
    )


def screen_symbols(
    symbols: list[str],
    days: int,
    min_range: float,
    min_price: float,
    min_volume: float,
    batch_size: int,
    download_timeout: int,
) -> tuple[list[ScreenResult], ScreenStats]:
    start = date.today() - timedelta(days=max(days, EMA_SPAN) * 3)
    stats = ScreenStats(scanned=len(symbols))
    results: list[ScreenResult] = []
    batches = chunked(symbols, batch_size)

    for batch_number, batch in enumerate(batches, start=1):
        print(f"Downloading batch {batch_number}/{len(batches)}: {len(batch)} symbols...", flush=True)
        try:
            with io.StringIO() as yf_output, redirect_stdout(yf_output), redirect_stderr(yf_output):
                raw = yf.download(
                    tickers=batch,
                    start=start.isoformat(),
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=False,
                    progress=False,
                    threads=True,
                    timeout=download_timeout,
                )
        except Exception as exc:
            print(f"  skipped batch because download failed: {exc}", flush=True)
            stats.skipped_download += len(batch)
            continue

        for ticker in batch:
            ticker_frame = get_ticker_frame(raw, ticker, len(batch))
            result, reason = screen_ticker(
                ticker=ticker,
                prices=ticker_frame,
                days=days,
                min_range=min_range,
                min_price=min_price,
                min_volume=min_volume,
            )
            if result:
                results.append(result)
            elif reason == "download":
                stats.skipped_download += 1
            elif reason == "data":
                stats.skipped_data += 1
            else:
                stats.filtered_out += 1

    results.sort(key=lambda item: item.range_pct, reverse=True)
    stats.matched = len(results)
    return results, stats


def format_number(value: float, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}"


def format_volume(value: float) -> str:
    return f"{value:,.0f}"


def print_table(results: list[ScreenResult], top: int) -> None:
    shown = results[:top] if top > 0 else results
    if not shown:
        print("No stocks matched the filters.")
        return

    headers = [
        "Ticker",
        "Close",
        "EMA20",
        "45D Low",
        "45D High",
        "Range %",
        "Avg Vol",
        "Low Date",
        "High Date",
    ]
    rows = [
        [
            item.ticker,
            format_number(item.latest_close),
            format_number(item.ema20),
            format_number(item.low_45d),
            format_number(item.high_45d),
            format_number(item.range_pct),
            format_volume(item.avg_volume_45d),
            item.low_date,
            item.high_date,
        ]
        for item in shown
    ]

    widths = [
        max(len(str(row[index])) for row in [headers, *rows])
        for index in range(len(headers))
    ]
    right_aligned = {1, 2, 3, 4, 5, 6}

    def render(row: list[str]) -> str:
        cells = []
        for index, value in enumerate(row):
            text = str(value)
            cells.append(text.rjust(widths[index]) if index in right_aligned else text.ljust(widths[index]))
        return "  ".join(cells)

    print(render(headers))
    print(render(["-" * width for width in widths]))
    for row in rows:
        print(render(row))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Screen US stocks whose 45-trading-day high/low range is above a threshold."
    )
    parser.add_argument("--days", type=int, default=45, help="Trading-day window. Default: 45")
    parser.add_argument("--min-range", type=float, default=25, help="Minimum high/low range percent. Default: 25")
    parser.add_argument("--min-price", type=float, default=2, help="Minimum latest close price. Default: 2")
    parser.add_argument(
        "--min-volume",
        type=float,
        default=2_500_000,
        help="Minimum average volume over the window. Default: 2500000",
    )
    parser.add_argument("--top", type=int, default=100, help="Maximum rows to show. Use 0 for all. Default: 100")
    parser.add_argument("--batch-size", type=int, default=500, help="Yahoo Finance download batch size. Default: 500")
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=8,
        help="Seconds before a Yahoo Finance request times out. Default: 8",
    )
    parser.add_argument("--tickers", nargs="+", help="Optional symbols for a quick targeted scan.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.days <= 0:
        raise SystemExit("--days must be greater than 0")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be greater than 0")
    if args.download_timeout <= 0:
        raise SystemExit("--download-timeout must be greater than 0")

    if args.tickers:
        symbols = [
            yahoo_symbol
            for ticker in args.tickers
            if (yahoo_symbol := to_yahoo_symbol(ticker.upper()))
        ]
    else:
        symbols = load_us_stock_universe()
    if not symbols:
        raise SystemExit("No valid symbols to scan.")
    print(f"Loaded {len(symbols)} symbols.", flush=True)

    results, stats = screen_symbols(
        symbols=symbols,
        days=args.days,
        min_range=args.min_range,
        min_price=args.min_price,
        min_volume=args.min_volume,
        batch_size=args.batch_size,
        download_timeout=args.download_timeout,
    )

    print()
    print_table(results, args.top)
    print()
    print(
        "Summary: "
        f"scanned={stats.scanned} "
        f"matched={stats.matched} "
        f"filtered_out={stats.filtered_out} "
        f"skipped_download={stats.skipped_download} "
        f"skipped_data={stats.skipped_data}"
    )


if __name__ == "__main__":
    main()
