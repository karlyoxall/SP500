import argparse
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from holidays import financial_holidays
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = Path("./data")
DAILIES_DIR = Path("./dailies")
START_DATE_DEFAULT = "2024-11-01"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest GP model performance with local caching."
    )
    parser.add_argument("top_n", type=int, nargs="?", default=50)
    return parser.parse_args()


def get_date_pairs(start: date, end: date) -> list[tuple[datetime, datetime]]:
    us_holidays = financial_holidays("NYSE")
    days = [d for d in pd.bdate_range(start=start, end=end) if d not in us_holidays]
    return [(a.to_pydatetime(), b.to_pydatetime()) for a, b in pairwise(days)]


def get_bulk_data(tickers: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    """Downloads all ticker data in one go to minimize API calls."""
    print(f"Downloading historical data for {len(tickers)} tickers...")
    # Download as a multi-index dataframe (Columns: Ticker -> Price Type)
    data = yf.download(
        tickers,
        start=start,
        end=end + timedelta(days=1),  # yfinance excludes the end date
        group_by="ticker",
        progress=True,
    )
    if data is None or data.empty:
        msg = "Price download returned no data"
        raise RuntimeError(msg)
    return data


def calc_mean_return(
    cache: pd.DataFrame, symbols: list[str], start: datetime, end: datetime
) -> float | None:
    """Mean close-to-close growth from start to end, or None if there is no data."""
    rets = []
    for sym in symbols:
        try:
            # Accessing multi-index dataframe: cache[Ticker][PriceType]
            close = cache[sym]["Close"]
            first, last = close.loc[start], close.loc[end]
        except KeyError:
            continue
        if pd.notna(first) and pd.notna(last):
            rets.append(last / first)
    return float(np.mean(rets)) if rets else None


def grab_performance_data(
    date_pairs: list[tuple[datetime, datetime]], top_n: int
) -> pd.DataFrame:
    # 1. Identify all unique tickers needed for this backtest
    all_needed_syms = {"^GSPC"}
    windows_to_process = []

    for start, end in date_pairs:
        s_str, e_str = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        top_file = DAILIES_DIR / f"top_close_{top_n}_{s_str}_{e_str}.csv"
        bot_file = DAILIES_DIR / f"bottom_close_{top_n}_{s_str}_{e_str}.csv"

        if top_file.exists() and bot_file.exists():
            t_syms = pd.read_csv(top_file)["Sym"].tolist()
            b_syms = pd.read_csv(bot_file)["Sym"].tolist()
            all_needed_syms.update(t_syms)
            all_needed_syms.update(b_syms)
            windows_to_process.append((start, end, t_syms, b_syms))

    if not windows_to_process:
        return pd.DataFrame()

    # 2. Bulk Download
    global_start = windows_to_process[0][0]
    global_end = windows_to_process[-1][1]
    cache = get_bulk_data(list(all_needed_syms), global_start, global_end)

    # 3. Process Windows using Cache
    rows = [
        {
            "duration": global_start,
            "allspy": 1.0,
            "alltoppercentages": 1.0,
            "allbottompercentages": 1.0,
            "alltopnumbers": 0,
            "allbottomnumbers": 0,
        }
    ]

    for start, end, t_syms, b_syms in tqdm(
        windows_to_process, desc="Calculating Returns"
    ):
        spy_ret = calc_mean_return(cache, ["^GSPC"], start, end)
        if spy_ret is None:
            # Stop here so this window is retried next run, not saved as flat
            print(f"No index data for {start:%Y-%m-%d} to {end:%Y-%m-%d}, stopping.")
            break
        top_ret = calc_mean_return(cache, t_syms, start, end)
        bot_ret = calc_mean_return(cache, b_syms, start, end)

        rows.append(
            {
                "duration": end,
                "allspy": spy_ret,
                # No picks (or no prices for them) counts as holding cash
                "alltoppercentages": 1.0 if top_ret is None else top_ret,
                "allbottompercentages": 1.0 if bot_ret is None else bot_ret,
                "alltopnumbers": len(t_syms),
                "allbottomnumbers": len(b_syms),
            }
        )

    return pd.DataFrame(rows) if len(rows) > 1 else pd.DataFrame()


def get_metrics(returns_series: pd.Series) -> tuple[float, float]:
    # 1. Sharpe Ratio (annualised from daily data, zero risk-free rate)
    # The first row is the 1.0 starting point, not a real return
    daily_returns = returns_series.iloc[1:] - 1
    sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std()

    # 2. Max Drawdown
    cum_ret = returns_series.cumprod()
    running_max = cum_ret.cummax()
    max_dd = ((cum_ret - running_max) / running_max).min()

    return sharpe, max_dd


def plot_results(df: pd.DataFrame, top_n: int) -> None:
    df["duration"] = pd.to_datetime(df["duration"])

    top_sharpe, top_dd = get_metrics(df["alltoppercentages"])
    bottom_sharpe, bottom_dd = get_metrics(df["allbottompercentages"])
    spy_sharpe, spy_dd = get_metrics(df["allspy"])

    # Reset to default then apply dark to ensure a clean state
    plt.rcdefaults()
    plt.style.use("dark_background")

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        sharex=True,
        figsize=(15, 10),
        gridspec_kw={"height_ratios": [3, 1]},
        facecolor="black",
    )

    # 1. Cumulative Performance
    ax1.plot(
        df["duration"],
        df["allbottompercentages"].cumprod(),
        label="Bottom Portfolio",
        color="#FF3131",
        alpha=0.8,
    )
    ax1.plot(
        df["duration"],
        df["alltoppercentages"].cumprod(),
        label="Top Portfolio",
        color="#39FF14",
        linewidth=2,
    )
    ax1.plot(
        df["duration"],
        df["allspy"].cumprod(),
        label="S&P 500 Index",
        color="#FFFFFF",
        alpha=0.7,
    )

    stats_text = (
        f"Top Portfolio | Sharpe: {top_sharpe:.2f}, MaxDD: {top_dd:.1%}\n"
        f"Bottom Portfolio | Sharpe: {bottom_sharpe:.2f}, MaxDD: {bottom_dd:.1%}\n"
        f"S&P 500 Index | Sharpe: {spy_sharpe:.2f}, MaxDD: {spy_dd:.1%}"
    )
    # Placing the box in the upper left, below the legend
    ax1.text(
        0.125,
        0.8,
        stats_text,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="center",
        bbox={
            "boxstyle": "round",
            "facecolor": "#222222",
            "edgecolor": "white",
            "alpha": 0.8,
        },
    )

    ax1.set_title(
        f"Cumulative Performance (top_n={top_n})", fontsize=16, pad=20, color="white"
    )
    ax1.set_ylabel("Growth of $1", color="white")

    # Legend with visible border
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="#222222",
        edgecolor="white",
        labelcolor="white",
    )
    ax1.grid(True, which="major", linestyle=":", alpha=0.3, color="grey")

    # 2. Consensus Ticker Count
    ax2.bar(df["duration"], df["alltopnumbers"], color="#00D4FF", width=0.8, alpha=0.8)
    ax2.set_ylabel("No. of Tickers", color="white")
    ax2.set_xlabel("Date", color="white")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.2, color="grey")

    # Force tick colors to white
    ax1.tick_params(colors="white", which="both")
    ax2.tick_params(colors="white", which="both")

    # --- Fix X-Axis Ticks ---
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)
    formatter.offset_formats[3] = "%Y"  # Ensure year is visible in concise format

    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(formatter)

    # Rotate dates so they aren't cut off
    fig.autofmt_xdate()

    # Adjust layout to prevent clipping
    fig.tight_layout()
    fig.savefig(f"{top_n}.png")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    summary_file = DAILIES_DIR / f"latest_{args.top_n}.csv"

    latest_df = None
    start_date = START_DATE_DEFAULT
    if summary_file.is_file():
        latest_df = pd.read_csv(summary_file, parse_dates=["duration"])
        start_date = latest_df["duration"].iloc[-1]

    yesterday = datetime.now(tz=ZoneInfo("America/New_York")).date() - timedelta(days=1)
    date_pairs = get_date_pairs(pd.Timestamp(start_date).date(), yesterday)
    new_data = grab_performance_data(date_pairs, args.top_n)

    if new_data.empty:
        if latest_df is None:
            print("No results to plot. Run dataanalysis.py with the same top_n first.")
        else:
            plot_results(latest_df, args.top_n)
        return

    if latest_df is None:
        final_df = new_data
    else:
        final_df = (
            pd.concat([latest_df, new_data])
            .drop_duplicates(subset=["duration"])
            .reset_index(drop=True)
        )

    final_df.to_csv(summary_file, index=False)
    plot_results(final_df, args.top_n)


if __name__ == "__main__":
    main()
