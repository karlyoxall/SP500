"""Stock analysis script with Genetic Programming models."""

import argparse
import logging
import re
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from holidays import financial_holidays
from tqdm import tqdm

from gp import GPTiny

logger = logging.getLogger(__name__)

# --- Configuration & Paths ---
DATA_DIR = Path("./data")
DAILIES_DIR = Path("./dailies")
START_DATE_DEFAULT = "2024-11-01"
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stock analysis script with Genetic Programming models."
    )
    parser.add_argument(
        "top_n",
        type=int,
        nargs="?",
        default=50,
        help="The number of top/bottom stocks to filter (default: %(default)s)",
    )
    return parser.parse_args()


def get_date_pairs(start: str, end: str) -> list[tuple[datetime, datetime]]:
    us_holidays = financial_holidays("NYSE")
    days = [d for d in pd.bdate_range(start=start, end=end) if d not in us_holidays]
    return [(a.to_pydatetime(), b.to_pydatetime()) for a, b in pairwise(days)]


def get_snp500_list() -> pd.DataFrame:
    filepath = DATA_DIR / "sp500_companies.csv"
    if filepath.is_file():
        return pd.read_csv(filepath)

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36"
    }
    response = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    table = BeautifulSoup(response.text, "html.parser").find("table")
    if table is None:
        msg = "No table found on the S&P 500 Wikipedia page"
        raise RuntimeError(msg)

    names = [
        "Symbol",
        "Security",
        "Sector",
        "Sub-Industry",
        "Headquarters",
        "Date-Added",
        "CIK",
        "Founded",
    ]
    companies = []
    for row in table.find_all("tr"):
        cols = [td.get_text().strip().replace("\n", "") for td in row.find_all("td")]
        if cols:
            companies.append(dict(zip(names, cols, strict=False)))

    snp500 = pd.DataFrame(companies)
    snp500["Symbol"] = snp500["Symbol"].str.replace(".", "-", regex=False)
    snp500.to_csv(filepath, index=False)
    return snp500


def munge_data(
    sym: str, spy_data: pd.DataFrame | None, start: str, end: str
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    try:
        if spy_data is None:
            spy_raw = yf.Ticker("^GSPC").history(start=start, end=end)
            spy_data = spy_raw[PRICE_COLS].pct_change(fill_method=None) + 1

        stock_raw = yf.Ticker(sym).history(start=start, end=end)
        x = stock_raw[PRICE_COLS].pct_change(fill_method=None) + 1
        with np.errstate(divide="ignore"):
            x = pd.DataFrame(np.log(x / spy_data))
        x.insert(0, "Days", (x.index - x.index[0]).days)

        for col in PRICE_COLS:
            x[f"{col}_Div"] = x[col].diff() / x["Days"].diff()
            x[f"{col}_Div2"] = x[f"{col}_Div"].diff() / x["Days"].diff()
            for window in [7, 14, 21, 28]:
                rolling = x[col].rolling(pd.Timedelta(days=window))
                x[f"{col}_{window}_MN"] = rolling.mean()
                x[f"{col}_{window}_SD"] = rolling.std()

        x = x.drop(columns=["Days"])
        x.insert(0, "Sym", sym)
        x["Target"] = x["Close"].shift(-1).fillna(-999)
        x = x.replace([np.inf, -np.inf], np.nan)
        return x.dropna(), spy_data
    except Exception:
        # One bad ticker shouldn't stop the run, but say why it was skipped
        logger.warning("Skipping %s", sym, exc_info=True)
        return None, spy_data


def save_results(sym_list, day_slice: pd.DataFrame, methods, path: Path) -> None:
    results = {}
    for sym in sym_list:
        s_data = day_slice[day_slice["Sym"] == sym]
        scores = [method(s_data) for method in methods]
        results[sym] = [
            np.std(scores),
            np.min(scores),
            np.mean(scores),
            np.max(scores),
        ]
    df = pd.DataFrame.from_dict(
        results, orient="index", columns=["Std", "Mi", "Mn", "Ma"]
    )
    df.index.name = "Sym"
    df.to_csv(path)


# noinspection SpellCheckingInspection
def main() -> None:
    args = parse_args()
    top_n = args.top_n
    print(f"Running analysis with top_n = {top_n}")

    DATA_DIR.mkdir(exist_ok=True)
    DAILIES_DIR.mkdir(exist_ok=True)

    # Determine last processed date (the trailing _ stops 5 matching 50)
    existing_files = sorted(DAILIES_DIR.glob(f"top_close_{top_n}_*.csv"))
    start_point = START_DATE_DEFAULT
    if existing_files:
        match = re.search(r"\d{4}-\d{2}-\d{2}", existing_files[-1].name)
        if match:
            start_point = match.group(0)

    today = datetime.now(tz=ZoneInfo("America/New_York"))
    date_pairs = get_date_pairs(start=start_point, end=today.strftime("%Y-%m-%d"))
    if not date_pairs:
        print("Data is up to date.")
        return

    snp500 = get_snp500_list()
    # Global data pull
    global_start = (date_pairs[0][0] - timedelta(weeks=6)).strftime("%Y-%m-%d")
    global_end = date_pairs[-1][1].strftime("%Y-%m-%d")

    spy = None
    all_data = []
    for sym in tqdm(snp500["Symbol"].to_numpy(), desc="Downloading Tickers"):
        processed, spy = munge_data(sym, spy, global_start, global_end)
        if processed is not None:
            all_data.append(processed)

    full_df = pd.concat(all_data, axis=0)

    gp_model = GPTiny()

    # Dynamic method collection (GPI, GPII, ..., GPX)
    numerals = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    gp_methods = [getattr(gp_model, f"GP{n}") for n in numerals]

    for start, end in tqdm(date_pairs, desc="Processing Windows"):
        s_str, e_str = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        out_top = DAILIES_DIR / f"top_close_{top_n}_{s_str}_{e_str}.csv"
        out_bot = DAILIES_DIR / f"bottom_close_{top_n}_{s_str}_{e_str}.csv"

        if out_top.is_file():
            continue

        day_slice = full_df[(full_df.index >= s_str) & (full_df.index < e_str)].copy()
        if day_slice.empty:
            continue

        w_sets, l_sets = [], []
        for method in gp_methods:
            t = day_slice[["Sym"]].copy()
            t["Target"] = method(day_slice)
            pivot = (
                t.reset_index()
                .pivot(index="Date", columns="Sym", values="Target")
                .iloc[0]
            )

            w_sets.append(set(pivot.nlargest(top_n).index))
            l_sets.append(set(pivot.nsmallest(top_n).index))

        save_results(set.intersection(*w_sets), day_slice, gp_methods, out_top)
        save_results(set.intersection(*l_sets), day_slice, gp_methods, out_bot)

    # Final Summary Output
    last_s, last_e = date_pairs[-1]
    ls_str, le_str = last_s.strftime("%Y-%m-%d"), last_e.strftime("%Y-%m-%d")
    print(f"\n--- Final Results ({ls_str} to {le_str}) ---")
    for label, prefix in [("Top", "top"), ("Bottom", "bottom")]:
        p = DAILIES_DIR / f"{prefix}_close_{top_n}_{ls_str}_{le_str}.csv"
        if not p.exists():
            print(f"{label}: No consensus recommendations.")
            continue
        res = pd.read_csv(p)
        if res.empty:
            print(f"{label}: No Recommendations")
        else:
            symbols = ",".join(res["Sym"].astype(str))
            print(f"{label}: https://uk.finance.yahoo.com/quote/{symbols}/")

    print("-" * 48)
    print("\n")


if __name__ == "__main__":
    main()
