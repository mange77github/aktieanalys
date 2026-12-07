from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import pandas as pd
import requests
import yfinance as yf

# --- Filer & mappar ---
CANDIDATE_TICKERS_FILE = Path("tickers.txt")
SWING_RULES_FILE = Path("regler/swing.md")
LONG_RULES_FILE = Path("regler/langtid.md")
CACHE_DIR = Path("cache_borsapi")
BUDGET_FILE = Path("borsapi_budget.json")
CSV_OUT = Path("dagens_analys.csv")
HTML_OUT = Path("index.html")

# --- Hårda API-spärrar för BörsAPI ---
MAX_BORSAPI_CALLS_PER_RUN = 5
MONTHLY_BORSAPI_LIMIT = 100
CACHE_TTL_DAYS = 45
MAX_CANDIDATES_TO_ENRICH = 8
DRY_RUN_WITHOUT_KEY = True

# --- Swing-villkor (gratis via yfinance) ---
MIN_AVG_TURNOVER_SEK = 10_000_000  # Minst 10 MSEK genomsnittlig daglig omsättning
MIN_PRICE = 10.0

# --- Långsiktiga kvalitetsvillkor (från regler/langtid.md) ---
MIN_MARKET_CAP_MSEK = 1000.0        # > 1 000 MSEK (1 miljard SEK)
MIN_ROE_5Y_PCT = 12.0               # Målområde 12-15%+ (5-årssnitt)
MIN_EPS_CAGR_PCT = 8.0              # > 8 % per år
MAX_NET_DEBT_TO_EBITDA = 2.5        # < 2,5


def load_rules_summary() -> dict[str, str]:
    """Läser in regelböckerna om de finns så de kan användas/visas vid behov."""
    swing_text = (
        SWING_RULES_FILE.read_text(encoding="utf-8")
        if SWING_RULES_FILE.exists()
        else ""
    )
    long_text = (
        LONG_RULES_FILE.read_text(encoding="utf-8")
        if LONG_RULES_FILE.exists()
        else ""
    )
    return {"swing": swing_text, "langtid": long_text}


def load_candidate_tickers(path: Path) -> list[str]:
    if not path.exists():
        return ["VOLV-B.ST", "SKF-B.ST", "INVE-B.ST", "ATCO-A.ST", "NDA-SE.ST"]
    tickers = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            tickers.append(s)
    return list(dict.fromkeys(tickers))


def load_budget() -> dict:
    month_key = datetime.now(timezone.utc).strftime("%Y-%m")
    if BUDGET_FILE.exists():
        data = json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
        if data.get("month") == month_key:
            return data
    return {"month": month_key, "calls_used": 0}


def save_budget(budget: dict) -> None:
    BUDGET_FILE.write_text(json.dumps(budget, indent=2), encoding="utf-8")


def compute_rsi(close: pd.Series, period: int = 14) -> float | None:
    if len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, pd.NA)
    val = (100 - (100 / (1 + rs))).iloc[-1]
    return round(float(val), 1) if pd.notna(val) else None


def scan_market_technicals(tickers: list[str]) -> list[dict]:
    """Steg 1 (0 BörsAPI-anrop): Teknisk skanning & likviditetsfilter via yfinance."""
    candidates = []
    for ticker in tickers:
        try:
            hist = yf.Ticker(ticker).history(period="1y", interval="1d")
            if hist.empty or len(hist) < 200:
                continue

            close = hist["Close"]
            volume = hist["Volume"]
            last_close = float(close.iloc[-1])
            if last_close < MIN_PRICE:
                continue

            sma_50 = float(close.rolling(50).mean().iloc[-1])
            sma_200 = float(close.rolling(200).mean().iloc[-1])
            rsi_14 = compute_rsi(close, 14)

            avg_turnover_sek = float((close * volume).tail(20).mean())
            if avg_turnover_sek < MIN_AVG_TURNOVER_SEK:
                continue

            uptrend = bool(last_close > sma_200 and sma_50 > sma_200)
            swing_score = 0
            if uptrend:
                swing_score += 2
            if rsi_14 is not None and 40 <= rsi_14 <= 70:
                swing_score += 1
            if abs(last_close - sma_50) / sma_50 <= 0.05:
                swing_score += 1

            candidates.append({
                "ticker": ticker,
                "kurs": round(last_close, 2),
                "sma50": round(sma_50, 2),
                "sma200": round(sma_200, 2),
                "rsi14": rsi_14,
                "omsattning_20d_msek": round(avg_turnover_sek / 1_000_000, 1),
                "uptrend": uptrend,
                "swing_score": swing_score,
            })
        except Exception as exc:
            print(f"[yfinance-fel] {ticker}: {exc}")

    candidates.sort(
        key=lambda x: (x["swing_score"], x["omsattning_20d_msek"]),
        reverse=True,
    )
    return candidates


def is_cache_fresh(cache_path: Path) -> bool:
    if not cache_path.exists():
        return False
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_at = payload.get("cached_at")
        if not cached_at:
            return False
        dt = datetime.fromisoformat(cached_at)
        return (datetime.now(timezone.utc) - dt) < timedelta(days=CACHE_TTL_DAYS)
    except Exception:
        return False


def fetch_borsapi_cached(
    ticker: str,
    api_key: str | None,
    budget: dict,
    calls_this_run: list[int],
) -> dict:
    """Steg 2: Hämtar fundamentaldata med lokal cache och hårda anropsgränser."""
    CACHE_DIR.mkdir(exist_ok=True)
    safe_name = ticker.replace("/", "_").replace(" ", "_")
    cache_path = CACHE_DIR / f"{safe_name}.json"

    if is_cache_fresh(cache_path):
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if not api_key:
        if DRY_RUN_WITHOUT_KEY:
            mock = {
                "ticker": ticker,
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "market_cap_msek": 25000.0,
                "roe_5y_pct": 15.5,
                "eps_cagr_pct": 10.2,
                "net_debt_to_ebitda": 1.1,
                "source": "mock",
            }
            cache_path.write_text(json.dumps(mock, indent=2), encoding="utf-8")
            return mock
        return {
            "ticker": ticker,
            "market_cap_msek": None,
            "roe_5y_pct": None,
            "eps_cagr_pct": None,
            "net_debt_to_ebitda": None,
            "source": "no_key",
        }

    if budget["calls_used"] >= MONTHLY_BORSAPI_LIMIT:
        print("[Stopp] Månadsgränsen på 100 BörsAPI-anrop är nådd.")
        return {
            "ticker": ticker,
            "market_cap_msek": None,
            "roe_5y_pct": None,
            "eps_cagr_pct": None,
            "net_debt_to_ebitda": None,
            "source": "budget_cap",
        }

    if calls_this_run[0] >= MAX_BORSAPI_CALLS_PER_RUN:
        print(f"[Stopp] Max {MAX_BORSAPI_CALLS_PER_RUN} BörsAPI-anrop per körning nått.")
        return {
            "ticker": ticker,
            "market_cap_msek": None,
            "roe_5y_pct": None,
            "eps_cagr_pct": None,
            "net_debt_to_ebitda": None,
            "source": "run_cap",
        }

    try:
        clean_ticker = ticker.replace(".ST", "")
        resp = requests.get(
            f"https://borsapi.se/api/v1/companies/{clean_ticker}/reports",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()

        budget["calls_used"] += 1
        calls_this_run[0] += 1
        save_budget(budget)

        _ = resp.json()
        # Fyll i exakt fältmappning från BörsAPI-svaret här när fältnamnen verifierats
        parsed = {
            "ticker": ticker,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "market_cap_msek": None,
            "roe_5y_pct": None,
            "eps_cagr_pct": None,
            "net_debt_to_ebitda": None,
            "source": "borsapi",
        }
        cache_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        return parsed
    except Exception as exc:
        print(f"[BörsAPI-fel] {ticker}: {exc}")
        return {
            "ticker": ticker,
            "market_cap_msek": None,
            "roe_5y_pct": None,
            "eps_cagr_pct": None,
            "net_debt_to_ebitda": None,
            "source": "error",
        }


def evaluate_long_term(row: dict) -> tuple[bool, str]:
    mcap = row.get("market_cap_msek")
    roe = row.get("roe_5y_pct")
    eps_cagr = row.get("eps_cagr_pct")
    nd_ebitda = row.get("net_debt_to_ebitda")

    if None in (mcap, roe, eps_cagr, nd_ebitda):
        return False, "Saknar fundamentaldata"

    ok = (
        mcap > MIN_MARKET_CAP_MSEK
        and roe >= MIN_ROE_5Y_PCT
        and eps_cagr > MIN_EPS_CAGR_PCT
        and nd_ebitda < MAX_NET_DEBT_TO_EBITDA
    )
    if ok:
        return True, "LÅNGSIKTIG KVALITET"

    near_miss = (
        mcap > MIN_MARKET_CAP_MSEK
        and roe >= MIN_ROE_5Y_PCT * 0.85
        and eps_cagr > MIN_EPS_CAGR_PCT * 0.85
        and nd_ebitda <= MAX_NET_DEBT_TO_EBITDA * 1.15
    )
    if near_miss:
        return False, "BEVAKNING LÅNGSIKT"
    return False, "Ej långsiktig"


def classify_row(row: dict) -> tuple[str, str]:
    swing_ok = bool(row.get("uptrend")) and (
        row.get("rsi14") is not None and 40 <= row["rsi14"] <= 70
    )
    long_ok, long_label = evaluate_long_term(row)

    swing_label = "SWING-KANDIDAT" if swing_ok else "Ej swing"

    if swing_ok and long_ok:
        return "SWING + LÅNGSIKTIG KVALITET", f"{swing_label} | {long_label}"
    if swing_ok:
        return "SWING (medellång)", f"{swing_label} | {long_label}"
    if long_ok:
        return "LÅNGSIKTIG KVALITET", f"{swing_label} | {long_label}"
    return long_label if long_label == "BEVAKNING LÅNGSIKT" else "AVVAKTA", f"{swing_label} | {long_label}"


def write_outputs(rows: list[dict], budget: dict) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False)

    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    table_rows = ""
    for r in rows:
        table_rows += (
            f"<tr>"
            f"<td><strong>{r['ticker']}</strong></td>"
            f"<td>{r['kategori']}</td>"
            f"<td>{r['detalj']}</td>"
            f"<td>{r['kurs']}</td>"
            f"<td>{r['sma50']}</td>"
            f"<td>{r['sma200']}</td>"
            f"<td>{r['rsi14']}</td>"
            f"<td>{r['omsattning_20d_msek']}</td>"
            f"<td>{r['source']}</td>"
            f"</tr>\n"
        )

    html = f"""<!doctype html>
<html lang="sv">
<head>
  <meta charset="utf-8">
  <title>Börsscreening – Swing & Långsiktigt</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
    th, td {{ padding: 0.6rem 0.8rem; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ background: #1e293b; }}
    .meta {{ color: #94a3b8; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <h1>Daglig Börsscreening</h1>
  <p class="meta">Senast uppdaterad: {updated_at} | BörsAPI-anrop ({budget['month']}): {budget['calls_used']}/{MONTHLY_BORSAPI_LIMIT}</p>
  <table>
    <thead>
      <tr>
        <th>Ticker</th><th>Spår</th><th>Detalj</th><th>Kurs</th><th>SMA50</th><th>SMA200</th><th>RSI(14)</th><th>Oms. 20d (MSEK)</th><th>Data</th>
      </tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>
</body>
</html>
"""
    HTML_OUT.write_text(html, encoding="utf-8")


def main() -> None:
    rules = load_rules_summary()
    print(f"Regler laddade – Swing: {len(rules['swing'])} tecken | Långsiktigt: {len(rules['langtid'])} tecken")

    tickers = load_candidate_tickers(CANDIDATE_TICKERS_FILE)
    print(f"Skannar {len(tickers)} kandidater med yfinance (0 BörsAPI-anrop)...")

    tech_candidates = scan_market_technicals(tickers)
    top_for_api = tech_candidates[:MAX_CANDIDATES_TO_ENRICH]

    api_key = os.getenv("BORSAPI_API_KEY")
    budget = load_budget()
    calls_this_run = [0]

    combined = []
    for item in top_for_api:
        fund = fetch_borsapi_cached(
            ticker=item["ticker"],
            api_key=api_key,
            budget=budget,
            calls_this_run=calls_this_run,
        )
        row = {**item, **fund}
        row["kategori"], row["detalj"] = classify_row(row)
        combined.append(row)

    write_outputs(combined, budget)
    print(
        f"Klart! BörsAPI-anrop denna körning: {calls_this_run[0]} | "
        f"Månad ({budget['month']}): {budget['calls_used']}/{MONTHLY_BORSAPI_LIMIT}"
    )


if __name__ == "__main__":
    main()
