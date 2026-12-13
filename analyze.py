import argparse
import os
import time
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import pandas as pd
import requests
import yfinance as yf

try:
    from google import genai
except ImportError:
    genai = None


# --- Filer & mappar ---
CANDIDATE_TICKERS_FILE = Path("tickers.txt")
SWING_RULES_FILE = Path("regler/swing.md")
LONG_RULES_FILE = Path("regler/langtid.md")
CACHE_DIR = Path("cache_borsapi")
BUDGET_FILE = Path("borsapi_budget.json")
CSV_OUT = Path("dagens_analys.csv")
HTML_OUT = Path("index.html")

# --- Hårda API-spärrar för BörsAPI ---
MAX_BORSAPI_CALLS_PER_RUN = 15
MONTHLY_BORSAPI_LIMIT = 100
CACHE_TTL_DAYS = 45
DRY_RUN_WITHOUT_KEY = False
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"
BLOCK_BORSAPI_CALLS = True  # Hård spärr: 0 anrop till BörsAPI
MAX_CANDIDATES_TO_ENRICH = 3  # Tar max 3 kandidater vidare när du väl öppnar



# --- Swing-villkor (gratis via yfinance) ---
MIN_AVG_TURNOVER_SEK = 10_000_000  # Minst 10 MSEK genomsnittlig daglig omsättning
MIN_PRICE = 10.0
# --- Rapportspärr (enligt regler/swing.md, 0 API-krediter) ---
EARNINGS_BLOCK_DAYS = 7  # Blockera nya swing-köp om rapport <= 7 dagar bort
EARNINGS_WARN_DAYS = 14  # Flagga i tabell/kort om rapport <= 14 dagar bort


# --- Långsiktiga kvalitetsvillkor (från regler/langtid.md) ---
MIN_MARKET_CAP_MSEK = 1000.0        # > 1 000 MSEK (1 miljard SEK)
MIN_ROE_5Y_PCT = 12.0               # Målområde 12-15%+ (5-årssnitt)
MIN_EPS_CAGR_PCT = 8.0              # > 8 % per år
MAX_NET_DEBT_TO_EBITDA = 2.5        # < 2,5

FINANCIAL_TICKERS = {
    "SEB-A.ST",
    "SHB-A.ST",
    "SWED-A.ST",
    "NDA-SE.ST",
    "INVE-B.ST",
    "INDU-C.ST",
    "EQT.ST",
}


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


def generate_ai_comment(
    row: dict, rules: dict[str, str], client
) -> str:
    """Kör Gemini-analys på svenska utifrån dina regelböcker och samlad data."""
    if client is None:
        return "AI-analys ej aktiv (saknar GEMINI_API_KEY eller google-genai)."

    prompt = f"""
Agera erfaren svensk aktieanalytiker för swingtrading (2 veckor till 3 månader).
Följ strikt användarens egna regelböcker nedan när du gör din bedömning:

--- ANVÄNDARENS SWING-REGLER ---
{rules.get('swing', 'Inga swing-regler angivna.')}

--- ANVÄNDARENS LÅNGSIKTIGA REGLER ---
{rules.get('langtid', 'Inga långsiktsregler angivna.')}

Analysera {row['ticker']} kortfattat, konkret och sakligt på svenska (max 4 meningar) utifrån följande fakta:
- Senaste kurs: {row['kurs']} SEK (RSI 14: {row['rsi14']}, ATR 14: {row.get('atr_pct', '–')}%)
- Trend: SMA50 = {row['sma50']} SEK | SMA200 = {row['sma200']} SEK (Uptrend: {row['uptrend']})
- Tekniska signaler: {row.get('signals', '–')} (Swing-poäng: {row.get('swing_score', '–')}/10)
- Riskhantering: Stop-Loss = {row.get('stop_loss', '–')} SEK | Target = {row.get('target', '–')} SEK
- Rapportstatus: {row.get('report_status', 'Okänd')}
- Fundamenta (BörsAPI): Börsvärde = {row.get('market_cap_msek', '–')} MSEK | ROE 5Y = {row.get('roe_5y_pct', '–')}% | EPS CAGR = {row.get('eps_cagr_pct', '–')}% | Nettoskuld/EBITDA = {row.get('net_debt_to_ebitda', '–')}x | OCF = {row.get('ocf_msek', '–')} MSEK | FCF Yield = {row.get('fcf_yield_pct', '–')}%
- Regelklassificering i skriptet: {row.get('kategori')} ({row.get('detalj')})

Lyft fram både styrkan i caset och den största risken (t.ex. sektorspecifika nyckeltal för banker eller närhet till överköpt RSI).
Avsluta med en tydlig bedömning i fetstil: **Köp-case**, **Bevaka** eller **Avvakta**.
"""

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        return f"Kunde inte hämta AI-analys: {e}"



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


def compute_atr(df: pd.DataFrame, period: int = 14) -> float | None:
    if len(df) < period + 1:
        return None
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    val = tr.rolling(period).mean().iloc[-1]
    return round(float(val), 2) if pd.notna(val) else None


REPORT_EVENT_TYPES = {"INTERIM", "ANNUAL", "YEAR_END", "REPORT", "Q1", "Q2", "Q3", "Q4"}

def get_earnings_status(ticker: str) -> tuple[int | None, str | None, str]:
    """
    Hämtar nästa rapportdatum via BörsAPI (/calendar, 0 krediter)
    med yfinance som fallback om framtida datum saknas i BörsAPI.
    """
    clean_ticker = ticker.replace(".ST", "")
    api_key = os.getenv("BORSAPI_KEY", "").strip()
    base_url = os.getenv("BORSAPI_BASE_URL", "https://borsapi.se").rstrip("/")
    today = datetime.now(timezone.utc).date()
    next_date = None
    source_used = None

    # 1. BörsAPI quota-free calendar-endpoint
    if api_key:
        try:
            resp = requests.get(
                f"{base_url}/{clean_ticker}/calendar",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10,
            )
            if resp.status_code == 200:
                payload = resp.json()
                items = payload.get("data", []) if isinstance(payload, dict) else []
                future_dates = []
                for ev in items:
                    ev_type = str(ev.get("event_type", "")).upper()
                    status = str((ev.get("extra_data") or {}).get("status", "")).lower()
                    raw_d = ev.get("event_date")

                    if raw_d and ev_type in REPORT_EVENT_TYPES and status != "completed":
                        d = pd.to_datetime(str(raw_d)[:10]).date()
                        if d >= today:
                            future_dates.append(d)
                if future_dates:
                    next_date = min(future_dates)
                    source_used = "BörsAPI"
        except Exception:
            pass

    # 2. Reserv: yfinance (om BörsAPI ännu inte publicerat Q4/bokslutsdatum för 2027)
    if next_date is None:
        try:
            cal = yf.Ticker(ticker).calendar
            if isinstance(cal, dict) and "Earnings Date" in cal:
                edates = cal["Earnings Date"]
                if edates:
                    d = pd.to_datetime(edates[0]).date()
                    if d >= today:
                        next_date = d
                        source_used = "yfinance"
        except Exception:
            pass

    if next_date is None:
        return None, None, "OK (inget datum)"

    days_left = (next_date - today).days
    date_str = next_date.strftime("%Y-%m-%d")

    if 0 <= days_left <= EARNINGS_BLOCK_DAYS:
        return days_left, date_str, f"SPÄRRAD (Rapport om {days_left}d, {source_used})"
    if EARNINGS_BLOCK_DAYS < days_left <= EARNINGS_WARN_DAYS:
        return days_left, date_str, f"VARNING (Rapport om {days_left}d, {source_used})"
    return days_left, date_str, f"OK ({date_str}, {source_used})"

def scan_market_technicals(tickers: list[str], as_of_date: str | None = None):
    """Steg 1 (0 BörsAPI-anrop): Batch-skanning enligt regler/swing.md."""
    candidates = []
    
    # Använd 2 års historik vid backtest så att SMA200 alltid har nog med dagar före as_of_date
    dl_period = "2y" if as_of_date else "1y"
    
    raw_batch = yf.download(
        tickers,
        period=dl_period,
        interval="1d",
        group_by="ticker",
        progress=False,
        threads=False,
    )
    for ticker in tickers:
        try:
            if isinstance(raw_batch.columns, pd.MultiIndex):
                hist = raw_batch[ticker].dropna(subset=["Close"])
            else:
                hist = raw_batch.dropna(subset=["Close"])

            
            # Klipp datan vid testdatumet om as_of_date är angivet
            if as_of_date:
                hist = hist.loc[:as_of_date]

            if hist.empty or len(hist) < 220:
                continue

            close = hist["Close"]
            open_p = hist["Open"]
            volume = hist["Volume"]
            last_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            last_open = float(open_p.iloc[-1])

            if last_close < MIN_PRICE:
                continue


            sma_50_series = close.rolling(50).mean()
            sma_200_series = close.rolling(200).mean()
            sma_50 = float(sma_50_series.iloc[-1])
            sma_200 = float(sma_200_series.iloc[-1])
            sma_200_prev20 = float(sma_200_series.iloc[-20])

            rsi_14 = compute_rsi(close, 14)
            atr_14 = compute_atr(hist, 14)
            
            # --- ATR% kontroll (så aktien har tillräcklig rörelse för swing) ---
            atr_pct = (atr_14 / last_close) * 100 if atr_14 else 0.0
            if as_of_date:
                print(
                    f"[DEBUG {ticker} {as_of_date}] ATR14: {atr_14} | "
                    f"ATR procent: {atr_pct}"
                )
            if not (1.8 <= atr_pct <= 6.5):
                continue

            avg_vol_20 = float(volume.tail(20).mean())
            last_vol = float(volume.iloc[-1])
            rel_vol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0

            avg_turnover_sek = float((close * volume).tail(20).mean())
                        # --- DEBUG-UTSKRIFT VID BACKTEST ---
            if as_of_date:
                print(
                    f"[DEBUG {ticker} {as_of_date}] Turnover: {avg_turnover_sek:,.0f} SEK | "
                    f"Min krav: {MIN_AVG_TURNOVER_SEK:,.0f} SEK"
                )

            if avg_turnover_sek < MIN_AVG_TURNOVER_SEK:
                continue

            # --- REGEL 1: Etablerad upptrend & stigande trendstruktur ---
            rising_ma200 = sma_200 > sma_200_prev20
            uptrend = bool(
                last_close > sma_200 and sma_50 > sma_200 and rising_ma200
            )

            # --- REGEL 2: Oberoende köp- och tajmingsignaler (minst 2 krävs) ---
            signals = []
            dist_sma50_pct = ((last_close - sma_50) / sma_50) * 100
            prev_high = float(hist["High"].iloc[-2])

            # Signal A: Rekyl mot SMA50 (-2% till +4%) med grön vändningsdag
            if (
                -2.0 <= dist_sma50_pct <= 4.0
                and last_close > prev_close
                and last_close >= last_open
            ):
                signals.append("Rekylstuds vid SMA50")

            # Signal B: Utbrott över 20-dagars högsta med förhöjd volym (>1.25x)
            high_20d = float(hist["High"].iloc[-21:-1].max())
            if last_close > high_20d and rel_vol >= 1.25:
                signals.append(f"Volymutbrott ({rel_vol}x)")

            # Signal C: Sunt RSI-momentum (40-70 enligt swing.md)
            if rsi_14 is not None and 40 <= rsi_14 <= 70:
                signals.append(f"RSI i zon ({rsi_14})")

            # Signal D: Pris över stigande SMA50
            if last_close > sma_50 and sma_50 > float(sma_50_series.iloc[-5]):
                signals.append("Stigande SMA50")
            
            # --- Signal E: Studs från horisontellt 60-dagarsstöd ---
            support_60d = float(hist["Low"].iloc[-61:-5].min())  # Tidigare botten (exkl. senaste veckan)
            dist_support_pct = ((last_close - support_60d) / support_60d) * 100
            
            if (
                -1.0 <= dist_support_pct <= 3.5        # Nära tidigare botten (-1% till +3.5%)
                and last_close > prev_close            # Stiger idag
                and last_close > float(hist["High"].iloc[-2])  # Stänger över gårdagens högsta (stark vändning)
            ):
                signals.append(f"Stödstuds ({round(support_60d, 1)} kr)")


            # Poängsättning (0-10)
            swing_score = 0.0
            if uptrend:
                swing_score += 4.0
            if rsi_14 is not None:
                if 42 <= rsi_14 <= 58:
                    swing_score += 3.0  # Bästa ingångszon (ej överköpt)
                elif 40 <= rsi_14 <= 70:
                    swing_score += 1.5
            swing_score += min(3.0, len(signals) * 1.0)

            # HÅRT SWING-FILTER: Upptrend + RSI 40-70 + minst 2 bekräftelser
            # Ändra ditt hårda filter till att kräva en faktisk tajmingsignal (A eller B):
            has_timing_trigger = any(
                s.startswith(("Rekylstuds", "Volymutbrott")) for s in signals
            )
            
            is_swing_candidate = (
                uptrend
                and (rsi_14 is not None and 40 <= rsi_14 <= 70)
                and has_timing_trigger
                and len(signals) >= 2
            )
            # --- DEBUG-UTSKRIFT VID BACKTEST ---
            if as_of_date:
                print(
                    f"[DEBUG {ticker} {as_of_date}] Kurs: {last_close:.2f} | "
                    f"SMA50: {sma_50:.2f} | SMA200: {sma_200:.2f} | "
                    f"Uptrend: {uptrend} | RSI: {rsi_14} | ATR%: {atr_pct:.2f}% | "
                    f"Signaler: {signals}"
                )

            if not is_swing_candidate:
                continue

            # --- REGEL 3: Gratis rapportspärr via yfinance (endast vid live-körning) ---
            if as_of_date:
                days_to_report = None
                next_report_date = None
                report_status = "Backtest (ej kontrollerad)"
            else:
                days_to_report, next_report_date, report_status = get_earnings_status(ticker)

            report_warning = None
            if days_to_report is not None and 0 <= days_to_report <= 7:
                report_warning = (
                    f"RAPPORTSPÄRR: Rapport om {days_to_report} dagar!"
                )
                continue  # Hoppa över köp strax före rapport enligt regel 3


            # Teknisk Stop-Loss (strax under SMA50 eller 1.5x ATR, det som ger bäst skydd)
            atr_sl = (last_close - 1.5 * atr_14) if atr_14 else last_close * 0.95
            ma50_sl = sma_50 * 0.985
            sup_sl = support_60d * 0.985  # Strax under 60-dagarsstödet
            stop_loss = round(max(atr_sl, ma50_sl, sup_sl), 2)
            stop_loss = round(min(last_close * 0.98, max(atr_sl, ma50_sl, sup_sl)), 2)
            risk_per_share = max(0.5, last_close - stop_loss)
            target_price = round(last_close + (2.0 * risk_per_share), 2)

            # Förbered Plotly-graf
            tail_n = 180
            chart_data = {
                "dates": [
                    d.strftime("%Y-%m-%d") for d in hist.index[-tail_n:]
                ],
                "open": [
                    round(float(x), 2) for x in hist["Open"].iloc[-tail_n:]
                ],
                "high": [
                    round(float(x), 2) for x in hist["High"].iloc[-tail_n:]
                ],
                "low": [round(float(x), 2) for x in hist["Low"].iloc[-tail_n:]],
                "close": [round(float(x), 2) for x in close.iloc[-tail_n:]],
                "sma50": [
                    round(float(x), 2) if pd.notna(x) else None
                    for x in sma_50_series.iloc[-tail_n:]
                ],
                "sma200": [
                    round(float(x), 2) if pd.notna(x) else None
                    for x in sma_200_series.iloc[-tail_n:]
                ],
            }

            candidates.append({
                "ticker": ticker,
                "kurs": round(last_close, 2),
                "sma50": round(sma_50, 2),
                "sma200": round(sma_200, 2),
                "rsi14": rsi_14,
                "atr_pct": atr_pct,
                "stop_loss": stop_loss,
                "target": target_price,
                "signals": ", ".join(signals),
                "days_to_report": days_to_report,
                "omsattning_20d_msek": round(avg_turnover_sek / 1_000_000, 1),
                "uptrend": uptrend,
                "swing_score": round(swing_score, 1),
                "yf_market_cap_msek": None,
                "chart": chart_data,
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



def map_borsapi_reports(reports_payload: dict, current_price: float | None = None) -> dict:
    """Mappar sammanslagna helårsrapporter (merge=true) till nyckeltal."""
    items = reports_payload.get("data", []) if isinstance(reports_payload, dict) else []
    if not items:
        return {"market_cap_msek": None, "roe_5y_pct": None, "eps_cagr_pct": None, "net_debt_to_ebitda": None}

    sorted_items = sorted(items, key=lambda r: (str(r.get("period", "")), str(r.get("report_date", ""))), reverse=True)
    seen = set()
    unique = [r for r in sorted_items if r.get("period") not in seen and not seen.add(r.get("period"))]
    latest = unique[0]

    # 1. Börsvärde (MSEK) – hämta aktieantal från nyaste rapport där det finns angivet
    shares = next(
        (r.get("shares_outstanding") or r.get("shares_outstanding_average")
         for r in unique
         if r.get("shares_outstanding") or r.get("shares_outstanding_average")),
        None,
    )
    market_cap_msek = round((float(shares) * float(current_price)) / 1_000_000, 2) if shares and current_price else None


    # 2. ROE 5-årssnitt
    roe_vals = [(float(r["net_income"]) / float(r["total_equity"])) * 100 for r in unique[:5]
                if r.get("net_income") is not None and r.get("total_equity") and float(r["total_equity"]) > 0]
    roe_5y_pct = round(sum(roe_vals) / len(roe_vals), 2) if roe_vals else None

    # 3. EPS-tillväxt (CAGR)
    eps_cagr_pct = None
    if len(unique) >= 2:
        sample = unique[:5]
        new_v = sample[0].get("eps") or sample[0].get("net_income")
        old_v = sample[-1].get("eps") or sample[-1].get("net_income")
        yrs = len(sample) - 1
        if new_v and old_v and float(old_v) > 0 and float(new_v) > 0 and yrs > 0:
            eps_cagr_pct = round(((float(new_v) / float(old_v)) ** (1 / yrs) - 1) * 100, 2)

    # 4. Nettoskuld / EBITDA
    net_debt = (
        float(latest.get("short_term_debt") or 0) + float(latest.get("long_term_debt") or 0) +
        float(latest.get("lease_liabilities_current") or 0) + float(latest.get("lease_liabilities_non_current") or 0) -
        float(latest.get("cash_and_equivalents") or 0)
    )
    ebitda = latest.get("ebitda")
    net_debt_to_ebitda = round(net_debt / float(ebitda), 2) if ebitda and float(ebitda) > 0 else None
    
    # 5. Operativt kassaflöde (OCF MSEK)
    raw_ocf = latest.get("operating_cash_flow")
    ocf_msek = round(float(raw_ocf) / 1_000_000, 1) if raw_ocf is not None else None


    # 6. Fritt kassaflöde (FCF MSEK) och FCF Yield (%)
    fcf = latest.get("free_cash_flow")
    if fcf is None and latest.get("operating_cash_flow") is not None:
        # Fallback: Operativt kassaflöde minus investeringar (capex är oftast negativt i kassaflödesanalysen)
        ocf = float(latest.get("operating_cash_flow") or 0)
        capex = float(latest.get("capex") or 0)
        fcf = ocf + capex if capex < 0 else ocf - capex

    fcf_msek = round(float(fcf) / 1_000_000, 1) if fcf is not None else None

    fcf_yield_pct = round((fcf_msek / market_cap_msek) * 100, 2) if fcf_msek is not None and market_cap_msek and market_cap_msek > 0 else None
    

    return {
        "market_cap_msek": market_cap_msek,
        "roe_5y_pct": roe_5y_pct,
        "eps_cagr_pct": eps_cagr_pct,
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "ocf_msek": ocf_msek,
        "fcf_msek": fcf_msek,
        "fcf_yield_pct": fcf_yield_pct,
    }



def fetch_borsapi_cached(ticker: str, api_key: str | None, budget: dict, calls_this_run: list[int], current_price: float | None = None) -> dict:
    base_url = "https://borsapi.se" + "/api/v1/companies"

    """Steg 2: Hämtar fundamentaldata med cache och radbaserad kvotspärr."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path = CACHE_DIR / f"{ticker.replace('/', '_').replace(' ', '_')}.json"

    if not FORCE_REFRESH and is_cache_fresh(cache_path):
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if not api_key or BLOCK_BORSAPI_CALLS:
        return {
            "ticker": ticker,
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "market_cap_msek": 285000.0 if "VOLV" in ticker else 117753.8,
            "roe_5y_pct": 21.4 if "VOLV" in ticker else 13.8,
            "eps_cagr_pct": 12.5 if "VOLV" in ticker else 8.9,
            "net_debt_to_ebitda": 0.4 if "VOLV" in ticker else 0.63,
            "source": "mock",
        }

    if budget["calls_used"] + 5 > MONTHLY_BORSAPI_LIMIT or calls_this_run[0] + 5 > MAX_BORSAPI_CALLS_PER_RUN:
        print("[Stopp] Kvotgräns för BörsAPI-rader nådd.")
        return {"ticker": ticker, "market_cap_msek": None, "roe_5y_pct": None, "eps_cagr_pct": None, "net_debt_to_ebitda": None, "source": "cap"}

    try:
        clean_ticker = ticker.replace(".ST", "")
        resp = requests.get(
            f"{base_url}/{clean_ticker}/reports",
            params={"period_type": "year", "merge": "true", "limit": 5},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()

        raw_payload = resp.json()
        quota_cost = max(1, len(raw_payload.get("data", [])) if isinstance(raw_payload, dict) else 0)
        if clean_ticker not in {"VOLV-A", "VOLV-B", "SKF-A", "SKF-B"}:
            budget["calls_used"] += quota_cost
            calls_this_run[0] += quota_cost
            save_budget(budget)

        parsed = {"ticker": ticker, "cached_at": datetime.now(timezone.utc).isoformat(), **map_borsapi_reports(raw_payload, current_price), "source": "borsapi"}
        cache_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        return parsed
    except Exception as exc:
        print(f"[BörsAPI-fel] {ticker}: {exc}")
        return {"ticker": ticker, "market_cap_msek": None, "roe_5y_pct": None, "eps_cagr_pct": None, "net_debt_to_ebitda": None, "source": "error"}


def evaluate_long_term(row: dict) -> tuple[bool, str]:
    ticker = row.get("ticker", "")
    mcap = row.get("market_cap_msek")
    roe = row.get("roe_5y_pct")
    eps_cagr = row.get("eps_cagr_pct")
    nd_ebitda = row.get("net_debt_to_ebitda")

    # 1. Specialregel för banker & investmentbolag (saknar EBITDA/FCF)
    if ticker in FINANCIAL_TICKERS:
        if None in (mcap, roe, eps_cagr):
            return False, "Saknar fundamentaldata (Finans)"
        ok = (
            mcap > MIN_MARKET_CAP_MSEK
            and roe >= MIN_ROE_5Y_PCT
            and eps_cagr > MIN_EPS_CAGR_PCT
        )
        if ok:
            return True, "LÅNGSIKTIG KVALITET (Finans)"
        near_miss = (
            mcap > MIN_MARKET_CAP_MSEK
            and roe >= MIN_ROE_5Y_PCT * 0.85
            and eps_cagr > MIN_EPS_CAGR_PCT * 0.85
        )
        return (
            (False, "BEVAKNING LÅNGSIKT")
            if near_miss
            else (False, "Ej långsiktig")
        )

    # 2. Standardregel för verkstad, tech m.fl. (t.ex. ATCO-A.ST)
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


def check_swing_financials(row: dict) -> tuple[bool, str]:
    """Finansiell minimikontroll för swing (undvik farlig skuld eller negativt kassaflöde)."""
    ticker = row.get("ticker", "")
    # Om data saknas helt (t.ex. vid blockerat API) släpper vi igenom med notis
    if row.get("source") in (None, "none", "budget_limit", "error"):
        return True, "Ej finansiellt kontrollerad"

    if ticker in FINANCIAL_TICKERS:
        roe = row.get("roe_5y_pct")
        if roe is not None and roe < 8.0:
            return False, f"Låg ROE ({roe}%)"
        return True, "Finans OK"

    ocf = row.get("ocf_msek")
    nd_ebitda = row.get("net_debt_to_ebitda")
    if ocf is not None and ocf <= 0:
        return False, "Negativt kassaflöde"
    if nd_ebitda is not None and nd_ebitda > 3.0:
        return False, f"Hög skuld ({nd_ebitda}x)"
    return True, "Finansiell koll OK"

def classify_row(row: dict) -> tuple[str, str]:
    tech_swing_ok = bool(row.get("uptrend")) and (
        row.get("rsi14") is not None and 38 <= row["rsi14"] <= 65
    )
    fin_swing_ok, fin_note = check_swing_financials(row)
    swing_ok = tech_swing_ok and fin_swing_ok

    long_ok, long_label = evaluate_long_term(row)

    swing_label = (
        f"SWING-KANDIDAT ({fin_note})" if swing_ok else f"Ej swing ({fin_note})"
    )

    if swing_ok and long_ok:
        return "SWING + LÅNGSIKTIG KVALITET", f"{swing_label} | {long_label}"
    if swing_ok:
        return "SWING (medellång)", f"{swing_label} | {long_label}"
    if long_ok:
        return "LÅNGSIKTIG KVALITET", f"{swing_label} | {long_label}"
    return (
        long_label if long_label == "BEVAKNING LÅNGSIKT" else "AVVAKTA"
    ), f"{swing_label} | {long_label}"


def write_outputs(rows: list[dict], budget: dict) -> None:
    # Spara CSV utan den tunga graf-listan
    export_rows = [{k: v for k, v in r.items() if k != "chart"} for r in rows]
    df = pd.DataFrame(export_rows)
    df.to_csv(CSV_OUT, index=False)

    def fmt(val, suffix: str = "") -> str:
        if val is None or pd.isna(val):
            return "–"
        return f"{val}{suffix}"

    def badge_class(kat: str) -> str:
        if "SWING + LÅNGSIKTIG" in kat:
            return "badge-green"
        if "SWING" in kat or "LÅNGSIKTIG" in kat:
            return "badge-blue"
        if "BEVAKNING" in kat:
            return "badge-amber"
        return "badge-gray"

    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    table_rows = ""
    cards_html = ""

    for idx, r in enumerate(rows):
        b_cls = badge_class(r["kategori"])
        table_rows += (
            f"<tr>"
            f"<td><a href='#card-{idx}' class='ticker-link'><strong>{r['ticker']}</strong></a></td>"
            f"<td><span class='badge {b_cls}'>{r['kategori']}</span></td>"
            f"<td>{r['kurs']}</td>"
            f"<td>{r['rsi14']}</td>"
            f"<td>{fmt(r.get('market_cap_msek'))}</td>"
            f"<td>{fmt(r.get('roe_5y_pct'), '%')}</td>"
            f"<td>{fmt(r.get('eps_cagr_pct'), '%')}</td>"
            f"<td>{fmt(r.get('net_debt_to_ebitda'), 'x')}</td>"
            f"<td>{fmt(r.get('ocf_msek'))}</td>"
            f"<td>{fmt(r.get('fcf_msek'))}</td>"
            f"<td>{fmt(r.get('fcf_yield_pct'), '%')}</td>"
            f"</tr>\n"
        )

        chart_id = f"chart-{idx}"
        chart_json = json.dumps(r.get("chart") or {})

        ai_html = (
            (r.get("ai_comment") or "")
            .replace("**Köp-case**", "<strong>Köp-case</strong>")
            .replace("**Bevaka**", "<strong>Bevaka</strong>")
            .replace("**Avvakta**", "<strong>Avvakta</strong>")
        )

        cards_html += f"""
        <div class="card" id="card-{idx}">
            <div class="card-header">
                <div>
                    <h2>{r['ticker']} — {r['kurs']} SEK (Poäng: {fmt(r.get('swing_score'))}/10)</h2>
                    <span class="sub-detail">{r['detalj']} | Källa: {r['source']}</span>
                </div>
                <span class="badge {b_cls}">{r['kategori']}</span>
            </div>
            <div class="metrics">
                <div style="background: #eef6ff; padding: 8px 12px; border-radius: 6px; margin-bottom: 8px; border-left: 4px solid #0066cc;">
                    <strong>Swing-plan:</strong> Stop-Loss <strong>{fmt(r.get('stop_loss'), ' SEK')}</strong> |
                    Target <strong>{fmt(r.get('target'), ' SEK')}</strong> |
                    ATR(14): {fmt(r.get('atr_pct'), '%')} |
                    Nästa rapport: <strong>{fmt(r.get('report_status'))}</strong><br>
                    <strong>Signaler:</strong> {fmt(r.get('signals'))}
                    <div style="margin-top: 6px; padding-top: 6px; border-top: 1px solid #cfe2ff; color: #1e3a8a;">
                        <strong>AI-bedömning:</strong> {ai_html}
                    </div>
                </div>
                <span><strong>RSI(14):</strong> {r['rsi14']}</span> |
                <span><strong>SMA50:</strong> {r['sma50']}</span> |
                <span><strong>SMA200:</strong> {r['sma200']}</span> |
                <span><strong>Oms. 20d:</strong> {r['omsattning_20d_msek']} MSEK</span> |
                <span><strong>Börsvärde:</strong> {fmt(r.get('market_cap_msek'), ' MSEK')}</span><br>
                <span><strong>ROE 5Y:</strong> {fmt(r.get('roe_5y_pct'), '%')}</span> |
                <span><strong>EPS CAGR:</strong> {fmt(r.get('eps_cagr_pct'), '%')}</span> |
                <span><strong>Nettoskuld/EBITDA:</strong> {fmt(r.get('net_debt_to_ebitda'), 'x')}</span> |
                <span><strong>OCF:</strong> {fmt(r.get('ocf_msek'), ' MSEK')}</span> |
                <span><strong>FCF:</strong> {fmt(r.get('fcf_msek'), ' MSEK')}</span> |
                <span><strong>FCF Yield:</strong> {fmt(r.get('fcf_yield_pct'), '%')}</span>
            </div>
            <div id="{chart_id}" class="plotly-chart"></div>
            <script>
                (function() {{
                    const c = {chart_json};
                    if (!c.dates || !c.dates.length) return;
                    const traces = [
                        {{
                            x: c.dates,
                            open: c.open,
                            high: c.high,
                            low: c.low,
                            close: c.close,
                            type: 'candlestick',
                            name: 'Kurs',
                            increasing: {{ line: {{ color: '#16a34a' }} }},
                            decreasing: {{ line: {{ color: '#dc2626' }} }}
                        }},
                        {{
                            x: c.dates,
                            y: c.sma50,
                            type: 'scatter',
                            mode: 'lines',
                            name: 'SMA 50',
                            line: {{ color: '#0066cc', width: 1.5 }}
                        }},
                        {{
                            x: c.dates,
                            y: c.sma200,
                            type: 'scatter',
                            mode: 'lines',
                            name: 'SMA 200',
                            line: {{ color: '#ea580c', width: 1.5 }}
                        }}
                    ];
                    const layout = {{
                        margin: {{ t: 20, r: 20, b: 35, l: 50 }},
                        xaxis: {{ rangeslider: {{ visible: false }}, gridcolor: '#eef2f6' }},
                        yaxis: {{ gridcolor: '#eef2f6' }},
                        paper_bgcolor: 'white',
                        plot_bgcolor: 'white',
                        legend: {{ orientation: 'h', y: 1.12 }}
                    }};
                    Plotly.newPlot('{chart_id}', traces, layout, {{ responsive: true }});
                }})();
            </script>
        </div>
        """

    html = f"""<!doctype html>
<html lang="sv">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Daglig Börsscreening – Swing & Långsiktigt</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f4f6f9; color: #222; max-width: 1100px; margin: 0 auto; padding: 20px; }}
    header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; border-bottom: 2px solid #ddd; padding-bottom: 12px; }}
    h1 {{ margin: 0 0 4px 0; font-size: 1.6rem; }}
    .meta {{ color: #555; font-size: 0.9rem; }}
    .btn {{ background: #0066cc; color: white; padding: 10px 15px; text-decoration: none; border-radius: 5px; font-weight: bold; font-size: 0.9rem; }}
    .btn:hover {{ background: #0052a3; }}
    .summary-card {{ background: white; padding: 16px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.08); margin-bottom: 25px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 0.55rem 0.65rem; border-bottom: 1px solid #e5e7eb; text-align: left; white-space: nowrap; }}
    th {{ background: #eef2f6; color: #334155; }}
    .ticker-link {{ color: #0066cc; text-decoration: none; }}
    .ticker-link:hover {{ text-decoration: underline; }}
    .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.08); margin-bottom: 25px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }}
    .card-header h2 {{ margin: 0 0 4px 0; font-size: 1.25rem; }}
    .sub-detail {{ color: #64748b; font-size: 0.85rem; }}
    .metrics {{ background: #eef2f6; padding: 12px; border-radius: 6px; font-size: 0.9rem; margin-bottom: 15px; line-height: 1.7; }}
    .plotly-chart {{ height: 380px; width: 100%; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
    .badge-green {{ background: #dcfce7; color: #166534; }}
    .badge-blue {{ background: #dbeafe; color: #1e40af; }}
    .badge-amber {{ background: #fef3c7; color: #92400e; }}
    .badge-gray {{ background: #f1f5f9; color: #475569; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Daglig Teknisk & Finansiell Analys</h1>
      <div class="meta">Uppdaterad: {updated_at} | BörsAPI-kvot ({budget['month']}): {budget['calls_used']}/{MONTHLY_BORSAPI_LIMIT}</div>
    </div>
    <a href="{CSV_OUT.name}" download class="btn">Ladda ner CSV (Excel)</a>
  </header>

  <div class="summary-card">
    <table>
      <thead>
        <tr>
          <th>Ticker</th>
          <th>Spår</th>
          <th>Kurs</th>
          <th>RSI(14)</th>
          <th>Börsvärde</th>
          <th>ROE 5Y</th>
          <th>EPS CAGR</th>
          <th>NS/EBITDA</th>
          <th>OCF</th>
          <th>FCF</th>
          <th>FCF Yield</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>

  {cards_html}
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

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    ai_client = genai.Client(api_key=gemini_key) if (genai and gemini_key) else None


    combined = []
    for item in top_for_api:
        fund = fetch_borsapi_cached(
            ticker=item["ticker"],
            api_key=api_key,
            budget=budget,
            calls_this_run=calls_this_run,
            current_price=item["kurs"],
        )

        row = {**item, **fund}
        if row.get("market_cap_msek") is None:
            yf_mcap = getattr(
                yf.Ticker(item["ticker"]).fast_info, "market_cap", None
            )
            if yf_mcap:
                row["market_cap_msek"] = round(float(yf_mcap) / 1_000_000, 2)
        if (
            row.get("fcf_yield_pct") is None
            and row.get("fcf_msek") is not None
            and row.get("market_cap_msek")
        ):
            row["fcf_yield_pct"] = round(
                (row["fcf_msek"] / row["market_cap_msek"]) * 100, 2
            )

        if row.get("fcf_yield_pct") is None and row.get("fcf_msek") is not None and row.get("market_cap_msek"):
            row["fcf_yield_pct"] = round((row["fcf_msek"] / row["market_cap_msek"]) * 100, 2)
        row["kategori"], row["detalj"] = classify_row(row)
        try:
            row["ai_comment"] = generate_ai_comment(row, rules, ai_client)
        except Exception as e:
            print(f"Kunde inte hämta kommentar för {item['ticker']}: {e}")
            row["ai_comment"] = "AI-kommentar otillgänglig just nu."
            
        combined.append(row)

        if ai_client:
            time.sleep(3)        
        combined.append(row)



    write_outputs(combined, budget)
    print(
        f"Klart! BörsAPI-anrop denna körning: {calls_this_run[0]} | "
        f"Månad ({budget['month']}): {budget['calls_used']}/{MONTHLY_BORSAPI_LIMIT}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aktieanalys och screening")
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Kör historiskt test (YYYY-MM-DD) utan BörsAPI/Gemini",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Testa en enskild ticker (t.ex. NOTE.ST)",
    )
    args = parser.parse_args()

    if args.date:
        # BACKTEST-LÄGE (0 BörsAPI- och 0 Gemini-anrop)
        test_tickers = (
            [args.ticker]
            if args.ticker
            else load_candidate_tickers(CANDIDATE_TICKERS_FILE)
        )
        print(
            f"--- BACKTEST-LÄGE ({args.date}) | Testar {len(test_tickers)} bolag (0 API-krediter) ---"
        )
        results = scan_market_technicals(test_tickers, as_of_date=args.date)

        if not results:
            print("Inga bolag gick igenom filtret detta datum.")
        for r in results:
            print(r)
    else:
        # NORMALT WORKFLOW-LÄGE (precis som förut)
        main()

