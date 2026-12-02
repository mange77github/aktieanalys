import os
import datetime
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from google import genai

# Hämta API-nyckel från GitHub Secrets
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def load_tickers(filename="tickers.txt"):
    with open(filename, "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def analyze_stock(ticker_symbol):
    stock = yf.Ticker(ticker_symbol)
    df = stock.history(period="1y")
    if df.empty or len(df) < 50:
        return None

    # 1. Tekniska indikatorer direkt med pandas
    df["MA50"] = df["Close"].rolling(window=50).mean()
    df["MA200"] = df["Close"].rolling(window=200).mean()
    df["RSI"] = calculate_rsi(df["Close"], period=14)

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    change_pct = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100

    # 2. Finansiella nyckeltal (Fundamental data)
    info = stock.info
    name = info.get("shortName", ticker_symbol)
    pe = info.get("trailingPE", "N/A")
    if isinstance(pe, (int, float)):
        pe = round(pe, 1)
    fwd_pe = info.get("forwardPE", "N/A")
    if isinstance(fwd_pe, (int, float)):
        fwd_pe = round(fwd_pe, 1)
    margin = info.get("profitMargins")
    margin_str = f"{margin*100:.1f}%" if isinstance(margin, (int, float)) else "N/A"
    rev_growth = info.get("revenueGrowth")
    rev_growth_str = f"{rev_growth*100:.1f}%" if isinstance(rev_growth, (int, float)) else "N/A"
    roe = info.get("returnOnEquity")
    roe_str = f"{roe*100:.1f}%" if isinstance(roe, (int, float)) else "N/A"
    target_price = info.get("targetMeanPrice", "N/A")

    # 3. AI-analys (Kombinerad teknisk + finansiell)
    prompt = f"""
    Agera aktieanalytiker för medellång sikt (2 veckor till 6 månader). 
    Analysera {name} ({ticker_symbol}) kortfattat och konkret på svenska (max 4 meningar) utifrån följande data:
    - Senaste kurs: {latest['Close']:.2f} ({change_pct:+.2f}%)
    - MA50: {latest['MA50']:.2f} | MA200: {latest['MA200']:.2f}
    - RSI (14): {latest['RSI']:.1f}
    - P/E: {pe} (Forward P/E: {fwd_pe})
    - Vinstmarginal: {margin_str} | ROE: {roe_str} | Omsättningstillväxt: {rev_growth_str}
    - Analytikers riktkurs: {target_price}
    
    Avsluta med en tydlig bedömning i fetstil: **Köp-case**, **Bevaka** eller **Avvakta**.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        ai_comment = response.text.strip()
    except Exception as e:
        ai_comment = f"Kunde inte hämta AI-analys: {e}"

    # 4. Skapa interaktiv Plotly-graf (Pris + MA + RSI)
    df_plot = df.tail(120)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.75, 0.25])
    
    fig.add_trace(go.Candlestick(x=df_plot.index, open=df_plot['Open'], high=df_plot['High'],
                                 low=df_plot['Low'], close=df_plot['Close'], name="Kurs"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['MA50'], line=dict(color='orange', width=1.5), name="MA50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['MA200'], line=dict(color='blue', width=1.5), name="MA200"), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['RSI'], line=dict(color='purple', width=1.5), name="RSI"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(height=450, xaxis_rangeslider_visible=False, margin=dict(l=20, r=20, t=30, b=20), template="plotly_white")
    chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

    return {
        "Ticker": ticker_symbol,
        "Namn": name,
        "Kurs": round(latest["Close"], 2),
        "Förändring_%": round(change_pct, 2),
        "RSI": round(latest["RSI"], 1),
        "MA50": round(latest["MA50"], 2),
        "MA200": round(latest["MA200"], 2),
        "PE": pe,
        "Marginal": margin_str,
        "Tillväxt": rev_growth_str,
        "Riktkurs": target_price,
        "AI_Analys": ai_comment,
        "Chart_HTML": chart_html
    }

def main():
    tickers = load_tickers()
    results = []
    for t in tickers:
        print(f"Analyserar {t}...")
        res = analyze_stock(t)
        if res:
            results.append(res)

    # Spara CSV för nedladdning
    df_export = pd.DataFrame([{k: v for k, v in r.items() if k != "Chart_HTML"} for r in results])
    df_export.to_csv("dagens_analys.csv", index=False, encoding="utf-8-sig", sep=";")

    # Bygg HTML-sidan
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    cards_html = ""
    for r in results:
        cards_html += f"""
        <div class="card">
            <h2>{r['Namn']} ({r['Ticker']}) — {r['Kurs']} ({r['Förändring_%']:+.2f}%)</h2>
            <div class="metrics">
                <span><strong>RSI:</strong> {r['RSI']}</span> | 
                <span><strong>MA50:</strong> {r['MA50']}</span> | 
                <span><strong>MA200:</strong> {r['MA200']}</span> | 
                <span><strong>P/E:</strong> {r['PE']}</span> | 
                <span><strong>Marginal:</strong> {r['Marginal']}</span> | 
                <span><strong>Tillväxt:</strong> {r['Tillväxt']}</span> | 
                <span><strong>Riktkurs:</strong> {r['Riktkurs']}</span>
            </div>
            <div class="ai-box">{r['AI_Analys']}</div>
            <div class="chart">{r['Chart_HTML']}</div>
        </div>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="sv">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Daglig Aktieanalys</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f4f6f9; color: #222; max-width: 1000px; margin: 0 auto; padding: 20px; }}
        header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; border-bottom: 2px solid #ddd; padding-bottom: 10px; }}
        .btn {{ background: #0066cc; color: white; padding: 10px 15px; text-decoration: none; border-radius: 5px; font-weight: bold; }}
        .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.08); margin-bottom: 25px; }}
        .metrics {{ background: #eef2f6; padding: 10px; border-radius: 5px; font-size: 0.9em; margin-bottom: 15px; }}
        .ai-box {{ background: #f9fbfd; border-left: 4px solid #0066cc; padding: 12px; margin-bottom: 15px; line-height: 1.5; }}
    </style>
</head>
<body>
    <header>
        <div>
            <h1>Daglig Teknisk & Finansiell Analys</h1>
            <small>Uppdaterad: {now_str} UTC</small>
        </div>
        <a href="dagens_analys.csv" download class="btn">Ladda ner CSV (Excel)</a>
    </header>
    {cards_html}
</body>
</html>
"""
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_content)

if __name__ == "__main__":
    main()
