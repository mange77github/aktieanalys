# Regelbok: Swing Trading på medellång sikt (2 veckor – 3 månader)

## 1. Grundkrav (Likviditet & Volatilitet)
- **Likviditet:** Minst 4 MSEK i genomsnittlig daglig omsättning (20-dagars snitt) för att säkerställa smidig handel utan stor spread.
- **Volatilitet:** ATR(14) mellan 1,8 % och 6,5 % per dag så att aktien har tillräcklig rörelseenergi för swing trading utan extrem lottsedelsrisk.

## 2. Köp- och tajmingsignaler (Två godkända spår)
En kandidat godkänns om den uppfyller kraven för **Spår 1 (Trendföljning)** eller **Spår 2 (Vändning vid stöd / översålt läge)**:

- **Spår 1 – Etablerad upptrend (Trendföljning):**
  - **Trendstruktur:** Kursen ligger över stigande SMA200 samt över SMA50 (`Kurs > SMA50 > SMA200`).
  - **Momentum:** RSI(14) i ett sunt spann (40–70) utan att vara extremt överköpt.
  - **Tajmingtrigger (minst 2 signaler totalt krävs):**
    - *Rekylstuds vid SMA50:* Kursen befinner sig inom -3,5 % till +4,0 % från SMA50 och vänder upp med en grön stängning.
    - *Volymutbrott:* Stängning över 20-dagars högsta på förhöjd volym (>1,25x 20-dagars snittvolym).
    - *Stödstuds eller Stochastic-vändning:* Se nedan.

- **Spår 2 – Vändning vid stöd eller översålt läge (Mean Reversion):**
  - Tillåts även om aktien handlas under SMA200, förutsatt tydlig köpkraft vid vändningen:
  - **Stödstuds:** Kursen befinner sig nära etablerat 120-dagarsstöd (-1,5 % till +4,0 %) och stiger minst +1,0 % med grön stängning och RSI(14) mellan 35 och 65.
  - **Stochastic-vändning:** Slow Stochastic (14, 3, 3) var översåld igår (`< 20`), och aktien stänger idag i den **översta tredjedelen** av dagens candlestick samt **över gårdagens högsta notering**.

## 3. Riskhantering, rapportspärr & daglig utgångshantering (1R-modell)
- **Rapportspärr:** Blockera alla nya swing-köp om kvartalsrapport är <= 7 handelsdagar bort. Flagga tydligt i rapporten om rapport är <= 14 dagar bort, och överväg stängning/minskning inför rapportdag för pågående innehav.
- **Initial Stop-loss & Målkurs:** Initial risk (`1R`) sätts utifrån tightaste tekniska nivå (1,5x ATR eller strax under SMA50/120-dagarsstöd, dock alltid minst 2 % under inköpskurs). Målkurs 1 sätts till `2R` (dubbla risken).
- **Steg 1 – Skydda kapitalet (+1R):** När kursen når `+1R` i vinst flyttas stop-loss upp till inköpskursen (**Break-Even**). Stop-loss flyttas aldrig nedåt.
- **Steg 2 – Delvinst (+2R / Mål 1):** Sälj **50 %** av innehavet när Målkurs 1 nås. Höj stop-loss på resterande 50 % till minst `+1R`.
- **Steg 3 – Släpande stop-loss (Trailing):** Låt resterande 50 % rida trenden med släpande stop-loss (max av SMA20 och Högsta stängning minus 1,5x ATR).
- **Tidsstopp:** Om positionen varken nått vinstmål eller stop-loss inom **60 handelsdagar** (ca 3 månader) stängs affären för att frigöra kapital.
