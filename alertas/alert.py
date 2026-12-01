"""Alertas de sinal (mesma lógica do app Trade Rápido). Envia notificação via ntfy.sh."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd, requests

BASE = "https://data-api.binance.vision"
ASSETS = os.getenv("ALERT_ASSETS", "BTC,ETH,SOL,AAVE,NEAR,XRP,DOGE,LINK").split(",")
TFS = os.getenv("ALERT_TFS", "15m,1h").split(",")
TOPIC = os.getenv("NTFY_TOPIC", "").strip()
STATE = Path(__file__).with_name("state.json")


def klines(sym, tf):
    r = requests.get(f"{BASE}/api/v3/klines", params=dict(symbol=sym, interval=tf, limit=300), timeout=25)
    r.raise_for_status()
    df = pd.DataFrame(r.json()).iloc[:, :6]
    df.columns = ["t", "o", "h", "l", "c", "v"]
    return df.astype(float)


def ew(s, al):
    return s.ewm(alpha=al, adjust=False).mean()


def analyze(df):
    c, h, l, v = df.c, df.h, df.l, df.v
    d = c.diff()
    g, lo = ew(d.clip(lower=0), 1 / 14), ew((-d).clip(lower=0), 1 / 14)
    rsi = 100 - 100 / (1 + g / lo.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = ew(tr, 1 / 14)
    up, dn = h.diff(), -l.diff()
    pdm, mdm = up.where((up > dn) & (up > 0), 0.0), dn.where((dn > up) & (dn > 0), 0.0)
    pi, mi = 100 * ew(pdm, 1 / 14) / atr, 100 * ew(mdm, 1 / 14) / atr
    adx = ew(100 * (pi - mi).abs() / (pi + mi).replace(0, np.nan), 1 / 14)
    e9, e21, e50 = [c.ewm(span=n, adjust=False).mean() for n in (9, 21, 50)]
    bm, vm = c.rolling(20).mean(), v.rolling(20).mean()
    i, p = -2, -3  # último candle fechado
    c, e9, e21, e50, rsi, hist, bm, v, vm, adx, atr = [x.to_numpy() for x in (c, e9, e21, e50, rsi, hist, bm, v, vm, adx, atr)]
    chk = [
        (e9[i] > e21[i] > e50[i], e9[i] < e21[i] < e50[i]),
        (c[i] > e21[i], c[i] < e21[i]),
        (45 <= rsi[i] <= 70 and rsi[i] > rsi[p], 30 <= rsi[i] <= 55 and rsi[i] < rsi[p]),
        (hist[i] > 0 and hist[i] > hist[p], hist[i] < 0 and hist[i] < hist[p]),
        (c[i] > bm[i], c[i] < bm[i]),
        (v[i] > 1.2 * vm[i], v[i] > 1.2 * vm[i]),
    ]
    nl, ns = sum(x[0] for x in chk), sum(x[1] for x in chk)
    side = None
    if adx[i] >= 20:
        side = "LONG" if nl >= 4 and nl > ns else "SHORT" if ns >= 4 and ns > nl else None
    return dict(side=side, n=max(nl, ns), close=c[i], atr=atr[i], rsi=rsi[i], adx=adx[i])


def notify(title, msg):
    print(title, "|", msg)
    if TOPIC:
        requests.post(f"https://ntfy.sh/{TOPIC}", data=msg.encode("utf-8"),
                      headers={"Title": title, "Priority": "high", "Tags": "chart_with_upwards_trend"}, timeout=20)


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for a in ASSETS:
        for tf in TFS:
            key = f"{a}_{tf}"
            try:
                r = analyze(klines(a + "USDT", tf))
            except Exception as e:  # noqa: BLE001
                print("erro", key, type(e).__name__)
                continue
            if r["side"] and state.get(key) != r["side"]:
                d = 1 if r["side"] == "LONG" else -1
                e, k = r["close"], r["atr"]
                notify(f"{r['side']} {a} {tf}",
                       f"Entrada ~{e:.6g} | Stop {e - d*1.5*k:.6g} | Alvo1 {e + d*1.5*k:.6g} | Alvo2 {e + d*3*k:.6g}\n"
                       f"{r['n']}/6 condicoes, RSI {r['rsi']:.0f}, ADX {r['adx']:.0f}. Apoio, nao e recomendacao.")
            state[key] = r["side"]
    STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
