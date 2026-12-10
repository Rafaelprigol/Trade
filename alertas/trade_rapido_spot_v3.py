
import os
import json
import time
import requests
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# =====================================================
# TRADE RAPIDO SPOT V3.1
# Sistema de análise multi-timeframe
# Diário > 4H > 1H > 15M
# Somente Spot - Sem alavancagem
# =====================================================

BASE = "https://data-api.binance.vision"

ASSETS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "AAVE": "AAVEUSDT",
    "NEAR": "NEARUSDT",
}

TIMEFRAMES = {
    "1d": 250,
    "4h": 250,
    "1h": 250,
    "15m": 250,
}

STATE_FILE = Path("alertas/state_v3.json")

NTFY_TOPIC = os.getenv("NTFY_TOPIC", "").strip()

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Radar-Cripto-Spot/3.1"})


# =====================================================
# ESTADO E NOTIFICAÇÕES
# =====================================================

def load_state():
    try:
        if STATE_FILE.exists():
            return json.loads(STATE_FILE.read_text())
    except Exception:
        pass

    return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(state, indent=2, ensure_ascii=False)
    )


def notify(title, message, priority=3):
    if not NTFY_TOPIC:
        print("NTFY_TOPIC não configurado.")
        return

    try:
        response = SESSION.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=message.encode("utf-8"),
            headers={
                "Title": title,
                "Priority": str(priority),
                "Tags": "chart_with_upwards_trend"
            },
            timeout=15
        )

        response.raise_for_status()
        print("Notificação enviada:", title)

    except Exception as exc:
        print("Erro ntfy:", exc)


# =====================================================
# DADOS BINANCE SPOT
# =====================================================

def get_klines(symbol, interval, limit=250):

    url = f"{BASE}/api/v3/klines"

    response = SESSION.get(
        url,
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        },
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data, columns=[
        "time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy", "taker_quote", "ignore"
    ])

    for col in [
        "open", "high", "low", "close", "volume"
    ]:
        df[col] = pd.to_numeric(df[col])

    df["time"] = pd.to_numeric(df["time"])
    df["close_time"] = pd.to_numeric(df["close_time"])

    # Excluir candle ainda aberto
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].copy()

    if len(df) < 205:
        raise ValueError(
            f"Histórico insuficiente: {symbol} {interval}"
        )

    return df.reset_index(drop=True)


# =====================================================
# INDICADORES TÉCNICOS
# =====================================================

def indicators(df):

    d = df.copy()

    close = d["close"]
    high = d["high"]
    low = d["low"]

    # Médias exponenciais
    d["ema20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    d["ema50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    d["ema200"] = close.ewm(
        span=200, adjust=False
    ).mean()

    # RSI 14
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    d["rsi"] = 100 - (100 / (1 + rs))

    d.loc[avg_loss == 0, "rsi"] = 100

    # MACD
    ema12 = close.ewm(
        span=12, adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26, adjust=False
    ).mean()

    d["macd"] = ema12 - ema26

    d["macd_signal"] = d["macd"].ewm(
        span=9, adjust=False
    ).mean()

    d["macd_hist"] = (
        d["macd"] - d["macd_signal"]
    )

    # ATR 14
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    d["atr"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # ADX 14
    up = high.diff()
    down = -low.diff()

    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0),
        index=d.index
    )

    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0),
        index=d.index
    )

    atr_safe = d["atr"].replace(0, np.nan)

    plus_di = 100 * plus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr_safe

    minus_di = 100 * minus_dm.ewm(
        alpha=1/14, adjust=False
    ).mean() / atr_safe

    denominator = (plus_di + minus_di).replace(
        0, np.nan
    )

    dx = 100 * (
        (plus_di - minus_di).abs() / denominator
    )

    d["adx"] = dx.ewm(
        alpha=1/14, adjust=False
    ).mean()

    return d


# =====================================================
# CLASSIFICAÇÃO DE TENDÊNCIA
# =====================================================

def trend(row):

    price = row["close"]

    if (
        price > row["ema50"]
        and row["ema20"] > row["ema50"]
        and row["ema50"] > row["ema200"]
    ):
        return "ALTA_FORTE"

    if (
        price > row["ema50"]
        and row["ema20"] > row["ema50"]
    ):
        return "ALTA"

    if (
        price < row["ema50"]
        and row["ema20"] < row["ema50"]
        and row["ema50"] < row["ema200"]
    ):
        return "BAIXA_FORTE"

    if (
        price < row["ema50"]
        and row["ema20"] < row["ema50"]
    ):
        return "BAIXA"

    return "NEUTRA"


# =====================================================
# SCORE DE ENTRADA
# =====================================================

def entry_score(row):

    score = 0

    if row["close"] > row["ema20"]:
        score += 1

    if row["ema20"] > row["ema50"]:
        score += 1

    if 50 <= row["rsi"] <= 70:
        score += 1

    if row["macd_hist"] > 0:
        score += 1

    if row["adx"] >= 18:
        score += 1

    if row["close"] > row["ema50"]:
        score += 1

    return score


# =====================================================
# SCORE DE RISCO
# =====================================================

def risk_score(row):

    price = row["close"]

    atr_pct = (
        row["atr"] / price * 100
        if price else 0
    )

    risk = 20

    # Volatilidade
    risk += min(atr_pct * 4, 30)

    # RSI extremo
    if row["rsi"] >= 75:
        risk += 15

    if row["rsi"] <= 25:
        risk += 10

    # Distância da EMA20
    distance = abs(
        price - row["ema20"]
    ) / row["atr"] if row["atr"] else 0

    if distance > 2:
        risk += 20

    elif distance > 1.5:
        risk += 10

    # ADX
    if row["adx"] >= 35:
        risk += 10

    return int(min(100, max(0, risk)))


# =====================================================
# ANÁLISE MULTI-TIMEFRAME
# =====================================================

def analyze_asset(asset, symbol):

    data = {}

    for tf in TIMEFRAMES:

        raw = get_klines(
            symbol,
            tf,
            TIMEFRAMES[tf]
        )

        data[tf] = indicators(raw)

    d1 = data["1d"].iloc[-1]
    h4 = data["4h"].iloc[-1]
    h1 = data["1h"].iloc[-1]
    m15 = data["15m"].iloc[-1]

    t1 = trend(d1)
    t4 = trend(h4)
    t2 = trend(h1)
    t15 = trend(m15)

    # Tendência principal
    bullish_daily = t1 in [
        "ALTA", "ALTA_FORTE"
    ]

    bullish_4h = t4 in [
        "ALTA", "ALTA_FORTE"
    ]

    bullish_1h = t2 in [
        "ALTA", "ALTA_FORTE"
    ]

    bearish_1h = t2 in [
        "BAIXA", "BAIXA_FORTE"
    ]

    bearish_4h = t4 in [
        "BAIXA", "BAIXA_FORTE"
    ]

    # Pontuação do gatilho de 15 minutos
    points = entry_score(m15)

    risk = risk_score(m15)

    price = float(m15["close"])

    atr = float(m15["atr"])

    # Proteção contra entrada muito distante da EMA20
    distance_atr = (
        abs(price - m15["ema20"]) / atr
        if atr else 999
    )

    # Condição de compra
    long_setup = (
        bullish_daily
        and bullish_4h
        and bullish_1h
        and t15 in ["ALTA", "ALTA_FORTE"]
        and points >= 5
        and risk <= 60
        and distance_atr <= 1.5
        and 50 <= m15["rsi"] <= 70
    )

    # Condição de proteção
    protect = (
        bearish_1h
        and (
            bearish_4h
            or (
                m15["close"] < m15["ema50"]
                and m15["macd_hist"] < 0
            )
        )
    )

    if long_setup:

        signal = "LONG"

        reason = (
            "Tendências diária, 4h e 1h alinhadas. "
            "Gatilho confirmado no 15m."
        )

    elif protect:

        signal = "PROTEGER"

        reason = (
            "Perda de força na tendência. "
            "Avaliar proteção da posição Spot."
        )

    elif not bullish_daily:

        signal = "AGUARDAR"

        reason = (
            "Tendência diária sem confirmação de alta."
        )

    elif not bullish_4h:

        signal = "AGUARDAR"

        reason = (
            "4h não confirmou a tendência principal."
        )

    elif not bullish_1h:

        signal = "AGUARDAR"

        reason = (
            "1h sem alinhamento para entrada."
        )

    else:

        signal = "AGUARDAR"

        reason = (
            "Aguardando confirmação do gatilho de 15m."
        )

    return {
        "asset": asset,
        "symbol": symbol,
        "price": price,
        "signal": signal,
        "reason": reason,
        "risk": risk,
        "points": points,
        "daily": t1,
        "h4": t4,
        "h1": t2,
        "m15": t15,
        "rsi": float(m15["rsi"]),
        "adx": float(m15["adx"]),
        "atr_pct": float(atr / price * 100),
        "distance_atr": float(distance_atr),
        "candle_15m": int(
            m15["time"]
        )
    }


# =====================================================
# GERENCIAMENTO DOS ALERTAS
# =====================================================

def process_signal(result, state):

    asset = result["asset"]

    signal = result["signal"]

    candle = result["candle_15m"]

    key = f"{asset}_{signal}"

    last = state.get(key, {})

    # Evitar notificações duplicadas
    if (
        last.get("candle") == candle
    ):
        return

    # Não notificar AGUARDAR repetidamente
    if signal == "AGUARDAR":
        return

    price = result["price"]

    message = f"""
RADAR CRIPTO - TRADE RAPIDO SPOT V3.1

Ativo: {asset}
Preço: {price:.6f}

SINAL: {signal}

Risco: {result['risk']}/100
Pontuação 15m: {result['points']}/6

TENDÊNCIA MULTI-TIMEFRAME

Diário: {result['daily']}
4 horas: {result['h4']}
1 hora: {result['h1']}
15 minutos: {result['m15']}

INDICADORES 15M

RSI: {result['rsi']:.2f}
ADX: {result['adx']:.2f}
ATR: {result['atr_pct']:.2f}%
Distância EMA20: {result['distance_atr']:.2f} ATR

CONTEXTO

{result['reason']}

Sistema informativo.
Execução manual.
Mercado Spot.
Sem alavancagem.
"""

    if signal == "LONG":

        notify(
            f"LONG CONFIRMADO - {asset}",
            message,
            priority=4
        )

    elif signal == "PROTEGER":

        notify(
            f"PROTEÇÃO SPOT - {asset}",
            message,
            priority=4
        )

    state[key] = {
        "candle": candle,
        "signal": signal,
        "updated": datetime.now(
            timezone.utc
        ).isoformat()
    }


# =====================================================
# EXECUÇÃO PRINCIPAL
# =====================================================

def main():

    print("=" * 50)

    print("TRADE RAPIDO SPOT V3.1")

    print("Iniciando análise multi-timeframe...")

    print("=" * 50)

    state = load_state()

    results = []

    for asset, symbol in ASSETS.items():

        try:

            result = analyze_asset(
                asset,
                symbol
            )

            results.append(result)

            print(
                f"{asset}: {result['signal']} | "
                f"Risco: {result['risk']} | "
                f"Score: {result['points']}/6"
            )

            process_signal(
                result,
                state
            )

        except Exception as exc:

            print(
                f"ERRO {asset}: {exc}"
            )

    save_state(state)

    print("=" * 50)

    print("ANÁLISE FINALIZADA")

    print(
        f"Ativos analisados: {len(results)}/{len(ASSETS)}"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
