
import os
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
import numpy as np
import pandas as pd


# ==========================================================
# TRADE RAPIDO SPOT V4
# Análise técnica multi-timeframe - exclusivamente Spot
# ==========================================================

BASE_URL = "https://data-api.binance.vision"
ASSETS = os.getenv(
    "ASSETS",
    "BTC,ETH,SOL,AAVE,NEAR,XRP,DOGE,LINK"
).split(",")

TIMEFRAMES = ["1d", "4h", "1h", "15m"]
LIMIT = 250

STATE_FILE = Path("alertas/state_v4.json")
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "").strip()

session = requests.Session()
session.headers.update({"User-Agent": "TradeRapidoSpotV4/1.0"})


# ==========================================================
# ESTADO E NOTIFICAÇÕES
# ==========================================================

def load_state():
    try:
        if STATE_FILE.exists():
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"Erro lendo estado: {e}")

    return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    temp_file = STATE_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    temp_file.replace(STATE_FILE)


def notify(title, message, priority="default"):
    if not NTFY_TOPIC:
        print("NTFY_TOPIC não configurado. Notificação ignorada.")
        return

    try:
        response = session.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=message.encode("utf-8"),
            headers={
                "Title": title,
                "Priority": priority,
                "Tags": "chart_with_upwards_trend"
            },
            timeout=15
        )
        response.raise_for_status()
        print("Notificação enviada.")
    except Exception as e:
        print(f"Falha ao enviar notificação: {e}")


# ==========================================================
# DADOS BINANCE SPOT
# ==========================================================

def get_klines(symbol, interval):
    url = f"{BASE_URL}/api/v3/klines"

    response = session.get(
        url,
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": LIMIT
        },
        timeout=15
    )

    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list) or len(data) < 205:
        raise ValueError("Histórico insuficiente.")

    columns = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ]

    df = pd.DataFrame(data, columns=columns)

    numeric = [
        "open", "high", "low", "close",
        "volume", "quote_volume", "taker_buy_base"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Exclui a vela ainda aberta
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"].astype("int64") < now_ms].copy()

    if len(df) < 205:
        raise ValueError("Poucas velas fechadas.")

    return df.reset_index(drop=True)


# ==========================================================
# INDICADORES
# ==========================================================

def calculate_indicators(df):
    df = df.copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()

    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # ATR
    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1 / 14, adjust=False
    ).mean()

    # ADX e DI
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0
        ),
        index=df.index
    )

    atr_safe = df["atr"].replace(0, np.nan)

    df["plus_di"] = (
        100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean()
        / atr_safe
    )

    df["minus_di"] = (
        100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean()
        / atr_safe
    )

    dx = (
        100 * (df["plus_di"] - df["minus_di"]).abs()
        / (df["plus_di"] + df["minus_di"]).replace(0, np.nan)
    )

    df["adx"] = dx.ewm(
        alpha=1 / 14, adjust=False
    ).mean()

    df["adx"] = df["adx"].fillna(0)

    # Volume relativo
    df["volume_avg"] = df["volume"].rolling(20).mean()

    df["volume_ratio"] = (
        df["volume"] / df["volume_avg"].replace(0, np.nan)
    ).fillna(1)

    # Proporção de compras agressoras no volume
    df["buy_ratio"] = (
        df["taker_buy_base"] / df["volume"].replace(0, np.nan)
    ).fillna(0.5)

    return df


# ==========================================================
# ANÁLISE DE CADA TIMEFRAME
# ==========================================================

def analyze_timeframe(df):
    row = df.iloc[-1]

    price = float(row["close"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    rsi = float(row["rsi"])
    macd_hist = float(row["macd_hist"])
    adx = float(row["adx"])
    plus_di = float(row["plus_di"])
    minus_di = float(row["minus_di"])

    bullish = (
        price > ema20 > ema50
        and price > ema200
    )

    bearish = (
        price < ema20 < ema50
        and price < ema200
    )

    if bullish:
        trend = "ALTA"
    elif bearish:
        trend = "BAIXA"
    else:
        trend = "LATERAL"

    momentum_bullish = (
        macd_hist > 0 and plus_di > minus_di
    )

    momentum_bearish = (
        macd_hist < 0 and minus_di > plus_di
    )

    return {
        "price": price,
        "trend": trend,
        "rsi": rsi,
        "adx": adx,
        "atr": float(row["atr"]),
        "macd_hist": macd_hist,
        "volume_ratio": float(row["volume_ratio"]),
        "buy_ratio": float(row["buy_ratio"]),
        "momentum_bullish": momentum_bullish,
        "momentum_bearish": momentum_bearish
    }


# ==========================================================
# SUPORTE E RESISTÊNCIA
# ==========================================================

def support_resistance(df):
    recent = df.tail(100)

    support = float(recent["low"].min())
    resistance = float(recent["high"].max())

    return support, resistance


# ==========================================================
# DIVERGÊNCIA SIMPLIFICADA DE RSI
# ==========================================================

def detect_divergence(df):
    recent = df.tail(30)

    if len(recent) < 20:
        return "SEM DADOS"

    price_old = float(recent["close"].iloc[-10])
    price_new = float(recent["close"].iloc[-1])

    rsi_old = float(recent["rsi"].iloc[-10])
    rsi_new = float(recent["rsi"].iloc[-1])

    # Heurística simples, não substitui pivôs confirmados
    if price_new < price_old and rsi_new > rsi_old + 3:
        return "POSSÍVEL DIVERGÊNCIA DE ALTA"

    if price_new > price_old and rsi_new < rsi_old - 3:
        return "POSSÍVEL DIVERGÊNCIA DE BAIXA"

    return "SEM DIVERGÊNCIA"


# ==========================================================
# PONTUAÇÃO DE OPORTUNIDADE E RISCO
# ==========================================================

def calculate_scores(analysis):
    opportunity = 0
    risk = 0

    weights = {
        "1d": 3,
        "4h": 3,
        "1h": 2,
        "15m": 2
    }

    for tf, weight in weights.items():
        item = analysis[tf]

        if item["trend"] == "ALTA":
            opportunity += 10 * weight
        elif item["trend"] == "BAIXA":
            risk += 10 * weight
        else:
            risk += 3 * weight

        if item["momentum_bullish"]:
            opportunity += 5 * weight

        if item["momentum_bearish"]:
            risk += 5 * weight

    rsi15 = analysis["15m"]["rsi"]
    adx1h = analysis["1h"]["adx"]
    volume15 = analysis["15m"]["volume_ratio"]

    if 50 <= rsi15 <= 68:
        opportunity += 8

    if rsi15 > 75:
        risk += 12

    if rsi15 < 30:
        risk += 5

    if adx1h > 25:
        opportunity += 5

    if volume15 > 1.5:
        opportunity += 5

    if volume15 < 0.6:
        risk += 5

    return (
        int(max(0, min(100, opportunity))),
        int(max(0, min(100, risk)))
    )


# ==========================================================
# SINAL SPOT
# ==========================================================

def generate_signal(analysis, opportunity, risk):
    daily = analysis["1d"]
    four_hour = analysis["4h"]
    hourly = analysis["1h"]
    fifteen = analysis["15m"]

    # Tendência favorável e gatilho de entrada
    aligned_bullish = (
        daily["trend"] == "ALTA"
        and four_hour["trend"] == "ALTA"
        and hourly["trend"] == "ALTA"
    )

    trigger = (
        fifteen["momentum_bullish"]
        and 48 <= fifteen["rsi"] <= 70
    )

    if aligned_bullish and trigger and opportunity >= 65 and risk < 55:
        return "LONG"

    # Aviso de proteção para quem já possui posição comprada
    protection = (
        hourly["momentum_bearish"]
        and fifteen["momentum_bearish"]
        and (
            fifteen["rsi"] < 42
            or hourly["trend"] == "BAIXA"
        )
    )

    if protection:
        return "PROTEGER"

    if (
        daily["trend"] == "BAIXA"
        and four_hour["trend"] == "BAIXA"
    ):
        return "ALERTA_QUEDA"

    return "AGUARDAR"


# ==========================================================
# ANÁLISE COMPLETA
# ==========================================================

def analyze_asset(asset):
    symbol = asset.strip().upper() + "USDT"

    analysis = {}
    frames = {}

    for tf in TIMEFRAMES:
        print(f"Consultando {symbol} - {tf}")

        df = get_klines(symbol, tf)
        df = calculate_indicators(df)

        frames[tf] = df
        analysis[tf] = analyze_timeframe(df)

    opportunity, risk = calculate_scores(analysis)

    signal = generate_signal(
        analysis, opportunity, risk
    )

    support, resistance = support_resistance(frames["1h"])

    current = analysis["15m"]["price"]
    atr = analysis["1h"]["atr"]

    divergence = detect_divergence(frames["1h"])

    # Níveis ATR informativos, não ordens automáticas
    stop_reference = current - (2 * atr)
    target_1 = current + (2 * atr)
    target_2 = current + (3 * atr)

    return {
        "symbol": symbol,
        "price": current,
        "signal": signal,
        "opportunity": opportunity,
        "risk": risk,
        "support": support,
        "resistance": resistance,
        "stop_reference": stop_reference,
        "target_1": target_1,
        "target_2": target_2,
        "divergence": divergence,
        "analysis": analysis
    }


# ==========================================================
# RELATÓRIO
# ==========================================================

def format_report(result):
    a = result["analysis"]

    return f"""
ATIVO: {result['symbol']}
Preço: {result['price']:.6f}

SINAL: {result['signal']}

OPORTUNIDADE: {result['opportunity']}/100
RISCO: {result['risk']}/100

TENDÊNCIAS:
1D: {a['1d']['trend']}
4H: {a['4h']['trend']}
1H: {a['1h']['trend']}
15M: {a['15m']['trend']}

RSI 15M: {a['15m']['rsi']:.1f}
ADX 1H: {a['1h']['adx']:.1f}
Volume relativo 15M: {a['15m']['volume_ratio']:.2f}x
Compras agressoras 15M: {a['15m']['buy_ratio'] * 100:.1f}%

SUPORTE 1H: {result['support']:.6f}
RESISTÊNCIA 1H: {result['resistance']:.6f}

REFERÊNCIAS ATR:
Stop: {result['stop_reference']:.6f}
Alvo 1: {result['target_1']:.6f}
Alvo 2: {result['target_2']:.6f}

DIVERGÊNCIA:
{result['divergence']}

Os níveis são referências técnicas, não ordens automáticas.
"""


# ==========================================================
# EXECUÇÃO
# ==========================================================

def main():
    state = load_state()

    print("=" * 55)
    print("TRADE RAPIDO SPOT V4")
    print("Análise multi-timeframe - Spot sem alavancagem")
    print("=" * 55)

    for asset in ASSETS:
        asset = asset.strip().upper()

        if not asset:
            continue

        try:
            result = analyze_asset(asset)
            report = format_report(result)

            print(report)

            symbol = result["symbol"]
            new_signal = result["signal"]

            previous = state.get(symbol, {}).get("signal")

            # Notifica apenas quando o sinal muda para um
            # estado relevante, evitando alertas repetidos.
            relevant = [
                "LONG",
                "PROTEGER",
                "ALERTA_QUEDA"
            ]

            if new_signal in relevant and new_signal != previous:
                notify(
                    f"Trade Rapido V4 - {symbol}",
                    report,
                    "high" if new_signal in [
                        "PROTEGER", "ALERTA_QUEDA"
                    ] else "default"
                )

            state[symbol] = {
                "signal": new_signal,
                "opportunity": result["opportunity"],
                "risk": result["risk"],
                "price": result["price"],
                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

        except Exception as e:
            print(f"ERRO em {asset}: {e}")

    save_state(state)

    print("\nAnálise V4 finalizada.")


if __name__ == "__main__":
    main()
