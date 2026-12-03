"""Trade Rapido Spot v3: 1h define a tendencia; 15m procura entradas.
Sem alavancagem, sem ordens automaticas e sem venda descoberta.
Instale: pip install pandas numpy requests
"""
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = 'https://data-api.binance.vision'
ASSETS = [x.strip().upper() for x in os.getenv('ALERT_ASSETS','BTC,ETH,SOL,AAVE,NEAR,XRP,DOGE,LINK').split(',') if x.strip()]
TOPIC = os.getenv('NTFY_TOPIC','').strip()
ADX_MIN = float(os.getenv('ADX_MIN','20'))
MIN_SCORE = int(os.getenv('MIN_SCORE','4'))
RSI_LONG_MAX = float(os.getenv('RSI_LONG_MAX','70'))
IMPULSE_ATR = float(os.getenv('IMPULSE_ATR','1.8'))
EMA21_DISTANCE_ATR = float(os.getenv('EMA21_DISTANCE_ATR','1.2'))
ATR_STOP, ATR_TARGET1, ATR_TARGET2 = 1.5, 1.5, 3.0
STATE = Path(__file__).with_name('state_v3.json')
POSITIONS = Path(__file__).with_name('positions.json')


def load_json(path, default):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError: return default
    except json.JSONDecodeError:
        print(f'Aviso: {path.name} invalido; usando estado vazio.')
        return default


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def klines(symbol, interval, limit=300):
    r = requests.get(f'{BASE}/api/v3/klines', params={'symbol':symbol,'interval':interval,'limit':limit}, timeout=25)
    r.raise_for_status()
    cols = ['open_time','open','high','low','close','volume','close_time','quote_volume','trades','taker_buy_base','taker_buy_quote','ignore']
    df = pd.DataFrame(r.json(), columns=cols)
    if df.empty: raise ValueError('Historico vazio retornado pela Binance')
    df['close_time'] = pd.to_numeric(df['close_time'])
    df = df[df.close_time < int(time.time()*1000)].copy()
    for c in ['open','high','low','close','volume']: df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['open','high','low','close','volume']).sort_values('close_time').drop_duplicates('close_time').reset_index(drop=True)
    if len(df) < 100: raise ValueError('Menos de 100 candles fechados')
    return df


def wilder(s, n=14):
    # Suavizacao exponencial de Wilder; inicializacao aproximada.
    return s.ewm(alpha=1/n, adjust=False, min_periods=n).mean()


def indicators(df):
    c,h,l,v = df.close,df.high,df.low,df.volume
    d=c.diff(); gain=wilder(d.clip(lower=0)); loss=wilder((-d).clip(lower=0))
    rs=gain/loss.replace(0,np.nan); rsi=100-100/(1+rs)
    rsi=rsi.mask((loss==0)&(gain>0),100).mask((loss==0)&(gain==0),50)
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=macd-macd.ewm(span=9,adjust=False).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=wilder(tr)
    up=h.diff(); down=-l.diff()
    pdm=up.where((up>down)&(up>0),0.0); mdm=down.where((down>up)&(down>0),0.0)
    pdi=100*wilder(pdm)/atr.replace(0,np.nan); mdi=100*wilder(mdm)/atr.replace(0,np.nan)
    dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan); adx=wilder(dx)
    return pd.DataFrame({'close':c,'high':h,'low':l,'volume':v,'rsi':rsi,'hist':hist,'atr':atr,'adx':adx,
        'ema9':c.ewm(span=9,adjust=False).mean(),'ema21':c.ewm(span=21,adjust=False).mean(),
        'ema50':c.ewm(span=50,adjust=False).mean(),'bbmid':c.rolling(20).mean(),
        'volavg':v.rolling(20).mean().shift(1)},index=df.index)


def market_bias(ind):
    x=ind.iloc[-1]
    fields=['close','ema9','ema21','ema50','adx']
    if not np.isfinite(x[fields].astype(float)).all() or x.adx < ADX_MIN: return 'NEUTRAL'
    if x.ema9>x.ema21>x.ema50 and x.close>x.ema21: return 'LONG'
    if x.ema9<x.ema21<x.ema50 and x.close<x.ema21: return 'SHORT'
    return 'NEUTRAL'


def signal_15m(df, ind):
    x, p = ind.iloc[-1], ind.iloc[-2]
    fields=['close','high','low','rsi','adx','atr','ema9','ema21','ema50','hist','bbmid','volume','volavg']
    if not np.isfinite(x[fields].astype(float)).all() or not np.isfinite(p[['rsi','hist']].astype(float)).all():
        raise ValueError('Indicadores 15m ainda sem valores validos')
    long_checks=[x.ema9>x.ema21>x.ema50, x.close>x.ema21,
        45<=x.rsi<=70 and x.rsi>p.rsi, x['hist']>0 and x['hist']>p['hist'],
        x.close>x.bbmid, x.volume>1.2*x.volavg]
    short_checks=[x.ema9<x.ema21<x.ema50, x.close<x.ema21,
        30<=x.rsi<=55 and x.rsi<p.rsi, x['hist']<0 and x['hist']<p['hist'],
        x.close<x.bbmid, x.volume>1.2*x.volavg]
    ls,ss=sum(long_checks),sum(short_checks); direction=None
    if x.adx>=ADX_MIN:
        if ls>=MIN_SCORE and ls>ss: direction='LONG'
        elif ss>=MIN_SCORE and ss>ls: direction='SHORT'
    atr=float(x.atr); rng=float(x.high-x.low); dist=float(x.close-x.ema21)
    blockers=[]
    if direction=='LONG':
        if x.rsi>=RSI_LONG_MAX: blockers.append(f'RSI esticado ({x.rsi:.1f})')
        if rng>IMPULSE_ATR*atr: blockers.append(f'candle explosivo ({rng/atr:.2f} ATR)')
        if dist>EMA21_DISTANCE_ATR*atr: blockers.append(f'preco distante da EMA21 ({dist/atr:.2f} ATR)')
    return {'direction':direction,'long_score':int(ls),'short_score':int(ss),'close':float(x.close),'atr':atr,
        'rsi':float(x.rsi),'adx':float(x.adx),'blockers':blockers,'range_atr':rng/atr,
        'ema_distance_atr':dist/atr,'candle_time':int(df.iloc[-1].close_time)}


def notify(title, msg):
    print(f'\n{title}\n{msg}\n')
    if TOPIC:
        r=requests.post(f'https://ntfy.sh/{TOPIC}',data=msg.encode(),headers={'Title':title,'Priority':'high','Tags':'chart_with_upwards_trend'},timeout=20)
        r.raise_for_status()


def position_pnl(asset, pos, price):
    entry=float(pos['entry']); qty=float(pos['qty'])
    return (f'Posicao Spot: {qty:g} {asset}\nEntrada media: {entry:.8g}\nPreco ref.: {price:.8g}\n'
            f'Resultado estimado: {(price/entry-1)*100:+.2f}% ({(price-entry)*qty:+.4g} USDT antes de taxas)')


def process_asset(asset, state, positions):
    symbol=asset+'USDT'
    df1=klines(symbol,'1h'); ind1=indicators(df1); bias=market_bias(ind1)
    t1=int(df1.iloc[-1].close_time)
    df15=klines(symbol,'15m'); ind15=indicators(df15); sig=signal_15m(df15,ind15)
    pos=positions.get(asset); key=f'{asset}_15m'; old=state.get(key,{})
    ct=sig['candle_time']
    if old.get('candle_time')==ct: return
    d=sig['direction']; action='NONE'; title=msg=None

    if pos:
        # Tendencia horaria SHORT = alerta principal de salida; SHORT 15m = aviso temprano.
        if bias=='SHORT':
            action='EXIT_1H'; title=f'AVALIAR SAIDA SPOT {asset}'
            msg='A tendencia principal de 1h virou SHORT.\n'+position_pnl(asset,pos,sig['close'])
        elif d=='SHORT':
            action='EARLY_WARNING_15M'; title=f'ALERTA DE ENFRAQUECIMENTO {asset}'
            msg=f'15m apontou SHORT; contexto 1h continua {bias}. Alerta antecipado, nao ordem de venda.\n'+position_pnl(asset,pos,sig['close'])
        elif bias=='LONG' and d=='LONG': action='HOLD_ALIGNED'
        else: action='HOLD_OR_NEUTRAL'
    else:
        # Unica condicao para compra: tendencia 1h LONG + sinal 15m LONG.
        if bias=='LONG' and d=='LONG':
            entry=sig['close']; atr=sig['atr']
            if sig['blockers']:
                action='WAIT_PULLBACK'; title=f'LONG - AGUARDAR PULLBACK {asset}'
                msg='Tendencia 1h e sinal 15m alinhados, mas entrada esticada.\nMotivos:\n- '+'\n- '.join(sig['blockers'])
            else:
                action='BUY_CANDIDATE'; title=f'LONG ALINHADO {asset} 15m'
                msg=('Tendencia 1h LONG + gatilho 15m LONG. Entrada candidata para avaliacao manual Spot.\n'
                     f'Preco ref.: {entry:.8g}\nStop ref.: {entry-ATR_STOP*atr:.8g}\n'
                     f'Alvo 1: {entry+ATR_TARGET1*atr:.8g}\nAlvo 2: {entry+ATR_TARGET2*atr:.8g}')
        elif bias=='SHORT' and d=='LONG':
            action='COUNTERTREND_BLOCK'; title=f'LONG BLOQUEADO - 1H SHORT {asset}'
            msg='O 15m apontou LONG contra a tendencia principal SHORT de 1h. Tratar como possivel repique; compra bloqueada pela estrategia.'
        elif bias=='LONG' and d=='SHORT':
            action='PULLBACK_WAIT'; title=f'15M SHORT - AGUARDAR {asset}'
            msg='A tendencia principal 1h continua LONG, mas o 15m aponta baixa. Aguardar; nao abrir Short no Spot.'
        elif bias=='NEUTRAL' and d=='LONG':
            action='NEUTRAL_BLOCK'; title=f'LONG BLOQUEADO - 1H NEUTRO {asset}'
            msg='O 15m apontou LONG, mas o 1h nao tem tendencia definida. Aguardar alinhamento.'
        else: action='NO_SETUP'

    if title and msg and action != old.get('action'):
        msg += (f'\n\nContexto 1h: {bias}\nSinal 15m: {d or "SEM SINAL"}'
                f'\nPontuacao 15m: {sig["long_score"]}/6 LONG, {sig["short_score"]}/6 SHORT'
                f'\nRSI 15m: {sig["rsi"]:.1f} | ADX 15m: {sig["adx"]:.1f}'
                f'\nDistancia EMA21: {sig["ema_distance_atr"]:.2f} ATR | Candle: {sig["range_atr"]:.2f} ATR'
                f'\nFechamento 1h UTC(ms): {t1} | Fechamento 15m UTC(ms): {ct}'
                '\nInformativo; decisao e execucao manuais.')
        notify(title,msg)
    state[key]={'action':action,'bias_1h':bias,'signal_15m':d,'candle_time':ct,'hour_candle_time':t1}


def main():
    state=load_json(STATE,{})
    positions=load_json(POSITIONS,{})
    for asset in ASSETS:
        try: process_asset(asset,state,positions)
        except requests.RequestException as e: print(f'Erro API {asset}: {type(e).__name__}: {e}')
        except Exception as e: print(f'Erro {asset}: {type(e).__name__}: {e}')
    save_json(STATE,state)

if __name__=='__main__': main()
