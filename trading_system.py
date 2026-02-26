import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
import logging
import sys

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('trading_system.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

import tkinter as tk
from tkinter import ttk, messagebox
from tkcalendar import DateEntry

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFE

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.dates as mdates

import threading
import time
import json
import os
import itertools


# =============================================================================
# CONFIG
# =============================================================================

class Config:
    """Global konfigürasyon — 3-İndikatör VERSION (MACD + Diverjans + MFI)"""

    MODE_PRESETS = {
        'SCALPING': {
            'FORWARD_PERIODS': 10,
            'PROFIT_THRESHOLD': 0.002,
            'MIN_CONFIDENCE': 0.65,
            'STOP_LOSS_PCT': 0.003,
            'TAKE_PROFIT_PCT': 0.006,
            'POSITION_RISK_PCT': 0.005,
            'MAX_TRADES_PER_DAY': 15,
            'MIN_BARS_BETWEEN_TRADES': 3
        },
        'DAY_TRADING': {
            'FORWARD_PERIODS': 20,
            'PROFIT_THRESHOLD': 0.004,
            'MIN_CONFIDENCE': 0.60,
            'STOP_LOSS_PCT': 0.005,
            'TAKE_PROFIT_PCT': 0.012,
            'POSITION_RISK_PCT': 0.008,
            'MAX_TRADES_PER_DAY': 8,
            'MIN_BARS_BETWEEN_TRADES': 5
        },
        'SWING': {
            'FORWARD_PERIODS': 40,
            'PROFIT_THRESHOLD': 0.008,
            'MIN_CONFIDENCE': 0.55,
            'STOP_LOSS_PCT': 0.012,
            'TAKE_PROFIT_PCT': 0.030,
            'POSITION_RISK_PCT': 0.015,
            'MAX_TRADES_PER_DAY': 3,
            'MIN_BARS_BETWEEN_TRADES': 20
        }
    }

    def __init__(self, mode="DAY_TRADING"):
        self.TRADING_MODE      = mode
        self.USE_ADAPTIVE_STOPS = True
        self.MAX_CAPITAL_USE   = 0.95
        self.PAPER_TRADING     = False

        # WeightedSignalScorer eşiği [0–1]
        # 0.35 → 9 üzerinden ~3.15 puan gerekiyor
        self.MIN_INDICATOR_SCORE = 0.35

        # Diverjans lookback (bar)
        self.DIV_LOOKBACK = 20

        self.USE_ADAPTIVE_THRESHOLD      = True
        self.ADAPTIVE_THRESHOLD_ATR_MULT = 1.0
        self.LABEL_MODE       = 'PERCENTILE'
        self.LABEL_PERCENTILE = 25

        self.USE_FEATURE_SELECTION = True
        self.MAX_FEATURES = 20

        self.MODEL_PRESET = 'CONSERVATIVE'
        self.MODEL_PRESETS = {
            'AGGRESSIVE':   {'n_estimators': 200, 'max_depth': 8,  'min_samples_split': 20, 'min_samples_leaf': 10},
            'BALANCED':     {'n_estimators': 150, 'max_depth': 5,  'min_samples_split': 40, 'min_samples_leaf': 20},
            'CONSERVATIVE': {'n_estimators': 100, 'max_depth': 3,  'min_samples_split': 80, 'min_samples_leaf': 40},
        }

        self.SLIPPAGE_ATR_RATIO  = 0.1
        self.WALK_FORWARD_WINDOW = 60
        self.WALK_FORWARD_STEP   = 20

        self.LOT_MODE         = 'RISK_PCT'
        self.FIXED_LOT        = 0.01
        self.MAX_LOT          = 1.0
        self.LIVE_RISK_PCT    = 0.01
        self.ATR_SL_MULTIPLIER = 1.5

        self.USE_BREAKEVEN           = True
        self.BREAKEVEN_TRIGGER_ATR   = 1.0
        self.BREAKEVEN_BUFFER_ATR    = 0.1
        self.USE_TRAILING_STOP       = True
        self.TRAILING_ACTIVATION_ATR = 2.0
        self.TRAILING_DISTANCE_ATR   = 1.0

        self.VOLATILITY_REGIMES = {
            'LOW':    {'sl_multiplier': 1.0, 'tp_multiplier': 2.0, 'threshold': 0.5},
            'MEDIUM': {'sl_multiplier': 1.5, 'tp_multiplier': 3.0, 'threshold': 1.5},
            'HIGH':   {'sl_multiplier': 2.5, 'tp_multiplier': 5.0, 'threshold': float('inf')}
        }

        self.TRADING_SESSIONS = {
            'TOKYO':             {'start': 0,  'end': 9},
            'LONDON':            {'start': 7,  'end': 16},
            'NEW_YORK':          {'start': 12, 'end': 21},
            'OVERLAP_LONDON_NY': {'start': 12, 'end': 16}
        }
        self.USE_SESSION_FILTER  = False
        self.ALLOWED_SESSIONS    = ['LONDON', 'NEW_YORK', 'OVERLAP_LONDON_NY']

        self.set_mode(mode)

    def set_mode(self, mode):
        if mode not in self.MODE_PRESETS:
            mode = "DAY_TRADING"
        self.TRADING_MODE = mode
        for k, v in self.MODE_PRESETS[mode].items():
            setattr(self, k, v)


# =============================================================================
# TIMEFRAME UTILITY
# =============================================================================

TIMEFRAME_PRIORITY = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']

# ── İndikatör ağırlıkları ──────────────────────────────────────────────────
# MACD (w=3)  Trend + Momentum tek pakette
# Diverjans   (w=4)  Tek gerçek öncü (leading) sinyal
# MFI/Volume  (w=2)  Hacim onayı
# Toplam MAX  = 9
INDICATOR_WEIGHTS  = {'macd': 3, 'divergence': 4, 'mfi_volume': 2}
INDICATOR_MAX_SCORE = sum(INDICATOR_WEIGHTS.values())   # 9


def get_base_timeframe(data_dict: Dict[str, pd.DataFrame]) -> Optional[str]:
    for tf in TIMEFRAME_PRIORITY:
        if tf in data_dict:
            return tf
    return None

def timeframe_to_minutes(tf: str) -> int:
    mapping = {
        'M1': 1, 'M5': 5, 'M15': 15, 'M30': 30,
        'H1': 60, 'H4': 240, 'D1': 1440, 'W1': 10080
    }
    return mapping.get(tf, 5)


# =============================================================================
# TECHNICAL INDICATORS  (v7 — Sadece MACD + MFI/Volume + Diverjans)
# =============================================================================

class TechnicalIndicators:
    """
    Aktif indikatörler:
      1. MACD  (w=3)  — macd, macd_signal, macd_hist, macd_hist_slope,
                         macd_cross, macd_zero_cross
      2. MFI   (w=2)  — mfi, mfi_overbought, mfi_oversold, volume_ratio
      3. Diverjans (w=4) — div_bull_*/div_bear_* (MACD-hist + MFI + RSI üç kaynak)
                           div_bull_score, div_bear_score, div_net,
                           div_bull_strength, div_bear_strength

    ATR — SL/TP hesabı için yardımcı; trading sinyali üretmez.
    RSI — yalnızca diverjans kaynağı olarak hesaplanır, doğrudan feature değil.
    """

    @staticmethod
    def calculate_all(df: pd.DataFrame, div_lookback: int = 20) -> pd.DataFrame:
        df = df.copy()
        if len(df) < 50:
            raise ValueError(f"Yetersiz veri: {len(df)} bar")

        # ── ATR (yardımcı — SL/TP için) ─────────────────────────────────────
        hl  = df['high'] - df['low']
        hc  = np.abs(df['high'] - df['close'].shift())
        lc  = np.abs(df['low']  - df['close'].shift())
        tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        df['atr']     = tr.rolling(14).mean()
        df['atr_pct'] = df['atr'] / df['close'] * 100

        # ── 1. MACD  (w=3) ───────────────────────────────────────────────────
        exp12 = df['close'].ewm(span=12, adjust=False).mean()
        exp26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd']        = exp12 - exp26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist']   = df['macd'] - df['macd_signal']

        # Histogram ivmesi (son 3 barda eğim)
        df['macd_hist_slope'] = df['macd_hist'].diff(3)

        # Sinyal kesişimi: +1 golden cross, -1 death cross, 0 yok
        bull_cross = (df['macd'] > df['macd_signal']) & \
                     (df['macd'].shift(1) <= df['macd_signal'].shift(1))
        bear_cross = (df['macd'] < df['macd_signal']) & \
                     (df['macd'].shift(1) >= df['macd_signal'].shift(1))
        df['macd_cross'] = bull_cross.astype(int) - bear_cross.astype(int)

        # Sıfır çizgisi geçişi
        bull_zero = (df['macd'] > 0) & (df['macd'].shift(1) <= 0)
        bear_zero = (df['macd'] < 0) & (df['macd'].shift(1) >= 0)
        df['macd_zero_cross'] = bull_zero.astype(int) - bear_zero.astype(int)

        # ── 2. MFI / Volume  (w=2) ──────────────────────────────────────────
        tp  = (df['high'] + df['low'] + df['close']) / 3
        rmf = tp * df['volume']
        tp_up  = tp > tp.shift(1)
        pos_mf = rmf.where(tp_up,  0.0).rolling(14).sum()
        neg_mf = rmf.where(~tp_up, 0.0).rolling(14).sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            mfr       = pos_mf / neg_mf.replace(0, np.nan)
            df['mfi'] = 100 - (100 / (1 + mfr))

        df['mfi_overbought'] = (df['mfi'] > 80).astype(int)
        df['mfi_oversold']   = (df['mfi'] < 20).astype(int)

        has_vol = df['volume'].sum() > 0 and (df['volume'] > 0).mean() > 0.5
        if has_vol:
            vol_sma            = df['volume'].rolling(20).mean().replace(0, np.nan)
            df['volume_ratio'] = (df['volume'] / vol_sma).clip(0.01, 10.0)
        else:
            df['volume_ratio'] = 1.0

        # ── 3. Diverjans  (w=4) ─────────────────────────────────────────────
        # RSI — yalnızca diverjans kaynağı (doğrudan feature değil)
        delta = df['close'].diff()
        gain  = delta.where(delta > 0, 0).rolling(14).mean()
        loss  = (-delta).where(delta < 0, 0).rolling(14).mean()
        with np.errstate(divide='ignore', invalid='ignore'):
            df['_rsi'] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

        # Lookback penceresi içindeki değişimler
        lb            = div_lookback
        price_chg     = df['close'].diff(lb)
        macd_hist_chg = df['macd_hist'].diff(lb)
        mfi_chg       = df['mfi'].diff(lb)
        rsi_chg       = df['_rsi'].diff(lb)

        # Bullish diverjans: fiyat ↓, indikatör ↑
        df['div_bull_macd'] = ((price_chg < 0) & (macd_hist_chg > 0)).astype(int)
        df['div_bull_mfi']  = ((price_chg < 0) & (mfi_chg        > 0)).astype(int)
        df['div_bull_rsi']  = ((price_chg < 0) & (rsi_chg        > 0)).astype(int)

        # Bearish diverjans: fiyat ↑, indikatör ↓
        df['div_bear_macd'] = ((price_chg > 0) & (macd_hist_chg < 0)).astype(int)
        df['div_bear_mfi']  = ((price_chg > 0) & (mfi_chg        < 0)).astype(int)
        df['div_bear_rsi']  = ((price_chg > 0) & (rsi_chg        < 0)).astype(int)

        # Kaç indikatör aynı yönde diverjans veriyor? (0–3)
        df['div_bull_score'] = (df['div_bull_macd'] +
                                df['div_bull_mfi']  +
                                df['div_bull_rsi'])
        df['div_bear_score'] = (df['div_bear_macd'] +
                                df['div_bear_mfi']  +
                                df['div_bear_rsi'])
        df['div_net']        = df['div_bull_score'] - df['div_bear_score']  # -3..+3

        # Diverjans gücü — normalize fiyat/indikatör ıraksama büyüklüğü
        def _std_safe(s, w):
            return s.rolling(w).std().replace(0, np.nan)

        n_price = price_chg     / _std_safe(df['close'],     lb)
        n_macd  = macd_hist_chg / _std_safe(df['macd_hist'], lb)
        n_mfi   = mfi_chg       / _std_safe(df['mfi'],       lb)
        n_rsi   = rsi_chg       / _std_safe(df['_rsi'],      lb)

        df['div_bull_strength'] = ((-n_price) + (n_macd + n_mfi + n_rsi)
                                   ).clip(0).fillna(0)
        df['div_bear_strength'] = (n_price + (-n_macd - n_mfi - n_rsi)
                                   ).clip(0).fillna(0)

        # İç RSI sütununu kaldır (feature listesine girmesin)
        df.drop(columns=['_rsi'], inplace=True)

        df = df.replace([np.inf, -np.inf], np.nan)
        return df


# =============================================================================
# WEIGHTED SIGNAL SCORER
# =============================================================================

class WeightedSignalScorer:
    """
    RF tahminini 3 ağırlıklı indikatörle ikinci aşama filtresiyle doğrular.

    Maksimum ham puan:
        MACD (w=3) + Divergence (w=4) + MFI/Volume (w=2) = 9

    Normalize toplam puan [0, 1]:
        0.0  → hiçbir indikatör onaylamıyor
        1.0  → tüm indikatörler tam onaylıyor

    Kullanım:
        scorer = WeightedSignalScorer()
        confirmed, score, detail = scorer.is_confirmed(row, signal, threshold=0.35)
    """

    W = INDICATOR_WEIGHTS      # {'macd': 3, 'divergence': 4, 'mfi_volume': 2}
    M = INDICATOR_MAX_SCORE    # 9

    # ── MACD skoru (0–3 ham puan) ──────────────────────────────────────────

    def _macd_score(self, row: pd.Series, buy: bool) -> float:
        hist  = row.get('macd_hist',       0)
        slope = row.get('macd_hist_slope', 0)
        cross = row.get('macd_cross',      0)
        zero  = row.get('macd_zero_cross', 0)

        pts = 0
        if buy:
            if hist  > 0: pts += 1
            if slope > 0: pts += 1
            if cross > 0 or zero > 0: pts += 1
        else:
            if hist  < 0: pts += 1
            if slope < 0: pts += 1
            if cross < 0 or zero < 0: pts += 1

        # normalize [0,1] × ağırlık
        return (pts / 3) * self.W['macd']

    # ── Diverjans skoru (0–4 ağırlıklı puan) ───────────────────────────────

    def _divergence_score(self, row: pd.Series, buy: bool) -> float:
        if buy:
            cnt = row.get('div_bull_score',    0)   # 0-3
            strength = row.get('div_bull_strength', 0)
        else:
            cnt = row.get('div_bear_score',    0)
            strength = row.get('div_bear_strength', 0)

        # Kaç indikatör onayladı → normalize [0,1]
        base = min(cnt, 3) / 3

        # Güç bonusu: strength > 0 → küçük ek puan (max +0.2)
        bonus = min(strength / (strength + 1), 0.2) if strength > 0 else 0.0

        return min(base + bonus, 1.0) * self.W['divergence']

    # ── MFI / Volume skoru (0–2 ham puan) ──────────────────────────────────

    def _mfi_volume_score(self, row: pd.Series, buy: bool) -> float:
        ob      = row.get('mfi_overbought', 0)
        os_     = row.get('mfi_oversold',   0)
        vol_rat = row.get('volume_ratio',   1.0)

        pts = 0
        if buy:
            if os_    == 1:  pts += 1          # aşırı satım → dönüş olası
            if vol_rat > 1.2: pts += 1         # hacim artışı onaylıyor
        else:
            if ob     == 1:  pts += 1          # aşırı alım → dönüş olası
            if vol_rat > 1.2: pts += 1

        return (pts / 2) * self.W['mfi_volume']

    # ── Ana API ─────────────────────────────────────────────────────────────

    def score(self, row: pd.Series, signal: int) -> Tuple[float, Dict[str, float]]:
        """
        Returns
        -------
        total_norm : float  — normalize toplam [0, 1]
        detail     : dict   — her indikatörün katkısı
        """
        buy = (signal == 1)

        macd_w = self._macd_score(row, buy)
        div_w  = self._divergence_score(row, buy)
        mfi_w  = self._mfi_volume_score(row, buy)

        total      = macd_w + div_w + mfi_w
        total_norm = total / self.M

        return total_norm, {
            'macd':       round(macd_w,     3),
            'divergence': round(div_w,      3),
            'mfi_volume': round(mfi_w,      3),
            'total_norm': round(total_norm, 3),
        }

    def is_confirmed(self, row: pd.Series, signal: int,
                     threshold: float = 0.35) -> Tuple[bool, float, Dict]:
        """
        İki aşamalı filtre:
          1. RF → confidence >= MIN_CONFIDENCE
          2. WeightedSignalScorer → score >= threshold  (bu fonksiyon)

        Parameters
        ----------
        row       : pd.Series — son barın indikatör değerleri
        signal    : int       — +1 BUY | -1 SELL
        threshold : float     — minimum normalize puan (default 0.35)

        Returns
        -------
        confirmed : bool
        score     : float
        detail    : dict
        """
        norm, detail = self.score(row, signal)
        return norm >= threshold, norm, detail


# =============================================================================
# MT5 DATA FETCHER
# =============================================================================

class MT5DataFetcher:

    def __init__(self):
        self.connected = False

    def connect(self):
        if not mt5.initialize():
            return False, "MT5 başlatılamadı!"
        self.connected = True
        account_info = mt5.account_info()
        if account_info:
            return True, f"Bağlantı başarılı! Hesap: {account_info.login}"
        return True, "Bağlantı başarılı!"

    def disconnect(self):
        mt5.shutdown()
        self.connected = False

    def get_available_symbols(self):
        if not self.connected:
            return []
        symbols     = mt5.symbols_get()
        forex_pairs = []
        crypto      = []
        metals      = []
        indices     = []
        others      = []
        major_forex = ['EUR', 'GBP', 'USD', 'JPY', 'AUD', 'NZD', 'CAD', 'CHF']
        metals_list = ['GOLD', 'SILVER', 'XAU', 'XAG', 'XAUUSD', 'XAGUSD']
        crypto_list = ['BTC', 'ETH', 'LTC', 'XRP', 'DOGE']
        for s in symbols:
            if not s.visible:
                continue
            name = s.name.upper()
            if any(m in name for m in metals_list):
                metals.append(s.name)
            elif any(c in name for c in crypto_list):
                crypto.append(s.name)
            elif any(p in name for p in major_forex) and len(name) <= 10:
                forex_pairs.append(s.name)
            elif any(i in name for i in ['US30', 'US500', 'NAS100', 'GER30', 'UK100']):
                indices.append(s.name)
            else:
                others.append(s.name)
        return {
            'forex':   sorted(forex_pairs),
            'crypto':  sorted(crypto),
            'metals':  sorted(metals),
            'indices': sorted(indices),
            'others':  sorted(others),
            'all':     sorted([s.name for s in symbols if s.visible])
        }

    def try_symbol_formats(self, base_symbol: str) -> str:
        if not self.connected:
            return base_symbol
        formats    = [base_symbol, base_symbol + 'm', base_symbol + '.pro',
                      base_symbol + '.', base_symbol + 'i', base_symbol.lower()]
        all_symbols = [s.name for s in mt5.symbols_get()]
        for fmt in formats:
            if fmt in all_symbols:
                return fmt
        return base_symbol

    def fetch_data(self, symbol: str, timeframe: int,
                   start_date: datetime, end_date: datetime) -> pd.DataFrame:
        if not self.connected:
            raise Exception("MT5 bağlı değil!")
        rates = mt5.copy_rates_range(symbol, timeframe, start_date, end_date)
        if rates is None or len(rates) == 0:
            raise Exception(f"Veri alınamadı! Sembol: {symbol}")
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        df.rename(columns={'tick_volume': 'volume'}, inplace=True)
        return df[['open', 'high', 'low', 'close', 'volume']]

    def fetch_all_timeframes(self, symbol: str, start_date: datetime,
                             end_date: datetime, log_callback=None,
                             mode="DAY_TRADING",
                             progress_callback=None) -> Dict[str, pd.DataFrame]:
        def log(msg):
            if log_callback: log_callback(msg)
            else:            print(msg)

        actual_symbol = self.try_symbol_formats(symbol)

        if mode == "SCALPING":
            timeframes = {'H1': mt5.TIMEFRAME_H1, 'M15': mt5.TIMEFRAME_M15,
                          'M5': mt5.TIMEFRAME_M5,  'M1':  mt5.TIMEFRAME_M1}
        elif mode == "DAY_TRADING":
            timeframes = {'H4': mt5.TIMEFRAME_H4, 'H1': mt5.TIMEFRAME_H1,
                          'M15': mt5.TIMEFRAME_M15, 'M5': mt5.TIMEFRAME_M5}
        else:
            timeframes = {'D1': mt5.TIMEFRAME_D1, 'H4': mt5.TIMEFRAME_H4,
                          'H1': mt5.TIMEFRAME_H1, 'M15': mt5.TIMEFRAME_M15}

        data      = {}
        total_tf  = len(timeframes)
        for tf_idx, (name, tf) in enumerate(timeframes.items(), 1):
            try:
                if progress_callback:
                    progress_callback(name, tf_idx, total_tf)
                log(f"   {name} verisi çekiliyor...")
                df = self.fetch_data(actual_symbol, tf, start_date, end_date)
                if len(df) == 0:
                    log(f"   ⚠️  {name}: Veri yok")
                    continue
                data[name] = df
                log(f"   ✅ {name}: {len(df)} bar")
            except Exception as e:
                log(f"   ❌ {name}: {str(e)}")

        if len(data) == 0:
            raise Exception("Hiç veri alınamadı!")
        return data


# =============================================================================
# ML MODEL
# =============================================================================

class MLModel:

    # Feature listesi — yalnızca 3 indikatörden türetilmiş
    FEATURE_COLS = [
        # ── MACD (w=3) ──────────────────────────────────────────────────────
        'macd',            # MACD çizgisi
        'macd_signal',     # Sinyal çizgisi
        'macd_hist',       # Histogram (momentum gücü)
        'macd_hist_slope', # Histogram eğimi (ivme)
        'macd_cross',      # Kesişim: +1/-1/0
        'macd_zero_cross', # Sıfır geçişi: +1/-1/0
        # ── MFI / Volume (w=2) ──────────────────────────────────────────────
        'mfi',             # Money Flow Index (0-100)
        'mfi_overbought',  # MFI > 80
        'mfi_oversold',    # MFI < 20
        'volume_ratio',    # Hacim / 20-bar ort.
        # ── Diverjans (w=4) ─────────────────────────────────────────────────
        'div_bull_macd',   # Bullish div — MACD kaynaklı
        'div_bull_mfi',    # Bullish div — MFI kaynaklı
        'div_bull_rsi',    # Bullish div — RSI kaynaklı
        'div_bear_macd',   # Bearish div — MACD kaynaklı
        'div_bear_mfi',    # Bearish div — MFI kaynaklı
        'div_bear_rsi',    # Bearish div — RSI kaynaklı
        'div_bull_score',  # Kaç indikatör bull div veriyor (0-3)
        'div_bear_score',  # Kaç indikatör bear div veriyor (0-3)
        'div_net',         # Bull - Bear net skor (-3..+3)
        'div_bull_strength', # Normalize bull div büyüklüğü
        'div_bear_strength', # Normalize bear div büyüklüğü
        # ── Kontekst (SL/TP için de kullanılır) ─────────────────────────────
        'atr_pct',
    ]

    def __init__(self, config: Config = None):
        self.config = config or Config()
        preset      = self.config.MODEL_PRESETS.get(
            self.config.MODEL_PRESET,
            self.config.MODEL_PRESETS['BALANCED']
        )
        self.model = RandomForestClassifier(
            n_estimators     = preset['n_estimators'],
            max_depth        = preset['max_depth'],
            min_samples_split= preset['min_samples_split'],
            min_samples_leaf = preset['min_samples_leaf'],
            max_features     = 'sqrt',
            class_weight     = 'balanced',
            random_state     = 42,
            n_jobs           = -1
        )
        self.scaler            = StandardScaler()
        self.trained           = False
        self.feature_names     = list(self.FEATURE_COLS)
        self.selected_features = []
        self.rfe_selector      = None
        self.model_preset_used = self.config.MODEL_PRESET

    def prepare_features(self, data_dict: Dict[str, pd.DataFrame],
                         log_callback=None) -> pd.DataFrame:
        def log(msg):
            if log_callback: log_callback(msg)

        base_tf    = get_base_timeframe(data_dict)
        if not base_tf:
            raise ValueError("Hiçbir timeframe bulunamadı!")

        base_df    = data_dict[base_tf].copy()
        base_index = base_df.index
        all_features = []

        for tf_name, df in data_dict.items():
            div_lb = getattr(self.config, 'DIV_LOOKBACK', 20)
            df = TechnicalIndicators.calculate_all(df, div_lookback=div_lb)

            has_vol = df['volume'].sum() > 0 and (df['volume'] > 0).mean() > 0.5
            if not has_vol:
                log(f"   ⚠️  {tf_name}: Tick volume yok → volume_ratio=1.0")

            existing_cols = [c for c in self.FEATURE_COLS if c in df.columns]
            features      = df[existing_cols].copy()

            if tf_name != base_tf:
                features = features.reindex(base_index, method='ffill')

            features.columns = [f'{tf_name}_{col}' for col in features.columns]
            all_features.append(features)

        combined = pd.concat(all_features, axis=1)
        combined = combined.reindex(sorted(combined.columns), axis=1)
        combined = combined.ffill()
        if combined.isna().sum().sum() > 0:
            combined = combined.dropna()

        self.feature_names = list(combined.columns)
        return combined

    def select_features(self, X: pd.DataFrame, y: pd.Series,
                        log_callback=None):
        def log(msg):
            if log_callback: log_callback(msg)
            else:            logger.info(msg)

        if not self.config.USE_FEATURE_SELECTION:
            self.selected_features = list(X.columns)
            return X

        n_features = min(self.config.MAX_FEATURES, X.shape[1])
        log(f"\n🔍 Feature Selection: {X.shape[1]} → {n_features} feature...")

        self.rfe_selector = RFE(
            estimator=RandomForestClassifier(n_estimators=50, max_depth=5,
                                             random_state=42, n_jobs=-1),
            n_features_to_select=n_features, step=0.2
        )
        X_scaled = self.scaler.fit_transform(X)
        self.rfe_selector.fit(X_scaled, y)
        self.selected_features = X.columns[self.rfe_selector.support_].tolist()

        importances = self.rfe_selector.estimator_.feature_importances_
        indices     = np.argsort(importances)[::-1]
        log(f"✅ Seçilen feature ({len(self.selected_features)}):")
        for i, idx in enumerate(indices[:10]):
            fname = (self.selected_features[idx]
                     if idx < len(self.selected_features) else "N/A")
            log(f"   {i+1}. {fname}: {importances[idx]:.4f}")

        return X[self.selected_features]

    def create_labels(self, df: pd.DataFrame, log_callback=None) -> np.ndarray:
        def log(msg):
            if log_callback: log_callback(msg)
            print(msg)

        future_returns = df['close'].shift(-self.config.FORWARD_PERIODS) / df['close'] - 1
        mode           = self.config.LABEL_MODE
        log(f"\n   🏷️  LABEL MODE: {mode}")

        if mode == 'PERCENTILE':
            valid_returns = future_returns.dropna()
            pct           = self.config.LABEL_PERCENTILE
            upper_thresh  = np.percentile(valid_returns, 100 - pct)
            lower_thresh  = np.percentile(valid_returns, pct)
            log(f"\n   📊 PERCENTILE THRESHOLD:")
            log(f"      BUY  (P{100-pct}): {upper_thresh*100:.4f}%")
            log(f"      SELL (P{pct}):     {lower_thresh*100:.4f}%")
            buy_mask  = future_returns > upper_thresh
            sell_mask = future_returns < lower_thresh

        elif mode == 'ATR' and 'atr' in df.columns:
            atr_pct          = df['atr'] / df['close']
            effective_thresh = max(atr_pct.median() *
                                   self.config.ADAPTIVE_THRESHOLD_ATR_MULT, 0.0005)
            log(f"\n   🔧 ATR THRESHOLD: {effective_thresh*100:.4f}%")
            buy_mask  = future_returns >  effective_thresh
            sell_mask = future_returns < -effective_thresh

        else:
            log(f"\n   📏 FIXED THRESHOLD: {self.config.PROFIT_THRESHOLD*100:.3f}%")
            buy_mask  = future_returns >  self.config.PROFIT_THRESHOLD
            sell_mask = future_returns < -self.config.PROFIT_THRESHOLD

        n_total = len(future_returns.dropna())
        n_buy   = buy_mask.sum()
        n_sell  = sell_mask.sum()
        n_hold  = n_total - n_buy - n_sell
        log(f"\n   📊 SINYAL DAĞILIMI:")
        log(f"      BUY:  {n_buy:,} ({n_buy/n_total*100:.1f}%)")
        log(f"      SELL: {n_sell:,} ({n_sell/n_total*100:.1f}%)")
        log(f"      HOLD: {n_hold:,} ({n_hold/n_total*100:.1f}%)")

        self._effective_threshold_buy  = (upper_thresh  if mode == 'PERCENTILE'
                                          else self.config.PROFIT_THRESHOLD)
        self._effective_threshold_sell = (abs(lower_thresh) if mode == 'PERCENTILE'
                                          else self.config.PROFIT_THRESHOLD)
        return np.where(buy_mask, 1, np.where(sell_mask, -1, 0))

    def train(self, data_dict: Dict[str, pd.DataFrame],
              log_callback=None, progress_callback=None) -> Dict:
        def log(msg):
            if log_callback: log_callback(msg)
        def progress(val, detail=""):
            if progress_callback: progress_callback(val, detail)

        progress(15, "Feature'lar hesaplanıyor...")
        features = self.prepare_features(data_dict, log_callback=log_callback)

        progress(30, "Label'lar oluşturuluyor...")
        base_tf = get_base_timeframe(data_dict)
        df_base = data_dict[base_tf].copy()
        div_lb  = getattr(self.config, 'DIV_LOOKBACK', 20)
        df_base = TechnicalIndicators.calculate_all(df_base, div_lookback=div_lb)
        df_base = df_base.reindex(features.index)

        labels     = self.create_labels(df_base, log_callback=log_callback)
        labels     = pd.Series(labels, index=df_base.index).reindex(features.index)
        valid_mask = ~features.isna().any(axis=1) & ~labels.isna()
        features   = features[valid_mask]
        labels     = labels[valid_mask]

        trade_mask = labels != 0
        features   = features[trade_mask]
        labels     = labels[trade_mask]

        if len(features) < 100:
            raise ValueError(f"Yeterli veri yok! {len(features)} sample")

        progress(45, "Veri bölünüyor...")
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, shuffle=False)

        progress(48, "Feature selection...")
        X_train = self.select_features(X_train, y_train, log_callback=log_callback)
        X_test  = X_test[self.selected_features]

        progress(55, "Ölçekleniyor...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled  = self.scaler.transform(X_test)

        preset = self.config.MODEL_PRESETS.get(self.config.MODEL_PRESET, {})
        log(f"\n   🧠 MODEL: {self.config.MODEL_PRESET}")
        log(f"      max_depth={preset.get('max_depth')}, "
            f"min_leaf={preset.get('min_samples_leaf')}, "
            f"n_trees={preset.get('n_estimators')}")

        progress(58, "Cross-validation...")
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score
        tscv      = TimeSeriesSplit(n_splits=5)
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train,
                                    cv=tscv, scoring='accuracy', n_jobs=-1)
        cv_mean, cv_std = cv_scores.mean(), cv_scores.std()
        log(f"\n   📊 CROSS-VALIDATION (5-fold TimeSeries):")
        log(f"      Fold scores: {', '.join(f'{s:.3f}' for s in cv_scores)}")
        log(f"      Mean: {cv_mean:.4f} ± {cv_std:.4f}")
        if cv_std > 0.05:
            log(f"      ⚠️  CV varyansı yüksek!")

        progress(70, "RandomForest eğitiliyor...")
        self.model.fit(X_train_scaled, y_train)
        self.trained = True

        progress(85, "Metrikler...")
        train_score = self.model.score(X_train_scaled, y_train)
        test_score  = self.model.score(X_test_scaled,  y_test)
        score_gap   = train_score - test_score

        log(f"\n   📈 OVERFIT ANALİZİ:")
        log(f"      Train: {train_score:.4f} | Test: {test_score:.4f} | Gap: {score_gap:.4f}")
        if score_gap > 0.10:
            log(f"      ❌ OVERFIT! → CONSERVATIVE preset deneyin")
        elif score_gap > 0.05:
            log(f"      ⚠️  Hafif overfit. Gap={score_gap:.2%}")
        else:
            log(f"      ✅ İyi genelleştirme. Gap={score_gap:.2%}")

        progress(92, "Feature importance...")
        if log_callback and hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices     = np.argsort(importances)[::-1]
            feat_list   = self.selected_features or self.feature_names
            log(f"\n   🎯 TOP 10 ÖNEMLİ FEATURE:")
            for i in range(min(10, len(indices))):
                idx   = indices[i]
                fname = feat_list[idx] if idx < len(feat_list) else f"feature_{idx}"
                log(f"      {i+1}. {fname}: {importances[idx]:.4f}")

        progress(98, "Sonuçlar hazırlanıyor...")
        return {
            'train_accuracy':    train_score,
            'test_accuracy':     test_score,
            'score_gap':         score_gap,
            'cv_mean':           cv_mean,
            'cv_std':            cv_std,
            'total_samples':     len(labels),
            'buy_signals':       int(sum(labels == 1)),
            'sell_signals':      int(sum(labels == -1)),
            'selected_features': len(self.selected_features),
            'model_preset':      self.config.MODEL_PRESET
        }

    def predict(self, data_dict: Dict[str, pd.DataFrame]) -> Tuple[int, float]:
        if not self.trained:
            raise Exception("Model eğitilmemiş!")
        features = self.prepare_features(data_dict)
        if self.selected_features:
            features = features[self.selected_features]
        latest        = features.iloc[-1:].values
        latest_scaled = self.scaler.transform(latest)
        signal        = self.model.predict(latest_scaled)[0]
        probs         = self.model.predict_proba(latest_scaled)[0]
        confidence    = max(probs)
        return int(signal), float(confidence)

    def predict_batch(self, data_dict: Dict[str, pd.DataFrame],
                      progress_callback=None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        if not self.trained:
            raise Exception("Model eğitilmemiş!")
        if progress_callback:
            progress_callback(12, "Feature'lar hesaplanıyor (batch)...")
        features = self.prepare_features(data_dict)
        if self.selected_features:
            features = features[self.selected_features]
        if progress_callback:
            progress_callback(25, f"Tahminler hesaplanıyor ({len(features):,} bar)...")
        features_scaled = self.scaler.transform(features.values)
        signals         = self.model.predict(features_scaled)
        probas          = self.model.predict_proba(features_scaled)
        confidences     = probas.max(axis=1)
        if progress_callback:
            progress_callback(35, "Batch tahmin tamamlandı!")
        return features, signals.astype(int), confidences


# =============================================================================
# RISK MANAGER
# =============================================================================

class RiskManager:

    def __init__(self, config: Config = None):
        self.config              = config or Config()
        self.current_open_trades = 0
        self.atr_window          = []
        self.atr_lookback        = 50
        self.daily_trades        = 0
        self.last_trade_bar      = -999
        self.last_trade_time     = None
        self.current_day         = None
        self.daily_realized_pnl  = 0
        self.daily_floating_pnl  = 0

    def can_trade(self, current_time, current_bar_index) -> Tuple[bool, str]:
        if self.current_open_trades >= 1:
            return False, "Maksimum açık pozisyon"
        day = current_time.date() if hasattr(current_time, 'date') else current_time
        if self.current_day != day:
            self.current_day        = day
            self.daily_trades       = 0
            self.daily_realized_pnl = 0
            self.daily_floating_pnl = 0
        if self.daily_trades >= self.config.MAX_TRADES_PER_DAY:
            return False, f"Günlük trade limiti ({self.config.MAX_TRADES_PER_DAY})"
        bars_since_last = current_bar_index - self.last_trade_bar
        if bars_since_last < self.config.MIN_BARS_BETWEEN_TRADES:
            return False, f"Çok yakın trade ({bars_since_last} bar)"
        return True, "OK"

    def can_trade_live(self, current_time, mt5_open_count: int,
                       floating_pnl: float = 0) -> Tuple[bool, str]:
        self.current_open_trades = mt5_open_count
        if mt5_open_count >= 1:
            return False, "Açık pozisyon var (MT5)"
        day = current_time.date() if hasattr(current_time, 'date') else current_time
        if self.current_day != day:
            self.current_day        = day
            self.daily_trades       = 0
            self.daily_realized_pnl = 0
            self.daily_floating_pnl = 0
        if self.daily_trades >= self.config.MAX_TRADES_PER_DAY:
            return False, f"Günlük trade limiti ({self.config.MAX_TRADES_PER_DAY})"
        if hasattr(self, 'last_trade_time') and self.last_trade_time:
            elapsed          = (current_time - self.last_trade_time).total_seconds()
            cooldown_seconds = self.config.MIN_BARS_BETWEEN_TRADES * 60
            if elapsed < cooldown_seconds:
                return False, f"Cooldown: {cooldown_seconds - elapsed:.0f}s kaldı"
        total_pnl      = self.daily_realized_pnl + floating_pnl
        max_daily_loss = -self.config.MAX_CAPITAL_USE * 0.05
        if total_pnl < max_daily_loss:
            return False, (f"Günlük kayıp limiti aşıldı! "
                           f"(Realized: {self.daily_realized_pnl:.2f}, "
                           f"Floating: {floating_pnl:.2f})")
        return True, "OK"

    def update_trade_live(self, opened: bool = False, closed: bool = False,
                          pnl: float = 0):
        if opened:
            self.daily_trades    += 1
            self.last_trade_time  = datetime.now()
        elif closed:
            self.daily_realized_pnl += pnl
            self.current_open_trades = max(0, self.current_open_trades - 1)

    def update_trade(self, opened: bool = False, closed: bool = False,
                     bar_index: int = 0, pnl: float = 0):
        if opened:
            self.current_open_trades += 1
            self.daily_trades        += 1
            self.last_trade_bar       = bar_index
        elif closed:
            self.daily_realized_pnl  += pnl
            self.current_open_trades  = max(0, self.current_open_trades - 1)

    def detect_volatility_regime(self, current_atr: float) -> str:
        self.atr_window.append(current_atr)
        if len(self.atr_window) > self.atr_lookback:
            self.atr_window.pop(0)
        if len(self.atr_window) < 20:
            return 'MEDIUM'
        avg_atr   = np.mean(self.atr_window)
        if avg_atr == 0:
            return 'MEDIUM'
        atr_ratio = current_atr / avg_atr
        if atr_ratio < self.config.VOLATILITY_REGIMES['LOW']['threshold']:
            return 'LOW'
        elif atr_ratio < self.config.VOLATILITY_REGIMES['MEDIUM']['threshold']:
            return 'MEDIUM'
        else:
            return 'HIGH'

    def calculate_adaptive_stops(self, current_price: float, signal: int,
                                  atr: float,
                                  volatility_regime: str) -> Tuple[float, float]:
        if not self.config.USE_ADAPTIVE_STOPS or atr == 0:
            if signal == 1:
                return (current_price * (1 - self.config.STOP_LOSS_PCT),
                        current_price * (1 + self.config.TAKE_PROFIT_PCT))
            else:
                return (current_price * (1 + self.config.STOP_LOSS_PCT),
                        current_price * (1 - self.config.TAKE_PROFIT_PCT))

        rc  = self.config.VOLATILITY_REGIMES.get(
            volatility_regime, self.config.VOLATILITY_REGIMES['MEDIUM'])
        sl_dist = atr * rc['sl_multiplier']
        tp_dist = atr * rc['tp_multiplier']

        if signal == 1:
            return current_price - sl_dist, current_price + tp_dist
        else:
            return current_price + sl_dist, current_price - tp_dist

    def check_margin(self, symbol: str, volume: float, price: float,
                     order_type: int) -> Tuple[bool, float]:
        account_info = mt5.account_info()
        if not account_info:
            return False, 0
        margin_required = mt5.order_calc_margin(order_type, symbol, volume, price)
        if margin_required is None:
            return False, 0
        required_with_buffer = margin_required * 1.1
        if required_with_buffer > account_info.margin_free:
            max_lot = (account_info.margin_free / 1.1) / (margin_required / volume)
            volume  = max(0.01, np.floor(max_lot * 100) / 100)
            return False, volume
        return True, volume


# =============================================================================
# CONFIG MANAGER
# =============================================================================

class ConfigManager:

    def __init__(self, config_dir: str = "configs"):
        self.config_dir = config_dir
        if not os.path.exists(config_dir):
            os.makedirs(config_dir)
        self.configs     = {}
        self.master_file = os.path.join(config_dir, "master_config.json")
        self.load_master_config()

    def save_config(self, symbol: str, config_dict: Dict,
                    performance_metrics: Dict = None):
        config_data = {
            'symbol':     symbol,
            'saved_at':   datetime.now().isoformat(),
            'parameters': config_dict,
            'performance': performance_metrics or {},
            'version':    '7.0'
        }
        symbol_file = os.path.join(self.config_dir, f"{symbol}_config.json")
        with open(symbol_file, 'w') as f:
            json.dump(config_data, f, indent=2)
        self.configs[symbol] = config_data
        self.update_master_config(symbol, config_data)
        print(f"✅ {symbol} konfigürasyonu kaydedildi")

    def load_config(self, symbol: str) -> Optional[Dict]:
        if symbol in self.configs:
            return self.configs[symbol]
        symbol_file = os.path.join(self.config_dir, f"{symbol}_config.json")
        if not os.path.exists(symbol_file):
            print(f"⚠️  {symbol} için kayıt bulunamadı")
            return None
        with open(symbol_file, 'r') as f:
            config_data = json.load(f)
        self.configs[symbol] = config_data
        return config_data

    def update_master_config(self, symbol: str, config_data: Dict):
        master_config = {}
        if os.path.exists(self.master_file):
            with open(self.master_file, 'r') as f:
                master_config = json.load(f)
        master_config[symbol] = {
            'last_updated': config_data['saved_at'],
            'file':         f"{symbol}_config.json",
            'performance':  config_data.get('performance', {})
        }
        with open(self.master_file, 'w') as f:
            json.dump(master_config, f, indent=2)

    def load_master_config(self):
        if not os.path.exists(self.master_file):
            self.master_config = {}
            return
        with open(self.master_file, 'r') as f:
            self.master_config = json.load(f)

    def list_configs(self) -> List[str]:
        config_files = [f for f in os.listdir(self.config_dir)
                        if f.endswith('_config.json') and f != 'master_config.json']
        return [f.replace('_config.json', '') for f in config_files]


# =============================================================================
# PARAMETER OPTIMIZER
# =============================================================================

class ParameterOptimizer:

    def __init__(self, model: MLModel, data_dict: Dict[str, pd.DataFrame],
                 symbol: str):
        self.model     = model
        self.data_dict = data_dict
        self.symbol    = symbol

    def quick_optimize(self, log_callback=None, progress_callback=None) -> Dict:
        def log(msg):
            if log_callback: log_callback(msg)
            else:            print(msg)
        def progress(val, detail=""):
            if progress_callback: progress_callback(val, detail)

        base_tf    = get_base_timeframe(self.data_dict)
        df         = self.data_dict[base_tf]
        volatility = df['close'].pct_change().std() * 100

        log(f"\n{'='*60}")
        log(f"OPTİMİZASYON: {self.symbol}  |  Base TF: {base_tf}  |  Volatilite: {volatility:.3f}%")
        log(f"{'='*60}")

        if base_tf in ['M1', 'M5']:
            param_grid = {
                'PROFIT_THRESHOLD': [0.001, 0.002, 0.003],
                'FORWARD_PERIODS':  [5, 10, 15],
                'MIN_CONFIDENCE':   [0.65, 0.70],
                'MIN_INDICATOR_SCORE': [0.30, 0.35, 0.40]
            }
        elif base_tf == 'M15':
            param_grid = {
                'PROFIT_THRESHOLD': [0.002, 0.004, 0.005],
                'FORWARD_PERIODS':  [15, 20, 25],
                'MIN_CONFIDENCE':   [0.60, 0.65],
                'MIN_INDICATOR_SCORE': [0.30, 0.35]
            }
        else:
            if volatility < 0.8:
                param_grid = {
                    'PROFIT_THRESHOLD': [0.003, 0.004, 0.005],
                    'FORWARD_PERIODS':  [25, 30, 35],
                    'MIN_CONFIDENCE':   [0.60, 0.65],
                    'MIN_INDICATOR_SCORE': [0.30, 0.35]
                }
            elif volatility < 1.5:
                param_grid = {
                    'PROFIT_THRESHOLD': [0.005, 0.006, 0.007],
                    'FORWARD_PERIODS':  [30, 35, 40],
                    'MIN_CONFIDENCE':   [0.60, 0.65],
                    'MIN_INDICATOR_SCORE': [0.30, 0.35]
                }
            else:
                param_grid = {
                    'PROFIT_THRESHOLD': [0.006, 0.008, 0.010],
                    'FORWARD_PERIODS':  [30, 40, 50],
                    'MIN_CONFIDENCE':   [0.60, 0.65, 0.70],
                    'MIN_INDICATOR_SCORE': [0.30, 0.35, 0.40]
                }

        keys         = list(param_grid.keys())
        values       = list(param_grid.values())
        combinations = list(itertools.product(*values))
        log(f"Test edilecek kombinasyon: {len(combinations)}\n")

        best_score   = float('-inf')
        best_params  = None
        best_metrics = None

        for i, combo in enumerate(combinations, 1):
            pct = 5 + (i / len(combinations)) * 90
            progress(pct, f"Optimizasyon: {i}/{len(combinations)}")

            test_config = Config()
            params_dict = dict(zip(keys, combo))
            for k, v in params_dict.items():
                setattr(test_config, k, v)

            log(f"[{i}/{len(combinations)}] Test: {params_dict}")
            try:
                temp_model       = MLModel(test_config)
                metrics          = temp_model.train(self.data_dict)
                backtester       = Backtester(10000, test_config)
                backtest_results = backtester.run(self.data_dict, temp_model)

                if 'error' in backtest_results:
                    continue

                gap      = metrics['score_gap']
                pf       = backtest_results.get('profit_factor', 0)
                win_rate = backtest_results.get('win_rate', 0) / 100
                trades   = backtest_results.get('total_trades', 0)
                score    = pf * win_rate * max(0, 1 - gap) * min(1.0, trades / 20)

                log(f"   Gap:{gap*100:.1f}% PF:{pf:.2f} T:{trades} Skor:{score:.4f}")

                if score > best_score:
                    best_score   = score
                    best_params  = params_dict
                    best_metrics = backtest_results
                    log(f"   ⭐ YENİ EN İYİ!")
            except Exception as e:
                log(f"   ❌ Hata: {str(e)}")

        log(f"\n{'='*60}")
        log("✅ OPTİMİZASYON TAMAMLANDI")
        log(f"En iyi parametreler: {best_params}")
        log(f"{'='*60}")
        progress(98, "✅ Optimizasyon tamamlandı!")

        return {
            'best_params':  best_params,
            'best_score':   best_score,
            'best_metrics': best_metrics
        }


# =============================================================================
# BACKTESTER  (v7 — WeightedSignalScorer entegre)
# =============================================================================

class Backtester:

    def __init__(self, initial_capital: float = 10000, config: Config = None):
        self.config          = config or Config()
        self.initial_capital = initial_capital
        self.capital         = initial_capital
        self.positions       = []
        self.trades          = []
        self.equity_curve    = []
        self.risk_manager    = RiskManager(self.config)
        self.scorer          = WeightedSignalScorer()   # ← ağırlıklı doğrulayıcı

        if self.config.TRADING_MODE == "SCALPING":
            self.spread_pct     = 0.0002
            self.commission_pct = 0.00005
        elif self.config.TRADING_MODE == "DAY_TRADING":
            self.spread_pct     = 0.0001
            self.commission_pct = 0.00003
        else:
            self.spread_pct     = 0.0001
            self.commission_pct = 0.0

    def calculate_position_size(self, current_price: float, atr: float) -> float:
        risk_amount = self.capital * self.config.POSITION_RISK_PCT
        if atr > 0 and self.config.USE_ADAPTIVE_STOPS:
            regime   = self.risk_manager.detect_volatility_regime(atr)
            sl_mult  = self.config.VOLATILITY_REGIMES.get(
                regime, self.config.VOLATILITY_REGIMES['MEDIUM'])['sl_multiplier']
            sl_dist  = atr * sl_mult
            pos_val  = (risk_amount / (sl_dist / current_price)
                        if sl_dist > 0 else risk_amount / self.config.STOP_LOSS_PCT)
        else:
            pos_val  = risk_amount / self.config.STOP_LOSS_PCT
        max_pos = self.capital * self.config.MAX_CAPITAL_USE
        return min(pos_val, max_pos)

    def apply_slippage(self, price: float, atr: float, direction: int) -> float:
        return price + atr * self.config.SLIPPAGE_ATR_RATIO * direction

    def run(self, data_dict: Dict[str, pd.DataFrame],
            model: MLModel, progress_callback=None) -> Dict:

        def progress(val, detail=""):
            if progress_callback: progress_callback(val, detail)

        base_tf = get_base_timeframe(data_dict)
        if not base_tf:
            raise Exception("Hiçbir timeframe bulunamadı!")

        progress(5, "İndikatörler hesaplanıyor...")
        div_lb  = getattr(self.config, 'DIV_LOOKBACK', 20)
        df_base = data_dict[base_tf].copy()
        df_base = TechnicalIndicators.calculate_all(df_base, div_lookback=div_lb)

        progress(8, "Batch tahminler hesaplanıyor...")
        features_df, all_signals, all_confidences = model.predict_batch(
            data_dict, progress_callback=progress_callback)

        common_index      = df_base.index.intersection(features_df.index)
        signal_series     = pd.Series(0,   index=df_base.index, dtype=int)
        confidence_series = pd.Series(0.0, index=df_base.index)

        signal_series.loc[common_index] = pd.Series(
            all_signals, index=features_df.index).reindex(common_index, fill_value=0)
        confidence_series.loc[common_index] = pd.Series(
            all_confidences, index=features_df.index).reindex(common_index, fill_value=0.0)

        split_idx  = int(len(df_base) * 0.8)
        test_data  = df_base.iloc[split_idx:]
        total_bars = len(test_data) - self.config.FORWARD_PERIODS - 1
        last_pct   = 0

        self.equity_curve = []
        progress(40, f"Backtest simülasyonu: {total_bars:,} bar...")

        for i in range(total_bars):
            pct = 40 + (i / total_bars) * 55
            if pct - last_pct >= 2:
                progress(pct, f"Backtest: {i:,}/{total_bars:,} bar ({len(self.trades)} trade)")
                last_pct = pct

            current_bar   = test_data.iloc[i]
            current_price = current_bar['close']
            current_time  = test_data.index[i]
            atr           = current_bar['atr']

            signal     = int(signal_series.loc[current_time])
            confidence = float(confidence_series.loc[current_time])

            try:
                # ── Yeni pozisyon aç ──────────────────────────────────────
                if (signal != 0
                        and confidence >= self.config.MIN_CONFIDENCE
                        and len(self.positions) == 0):

                    # ── WeightedSignalScorer doğrulaması ──
                    confirmed, ind_score, score_detail = self.scorer.is_confirmed(
                        current_bar, signal,
                        threshold=self.config.MIN_INDICATOR_SCORE)

                    if not confirmed:
                        # Skor yetersiz — bu barı atla
                        pass
                    else:
                        can_trade, reason = self.risk_manager.can_trade(current_time, i)
                        if can_trade:
                            position_value    = self.calculate_position_size(current_price, atr)
                            volatility_regime = self.risk_manager.detect_volatility_regime(atr)
                            stop_loss, take_profit = self.risk_manager.calculate_adaptive_stops(
                                current_price, signal, atr, volatility_regime)
                            entry_price = self.apply_slippage(current_price, atr, signal)

                            if signal == 1:
                                sl_distance = (entry_price - stop_loss)   / entry_price * 100
                                tp_distance = (take_profit - entry_price) / entry_price * 100
                            else:
                                sl_distance = (stop_loss - entry_price)   / entry_price * 100
                                tp_distance = (entry_price - take_profit) / entry_price * 100

                            indicators = {
                                'macd':              current_bar.get('macd',             np.nan),
                                'macd_signal':       current_bar.get('macd_signal',      np.nan),
                                'macd_hist':         current_bar.get('macd_hist',        np.nan),
                                'macd_hist_slope':   current_bar.get('macd_hist_slope',  np.nan),
                                'macd_cross':        current_bar.get('macd_cross',       np.nan),
                                'mfi':               current_bar.get('mfi',              np.nan),
                                'mfi_overbought':    current_bar.get('mfi_overbought',   np.nan),
                                'mfi_oversold':      current_bar.get('mfi_oversold',     np.nan),
                                'volume_ratio':      current_bar.get('volume_ratio',     np.nan),
                                'div_bull_score':    current_bar.get('div_bull_score',   np.nan),
                                'div_bear_score':    current_bar.get('div_bear_score',   np.nan),
                                'div_net':           current_bar.get('div_net',          np.nan),
                                'atr_pct':           current_bar.get('atr_pct',          np.nan),
                                # Scorer detayı
                                'ind_score':         ind_score,
                                'ind_macd':          score_detail.get('macd',       0),
                                'ind_divergence':    score_detail.get('divergence', 0),
                                'ind_mfi_volume':    score_detail.get('mfi_volume', 0),
                            }

                            position = {
                                'entry_time':          current_time,
                                'entry_price':         entry_price,
                                'position_value':      position_value,
                                'signal':              signal,
                                'stop_loss':           stop_loss,
                                'take_profit':         take_profit,
                                'confidence':          confidence,
                                'ind_score':           ind_score,
                                'volatility_regime':   volatility_regime,
                                'atr':                 atr,
                                'sl_distance_pct':     sl_distance,
                                'tp_distance_pct':     tp_distance,
                                'indicators':          indicators,
                                'breakeven_activated': False,
                            }

                            self.positions.append(position)
                            self.risk_manager.update_trade(opened=True, bar_index=i)

                # ── Açık pozisyon yönetimi (BE + Trailing) ───────────────
                unrealized_pnl = 0

                for pos in self.positions[:]:
                    exit_price = self.apply_slippage(current_price, atr, -pos['signal'])

                    if pos['signal'] == 1:   # BUY
                        if self.config.USE_BREAKEVEN and not pos['breakeven_activated']:
                            trigger = pos['entry_price'] + atr * self.config.BREAKEVEN_TRIGGER_ATR
                            if current_price >= trigger:
                                new_sl = pos['entry_price'] + atr * self.config.BREAKEVEN_BUFFER_ATR
                                if new_sl > pos['stop_loss']:
                                    pos['stop_loss']         = new_sl
                                    pos['breakeven_activated'] = True

                        if self.config.USE_TRAILING_STOP:
                            activation = pos['entry_price'] + atr * self.config.TRAILING_ACTIVATION_ATR
                            if current_price >= activation:
                                trail_sl = current_price - atr * self.config.TRAILING_DISTANCE_ATR
                                if trail_sl > pos['stop_loss']:
                                    pos['stop_loss'] = trail_sl

                        unrealized_pnl += ((exit_price - pos['entry_price'])
                                           / pos['entry_price'] * pos['position_value'])

                        if current_price <= pos['stop_loss']:
                            reason = 'BE' if pos['breakeven_activated'] else 'SL'
                            self._close_position(pos, exit_price, current_time, reason)
                        elif current_price >= pos['take_profit']:
                            self._close_position(pos, exit_price, current_time, 'TP')

                    else:   # SELL
                        if self.config.USE_BREAKEVEN and not pos['breakeven_activated']:
                            trigger = pos['entry_price'] - atr * self.config.BREAKEVEN_TRIGGER_ATR
                            if current_price <= trigger:
                                new_sl = pos['entry_price'] - atr * self.config.BREAKEVEN_BUFFER_ATR
                                if new_sl < pos['stop_loss']:
                                    pos['stop_loss']         = new_sl
                                    pos['breakeven_activated'] = True

                        if self.config.USE_TRAILING_STOP:
                            activation = pos['entry_price'] - atr * self.config.TRAILING_ACTIVATION_ATR
                            if current_price <= activation:
                                trail_sl = current_price + atr * self.config.TRAILING_DISTANCE_ATR
                                if trail_sl < pos['stop_loss']:
                                    pos['stop_loss'] = trail_sl

                        unrealized_pnl += ((pos['entry_price'] - exit_price)
                                           / pos['entry_price'] * pos['position_value'])

                        if current_price >= pos['stop_loss']:
                            reason = 'BE' if pos['breakeven_activated'] else 'SL'
                            self._close_position(pos, exit_price, current_time, reason)
                        elif current_price <= pos['take_profit']:
                            self._close_position(pos, exit_price, current_time, 'TP')

                self.equity_curve.append({
                    'time':            current_time,
                    'equity':          self.capital + unrealized_pnl,
                    'realized_equity': self.capital,
                    'unrealized_pnl':  unrealized_pnl,
                    'price':           current_price
                })

            except Exception:
                continue

        # Kalan pozisyonları kapat
        if self.positions:
            final_bar   = test_data.iloc[-1]
            final_price = final_bar['close']
            final_time  = test_data.index[-1]
            for pos in self.positions[:]:
                self._close_position(pos, final_price, final_time, 'END')

        if len(self.trades) == 0:
            return {'error': 'Hiç trade açılmadı!'}

        progress(96, "Metrikler hesaplanıyor...")
        return self._calculate_metrics()

    def _close_position(self, pos: Dict, exit_price: float,
                        exit_time, reason: str):
        entry_cost  = pos['position_value'] * self.spread_pct
        exit_cost   = pos['position_value'] * self.spread_pct
        commission  = pos['position_value'] * self.commission_pct * 2

        if pos['signal'] == 1:
            price_change_pct = (exit_price - pos['entry_price']) / pos['entry_price']
        else:
            price_change_pct = (pos['entry_price'] - exit_price) / pos['entry_price']

        gross_pnl = pos['position_value'] * price_change_pct
        net_pnl   = gross_pnl - entry_cost - exit_cost - commission
        self.capital += net_pnl

        trade = {
            **pos,
            'exit_time':  exit_time,
            'exit_price': exit_price,
            'pnl':        net_pnl,
            'gross_pnl':  gross_pnl,
            'costs':      entry_cost + exit_cost + commission,
            'return_pct': price_change_pct * 100,
            'reason':     reason
        }
        self.trades.append(trade)
        self.positions.remove(pos)
        self.risk_manager.update_trade(closed=True)

    def _calculate_metrics(self) -> Dict:
        if not self.trades:
            return {'error': 'Hiç trade yapılmadı'}

        df_trades = pd.DataFrame(self.trades)
        df_equity = pd.DataFrame(self.equity_curve)
        winning   = df_trades[df_trades['pnl'] > 0]
        losing    = df_trades[df_trades['pnl'] < 0]

        total_return = (self.capital - self.initial_capital) / self.initial_capital * 100
        returns      = df_equity['realized_equity'].pct_change().dropna()
        sharpe       = ((returns.mean() / returns.std() * np.sqrt(252))
                        if returns.std() != 0 else 0)

        rolling_max = df_equity['equity'].expanding().max()
        drawdowns   = (df_equity['equity'] - rolling_max) / rolling_max * 100
        max_dd      = drawdowns.min()

        daily_max_dd = 0.0
        if 'time' in df_equity.columns and len(df_equity) > 0:
            df_eq = df_equity.copy()
            df_eq['date'] = pd.to_datetime(df_eq['time']).dt.date
            daily_dds = []
            for date, equities in df_eq.groupby('date')['equity']:
                if len(equities) < 2: continue
                day_peak = equities.expanding().max()
                day_dd   = ((equities - day_peak) / day_peak * 100).min()
                daily_dds.append(day_dd)
            if daily_dds:
                daily_max_dd = min(daily_dds)

        gross_profit  = winning['pnl'].sum() if len(winning) > 0 else 0
        gross_loss    = abs(losing['pnl'].sum()) if len(losing) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        avg_win       = winning['pnl'].mean() if len(winning) > 0 else 0
        avg_loss      = losing['pnl'].mean()  if len(losing)  > 0 else 0
        reason_counts = df_trades['reason'].value_counts().to_dict()

        # Ortalama indikatör skoru
        avg_ind_score = (df_trades['ind_score'].mean()
                         if 'ind_score' in df_trades.columns else 0)

        return {
            'initial_capital': self.initial_capital,
            'final_capital':   self.capital,
            'total_return':    total_return,
            'total_trades':    len(df_trades),
            'winning_trades':  len(winning),
            'losing_trades':   len(losing),
            'win_rate':        len(winning) / len(df_trades) * 100,
            'avg_win':         avg_win,
            'avg_loss':        avg_loss,
            'profit_factor':   profit_factor,
            'sharpe_ratio':    sharpe,
            'max_drawdown':    max_dd,
            'daily_max_dd':    daily_max_dd,
            'avg_ind_score':   avg_ind_score,
            'reason_counts':   reason_counts,
            'equity_curve':    df_equity,
            'trades':          df_trades
        }


# =============================================================================
# WALK-FORWARD ANALYZER
# =============================================================================

class WalkForwardAnalyzer:

    def __init__(self, config: Config, initial_capital: float = 10000):
        self.config          = config
        self.initial_capital = initial_capital

    def run(self, data_dict: Dict[str, pd.DataFrame],
            log_callback=None, progress_callback=None) -> Dict:
        def log(msg):
            if log_callback: log_callback(msg)
            else:            logger.info(msg)
        def progress(val, detail=""):
            if progress_callback: progress_callback(val, detail)

        base_tf    = get_base_timeframe(data_dict)
        if not base_tf:
            raise Exception("Hiçbir timeframe bulunamadı!")

        df_base      = data_dict[base_tf]
        total_bars   = len(df_base)
        tf_minutes   = timeframe_to_minutes(base_tf)
        bars_per_day = int(1440 / tf_minutes)
        train_bars   = self.config.WALK_FORWARD_WINDOW * bars_per_day
        step_bars    = self.config.WALK_FORWARD_STEP   * bars_per_day

        min_train = max(500, train_bars)
        if total_bars < min_train + step_bars:
            raise ValueError(
                f"Yetersiz veri! {total_bars} bar, en az {min_train+step_bars} gerekli")

        windows = []
        start   = 0
        while start + train_bars + step_bars <= total_bars:
            windows.append({
                'train_start': start,
                'train_end':   start + train_bars,
                'test_start':  start + train_bars,
                'test_end':    min(start + train_bars + step_bars, total_bars)
            })
            start += step_bars

        if len(windows) == 0:
            raise ValueError("Walk-forward penceresi oluşturulamadı!")

        log(f"\n{'='*60}")
        log(f"📊 WALK-FORWARD ANALYSIS")
        log(f"   Toplam bar: {total_bars:,} | Pencere: {len(windows)}")
        log(f"   Train: {self.config.WALK_FORWARD_WINDOW} gün ({train_bars} bar)")
        log(f"   Step:  {self.config.WALK_FORWARD_STEP} gün ({step_bars} bar)")
        log(f"{'='*60}\n")

        all_trades     = []
        all_equity     = []
        window_metrics = []
        capital        = self.initial_capital

        for w_idx, window in enumerate(windows):
            pct = 5 + (w_idx / len(windows)) * 90
            progress(pct, f"Walk-Forward: Pencere {w_idx+1}/{len(windows)}")
            log(f"\n--- Pencere {w_idx+1}/{len(windows)} ---")

            train_data     = {}
            test_data_dict = {}
            for tf_name, df in data_dict.items():
                base_start_time     = df_base.index[window['train_start']]
                base_train_end_time = df_base.index[window['train_end'] - 1]
                base_test_end_time  = df_base.index[min(window['test_end'] - 1, len(df_base) - 1)]
                train_mask = (df.index >= base_start_time) & (df.index <= base_train_end_time)
                test_mask  = (df.index <= base_test_end_time)
                train_data[tf_name]     = df[train_mask].copy()
                test_data_dict[tf_name] = df[test_mask].copy()

            try:
                window_model = MLModel(self.config)
                metrics      = window_model.train(train_data, log_callback=log)
                train_acc    = metrics['train_accuracy']
                test_acc     = metrics['test_accuracy']
                gap          = metrics['score_gap']
                log(f"   Train: {train_acc:.3f} | Test: {test_acc:.3f} | Gap: {gap:.3f}")
                if gap > 0.20:
                    log(f"   ⚠️  Yüksek overfitting riski!")
            except Exception as e:
                log(f"   ❌ Eğitim hatası: {e}")
                continue

            try:
                window_bt = Backtester(capital, self.config)
                bt_result = window_bt.run(test_data_dict, window_model)
                if 'error' not in bt_result:
                    trades_df = bt_result['trades']
                    n_trades  = len(trades_df)
                    win_rate  = bt_result['win_rate']
                    pf        = bt_result['profit_factor']
                    ret       = bt_result['total_return']
                    capital   = bt_result['final_capital']
                    log(f"   📈 {n_trades} trade, WR={win_rate:.1f}%, PF={pf:.2f}, R={ret:.2f}%")
                    all_trades.append(trades_df)
                    if 'equity_curve' in bt_result:
                        all_equity.append(bt_result['equity_curve'])
                    window_metrics.append({
                        'window': w_idx + 1, 'train_acc': train_acc,
                        'test_acc': test_acc, 'gap': gap, 'n_trades': n_trades,
                        'win_rate': win_rate, 'profit_factor': pf,
                        'return_pct': ret, 'capital': capital
                    })
                else:
                    log(f"   ⚠️  {bt_result['error']}")
            except Exception as e:
                log(f"   ❌ Backtest hatası: {e}")
                continue

        progress(96, "Walk-Forward sonuçları...")
        if not window_metrics:
            return {'error': 'Hiçbir pencere başarılı olmadı!'}

        df_windows      = pd.DataFrame(window_metrics)
        combined_trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
        combined_equity = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
        total_return    = (capital - self.initial_capital) / self.initial_capital * 100
        avg_win_rate    = df_windows['win_rate'].mean()
        avg_pf          = df_windows['profit_factor'].mean()
        avg_gap         = df_windows['gap'].mean()
        total_trades    = df_windows['n_trades'].sum()
        profitable_wins = (df_windows['return_pct'] > 0).sum()

        log(f"\n{'='*60}")
        log(f"📊 WALK-FORWARD SONUÇLARI")
        log(f"   Karlı pencereler: {profitable_wins}/{len(window_metrics)}")
        log(f"   Ort. Win Rate: {avg_win_rate:.1f}% | Ort. PF: {avg_pf:.2f}")
        log(f"   Başlangıç: ${self.initial_capital:,.2f} → Final: ${capital:,.2f}")
        log(f"   Toplam Getiri: {total_return:.2f}%")
        log(f"{'='*60}\n")
        progress(100, "✅ Walk-Forward tamamlandı!")

        return {
            'initial_capital':    self.initial_capital,
            'final_capital':      capital,
            'total_return':       total_return,
            'total_trades':       int(total_trades),
            'avg_win_rate':       avg_win_rate,
            'avg_profit_factor':  avg_pf,
            'avg_gap':            avg_gap,
            'n_windows':          len(windows),
            'successful_windows': len(window_metrics),
            'profitable_windows': int(profitable_wins),
            'window_metrics':     df_windows,
            'trades':             combined_trades,
            'equity_curve':       combined_equity
        }


# =============================================================================
# LIVE TRADER  (v7 — WeightedSignalScorer entegre)
# =============================================================================

class LiveTrader:

    def __init__(self, config: Config, model: MLModel, capital: float = 10000):
        self.config          = config
        self.model           = model
        self.initial_capital = capital
        self.risk_manager    = RiskManager(config)
        self.scorer          = WeightedSignalScorer()   # ← ağırlıklı doğrulayıcı

        self.is_running   = False
        self.is_paused    = False
        self.auto_trade   = False
        self.positions    = []
        self.trade_history = []
        self._tracked_tickets = {}
        self._tracked_volumes = {}

        self.last_bar_times   = {}
        self.new_bar_detected = False

        self.max_daily_loss    = capital * 0.05
        self.max_position_size = capital * 0.95
        self.daily_pnl         = 0
        self.current_day       = None

        self.total_trades   = 0
        self.winning_trades = 0
        self.total_pnl      = 0

        self.on_signal_callback = None
        self.on_trade_callback  = None
        self.on_error_callback  = None

        self.paper_positions = []
        self.paper_equity    = capital
        self._lock           = threading.Lock()

    def start(self, symbol: str, timeframes: List[str], auto_trade: bool = False):
        self.symbol     = symbol
        self.timeframes = timeframes
        self.auto_trade = auto_trade
        self.is_running = True
        self.is_paused  = False
        self._loop_count     = 0
        self._last_heartbeat = datetime.now()
        self.last_bar_times  = {tf: None for tf in timeframes}

        mode_str = "OTOMATİK" if auto_trade else "MANUEL ONAY"
        if self.config.PAPER_TRADING:
            mode_str += " (PAPER TRADING)"

        self.log(f"\n{'='*60}")
        self.log(f"🔴 CANLI TRADİNG BAŞLATILDI")
        self.log(f"{'='*60}")
        self.log(f"Sembol: {symbol} | Mode: {mode_str}")
        self.log(f"Sermaye: ${self.initial_capital:,.2f} | TF: {timeframes}")
        self.log(f"Min Confidence:  {self.config.MIN_CONFIDENCE*100:.0f}%")
        self.log(f"Min Ind. Score:  {self.config.MIN_INDICATOR_SCORE*100:.0f}% "
                 f"(MACD×{INDICATOR_WEIGHTS['macd']} + "
                 f"Div×{INDICATOR_WEIGHTS['divergence']} + "
                 f"MFI×{INDICATOR_WEIGHTS['mfi_volume']} = {INDICATOR_MAX_SCORE})")

        be_str = (f"BE: {self.config.BREAKEVEN_TRIGGER_ATR}ATR buf={self.config.BREAKEVEN_BUFFER_ATR}ATR"
                  if self.config.USE_BREAKEVEN else "BE: Kapalı")
        tr_str = (f"Trail: akt={self.config.TRAILING_ACTIVATION_ATR}ATR mes={self.config.TRAILING_DISTANCE_ATR}ATR"
                  if self.config.USE_TRAILING_STOP else "Trail: Kapalı")
        self.log(f"🛡️  {be_str} | {tr_str}")
        self.log(f"{'='*60}\n")

    def stop(self):
        self.is_running = False
        self.log("\n⏹️  Canlı trading durduruldu")

    def pause(self):
        self.is_paused = True
        self.log("\n⏸️  Trading duraklatıldı")

    def resume(self):
        self.is_paused = False
        self.log("\n▶️  Trading devam ediyor")

    def check_daily_reset(self):
        today = datetime.now().date()
        if self.current_day != today:
            with self._lock:
                self.current_day              = today
                self.daily_pnl                = 0
                self.risk_manager.daily_trades = 0
            self.log(f"\n📅 Yeni Gün: {today} — Sayaçlar sıfırlandı")

    def check_risk_limits(self, floating_pnl: float = 0) -> Tuple[bool, str]:
        total_pnl = self.daily_pnl + floating_pnl
        if total_pnl < -self.max_daily_loss:
            return False, f"Günlük kayıp limiti aşıldı! (Total: {total_pnl:.2f})"
        account_info = mt5.account_info()
        if account_info and account_info.equity < self.initial_capital * 0.5:
            return False, "Hesap %50 kayıp! Acil dur!"
        return True, "OK"

    def check_new_bar(self, data_dict: Dict[str, pd.DataFrame]) -> bool:
        new_bar = False
        for tf_name, df in data_dict.items():
            if len(df) == 0:
                continue
            current_bar_time = df.index[-1]
            if (tf_name not in self.last_bar_times or
                    self.last_bar_times[tf_name] is None):
                self.last_bar_times[tf_name] = current_bar_time
            elif current_bar_time > self.last_bar_times[tf_name]:
                self.last_bar_times[tf_name] = current_bar_time
                new_bar = True
        return new_bar

    def fetch_current_data(self, symbol: str, timeframes: List[str]) -> Dict:
        data_dict = {}
        tf_map    = {
            'M1': mt5.TIMEFRAME_M1, 'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15, 'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4, 'D1': mt5.TIMEFRAME_D1
        }
        for tf_name in timeframes:
            tf = tf_map.get(tf_name)
            if not tf: continue
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, 500)
            if rates is None or len(rates) == 0: continue
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)
            data_dict[tf_name] = df[['open', 'high', 'low', 'close', 'volume']]
        return data_dict

    def get_current_price(self, symbol: str) -> Optional[float]:
        tick = mt5.symbol_info_tick(symbol)
        if tick:
            return (tick.bid + tick.ask) / 2
        return None

    def _get_current_atr(self) -> float:
        try:
            tf_mt5_map = {
                'M1': mt5.TIMEFRAME_M1, 'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15, 'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4, 'D1': mt5.TIMEFRAME_D1
            }
            tf_name = self.timeframes[0]
            rates   = mt5.copy_rates_from_pos(self.symbol, tf_mt5_map[tf_name], 0, 50)
            if rates is None or len(rates) < 14:
                return 0.0
            df  = pd.DataFrame(rates)
            hl  = df['high'] - df['low']
            hc  = np.abs(df['high'] - df['close'].shift())
            lc  = np.abs(df['low']  - df['close'].shift())
            atr = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean().iloc[-1]
            return float(atr) if not np.isnan(atr) else 0.0
        except Exception:
            return 0.0

    # ── BE + Trailing Stop — canlı modify ──────────────────────────────────

    def _update_position_stops(self):
        if not self.config.USE_BREAKEVEN and not self.config.USE_TRAILING_STOP:
            return
        positions = self.get_open_positions(self.symbol)
        if not positions:
            return
        atr = self._get_current_atr()
        if atr <= 0:
            return

        for pos in positions:
            is_paper = isinstance(pos, dict)
            ticket   = pos.get('ticket')     if is_paper else pos.ticket
            sl       = pos.get('sl')         if is_paper else pos.sl
            tp       = pos.get('tp')         if is_paper else pos.tp
            ptype    = pos.get('type')       if is_paper else pos.type
            entry    = pos.get('price_open') if is_paper else pos.price_open
            current  = pos.get('price_current', entry) if is_paper else pos.price_current
            new_sl   = sl

            if ptype == mt5.ORDER_TYPE_BUY:
                if self.config.USE_BREAKEVEN:
                    trigger = entry + atr * self.config.BREAKEVEN_TRIGGER_ATR
                    if current >= trigger:
                        be_sl = entry + atr * self.config.BREAKEVEN_BUFFER_ATR
                        if be_sl > new_sl: new_sl = be_sl
                if self.config.USE_TRAILING_STOP:
                    activation = entry + atr * self.config.TRAILING_ACTIVATION_ATR
                    if current >= activation:
                        trail_sl = current - atr * self.config.TRAILING_DISTANCE_ATR
                        if trail_sl > new_sl: new_sl = trail_sl
            else:
                if self.config.USE_BREAKEVEN:
                    trigger = entry - atr * self.config.BREAKEVEN_TRIGGER_ATR
                    if current <= trigger:
                        be_sl = entry - atr * self.config.BREAKEVEN_BUFFER_ATR
                        if be_sl < new_sl: new_sl = be_sl
                if self.config.USE_TRAILING_STOP:
                    activation = entry - atr * self.config.TRAILING_ACTIVATION_ATR
                    if current <= activation:
                        trail_sl = current + atr * self.config.TRAILING_DISTANCE_ATR
                        if trail_sl < new_sl: new_sl = trail_sl

            if abs(new_sl - sl) < 1e-8:
                continue

            action = "BE" if abs(new_sl - entry) < atr * 0.5 else "TRAIL"
            if is_paper:
                for p in self.paper_positions:
                    if p['ticket'] == ticket:
                        p['sl'] = new_sl
                        break
                self.log(f"📌 [{action}] Paper #{ticket}: SL {sl:.5f} → {new_sl:.5f}")
            else:
                sym_info = mt5.symbol_info(self.symbol)
                digits   = sym_info.digits if sym_info else 5
                new_sl_r = round(new_sl, digits)
                result   = mt5.order_send({
                    "action":   mt5.TRADE_ACTION_SLTP,
                    "symbol":   self.symbol,
                    "position": ticket,
                    "sl":       new_sl_r,
                    "tp":       round(tp, digits),
                })
                if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                    self.log(f"✅ [{action}] #{ticket}: SL {sl:.5f} → {new_sl_r:.5f}")
                else:
                    rc = result.retcode if result else "None"
                    self.log(f"⚠️  SL modify başarısız #{ticket}: retcode={rc}")

    # ── Pozisyon büyüklüğü ──────────────────────────────────────────────────

    def calculate_position_size(self, symbol: str, atr: float = 0,
                                current_price: float = 0) -> float:
        account_info = mt5.account_info()
        symbol_info  = mt5.symbol_info(symbol)
        if not account_info or not symbol_info:
            self.log("⚠️  Account/Symbol bilgisi alınamadı, min lot")
            return symbol_info.volume_min if symbol_info else 0.01

        balance       = account_info.balance
        vol_min       = symbol_info.volume_min
        vol_max       = symbol_info.volume_max
        vol_step      = symbol_info.volume_step
        tick_value    = symbol_info.trade_tick_value
        tick_size     = symbol_info.trade_tick_size
        point         = symbol_info.point
        digits        = symbol_info.digits
        contract_size = symbol_info.trade_contract_size

        pip_size  = point * 10 if (digits == 3 or digits == 5) else point
        pip_value_per_lot = (pip_size / tick_size * tick_value
                             if tick_size > 0 else contract_size * pip_size)

        mode = self.config.LOT_MODE

        if mode == 'FIXED':
            lot = self.config.FIXED_LOT
            self.log(f"   📐 Sabit lot: {lot}")

        elif mode in ('RISK_PCT', 'ATR_BASED'):
            risk_amount = balance * self.config.LIVE_RISK_PCT
            if atr > 0 and current_price > 0:
                sl_pips = (atr * self.config.ATR_SL_MULTIPLIER) / pip_size
            else:
                sl_pips = (current_price * self.config.STOP_LOSS_PCT / pip_size
                           if current_price > 0 else 50)
            if sl_pips > 0 and pip_value_per_lot > 0:
                lot = risk_amount / (sl_pips * pip_value_per_lot)
            else:
                lot = risk_amount / (contract_size * 0.01)
            self.log(f"   📐 {mode}: risk=${risk_amount:.2f}, SL={sl_pips:.1f}pip → {lot:.4f}")

        else:
            lot = vol_min

        max_lot = min(self.config.MAX_LOT, vol_max)
        lot     = max(vol_min, min(lot, max_lot))
        if vol_step > 0:
            lot = round(round(lot / vol_step) * vol_step, 8)
        lot = max(vol_min, lot)

        if current_price > 0 and not self.config.PAPER_TRADING:
            has_margin, adjusted_lot = self.risk_manager.check_margin(
                symbol, lot, current_price, mt5.ORDER_TYPE_BUY)
            if not has_margin:
                if adjusted_lot > 0:
                    self.log(f"   ⚠️  Margin: lot {lot:.2f} → {adjusted_lot:.2f}")
                    lot = adjusted_lot
                else:
                    self.log(f"   ❌ Yetersiz margin!")
                    return 0

        self.log(f"   ✅ Final lot: {lot}")
        return lot

    def send_order(self, symbol: str, order_type: str, volume: float,
                   price: float, sl: float, tp: float,
                   comment: str = "") -> bool:
        if self.config.PAPER_TRADING:
            return self._send_paper_order(symbol, order_type, volume, price, sl, tp, comment)

        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            self.log(f"❌ {symbol} sembol bilgisi alınamadı")
            return False
        if not symbol_info.visible:
            mt5.symbol_select(symbol, True)

        order_type_mt5 = mt5.ORDER_TYPE_BUY if order_type == "BUY" else mt5.ORDER_TYPE_SELL
        tick           = mt5.symbol_info_tick(symbol)
        if not tick:
            self.log(f"❌ {symbol} tick alınamadı")
            return False

        price  = tick.ask if order_type == "BUY" else tick.bid
        digits = symbol_info.digits
        sl     = round(sl, digits)
        tp     = round(tp, digits)
        price  = round(price, digits)

        filling_mode  = symbol_info.filling_mode
        filling_types = []
        if filling_mode & 1: filling_types.append(mt5.ORDER_FILLING_FOK)
        if filling_mode & 2: filling_types.append(mt5.ORDER_FILLING_IOC)
        filling_types.append(mt5.ORDER_FILLING_RETURN)

        for filling in filling_types:
            request = {
                "action":       mt5.TRADE_ACTION_DEAL,
                "symbol":       symbol,
                "volume":       volume,
                "type":         order_type_mt5,
                "price":        price,
                "sl":           sl,
                "tp":           tp,
                "deviation":    20,
                "magic":        234000,
                "comment":      comment,
                "type_time":    mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }
            result = mt5.order_send(request)
            if result is None: continue
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                self.log(f"✅ Order: {order_type} {volume} lot @ {result.price}")
                self.log(f"   Ticket:{result.order} SL:{sl} TP:{tp}")
                return True
            self.log(f"⚠️  Reddedildi (filling={filling}): {result.retcode}")

        self.log(f"❌ Tüm filling tipleri başarısız!")
        return False

    def _send_paper_order(self, symbol: str, order_type: str, volume: float,
                          price: float, sl: float, tp: float, comment: str) -> bool:
        ticket      = len(self.paper_positions) + 100000
        paper_trade = {
            'ticket':        ticket,
            'symbol':        symbol,
            'type':          mt5.ORDER_TYPE_BUY if order_type == "BUY" else mt5.ORDER_TYPE_SELL,
            'volume':        volume,
            'price_open':    price,
            'price_current': price,
            'sl':            sl,
            'tp':            tp,
            'time':          datetime.now(),
            'comment':       comment,
            'magic':         234000
        }
        self.paper_positions.append(paper_trade)
        self._tracked_tickets[ticket] = volume
        self.log(f"📄 PAPER ORDER: {order_type} {volume}lot @ {price}")
        self.log(f"   Ticket:{ticket} SL:{sl} TP:{tp}")
        return True

    def close_position(self, position) -> bool:
        if self.config.PAPER_TRADING:
            return self._close_paper_position(position)

        symbol        = position.symbol
        ticket        = position.ticket
        volume        = position.volume
        position_type = position.type

        if position_type == mt5.ORDER_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price      = mt5.symbol_info_tick(symbol).bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price      = mt5.symbol_info_tick(symbol).ask

        symbol_info   = mt5.symbol_info(symbol)
        filling_types = []
        if symbol_info:
            fm = symbol_info.filling_mode
            if fm & 1: filling_types.append(mt5.ORDER_FILLING_FOK)
            if fm & 2: filling_types.append(mt5.ORDER_FILLING_IOC)
        filling_types.append(mt5.ORDER_FILLING_RETURN)

        for filling in filling_types:
            request = {
                "action":       mt5.TRADE_ACTION_DEAL,
                "symbol":       symbol,
                "volume":       volume,
                "type":         order_type,
                "position":     ticket,
                "price":        price,
                "deviation":    20,
                "magic":        234000,
                "comment":      "Close by system",
                "type_time":    mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                self.log(f"✅ Kapatıldı: #{ticket}")
                return True
        self.log(f"❌ Kapatılamadı: #{ticket}")
        return False

    def _close_paper_position(self, position) -> bool:
        ticket = position.get('ticket') if isinstance(position, dict) else position
        if ticket in self._tracked_tickets:
            del self._tracked_tickets[ticket]
            self.paper_positions = [p for p in self.paper_positions if p['ticket'] != ticket]
            self.log(f"📄 PAPER CLOSED: #{ticket}")
            return True
        return False

    def get_open_positions(self, symbol: str = None):
        if self.config.PAPER_TRADING:
            return self.paper_positions
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        if not positions:
            return []
        return [p for p in positions if p.magic == 234000]

    # ── Ana trading loop iterasyonu ─────────────────────────────────────────

    def trading_loop_iteration(self):
        if not self.is_running or self.is_paused:
            return

        self.check_daily_reset()

        if not hasattr(self, '_loop_count'):
            self._loop_count     = 0
            self._last_heartbeat = datetime.now()
        self._loop_count += 1

        if self._loop_count % 60 == 0:
            elapsed = (datetime.now() - self._last_heartbeat).total_seconds()
            self.log(f"💓 Heartbeat: iter={self._loop_count}, "
                     f"{elapsed:.0f}s, {self.risk_manager.daily_trades} trade")
            self._last_heartbeat = datetime.now()

        try:
            # ── 1. Veri çek ──
            t_start   = time.time()
            data_dict = self.fetch_current_data(self.symbol, self.timeframes)
            if not data_dict:
                self.log("⚠️  Veri alınamadı")
                return

            # ── 2. Bar senkronizasyonu ──
            if not self.check_new_bar(data_dict):
                if self._loop_count % 12 == 0:
                    logger.debug("⏳ Yeni bar bekleniyor...")
                return

            t_data = time.time()

            # ── 3. RF sinyal üret ──
            signal, confidence = self.model.predict(data_dict)
            t_predict          = time.time()

            # ── 3b. Son barın indikatör değerlerini hesapla ──
            base_tf   = self.timeframes[0]
            df_live   = data_dict[base_tf]
            div_lb    = getattr(self.config, 'DIV_LOOKBACK', 20)
            df_live   = TechnicalIndicators.calculate_all(df_live, div_lookback=div_lb)
            latest_row = df_live.iloc[-1]
            atr        = float(latest_row.get('atr', 0))

            if self._loop_count <= 5 or self._loop_count % 30 == 0:
                self.log(f"⏱️  Veri:{t_data-t_start:.1f}s Tahmin:{t_predict-t_data:.1f}s "
                         f"Sinyal:{signal}({confidence*100:.1f}%)")

            # ── 3c. WeightedSignalScorer doğrulaması ──
            if signal != 0:
                confirmed, ind_score, score_detail = self.scorer.is_confirmed(
                    latest_row, signal,
                    threshold=self.config.MIN_INDICATOR_SCORE)
            else:
                confirmed, ind_score, score_detail = False, 0.0, {}

            # ── 3d. BE / Trailing güncelle ──
            self._update_position_stops()

            # ── 4. Açık pozisyon kontrolü ──
            positions      = self.get_open_positions(self.symbol)
            mt5_open_count = len(positions)

            floating_pnl = 0
            if not self.config.PAPER_TRADING:
                floating_pnl = sum(pos.profit for pos in positions) if positions else 0
            else:
                cp = self.get_current_price(self.symbol)
                if cp:
                    for pos in self.paper_positions:
                        if pos.get('type') == mt5.ORDER_TYPE_BUY:
                            floating_pnl += (cp - pos['price_open']) * pos['volume'] * 100000
                        else:
                            floating_pnl += (pos['price_open'] - cp) * pos['volume'] * 100000

            self._detect_closed_positions(positions)

            # Risk limitleri
            can_trade_risk, reason_risk = self.check_risk_limits(floating_pnl)
            if not can_trade_risk:
                self.log(f"\n🚨 RİSK LİMİTİ: {reason_risk}")
                self.stop()
                return

            signal_type = "BUY" if signal == 1 else "SELL"

            # ── 5. İki aşamalı filtre ──

            # Aşama 1: RF confidence
            if confidence < self.config.MIN_CONFIDENCE:
                if self._loop_count % 12 == 0:
                    self.log(f"📉 {signal_type} conf düşük: "
                             f"{confidence*100:.1f}% < {self.config.MIN_CONFIDENCE*100:.0f}%")
                return

            # Aşama 2: WeightedSignalScorer
            if signal != 0 and not confirmed:
                if self._loop_count % 12 == 0:
                    self.log(f"📊 {signal_type} {confidence*100:.1f}% — "
                             f"Ind. Skor düşük: {ind_score:.2f} "
                             f"(MACD:{score_detail.get('macd',0):.1f} "
                             f"Div:{score_detail.get('divergence',0):.1f} "
                             f"MFI:{score_detail.get('mfi_volume',0):.1f})")
                return

            if mt5_open_count > 0:
                self.log(f"📊 {signal_type} {confidence*100:.1f}% | "
                         f"Ind:{ind_score:.2f} — Açık pozisyon var, bekleniyor")
                return

            can_trade, reason = self.risk_manager.can_trade_live(
                datetime.now(), mt5_open_count, floating_pnl)
            if not can_trade:
                self.log(f"⚠️  {signal_type} {confidence*100:.1f}% | "
                         f"Ind:{ind_score:.2f} — Blok: {reason}")
                return

            # ── 6. Fiyat & SL/TP ──
            current_price = self.get_current_price(self.symbol)
            if not current_price:
                self.log("⚠️  Fiyat alınamadı!")
                return

            volatility_regime = self.risk_manager.detect_volatility_regime(atr)
            sl, tp            = self.risk_manager.calculate_adaptive_stops(
                current_price, signal, atr, volatility_regime)

            # ── 7. Sinyal log ──
            self.log(f"\n{'='*60}")
            self.log(f"📊 YENİ SİNYAL: {signal_type} | Conf: {confidence*100:.1f}%")
            self.log(f"   Ind. Skor: {ind_score:.2f}/1.0 — "
                     f"MACD:{score_detail.get('macd',0):.2f} "
                     f"Div:{score_detail.get('divergence',0):.2f} "
                     f"MFI:{score_detail.get('mfi_volume',0):.2f}")
            self.log(f"   Fiyat: {current_price:.5f} | ATR: {atr:.5f}")
            self.log(f"   SL: {sl:.5f}  TP: {tp:.5f}")
            self.log(f"   Vol. Regime: {volatility_regime}")
            self.log(f"{'='*60}")

            if self.on_signal_callback:
                self.on_signal_callback({
                    'type': signal_type, 'confidence': confidence,
                    'price': current_price, 'sl': sl, 'tp': tp,
                    'regime': volatility_regime, 'atr': atr,
                    'ind_score': ind_score, 'score_detail': score_detail,
                    'floating_pnl': floating_pnl
                })

            # ── 8. Emir gönder ──
            if self.auto_trade:
                volume = self.calculate_position_size(
                    self.symbol, atr=atr, current_price=current_price)
                if volume <= 0:
                    self.log("❌ Hesaplanan lot 0!")
                    return

                self.log(f"\n{'📄 PAPER' if self.config.PAPER_TRADING else '🤖 OTOMATİK'} İŞLEM")
                self.log(f"   Lot: {volume}")

                success = self.send_order(
                    self.symbol, signal_type, volume,
                    current_price, sl, tp,
                    f"ML+Ind Conf:{confidence:.2f} Score:{ind_score:.2f}")

                if success:
                    with self._lock:
                        self.total_trades += 1
                        new_positions = self.get_open_positions(self.symbol)
                        if not self.config.PAPER_TRADING:
                            self._tracked_tickets = {
                                p.ticket: p.volume for p in new_positions
                            } if new_positions else {}
                        else:
                            self._tracked_tickets = {
                                p['ticket']: p['volume'] for p in new_positions
                            } if new_positions else {}
                    self.risk_manager.update_trade_live(opened=True)
                    if self.on_trade_callback:
                        self.on_trade_callback({
                            'type': signal_type, 'volume': volume,
                            'price': current_price, 'sl': sl, 'tp': tp,
                            'ind_score': ind_score
                        })
            else:
                self.log(f"\n✋ MANUEL ONAY BEKLENİYOR...")

        except Exception as e:
            self.log(f"\n❌ Hata: {str(e)}")
            import traceback
            self.log(f"   {traceback.format_exc()[-300:]}")
            if self.on_error_callback:
                self.on_error_callback(str(e))

    def _detect_closed_positions(self, current_positions):
        if self.config.PAPER_TRADING:
            current_tickets = {p['ticket'] for p in current_positions} if current_positions else set()
        else:
            current_tickets = {p.ticket for p in current_positions} if current_positions else set()

        if not hasattr(self, '_tracked_tickets'):
            self._tracked_tickets = {}
            return

        closed_tickets = set(self._tracked_tickets.keys()) - current_tickets
        if closed_tickets:
            for ticket in closed_tickets:
                self.log(f"📌 Pozisyon kapandı: #{ticket}")
                try:
                    if not self.config.PAPER_TRADING:
                        deals = mt5.history_deals_get(position=ticket)
                        if deals is None or len(deals) == 0:
                            from_date = datetime.now() - timedelta(days=1)
                            to_date   = datetime.now() + timedelta(hours=1)
                            all_deals = mt5.history_deals_get(from_date, to_date)
                            if all_deals:
                                deals = [d for d in all_deals if d.position_id == ticket]
                        if deals and len(deals) >= 2:
                            close_deal = deals[-1]
                            pnl = close_deal.profit + close_deal.commission + close_deal.swap
                        else:
                            pnl = 0
                    else:
                        pnl = 0
                    with self._lock:
                        self.daily_pnl  += pnl
                        self.total_pnl  += pnl
                        if pnl > 0: self.winning_trades += 1
                    self.log(f"   PnL: {'✅' if pnl >= 0 else '❌'} ${pnl:.2f}")
                except Exception:
                    pass
            self.risk_manager.update_trade_live(closed=True)

        if not self.config.PAPER_TRADING:
            self._tracked_tickets = {
                p.ticket: p.volume for p in current_positions
            } if current_positions else {}
        else:
            self._tracked_tickets = {
                p['ticket']: p['volume'] for p in current_positions
            } if current_positions else {}

    def log(self, message):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


# =============================================================================
# GUI  (v7 — ind_score göstergesi eklendi)
# =============================================================================

class TradingGUI:

    def __init__(self):
        self.window = tk.Tk()
        self.window.title("MetaTrader5 Trading System v7.0 — 3 İndikatör")
        self.window.geometry("1800x900")
        self.window.configure(bg='#1e1e1e')

        self.config         = Config(mode="DAY_TRADING")
        self.mt5_fetcher    = MT5DataFetcher()
        self.model          = MLModel(self.config)
        self.backtester     = None
        self.config_manager = ConfigManager()

        self._data_lock       = threading.Lock()
        self.data_dict        = None
        self.backtest_results = None

        self.live_trader    = None
        self.live_thread    = None
        self.pending_signal = None

        self.create_widgets()

    # ── Widget oluşturma ────────────────────────────────────────────────────

    def create_widgets(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel',  background='#1e1e1e', foreground='white', font=('Arial', 10))
        style.configure('TButton', font=('Arial', 10, 'bold'))
        style.configure('Header.TLabel', font=('Arial', 14, 'bold'))
        style.configure('green.Horizontal.TProgressbar',
                        troughcolor='#1e1e1e', background='#4CAF50',
                        lightcolor='#66BB6A', darkcolor='#388E3C',
                        bordercolor='#2d2d2d', thickness=20)

        header = ttk.Label(
            self.window,
            text="🚀 MT5 Trading System v7.0 — MACD(3) + Diverjans(4) + MFI/Vol(2)",
            style='Header.TLabel')
        header.pack(pady=10)

        main_paned = tk.PanedWindow(self.window, orient=tk.HORIZONTAL,
                                    bg='#1e1e1e', sashwidth=5, sashrelief=tk.RAISED)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        left_container = tk.Frame(main_paned, bg='#2d2d2d', relief=tk.RAISED, bd=2)
        canvas    = tk.Canvas(left_container, bg='#2d2d2d', highlightthickness=0, width=350)
        scrollbar = tk.Scrollbar(left_container, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg='#2d2d2d')
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.create_control_panel(self.scrollable_frame)

        middle_panel = tk.Frame(main_paned, bg='#2d2d2d', relief=tk.RAISED, bd=2)
        self.create_results_panel(middle_panel)

        right_panel = tk.Frame(main_paned, bg='#2d2d2d', relief=tk.RAISED, bd=2)
        self.create_log_panel(right_panel)

        main_paned.add(left_container, minsize=320, width=360)
        main_paned.add(middle_panel,   minsize=500, width=700)
        main_paned.add(right_panel,    minsize=280, width=350)

    def create_control_panel(self, parent):
        # ── MT5 Bağlantı ──
        conn_frame = tk.LabelFrame(parent, text="MT5 Bağlantısı",
                                   bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'))
        conn_frame.pack(fill=tk.X, padx=10, pady=10)
        self.btn_connect = tk.Button(conn_frame, text="🔌 MT5'e Bağlan",
                                     command=self.connect_mt5, bg='#4CAF50',
                                     fg='white', font=('Arial', 10, 'bold'))
        self.btn_connect.pack(pady=10, padx=10, fill=tk.X)
        self.lbl_connection = ttk.Label(conn_frame, text="Bağlı değil", foreground='red')
        self.lbl_connection.pack(pady=5)

        # ── Trading Mode ──
        mode_frame = tk.LabelFrame(parent, text="🎯 Trading Mode",
                                   bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'))
        mode_frame.pack(fill=tk.X, padx=10, pady=10)
        self.trading_mode = tk.StringVar(value="DAY_TRADING")
        for text, value in [("⚡ Scalping", "SCALPING"),
                             ("📊 Day Trading", "DAY_TRADING"),
                             ("📈 Swing Trading", "SWING")]:
            tk.Radiobutton(mode_frame, text=text, variable=self.trading_mode,
                           value=value, bg='#2d2d2d', fg='white',
                           command=self.change_trading_mode).pack(pady=3, padx=10, anchor='w')
        self.lbl_mode_desc = tk.Label(mode_frame, text="", bg='#2d2d2d', fg='#FFD700',
                                       font=('Arial', 8), justify='left')
        self.lbl_mode_desc.pack(padx=10, pady=5)
        self.update_mode_description()

        # ── Temel Ayarlar ──
        params_frame = tk.LabelFrame(parent, text="⚙️ Temel Ayarlar",
                                     bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'))
        params_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(params_frame, text="Profit Threshold (%):").grid(row=0, column=0, sticky='w', padx=10, pady=5)
        self.entry_threshold = tk.Entry(params_frame, width=10)
        self.entry_threshold.insert(0, str(self.config.PROFIT_THRESHOLD * 100))
        self.entry_threshold.grid(row=0, column=1, padx=10, pady=5)
        self.scale_threshold = tk.Scale(params_frame, from_=0.1, to=2.0, resolution=0.1,
                                        orient=tk.HORIZONTAL, length=150, bg='#2d2d2d', fg='white',
                                        command=lambda v: self._sync_entry(self.entry_threshold, v))
        self.scale_threshold.set(self.config.PROFIT_THRESHOLD * 100)
        self.scale_threshold.grid(row=0, column=2, padx=5, pady=5)

        ttk.Label(params_frame, text="Forward Periods:").grid(row=1, column=0, sticky='w', padx=10, pady=5)
        self.spin_forward = tk.Spinbox(params_frame, from_=5, to=100, width=8, increment=5)
        self.spin_forward.delete(0, tk.END)
        self.spin_forward.insert(0, self.config.FORWARD_PERIODS)
        self.spin_forward.grid(row=1, column=1, padx=10, pady=5)

        ttk.Label(params_frame, text="Min Confidence (%):").grid(row=2, column=0, sticky='w', padx=10, pady=5)
        self.entry_confidence = tk.Entry(params_frame, width=10)
        self.entry_confidence.insert(0, str(self.config.MIN_CONFIDENCE * 100))
        self.entry_confidence.grid(row=2, column=1, padx=10, pady=5)
        self.scale_confidence = tk.Scale(params_frame, from_=50, to=90, resolution=5,
                                         orient=tk.HORIZONTAL, length=150, bg='#2d2d2d', fg='white',
                                         command=lambda v: self._sync_entry(self.entry_confidence, v))
        self.scale_confidence.set(self.config.MIN_CONFIDENCE * 100)
        self.scale_confidence.grid(row=2, column=2, padx=5, pady=5)

        ttk.Label(params_frame, text="Position Risk (%):").grid(row=3, column=0, sticky='w', padx=10, pady=5)
        self.entry_risk = tk.Entry(params_frame, width=10)
        self.entry_risk.insert(0, str(self.config.POSITION_RISK_PCT * 100))
        self.entry_risk.grid(row=3, column=1, padx=10, pady=5)

        self.var_adaptive = tk.BooleanVar(value=self.config.USE_ADAPTIVE_STOPS)
        tk.Checkbutton(params_frame, text="Adaptive TP/SL Kullan",
                       variable=self.var_adaptive, bg='#2d2d2d', fg='white',
                       selectcolor='#1e1e1e', font=('Arial', 9)
                       ).grid(row=4, column=0, columnspan=2, sticky='w', padx=10, pady=5)

        tk.Button(params_frame, text="✅ Ayarları Uygula", command=self.apply_parameters,
                  bg='#4CAF50', fg='white', font=('Arial', 9, 'bold')
                  ).grid(row=5, column=0, columnspan=2, padx=10, pady=10, sticky='ew')
        tk.Button(params_frame, text="🔄 Varsayılan", command=self.reset_parameters,
                  bg='#607D8B', fg='white', font=('Arial', 9)
                  ).grid(row=5, column=2, padx=5, pady=10, sticky='ew')

        # ── İndikatör Ağırlıkları (bilgi) ──
        ind_frame = tk.LabelFrame(parent, text="📊 İndikatör Ağırlıkları (sabit)",
                                  bg='#2d2d2d', fg='#FFD700', font=('Arial', 10, 'bold'))
        ind_frame.pack(fill=tk.X, padx=10, pady=5)
        weights_info = [
            (f"MACD           w={INDICATOR_WEIGHTS['macd']}", "Trend + Momentum",  '#2196F3'),
            (f"Diverjans      w={INDICATOR_WEIGHTS['divergence']}", "Öncü sinyal (leading)", '#f44336'),
            (f"MFI / Volume   w={INDICATOR_WEIGHTS['mfi_volume']}", "Hacim onayı",       '#4CAF50'),
        ]
        for name, desc, color in weights_info:
            row = tk.Frame(ind_frame, bg='#2d2d2d')
            row.pack(fill=tk.X, padx=8, pady=2)
            tk.Label(row, text=name, bg='#2d2d2d', fg=color,
                     font=('Courier', 9, 'bold'), width=22, anchor='w').pack(side=tk.LEFT)
            tk.Label(row, text=desc, bg='#2d2d2d', fg='#aaaaaa',
                     font=('Arial', 8)).pack(side=tk.LEFT)

        # Min Indicator Score slider
        score_row = tk.Frame(ind_frame, bg='#2d2d2d')
        score_row.pack(fill=tk.X, padx=8, pady=(5, 8))
        tk.Label(score_row, text="Min Ind. Score:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
        self.entry_ind_score = tk.Entry(score_row, width=5, bg='#3d3d3d', fg='white',
                                         insertbackground='white', font=('Arial', 9))
        self.entry_ind_score.insert(0, str(self.config.MIN_INDICATOR_SCORE))
        self.entry_ind_score.pack(side=tk.LEFT, padx=5)
        self.scale_ind_score = tk.Scale(score_row, from_=0.20, to=0.80, resolution=0.05,
                                         orient=tk.HORIZONTAL, length=130, bg='#2d2d2d', fg='white',
                                         command=lambda v: self._sync_entry(self.entry_ind_score, v))
        self.scale_ind_score.set(self.config.MIN_INDICATOR_SCORE)
        self.scale_ind_score.pack(side=tk.LEFT, padx=3)

        # ── Sembol & Tarih ──
        settings_frame = tk.LabelFrame(parent, text="Ayarlar", bg='#2d2d2d',
                                       fg='white', font=('Arial', 10, 'bold'))
        settings_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(settings_frame, text="Sembol:").grid(row=0, column=0, sticky='w', padx=10, pady=5)
        self.combo_symbol = ttk.Combobox(settings_frame, width=15)
        self.combo_symbol.set("EURUSD")
        self.combo_symbol.grid(row=0, column=1, padx=10, pady=5)

        today         = datetime.now().date()
        default_start = today - timedelta(days=60)
        ttk.Label(settings_frame, text="Başlangıç:").grid(row=1, column=0, sticky='w', padx=10, pady=5)
        self.date_start = DateEntry(settings_frame, width=15, background='darkblue',
                                    foreground='white', borderwidth=2, date_pattern='yyyy-mm-dd',
                                    maxdate=today, year=default_start.year,
                                    month=default_start.month, day=default_start.day)
        self.date_start.grid(row=1, column=1, padx=10, pady=5)

        ttk.Label(settings_frame, text="Bitiş:").grid(row=2, column=0, sticky='w', padx=10, pady=5)
        self.date_end = DateEntry(settings_frame, width=15, background='darkblue',
                                  foreground='white', borderwidth=2, date_pattern='yyyy-mm-dd',
                                  maxdate=today, year=today.year, month=today.month, day=today.day)
        self.date_end.grid(row=2, column=1, padx=10, pady=5)

        ttk.Label(settings_frame, text="Sermaye ($):").grid(row=3, column=0, sticky='w', padx=10, pady=5)
        self.entry_capital = tk.Entry(settings_frame, width=17)
        self.entry_capital.insert(0, "10000")
        self.entry_capital.grid(row=3, column=1, padx=10, pady=5)

        # ── İşlemler ──
        actions_frame = tk.LabelFrame(parent, text="İşlemler", bg='#2d2d2d',
                                      fg='white', font=('Arial', 10, 'bold'))
        actions_frame.pack(fill=tk.X, padx=10, pady=10)
        for text, cmd, color in [
            ("📥 Veri Çek",   self.fetch_data,   '#2196F3'),
            ("🤖 Model Eğit", self.train_model,  '#FF9800'),
            ("📊 Backtest",   self.run_backtest, '#9C27B0'),
        ]:
            tk.Button(actions_frame, text=text, command=cmd, bg=color,
                      fg='white', font=('Arial', 10, 'bold')).pack(pady=5, padx=10, fill=tk.X)

        self.btn_walkforward = tk.Button(
            parent, text='📈 Walk-Forward Analiz',
            command=self.run_walk_forward, bg='#FF5722',
            fg='white', font=('Arial', 10, 'bold'))
        self.btn_walkforward.pack(pady=5, padx=10, fill=tk.X)

        self.var_paper_trading = tk.BooleanVar(value=False)
        tk.Checkbutton(parent, text="📄 Paper Trading",
                       variable=self.var_paper_trading, bg='#2d2d2d', fg='#4CAF50',
                       selectcolor='#1e1e1e', font=('Arial', 9, 'bold'),
                       command=self._toggle_paper_trading).pack(pady=2, padx=10, anchor='w')

        self.var_feature_selection = tk.BooleanVar(value=True)
        tk.Checkbutton(parent, text="🎯 Feature Selection (RFE)",
                       variable=self.var_feature_selection, bg='#2d2d2d', fg='white',
                       selectcolor='#1e1e1e', font=('Arial', 9),
                       command=self._toggle_feature_selection).pack(pady=2, padx=10, anchor='w')

        # Label Mode
        label_frame = tk.Frame(parent, bg='#2d2d2d')
        label_frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(label_frame, text="Label:", bg='#2d2d2d', fg='white',
                 font=('Arial', 8)).pack(side=tk.LEFT)
        self.var_label_mode = tk.StringVar(value='PERCENTILE')
        for mode_txt, mode_val in [('Percentile', 'PERCENTILE'), ('ATR', 'ATR'), ('Sabit', 'FIXED')]:
            tk.Radiobutton(label_frame, text=mode_txt, variable=self.var_label_mode,
                           value=mode_val, bg='#2d2d2d', fg='white',
                           selectcolor='#1e1e1e', font=('Arial', 8),
                           command=self._on_label_mode_change).pack(side=tk.LEFT, padx=2)

        at_frame = tk.Frame(parent, bg='#2d2d2d')
        at_frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(at_frame, text="Percentile %:", bg='#2d2d2d', fg='white',
                 font=('Arial', 8)).pack(side=tk.LEFT)
        self.entry_label_pct = tk.Entry(at_frame, width=4, bg='#3d3d3d', fg='white',
                                         insertbackground='white')
        self.entry_label_pct.insert(0, "25")
        self.entry_label_pct.pack(side=tk.LEFT, padx=3)
        tk.Label(at_frame, text="ATR Mult:", bg='#2d2d2d', fg='white',
                 font=('Arial', 8)).pack(side=tk.LEFT)
        self.entry_atr_mult = tk.Entry(at_frame, width=5, bg='#3d3d3d', fg='white',
                                        insertbackground='white')
        self.entry_atr_mult.insert(0, "1.0")
        self.entry_atr_mult.pack(side=tk.LEFT, padx=3)

        # Diverjans Lookback
        div_frame = tk.Frame(parent, bg='#2d2d2d')
        div_frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(div_frame, text="Div. Lookback:", bg='#2d2d2d', fg='#f44336',
                 font=('Arial', 8, 'bold')).pack(side=tk.LEFT)
        self.entry_div_lookback = tk.Entry(div_frame, width=5, bg='#3d3d3d', fg='white',
                                            insertbackground='white')
        self.entry_div_lookback.insert(0, "20")
        self.entry_div_lookback.pack(side=tk.LEFT, padx=3)
        tk.Label(div_frame, text="bar", bg='#2d2d2d', fg='#aaaaaa',
                 font=('Arial', 8)).pack(side=tk.LEFT)

        # Model Preset
        model_frame = tk.Frame(parent, bg='#2d2d2d')
        model_frame.pack(fill=tk.X, padx=10, pady=3)
        tk.Label(model_frame, text="🧠 Model:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9, 'bold')).pack(side=tk.LEFT)
        self.var_model_preset = tk.StringVar(value='CONSERVATIVE')
        for preset_txt, preset_val, preset_clr in [
            ('Agresif', 'AGGRESSIVE',   '#f44336'),
            ('Dengeli', 'BALANCED',     '#FF9800'),
            ('Güvenli', 'CONSERVATIVE', '#4CAF50'),
        ]:
            tk.Radiobutton(model_frame, text=preset_txt, variable=self.var_model_preset,
                           value=preset_val, bg='#2d2d2d', fg=preset_clr,
                           selectcolor='#1e1e1e', font=('Arial', 8, 'bold'),
                           command=self._on_model_preset_change).pack(side=tk.LEFT, padx=2)

        # Walk-Forward
        wf_frame = tk.Frame(parent, bg='#2d2d2d')
        wf_frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(wf_frame, text="WF Pencere (gün):", bg='#2d2d2d', fg='white',
                 font=('Arial', 8)).pack(side=tk.LEFT)
        self.entry_wf_window = tk.Entry(wf_frame, width=5, bg='#3d3d3d', fg='white',
                                         insertbackground='white')
        self.entry_wf_window.insert(0, "60")
        self.entry_wf_window.pack(side=tk.LEFT, padx=3)
        tk.Label(wf_frame, text="Adım:", bg='#2d2d2d', fg='white',
                 font=('Arial', 8)).pack(side=tk.LEFT)
        self.entry_wf_step = tk.Entry(wf_frame, width=5, bg='#3d3d3d', fg='white',
                                       insertbackground='white')
        self.entry_wf_step.insert(0, "20")
        self.entry_wf_step.pack(side=tk.LEFT, padx=3)

        # ── BE & Trailing Stop Panel ──
        stops_frame = tk.LabelFrame(parent, text="🛡️ BE & Trailing Stop",
                                    bg='#2d2d2d', fg='#FFD700', font=('Arial', 10, 'bold'))
        stops_frame.pack(fill=tk.X, padx=10, pady=10)

        self.var_breakeven = tk.BooleanVar(value=True)
        tk.Checkbutton(stops_frame, text="Breakeven (SL → Entry)",
                       variable=self.var_breakeven, bg='#2d2d2d', fg='white',
                       selectcolor='#1e1e1e', font=('Arial', 9, 'bold'),
                       command=self._apply_stop_settings).pack(anchor='w', padx=10, pady=(8, 2))

        be_row = tk.Frame(stops_frame, bg='#2d2d2d')
        be_row.pack(fill=tk.X, padx=15, pady=2)
        tk.Label(be_row, text="Tetik (ATR×):", bg='#2d2d2d', fg='white',
                 font=('Arial', 8), width=12, anchor='w').pack(side=tk.LEFT)
        self.entry_be_trigger = tk.Entry(be_row, width=5, bg='#3d3d3d', fg='white',
                                          insertbackground='white', font=('Arial', 9))
        self.entry_be_trigger.insert(0, "1.0")
        self.entry_be_trigger.pack(side=tk.LEFT, padx=3)
        tk.Label(be_row, text="Buffer (ATR×):", bg='#2d2d2d', fg='white',
                 font=('Arial', 8), width=12, anchor='w').pack(side=tk.LEFT, padx=(10, 0))
        self.entry_be_buffer = tk.Entry(be_row, width=5, bg='#3d3d3d', fg='white',
                                         insertbackground='white', font=('Arial', 9))
        self.entry_be_buffer.insert(0, "0.1")
        self.entry_be_buffer.pack(side=tk.LEFT, padx=3)

        tk.Frame(stops_frame, height=1, bg='#444').pack(fill=tk.X, padx=10, pady=5)

        self.var_trailing = tk.BooleanVar(value=True)
        tk.Checkbutton(stops_frame, text="Trailing Stop",
                       variable=self.var_trailing, bg='#2d2d2d', fg='white',
                       selectcolor='#1e1e1e', font=('Arial', 9, 'bold'),
                       command=self._apply_stop_settings).pack(anchor='w', padx=10, pady=(2, 2))

        tr_row = tk.Frame(stops_frame, bg='#2d2d2d')
        tr_row.pack(fill=tk.X, padx=15, pady=2)
        tk.Label(tr_row, text="Aktivasyon (ATR×):", bg='#2d2d2d', fg='white',
                 font=('Arial', 8), width=16, anchor='w').pack(side=tk.LEFT)
        self.entry_trail_activation = tk.Entry(tr_row, width=5, bg='#3d3d3d', fg='white',
                                                insertbackground='white', font=('Arial', 9))
        self.entry_trail_activation.insert(0, "2.0")
        self.entry_trail_activation.pack(side=tk.LEFT, padx=3)
        tk.Label(tr_row, text="Mesafe (ATR×):", bg='#2d2d2d', fg='white',
                 font=('Arial', 8), width=14, anchor='w').pack(side=tk.LEFT, padx=(8, 0))
        self.entry_trail_distance = tk.Entry(tr_row, width=5, bg='#3d3d3d', fg='white',
                                              insertbackground='white', font=('Arial', 9))
        self.entry_trail_distance.insert(0, "1.0")
        self.entry_trail_distance.pack(side=tk.LEFT, padx=3)

        tk.Button(stops_frame, text="✅ Uygula", command=self._apply_stop_settings,
                  bg='#4CAF50', fg='white', font=('Arial', 9, 'bold')
                  ).pack(pady=(5, 8), padx=10, fill=tk.X)
        self.lbl_stops_status = tk.Label(stops_frame,
                                          text="BE: 1.0ATR buf=0.1 | Trail: akt=2.0 mes=1.0ATR",
                                          bg='#2d2d2d', fg='#aaaaaa', font=('Arial', 8))
        self.lbl_stops_status.pack(padx=10, pady=(0, 6))

        # Progress bar
        progress_frame = tk.Frame(parent, bg='#2d2d2d')
        progress_frame.pack(fill=tk.X, padx=10, pady=10)
        self.progress = ttk.Progressbar(progress_frame, mode='determinate',
                                         maximum=100, value=0,
                                         style='green.Horizontal.TProgressbar')
        self.progress.pack(fill=tk.X, side=tk.LEFT, expand=True)
        self.lbl_progress = tk.Label(progress_frame, text="0%",
                                      bg='#2d2d2d', fg='#FFD700',
                                      font=('Arial', 9, 'bold'), width=6)
        self.lbl_progress.pack(side=tk.RIGHT, padx=(5, 0))
        self.lbl_progress_detail = tk.Label(parent, text="", bg='#2d2d2d',
                                             fg='#aaaaaa', font=('Arial', 8), anchor='w')
        self.lbl_progress_detail.pack(fill=tk.X, padx=10)

        # ── Config Management ──
        config_frame = tk.LabelFrame(parent, text="Konfigürasyon", bg='#2d2d2d',
                                     fg='white', font=('Arial', 10, 'bold'))
        config_frame.pack(fill=tk.X, padx=10, pady=10)
        for text, cmd, color in [
            ("💾 Ayarları Kaydet",   self.save_current_config, '#2196F3'),
            ("📂 Ayarları Yükle",    self.load_saved_config,   '#FF9800'),
            ("⚡ Otomatik Optimize", self.auto_optimize,        '#9C27B0'),
            ("📋 Kayıtlı Ayarlar",  self.show_saved_configs,   '#607D8B'),
        ]:
            tk.Button(config_frame, text=text, command=cmd, bg=color,
                      fg='white', font=('Arial', 9)).pack(pady=5, padx=10, fill=tk.X)

    def create_results_panel(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.tab_summary = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_summary, text='📊 Özet')
        self.create_summary_tab()

        self.tab_equity = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_equity, text='📈 Equity')

        self.tab_trades = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_trades, text='💰 Trades')

        self.tab_analysis = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_analysis, text='📉 Analiz')

        self.tab_indicators = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_indicators, text='🎯 İndikatör Analizi')

        self.tab_live = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.tab_live, text='🔴 CANLI TRADİNG')
        self.create_live_trading_tab()

    def create_log_panel(self, parent):
        log_frame = tk.LabelFrame(parent, text="📋 Log & İşlem Geçmişi",
                                  bg='#2d2d2d', fg='white', font=('Arial', 11, 'bold'))
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.text_log = tk.Text(log_frame, bg='#1e1e1e', fg='#00ff00',
                                font=('Courier', 9), wrap=tk.WORD)
        self.text_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5, side=tk.LEFT)
        scrollbar = tk.Scrollbar(log_frame, command=self.text_log.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.text_log.config(yscrollcommand=scrollbar.set)
        tk.Button(parent, text="🗑️ Log Temizle", command=self.clear_log,
                  bg='#607D8B', fg='white', font=('Arial', 9)
                  ).pack(pady=5, padx=10, fill=tk.X)

    def create_summary_tab(self):
        cards_frame = tk.Frame(self.tab_summary, bg='#2d2d2d')
        cards_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        self.metric_labels = {}
        metrics_config = [
            ('💰 Getiri',     'total_return',   '%'),
            ('📊 Trades',     'total_trades',   ''),
            ('✅ Kazanan',    'winning_trades', ''),
            ('❌ Kaybeden',   'losing_trades',  ''),
            ('🎯 Win Rate',   'win_rate',       '%'),
            ('💎 PF',         'profit_factor',  ''),
            ('📉 Max DD',     'max_drawdown',   '%'),
            ('📅 Günlük DD',  'daily_max_dd',   '%'),
            ('⚡ Sharpe',     'sharpe_ratio',   ''),
            ('🔍 Ind. Score', 'avg_ind_score',  ''),
        ]
        row, col = 0, 0
        for title, key, unit in metrics_config:
            card = tk.Frame(cards_frame, bg='#3d3d3d', relief=tk.RAISED, bd=2)
            card.grid(row=row, column=col, padx=10, pady=10, sticky='nsew')
            ttk.Label(card, text=title, font=('Arial', 10)).pack(pady=5)
            value_label = tk.Label(card, text="--", font=('Arial', 18, 'bold'),
                                   bg='#3d3d3d', fg='#4CAF50')
            value_label.pack(pady=10)
            self.metric_labels[key] = (value_label, unit)
            col += 1
            if col > 4:
                col = 0
                row += 1
        for i in range(3):
            cards_frame.grid_rowconfigure(i, weight=1)
        for i in range(5):
            cards_frame.grid_columnconfigure(i, weight=1)

    def create_live_trading_tab(self):
        main_container = tk.Frame(self.tab_live, bg='#2d2d2d')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        control_frame = tk.LabelFrame(main_container, text="🎮 Kontrol Paneli",
                                      bg='#2d2d2d', fg='white', font=('Arial', 12, 'bold'))
        control_frame.pack(fill=tk.X, pady=10)

        status_frame = tk.Frame(control_frame, bg='#2d2d2d')
        status_frame.pack(fill=tk.X, padx=10, pady=10)
        tk.Label(status_frame, text="Durum:", bg='#2d2d2d', fg='white',
                 font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        self.lbl_live_status = tk.Label(status_frame, text="● Durdu",
                                         bg='#2d2d2d', fg='#f44336', font=('Arial', 12, 'bold'))
        self.lbl_live_status.pack(side=tk.LEFT, padx=10)

        btn_frame = tk.Frame(control_frame, bg='#2d2d2d')
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        self.btn_live_start = tk.Button(btn_frame, text="▶️  BAŞLAT",
                                         command=self.start_live_trading,
                                         bg='#4CAF50', fg='white', font=('Arial', 11, 'bold'),
                                         width=15, height=2)
        self.btn_live_start.pack(side=tk.LEFT, padx=5)
        self.btn_live_pause = tk.Button(btn_frame, text="⏸️  DURAKLAT",
                                         command=self.pause_live_trading,
                                         bg='#FF9800', fg='white', font=('Arial', 11, 'bold'),
                                         width=15, height=2, state=tk.DISABLED)
        self.btn_live_pause.pack(side=tk.LEFT, padx=5)
        self.btn_live_stop = tk.Button(btn_frame, text="⏹️  DURDUR",
                                        command=self.stop_live_trading,
                                        bg='#f44336', fg='white', font=('Arial', 11, 'bold'),
                                        width=15, height=2, state=tk.DISABLED)
        self.btn_live_stop.pack(side=tk.LEFT, padx=5)
        self.btn_emergency = tk.Button(btn_frame, text="🚨 ACİL DUR",
                                        command=self.emergency_stop,
                                        bg='#b71c1c', fg='white', font=('Arial', 11, 'bold'),
                                        width=15, height=2)
        self.btn_emergency.pack(side=tk.LEFT, padx=5)

        mode_frame = tk.Frame(control_frame, bg='#2d2d2d')
        mode_frame.pack(fill=tk.X, padx=10, pady=10)
        tk.Label(mode_frame, text="Trading Modu:", bg='#2d2d2d', fg='white',
                 font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        self.var_auto_trade = tk.BooleanVar(value=False)
        tk.Radiobutton(mode_frame, text="✋ Manuel Onay", variable=self.var_auto_trade,
                       value=False, bg='#2d2d2d', fg='white', selectcolor='#FF9800',
                       font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(mode_frame, text="🤖 Otomatik", variable=self.var_auto_trade,
                       value=True, bg='#2d2d2d', fg='white', selectcolor='#4CAF50',
                       font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)
        tk.Label(mode_frame, text="⚠️  Otomatik modda gerçek paradan işlem açılır!",
                 bg='#2d2d2d', fg='#FF5722', font=('Arial', 9, 'italic')
                 ).pack(side=tk.LEFT, padx=20)

        # Pozisyon Büyüklüğü
        pos_size_frame = tk.LabelFrame(control_frame, text="📐 Pozisyon Büyüklüğü",
                                       bg='#2d2d2d', fg='#FFD700', font=('Arial', 10, 'bold'))
        pos_size_frame.pack(fill=tk.X, padx=10, pady=(5, 10))

        row1 = tk.Frame(pos_size_frame, bg='#2d2d2d')
        row1.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(row1, text="Mod:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9, 'bold'), width=12, anchor='w').pack(side=tk.LEFT)
        self.var_lot_mode = tk.StringVar(value=self.config.LOT_MODE)
        for txt, val in [("Sabit Lot", 'FIXED'), ("Risk %", 'RISK_PCT'), ("ATR Bazlı", 'ATR_BASED')]:
            tk.Radiobutton(row1, text=txt, variable=self.var_lot_mode, value=val,
                           bg='#2d2d2d', fg='white', selectcolor='#FF9800',
                           font=('Arial', 9), command=self._on_lot_mode_change
                           ).pack(side=tk.LEFT, padx=5)
        self.lbl_lot_mode_desc = tk.Label(row1, text="", bg='#2d2d2d', fg='#aaaaaa',
                                           font=('Arial', 8, 'italic'))
        self.lbl_lot_mode_desc.pack(side=tk.LEFT, padx=10)

        row2 = tk.Frame(pos_size_frame, bg='#2d2d2d')
        row2.pack(fill=tk.X, padx=10, pady=5)

        self.frame_fixed_lot = tk.Frame(row2, bg='#2d2d2d')
        tk.Label(self.frame_fixed_lot, text="Sabit Lot:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9), width=12, anchor='w').pack(side=tk.LEFT)
        self.entry_fixed_lot = tk.Entry(self.frame_fixed_lot, width=8, bg='#3d3d3d', fg='white',
                                         font=('Arial', 9), insertbackground='white', justify='center')
        self.entry_fixed_lot.insert(0, str(self.config.FIXED_LOT))
        self.entry_fixed_lot.pack(side=tk.LEFT, padx=3)

        self.frame_risk_pct = tk.Frame(row2, bg='#2d2d2d')
        tk.Label(self.frame_risk_pct, text="Risk / Trade:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9), width=12, anchor='w').pack(side=tk.LEFT)
        self.entry_live_risk = tk.Entry(self.frame_risk_pct, width=8, bg='#3d3d3d', fg='white',
                                         font=('Arial', 9), insertbackground='white', justify='center')
        self.entry_live_risk.insert(0, str(self.config.LIVE_RISK_PCT * 100))
        self.entry_live_risk.pack(side=tk.LEFT, padx=3)

        self.frame_atr_mult = tk.Frame(row2, bg='#2d2d2d')
        tk.Label(self.frame_atr_mult, text="ATR SL Çarpanı:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9), width=12, anchor='w').pack(side=tk.LEFT)
        self.entry_atr_sl_mult = tk.Entry(self.frame_atr_mult, width=8, bg='#3d3d3d', fg='white',
                                           font=('Arial', 9), insertbackground='white', justify='center')
        self.entry_atr_sl_mult.insert(0, str(self.config.ATR_SL_MULTIPLIER))
        self.entry_atr_sl_mult.pack(side=tk.LEFT, padx=3)

        row3 = tk.Frame(pos_size_frame, bg='#2d2d2d')
        row3.pack(fill=tk.X, padx=10, pady=(0, 5))
        tk.Label(row3, text="Max Lot:", bg='#2d2d2d', fg='white',
                 font=('Arial', 9), width=12, anchor='w').pack(side=tk.LEFT)
        self.entry_max_lot = tk.Entry(row3, width=8, bg='#3d3d3d', fg='white',
                                       font=('Arial', 9), insertbackground='white', justify='center')
        self.entry_max_lot.insert(0, str(self.config.MAX_LOT))
        self.entry_max_lot.pack(side=tk.LEFT, padx=3)
        tk.Button(row3, text="🔍 Önizle", command=self._preview_lot_calculation,
                  bg='#555555', fg='white', font=('Arial', 8, 'bold')
                  ).pack(side=tk.RIGHT, padx=5)

        self._on_lot_mode_change()

        # Manuel Onay
        self.approval_frame = tk.LabelFrame(main_container, text="✋ Manuel Onay Paneli",
                                             bg='#2d2d2d', fg='white', font=('Arial', 11, 'bold'))
        self.lbl_signal_info = tk.Label(self.approval_frame, text="Sinyal bekleniyor...",
                                         bg='#2d2d2d', fg='#FFD700',
                                         font=('Courier', 10), justify='left')
        self.lbl_signal_info.pack(padx=20, pady=20)
        approve_btn_frame = tk.Frame(self.approval_frame, bg='#2d2d2d')
        approve_btn_frame.pack(pady=10)
        self.btn_approve = tk.Button(approve_btn_frame, text="✅ ONAYLA & AÇ",
                                      command=self.approve_signal, bg='#4CAF50', fg='white',
                                      font=('Arial', 11, 'bold'), width=20, height=2, state=tk.DISABLED)
        self.btn_approve.pack(side=tk.LEFT, padx=10)
        self.btn_reject = tk.Button(approve_btn_frame, text="❌ REDDET",
                                     command=self.reject_signal, bg='#f44336', fg='white',
                                     font=('Arial', 11, 'bold'), width=20, height=2, state=tk.DISABLED)
        self.btn_reject.pack(side=tk.LEFT, padx=10)

        # Alt istatistikler
        bottom_frame = tk.Frame(main_container, bg='#2d2d2d')
        bottom_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        positions_frame = tk.LabelFrame(bottom_frame, text="📊 Açık Pozisyonlar",
                                         bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'))
        positions_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.text_positions = tk.Text(positions_frame, height=15, bg='#1e1e1e', fg='#00ff00',
                                       font=('Courier', 9))
        self.text_positions.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        stats_frame = tk.LabelFrame(bottom_frame, text="📈 Canlı İstatistikler",
                                     bg='#2d2d2d', fg='white', font=('Arial', 10, 'bold'))
        stats_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.text_live_stats = tk.Text(stats_frame, height=15, bg='#1e1e1e', fg='#FFD700',
                                        font=('Courier', 9))
        self.text_live_stats.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)


    # ── Utility ────────────────────────────────────────────────────────────

    def _sync_entry(self, entry_widget, value):
        entry_widget.delete(0, tk.END)
        entry_widget.insert(0, value)

    def set_progress(self, value: float, detail: str = ""):
        def _update():
            val = max(0, min(100, value))
            self.progress['value'] = val
            self.lbl_progress.config(text=f"{val:.0f}%")
            if detail:
                self.lbl_progress_detail.config(text=detail)
        try:
            self.window.after(0, _update)
        except Exception:
            pass

    def reset_progress(self):
        def _reset():
            self.progress['value'] = 0
            self.lbl_progress.config(text="0%")
            self.lbl_progress_detail.config(text="")
        try:
            self.window.after(0, _reset)
        except Exception:
            pass

    def _toggle_paper_trading(self):
        self.config.PAPER_TRADING = self.var_paper_trading.get()
        self.log(f"{'📄 Paper' if self.config.PAPER_TRADING else '💰 Gerçek'} Trading Modu aktif!")

    def _toggle_feature_selection(self):
        self.config.USE_FEATURE_SELECTION = self.var_feature_selection.get()
        self.log(f"Feature Selection: {'Aktif' if self.config.USE_FEATURE_SELECTION else 'Kapalı'}")

    def _on_label_mode_change(self):
        self.config.LABEL_MODE = self.var_label_mode.get()
        self.log(f"Label Mode: {self.config.LABEL_MODE}")

    def _on_model_preset_change(self):
        preset = self.var_model_preset.get()
        self.config.MODEL_PRESET = preset
        params = self.config.MODEL_PRESETS[preset]
        self.log(f"🧠 Model Preset: {preset} depth={params['max_depth']} leaf={params['min_samples_leaf']}")

    def _apply_stop_settings(self):
        try:
            self.config.USE_BREAKEVEN           = self.var_breakeven.get()
            self.config.BREAKEVEN_TRIGGER_ATR   = float(self.entry_be_trigger.get())
            self.config.BREAKEVEN_BUFFER_ATR    = float(self.entry_be_buffer.get())
            self.config.USE_TRAILING_STOP       = self.var_trailing.get()
            self.config.TRAILING_ACTIVATION_ATR = float(self.entry_trail_activation.get())
            self.config.TRAILING_DISTANCE_ATR   = float(self.entry_trail_distance.get())
            parts = []
            if self.config.USE_BREAKEVEN:
                parts.append(f"BE: {self.config.BREAKEVEN_TRIGGER_ATR}ATR buf={self.config.BREAKEVEN_BUFFER_ATR}ATR")
            if self.config.USE_TRAILING_STOP:
                parts.append(f"Trail: akt={self.config.TRAILING_ACTIVATION_ATR}ATR mes={self.config.TRAILING_DISTANCE_ATR}ATR")
            status = " | ".join(parts) if parts else "Her ikisi de kapalı"
            self.lbl_stops_status.config(text=status)
            self.log(f"🛡️ Stop ayarları: {status}")
        except ValueError as e:
            self.log(f"❌ Stop ayarı hatası: {e}")

    def _on_lot_mode_change(self):
        mode = self.var_lot_mode.get()
        self.frame_fixed_lot.pack_forget()
        self.frame_risk_pct.pack_forget()
        self.frame_atr_mult.pack_forget()
        if mode == 'FIXED':
            self.frame_fixed_lot.pack(side=tk.LEFT, padx=5)
            self.lbl_lot_mode_desc.config(text="Her trade sabit lot")
        elif mode == 'RISK_PCT':
            self.frame_risk_pct.pack(side=tk.LEFT, padx=5)
            self.frame_atr_mult.pack(side=tk.LEFT, padx=15)
            self.lbl_lot_mode_desc.config(text="Bakiye × Risk% / SL mesafesi")
        elif mode == 'ATR_BASED':
            self.frame_risk_pct.pack(side=tk.LEFT, padx=5)
            self.frame_atr_mult.pack(side=tk.LEFT, padx=15)
            self.lbl_lot_mode_desc.config(text="ATR volatiliteye göre dinamik")

    def _apply_lot_settings_to_config(self):
        try:
            self.config.LOT_MODE          = self.var_lot_mode.get()
            self.config.FIXED_LOT         = max(0.01, float(self.entry_fixed_lot.get()))
            self.config.LIVE_RISK_PCT     = max(0.001, min(0.10, float(self.entry_live_risk.get()) / 100))
            self.config.ATR_SL_MULTIPLIER = max(0.5,  min(10.0, float(self.entry_atr_sl_mult.get())))
            self.config.MAX_LOT           = max(0.01, float(self.entry_max_lot.get()))
            self.log(f"✅ Lot: mode={self.config.LOT_MODE} risk={self.config.LIVE_RISK_PCT*100:.1f}% "
                     f"ATR×{self.config.ATR_SL_MULTIPLIER} max={self.config.MAX_LOT}")
        except ValueError as e:
            self.log(f"❌ Lot ayarı hatası: {e}")

    def _preview_lot_calculation(self):
        if not self.mt5_fetcher.connected:
            messagebox.showwarning("Uyarı", "Önce MT5'e bağlanın!")
            return
        self._apply_lot_settings_to_config()
        symbol = self.combo_symbol.get()
        try:
            account_info = mt5.account_info()
            symbol_info  = mt5.symbol_info(symbol)
            if not account_info or not symbol_info:
                self.log("❌ Account/Symbol bilgisi alınamadı")
                return
            mode_map = {"SCALPING": mt5.TIMEFRAME_M1, "DAY_TRADING": mt5.TIMEFRAME_M5,
                        "SWING": mt5.TIMEFRAME_M15}
            tf    = mode_map.get(self.trading_mode.get(), mt5.TIMEFRAME_M5)
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, 200)
            if rates is None or len(rates) < 50:
                self.log("❌ ATR için yeterli veri yok")
                return
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)
            df = TechnicalIndicators.calculate_all(df)
            current_price = df['close'].iloc[-1]
            atr           = df['atr'].iloc[-1]
            self.log(f"\n{'='*60}")
            self.log(f"🔍 LOT HESAPLAMA ÖNİZLEME — {symbol}")
            self.log(f"   Bakiye: ${account_info.balance:,.2f}")
            self.log(f"   Fiyat: {current_price:.5f} | ATR: {atr:.5f}")
            temp_trader      = LiveTrader(self.config, self.model, account_info.balance)
            temp_trader.log  = self.log
            lot = temp_trader.calculate_position_size(symbol, atr=atr, current_price=current_price)
            self.log(f"   ✅ Hesaplanan lot: {lot}")
            self.log(f"   Nominal: ${lot * symbol_info.trade_contract_size * current_price:,.0f}")
            self.log(f"{'='*60}")
        except Exception as e:
            self.log(f"❌ Önizleme hatası: {e}")

    def log(self, message):
        def _log():
            self.text_log.insert(tk.END, f"{message}\n")
            self.text_log.see(tk.END)
        try:
            self.window.after(0, _log)
        except Exception:
            print(message)

    def clear_log(self):
        self.text_log.delete(1.0, tk.END)
        self.log("✅ Log temizlendi")

    def update_mode_description(self):
        mode = self.trading_mode.get()
        descriptions = {
            'SCALPING':    "⚡ M1-M5-M15-H1  | 15 trade/gün | 0.2% hedef",
            'DAY_TRADING': "📊 M5-M15-H1-H4  |  8 trade/gün | 0.4% hedef",
            'SWING':       "📈 M15-H1-H4-D1  |  3 trade/gün | 0.8% hedef"
        }
        self.lbl_mode_desc.config(text=descriptions.get(mode, ""))

    def load_mode_parameters(self):
        self.entry_threshold.delete(0, tk.END)
        self.entry_threshold.insert(0, str(self.config.PROFIT_THRESHOLD * 100))
        self.scale_threshold.set(self.config.PROFIT_THRESHOLD * 100)
        self.spin_forward.delete(0, tk.END)
        self.spin_forward.insert(0, self.config.FORWARD_PERIODS)
        self.entry_confidence.delete(0, tk.END)
        self.entry_confidence.insert(0, str(self.config.MIN_CONFIDENCE * 100))
        self.scale_confidence.set(self.config.MIN_CONFIDENCE * 100)
        self.entry_risk.delete(0, tk.END)
        self.entry_risk.insert(0, str(self.config.POSITION_RISK_PCT * 100))

    # ── İşlemler ────────────────────────────────────────────────────────────

    def connect_mt5(self):
        self.log("MT5'e bağlanılıyor...")
        success, message = self.mt5_fetcher.connect()
        if success:
            self.log(f"✅ {message}")
            self.lbl_connection.config(text="✅ Bağlı", foreground='green')
            self.btn_connect.config(state=tk.DISABLED)
            symbols_dict = self.mt5_fetcher.get_available_symbols()
            if symbols_dict and symbols_dict.get('all'):
                self.combo_symbol['values'] = symbols_dict['all']
                self.log(f"✅ {len(symbols_dict['all'])} sembol yüklendi")
        else:
            self.log(f"❌ {message}")
            messagebox.showerror("Hata", message)

    def change_trading_mode(self):
        mode = self.trading_mode.get()
        self.config.set_mode(mode)
        self.update_mode_description()
        self.load_mode_parameters()
        self.log(f"\n🎯 Trading Mode: {mode} — Parametreler güncellendi")

    def apply_parameters(self):
        try:
            threshold  = float(self.entry_threshold.get()) / 100
            forward    = int(self.spin_forward.get())
            confidence = float(self.entry_confidence.get()) / 100
            risk       = float(self.entry_risk.get()) / 100
            adaptive   = self.var_adaptive.get()
            ind_score  = float(self.entry_ind_score.get())

            if not (0.001 <= threshold <= 0.05):
                raise ValueError("Profit Threshold 0.1% - 5% arası olmalı!")
            if not (5 <= forward <= 100):
                raise ValueError("Forward Periods 5-100 arası olmalı!")
            if not (0.5 <= confidence <= 0.95):
                raise ValueError("Min Confidence 50%-95% arası olmalı!")
            if not (0.001 <= risk <= 0.05):
                raise ValueError("Position Risk 0.1%-5% arası olmalı!")
            if not (0.10 <= ind_score <= 0.90):
                raise ValueError("Min Ind. Score 0.10-0.90 arası olmalı!")

            self.config.PROFIT_THRESHOLD     = threshold
            self.config.FORWARD_PERIODS      = forward
            self.config.MIN_CONFIDENCE       = confidence
            self.config.POSITION_RISK_PCT    = risk
            self.config.USE_ADAPTIVE_STOPS   = adaptive
            self.config.MIN_INDICATOR_SCORE  = ind_score

            try:
                self.config.DIV_LOOKBACK = int(self.entry_div_lookback.get())
            except (ValueError, AttributeError):
                pass

            self._apply_stop_settings()
            self.model = MLModel(self.config)
            self.log("\n✅ Parametreler uygulandı!")
            messagebox.showinfo("Başarılı", "Parametreler uygulandı!\nModeli yeniden eğitin.")
        except ValueError as e:
            messagebox.showerror("Hata", str(e))

    def reset_parameters(self):
        default_config = Config(self.trading_mode.get())
        self.entry_threshold.delete(0, tk.END)
        self.entry_threshold.insert(0, str(default_config.PROFIT_THRESHOLD * 100))
        self.scale_threshold.set(default_config.PROFIT_THRESHOLD * 100)
        self.spin_forward.delete(0, tk.END)
        self.spin_forward.insert(0, default_config.FORWARD_PERIODS)
        self.entry_confidence.delete(0, tk.END)
        self.entry_confidence.insert(0, str(default_config.MIN_CONFIDENCE * 100))
        self.scale_confidence.set(default_config.MIN_CONFIDENCE * 100)
        self.entry_risk.delete(0, tk.END)
        self.entry_risk.insert(0, str(default_config.POSITION_RISK_PCT * 100))
        self.var_adaptive.set(default_config.USE_ADAPTIVE_STOPS)
        self.entry_ind_score.delete(0, tk.END)
        self.entry_ind_score.insert(0, str(default_config.MIN_INDICATOR_SCORE))
        self.scale_ind_score.set(default_config.MIN_INDICATOR_SCORE)
        self.log("\n🔄 Varsayılan parametreler yüklendi!")
        messagebox.showinfo("Bilgi", "Varsayılan parametreler yüklendi.")

    def fetch_data(self):
        if not self.mt5_fetcher.connected:
            messagebox.showwarning("Uyarı", "Önce MT5'e bağlanın!")
            return
        symbol     = self.combo_symbol.get()
        start_date = self.date_start.get_date()
        end_date   = self.date_end.get_date()
        mode       = self.trading_mode.get()
        self.log(f"📥 {symbol} verisi çekiliyor ({mode})...")
        self.reset_progress()

        def fetch_thread():
            try:
                start_dt = datetime.combine(start_date, datetime.min.time())
                end_dt   = datetime.combine(end_date,   datetime.max.time())
                self.set_progress(5, f"{symbol} hazırlanıyor...")
                def on_tf_progress(tf_name, tf_idx, total):
                    pct = 5 + (tf_idx / total) * 90
                    self.set_progress(pct, f"{tf_name} çekiliyor... ({tf_idx}/{total})")
                data = self.mt5_fetcher.fetch_all_timeframes(
                    symbol, start_dt, end_dt,
                    log_callback=self.log, mode=mode,
                    progress_callback=on_tf_progress)
                with self._data_lock:
                    self.data_dict = data
                self.set_progress(100, "✅ Veri çekme tamamlandı!")
                self.log(f"✅ {len(data)} timeframe çekildi")
            except Exception as e:
                self.log(f"❌ Hata: {str(e)}")

        threading.Thread(target=fetch_thread, daemon=True).start()

    def train_model(self):
        if self.data_dict is None:
            messagebox.showwarning("Uyarı", "Önce veri çekin!")
            return
        self.log("\n🤖 Model eğitiliyor...")
        self.reset_progress()

        if hasattr(self, 'var_label_mode'):
            self.config.LABEL_MODE = self.var_label_mode.get()
            try: self.config.LABEL_PERCENTILE = int(self.entry_label_pct.get())
            except (ValueError, AttributeError): pass
            try: self.config.ADAPTIVE_THRESHOLD_ATR_MULT = float(self.entry_atr_mult.get())
            except (ValueError, AttributeError): pass
            try: self.config.DIV_LOOKBACK = int(self.entry_div_lookback.get())
            except (ValueError, AttributeError): pass
        if hasattr(self, 'var_model_preset'):
            self.config.MODEL_PRESET = self.var_model_preset.get()
        try:
            self.config.MIN_INDICATOR_SCORE = float(self.entry_ind_score.get())
        except (ValueError, AttributeError):
            pass

        def train_thread():
            try:
                self.model = MLModel(self.config)
                with self._data_lock:
                    data = self.data_dict
                self.set_progress(10, "Feature'lar hazırlanıyor...")
                metrics = self.model.train(data, log_callback=self.log,
                                           progress_callback=self.set_progress)
                self.set_progress(100, "✅ Eğitim tamamlandı!")
                self.window.after(0, lambda: self._show_train_results(metrics))
            except Exception as e:
                self.log(f"❌ Hata: {str(e)}")

        threading.Thread(target=train_thread, daemon=True).start()

    def _show_train_results(self, metrics):
        self.log(f"\n✅ Eğitim tamamlandı!")
        self.log(f"   Model: {metrics.get('model_preset', 'N/A')}")
        self.log(f"   Train: {metrics['train_accuracy']:.4f}")
        self.log(f"   Test:  {metrics['test_accuracy']:.4f}")
        self.log(f"   CV:    {metrics.get('cv_mean',0):.4f} ± {metrics.get('cv_std',0):.4f}")
        self.log(f"   Gap:   {metrics['score_gap']:.4f}")
        self.log(f"   BUY:{metrics['buy_signals']:,} SELL:{metrics['sell_signals']:,}")
        gap = metrics['score_gap']
        if gap > 0.10:
            self.log(f"   ❌ OVERFIT! → CONSERVATIVE deneyin")
        elif gap > 0.05:
            self.log(f"   ⚠️  Hafif overfit")
        else:
            self.log(f"   ✅ İyi genelleştirme")

    def run_backtest(self):
        if not self.model.trained:
            messagebox.showwarning("Uyarı", "Önce modeli eğitin!")
            return
        initial_capital = float(self.entry_capital.get())
        self.log("📊 Backtest başlıyor...")
        self.reset_progress()

        def backtest_thread():
            try:
                self.backtester = Backtester(initial_capital, self.config)
                with self._data_lock:
                    data = self.data_dict
                self.set_progress(5, "Backtest başlatılıyor...")
                results = self.backtester.run(data, self.model,
                                               progress_callback=self.set_progress)
                with self._data_lock:
                    self.backtest_results = results
                self.set_progress(100, "✅ Backtest tamamlandı!")
                self.log("✅ Backtest tamamlandı!")
                if 'error' not in results:
                    self.window.after(0, self._update_all_gui)
                else:
                    self.log(f"⚠️ {results['error']}")
            except Exception as e:
                self.log(f"❌ Hata: {str(e)}")

        threading.Thread(target=backtest_thread, daemon=True).start()

    def run_walk_forward(self):
        if self.data_dict is None:
            messagebox.showwarning("Uyarı", "Önce veri çekin!")
            return
        if not self.model.trained:
            messagebox.showwarning("Uyarı", "Önce modeli eğitin!")
            return
        initial_capital = float(self.entry_capital.get())
        try:
            self.config.WALK_FORWARD_WINDOW = int(self.entry_wf_window.get())
            self.config.WALK_FORWARD_STEP   = int(self.entry_wf_step.get())
        except ValueError:
            messagebox.showwarning("Uyarı", "Walk-Forward ayarları sayı olmalı!")
            return
        self.log("\n📈 Walk-Forward Analysis başlıyor...")
        self.reset_progress()

        def wf_thread():
            try:
                analyzer = WalkForwardAnalyzer(self.config, initial_capital)
                with self._data_lock:
                    data = self.data_dict
                results = analyzer.run(data, log_callback=self.log,
                                       progress_callback=self.set_progress)
                if 'error' not in results:
                    self.set_progress(100, "✅ Walk-Forward tamamlandı!")
                    self.window.after(0, lambda: self._show_walk_forward_results(results))
                else:
                    self.log(f"⚠️ {results['error']}")
            except Exception as e:
                self.log(f"❌ Hata: {str(e)}")

        threading.Thread(target=wf_thread, daemon=True).start()

    # ── GUI Güncelleme ──────────────────────────────────────────────────────

    def _update_all_gui(self):
        try:
            self._update_results()
            self._plot_equity_curve()
            self._show_trades()
            self._plot_analysis()
            self._analyze_indicators()
            self.log("\n✅ Tüm grafikler güncellendi!")
        except Exception as e:
            self.log(f"❌ GUI güncelleme hatası: {str(e)}")

    def _update_results(self):
        if not self.backtest_results or 'error' in self.backtest_results:
            return
        results = self.backtest_results

        for key, (label, unit) in self.metric_labels.items():
            if key in results:
                value = results[key]
                text  = (f"{value:.2f}{unit}" if unit == '%'
                          else f"{value:.4f}" if key == 'avg_ind_score'
                          else f"{value:.2f}" if isinstance(value, float)
                          else str(int(value)))
                color = '#4CAF50' if (unit == '%' and value > 0) or unit != '%' else '#f44336'
                label.config(text=text, fg=color)

        self.log(f"\n{'='*60}")
        self.log(f"📊 BACKTEST SONUÇLARI")
        self.log(f"{'='*60}")
        self.log(f"💰 {results['initial_capital']:,.0f}$ → {results['final_capital']:,.2f}$")
        self.log(f"📈 Getiri: {results['total_return']:.2f}%")
        self.log(f"📊 Trades: {results['total_trades']} "
                 f"(✅{results['winning_trades']} ❌{results['losing_trades']})")
        self.log(f"🎯 Win Rate: {results['win_rate']:.2f}%")
        self.log(f"💎 PF: {results['profit_factor']:.2f}")
        self.log(f"📉 Max DD: {results['max_drawdown']:.2f}% | Günlük: {results.get('daily_max_dd',0):.2f}%")
        self.log(f"⚡ Sharpe: {results['sharpe_ratio']:.2f}")
        self.log(f"🔍 Ort. İnd. Skor: {results.get('avg_ind_score',0):.4f}")
        if 'reason_counts' in results:
            self.log(f"\n   📋 Kapanış Nedenleri:")
            for reason, count in sorted(results['reason_counts'].items()):
                self.log(f"      {reason}: {count}")
        self.log(f"{'='*60}\n")

    def _plot_equity_curve(self):
        for widget in self.tab_equity.winfo_children():
            widget.destroy()
        if not self.backtest_results:
            return
        df  = self.backtest_results['equity_curve']
        fig = Figure(figsize=(12, 6), facecolor='#2d2d2d')
        ax  = fig.add_subplot(111)
        ax.set_facecolor('#1e1e1e')
        ax.plot(df['time'], df['equity'], color='#4CAF50', linewidth=2, label='Equity')
        ax.axhline(y=self.backtester.initial_capital, color='#FF9800',
                   linestyle='--', label='Initial', alpha=0.5)
        ax.set_xlabel('Time', color='white')
        ax.set_ylabel('Capital ($)', color='white')
        ax.set_title('Equity Curve', color='white', fontsize=14, fontweight='bold')
        ax.tick_params(colors='white')
        ax.legend(facecolor='#2d2d2d', edgecolor='white', labelcolor='white')
        ax.grid(True, alpha=0.2, color='white')
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, self.tab_equity)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _show_trades(self):
        for widget in self.tab_trades.winfo_children():
            widget.destroy()
        if not self.backtest_results or 'trades' not in self.backtest_results:
            return
        df_trades  = self.backtest_results['trades']
        tree_frame = tk.Frame(self.tab_trades)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        columns = ['#', 'Signal', 'Entry', 'Exit', 'PnL', 'Return %', 'IndScore', 'Reason']
        tree    = ttk.Treeview(tree_frame, columns=columns, show='headings', height=20)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        for idx, trade in df_trades.iterrows():
            signal    = "BUY" if trade['signal'] == 1 else "SELL"
            ind_score = f"{trade.get('ind_score', 0):.2f}"
            values    = (idx+1, signal, f"{trade['entry_price']:.5f}",
                         f"{trade['exit_price']:.5f}", f"${trade['pnl']:.2f}",
                         f"{trade['return_pct']:.2f}%", ind_score, trade['reason'])
            tag = 'profit' if trade['pnl'] > 0 else 'loss'
            tree.insert('', tk.END, values=values, tags=(tag,))
        tree.tag_configure('profit', background='#1b5e20', foreground='white')
        tree.tag_configure('loss',   background='#b71c1c', foreground='white')
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscroll=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(fill=tk.BOTH, expand=True)

    def _plot_analysis(self):
        for widget in self.tab_analysis.winfo_children():
            widget.destroy()
        if not self.backtest_results:
            return
        df_trades = self.backtest_results['trades']
        fig = Figure(figsize=(12, 8), facecolor='#2d2d2d')

        ax1 = fig.add_subplot(221)
        ax1.set_facecolor('#1e1e1e')
        ax1.hist(df_trades['pnl'], bins=30, color='#4CAF50', alpha=0.7)
        ax1.set_title('PnL Dağılımı', color='white', fontweight='bold')
        ax1.tick_params(colors='white')
        ax1.grid(True, alpha=0.2, color='white')

        ax2 = fig.add_subplot(222)
        ax2.set_facecolor('#1e1e1e')
        if 'ind_score' in df_trades.columns:
            ax2.scatter(df_trades['ind_score'], df_trades['pnl'],
                        c=['#4CAF50' if p > 0 else '#f44336' for p in df_trades['pnl']],
                        alpha=0.6, s=30)
            ax2.axhline(0, color='white', linestyle='--', alpha=0.4)
            ax2.set_xlabel('İndikatör Skoru', color='white')
            ax2.set_ylabel('PnL ($)', color='white')
        ax2.set_title('İnd. Skor vs PnL', color='white', fontweight='bold')
        ax2.tick_params(colors='white')
        ax2.grid(True, alpha=0.2, color='white')

        ax3 = fig.add_subplot(223)
        ax3.set_facecolor('#1e1e1e')
        ax3.plot(df_trades['pnl'].cumsum().values, color='#FF9800', linewidth=2)
        ax3.set_title('Kümülatif PnL', color='white', fontweight='bold')
        ax3.tick_params(colors='white')
        ax3.grid(True, alpha=0.2, color='white')

        ax4 = fig.add_subplot(224)
        ax4.set_facecolor('#1e1e1e')
        reason_counts = df_trades['reason'].value_counts()
        colors_map    = {'TP': '#4CAF50', 'SL': '#f44336', 'BE': '#FF9800',
                         'TRAIL': '#2196F3', 'END': '#9C27B0'}
        colors = [colors_map.get(r, '#888888') for r in reason_counts.index]
        ax4.pie(reason_counts.values, labels=reason_counts.index,
                colors=colors, autopct='%1.1f%%',
                textprops={'color': 'white', 'fontsize': 9})
        ax4.set_title('Kapanış Nedenleri', color='white', fontweight='bold')

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, self.tab_analysis)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _analyze_indicators(self):
        for widget in self.tab_indicators.winfo_children():
            widget.destroy()
        if not self.backtest_results or 'trades' not in self.backtest_results:
            return
        df_trades = self.backtest_results['trades']
        indicator_data = []
        for idx, trade in df_trades.iterrows():
            if 'indicators' in trade and trade['indicators'] is not None:
                ind = trade['indicators'].copy()
                ind['signal'] = 'BUY' if trade['signal'] == 1 else 'SELL'
                ind['pnl']    = trade['pnl']
                ind['win']    = 1 if trade['pnl'] > 0 else 0
                indicator_data.append(ind)
        if not indicator_data:
            ttk.Label(self.tab_indicators, text="İndikatör verisi yok!",
                      font=('Arial', 12)).pack(pady=50)
            return
        df_ind     = pd.DataFrame(indicator_data)
        buy_trades  = df_ind[df_ind['signal'] == 'BUY']
        sell_trades = df_ind[df_ind['signal'] == 'SELL']

        main_container = tk.Frame(self.tab_indicators, bg='#2d2d2d')
        main_container.pack(fill=tk.BOTH, expand=True)
        left_frame  = tk.Frame(main_container, bg='#2d2d2d')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        right_frame = tk.Frame(main_container, bg='#2d2d2d')
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        stats_frame = tk.LabelFrame(left_frame, text="📊 İndikatör İstatistikleri",
                                     bg='#2d2d2d', fg='white', font=('Arial', 11, 'bold'))
        stats_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        canvas = tk.Canvas(stats_frame, bg='#2d2d2d', highlightthickness=0)
        scrollbar = tk.Scrollbar(stats_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#2d2d2d')
        scrollable_frame.bind("<Configure>",
                              lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        indicator_names = [
            ('macd_hist',       'MACD Histogram'),
            ('macd_hist_slope', 'MACD Slope'),
            ('mfi',             'MFI'),
            ('volume_ratio',    'Volume Ratio'),
            ('div_bull_score',  'Bull Div Score'),
            ('div_bear_score',  'Bear Div Score'),
            ('div_net',         'Div Net'),
            ('ind_score',       'İndikatör Toplam Skoru'),
            ('atr_pct',         'ATR %'),
        ]
        row = 0
        for ind_key, ind_name in indicator_names:
            if ind_key not in df_ind.columns:
                continue
            tk.Label(scrollable_frame, text=f"\n🎯 {ind_name}",
                     bg='#2d2d2d', fg='#4CAF50', font=('Arial', 10, 'bold')
                     ).grid(row=row, column=0, columnspan=4, sticky='w', padx=10, pady=(10, 5))
            row += 1
            for label_text, subset, color in [
                ("📈 BUY:", buy_trades, '#2196F3'), ("📉 SELL:", sell_trades, '#FF9800')
            ]:
                if len(subset) == 0:
                    continue
                tk.Label(scrollable_frame, text=label_text, bg='#2d2d2d', fg=color,
                         font=('Arial', 9, 'bold')).grid(row=row, column=0, sticky='w', padx=10)
                wins     = subset[subset['win'] == 1]
                win_mean = wins[ind_key].mean() if len(wins) > 0 else 0
                tk.Label(scrollable_frame,
                         text=f"Ort:{subset[ind_key].mean():.3f} Std:{subset[ind_key].std():.3f} Win:{win_mean:.3f}",
                         bg='#2d2d2d', fg='white', font=('Courier', 8)
                         ).grid(row=row, column=1, sticky='w', padx=5)
                row += 1

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._plot_indicator_distributions(right_frame, df_ind, buy_trades, sell_trades)

    def _plot_indicator_distributions(self, parent, df_all, df_buy, df_sell):
        fig = Figure(figsize=(10, 12), facecolor='#2d2d2d')
        indicators = [
            ('macd_hist',    'MACD Histogram',    None),
            ('mfi',          'MFI',               (0, 100)),
            ('div_net',      'Div Net Score',      (-3, 3)),
            ('ind_score',    'İnd. Toplam Skoru',  (0, 1)),
        ]
        for idx, (ind_key, ind_name, xlim) in enumerate(indicators, 1):
            if ind_key not in df_all.columns:
                continue
            ax = fig.add_subplot(len(indicators), 1, idx)
            ax.set_facecolor('#1e1e1e')
            if len(df_buy) > 0:
                ax.hist(df_buy[ind_key].dropna(), bins=30, alpha=0.6,
                        color='#2196F3', label='BUY', edgecolor='white', linewidth=0.5)
            if len(df_sell) > 0:
                ax.hist(df_sell[ind_key].dropna(), bins=30, alpha=0.6,
                        color='#FF9800', label='SELL', edgecolor='white', linewidth=0.5)
            if len(df_buy) > 0:
                bm = df_buy[ind_key].mean()
                ax.axvline(bm, color='#2196F3', linestyle='--', linewidth=2, label=f'BUY:{bm:.2f}')
            if len(df_sell) > 0:
                sm = df_sell[ind_key].mean()
                ax.axvline(sm, color='#FF9800', linestyle='--', linewidth=2, label=f'SELL:{sm:.2f}')
            ax.set_title(ind_name, color='white', fontweight='bold', fontsize=10)
            ax.tick_params(colors='white', labelsize=8)
            ax.legend(facecolor='#2d2d2d', edgecolor='white', labelcolor='white', fontsize=8)
            ax.grid(True, alpha=0.2, color='white')
            if xlim:
                ax.set_xlim(xlim)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _show_walk_forward_results(self, results):
        tab_name = "Walk-Forward"
        for tab_id in self.notebook.tabs():
            if self.notebook.tab(tab_id, 'text') == tab_name:
                self.notebook.forget(tab_id)
                break
        wf_frame = ttk.Frame(self.notebook)
        self.notebook.add(wf_frame, text=tab_name)
        self.notebook.select(wf_frame)

        summary_frame = tk.Frame(wf_frame, bg='#1e1e1e')
        summary_frame.pack(fill=tk.X, padx=10, pady=5)
        cards = [
            ("Pencere",  f"{results['successful_windows']}/{results['n_windows']}"),
            ("Karlı",    f"{results['profitable_windows']}/{results['successful_windows']}"),
            ("Trade",    f"{results['total_trades']}"),
            ("WR",       f"{results['avg_win_rate']:.1f}%"),
            ("PF",       f"{results['avg_profit_factor']:.2f}"),
            ("Gap",      f"{results['avg_gap']:.3f}"),
            ("Getiri",   f"{results['total_return']:.2f}%"),
            ("Final $",  f"${results['final_capital']:,.0f}"),
        ]
        for label, value in cards:
            card = tk.Frame(summary_frame, bg='#2d2d2d', relief='ridge', bd=1)
            card.pack(side=tk.LEFT, padx=3, pady=3, fill=tk.BOTH, expand=True)
            tk.Label(card, text=label, fg='#888', bg='#2d2d2d', font=('Arial', 8)).pack(pady=(3,0))
            color = ('#4CAF50' if 'Getiri' in label and results['total_return'] > 0
                     else '#FF5252' if 'Getiri' in label else '#FFD700')
            tk.Label(card, text=value, fg=color, bg='#2d2d2d',
                     font=('Arial', 11, 'bold')).pack(pady=(0,3))

        if 'window_metrics' in results and not results['window_metrics'].empty:
            table_frame = tk.Frame(wf_frame, bg='#1e1e1e')
            table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            columns = ('window', 'train_acc', 'test_acc', 'gap', 'n_trades',
                       'win_rate', 'profit_factor', 'return_pct', 'capital')
            tree = ttk.Treeview(table_frame, columns=columns, show='headings',
                                height=min(15, len(results['window_metrics'])))
            headers = {'window': 'Pencere', 'train_acc': 'Train', 'test_acc': 'Test',
                       'gap': 'Gap', 'n_trades': 'Trade', 'win_rate': 'WR%',
                       'profit_factor': 'PF', 'return_pct': 'Return%', 'capital': 'Sermaye'}
            for col in columns:
                tree.heading(col, text=headers.get(col, col))
                tree.column(col, width=80, anchor='center')
            for _, row in results['window_metrics'].iterrows():
                values = (f"{int(row['window'])}", f"{row['train_acc']:.3f}",
                          f"{row['test_acc']:.3f}", f"{row['gap']:.3f}",
                          f"{int(row['n_trades'])}", f"{row['win_rate']:.1f}%",
                          f"{row['profit_factor']:.2f}", f"{row['return_pct']:.2f}%",
                          f"${row['capital']:,.0f}")
                tree.insert('', 'end', values=values)
            scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=tree.yview)
            tree.configure(yscrollcommand=scrollbar.set)
            tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # ── Config Management ───────────────────────────────────────────────────

    def save_current_config(self):
        if not self.model.trained or self.backtest_results is None:
            messagebox.showwarning("Uyarı", "Önce model eğitin ve backtest çalıştırın!")
            return
        symbol = self.combo_symbol.get()
        config_dict = {
            'TRADING_MODE':          self.config.TRADING_MODE,
            'FORWARD_PERIODS':       self.config.FORWARD_PERIODS,
            'PROFIT_THRESHOLD':      self.config.PROFIT_THRESHOLD,
            'MIN_CONFIDENCE':        self.config.MIN_CONFIDENCE,
            'POSITION_RISK_PCT':     self.config.POSITION_RISK_PCT,
            'USE_ADAPTIVE_STOPS':    self.config.USE_ADAPTIVE_STOPS,
            'MIN_INDICATOR_SCORE':   self.config.MIN_INDICATOR_SCORE,
            'DIV_LOOKBACK':          getattr(self.config, 'DIV_LOOKBACK', 20),
            'LOT_MODE':              self.config.LOT_MODE,
            'FIXED_LOT':             self.config.FIXED_LOT,
            'MAX_LOT':               self.config.MAX_LOT,
            'LIVE_RISK_PCT':         self.config.LIVE_RISK_PCT,
            'ATR_SL_MULTIPLIER':     self.config.ATR_SL_MULTIPLIER,
            'USE_BREAKEVEN':         self.config.USE_BREAKEVEN,
            'BREAKEVEN_TRIGGER_ATR': self.config.BREAKEVEN_TRIGGER_ATR,
            'BREAKEVEN_BUFFER_ATR':  self.config.BREAKEVEN_BUFFER_ATR,
            'USE_TRAILING_STOP':     self.config.USE_TRAILING_STOP,
            'TRAILING_ACTIVATION_ATR': self.config.TRAILING_ACTIVATION_ATR,
            'TRAILING_DISTANCE_ATR': self.config.TRAILING_DISTANCE_ATR,
        }
        performance = {
            'total_return':  self.backtest_results.get('total_return', 0),
            'win_rate':      self.backtest_results.get('win_rate', 0),
            'profit_factor': self.backtest_results.get('profit_factor', 0),
            'max_drawdown':  self.backtest_results.get('max_drawdown', 0),
            'total_trades':  self.backtest_results.get('total_trades', 0),
            'avg_ind_score': self.backtest_results.get('avg_ind_score', 0),
        }
        self.config_manager.save_config(symbol, config_dict, performance)
        self.log(f"\n✅ {symbol} ayarları kaydedildi!")
        messagebox.showinfo("Başarılı", f"{symbol} ayarları kaydedildi!")

    def load_saved_config(self):
        symbol      = self.combo_symbol.get()
        config_data = self.config_manager.load_config(symbol)
        if config_data is None:
            response = messagebox.askyesno("Kayıt Yok",
                                           f"{symbol} için kayıt bulunamadı.\nTüm kayıtları göster?")
            if response: self.show_saved_configs()
            return
        params = config_data['parameters']
        mode   = params.get('TRADING_MODE', 'DAY_TRADING')
        self.trading_mode.set(mode)
        self.config.set_mode(mode)
        self.config.FORWARD_PERIODS     = params['FORWARD_PERIODS']
        self.config.PROFIT_THRESHOLD    = params['PROFIT_THRESHOLD']
        self.config.MIN_CONFIDENCE      = params['MIN_CONFIDENCE']
        self.config.POSITION_RISK_PCT   = params.get('POSITION_RISK_PCT', 0.01)
        self.config.USE_ADAPTIVE_STOPS  = params.get('USE_ADAPTIVE_STOPS', True)
        self.config.MIN_INDICATOR_SCORE = params.get('MIN_INDICATOR_SCORE', 0.35)
        self.config.DIV_LOOKBACK        = params.get('DIV_LOOKBACK', 20)
        self.update_mode_description()
        self.load_mode_parameters()

        self.entry_ind_score.delete(0, tk.END)
        self.entry_ind_score.insert(0, str(self.config.MIN_INDICATOR_SCORE))
        self.scale_ind_score.set(self.config.MIN_INDICATOR_SCORE)
        try:
            self.entry_div_lookback.delete(0, tk.END)
            self.entry_div_lookback.insert(0, str(self.config.DIV_LOOKBACK))
        except AttributeError:
            pass

        if 'LOT_MODE' in params:
            self.config.LOT_MODE          = params['LOT_MODE']
            self.config.FIXED_LOT         = params.get('FIXED_LOT', 0.01)
            self.config.MAX_LOT           = params.get('MAX_LOT', 1.0)
            self.config.LIVE_RISK_PCT     = params.get('LIVE_RISK_PCT', 0.01)
            self.config.ATR_SL_MULTIPLIER = params.get('ATR_SL_MULTIPLIER', 1.5)
            self.var_lot_mode.set(self.config.LOT_MODE)
            self.entry_fixed_lot.delete(0, tk.END)
            self.entry_fixed_lot.insert(0, str(self.config.FIXED_LOT))
            self.entry_live_risk.delete(0, tk.END)
            self.entry_live_risk.insert(0, str(self.config.LIVE_RISK_PCT * 100))
            self.entry_atr_sl_mult.delete(0, tk.END)
            self.entry_atr_sl_mult.insert(0, str(self.config.ATR_SL_MULTIPLIER))
            self.entry_max_lot.delete(0, tk.END)
            self.entry_max_lot.insert(0, str(self.config.MAX_LOT))
            self._on_lot_mode_change()

        if 'USE_BREAKEVEN' in params:
            self.config.USE_BREAKEVEN           = params.get('USE_BREAKEVEN', True)
            self.config.BREAKEVEN_TRIGGER_ATR   = params.get('BREAKEVEN_TRIGGER_ATR', 1.0)
            self.config.BREAKEVEN_BUFFER_ATR    = params.get('BREAKEVEN_BUFFER_ATR', 0.1)
            self.config.USE_TRAILING_STOP       = params.get('USE_TRAILING_STOP', True)
            self.config.TRAILING_ACTIVATION_ATR = params.get('TRAILING_ACTIVATION_ATR', 2.0)
            self.config.TRAILING_DISTANCE_ATR   = params.get('TRAILING_DISTANCE_ATR', 1.0)
            self.var_breakeven.set(self.config.USE_BREAKEVEN)
            self.entry_be_trigger.delete(0, tk.END)
            self.entry_be_trigger.insert(0, str(self.config.BREAKEVEN_TRIGGER_ATR))
            self.entry_be_buffer.delete(0, tk.END)
            self.entry_be_buffer.insert(0, str(self.config.BREAKEVEN_BUFFER_ATR))
            self.var_trailing.set(self.config.USE_TRAILING_STOP)
            self.entry_trail_activation.delete(0, tk.END)
            self.entry_trail_activation.insert(0, str(self.config.TRAILING_ACTIVATION_ATR))
            self.entry_trail_distance.delete(0, tk.END)
            self.entry_trail_distance.insert(0, str(self.config.TRAILING_DISTANCE_ATR))
            self._apply_stop_settings()

        self.log(f"\n✅ {symbol} ayarları yüklendi! Mode:{mode}")
        messagebox.showinfo("Başarılı", f"{symbol} ayarları yüklendi!")

    def auto_optimize(self):
        if self.data_dict is None:
            messagebox.showwarning("Uyarı", "Önce veri çekin!")
            return
        symbol   = self.combo_symbol.get()
        response = messagebox.askyesno("Optimizasyon",
                                       f"{symbol} için optimizasyon başlatılsın mı?\n10-30 dk sürebilir.")
        if not response:
            return
        self.log("\n⚡ Optimizasyon başlıyor...")
        self.reset_progress()

        def optimize_thread():
            try:
                with self._data_lock:
                    data = self.data_dict
                optimizer = ParameterOptimizer(self.model, data, symbol)
                results   = optimizer.quick_optimize(log_callback=self.log,
                                                     progress_callback=self.set_progress)
                best_params = results['best_params']
                if best_params is None:
                    self.log("❌ Optimizasyon sonuç vermedi!")
                    return
                for k, v in best_params.items():
                    setattr(self.config, k, v)
                def update_gui():
                    self.entry_threshold.delete(0, tk.END)
                    self.entry_threshold.insert(0, str(best_params['PROFIT_THRESHOLD'] * 100))
                    self.spin_forward.delete(0, tk.END)
                    self.spin_forward.insert(0, best_params['FORWARD_PERIODS'])
                    self.entry_confidence.delete(0, tk.END)
                    self.entry_confidence.insert(0, str(best_params['MIN_CONFIDENCE'] * 100))
                    if 'MIN_INDICATOR_SCORE' in best_params:
                        self.entry_ind_score.delete(0, tk.END)
                        self.entry_ind_score.insert(0, str(best_params['MIN_INDICATOR_SCORE']))
                        self.scale_ind_score.set(best_params['MIN_INDICATOR_SCORE'])
                self.window.after(0, update_gui)
                self.set_progress(100, "✅ Optimizasyon tamamlandı!")
                self.config_manager.save_config(symbol, best_params, results['best_metrics'])
                self.window.after(0, lambda: messagebox.showinfo(
                    "Tamamlandı", "Optimizasyon tamamlandı!\n'✅ Ayarları Uygula' butonuna basın."))
            except Exception as e:
                self.log(f"❌ Hata: {str(e)}")

        threading.Thread(target=optimize_thread, daemon=True).start()

    def show_saved_configs(self):
        configs = self.config_manager.list_configs()
        if not configs:
            messagebox.showinfo("Bilgi", "Kayıtlı ayar yok!")
            return
        window = tk.Toplevel(self.window)
        window.title("💾 Kayıtlı Ayarlar")
        window.geometry("1000x600")
        window.configure(bg='#1e1e1e')
        tk.Label(window, text="💾 Kayıtlı Konfigürasyonlar", bg='#1e1e1e', fg='white',
                 font=('Arial', 14, 'bold')).pack(pady=10)
        tree_frame = tk.Frame(window, bg='#2d2d2d')
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        columns = ['Symbol', 'Mode', 'Threshold', 'Forward', 'Confidence',
                   'IndScore', 'Return %', 'Win %', 'PF', 'Trades']
        tree    = ttk.Treeview(tree_frame, columns=columns, show='headings', height=20)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=90)
        for symbol in configs:
            config_data = self.config_manager.load_config(symbol)
            params = config_data['parameters']
            perf   = config_data.get('performance', {})
            values = (symbol,
                      params.get('TRADING_MODE', 'N/A'),
                      f"{params.get('PROFIT_THRESHOLD',0)*100:.2f}%",
                      params.get('FORWARD_PERIODS', 0),
                      f"{params.get('MIN_CONFIDENCE',0)*100:.0f}%",
                      f"{params.get('MIN_INDICATOR_SCORE',0):.2f}",
                      f"{perf.get('total_return',0):.1f}%",
                      f"{perf.get('win_rate',0):.1f}%",
                      f"{perf.get('profit_factor',0):.2f}",
                      perf.get('total_trades', 0))
            tree.insert('', tk.END, values=values)
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscroll=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(fill=tk.BOTH, expand=True)
        btn_frame = tk.Frame(window, bg='#2d2d2d')
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        def load_selected():
            selection = tree.selection()
            if not selection:
                messagebox.showwarning("Uyarı", "Bir sembol seçin!")
                return
            sym = tree.item(selection[0])['values'][0]
            self.combo_symbol.set(sym)
            self.load_saved_config()
            window.destroy()
        tk.Button(btn_frame, text="📂 Yükle", command=load_selected,
                  bg='#4CAF50', fg='white', font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="❌ Kapat", command=window.destroy,
                  bg='#f44336', fg='white', font=('Arial', 10, 'bold')).pack(side=tk.RIGHT, padx=5)

    # ── Canlı Trading ───────────────────────────────────────────────────────

    def start_live_trading(self):
        if not self.mt5_fetcher.connected:
            messagebox.showerror("Hata", "Önce MT5'e bağlanın!")
            return
        if not self.model.trained:
            messagebox.showerror("Hata", "Önce modeli eğitin!")
            return
        symbol     = self.combo_symbol.get()
        auto_trade = self.var_auto_trade.get()
        if auto_trade:
            response = messagebox.askyesno(
                "⚠️  OTOMATİK TRADİNG",
                f"GERÇEK PARA RİSKİ VAR!\nSembol: {symbol}\nDevam etmek istiyor musunuz?")
            if not response: return
        else:
            response = messagebox.askyesno("Canlı Trading", f"MANUEL ONAY MODE\n{symbol}\nBaşlatılsın mı?")
            if not response: return

        self._apply_lot_settings_to_config()
        self._apply_stop_settings()
        try:
            self.config.MIN_INDICATOR_SCORE = float(self.entry_ind_score.get())
        except (ValueError, AttributeError):
            pass

        mode = self.trading_mode.get()
        if mode == "SCALPING":
            timeframes = ['M1', 'M5', 'M15', 'H1']
        elif mode == "DAY_TRADING":
            timeframes = ['M5', 'M15', 'H1', 'H4']
        else:
            timeframes = ['M15', 'H1', 'H4', 'D1']

        capital          = float(self.entry_capital.get())
        self.live_trader = LiveTrader(self.config, self.model, capital)
        self.live_trader.on_signal_callback = self.on_live_signal
        self.live_trader.on_trade_callback  = self.on_live_trade
        self.live_trader.on_error_callback  = self.on_live_error
        self.live_trader.log = self.log
        self.live_trader.start(symbol, timeframes, auto_trade)

        self.lbl_live_status.config(text="● Çalışıyor", fg='#4CAF50')
        self.btn_live_start.config(state=tk.DISABLED)
        self.btn_live_pause.config(state=tk.NORMAL)
        self.btn_live_stop.config(state=tk.NORMAL)
        if not auto_trade:
            self.approval_frame.pack(fill=tk.X, pady=10)

        self.live_thread = threading.Thread(target=self.live_trading_loop, daemon=True)
        self.live_thread.start()
        self.monitor_positions_loop()

    def pause_live_trading(self):
        if self.live_trader:
            if self.live_trader.is_paused:
                self.live_trader.resume()
                self.lbl_live_status.config(text="● Çalışıyor", fg='#4CAF50')
                self.btn_live_pause.config(text="⏸️  DURAKLAT")
            else:
                self.live_trader.pause()
                self.lbl_live_status.config(text="● Duraklatıldı", fg='#FF9800')
                self.btn_live_pause.config(text="▶️  DEVAM")

    def stop_live_trading(self):
        if self.live_trader:
            self.live_trader.stop()
        self.lbl_live_status.config(text="● Durdu", fg='#f44336')
        self.btn_live_start.config(state=tk.NORMAL)
        self.btn_live_pause.config(state=tk.DISABLED)
        self.btn_live_stop.config(state=tk.DISABLED)
        self.btn_approve.config(state=tk.DISABLED)
        self.btn_reject.config(state=tk.DISABLED)
        self.approval_frame.pack_forget()
        self.log("\n⏹️  Canlı trading durduruldu")

    def emergency_stop(self):
        response = messagebox.askyesno("🚨 ACİL", "TÜM AÇIK POZİSYONLAR KAPATILACAK!")
        if not response: return
        self.log("\n🚨 ACİL DURDURMA!")
        if self.live_trader:
            self.live_trader.stop()
        positions = mt5.positions_get()
        if positions:
            for pos in positions:
                if pos.magic == 234000 and self.live_trader:
                    self.live_trader.close_position(pos)
        self.stop_live_trading()
        self.log("✅ Tüm pozisyonlar kapatıldı")
        messagebox.showinfo("Tamamlandı", "Tüm pozisyonlar kapatıldı!")

    def live_trading_loop(self):
        mode     = self.trading_mode.get()
        interval = {'SCALPING': 3, 'DAY_TRADING': 5, 'SWING': 15}.get(mode, 5)
        self.log(f"🔄 Loop başladı (interval:{interval}s mode:{mode})")
        while self.live_trader and self.live_trader.is_running:
            try:
                t0      = time.time()
                self.live_trader.trading_loop_iteration()
                elapsed = time.time() - t0
                if elapsed > interval:
                    self.log(f"⚠️  Yavaş iterasyon: {elapsed:.1f}s")
                time.sleep(max(0.5, interval - elapsed))
            except Exception as e:
                self.log(f"❌ Loop hatası: {str(e)}")
                time.sleep(10)

    def monitor_positions_loop(self):
        if not self.live_trader or not self.live_trader.is_running:
            return
        try:
            self._update_positions_display()
            self._update_live_stats()
        except Exception:
            pass
        self.window.after(2000, self.monitor_positions_loop)

    def _update_positions_display(self):
        self.text_positions.delete(1.0, tk.END)
        positions = mt5.positions_get()
        if not positions:
            self.text_positions.insert(tk.END, "Açık pozisyon yok")
            return
        self.text_positions.insert(tk.END, f"{'='*50}\nAÇIK POZİSYONLAR\n{'='*50}\n\n")
        for pos in positions:
            if pos.magic != 234000: continue
            pos_type = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
            emoji    = "💚" if pos.profit > 0 else "❤️ "
            self.text_positions.insert(tk.END,
                f"#{pos.ticket} | {pos_type} {pos.volume}lot\n"
                f"Entry:{pos.price_open:.5f} → Now:{pos.price_current:.5f}\n"
                f"SL:{pos.sl:.5f} TP:{pos.tp:.5f}\n"
                f"{emoji} PnL: ${pos.profit:.2f}\n{'-'*50}\n\n")

    def _update_live_stats(self):
        self.text_live_stats.delete(1.0, tk.END)
        account_info = mt5.account_info()
        if not account_info: return
        self.text_live_stats.insert(tk.END,
            f"{'='*50}\nHESAP BİLGİLERİ\n{'='*50}\n\n"
            f"Bakiye:      ${account_info.balance:,.2f}\n"
            f"Equity:      ${account_info.equity:,.2f}\n"
            f"Margin:      ${account_info.margin:,.2f}\n"
            f"Free Margin: ${account_info.margin_free:,.2f}\n"
            f"Profit:      ${account_info.profit:,.2f}\n\n")
        if self.live_trader:
            self.text_live_stats.insert(tk.END,
                f"{'-'*50}\nGÜNLÜK İSTATİSTİKLER\n{'-'*50}\n\n"
                f"Toplam Trade: {self.live_trader.total_trades}\n"
                f"Günlük Trade: {self.live_trader.risk_manager.daily_trades}\n"
                f"Günlük PnL:   ${self.live_trader.daily_pnl:.2f}\n")

    def on_live_signal(self, signal_data):
        self.pending_signal = signal_data
        if not self.var_auto_trade.get():
            info_text = (
                f"🎯 YENİ SİNYAL!\n\n"
                f"Tip: {signal_data['type']}\n"
                f"Confidence: {signal_data['confidence']*100:.1f}%\n"
                f"İnd. Skor:  {signal_data.get('ind_score',0):.2f}/1.0\n"
                f"  MACD: {signal_data.get('score_detail',{}).get('macd',0):.2f}  "
                f"Div: {signal_data.get('score_detail',{}).get('divergence',0):.2f}  "
                f"MFI: {signal_data.get('score_detail',{}).get('mfi_volume',0):.2f}\n"
                f"Fiyat: {signal_data['price']:.5f}\n"
                f"SL: {signal_data['sl']:.5f}   TP: {signal_data['tp']:.5f}")
            def update_ui():
                self.lbl_signal_info.config(text=info_text)
                self.btn_approve.config(state=tk.NORMAL)
                self.btn_reject.config(state=tk.NORMAL)
                self.window.bell()
            self.window.after(0, update_ui)

    def on_live_trade(self, trade_data):
        self.log(f"\n✅ Trade açıldı: {trade_data['type']} ind_score={trade_data.get('ind_score',0):.2f}")
        self.pending_signal = None

    def on_live_error(self, error_msg):
        self.log(f"\n❌ Hata: {error_msg}")

    def approve_signal(self):
        if not self.pending_signal: return
        signal_data = self.pending_signal
        symbol      = self.combo_symbol.get()
        atr         = signal_data.get('atr', 0)
        price       = signal_data.get('price', 0)
        volume      = self.live_trader.calculate_position_size(symbol, atr=atr, current_price=price)
        success     = self.live_trader.send_order(
            symbol, signal_data['type'], volume,
            signal_data['price'], signal_data['sl'], signal_data['tp'],
            f"Manual Conf:{signal_data['confidence']:.2f} Score:{signal_data.get('ind_score',0):.2f}")
        if success:
            with self.live_trader._lock:
                self.live_trader.total_trades += 1
            self.live_trader.risk_manager.update_trade_live(opened=True)
            self.log("✅ Manuel onay ile trade açıldı")
        self.lbl_signal_info.config(text="Sinyal bekleniyor...")
        self.btn_approve.config(state=tk.DISABLED)
        self.btn_reject.config(state=tk.DISABLED)
        self.pending_signal = None

    def reject_signal(self):
        self.log("❌ Sinyal reddedildi")
        self.lbl_signal_info.config(text="Sinyal bekleniyor...")
        self.btn_approve.config(state=tk.DISABLED)
        self.btn_reject.config(state=tk.DISABLED)
        self.pending_signal = None

    def run(self):
        self.window.mainloop()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 MT5 TRADING SYSTEM v7.0 — 3 İndikatör")
    print("=" * 70)
    print()
    print("  İNDİKATÖR AĞIRLIKLARI:")
    print(f"  MACD         w={INDICATOR_WEIGHTS['macd']}  — Trend + Momentum tek pakette")
    print(f"  Diverjans    w={INDICATOR_WEIGHTS['divergence']}  — Tek gerçek öncü (leading) sinyal")
    print(f"  MFI/Volume   w={INDICATOR_WEIGHTS['mfi_volume']}  — Hacim onayı")
    print(f"  Toplam MAX   = {INDICATOR_MAX_SCORE}")
    print()
    print("  İKİ AŞAMALI FİLTRE:")
    print("  1. RF Confidence ≥ MIN_CONFIDENCE (varsayılan %60)")
    print("  2. WeightedSignalScorer ≥ MIN_INDICATOR_SCORE (varsayılan 0.35)")
    print()
    print("  ⚡ SCALPING    | M1-M5-M15-H1  | 0.2% hedef | 15 trade/gün")
    print("  📊 DAY TRADING | M5-M15-H1-H4  | 0.4% hedef |  8 trade/gün")
    print("  📈 SWING       | M15-H1-H4-D1  | 0.8% hedef |  3 trade/gün")
    print("=" * 70)

    app = TradingGUI()
    app.run()
