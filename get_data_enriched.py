import yfinance as yf
import pandas as pd
import numpy as np
import datetime
from pandas_datareader import data as web

# ===============================
# CONFIGURACIÓN INICIAL
# ===============================
START_DATE = "2000-01-01"
END_DATE = "2025-11-12"
TICKERS = {
    "BBVA": "BBVA.MC",
    "SAN": "SAN.MC"
}

# ===============================
# FUNCIONES DE ENRIQUECIMIENTO
# ===============================

def add_technical_indicators(df):
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()
    df["Volatility_20"] = df["Close"].rolling(window=20).std()
    df["Returns"] = df["Close"].pct_change()
    return df


def add_ecb_rates(df):
    try:
        # Tipos del BCE (Main refinancing operations rate)
        ecb = web.DataReader("FM.M.U2.EUR.4F.KR.MRR_FR.LEV", "fred", START_DATE, END_DATE)
        ecb = ecb.rename(columns={"FM.M.U2.EUR.4F.KR.MRR_FR.LEV": "ECB_Rate"})
        ecb = ecb.fillna(method="ffill")
        df = df.merge(ecb, how="left", left_index=True, right_index=True)
        df["ECB_Rate"] = df["ECB_Rate"].fillna(method="ffill")
    except Exception as e:
        print(f"[!] No se pudieron descargar tipos BCE: {e}")
        df["ECB_Rate"] = np.nan
    return df


def add_dividend_flag(df, ticker):
    dividends = yf.Ticker(ticker).dividends
    dividends = dividends.reset_index().rename(columns={"Date": "Date", "Dividends": "Dividend"})
    dividends["Dividend_Flag"] = np.where(dividends["Dividend"] > 0, 1, 0)
    df = df.merge(dividends[["Date", "Dividend_Flag"]], on="Date", how="left")
    df["Dividend_Flag"] = df["Dividend_Flag"].fillna(0).astype(int)
    return df


def add_world_events(df):
    event_dates = [
        ("2001-09-11", "9/11 Attacks"),
        ("2008-09-15", "Lehman Collapse"),
        ("2010-05-01", "Eurozone Debt Crisis"),
        ("2011-03-11", "Fukushima Disaster"),
        ("2014-03-01", "Crimea Annexation"),
        ("2014-09-10", "Death of Emilio Botín (Santander)"),
        ("2016-06-23", "Brexit Referendum"),
        ("2018-01-01", "US-China Trade War Begins"),
        ("2020-03-11", "COVID Pandemic Declared"),
        ("2021-01-06", "US Capitol Riot"),
        ("2022-02-24", "Ukraine Invasion"),
        ("2023-10-07", "Israel-Hamas Conflict"),
        ("2024-04-19", "Iran-Israel Escalation"),
        ("2019-07-07", "BBVA Imputation Villarejo Case Public-ized"),
        ("2020-12-18", "BBVA-Argentaria Merger Anniversary"),
        ("2022-03-15", "Spain Banking Regulation Update (Bank of Spain Circular)"),
        ("2023-05-12", "Spanish Bank (Santander) Major Acquisition Announcement"),
        ("2024-06-24", "Government Blocks BBVA-Sabadell Merger for 3 Years"),
    ]
    events = pd.DataFrame(event_dates, columns=["Date", "Event"])
    events["Date"] = pd.to_datetime(events["Date"])
    
    # Aseguramos que las fechas no tengan zona horaria
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    events["Date"] = events["Date"].dt.tz_localize(None)
    
    df = df.merge(events[["Date"]].assign(World_Event=1), on="Date", how="left")
    df["World_Event"] = df["World_Event"].fillna(0).astype(int)
    return df

def enrich_data(ticker_symbol, ticker_name):
    print(f"Descargando datos para {ticker_name}...")
    df = yf.Ticker(ticker_symbol).history(
        start=START_DATE, end=END_DATE, interval="1d", auto_adjust=False, actions=True
    )

    df = df.reset_index()
    df = add_technical_indicators(df)
    df = add_ecb_rates(df)
    df = add_dividend_flag(df, ticker_symbol)
    df = add_world_events(df)

    # Rellenar posibles nulos
    df = df.fillna(method="ffill").fillna(0)

    # Guardar CSV
    file_name = f"data/{ticker_name.lower()}_enriched.csv"
    df.to_csv(file_name, index=False)
    print(f"[✓] Archivo generado: {file_name}")
    return df


# ===============================
# EJECUCIÓN PRINCIPAL
# ===============================
if __name__ == "__main__":
    for name, symbol in TICKERS.items():
        enrich_data(symbol, name)