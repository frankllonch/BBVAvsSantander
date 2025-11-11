# =========================================================
# 💹 BBVA & Santander — Clean Finance Dashboard (Streamlit + Plotly)
# =========================================================
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------- Page setup ----------------
st.set_page_config(page_title="Finance Dashboard", page_icon="💹", layout="wide")
st.markdown("""
<style>
    .block-container { padding-top: 1rem; padding-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("💹 Finance Dashboard — Banks, Indexes & Indicators")

# ---------------- Tickers ----------------
BANKS = {
    "BBVA": "BBVA.MC",
    "Santander": "SAN.MC",
}
INDEXES = {
    "IBEX 35": "^IBEX",
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "EURO STOXX 50": "^STOXX50E",
    "DAX": "^GDAXI",
}
INDICATORS = {
    # FRED series supported by yfinance (US CPI as example)
    "US CPI (FRED)": "CPIAUCSL",  # monthly
}

# ---------------- Sidebar controls ----------------
st.sidebar.header("⚙️ Settings")
banks_selected = st.sidebar.multiselect("Banks", list(BANKS.keys()), default=list(BANKS.keys()))
indexes_selected = st.sidebar.multiselect("Indexes", list(INDEXES.keys()), default=["IBEX 35", "S&P 500"])
indicators_selected = st.sidebar.multiselect("Macro Indicators", list(INDICATORS.keys()), default=["US CPI (FRED)"])

period = st.sidebar.selectbox("Price period", ["6mo", "1y", "2y", "5y", "10y", "max"], index=2)
interval = st.sidebar.selectbox("Candle interval", ["1d", "1wk", "1mo"], index=0)

show_sma = st.sidebar.checkbox("SMA 20 / 50", value=True)
show_ema = st.sidebar.checkbox("EMA 12 / 26", value=False)
show_bb  = st.sidebar.checkbox("Bollinger Bands (20, 2σ)", value=True)
show_vol = st.sidebar.checkbox("Show Volume (secondary axis)", value=True)

# ---------------- Data utils ----------------
def _as_utc_naive(dt_index):
    """Make index tz-naive and sorted ascending."""
    if getattr(dt_index, "tz", None) is not None:
        dt_index = dt_index.tz_convert("UTC").tz_localize(None)
    return pd.DatetimeIndex(dt_index).sort_values()

def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns to ['Date','Open','High','Low','Close','Volume'] if present."""
    if df.empty:
        return df
    df = df.copy()

    # Flatten multi-index columns if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ['_'.join([str(x) for x in col if x]) for col in df.columns]
    
    # yfinance can return 'Date' or 'Datetime' or index; normalize to index
    if "Date" in df.columns:
        dt = pd.to_datetime(df["Date"])
        df = df.set_index(dt).drop(columns=["Date"])
    elif "Datetime" in df.columns:
        dt = pd.to_datetime(df["Datetime"])
        df = df.set_index(dt).drop(columns=["Datetime"])
    else:
        df.index = pd.to_datetime(df.index, errors="coerce")

    df.index = _as_utc_naive(df.index)

    # Make all column names lowercase strings safely
    df.columns = [str(c).lower() for c in df.columns]

    # Rename common variants
    rename_map = {}
    for c in df.columns:
        if "open" in c:
            rename_map[c] = "Open"
        elif "high" in c:
            rename_map[c] = "High"
        elif "low" in c:
            rename_map[c] = "Low"
        elif "close" in c and "adj" not in c:
            rename_map[c] = "Close"
        elif "adj close" in c or "adjclose" in c:
            rename_map[c] = "Adj Close"
        elif "volume" in c:
            rename_map[c] = "Volume"

    df = df.rename(columns=rename_map)

    # If Close missing but Adj Close exists, use Adj Close
    if "Close" not in df.columns and "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].copy()

    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=["Close"], how="any")
    return df

@st.cache_data(show_spinner=False)
def fetch(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """Robust fetch via yfinance; auto-adjust to handle splits/dividends."""
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        actions=False,
        progress=False,
        repair=True,
        threads=True,
    )
    if isinstance(df, pd.DataFrame) and not df.empty:
        df = df.reset_index(drop=False)
    else:
        return pd.DataFrame()
    return _ensure_ohlcv(df)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA/EMA/BB carefully (require enough rows)."""
    df = df.copy()
    if len(df) < 25:
        # not enough for indicators; return as-is
        return df
    if show_sma:
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
    if show_ema:
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    if show_bb:
        mid = df["Close"].rolling(20).mean()
        std = df["Close"].rolling(20).std()
        df["BB_Mid"] = mid
        df["BB_Up"] = mid + 2 * std
        df["BB_Dn"] = mid - 2 * std
    return df

def make_candlestick_figure(df: pd.DataFrame, title: str) -> go.Figure:
    """Candlestick with optional SMA/EMA/BB and Volume as secondary y-axis."""
    has_vol = show_vol and "Volume" in df.columns and df["Volume"].notna().any()

    fig = make_subplots(
        rows=2 if has_vol else 1,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22] if has_vol else [1.0],
        specs=[[{"type": "xy"}]] if not has_vol else [[{"type": "xy"}], [{"type": "bar"}]],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df.get("Open"),
            high=df.get("High"),
            low=df.get("Low"),
            close=df.get("Close"),
            name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            showlegend=False,
        ),
        row=1, col=1
    )

    # Overlays
    if "BB_Up" in df and "BB_Dn" in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Up"], line=dict(width=1, color="#90caf9"),
            name="BB Upper", hoverinfo="skip"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Dn"], line=dict(width=1, color="#90caf9"),
            fill="tonexty", fillcolor="rgba(144,202,249,0.12)",
            name="BB Lower", hoverinfo="skip"
        ), row=1, col=1)

    if "SMA_20" in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["SMA_20"], line=dict(width=1.8, color="#ffd54f"),
            name="SMA 20"
        ), row=1, col=1)
    if "SMA_50" in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["SMA_50"], line=dict(width=1.8, color="#ffb300"),
            name="SMA 50"
        ), row=1, col=1)
    if "EMA_12" in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA_12"], line=dict(width=1.2, dash="dot", color="#66bb6a"),
            name="EMA 12"
        ), row=1, col=1)
    if "EMA_26" in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA_26"], line=dict(width=1.2, dash="dot", color="#26a69a"),
            name="EMA 26"
        ), row=1, col=1)

    if has_vol:
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                name="Volume",
                marker_color="rgba(158, 158, 158, 0.6)",
                showlegend=False,
            ),
            row=2, col=1
        )
        fig.update_yaxes(title_text="Volume", row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=520 if has_vol else 480,
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16)),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(200,200,200,0.1)", tickformat=",.2f"),
        hovermode="x unified",
    )
    return fig

def plot_line(df: pd.DataFrame, name: str, units: str = "") -> go.Figure:
    """Line plot for indexes / indicators (no OHLC)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"], mode="lines",
        line=dict(width=2), name=name
    ))
    fig.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=name, x=0.01, xanchor="left", font=dict(size=16)),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(200,200,200,0.1)",
                   tickformat=",.2f" if units == "" else ",.0f",
                   title=units),
        hovermode="x unified",
    )
    return fig

# ---------------- Main layout ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Banks (Candles)",
    "📊 Indexes",
    "🏦 Macro Indicators",
    "🤖 Model Predictions"
])


# ========== TAB 1: BANKS ==========
with tab1:
    if not banks_selected:
        st.info("Select at least one bank in the sidebar.")
    for bank in banks_selected:
        ticker = BANKS[bank]
        df = fetch(ticker, period, interval)
        if df.empty or len(df) < 2:
            st.warning(f"{bank}: not enough data returned for the chosen period/interval.")
            continue
        df = add_indicators(df)
        st.plotly_chart(make_candlestick_figure(df, f"{bank} — {ticker}"), use_container_width=True)

# ========== TAB 2: INDEXES ==========
with tab2:
    if not indexes_selected:
        st.info("Select at least one index in the sidebar.")
    for name in indexes_selected:
        t = INDEXES[name]
        # For indexes, many don’t have volume / OHLC always — use Close line
        df = fetch(t, period, interval)
        if df.empty or len(df) < 2:
            st.warning(f"{name}: not enough data returned for the chosen period/interval.")
            continue
        # If OHLC exists, still show line for speed and consistency
        df_line = df[["Close"]].copy()
        st.plotly_chart(plot_line(df_line, f"{name} Performance", units="Points"), use_container_width=True)

# ========== TAB 3: INDICATORS ==========
with tab3:
    if not indicators_selected:
        st.info("Select at least one macro indicator in the sidebar.")
    for name in indicators_selected:
        t = INDICATORS[name]
        # Monthly data is typical here; force a long period so we see trend
        df = fetch(t, "max", "1mo")
        if df.empty or len(df) < 2:
            st.warning(f"{name}: not enough data returned.")
            continue
        # CPI in levels; show as line. Units label for clarity.
        st.plotly_chart(plot_line(df[["Close"]], name, units="Index level"), use_container_width=True)

# =========================================================
# 🤖 TAB 4 — MODEL PREDICTIONS
# =========================================================
import torch
import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.interpolate import make_interp_spline
from datetime import timedelta
import streamlit as st

# =========================================================
# 🧠 MODEL DEFINITIONS
# =========================================================
class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.1):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        return self.fc(out)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, dropout=0.1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


# =========================================================
# ⚙️ HELPERS
# =========================================================
def load_torch_model(path, model_type, input_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_type == "gru":
        model = GRUModel(input_size=input_size)
    else:
        model = LSTMModel(input_size=input_size)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, device


def align_features_to_scaler(df, scaler):
    """Ensure dataframe has all expected scaler columns in correct order."""
    expected = list(scaler.feature_names_in_)
    df = df.copy()
    for col in expected:
        if col not in df.columns:
            if col == "Adj Close":
                df[col] = df["Close"]
            elif col in ["Dividends", "Stock Splits"]:
                df[col] = 0.0
            else:
                df[col] = 0.0
    return df.reindex(columns=expected, fill_value=0)


def predict_future(model, device, df, scaler, features, window, forecast_horizon):
    """Multi-day autoregressive forecast."""
    df_aligned = align_features_to_scaler(df, scaler)
    df_scaled_full = pd.DataFrame(scaler.transform(df_aligned), columns=scaler.feature_names_in_)
    df_scaled = df_scaled_full[features].copy()

    preds_scaled, preds_eur = [], []
    current_df = df_scaled.copy()

    for _ in range(forecast_horizon):
        X_seq = current_df.iloc[-window:].values
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            y_scaled = model(X_tensor).cpu().numpy().ravel()[0]

        preds_scaled.append(y_scaled)

        # Inverse transform to euros
        inv = np.zeros((1, len(scaler.feature_names_in_)))
        close_idx = list(scaler.feature_names_in_).index("Close")
        inv[0, close_idx] = y_scaled
        y_eur = scaler.inverse_transform(inv)[0, close_idx]
        preds_eur.append(y_eur)

        # Append prediction to sequence
        next_row = current_df.iloc[-1].copy()
        next_row["Close"] = y_scaled
        current_df = pd.concat([current_df, next_row.to_frame().T], ignore_index=True)

    # Dates
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_horizon)

    preds_series = pd.Series(data=preds_eur, index=future_dates)

    return preds_series


# =========================================================
# 📊 MODEL PREDICTION TAB
# =========================================================
with st.tabs(["🤖 Model Predictions"])[0]:
    st.subheader("AI Stock Forecasts — GRU vs LSTM")

    # --- Sidebar control ---
    forecast_horizon = st.sidebar.slider(
        "Days to Predict Ahead",
        min_value=1,
        max_value=30,
        value=5,
        key="main_forecast_slider"
    )

    # --- Model configs ---
    BANK_MODELS = {
        "BBVA": {
            "ticker": "BBVA.MC",
            "scaler": "data/bbva_scaler.pkl",
            "gru": "models/repository/bbva_gru_best.pth",
            "lstm": "models/repository/bbva_lstm_best.pth"
        },
        "Santander": {
            "ticker": "SAN.MC",
            "scaler": "data/san_scaler.pkl",
            "gru": "models/repository/san_gru_best.pth",
            "lstm": "models/repository/san_lstm_best.pth"
        }
    }

    features = [
        "Open", "High", "Low", "Close", "Volume",
        "SMA_20", "EMA_20", "SMA_50", "Volatility_20",
        "Returns", "ECB_Rate", "Dividend_Flag", "World_Event"
    ]
    window = 60

    for bank, meta in BANK_MODELS.items():
        st.markdown(f"## {bank}")

        # --- Fetch historical data ---
        df = fetch(meta["ticker"], "1y", "1d")
        if df.empty:
            st.warning(f"No data available for {bank}")
            continue

        # --- Add indicators ---
        df["Returns"] = df["Close"].pct_change().fillna(0)
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["Volatility_20"] = df["Returns"].rolling(20).std().fillna(0)
        df["ECB_Rate"] = 0.0
        df["Dividend_Flag"] = 0
        df["World_Event"] = 0
        df = df.dropna()

        scaler = joblib.load(meta["scaler"])

        # --- Load models ---
        gru_model, dev = load_torch_model(meta["gru"], "gru", len(features))
        lstm_model, _ = load_torch_model(meta["lstm"], "lstm", len(features))

        # --- Predict ---
        gru_pred = predict_future(gru_model, dev, df, scaler, features, window, forecast_horizon)
        lstm_pred = predict_future(lstm_model, dev, df, scaler, features, window, forecast_horizon)
        last_close = df["Close"].iloc[-1]

        # --- Metrics ---
        col1, col2 = st.columns(2)
        col1.metric(f"GRU {forecast_horizon}-Day Forecast", f"{gru_pred.iloc[-1]:.2f} €", f"{gru_pred.iloc[-1]-last_close:.2f} €")
        col2.metric(f"LSTM {forecast_horizon}-Day Forecast", f"{lstm_pred.iloc[-1]:.2f} €", f"{lstm_pred.iloc[-1]-last_close:.2f} €")

        # --- Plotly chart ---
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines", name="Actual Close (€)", line=dict(color="#00A3E0", width=2)))
        fig.add_trace(go.Scatter(x=gru_pred.index, y=gru_pred.values, mode="lines+markers", name="GRU Forecast", line=dict(color="#FFD700", width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=lstm_pred.index, y=lstm_pred.values, mode="lines+markers", name="LSTM Forecast", line=dict(color="#FF6B6B", width=2, dash="dot")))

        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="#0C1E3C",
            paper_bgcolor="#0C1E3C",
            font=dict(color="#A9C0FF"),
            xaxis_title="Date",
            yaxis_title="Close (€)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        st.plotly_chart(fig, use_container_width=True, key=f"{bank}_forecast_chart")