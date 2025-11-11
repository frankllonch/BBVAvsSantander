# app_timeseries.py
import os
import json
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import datetime as dt
from streamlit.components.v1 import html as st_html

st.set_page_config(page_title="Markets — Time Series", page_icon="📈", layout="wide")

# -------------------------------
# THEME (immutable dark mode)
# -------------------------------
st.markdown("""
<style>
  :root {
    --bg: #0C1E3C;
    --card: #13254a;
    --text: #E6F0FF;
    --muted: #9DB7E5;
    --accent: #00A3E0;
    --accent2: #FFD700;
  }
  .stApp { background: var(--bg); color: var(--text); }
  .card {
    background: var(--card);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 0 10px rgba(0,0,0,.35);
  }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Data config
# -------------------------------
START_DATE = "2000-01-01"

SERIES = {
    "BBVA (BBVA.MC)": {"ticker": "BBVA.MC", "source": "yahoo"},
    "Santander (SAN.MC)": {"ticker": "SAN.MC", "source": "yahoo"},
    "IBEX-35 (^IBEX)": {"ticker": "^IBEX", "source": "yahoo"},
    "EuroStoxx50 (^STOXX50E)": {"ticker": "^STOXX50E", "source": "yahoo"},
    "S&P 500 (^GSPC)": {"ticker": "^GSPC", "source": "yahoo"},
    "NASDAQ (^IXIC)": {"ticker": "^IXIC", "source": "yahoo"},
    # Inflation: monthly US CPI (FRED) is available via yfinance as CPIAUCSL.
    # If you prefer Euro Area HICP later, swap to a Euro indicator if available.
    "CPI (CPIAUCSL)": {"ticker": "CPIAUCSL", "source": "yahoo", "is_cpi": True},
}

DEFAULT_ON = [
    "BBVA (BBVA.MC)",
    "Santander (SAN.MC)",
    "IBEX-35 (^IBEX)",
    "EuroStoxx50 (^STOXX50E)",
]

# -------------------------------
# Helpers
# -------------------------------
@st.cache_data(show_spinner=False)
@st.cache_data(show_spinner=False)

def fetch_series(ticker: str, start: str) -> pd.DataFrame:
    """Fetch 'Close' prices from Yahoo Finance or equivalent source and return a clean 2-column DataFrame."""
    try:
        df = yf.download(ticker, start=start, progress=False, auto_adjust=False, actions=False)
    except Exception:
        return pd.DataFrame(columns=["Date", "Close"]).set_index("Date")

    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Close"]).set_index("Date")

    # Handle multi-index (e.g. multiple tickers or weird structure)
    if isinstance(df.columns, pd.MultiIndex):
        # Take first level named 'Close' if exists
        if ("Close", ticker) in df.columns:
            s = df[("Close", ticker)]
        elif ("Close", "") in df.columns:
            s = df[("Close", "")]
        elif "Close" in df.columns.get_level_values(0):
            s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
        else:
            s = df.iloc[:, 0]
    else:
        # Normal single-level DataFrame
        if "Close" in df.columns:
            s = df["Close"]
        elif "Adj Close" in df.columns:
            s = df["Adj Close"]
        elif "Value" in df.columns:
            s = df["Value"]
        else:
            # fallback to first numeric column
            s = df.select_dtypes(include="number").iloc[:, 0]

    # Convert to Series
    s = pd.Series(s.values.ravel(), index=pd.to_datetime(s.index), name="Close").sort_index()

    # Ensure output is 2-column DF
    out = pd.DataFrame({"Date": s.index, "Close": s.values}).set_index("Date")

    return out

@st.cache_data(show_spinner=False)
def load_all_series():
    data = {}
    for name, meta in SERIES.items():
        df = fetch_series(meta["ticker"], START_DATE)
        # Normalize CPI to an index=100 at first valid point for clearer overlay
        if meta.get("is_cpi", False) and not df.empty:
            base = df["Close"].dropna().iloc[0]
            if base != 0 and not np.isnan(base):
                df["Close"] = df["Close"] / base * 100.0
        data[name] = df
    return data

def to_apex_series_dict(data_dict: dict, include_names: list, normalize: bool):
    """
    Build ApexCharts series list: [{name: ..., data: [[ts, value], ...]}]
    If normalize is True, each series is rebased to 100 at its first valid point.
    """
    series_list = []
    for name in include_names:
        df = data_dict.get(name)
        if df is None or df.empty:
            continue
        s = df["Close"].copy()
        # Optional normalization to 100 baseline per series
        if normalize:
            base = s.dropna().iloc[0] if not s.dropna().empty else np.nan
            if base and not np.isnan(base) and base != 0:
                s = (s / base) * 100.0
        # convert to ms timestamps for Apex
        points = [[int(pd.Timestamp(idx).timestamp() * 1000), float(val)] 
                  for idx, val in s.dropna().items()]
        series_list.append({"name": name, "data": points})
    return series_list

# -------------------------------
# Sidebar controls
# -------------------------------
st.sidebar.markdown("## 📊 Series")
enable = {}
for label in SERIES.keys():
    enable[label] = st.sidebar.checkbox(label, value=(label in DEFAULT_ON))

st.sidebar.markdown("---")
normalize = st.sidebar.checkbox("Normalize to 100 (rebased)", value=False)
st.sidebar.markdown("---")
st.sidebar.caption("Zoom is disabled by design. Use legend or checkboxes to toggle series.")

# -------------------------------
# Fetch data
# -------------------------------
with st.spinner("Fetching market data…"):
    data_map = load_all_series()

selected_names = [k for k, v in enable.items() if v]
if not selected_names:
    st.warning("Select at least one series from the sidebar.")
    st.stop()

series_for_apex = to_apex_series_dict(data_map, selected_names, normalize=normalize)

# -------------------------------
# Tailwind + ApexCharts HTML
# -------------------------------
# We render our own HTML block so we can use Tailwind UI + ApexCharts directly.
apex_series_json = json.dumps(series_for_apex)


html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Market Dashboard — Plotly</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    body {{
      background-color: #0b0f19;
      color: #e0e6f0;
      font-family: 'Inter', sans-serif;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}

    .wrapper {{
      width: 95%;
      max-width: 1500px;
      margin-top: 30px;
    }}

    .chart-container {{
      width: 100%;
      height: 550px;
      margin: 30px 0;
      background: #111827;
      border-radius: 8px;
      box-shadow: 0 0 12px rgba(0,0,0,0.4);
      overflow: hidden;
    }}

    #toggle-panel {{
      background: #111827;
      border-top: 2px solid #00a3e0;
      padding: 25px 20px;
      text-align: bottom;
      border-radius: 1px;
      width: 100%;
      max-width: 1300px;
      margin: 40px auto 80px;
      box-shadow: 0 0 15px rgba(0,0,0,0.4);
    }}

    #toggle-panel h3 {{
      color: #00a3e0;
      font-weight: 600;
      font-size: 1.1rem;
      margin-bottom: 10px;
    }}

    #toggles {{
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 12px;
      margin-top: 15px;
    }}

    label {{
      color: #9db7e5;
      font-size: 0.9rem;
      display: flex;
      align-items: center;
      gap: 6px;
    }}

    input[type="checkbox"] {{
      accent-color: #00a3e0;
      transform: scale(1.1);
      cursor: pointer;
    }}
  </style>
</head>

<body>
  <div class="wrapper">
    <h1 class="text-2xl font-semibold text-center text-[#e0e6f0] mb-6">
      Financial Market Dashboard
    </h1>
    <p class="text-center text-[#9db7e5] text-sm mb-10">
      🖱️ Drag to zoom — Double-click to reset — Scroll to pan
    </p>

    <!-- Charts -->
    <div id="chart_stocks" class="chart-container"></div>
    <div id="chart_indices" class="chart-container"></div>
    <div id="chart_macro" class="chart-container"></div>

    <!-- Toggles BELOW charts -->
    <div id="toggle-panel">
      <h3>Toggle Data Series</h3>
      <div id="toggles"></div>
    </div>
  </div>

  <script>
    const seriesData = {apex_series_json};

    // --- Groups ---
    const stocks = seriesData.filter(s => s.name.includes("BBVA") || s.name.includes("Santander"));
    const indices = seriesData.filter(s =>
      s.name.includes("IBEX") || s.name.includes("EuroStoxx") || s.name.includes("S&P") || s.name.includes("NASDAQ")
    );
    const macro = seriesData.filter(s =>
      s.name.includes("CPI") || s.name.includes("Inflation")
    );

    // --- Helper: convert to Plotly traces ---
    function toPlotly(series, scale=1) {{
      return series.map(s => {{
        const dates = s.data.map(d => new Date(d[0]));
        const values = s.data.map(d => d[1] / scale);
        return {{
          x: dates,
          y: values,
          mode: "lines",
          name: s.name,
          line: {{ width: 1.8, shape: "spline" }},
          type: "scattergl",
          visible: true
        }};
      }});
    }}

    // --- Layout base ---
    const layoutBase = (title, ytitle) => {{
      return {{
        title: {{ text: title, font: {{ color: '#00a3e0', size: 16 }} }},
        paper_bgcolor: '#111827',
        plot_bgcolor: '#111827',
        font: {{ color: '#e0e6f0' }},
        margin: {{ t: 40, l: 60, r: 30, b: 60 }},
        hovermode: 'x unified',
        xaxis: {{ showgrid: true, gridcolor: '#1e293b' }},
        yaxis: {{ title: ytitle, showgrid: true, gridcolor: '#1e293b' }},
        legend: {{ orientation: 'h', y: -0.3, x: 0.5, xanchor: 'center' }}
      }};
    }};

    // --- Render all charts ---
    Plotly.newPlot("chart_stocks", toPlotly(stocks, 1), layoutBase("Stocks (EUR)", "Price (€)"), {{responsive: true}});
    Plotly.newPlot("chart_indices", toPlotly(indices, 1000), layoutBase("Indices (×1,000)", "Points (×1,000)"), {{responsive: true}});
    Plotly.newPlot("chart_macro", toPlotly(macro, 1), layoutBase("Macro (Inflation)", "Base 100"), {{responsive: true}});

    // --- Build toggles BELOW charts ---
    const toggles = document.getElementById("toggles");
    seriesData.forEach((s, idx) => {{
      const id = "chk_" + idx;
      const label = document.createElement("label");
      label.innerHTML = `<input type="checkbox" id="${{id}}" checked> ${{s.name}}`;
      toggles.appendChild(label);
    }});

    // --- Toggle visibility dynamically ---
    seriesData.forEach((s, idx) => {{
      const id = "chk_" + idx;
      document.getElementById(id).addEventListener("change", (e) => {{
        const visible = e.target.checked ? true : "legendonly";
        const update = (chartId, group) => {{
          const traceIdx = group.findIndex(g => g.name === s.name);
          if (traceIdx !== -1) {{
            Plotly.restyle(chartId, {{ visible: [visible] }}, [traceIdx]);
          }}
        }};
        update("chart_stocks", stocks);
        update("chart_indices", indices);
        update("chart_macro", macro);
      }});
    }});
  </script>
</body>
</html>
"""
# Render HTML block (use full width)
st_html(html, height=760, scrolling=False)