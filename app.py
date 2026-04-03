"""
☀️ Solar Inverter Anomaly Detection & Risk Monitoring Dashboard
Phase 5 — Streamlit App
Run with:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ── Page Configuration ────────────────────────────────────────
st.set_page_config(
    page_title="Solar Risk Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        padding: 20px; border-radius: 12px; text-align: center;
        color: white; margin: 5px;
    }
    .metric-value { font-size: 2.2rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; opacity: 0.85; margin-top: 4px; }
    .alert-card {
        background: #fff3e0; border-left: 5px solid #FF9800;
        padding: 12px 16px; border-radius: 6px; margin: 6px 0;
    }
    .normal-card {
        background: #e8f5e9; border-left: 5px solid #4CAF50;
        padding: 12px 16px; border-radius: 6px; margin: 6px 0;
    }
    section[data-testid="stSidebar"] { background-color: #0f2744; }
    section[data-testid="stSidebar"] * { color: white !important; }
    h1, h2, h3 { color: #1e3a5f; }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("final_anomaly_results.csv")
    df['date'] = pd.to_datetime(df['date'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ 'final_anomaly_results.csv' not found. "
             "Please run **pipeline.py** first.")
    st.code("python pipeline.py", language="bash")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ☀️ Solar Risk Monitor")
    st.markdown("---")
    st.markdown("### 🔍 Filters")

    inverter_options = ['All Inverters'] + sorted(df['inverter_id'].unique().tolist())
    selected_inverter = st.selectbox("Select Inverter:", inverter_options)

    date_min = df['date'].min().date()
    date_max = df['date'].max().date()
    date_range = st.date_input(
        "Date Range:",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max
    )

    show_only_anomalies = st.checkbox("Show anomalies only", value=False)

    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown("""
    This dashboard detects underperforming solar inverters using:
    - **Rule-based** z-score & fleet deviation checks
    - **Isolation Forest** ML model
    - **Plain-English** explanations for every flag
    """)

# ── Apply Filters ─────────────────────────────────────────────
filtered = df.copy()

if selected_inverter != 'All Inverters':
    filtered = filtered[filtered['inverter_id'] == selected_inverter]

if len(date_range) == 2:
    start_date = pd.Timestamp(date_range[0])
    end_date   = pd.Timestamp(date_range[1])
    filtered = filtered[
        (filtered['date'] >= start_date) &
        (filtered['date'] <= end_date)
    ]

if show_only_anomalies:
    filtered = filtered[filtered['anomaly_flag'] == 1]

# ── Page Title ─────────────────────────────────────────────────
st.markdown("# ☀️ Anomaly Detection & Risk Monitoring Dashboard")
st.markdown("**Plant 1 — Solar Generation Analysis** | May–Jun 2020")
st.markdown("---")

# ══════════════════════════════════════════════════════════════
#  SECTION 1: OVERVIEW KPIs
# ══════════════════════════════════════════════════════════════
st.markdown("## 📊 Overview")

total_anomalies  = int(filtered['anomaly_flag'].sum())
total_inverters  = int(filtered['inverter_id'].nunique())
total_records    = len(filtered)
pct_anomalous    = (total_anomalies / total_records * 100) if total_records > 0 else 0
avg_daily_power  = filtered['daily_power'].mean()

# Worst inverter (most anomalies)
inv_anom_counts  = df.groupby('inverter_id')['anomaly_flag'].sum()
worst_inverter   = inv_anom_counts.idxmax()
worst_count      = int(inv_anom_counts.max())

# Best inverter (highest avg power)
inv_avg_power    = df.groupby('inverter_id')['daily_power'].mean()
best_inverter    = inv_avg_power.idxmax()

col1, col2, col3, col4, col5 = st.columns(5)

def kpi_card(col, icon, value, label):
    col.markdown(f"""
    <div class="metric-card">
        <div style="font-size:1.8rem">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

kpi_card(col1, "⚠️", total_anomalies,          "Anomalies Detected")
kpi_card(col2, "🔌", total_inverters,           "Inverters Monitored")
kpi_card(col3, "📉", f"{pct_anomalous:.1f}%",   "Anomaly Rate")
kpi_card(col4, "⚡", f"{avg_daily_power:.1f}kW", "Avg Daily Power")
kpi_card(col5, "🚨", worst_inverter,            f"Highest Risk ({worst_count} flags)")

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  SECTION 2: TREND CHART WITH ANOMALIES
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(f"## 📈 Daily Power Trend — {selected_inverter}")

fig, ax = plt.subplots(figsize=(15, 5))

if selected_inverter == 'All Inverters':
    # Plot fleet average
    fleet = (filtered.groupby('date', as_index=False)
                     .agg(fleet_power=('daily_power','mean')))
    ax.plot(fleet['date'], fleet['fleet_power'],
            color='#1976D2', lw=2, label='Fleet Avg Daily Power')
    ax.fill_between(fleet['date'], fleet['fleet_power'],
                    alpha=0.1, color='#1976D2')
    # Anomaly points (daily fleet avg on anomaly days)
    anom_dates = filtered[filtered['anomaly_flag']==1]['date'].unique()
    anom_pts   = fleet[fleet['date'].isin(anom_dates)]
    ax.scatter(anom_pts['date'], anom_pts['fleet_power'],
               color='red', s=120, zorder=5, label='⚠ Anomaly Day')
else:
    ax.plot(filtered['date'], filtered['daily_power'],
            color='#1976D2', lw=2, label=f'{selected_inverter} Daily Power')
    ax.fill_between(filtered['date'], filtered['daily_power'],
                    alpha=0.1, color='#1976D2')
    anoms = filtered[filtered['anomaly_flag']==1]
    ax.scatter(anoms['date'], anoms['daily_power'],
               color='red', s=120, zorder=5, label='⚠ Anomaly Detected')

    # Rolling mean line
    ax.plot(filtered['date'], filtered['rolling_mean_7'],
            color='#FF9800', lw=1.5, ls='--', alpha=0.7,
            label='7-day Rolling Mean')

ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('AC Power (kW)', fontsize=11)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
plt.xticks(rotation=45)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.35)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# ══════════════════════════════════════════════════════════════
#  SECTION 3: INVERTER COMPARISON
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🔌 Inverter Performance Comparison")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("### Average Daily Power by Inverter")
    inv_summary = (df.groupby('inverter_id', as_index=False)
                     .agg(avg_power=('daily_power','mean'),
                          anomalies=('anomaly_flag','sum'))
                     .sort_values('avg_power'))
    fleet_mean = inv_summary['avg_power'].mean()
    colors_bar = ['#e53935' if v < fleet_mean * 0.95 else '#43a047'
                  for v in inv_summary['avg_power']]

    fig2, ax2 = plt.subplots(figsize=(8, 7))
    bars = ax2.barh(inv_summary['inverter_id'], inv_summary['avg_power'],
                    color=colors_bar, edgecolor='white')
    ax2.axvline(fleet_mean, color='#FF9800', lw=2, ls='--',
                label=f'Fleet Mean: {fleet_mean:.1f} kW')
    for bar, val in zip(bars, inv_summary['avg_power']):
        ax2.text(val+0.5, bar.get_y()+bar.get_height()/2,
                 f'{val:.1f}', va='center', fontsize=8)
    ax2.legend(fontsize=9)
    ax2.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

with col_right:
    st.markdown("### Anomaly Count by Inverter")
    inv_anom = (df.groupby('inverter_id', as_index=False)
                  .agg(anomalies=('anomaly_flag','sum'))
                  .sort_values('anomalies', ascending=True))
    colors_anom = ['#e53935' if v >= 5 else
                   '#FF9800' if v >= 3 else '#43a047'
                   for v in inv_anom['anomalies']]

    fig3, ax3 = plt.subplots(figsize=(8, 7))
    bars3 = ax3.barh(inv_anom['inverter_id'], inv_anom['anomalies'],
                     color=colors_anom, edgecolor='white')
    for bar, val in zip(bars3, inv_anom['anomalies']):
        ax3.text(val+0.05, bar.get_y()+bar.get_height()/2,
                 str(int(val)), va='center', fontsize=9, fontweight='bold')
    ax3.set_xlabel('Number of Anomaly Flags')
    ax3.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

# ══════════════════════════════════════════════════════════════
#  SECTION 4: XAI — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🧠 Explainable AI — Why Are Anomalies Flagged?")

col_fi, col_exp = st.columns([1, 1])

with col_fi:
    st.markdown("### Feature Importance")
    st.caption("Which signals matter most in detecting anomalies?")
    if os.path.exists('images/chart5_feature_importance.png'):
        st.image('images/chart5_feature_importance.png', use_column_width=True)
    else:
        st.info("Run pipeline.py to generate feature importance chart.")

with col_exp:
    st.markdown("### How to Read the Signals")
    st.markdown("""
    | Signal | What It Means |
    |---|---|
    | **z_score < -2** | Output much lower than this inverter's own history |
    | **pct_dev_from_fleet < -20%** | Performing 20%+ below all other inverters that day |
    | **day_change_pct < -25%** | Sudden sharp drop since yesterday |
    | **ratio_to_rollmean < 0.7** | Only 70% of its own recent 7-day average |
    | **ML flag** | Isolation Forest detected an unusual pattern in combined metrics |

    **Green = Normal ✅ | Orange = Mild ⚠️ | Red = Severe 🚨**
    """)

# ══════════════════════════════════════════════════════════════
#  SECTION 5: FLAGGED RECORDS TABLE
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🚨 Flagged Anomaly Records & Explanations")

anomaly_records = filtered[filtered['anomaly_flag'] == 1].copy()

if anomaly_records.empty:
    st.success("✅ No anomalies detected for the current selection!")
else:
    st.warning(f"⚠️ **{len(anomaly_records)} anomalous records** found in current view.")

    display_cols = {
        'date':               'Date',
        'inverter_id':        'Inverter',
        'daily_power':        'Daily Power (kW)',
        'pct_dev_from_fleet': 'Fleet Deviation (%)',
        'z_score':            'Z-Score',
        'day_change_pct':     'Day Change (%)',
        'rule_anomaly':       'Rule Flag',
        'ml_anomaly':         'ML Flag',
        'explanation':        'Explanation'
    }
    display_df = (anomaly_records[list(display_cols.keys())]
                  .rename(columns=display_cols)
                  .sort_values('Date'))
    display_df['Daily Power (kW)']    = display_df['Daily Power (kW)'].round(2)
    display_df['Fleet Deviation (%)'] = display_df['Fleet Deviation (%)'].round(1)
    display_df['Z-Score']             = display_df['Z-Score'].round(2)
    display_df['Day Change (%)']      = display_df['Day Change (%)'].round(1)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rule Flag": st.column_config.NumberColumn(format="%d"),
            "ML Flag":   st.column_config.NumberColumn(format="%d"),
        }
    )

    # Quick per-inverter summary
    st.markdown("### Summary by Inverter")
    summary = (anomaly_records.groupby('inverter_id')
               .agg(
                   Anomalies=('anomaly_flag','sum'),
                   Avg_Power=('daily_power','mean'),
                   Avg_Fleet_Dev=('pct_dev_from_fleet','mean')
               )
               .rename(columns={
                   'Avg_Power':'Avg Power (kW)',
                   'Avg_Fleet_Dev':'Avg Fleet Dev (%)'
               })
               .sort_values('Anomalies', ascending=False)
               .reset_index())
    summary['Avg Power (kW)']   = summary['Avg Power (kW)'].round(2)
    summary['Avg Fleet Dev (%)'] = summary['Avg Fleet Dev (%)'].round(1)
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════
#  SECTION 6: SIMPLE Q&A CHATBOT
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 💬 Quick Insights — Ask a Question")
st.caption("Try: 'most anomalies' · 'worst inverter' · 'average power' · "
           "'best inverter' · 'how many anomalies' · 'total inverters'")

query = st.text_input("Type your question here:", placeholder="e.g. which inverter has the most anomalies?")

if query:
    q = query.lower().strip()

    inv_anom_counts_all = df.groupby('inverter_id')['anomaly_flag'].sum()
    inv_avg_all         = df.groupby('inverter_id')['daily_power'].mean()
    total_flags         = int(df['anomaly_flag'].sum())

    if any(w in q for w in ['most anomalies', 'worst inverter', 'highest risk', 'worst']):
        ans = inv_anom_counts_all.idxmax()
        cnt = int(inv_anom_counts_all.max())
        st.info(f"🚨 **{ans}** has the most anomalies with **{cnt} flagged days**.")

    elif any(w in q for w in ['best inverter', 'best performing', 'highest power', 'top']):
        ans = inv_avg_all.idxmax()
        val = inv_avg_all.max()
        st.success(f"🏆 **{ans}** is the best performer with an average of **{val:.1f} kW**.")

    elif any(w in q for w in ['average power', 'avg power', 'mean power']):
        val = df['daily_power'].mean()
        st.info(f"⚡ The overall average daily power across all inverters is **{val:.2f} kW**.")

    elif any(w in q for w in ['how many anomalies', 'total anomalies', 'count anomalies']):
        st.info(f"⚠️ A total of **{total_flags} anomalies** were detected across all inverters.")

    elif any(w in q for w in ['total inverters', 'how many inverters', 'number of inverters']):
        n = df['inverter_id'].nunique()
        st.info(f"🔌 There are **{n} inverters** being monitored in this plant.")

    elif any(w in q for w in ['date', 'when', 'period', 'range']):
        d_min = df['date'].min().strftime('%d %b %Y')
        d_max = df['date'].max().strftime('%d %b %Y')
        st.info(f"📅 The data covers **{d_min}** to **{d_max}**.")

    elif any(w in q for w in ['fleet', 'fleet average']):
        fleet_val = df['fleet_avg_power'].mean()
        st.info(f"🌐 The fleet-wide average daily power is **{fleet_val:.2f} kW**.")

    else:
        st.warning("I can answer questions about: **most anomalies**, "
                   "**worst/best inverter**, **average power**, "
                   "**how many anomalies**, **total inverters**, **date range**, **fleet average**.")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.8rem'>"
    "☀️ Solar Anomaly Detection System · Built with Python & Streamlit"
    "</div>",
    unsafe_allow_html=True
)