"""
Solar Inverter Anomaly Detection — Full Pipeline
Phases 1 → 4  |  Run once to generate final_anomaly_results.csv
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings, os
warnings.filterwarnings('ignore')

os.makedirs('images', exist_ok=True)

# ══════════════════════════════════════════════════════
#  PHASE 1 — EDA & DATA CLEANING
# ══════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  PHASE 1: EDA & DATA CLEANING")
print("═"*55)

df = pd.read_csv("Plant_1_Generation_Data.csv")

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Parse datetime correctly (data uses dayfirst format)
df['timestamp'] = pd.to_datetime(df['date_time'], dayfirst=True, errors='coerce')

# Drop rows with unparseable timestamps or missing critical values
before = len(df)
df = df.dropna(subset=['timestamp', 'source_key', 'ac_power'])
df = df.drop_duplicates()
df = df[df['ac_power'] >= 0]
df = df[df['dc_power'] >= 0]
print(f"✅ Cleaned: {before:,} → {len(df):,} valid rows")

# Sort data
df = df.sort_values(['source_key', 'timestamp']).reset_index(drop=True)

# Extract date parts
df['date']  = df['timestamp'].dt.date
df['hour']  = df['timestamp'].dt.hour
df['month'] = df['timestamp'].dt.month

# Create readable inverter labels (so we don't show raw hash keys)
inv_keys    = sorted(df['source_key'].unique())
inv_map     = {k: f"INV-{i+1:02d}" for i, k in enumerate(inv_keys)}
df['inverter_id'] = df['source_key'].map(inv_map)

print(f"✅ Inverters: {df['inverter_id'].nunique()}  |  "
      f"Date range: {df['date'].min()} → {df['date'].max()}")

# ── Chart 1: Daily Power Trend ────────────────
fleet_trend = (df.groupby('date', as_index=False)
                 .agg(fleet_avg=('ac_power','mean')))
fleet_trend['date'] = pd.to_datetime(fleet_trend['date'])

fig, ax = plt.subplots(figsize=(14,5))
ax.plot(fleet_trend['date'], fleet_trend['fleet_avg'],
        color='#2196F3', lw=2, label='Fleet Avg AC Power')
ax.fill_between(fleet_trend['date'], fleet_trend['fleet_avg'],
                alpha=0.12, color='#2196F3')
ax.set_title('Chart 1 — Daily Average AC Power Output', fontsize=14, fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('AC Power (kW)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
plt.xticks(rotation=45); ax.grid(axis='y', alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig('images/chart1_daily_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart 1 saved")

# ── Chart 2: Inverter Comparison Bar Chart ────
inv_avg = (df.groupby('inverter_id', as_index=False)
             .agg(avg_power=('ac_power','mean'))
             .sort_values('avg_power'))
fleet_mean = inv_avg['avg_power'].mean()
colors = ['#e53935' if v < fleet_mean * 0.92 else '#43a047'
          for v in inv_avg['avg_power']]

fig, ax = plt.subplots(figsize=(14,6))
bars = ax.barh(inv_avg['inverter_id'], inv_avg['avg_power'],
               color=colors, edgecolor='white')
ax.axvline(fleet_mean, color='#FF9800', lw=2, ls='--',
           label=f'Fleet Mean: {fleet_mean:.1f} kW')
for bar, val in zip(bars, inv_avg['avg_power']):
    ax.text(val+1, bar.get_y()+bar.get_height()/2,
            f'{val:.1f}', va='center', fontsize=8)
ax.set_title('Chart 2 — Average AC Power by Inverter', fontsize=14, fontweight='bold')
ax.set_xlabel('Average AC Power (kW)'); ax.legend()
ax.grid(axis='x', alpha=0.4)
plt.tight_layout()
plt.savefig('images/chart2_inverter_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart 2 saved")

# ── Chart 3: Inverter Trends Over Time ────────
daily_inv = (df.groupby(['date','inverter_id'], as_index=False)
               .agg(daily_power=('ac_power','mean')))
daily_inv['date'] = pd.to_datetime(daily_inv['date'])

fig, ax = plt.subplots(figsize=(16,7))
cmap = plt.cm.get_cmap('tab20', df['inverter_id'].nunique())
for i, inv in enumerate(sorted(daily_inv['inverter_id'].unique())):
    sub = daily_inv[daily_inv['inverter_id']==inv]
    ax.plot(sub['date'], sub['daily_power'], label=inv,
            lw=1.3, color=cmap(i), alpha=0.85)
ax.set_title('Chart 3 — Daily Power Trends by Inverter', fontsize=14, fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('AC Power (kW)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
plt.xticks(rotation=45)
ax.legend(fontsize=7, ncol=3, loc='upper left')
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig('images/chart3_inverter_trends.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart 3 saved")

# ══════════════════════════════════════════════════════
#  PHASE 2 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  PHASE 2: FEATURE ENGINEERING")
print("═"*55)

# ── Aggregate to daily level ─────────────────
daily_df = (df.groupby(['date','inverter_id'], as_index=False)
              .agg(daily_power=('ac_power','mean')))
daily_df['date'] = pd.to_datetime(daily_df['date'])
daily_df = daily_df.sort_values(['inverter_id','date']).reset_index(drop=True)

# ── 7-day rolling mean & std ─────────────────
daily_df['rolling_mean_7'] = (
    daily_df.groupby('inverter_id')['daily_power']
    .transform(lambda x: x.rolling(7, min_periods=1).mean()))
daily_df['rolling_std_7'] = (
    daily_df.groupby('inverter_id')['daily_power']
    .transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0)))

# ── Z-score per inverter ─────────────────────
daily_df['z_score'] = (
    daily_df.groupby('inverter_id')['daily_power']
    .transform(lambda x: (x - x.mean()) / (x.std() + 1e-9)))

# ── Fleet average & percent deviation ────────
fleet_avg = (daily_df.groupby('date', as_index=False)
                     .agg(fleet_avg_power=('daily_power','mean')))
daily_df = daily_df.merge(fleet_avg, on='date', how='left')
daily_df['pct_dev_from_fleet'] = (
    (daily_df['daily_power'] - daily_df['fleet_avg_power'])
    / (daily_df['fleet_avg_power'] + 1e-9)) * 100

# ── Day-on-day change ────────────────────────
daily_df['day_change_pct'] = (
    daily_df.groupby('inverter_id')['daily_power']
    .pct_change().fillna(0) * 100)

# ── Lag features ─────────────────────────────
daily_df['lag_1'] = (
    daily_df.groupby('inverter_id')['daily_power'].shift(1))
daily_df['lag_7'] = (
    daily_df.groupby('inverter_id')['daily_power'].shift(7))

# ── Ratio to rolling mean ─────────────────────
daily_df['ratio_to_rollmean'] = (
    daily_df['daily_power'] / (daily_df['rolling_mean_7'] + 1e-9))

# Drop rows without enough history for lags
feature_df = daily_df.dropna().copy().reset_index(drop=True)
print(f"✅ Features created  |  Rows after lag drop: {len(feature_df)}")
print(f"   Columns: {feature_df.columns.tolist()}")

# ══════════════════════════════════════════════════════
#  PHASE 3 — MODELING
# ══════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  PHASE 3: MODELING")
print("═"*55)

# ── Part A: Rule-Based Baseline ───────────────
feature_df['rule_anomaly'] = (
    (feature_df['z_score'] < -2) |
    (feature_df['pct_dev_from_fleet'] < -20) |
    (feature_df['day_change_pct'] < -25)
).astype(int)
print(f"✅ Rule-based anomalies: {feature_df['rule_anomaly'].sum()}")

# ── Part B: Isolation Forest ──────────────────
model_features = [
    'daily_power', 'rolling_mean_7', 'rolling_std_7',
    'z_score', 'pct_dev_from_fleet', 'day_change_pct',
    'lag_1', 'ratio_to_rollmean'
]
X = feature_df[model_features]

scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X)

iso_model = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
feature_df['iso_pred']    = iso_model.fit_predict(X_scaled)
feature_df['ml_anomaly']  = (feature_df['iso_pred'] == -1).astype(int)
print(f"✅ Isolation Forest anomalies: {feature_df['ml_anomaly'].sum()}")

# ── Combined final flag ───────────────────────
feature_df['anomaly_flag'] = (
    (feature_df['rule_anomaly'] == 1) |
    (feature_df['ml_anomaly'] == 1)
).astype(int)
total_anoms = feature_df['anomaly_flag'].sum()
print(f"✅ Combined anomaly flags: {total_anoms}  "
      f"({total_anoms/len(feature_df)*100:.1f}% of records)")

# ── Chart 4: Anomaly Plot ─────────────────────
# Use all-inverter fleet average for the overall trend line
fleet_plot = (feature_df.groupby('date', as_index=False)
                        .agg(fleet_power=('daily_power','mean')))
anom_plot  = (feature_df[feature_df['anomaly_flag']==1]
              .groupby('date', as_index=False)
              .agg(anom_power=('daily_power','mean')))

fig, ax = plt.subplots(figsize=(15,5))
ax.plot(fleet_plot['date'], fleet_plot['fleet_power'],
        color='#1976D2', lw=2, label='Fleet Daily Power')
ax.scatter(anom_plot['date'], anom_plot['anom_power'],
           color='red', s=100, zorder=5, label='⚠ Anomaly Detected')
ax.set_title('Chart 4 — Detected Anomalies on Daily Power Timeline',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Date'); ax.set_ylabel('AC Power (kW)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
plt.xticks(rotation=45); ax.grid(axis='y', alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig('images/chart4_anomaly_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart 4 saved — Anomaly Timeline")

# ── Feature Importance via Random Forest ──────
# Train RF using rule_anomaly as label (our best-quality signal)
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_scaled, feature_df['rule_anomaly'])
importances = pd.DataFrame({
    'feature':    model_features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(9,5))
bars = ax.barh(importances['feature'], importances['importance'],
               color='#5C6BC0', edgecolor='white')
for bar, val in zip(bars, importances['importance']):
    ax.text(val+0.002, bar.get_y()+bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9)
ax.set_title('Chart 5 — Feature Importance (Random Forest)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(axis='x', alpha=0.4)
plt.tight_layout()
plt.savefig('images/chart5_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Chart 5 saved — Feature Importance")

# ══════════════════════════════════════════════════════
#  PHASE 4 — EXPLAINABLE AI (XAI)
# ══════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  PHASE 4: EXPLAINABLE AI")
print("═"*55)

def explain_row(row):
    """Generate a plain-English explanation for every row."""
    if row['anomaly_flag'] == 0:
        return "Normal Operation"
    reasons = []
    if row['z_score'] < -2:
        reasons.append(f"Very low output vs history (z={row['z_score']:.2f})")
    if row['pct_dev_from_fleet'] < -20:
        reasons.append(
            f"Performing {abs(row['pct_dev_from_fleet']):.0f}% below fleet avg")
    if row['day_change_pct'] < -25:
        reasons.append(
            f"Sharp drop from yesterday ({row['day_change_pct']:.0f}%)")
    if row['ratio_to_rollmean'] < 0.7:
        reasons.append(
            f"Output only {row['ratio_to_rollmean']*100:.0f}% of recent 7-day avg")
    if row['ml_anomaly'] == 1 and not reasons:
        reasons.append("ML model flagged unusual pattern in combined metrics")
    return " | ".join(reasons)

feature_df['explanation'] = feature_df.apply(explain_row, axis=1)

# Summary of anomaly reasons
anom_rows = feature_df[feature_df['anomaly_flag'] == 1]
print(f"\n📋 Anomaly breakdown by inverter:")
inv_anom = (feature_df.groupby('inverter_id')['anomaly_flag']
            .sum().sort_values(ascending=False))
print(inv_anom.to_string())

# Save final results
feature_df.to_csv('final_anomaly_results.csv', index=False)
print(f"\n✅ Saved: final_anomaly_results.csv  ({len(feature_df)} rows)")

# ══════════════════════════════════════════════════════
#  PRINT FINAL MODEL SUMMARY
# ══════════════════════════════════════════════════════
print(f"""
╔══════════════════════════════════════════════════╗
║         🎯 PIPELINE COMPLETE — SUMMARY           ║
╠══════════════════════════════════════════════════╣
║  Total records modelled : {len(feature_df):>6}                 ║
║  Total anomalies found  : {int(feature_df['anomaly_flag'].sum()):>6}                 ║
║  Rule-based flags       : {int(feature_df['rule_anomaly'].sum()):>6}                 ║
║  ML (Isolation Forest)  : {int(feature_df['ml_anomaly'].sum()):>6}                 ║
║  Worst inverter         : {inv_anom.idxmax():<20}     ║
╚══════════════════════════════════════════════════╝
""")