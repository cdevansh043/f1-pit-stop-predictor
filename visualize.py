import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import precision_recall_curve

# ── style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f0f0f', 'axes.facecolor': '#1a1a1a',
    'axes.edgecolor': '#444', 'axes.labelcolor': 'white',
    'xtick.color': 'white', 'ytick.color': 'white',
    'text.color': 'white', 'grid.color': '#333',
    'grid.linestyle': '--', 'font.family': 'monospace'
})
F1_RED = '#e8002d'
F1_SILVER = '#c0c0c0'
TEAL = '#00d4aa'
AMBER = '#f5a623'

import json
import os
import sys

if not os.path.exists('metrics.json'):
    sys.exit("metrics.json not found. Run train.py first.")
with open('metrics.json') as f:
    metrics = json.load(f)
data = joblib.load('processed_data.pkl')
X_test, y_test, FEATURES = data['X_test_scaled'], np.asarray(data['y_test']), data['FEATURES']
test_meta = data['test_meta']
results = joblib.load('model_results.pkl')

# Per-model numbers come from metrics.json (baseline is stored under its own key)
all_metrics = {**metrics['models'], 'Tyre-age baseline': metrics['baseline']}
model_names = [m for m in all_metrics if m in results]
n_test = metrics['n_test']
prevalence = metrics['prevalence_test']

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Model Comparison Dashboard
# ══════════════════════════════════════════════════════════════════════════════
fig1 = plt.figure(figsize=(20, 12))
fig1.suptitle(f'F1 Pit Stop Predictor — Model Comparison (2024 test, n={n_test})',
              fontsize=18, fontweight='bold', color=F1_RED, y=0.98)
gs = gridspec.GridSpec(2, 4, figure=fig1, hspace=0.45, wspace=0.35, top=0.92)

pr_aucs    = [all_metrics[m]['pr_auc'] for m in model_names]
f1_scores  = [all_metrics[m]['f1'] for m in model_names]
precisions = [all_metrics[m]['precision'] for m in model_names]
recalls    = [all_metrics[m]['recall'] for m in model_names]
colors     = [F1_RED, TEAL, AMBER, F1_SILVER][:len(model_names)]
# Two-line tick labels so the four names fit side by side without rotation
tick_labels = [m.replace(' ', '\n', 1) for m in model_names]

# — PR-AUC bar chart —
ax1 = fig1.add_subplot(gs[0, 0])
bars = ax1.bar(tick_labels, pr_aucs, color=colors, edgecolor='white', linewidth=0.5)
ax1.axhline(prevalence, color='#888', linestyle='--', lw=1, label=f'Prevalence ({prevalence:.3f})')
ax1.set_ylim(0, max(max(pr_aucs), prevalence) * 1.2)
ax1.set_title('PR-AUC (pit class)', fontweight='bold', color=F1_SILVER)
ax1.set_ylabel('PR-AUC')
ax1.legend(fontsize=8)
for bar, val in zip(bars, pr_aucs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f'{val:.3f}', ha='center', va='bottom', fontsize=10, color='white')
ax1.tick_params(axis='x', labelsize=9)

# — F1 / Precision / Recall grouped bar —
ax2 = fig1.add_subplot(gs[0, 1])
x = np.arange(len(model_names))
w = 0.25
ax2.bar(x - w, f1_scores,  w, label='F1',        color=TEAL,   edgecolor='white', linewidth=0.4)
ax2.bar(x,     precisions, w, label='Precision',  color=AMBER,  edgecolor='white', linewidth=0.4)
ax2.bar(x + w, recalls,    w, label='Recall',     color=F1_RED, edgecolor='white', linewidth=0.4)
ax2.set_xticks(x); ax2.set_xticklabels(tick_labels, fontsize=9)
ax2.set_ylim(0, 1.05)
ax2.set_title('Pit-Lap Class Metrics', fontweight='bold', color=F1_SILVER)
ax2.legend(fontsize=8)

# — Precision-recall curves, all models plus baseline —
ax3 = fig1.add_subplot(gs[0, 2:4])
for name, col in zip(model_names, colors):
    prec, rec, _ = precision_recall_curve(y_test, results[name]['y_proba'])
    # Drop sklearn's appended (recall=0, precision=1) end point; it draws a spike up the y-axis
    ax3.plot(rec[:-1], prec[:-1], color=col, lw=2, label=f"{name} (PR-AUC {all_metrics[name]['pr_auc']:.3f})")
ax3.axhline(prevalence, color='#666', linestyle='--', lw=1, label='No-skill (prevalence)')
ax3.set_xlabel('Recall'); ax3.set_ylabel('Precision')
ax3.set_ylim(0, 1.05)
ax3.set_title('Precision-Recall Curves', fontweight='bold', color=F1_SILVER)
ax3.legend(fontsize=8)

# — Confusion matrices (bottom row, from metrics.json counts) —
for idx, name in enumerate(model_names):
    ax = fig1.add_subplot(gs[1, idx])
    c = all_metrics[name]['confusion']
    cm = np.array([[c['tn'], c['fp']], [c['fn'], c['tp']]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax,
                linewidths=0.5, linecolor='#333',
                xticklabels=['No Pit','Pit'], yticklabels=['No Pit','Pit'],
                cbar=False)
    ax.set_title(f'Confusion Matrix (n={int(cm.sum())})\n{name}', fontweight='bold', color=F1_SILVER)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

plt.savefig('fig1_model_comparison.png', dpi=150, bbox_inches='tight', facecolor=fig1.get_facecolor())
plt.show()
print("Saved fig1_model_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — XGBoost Feature Importance
# ══════════════════════════════════════════════════════════════════════════════
xgb_model   = results['XGBoost']['model']
importances = xgb_model.feature_importances_
feat_df     = pd.DataFrame({'Feature': FEATURES, 'Importance': importances})
feat_df     = feat_df.sort_values('Importance', ascending=True)

fig2, ax = plt.subplots(figsize=(12, 8))
fig2.patch.set_facecolor('#0f0f0f')
bars = ax.barh(feat_df['Feature'], feat_df['Importance'],
               color=[F1_RED if v > feat_df['Importance'].median() else TEAL for v in feat_df['Importance']],
               edgecolor='white', linewidth=0.4)
for bar, val in zip(bars, feat_df['Importance']):
    # Background box keeps the value readable where it crosses the median line
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=8, color='white', zorder=3,
            bbox=dict(facecolor='#1a1a1a', edgecolor='none', pad=1))
ax.set_xlabel('Feature Importance (XGBoost gain)')
ax.set_title('Feature Importance — What Drives Pit Stop Predictions?',
             fontsize=14, fontweight='bold', color=F1_RED, pad=15)
ax.axvline(feat_df['Importance'].median(), color=AMBER, linestyle='--', lw=1.5, label='Median')
ax.legend()
plt.tight_layout()
plt.savefig('fig2_feature_importance.png', dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.show()
print("Saved fig2_feature_importance.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Lap Timeline: Predicted vs Actual (first 2024 test race and driver)
# ══════════════════════════════════════════════════════════════════════════════
# Test rows are the 2024 rows of f1_features.csv in file order; same filter as preprocessing.py
df = pd.read_csv('f1_features.csv').dropna(subset=FEATURES + ['pit_next_lap'])
df = df[df['Year'] == 2024].reset_index(drop=True)
assert len(df) == len(test_meta) == n_test, "f1_features.csv does not match processed_data.pkl; rerun preprocessing.py"
first = test_meta.iloc[0]
race_mask = ((test_meta['Year'] == 2024) & (test_meta['RaceName'] == first['RaceName'])
             & (test_meta['Driver'] == first['Driver'])).values
race_df = df[race_mask].copy()
race_df['predicted_prob'] = results['XGBoost']['y_proba'][race_mask]
race_df['predicted_pit']  = results['XGBoost']['y_pred'][race_mask]
race_df = race_df.sort_values('LapNumber')
race_label = f"{first['Driver']} — 2024 {first['RaceName']} Grand Prix"
# pit_next_lap = 1 means the car pits at the end of this lap
pit_laps = race_df[race_df['pit_next_lap'] == 1]['LapNumber']

fig3, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
fig3.patch.set_facecolor('#0f0f0f')
fig3.suptitle(f'{race_label}: Pit Stop Prediction Timeline',
              fontsize=15, fontweight='bold', color=F1_RED, y=1.01)

laps = race_df['LapNumber'].values

# Panel 1 — Lap time + pit markers
axes[0].plot(laps, race_df['lap_time_seconds'], color=TEAL, lw=1.5, label='Lap Time (s)')
axes[0].plot(laps, race_df['rolling_avg_lap_time'], color=AMBER, lw=1, linestyle='--', label='Rolling Avg')
for lap in pit_laps:
    axes[0].axvline(lap, color=F1_RED, lw=2, alpha=0.8)
axes[0].set_ylabel('Lap Time (s)'); axes[0].legend(fontsize=8)
axes[0].set_title('Lap Time vs Rolling Average  |  Red = Lap Before Actual Pit', color=F1_SILVER)

# Panel 2 — Pit probability
axes[1].fill_between(laps, race_df['predicted_prob'], alpha=0.4, color=F1_RED)
axes[1].plot(laps, race_df['predicted_prob'], color=F1_RED, lw=1.5, label='Pit Probability')
axes[1].axhline(0.5, color=AMBER, linestyle='--', lw=1, label='Decision threshold (0.5)')
for lap in pit_laps:
    axes[1].axvline(lap, color=F1_RED, lw=2, alpha=0.8)
axes[1].set_ylim(0, 1); axes[1].set_ylabel('Predicted Pit Prob')
axes[1].legend(fontsize=8)
axes[1].set_title('Model Probability of Pitting Next Lap', color=F1_SILVER)

# Panel 3 — Tyre life coloured by compound
compound_colours = {'SOFT': F1_RED, 'MEDIUM': AMBER, 'HARD': '#cccccc', 'INTERMEDIATE': '#00cc44', 'WET': '#4488ff'}
for _, row in race_df.iterrows():
    c = compound_colours.get(row['Compound'], 'white')
    axes[2].bar(row['LapNumber'], row['TyreLife'], color=c, width=0.9, alpha=0.85)
for lap in pit_laps:
    axes[2].axvline(lap, color='white', lw=1.5, alpha=0.6)
axes[2].set_xlabel('Lap Number'); axes[2].set_ylabel('Tyre Life (laps)')
axes[2].set_title('Tyre Life per Lap  |  Colour = Compound', color=F1_SILVER)

# Compound legend
from matplotlib.patches import Patch
used_compounds = set(race_df['Compound'])
legend_elements = [Patch(facecolor=v, label=k) for k, v in compound_colours.items() if k in used_compounds]
axes[2].legend(handles=legend_elements, fontsize=8, loc='upper left')

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig3_lap_timeline.png', dpi=150, bbox_inches='tight', facecolor=fig3.get_facecolor())
plt.show()
print("Saved fig3_lap_timeline.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Pit Stop Probability Distribution by Tyre Age & Race Progress
# ══════════════════════════════════════════════════════════════════════════════
xgb_proba = results['XGBoost']['y_proba']
plot_df   = pd.DataFrame({'prob': xgb_proba, 'actual': y_test}).reset_index(drop=True)
plot_df['tyre_life']     = test_meta['TyreLife'].values  # raw laps, not z-scored
plot_df['race_progress'] = test_meta['LapNumber'].values / test_meta.groupby(['Year', 'RaceName'])['LapNumber'].transform('max').values

fig4, axes = plt.subplots(1, 2, figsize=(16, 6))
fig4.patch.set_facecolor('#0f0f0f')
fig4.suptitle('Pit Stop Probability Distribution — What the Model Learned',
              fontsize=14, fontweight='bold', color=F1_RED)

# Left — by tyre life bucket
plot_df['tyre_bucket'] = pd.cut(plot_df['tyre_life'], bins=[0,5,10,15,20,25,np.inf],
                                 labels=['1-5','6-10','11-15','16-20','21-25','26+'])
means = plot_df.groupby('tyre_bucket', observed=True)['prob'].mean()
axes[0].bar(means.index.astype(str), means.values, color=F1_RED, edgecolor='white', linewidth=0.5)
axes[0].set_xlabel('Tyre Age (laps)'); axes[0].set_ylabel('Avg Predicted Pit Probability')
axes[0].set_title('Pit Probability by Tyre Age', fontweight='bold', color=F1_SILVER)
axes[0].set_ylim(0, means.max() * 1.15)  # headroom so value labels stay below the title
for i, v in enumerate(means.values):
    axes[0].text(i, v + means.max() * 0.02, f'{v:.3f}', ha='center', color='white', fontsize=9)

# Right — by race progress bucket (fixed 10% bins so labels are round numbers)
prog_edges = np.linspace(0, 1, 11)
prog_labels = [f'{int(a*100)}-{int(b*100)}%' for a, b in zip(prog_edges[:-1], prog_edges[1:])]
plot_df['prog_bucket'] = pd.cut(plot_df['race_progress'], bins=prog_edges,
                                labels=prog_labels, include_lowest=True)
prog_means = plot_df.groupby('prog_bucket', observed=True)['prob'].mean()
labels = prog_means.index.astype(str)
axes[1].bar(labels, prog_means.values, color=TEAL, edgecolor='white', linewidth=0.5)
axes[1].set_xlabel('Race Progress'); axes[1].set_ylabel('Avg Predicted Pit Probability')
axes[1].set_title('Pit Probability by Race Progress', fontweight='bold', color=F1_SILVER)
axes[1].tick_params(axis='x', rotation=45)
axes[1].set_ylim(0, prog_means.max() * 1.15)
for i, v in enumerate(prog_means.values):
    axes[1].text(i, v + prog_means.max() * 0.02, f'{v:.3f}', ha='center', color='white', fontsize=9)

for ax in axes:
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig4_probability_distributions.png', dpi=150, bbox_inches='tight', facecolor=fig4.get_facecolor())
plt.show()
print("Saved fig4_probability_distributions.png")

print("\n✅ All 4 figures saved.")