"""Regenerate README charts from the tracked CSVs in data/notebooks/."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTE, ACC, GRID = "#1f2933", "#7b8794", "#2b6cb0", "#e4e7eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False})
NB = "data/notebooks/"
log = pd.read_csv(NB + "model_results_log_rolling.csv").drop_duplicates()
m = pd.read_csv(NB + "metrics_summary.csv")

# 1. Model comparison on the final 10-feature set (June 2026 test month)
f = log[log.feature_set.str.startswith("10-feature")].copy()
names = {"Linear Regression (train-only outlier cutoff)": "Linear Regression",
         "Decision Tree (default)": "Decision Tree",
         "Decision Tree (max_depth=10)": "Decision Tree (depth 10)",
         "Random Forest (n_estimators=100)": "Random Forest",
         "XGBoost (n_estimators=300, max_depth=6, lr=0.1)": "XGBoost 300 / depth 6 / lr 0.1",
         "XGBoost (n_estimators=600, max_depth=6, lr=0.05)": "XGBoost 600 / depth 6 / lr 0.05",
         "XGBoost (n_estimators=400, max_depth=8, lr=0.05)": "XGBoost 400 / depth 8 / lr 0.05"}
f["label"] = f.model_name.map(names); f = f.drop_duplicates("label")
fig, ax = plt.subplots(figsize=(9, 4.2)); y = range(len(f))
cols = [ACC if "depth 8" in l else "#b8c4d0" for l in f.label]
ax.barh(list(y), f.mdape, color=cols, height=.62); ax.set_yticks(list(y)); ax.set_yticklabels(f.label, color=INK)
ax.invert_yaxis(); ax.set_xlabel("Median absolute percentage error, % (lower is better)")
for i, v in enumerate(f.mdape): ax.text(v + .15, i, f"{v:.2f}%", va="center", color=INK, fontsize=9)
ax.set_title("Model comparison, 10-feature set, June 2026 test month", loc="left", color=INK, fontsize=12, fontweight="bold")
ax.set_xlim(0, f.mdape.max() * 1.15); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig("docs/img/chart-model-comparison.png", dpi=200); plt.close()

# 2. Error by price band
p = m[m.breakdown_type == "price_band"].copy(); p["short"] = ["Q1\n$185K-575K", "Q2\n$575K-800K", "Q3\n$801K-1.1M", "Q4\n$1.1M-1.65M", "Q5\n$1.65M-9M"]
fig, ax = plt.subplots(figsize=(9, 4.2)); cols = [ACC if v == p.mdape.min() else "#b8c4d0" for v in p.mdape]
ax.bar(p.short, p.mdape, color=cols, width=.62)
for i, v in enumerate(p.mdape): ax.text(i, v + .2, f"{v:.2f}%", ha="center", color=INK, fontsize=9)
ax.set_ylabel("MdAPE, %"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Error by price band: weakest on luxury homes", loc="left", color=INK, fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig("docs/img/chart-price-bands.png", dpi=200); plt.close()

# 3. Error by school district (districts with at least 20 test homes)
d = m[m.breakdown_type == "school_district"].sort_values("mdape")
sel = pd.concat([d.head(8), d.tail(8)]); fig, ax = plt.subplots(figsize=(9, 5.4))
cols = [ACC] * 8 + ["#c05621"] * 8
ax.barh(sel.segment, sel.mdape, color=cols, height=.65); ax.invert_yaxis()
for i, (v, n) in enumerate(zip(sel.mdape, sel.n_homes)): ax.text(v + .15, i, f"{v:.1f}%  (n={int(n)})", va="center", color=INK, fontsize=8.5)
ax.set_xlabel("MdAPE, %"); ax.set_xlim(0, sel.mdape.max() * 1.25); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Eight best and eight worst school districts (161 with 20+ test homes)", loc="left", color=INK, fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig("docs/img/chart-districts.png", dpi=200); plt.close()
