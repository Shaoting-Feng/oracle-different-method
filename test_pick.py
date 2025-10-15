import numpy as np
import pandas as pd
from scipy import stats

out_df = pd.read_csv("evaluated_results.csv")
df = out_df.copy()

# 1) 一致性（谁在 ref 更好 vs 谁在 truth 更好）
def winner(a, b):
    if pd.isna(a) and pd.isna(b): return np.nan
    if pd.isna(a): return "duo"
    if pd.isna(b): return "kivi"
    if a > b: return "kivi"
    elif b > a: return "duo"
    else: return "tie"

df["winner_ref"] = [
    winner(a, b) for a, b in zip(df["kivi answer score"], df["duo answer score"])
]
df["winner_truth"] = [
    winner(a, b) for a, b in zip(df["kivi score (truth)"], df["duo score (truth)"])
]

def agreement_rate(frame):
    m = frame.dropna(subset=["winner_ref", "winner_truth"])
    agree = (m["winner_ref"] == m["winner_truth"]) & (m["winner_ref"] != "tie")
    return agree.mean()

print("\n== Agreement rate (overall) ==")
print(f"{agreement_rate(df):.3f}")
print("\n== Agreement rate by dataset ==")
for ds, g in df.groupby("dataset"):
    print(f"{ds}: {agreement_rate(g):.3f}")

# 2) 相关性（差值的相关）
delta_ref   = df["kivi answer score"] - df["duo answer score"]
delta_truth = df["kivi score (truth)"] - df["duo score (truth)"]
mask = ~(delta_ref.isna() | delta_truth.isna())

spearman = stats.spearmanr(delta_ref[mask], delta_truth[mask])
kendall  = stats.kendalltau(delta_ref[mask], delta_truth[mask])
print("\n== Correlations (overall) ==")
print(f"Spearman: rho={spearman.correlation:.3f} (p={spearman.pvalue:.2g})")
print(f"Kendall : tau={kendall.correlation:.3f} (p={kendall.pvalue:.2g})")

# 3) 策略收益：恒选 vs 路由 vs oracle
df["choose_router_truth"] = np.where(
    (df["kivi answer score"] >= df["duo answer score"]),
    df["kivi score (truth)"],
    df["duo score (truth)"]
)
df["choose_kivi_truth"] = df["kivi score (truth)"]
df["choose_duo_truth"]  = df["duo score (truth)"]
df["oracle_truth"] = np.nanmax(
    df[["kivi score (truth)", "duo score (truth)"]].values, axis=1
)

def avg_truth(frame, col):
    return frame[col].mean()

print("\n== Mean truth score (overall) ==")
for col in ["choose_kivi_truth","choose_duo_truth","choose_router_truth","oracle_truth"]:
    print(f"{col}: {avg_truth(df, col):.4f}")

print("\n== Mean truth score by dataset ==")
for ds, g in df.groupby("dataset"):
    vals = {col: avg_truth(g, col) for col in
            ["choose_kivi_truth","choose_duo_truth","choose_router_truth","oracle_truth"]}
    print(ds, {k: round(v,4) for k,v in vals.items()})

# 4) 显著性（路由 vs 最好恒选）
best_baseline = np.maximum(df["choose_kivi_truth"], df["choose_duo_truth"])
paired_diff = df["choose_router_truth"] - best_baseline
paired_diff = paired_diff.dropna()

tstat, tp = stats.ttest_1samp(paired_diff, popmean=0.0)
wstat, wp = stats.wilcoxon(paired_diff) if len(paired_diff) > 0 else (np.nan, np.nan)
print("\n== Significance vs best constant (overall) ==")
print(f"Paired t-test: t={tstat:.3f}, p={tp:.3g}")
print(f"Wilcoxon    : W={wstat:.3f}, p={wp:.3g}")

# 简单 bootstrap CI
rng = np.random.default_rng(42)
B = 2000
boot = []
arr = paired_diff.values
n = len(arr)
for _ in range(B):
    idx = rng.integers(0, n, n)
    boot.append(arr[idx].mean())
ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
print(f"Bootstrap 95% CI of mean gain: [{ci_low:.4f}, {ci_high:.4f}]")
