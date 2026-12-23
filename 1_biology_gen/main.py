# 1) imported needed libries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import tukey_hsd

# 2) made a starting table

specs = {
    "N": [15, 15, 15, 15],
    "M(X)": [99.7, 98.8, 94.4, 92.3],
    "SD": [4.1, 5.8, 5.1, 3.8],
}

df = pd.DataFrame(specs, index=["A", "B", "C", "D"])
df.index.name = "Therapy"

# 3) Hypotesis

# H0 = M1 = M2 = M3 = M4
# H1 = at least 1 of them is not equal

ALPHA = 0.05

# 4) Adjusting the generated data to fit our existing data.

rng = np.random.default_rng(42)
groups = {}
for name, row in df.iterrows():
    n, mean, sd = int(row["N"]), row["M(X)"], row["SD"]
    x = rng.normal(0, 1, n)
    x = (
        (x - x.mean()) / x.std(ddof=1) * sd + mean
    )  # sd - target standard deviation (the spread you want to achieve); mean - target mean (center of the new distribution)
    groups[name] = x


# notics: ddof=1 here is degrees of freedom, n-1

# 5) Counting:

all_vals = np.concatenate(list(groups.values()))
grand_mean = all_vals.mean()  # 96.3
total_count = sum(len(arr) for arr in groups.values())  # 60
m = len(df)  # number of groups = 4

means = np.array([np.mean(g) for g in list(groups.values())])
ssb = round(np.sum(n * (means - grand_mean) ** 2), 3)  # 561.3
ssw = round(
    np.sum([(len(g) - 1) * np.var(g, ddof=1) for g in list(groups.values())]), 3
)  # 1272.6


df_w = total_count - m  # 56
df_b = m - 1  # 3

msb = ssb / (m - 1)  # 187.1
msw = ssw / (total_count - m)  # 22.72

f = msb / msw  # 8.23
f_crit = stats.f.ppf(1 - ALPHA, df_b, df_w)  # 2.770
p_value = stats.f.sf(f, df_b, df_w)  # 0.00013

# 0.00013 < 0.05 → Reject H₀

if f > f_crit:
    print("We reject H0: at least one group is different")
else:
    print(
        "H0 is not rejected: the differences are within the range of random variation."
    )

# Confidence intervals by group:

rows = []
for name, g in groups.items():
    x_bar = g.mean()
    s = g.std(ddof=1)  # standart diviation
    se = s / np.sqrt(n)  # standard error of the mean

    t_crit = stats.t.ppf(1 - ALPHA / 2, df=n - 1)  # t_0.975; df=14 → 2.145

    ci_low = x_bar - t_crit * se
    ci_high = x_bar + t_crit * se

    rows.append(
        {
            "Group": name,
            "Mean": round(x_bar, 1),
            "SE": round(se, 2),
            "95% CI low": round(ci_low, 1),
            "95% CI high": round(ci_high, 1),
            "95% CI": f"[{ci_low:.1f}; {ci_high:.1f}]",  # как на скриншоте: [97.4; 102.0]
        }
    )

ci_table = pd.DataFrame(rows).set_index("Group")

anova_table = pd.DataFrame(
    {
        "Df": [df_b, df_w],
        "Sum Sq": [ssb, ssw],
        "Mean Sq": [msb, msw],
        "F value": [f, np.nan],
        "Pr(>F)": [p_value, np.nan],
    },
    index=["Therapy", "Residuals"],
)

# Tukey HSD

res = tukey_hsd(*[groups[k] for k in df.index])
print(res)

# Binferonni

k = len(df.index) * (len(df.index) - 1) // 2  # 6
alpha_bonf = ALPHA / k  # 0.00833
