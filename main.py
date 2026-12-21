import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data = np.random.normal(loc=0, scale=1, size=100)
# average values will be around 0 because we have loc=0
# scale = Sd
# size = how many numbers

print("Average: ", np.mean(data))  # 0.07418889393903112
print("Standard deviation: ", np.std(data))  #  1.0565599122365108

# Confidence interval for the mean:
ci = stats.norm.interval(0.95, loc=np.mean(data), scale=np.std(data))
# loc = M
print(
    "95% CI:", ci
)  # (np.float64(-1.9966304815533302), np.float64(2.1450082694313926))

# Student's t‑test (two samples):
t_stat, p_value = stats.ttest_ind(data[::2], data[1::2])
print(
    "t-test:", t_stat, "p-value:", p_value
)  # t-test: 0.3428188037499414 p-value: 0.7324690235803358

# data[::2] - take every even
# data[1::2] - take evey odd
# [start:end:step] - this notation in python so we have 2 groups with 500 values each

# Student's t‑test (with APLHA):
rng = np.random.default_rng(42)

A = rng.normal(loc=5.0, scale=2.0, size=500)
B = rng.normal(loc=5.5, scale=2.0, size=500)

t_stat, p_value = stats.ttest_ind(A, B)

ALPHA = 0.005

print("t-test:", round(t_stat, 3))  # t-test: 0.343
print("p-value:", round(p_value, 3))  # p-value: 0.732

if p_value < ALPHA:
    print(f"p < {ALPHA}: REJECT H0")
else:
    print(f"p >= {ALPHA}: DONT REJECT H0")

# Normality test (Shapiro–Wilk test) before t-test
stat, p = stats.shapiro(data)
print(
    "Shapiro–Wilk test:", stat, "p-value:", p
)  # Shapiro–Wilk test: 0.9922916115235385 p-value: 0.8419295660181914

# Pearson correlation
corr, _ = stats.pearsonr(data[::2], data[1::2])
print("Pearson correlation:", corr)  # -0.04638095699198039
# r = 0: knowing the value of X gives you no linear help in predicting Y
# r = +1 → as one variable goes up, the other goes up in a perfectly straight line.
# r = −1 → as one goes up, the other goes down in a perfect straight line.

# Mann–Whitney U‑test

group_A = rng.exponential(scale=1.0, size=50)  # base
group_B = rng.exponential(scale=1.3, size=50)  # after changing

stat, p_value = stats.mannwhitneyu(group_A, group_B, alternative="two-sided")
print(f"U-stat: {stat:.2f}, p-value: {p_value:.4f}")  # U-stat: 1161.00, p-value: 0.5418

# F-strings

groups = [[10, 12, 11, 13, 14], [15, 16, 17, 18, 19], [20, 21, 22, 23, 24]]

# SSB

m = len(groups)  # FORMULA m - groups
n = np.array([len(g) for g in groups])  # how many values in each group
means = np.array([np.mean(g) for g in groups])  # FORMULA means from each of 3 groups
grand_mean = np.mean(np.concatenate(groups))  # FORMULA total mean from all groups

ssb = np.sum(n * (means - grand_mean) ** 2)
df_b = m - 1
msb = ssb / df_b

# SSW

ssw = np.sum([(len(g) - 1) * np.var(g, ddof=1) for g in groups])
df_w = np.sum(n) - m
msw = ssw / df_w

# Fisher distribution

f = msb / msw
