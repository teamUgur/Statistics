import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from scipy.stats import pearsonr

df = pd.read_csv(
    "/Users/ugur/Documents/BA/data_projects/0_statistics/2_states/states.csv"
)
r = round(df["poverty"].corr(df["hs_grad"]), 2)  # -0.75

df_corr = df.set_index("state")
X = df_corr[["hs_grad"]]
y = df_corr["poverty"]

model_sk = LinearRegression().fit(X, y)
round(model_sk.intercept_, 3)  # b0 = 64.781
round(model_sk.coef_[0], 3)  # b1 = -0.621
round(model_sk.score(X, y), 3)  # R^2 = 0.558

# All Data: df, R^2, F, T,

model_sm = sm.OLS(y, sm.add_constant(X)).fit()
print(model_sm.summary())

# Dep. Variable = poverty
# Prob = p‑value for F
# coef const = b0
# coef hs_grad = b1
# std err = noise

# The same as model_sm, but shorter with scipy:
t, p_value = pearsonr(df["hs_grad"], df["poverty"])
# t = -0.7468582531582508
# p_value = 3.108829810318332e-10

plt.scatter(x=df["hs_grad"], y=df["poverty"])
plt.plot(df["hs_grad"], model_sk.predict(df[["hs_grad"]]), color="red", linewidth=2)
