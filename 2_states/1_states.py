import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "/Users/ugur/Documents/BA/data_projects/0_statistics/2_states/states.csv"
)

plt.scatter(x=df["hs_grad"], y=df["poverty"])
