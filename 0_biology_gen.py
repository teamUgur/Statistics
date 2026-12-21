import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

specs = {
    "N": [15, 15, 15, 15],
    "M(X)": [99.7, 98.8, 94.4, 92.3],
    "SD": [4.1, 5.8, 5.1, 3.8],
}

df = pd.DataFrame(specs, index=["A", "B", "C", "D"])
df.index.name = "Терапия"
