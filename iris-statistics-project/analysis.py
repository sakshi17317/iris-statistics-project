import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy import stats
import os

#create folder for plots
os.makedirs("plots", exist_ok = True)

#loading iris data
iris = load_iris(as_frame = True)
df = iris.frame
df["species"] = iris.target_names[iris.target]

# Task 1: Descriptive Statistics
print("\n1) Sepal Length Statistics by Species")
sepal_stats = df.groupby("species")["sepal length (cm)"].agg(
    mean = "mean",
    median = "median",
    std = "std"
)
print(sepal_stats)

# Task 2: Central Tendency and Dispersion
print("\n2) Petal Length Statistics by species")
petal_stats = df.groupby("species")["petal length (cm)"].agg(
    mean = "mean",
    median = "median",
    variance = "var",
    std = "std"
)
petal_stats["mode"] = df.groupby("species")["petal length (cm)"].apply(
    lambda x: stats.mode(x, keepdims = True).mode[0]
)
print(petal_stats)

#Task 3: Visualization


#Histogram of petal width
plt.hist(df["petal width (cm)"], bins = 15)
plt.xlabel("Petal Width (cm)")
plt.ylabel("Frequency")
plt.title("Histogram of Petal Width")
plt.savefig("plots/petal_width_histogram.png")
plt.show()

#Boxplot of sepal length by species
df.boxplot(column = "sepal length (cm)", by = "species")
plt.title("Sepal Length by Species")
plt.suptitle("")
plt.xlabel("Species")
plt.ylabel("Sepal Length (cm)")
plt.savefig("plots/sepal_length_boxplot.png")
plt.show()

#Task 4: Distribution and Skewness
print("\n4) Skewness of Petal Length")
skewness = df.groupby("species")["petal length (cm)"].apply(stats.skew)
print(skewness)

#Task 5: Sampling and CLT
np.random.seed(0)

sample_means = []
for _ in range(100):
  sample = np.random.choice(df["sepal length (cm)"], size = 20, replace = True)
  sample_means.append(sample.mean())

plt.hist(sample_means, bins = 15)
plt.xlabel("Sample Mean of Sepal Length")
plt.ylabel("Frequency")
plt.title("Sampling Distribution of the Mean (n = 20)")
plt.savefig("plots/sample_means_histogram.png")
plt.show()

#Task 6: Correlation
r, p_value = stats.pearsonr(
    df["sepal length (cm)"],
    df["petal length (cm)"]
)
print("\n6) Correlation")
print("Pearson r:", r)
print("p-value:", p_value)

plt.scatter(df["sepal length (cm)"], df["petal length (cm)"])
m, b = np.polyfit(df["sepal length (cm)"], df["petal length (cm)"], 1)
plt.plot(df["sepal length (cm)"], m * df["sepal length (cm)"] + b)
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.title("Sepal Length vs Petal Length")
plt.savefig("plots/sepal_vs_petal_scatter.png")
plt.show()

#Task 7: T-Test (2 groups)

setosa = df[df["species"] == "setosa"]["petal length (cm)"]
versicolor = df[df["species"] == "versicolor"]["petal length (cm)"]

t_stat, t_p = stats.ttest_ind(setosa, versicolor, equal_var = False)

#Task 8: ANOVA (3 groups)
anova_f, anova_p = stats.f_oneway(
    df[df["species"] == "setosa"]["petal width (cm)"],
    df[df["species"] == "versicolor"]["petal width (cm)"],
    df[df["species"] == "virginica"]["petal width (cm)"]
)

print("\n8) ANOVA: Petal Width Across Species")
print("F-statistic:", anova_f)
print("p-value:", anova_p)