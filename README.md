# Elevate-lab-Task-02-Data-Visualization-and-Storytelling
#The objective of this task was to visualize data using charts so that business insights could be easily understood.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("C:/Users/hp/Downloads/train.csv.zip")


df.columns = df.columns.str.lower().str.replace(" ", "_")

print("\nDataset Loaded Successfully ")
print(df.head())


for col in df.select_dtypes(include=["float64","int64"]).columns:
    df[col] = df[col].fillna(df[col].mean())

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].fillna("Unknown")


obj_cols = df.select_dtypes(include="object").columns

if len(obj_cols) > 0:
    plt.figure()
    sns.countplot(data=df, x=obj_cols[0])
    plt.title(f"{obj_cols[0]} Distribution")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


num_df = df.select_dtypes(include=["int64","float64"])

if num_df.shape[1] > 1:
    plt.figure()
    sns.heatmap(num_df.corr(), annot=True)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()


num_cols = num_df.columns

for col in num_cols[:2]:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"{col} Distribution")
    plt.tight_layout()
    plt.show()

if len(num_cols) >= 2:
    plt.figure()
    sns.scatterplot(x=df[num_cols[0]], y=df[num_cols[1]])
    plt.title(f"{num_cols[0]} vs {num_cols[1]}")
    plt.tight_layout()
    plt.show()     
