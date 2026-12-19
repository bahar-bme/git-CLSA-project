
import pandas as pd
from pathlib import Path

file_path = r"D:\CLSA\CLSA\results\ECG_AF.xlsx"
df = pd.read_excel(file_path)

sex_counts = df['SEX_ASK_COM'].value_counts()
print(sex_counts)

cleaned_df = df[['SEX_ASK_COM', 'Prolonged_p']].dropna()

Sex = cleaned_df['SEX_ASK_COM']
Prolonged_p = pd.to_numeric(cleaned_df['Prolonged_p'], errors='coerce').astype(int)

# 2. Generate a 2D contingency table
summary_table = pd.crosstab(
    index=Sex, 
    columns=Prolonged_p, 
    rownames=['Sex'], 
    colnames=['Prolonged_p Status']
)

# Rename columns and rows for clean presentation
summary_table.columns = ['Healthy (0)', 'Prolonged_p (1)']
summary_table.index = ['Females (F)', 'Males (M)']

print(summary_table)

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Clean up labels for better readability
df_plot = cleaned_df.copy()
df_plot["health_label"] = df_plot["Prolonged_p"].map({0: "Healthy", 1: "Prolonged_p" })
#df_plot["Sex"] = df_plot["SEX_ASK_COM"].map({'F': "Female", 'M': "Male"})

# 2. Create a crosstab table of counts
#count_data = pd.crosstab(df_plot["health_label"],df_plot["SEX_ASK_COM"])
percent_data = (
    pd.crosstab(df_plot["health_label"], df_plot["SEX_ASK_COM"], normalize="index")
    * 100
)
# 3. Plot 100% stacked bars
ax = percent_data.plot(kind="bar", stacked=True, color=["#c44e52", "#4c72b0"])

# 4. Add percentage labels inside the bars
for p in ax.patches:
    width, height = p.get_width(), p.get_height()
    x, y = p.get_xy()
    if height > 0:  # Only label visible blocks
        ax.annotate(
            f"{height:.1f}%",
            (x + width / 2, y + height / 2),
            ha="center",
            va="center",
            color="white",
            weight="bold",
        )

# 5. Customize chart details
plt.title("Percentage of Sex Distribution Within Each Health Status")
plt.xlabel("Health")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=0)
plt.legend(title="Sex", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()