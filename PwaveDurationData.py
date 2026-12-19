from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
"""
FIs_path = r'D:\CLSA\CLSA\results\ECG_AF.xlsx'
df = pd.read_excel(FIs_path, sheet_name='Sheet1')

file_path = 'D:/CLSA/CLSA/data/2310011_UCalgary_RRose_BL/2310011_UCalgary_RRose_BL/2310011_UCalgary_RRose_Baseline_CoPv7.csv'

required_columns =['entity_id','ECG_P_DURATION_COM']

df_pwaveD = pd.read_csv(file_path, usecols=required_columns)

df = df.merge(df_pwaveD, on='entity_id', how='left')
#df[['Prolonged_p']] = df[['ECG_P_DURATION_COM']]>=120
#df[['Prolonged_p']] = pd.to_numeric(df['Prolonged_p'], errors='coerce').astype(int)

df["Prolonged_p"] = (
    df["ECG_P_DURATION_COM"] >= 120
).where(df["ECG_P_DURATION_COM"].notna()).astype("Int64")

# Define the folder and file name
AF = Path(r"D:\CLSA\CLSA\results\ECG_AF.xlsx")

# Save the DataFrame
df.to_excel(AF, index=False)
"""

AF = Path(r"D:\CLSA\CLSA\results\ECG_AF.xlsx")
df = pd.read_excel(AF, sheet_name='Sheet1')

"""
#Plot a parameter vs Age
def GroupedPlot(df, x_col, target_col):
        emp_numeric = pd.to_numeric(df[target_col], errors="coerce")

        # 1. Clean data by isolating target columns and dropping NaNs
        cleaned_df = df[['SEX_ASK_COM',target_col, x_col]].dropna()

        # 2. STRIP ALL METADATA: Convert to completely raw, clean NumPy arrays
        continuous_array = pd.to_numeric(
            cleaned_df[target_col], errors="coerce"
        ).to_numpy()
        df = cleaned_df

        # Create your plot axis
        #fig, ax = plt.subplots(figsize=(6, 5))
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        # Define your 2 groups and 2 colors
        categories = df["SEX_ASK_COM"].unique()
        colors = ["#1f77b4", "#d62728"]
        # Loop through each group and overlay them on the same axis ('ax=ax')
        for category, color in zip(categories, colors):
            subset = df[df["SEX_ASK_COM"] == category]
            #plt.figure()
            sns.regplot(
                data=subset,
                x=x_col,
                y=target_col,
                x_bins=np.arange(45, 90, 1), fit_reg=False,
                ax=axes[0],  # Tells regplot to draw on the same chart
                color=color,
                label=category,
                #scatter=False,  # Hides scatter points as you wanted before
                #ci=None,
            )
            # Add the legend manually since regplot won't make a grouped one automatically
            sns.despine(trim=True)

            axes[1].hist(
                subset[target_col],
                bins=30,
                density=True,
                alpha=0.4,
                color=color,
                label=category,
            )
            kde_0 = stats.gaussian_kde(subset[target_col])
            x_axis_1 = np.linspace(subset[target_col].min(), subset[target_col].max(), 200)
            axes[1].plot(x_axis_1, kde_0(x_axis_1), color=color, linewidth=2)



GroupedPlot(df,'AGE_NMBR_COM','ECG_P_DURATION_COM'.upper())
GroupedPlot(df,'FI_COMBINED','ECG_P_DURATION_COM'.upper())

 # --- PLOT 1: Density / Histogram ---
        # Plot Group 0 (Healthy) Histogram & Curve
plt.show()
"""

#Calculate Distribution Metrics & Visualise FI 
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats


def evaluate_distribution_and_significance(df, continuous_col, binary_col):
        temp_numeric = pd.to_numeric(df[continuous_col], errors="coerce")

        failed_rows = df[df[continuous_col].notna() & temp_numeric.isna()]

        if len(failed_rows) > 0:
            print("!!! FOUND CONVERSION ERRORS IN BINARY COLUMN !!!")
            print(f"Total problematic rows found: {len(failed_rows)}")
            print("Here is a sample of how they look in your original data:")
            # Prints up to 10 examples showing the index and the exact raw value
            print(failed_rows[[continuous_col]].head(10))
            print("==================================================\n")
        else:
            print("✓ No formatting errors found in the binary column.\n")
        # 1. Clean data by isolating target columns and dropping NaNs
        cleaned_df = df[[continuous_col, binary_col]].dropna()

        # 2. STRIP ALL METADATA: Convert to completely raw, clean NumPy arrays
        continuous_array = pd.to_numeric(
            cleaned_df[continuous_col], errors="coerce"
        ).to_numpy()

        binary_array = (
            pd.to_numeric(cleaned_df[binary_col], errors="coerce")
            .astype(int)
            .to_numpy()
        )

        # 3. Separate arrays by group
        group_0 = continuous_array[binary_array == 0]
        group_1 = continuous_array[binary_array == 1]

        print("==================================================")
        print(f"  ANALYSIS FOR: {continuous_col.upper()} by {binary_col.upper()}")
        print("==================================================")
        print(f"Healthy (0) Group Sample Size:  {len(group_0)}")
        print(f"Prolonged P-wave (1) Group Sample Size: {len(group_1)}\n")
        

        # 4. Distribution Metrics
        print("--- Distribution Metrics ---")
        print(f"[Healthy (0)] Skewness: {pd.Series(group_0).skew():.3f}")
        print(f"[Healthy (0)] Kurtosis: {pd.Series(group_0).kurt():.3f}")
        print(f"[Prolonged P-wave (1)] Skewness: {pd.Series(group_1).skew():.3f}")
        print(f"[Prolonged P-wave (1)] Kurtosis: {pd.Series(group_1).kurt():.3f}\n")

        # 5. Statistical Hypothesis Testing
        print("--- Hypothesis Testing P-Values ---")
        _, t_pval = stats.ttest_ind(group_0, group_1, equal_var=False)
        print(f"Welch's T-Test p-value:       {t_pval:.4e}")

        _, u_pval = stats.mannwhitneyu(group_0, group_1, alternative="two-sided")
        print(f"Mann-Whitney U Test p-value:  {u_pval:.4e}\n")

        # Clean up column labels for titles
        clean_cont_label = continuous_col.replace("_", " ") 
        clean_bin_label  = binary_col.replace("_", " ") 

        # 6. Set up a grid with 2 plots side-by-side (1 row, 2 columns)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # --- PLOT 1: Density / Histogram ---
        # Plot Group 0 (Healthy) Histogram & Curve
        axes[0].hist(
            group_0,
            bins=30,
            density=True,
            alpha=0.4,
            color="skyblue",
            label="Healthy (0)",
        )
        kde_0 = stats.gaussian_kde(group_0)
        x_axis_0 = np.linspace(group_0.min(), group_0.max(), 200)
        axes[0].plot(x_axis_0, kde_0(x_axis_0), color="deepskyblue", linewidth=2)

        # Plot Group 1 (Prolonged P-wave) Histogram & Curve
        axes[0].hist(
            group_1,
            bins=30,
            density=True,
            alpha=0.4,
            color="salmon",
            label="Prolonged P-wave (1)",
        )
        kde_1 = stats.gaussian_kde(group_1)
        x_axis_1 = np.linspace(group_1.min(), group_1.max(), 200)
        axes[0].plot(x_axis_1, kde_1(x_axis_1), color="crimson", linewidth=2)

        axes[0].set_title(
            f"Distribution Check: {clean_cont_label} by P-wave",
            fontsize=12,
        )
        axes[0].set_xlabel(clean_cont_label, fontsize=11)
        axes[0].set_ylabel("Density", fontsize=11)
        axes[0].legend(loc="upper right")
        axes[0].grid(axis="y", linestyle="--", alpha=0.3)

        # --- PLOT 2: Box Plot (Built cleanly using Matplotlib) ---
        # pass both groups as a list to create side-by-side boxes
        box = axes[1].boxplot(
            [group_0, group_1],
            patch_artist=True,  # Allows us to fill the boxes with color
            showmeans=True,  # Adds a point representing the raw average (mean)
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 6,
            },
            labels=["Healthy (0)", "Prolonged P-wave (1)"],
        )

        # Add custom matching color styles to the boxes
        colors = ["skyblue", "salmon"]
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        axes[1].set_title(
            f"{clean_cont_label} Spread by P-wave Status", fontsize=12
        )
        axes[1].set_xlabel(clean_bin_label, fontsize=11)
        axes[1].set_ylabel(clean_cont_label, fontsize=11)
        axes[1].grid(axis="y", linestyle="--", alpha=0.3)

        # Automatically fit and clean up layout spacing
        plt.tight_layout()
        plt.show()


evaluate_distribution_and_significance(df, continuous_col='FI_blood', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_Examination', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_Examination_CR', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_SelfReport', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_SelfReport_CR', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_COMBINED', binary_col='Prolonged_p')
evaluate_distribution_and_significance(df, continuous_col='FI_COMBINED_CR', binary_col='Prolonged_p')
