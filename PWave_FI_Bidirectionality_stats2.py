import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

file_path = r"D:\CLSA\CLSA\results\ECG_AF.xlsx"
df = pd.read_excel(file_path)



import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
import seaborn as sns
import matplotlib.pyplot as plt

def analyze_binary_vs_continuous(df, binary_col, continuous_cols, group_label=None):
    """
    Computes Spearman's correlation and Mann-Whitney U tests between a 0/1 binary column
    and a list of continuous columns, plotting a boxplot + mean trend line (Y-axis 0 to 1).
    """
    g_label = group_label if group_label else binary_col
    results = []

    for col in continuous_cols:
        # 1. Clean missing values strictly for the two active columns
        sub_df = df[[binary_col, col]].dropna()
        
        # Separate into Group 0 and Group 1
        g0 = sub_df[sub_df[binary_col] == 0][col]
        g1 = sub_df[sub_df[binary_col] == 1][col]

        # 2. Statistical Tests
        rho, p_spearman = spearmanr(sub_df[binary_col], sub_df[col])
        _, p_mwu = mannwhitneyu(g0, g1)

        results.append({
            'Column': col,
            'n_total': len(sub_df),
            'n_0': len(g0),
            'n_1': len(g1),
            'Mean_0': g0.mean(),
            'Mean_1': g1.mean(),
            'Spearman_rho': rho,
            'Spearman_p': p_spearman,
            'MannWhitney_p': p_mwu
        })

        # 3. Visualization: Box Plot + Mean Trend Line
        fig, ax = plt.subplots(figsize=(7, 5))
        
        sns.boxplot(
            x=binary_col, y=col, data=sub_df, ax=ax,
            palette='Blues', width=0.4, fliersize=2
        )
        
        # Connect Group 0 mean to Group 1 mean
        means = [g0.mean(), g1.mean()]
        ax.plot(
            [0, 1], means,
            color='crimson', marker='o', linestyle='--', linewidth=2, label='Group Mean'
        )

        # Lock Y-axis between 0 and 1
        ax.set_ylim(0, 1)

        ax.set_xlabel(g_label)
        ax.set_ylabel(col)
        ax.set_title(f"{col} by {g_label}\n(Spearman ρ = {rho:.3f}, p = {p_spearman:.2e} | Mann-Whitney p = {p_mwu:.2e})")
        ax.legend()
        plt.tight_layout()
        plt.show()

    return pd.DataFrame(results)

cols_to_check = ['FI_blood',
    'FI_Examination',
    'FI_Examination_CR',
    'FI_SelfReport',
    'FI_SelfReport_CR',
    'FI_COMBINED',
    'FI_COMBINED_CR']

summary_table = analyze_binary_vs_continuous(
    df, 
    binary_col='Prolonged_p', 
    continuous_cols=cols_to_check, 
    group_label='P-wave duration (Normal vs Prolonged)'
)

print(summary_table)