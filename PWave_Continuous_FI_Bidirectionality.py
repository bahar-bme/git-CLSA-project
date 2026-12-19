import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import seaborn as sns
import numpy as np

file_path = r"D:\CLSA\CLSA\results\ECG_AF_3.xlsx"
df = pd.read_excel(file_path)

"""

0: <110: normal
1: 110-119: mildly prolonged
2: 120-129: prolonged (interatrial conduction delay)
3: ≥130: markedly prolonged


"""
"""
a, b, c = 110, 120, 130

# Create the grouped column
df['P-wave_category'] = pd.cut(
    df['ECG_P_DURATION_COM'],
    bins=[-np.inf, a, b, c, np.inf],
    labels=[0, 1, 2, 3],
    right=False  # Makes intervals [left, right): <a, [a, b), [b, c), >=c
)
print(df)

# Define the folder and file name
AF = Path(r"D:\CLSA\CLSA\results\ECG_AF_3.xlsx")

# Save the DataFrame
df.to_excel(AF, index=False)
"""

import pandas as pd
from scipy.stats import spearmanr, kruskal
import seaborn as sns
import matplotlib.pyplot as plt

def analyze_discretized_correlations(df, group_col, continuous_cols, group_label=None):
    """
    Computes Spearman's rank correlation and Kruskal-Wallis tests between an ordered 
    discretized column and a list of continuous columns, plotting a boxplot + mean trend line.
    """
    g_label = group_label if group_label else group_col
    results = []

    for col in continuous_cols:
        sub_df = df[[group_col, col]].dropna()
        
        if not isinstance(sub_df[group_col].dtype, pd.CategoricalDtype):
            sub_df[group_col] = pd.Categorical(sub_df[group_col], ordered=True)
            
        group_codes = sub_df[group_col].cat.codes

        rho, p_spearman = spearmanr(group_codes, sub_df[col])
        groups = [g[col].values for _, g in sub_df.groupby(group_col, observed=False) if len(g) > 0]
        _, p_kruskal = kruskal(*groups)

        results.append({
            'Column': col,
            'n': len(sub_df),
            'Spearman_rho': rho,
            'Spearman_p': p_spearman,
            'Kruskal_p': p_kruskal
        })

        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Compatible with all seaborn versions (removed hue and legend=False)
        sns.boxplot(
            x=group_col, y=col, data=sub_df, ax=ax,
            palette='Blues', width=0.5, fliersize=2
        )
        
        means = sub_df.groupby(group_col, observed=False)[col].mean()
        ax.plot(
            range(len(means)), means.values,
            color='crimson', marker='o', linestyle='--', linewidth=2, label='Group Mean'
        )
        # Lock Y-axis strictly between 0 and 1 across all plots
        ax.set_ylim(0, 1)
        
        ax.set_xlabel(g_label)
        ax.set_ylabel(col)
        ax.set_title(f"{col} across {g_label}\n(Spearman ρ = {rho:.3f}, p = {p_spearman:.2e} | Kruskal p = {p_kruskal:.2e})")
        ax.legend()
        plt.tight_layout()
        plt.show()

    return pd.DataFrame(results)


# Pass a plain list of column names
cols_to_check = ['FI_blood',
    'FI_Examination',
    'FI_Examination_CR',
    'FI_SelfReport',
    'FI_SelfReport_CR',
    'FI_COMBINED',
    'FI_COMBINED_CR']

summary_table = analyze_discretized_correlations(
    df, 
    group_col='P-wave_category', 
    continuous_cols=cols_to_check, 
    group_label='P-wave duration category'
)

print(summary_table)
"""
continuous_vars = {
    'FI_blood': 'FI Blood',
    'FI_Examination': 'FI Examination',
    'FI_Examination_CR': 'FI Examination CR',
    'FI_SelfReport': 'FI Self Report',
    'FI_SelfReport_CR': 'FI Self Report CR',
    'FI_COMBINED': 'FI Combined',
    'FI_COMBINED_CR': 'FI Combined CR'
}

for col, label in continuous_vars.items():
    summary_table = analyze_discretized_correlations(
        df, 
        group_col='P-wave_category', 
        continuous_cols=col, 
        group_label='P-wave duration group'
    )
print(summary_table)

    #analyze_separate_curves(df, continuous_col=col, cond_x='Prolonged_p', cond_y='AF', xlabel=label)
"""