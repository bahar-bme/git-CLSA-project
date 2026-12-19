import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import seaborn as sns
import numpy as np

file_path = r"D:\CLSA\CLSA\results\ECG_AF.xlsx"
df = pd.read_excel(file_path)
"""
df['FI_GROUP'] = (df['FI_COMBINED_CR'] >= 0.25).astype(int)
table = pd.crosstab(df['FI_GROUP'],df['Prolonged_p'])
print(table)
"""

def plot_logistic_with_stats(df, continuous_col, cond_x='X', cond_y='Y', xlabel=None, x_bins=10):
    """
    Fits separate logistic regressions for cond_x and cond_y to compute p-values 
    and Odds Ratios, then plots both curves with binned data points.
    """
    label = xlabel if xlabel else continuous_col
    fig, ax = plt.subplots(figsize=(9, 5))

    print(f"=== Statistical Results for {label} ===")

    for cond, color in [(cond_x, 'tab:blue'), (cond_y, 'tab:orange')]:
        sub_df = df[[continuous_col, cond]].dropna()
        
        # 1. Fit statsmodels logistic regression to get p-value and Odds Ratio
        model = smf.logit(f"{cond} ~ {continuous_col}", data=sub_df).fit(disp=0)
        p_val = model.pvalues[continuous_col]
        odds_ratio = np.exp(model.params[continuous_col])
        
        print(f"Condition {cond} (n={len(sub_df):,}): p-value = {p_val:.4e} | Odds Ratio = {odds_ratio:.3f}")

        # 2. Plot curve + binned dots, putting the p-value right in the legend
        sns.regplot(
            x=continuous_col, y=cond, data=sub_df,
            logistic=True, x_bins=x_bins, ax=ax, color=color,
            label=f"{cond} (p={p_val:.2e}, OR={odds_ratio:.2f})"
        )

    print()
    ax.set_xlabel(label)
    ax.set_ylabel('Probability / Observed Proportion')
    ax.set_title(f'Logistic Regression: {cond_x} vs. {cond_y} by {label}')
    ax.legend()
    plt.tight_layout()
    plt.show()

# Call for a single column with a custom axis title
# plot_logistic_with_stats(df, continuous_col='FI_COMBINED_CR', cond_x='Prolonged_p', cond_y='AF', xlabel='FI Combined')

"""
# Or loop through multiple continuous columns automatically
for col in ['FI_blood','FI_Examination','FI_Examination_CR','FI_SelfReport','FI_SelfReport_CR','FI_COMBINED','FI_COMBINED_CR']:
    plot_logistic_curves(df, continuous_col=col, cond_x='Prolonged_p', cond_y='AF',, xlabel=col)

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
    plot_logistic_with_stats(df, continuous_col=col, cond_x='Prolonged_p', cond_y='AF', xlabel=label)