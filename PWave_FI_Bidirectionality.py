import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

file_path = r"D:\CLSA\CLSA\results\ECG_AF.xlsx"
df = pd.read_excel(file_path)


"""
# 1. Sample DataFrame with a numeric column and a boolean column
# df = DF[["entity_id","SEX_ASK_COM","AGE_NMBR_COM","FI_blood","AF"]]

# 2. Define your range boundaries and labels
bin_edges = [-0.1, 0.1, 0.2,1]
bin_labels = ['Group 1 (0-0.1]', 'Group 2 (0.1-0.2]', 'Group 3 (0.2-1]']

# 3. Create the range column
df['FI_RANGE'] = pd.cut(df['FI_blood'], bins=bin_edges, labels=bin_labels, include_lowest=False)

# 4. Group by the range and sum the boolean column to count the Trues
result = df[['FI_RANGE', 'AF']].groupby('FI_RANGE', observed=False).sum().reset_index()
result_count = df[['FI_RANGE', 'AF']].groupby('FI_RANGE', observed=False).count().reset_index()
result_together = df[['FI_RANGE', 'AF']].groupby('FI_RANGE', observed=False)['AF'].agg( True_Count='sum', Total_Count='count').reset_index()

# Optional: Rename the column to reflect that it is a count of Trues
result = result.rename(columns={'AF': 'AF_Count'})

print(result)
print(result_count)
print(result_together)

# 5. Plot the result
result.set_index('FI_RANGE').plot(
    kind='bar', 
    color='skyblue', 
    edgecolor='black',
    legend=False
)

# Customize the chart labels and layout
plt.title('Count of AF Presence by FI Blood Range', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('FI Blood Ranges', fontsize=12)
plt.ylabel('Number of people with AF', fontsize=12)
plt.xticks(rotation=45)  # Rotates the labels slightly so they don't overlap
plt.tight_layout()       # Adjusts spacing to make sure labels fit nicely

# Display the plot
plt.show()

plot_data = result_together.set_index('FI_RANGE')

# Plotting side-by-side bars
plot_data.plot(
    kind='bar', 
    color=['#1f77b4', '#aec7e8'],  # Dark blue for True, light blue for Total
    edgecolor='black',
    width=0.8
)

# Customizing the chart appearance
plt.title('Number of people with AF vs Total number of people per FI Blood Group', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Score Ranges', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45)
plt.legend(['AF present Only', 'Total people (AF + No AF)'], loc='upper left')
plt.tight_layout()

# Display the plot
plt.show()
"""

def plot_Prolonged_p_counts_by_FIrange(
    df, FI, bool_col, bin_edges, bin_labels, include_lowest=False):

    """Categorizes a numeric column into ranges, calculates True/Total counts

    for a boolean column, and plots the results.
    """
    # 1. Create a copy of the dataframe to avoid modifying your original data
    df_temp = df.copy()

    # 2. Categorize the chosen numeric column into ranges
    range_col_name = f"{FI}_Range"
    df_temp[range_col_name] = pd.cut(
        df_temp[FI],
        bins=bin_edges,
        labels=bin_labels,
        include_lowest=include_lowest,
    )

    result_TrueOnly = df_temp[[range_col_name,bool_col]].groupby(range_col_name, observed=False).sum().reset_index()
    # 5. Plot the result
    result_TrueOnly.set_index(range_col_name).plot(
        kind='bar', 
        color='skyblue', 
        edgecolor='black',
        legend=False
    )

    # Customize the chart labels and layout
    plt.title(f"'Prolonged P-wave' counts by {FI} Ranges", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel(f"{FI} Ranges", fontsize=12)
    plt.ylabel(f"Number of people with 'Prolonged P-wave'", fontsize=12)
    plt.xticks(rotation=45)  # Rotates the labels slightly so they don't overlap
    plt.tight_layout()       # Adjusts spacing to make sure labels fit nicely

    # Display the plot
    plt.show()

    # 3. Group by the new range column and calculate sum/count on the chosen boolean column
    result = (
        df_temp.groupby(range_col_name, observed=False)[bool_col]
        .agg(True_Count="sum", Total_Count="count")
        .reset_index()
    )

    # 4. Prepare data for plotting by setting the range column as the index
    plot_data = result.set_index(range_col_name)

    # 5. Generate the bar plot
    plot_data.plot(
        kind="bar",
        color=["#1f77b4", "#aec7e8"],  # Dark blue for True, light blue for Total
        edgecolor="black",
        width=0.8,
    )

    # 6. Customize chart labels dynamically using the column names
    plt.title(
        f"'Prolonged P-wave' counts by {FI} Ranges",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel(f"{FI} Ranges", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(
        [f"Number of people with 'Prolonged P-wave'", f"Total people ('Healthy' + 'Prolonged P-wave')"], loc="upper left"
    )  # Fixed list syntax
    plt.tight_layout()

    # 7. Display the plot and return the summary table
    plt.show()
    print(result)
    print(result_TrueOnly)
    return result


#Call the function
#edges = [-0.1, 0.1, 0.2, 0.3, 1]
#labels = ['Group 1 (0-0.1]', 'Group 2 (0.1-0.2]', 'Group 3 (0.2-0.3]', 'Group 4 (0.3-1]']

edges = [-0.1, 0.05, 0.1, 1]
labels = ['Group 1 (0-0.1]', 'Group 2 (0.1-0.2]', 'Group 3 (0.2-1]']

# --- Run for score1 and Is_Active ---
FI_summary_Blood = plot_Prolonged_p_counts_by_FIrange(
    df, FI="FI_COMBINED_CR", bool_col="Prolonged_p", bin_edges=edges, bin_labels=labels
)

"""
'FI_blood'
'FI_Examination'
'FI_Examination_CR'
'FI_SelfReport'
'FI_SelfReport_CR'
'FI_COMBINED'
'FI_COMBINED_CR'
"""