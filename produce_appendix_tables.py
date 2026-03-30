import pandas as pd
import os

csv_location = 'processed_results/cosine_similarities_end_of_training/end_of_training_relu_width_64_Everything.csv'
n_to_use = 2048
sigma_to_use = "0_1"
r_to_use = 5
lr_dict = {
    "adam": [1e-4],
    "sgdm": [1e-4],
    "gdm": [1e-3],
    "gd": [1e-3],
    "sgd": [1e-4]
}

output_name = f'verification_table_everything_sigma{sigma_to_use}_n{n_to_use}_r{r_to_use}'

# Save the output to 'tables
os.makedirs('tables', exist_ok=True)

# Read input data.
df = pd.read_csv(csv_location)

# Start from full dataframe, then apply filters.
df_filtered = df

# Filter for selected dataset size.
df_filtered = df_filtered[df_filtered['n'] == n_to_use]
df_filtered = df_filtered[df_filtered['r'] == r_to_use]

df_filtered['Linear Layers'] = df_filtered['L'] - 1

# Keep rows where 1/alpha matches number of linear layers.
df_filtered = df_filtered[df_filtered['Linear Layers'] == df_filtered['1/alpha']]

# Keep only configured optimizers and learning rates.
df_filtered = df_filtered[df_filtered['optimizer'].isin(lr_dict.keys())]
df_filtered = df_filtered[df_filtered.apply(lambda row: row['lr'] in lr_dict[row['optimizer']], axis=1)]

df_filtered = df_filtered.sort_values(by=['sigma', 'lambda', 'Linear Layers'])

# Keep only columns needed for the appendix table.
df_filtered = df_filtered[['sigma', 'Linear Layers', 'optimizer', 'lambda', 'cosine_similarity_with_JtJ',]]

# Pivot to one row per (sigma, Linear Layers, lambda) with optimizer columns.
df_pivoted = df_filtered.pivot_table(index=['sigma', 'Linear Layers', 'lambda'], columns='optimizer', values='cosine_similarity_with_JtJ').reset_index()

# Format lambda in scientific notation for table output.
df_pivoted['lambda'] = df_pivoted['lambda'].apply(lambda x: f'{x:.0e}')

# Format metric columns to 2 decimal places.
df_pivoted.iloc[:, -5:] = df_pivoted.iloc[:, -5:].map(lambda x: f'{x:.2f}')

def bold_max(row):
    max_value = row.max()
    return [f'$\\textbf{{{val}}}$' if val == max_value else val for val in row]

# Bold the row-wise maximum across optimizer columns.
df_pivoted.iloc[:, -5:] = df_pivoted.iloc[:, -5:].apply(lambda row: pd.Series(bold_max(row), index=row.index), axis=1)
df_pivoted.to_latex(rf'tables/{output_name}.tex', index=False)