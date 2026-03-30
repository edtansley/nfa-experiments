import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from tqdm import tqdm
from matplotlib import rc
from matplotlib import rcParams

rc('font', **{'family': 'serif', 'serif': ['Computer Modern'], 'size': 20})
rc('text', usetex=True)
rc('text.latex', preamble=r'\usepackage{amsmath,amsfonts,bm}')

force_balanced = False

# We just produce the plots for the synthetic data in this script
if force_balanced:
    input_file = r'processed_results/cosine_similarities_end_of_training/end_of_training_relu_width_64_forced_balanced_Everything.csv'
else:
    input_file = r'processed_results/cosine_similarities_end_of_training/end_of_training_relu_width_64_Everything.csv'
output_folder = r'plots/WtW_vs_JtJ_all_plots'

# Create output folder if needed.
os.makedirs(output_folder, exist_ok=True)

Ls = [2,3,4,5,6]  # Shared layer settings.

rs = [2, 5, 20]
dataset_sizes = [2048]

wds = [1e-2, 1e-3, 1e-4, 1e-5]
labelnoise = [0, 1]

functions = ["relu"]
optimizers = ["adam", "sgdm", "sgd", "gd", "gdm"] 

# Per-optimizer learning rates to evaluate.
lr_dict = {
    "adam": [1e-4],
    "sgdm": [1e-4],
    "gdm": [1e-3, 1e-4],
    "gd": [1e-3],
    "sgd": [1e-4]
}

palette_dict = {
    'adam': 'Reds_d',
    'sgdm': 'Blues_d',
    'gdm':  'Greens_d',
    'gd': 'Greens_d',
    'sgd': 'Blues_d',
}

df = pd.read_csv(input_file)

df['initial_layer_layers'] = df['L'] - 1

# Plot each configuration.
for opt, fun, ln, n, wd, r in tqdm(itertools.product(optimizers, functions, labelnoise, dataset_sizes, wds, rs)):
  for lr in lr_dict[opt]:
    plot_name = f"{opt}_{fun}_labelnoise{ln}_N{n}_r{r}_wd{wd}_lr{lr}"
    if force_balanced:
        plot_name += "_forced_balanced"
    optimizers_to_use = [opt]
    lr_to_use = [lr]
    functions_to_use = [fun]
    n_to_use = [n]
    sigma_to_use = [ln]
    lambda_to_use = [wd]
    r_to_use = [r]
    L_to_use = Ls
    palette = palette_dict[opt]

    # Filter data for the selected configuration.
    df_filtered = df[df['n'].isin(n_to_use)]
    df_filtered = df_filtered[df_filtered['optimizer'].isin(optimizers_to_use)]
    df_filtered = df_filtered[df_filtered['lr'].isin(lr_to_use)]
    df_filtered = df_filtered[df_filtered['function'].isin(functions_to_use)]
    df_filtered = df_filtered[df_filtered['sigma'].isin(sigma_to_use)]
    df_filtered = df_filtered[df_filtered['lambda'].isin(lambda_to_use)]
    df_filtered = df_filtered[df_filtered['r'].isin(r_to_use)]
    df_filtered = df_filtered[df_filtered['L'].isin(L_to_use)]

    df_filtered['alpha'] = 1 / df_filtered['1/alpha']
    df_filtered['scaled_alpha'] = df_filtered['alpha'] * df_filtered['initial_layer_layers']

    def get_run_name(relu, rescaled_first, all_linear, forced_balanced):
        """Build a readable run category name from configuration flags."""
        if relu:
            category = "All ReLU"
        elif not all_linear:
            category = "Last ReLU"
        else:
            category = "Linear"
        
        if rescaled_first:
            category += ", Rescaled"
        
        if forced_balanced:
            category += ", Forced Balanced"
        
        return category

    # Keep scaled-alpha values up to 2.
    df_filtered = df_filtered[df_filtered['scaled_alpha'] <= 2]

    # Plot cosine similarity versus scaled alpha, colored by initial linear layers.
    plt.figure(figsize=(10, 6))
    ax = sns.lineplot(data=df_filtered, x='scaled_alpha', y='cosine_similarity_with_JtJ', hue='initial_layer_layers', palette=palette, legend='full')
    plt.xlabel(r'Scaled Power of $\bm{A}_{\tilde{f}},\ (\tilde{\alpha})$')
    plt.ylabel(r'$\cos(\bm{W}_{1}^{\top}\bm{W}_{1}, (\bm{A}_{\tilde{f}})^{\tilde{\alpha}/L})$')
    
    handles, labels = ax.get_legend_handles_labels()

    new_labels = [rf"$L={label}$" for label in labels]
    ax.legend(handles, new_labels)
        
    plt.grid()
    plt.ylim(0.9, 1.01)
    plt.xlim(0, 2)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/{plot_name}.png')
    plt.close()
