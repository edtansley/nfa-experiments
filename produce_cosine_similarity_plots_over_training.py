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
mnist = False
last_linear = False

# We process the results for both the MNIST runs and the synthetic runs in this script
if mnist:
    input_file = r'processed_resultsMNIST/cosine_similarities_during_training/during_training_width_64_Everything.csv'
    output_folder = r'plotsMNIST/WtW_vs_JtJ_through_training_all_plots'
else:
    if last_linear:
        input_file = r'processed_results/cosine_similarities_during_training/during_training_relu_width_64_last_linear_Everything.csv'
    else:
        input_file = r'processed_results/cosine_similarities_during_training/during_training_relu_width_64_Everything.csv'
    output_folder = r'plots/WtW_vs_JtJ_through_training_all_plots'

# Create output folder if needed.
os.makedirs(output_folder, exist_ok=True)

# These settings are not used for MNIST plotting
Ls = [2,3,4,5,6]  # Shared layer settings.
rs = [5]
dataset_sizes = [2048]
wds = [1e-2, 1e-3, 1e-4, 1e-5]
labelnoise = [0, 1]

functions = ["relu"]
optimizers = ["adam", "sgdm", "gdm", "gd", "sgd"]

# Per-optimizer learning rates to evaluate.
lr_dict = {
    "adam": [1e-4],
    "sgdm": [1e-4],
    "gdm": [1e-3],
    "gd": [1e-3],
    "sgd": [1e-4]
}

palette_dict = {
    'adam': 'Reds_d',
    'sgdm': 'Blues_d',
    'sgd': 'Blues_d',
    'gdm':  'Greens_d',
    'gd': 'Greens_d',
}

df = pd.read_csv(input_file)
if last_linear:
    df['initial_layer_layers'] = df['L']
else:
    df['initial_layer_layers'] = df['L'] - 1  # Because the last layer follows a relu layer

# Synthetic plotting branch.
if not mnist:
    for opt, fun, ln, n, wd, r in tqdm(itertools.product(optimizers, functions, labelnoise, dataset_sizes, wds, rs)):
        for lr in lr_dict[opt]:
            if force_balanced:
                plot_name = f"{opt}_{fun}_labelnoise{ln}_N{n}_r{r}_wd{wd}_lr{lr}_forced_balanced"
            else:
                plot_name = f"{opt}_{fun}_labelnoise{ln}_N{n}_r{r}_wd{wd}_lr{lr}"
            if last_linear:
                plot_name += "_last_linear"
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

            # Plot cosine similarity over training, colored by number of layers.
            plt.figure(figsize=(10, 6))
            ax = sns.lineplot(data=df_filtered, x='epoch', y='cosine_similarity_with_JtJ', hue='initial_layer_layers', palette=palette, legend='full')
            plt.xlabel(r'Number of Epochs')
            plt.ylabel(r'$\cos(\bm{W}_{1}^{\top}\bm{W}_{1}, (\bm{A}_{\tilde{f}})^{1/L})$')

            handles, labels = ax.get_legend_handles_labels()

            new_labels = [rf"$L={label}$" for label in labels]
            ax.legend(handles, new_labels)

            plt.grid()
            plt.xlim(0, 60000)
            plt.ylim(0.9, 1.01)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/{plot_name}.png')
            plt.close()

if mnist:
    for opt, wd in tqdm(itertools.product(optimizers, wds)):
        for lr in lr_dict[opt]:
            if force_balanced:
                plot_name = f"{opt}_wd{wd}_lr{lr}_forced_balanced_MNIST"
            else:
                plot_name = f"{opt}_wd{wd}_lr{lr}_MNIST"
            optimizers_to_use = [opt]
            lr_to_use = [lr]
            lambda_to_use = [wd]
            L_to_use = Ls
            palette = palette_dict[opt]

            # Filter data for the selected configuration.
            df_filtered = df[df['optimizer'].isin(optimizers_to_use)]
            df_filtered = df_filtered[df_filtered['lr'].isin(lr_to_use)]
            df_filtered = df_filtered[df_filtered['lambda'].isin(lambda_to_use)]
            df_filtered = df_filtered[df_filtered['L'].isin(L_to_use)]

            # Plot cosine similarity over training, colored by number of layers.
            plt.figure(figsize=(10, 6))
            ax = sns.lineplot(data=df_filtered, x='epoch', y='cosine_similarity_with_JtJ', hue='initial_layer_layers', palette=palette, legend='full')
            plt.xlabel(r'Number of Epochs')
            plt.ylabel(r'$\cos(\bm{W}_{1}^{\top}\bm{W}_{1}, (\bm{A}_{\tilde{f}})^{1/L})$')

            handles, labels = ax.get_legend_handles_labels()

            new_labels = [rf"$L={label}$" for label in labels]
            ax.legend(handles, new_labels)

            plt.grid()
            plt.xlim(0, 200)
            plt.ylim(0.9, 1.01)
            plt.tight_layout()
            plt.savefig(f'{output_folder}/{plot_name}.png')
            plt.close()