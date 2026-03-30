import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from scipy import linalg as la
from torch import nn
import torch
from scipy.linalg import fractional_matrix_power

from utils import Llayers_synthetic as Llayers, get_JtJ_of_layer_output_linear_section

import os

# Make sure to only use a single cpu core
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPEN_BLAS_THREADS"] = "1"

# File paths; adjust based on where results are stored.
input_base = 'results/relu_width_64_sgd_labelnoise0/'
filename_start_training = input_base + 'N2048_L6_r5_wd0.01_lr0.0001_epochs0model.pt'
filename_end_training = input_base + 'N2048_L6_r5_wd0.01_lr0.0001_epochs60100model.pt'
filenames = [filename_start_training, filename_end_training]
output_dir = "plots/figure1"

# Run settings.
r = 5
L = 6
fun = "relu"
opt = "sgd"
wd = 1e-2
ln = 0
n = 2048
lr = 1e-4

if __name__ == "__main__":

    device = torch.device("cpu")
    os.makedirs(output_dir, exist_ok=True)

    # Load start/end checkpoints.
    files_found_list = []
    models = {}


    for i in [0,1]:  # 0 and 60100 epochs
        models[i] = Llayers(L, d=20, width=64, relu=False, last_linear=False, all_bias=False, use_logging=False)
        models[i].to(device)
        models[i].load_state_dict(torch.load(filenames[i], map_location=device))
        models[i].eval()

    res = {
    "Model": [models[i] for i in [0,1]]
    }

    res = pd.DataFrame(res)

    # Compute JtJ from the penultimate-layer output.
    res["JtJ"] = res.apply(lambda row: get_JtJ_of_layer_output_linear_section(row, L-1), axis=1)
    print("JtJ calculated")

    res["JtJ^(1/L-1)"] = res.apply(lambda row: fractional_matrix_power(row['JtJ'], 1/(L-1)), axis=1)
    res["W1tW1"] = res.apply(lambda row: (row['Model'][0].weight.data.cpu().numpy().astype(np.float64).T @ row['Model'][0].weight.data.cpu().numpy().astype(np.float64)), axis=1)

    # Add Frobenius-normalized versions.
    res["JtJ^(1/L-1)_norm"] = res.apply(lambda row: row['JtJ^(1/L-1)'] / la.norm(row['JtJ^(1/L-1)'], 'fro'), axis=1)
    res["W1tW1_norm"] = res.apply(lambda row: row['W1tW1'] / la.norm(row['W1tW1'], 'fro'), axis=1)

    # Define shared color scale.
    vmin = min(res["W1tW1_norm"][1].min(), res["JtJ^(1/L-1)_norm"][1].min())
    vmax = max(res["W1tW1_norm"][1].max(), res["JtJ^(1/L-1)_norm"][1].max())

    # WtW at start of training.
    fig = plt.figure(figsize=(5, 5))
    im0 = plt.imshow(res["W1tW1_norm"][0], cmap='viridis', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Remove all padding
    plt.savefig(f'{output_dir}/r5_W1tW1_norm_start_of_training.png', bbox_inches='tight', pad_inches=0)
    plt.close()

    # JtJ at start of training.
    fig = plt.figure(figsize=(5, 5))
    im1 = plt.imshow(res["JtJ^(1/L-1)_norm"][0], cmap='viridis', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Remove all padding
    plt.savefig(f'{output_dir}/r5_JtJ_norm_start_of_training.png', bbox_inches='tight', pad_inches=0)
    plt.close()

    # WtW at end of training.
    fig = plt.figure(figsize=(5, 5))
    im0 = plt.imshow(res["W1tW1_norm"][1], cmap='viridis', vmin=vmin, vmax=vmax)
    plt.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Remove all padding
    plt.savefig(f'{output_dir}/r5_W1tW1_norm_end_of_training.png', bbox_inches='tight', pad_inches=0)
    plt.close()

    # JtJ at end of training.
    fig = plt.figure(figsize=(5, 5))
    im1 = plt.imshow(res["JtJ^(1/L-1)_norm"][1], cmap='viridis', vmin=vmin, vmax=vmax)
    plt.axis('off')
    fig.colorbar(im1, fraction=0.0458, pad=0.04)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Remove all padding
    plt.savefig(f'{output_dir}/r5_JtJ_norm_end_of_training_colourbar.png', bbox_inches='tight', pad_inches=0)
    plt.close()

    # Print cosine similarity at start and end of training.
    cos_sim_start = np.sum(res["W1tW1_norm"][0] * res["JtJ^(1/L-1)_norm"][0]) / (la.norm(res["W1tW1_norm"][0], 'fro') * la.norm(res["JtJ^(1/L-1)_norm"][0], 'fro'))
    cos_sim_end = np.sum(res["W1tW1_norm"][1] * res["JtJ^(1/L-1)_norm"][1]) / (la.norm(res["W1tW1_norm"][1], 'fro') * la.norm(res["JtJ^(1/L-1)_norm"][1], 'fro'))
    print(f"Cosine similarity between W1tW1 and JtJ^(1/(L-1)) at start of training: {cos_sim_start}")
    print(f"Cosine similarity between W1tW1 and JtJ^(1/(L-1)) at end of training: {cos_sim_end}")