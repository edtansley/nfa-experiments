import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import itertools

from utils import (
    Llayers_synthetic as Llayers,
    get_JtJ_of_layer_output_linear_section,
    get_cosine_similarity_with_JtJ_power,
)

import os

# Make sure to only use a single cpu core
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPEN_BLAS_THREADS"] = "1"

Ls = [3,4,5,6]

rs = [2, 5, 20]
dataset_sizes = [2048]
rnvals = list(itertools.product(rs, dataset_sizes))

wds = [1e-2, 1e-3, 1e-4, 1e-5]
labelnoise = [0, 1]
epochs = 60100


functions = ["multivariate_linear", "relu", "sin_sum_cos", "relu_squared", "gauss", "cos"]
optimizers = ["adam", "sgdm", "sgd", "gd", "gdm"]

# Per-optimizer learning rates to evaluate.
lr_dict = {
    "adam": [1e-4],
    "sgdm": [1e-4],
    "gdm": [1e-3],
    "gd": [1e-3],
    "sgd": [1e-4]
}

# Network architecture and settings.
width = 64

relu = False
last_linear = False
assert not (relu and last_linear), "Cannot have both relu and last_linear"

rescaled_first = False
forced_balanced = False
assert rescaled_first == forced_balanced, "We currently either have both or neither"

all_bias = False

results_dir = "results"
output_base = "processed_results"
output_dir = "cosine_similarities_end_of_training"

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(device)
else:
    device = torch.device('cpu')

# Set job-name template used for result/model paths.
job_name_parts = ["{fun}", f"width_{width}"]

if relu:
    job_name_parts.append("all_relu")
elif last_linear:
    job_name_parts.append("last_linear")

if forced_balanced:
    job_name_parts.append("forced_balanced")

job_name_parts.append("{opt}")
job_name = "_".join(job_name_parts)

if all_bias:
    job_name = f"all_bias_{job_name}"

print("Job name: ", job_name)

output_file_unformatted = "end_of_training_" + job_name

one_over_alpha_values = np.linspace(0.25, 30, 120)  # Values of 1/alpha used for cosine-similarity sweeps.

if __name__ == "__main__":

    os.makedirs(f"{output_base}/{output_dir}", exist_ok=True)

    testMSEs = {}
    trainMSEs = {}
    weightdecays = {}
    learningrates = {}
    files_found_list = []
    for r,n in tqdm(rnvals):
        for fun, opt, L, wd, ln in itertools.product(functions, optimizers, Ls, wds, labelnoise):
            for lr in lr_dict[opt]:
                job_name_formatted = job_name.format(fun=fun, opt=opt)

                paramname = f"{results_dir}/{job_name_formatted}_labelnoise{ln}"+f"/N{n}_L{L}_r{r}_wd{wd}_lr{lr}_epochs{epochs}"
                
                if os.path.exists(paramname+"testMSE.npy"):
                    testMSEs[r,n,fun,opt,L,wd,ln,lr] = np.load(paramname+"testMSE.npy",allow_pickle=True).item()
                    trainMSEs[r,n,fun,opt,L,wd,ln,lr] = np.load(paramname+"trainMSEs.npy",allow_pickle=True)
                    weightdecays[r,n,fun,opt,L,wd,ln,lr] = np.load(paramname+"weightdecays.npy",allow_pickle=True)
                    learningrates[r,n,fun,opt,L,wd,ln,lr] = np.load(paramname+"learningrates.npy",allow_pickle=True)
                    files_found_list.append((r,n,fun,opt,L,wd,ln,lr))
                else:
                    print(f"{paramname+'testMSE.npy'} not found")

    # Reset file list before model-loading pass.
    files_found_list = []
    models = {}

    for r, n in tqdm(rnvals):
        for fun, opt, L, wd, ln in itertools.product(functions, optimizers, Ls, wds, labelnoise):
            for lr in lr_dict[opt]:
                job_name_formatted = job_name.format(fun=fun, opt=opt)

                paramname = f"{results_dir}/{job_name_formatted}_labelnoise{ln}"+f"/N{n}_L{L}_r{r}_wd{wd}_lr{lr}_epochs{epochs}"

                if os.path.exists(paramname + "model.pt"):
                    # Recreate architecture, then load checkpoint weights.
                    models[r, n, fun, opt, L, wd, ln, lr] = Llayers(L, d=20, width=width, relu=relu, last_linear=last_linear, all_bias=all_bias, use_logging=False)
                    models[r, n, fun, opt, L, wd, ln, lr].to(device)

                    models[r, n, fun, opt, L, wd, ln, lr].load_state_dict(torch.load(paramname + "model.pt", map_location=device))
                    models[r, n, fun, opt, L, wd, ln, lr].eval()
                    files_found_list.append((r, n, fun, opt, L, wd, ln, lr))
                else:
                    print(paramname + "model.pt", "not found")

    # Build results table.

    records = []
    for r, n, fun, opt, L, wd, ln, lr in files_found_list:
        key = (r, n, fun, opt, L, wd, ln, lr)
        records.append({
            "function": fun,
            "optimizer": opt,
            "r": r,
            "sigma": ln,
            "n": n,
            "L": L,
            "lambda": wd,
            "lr": lr,
            "Learning Rate": learningrates[key],
            "Train MSE": trainMSEs[key],
            "Weight Decay": weightdecays[key],
            "Model": models[key],
            "Test MSE": testMSEs[key],
        })

    res = pd.DataFrame.from_records(records)
    res["Final Train MSE"] = [r[-1] for r in res["Train MSE"]]
    res["Final Weight Decay"] = [r[-1] for r in res["Weight Decay"]]

    # Add run-configuration identifier columns.
    res["relu"] = relu
    res["all_linear"] = last_linear
    res["rescaled_first"] = rescaled_first
    res["forced_balanced"] = forced_balanced
    res["width"] = width
    res["all_bias"] = all_bias 

    # Compute JtJ from penultimate-layer linear section.
    res["JtJ"] = res.apply(lambda row: get_JtJ_of_layer_output_linear_section(row, row['L']- 1), axis=1)
    print("JtJ calculated")

    # Keep only real parts of correlations.
    for one_over_alpha in tqdm(one_over_alpha_values):
        # Evaluate cosine similarity over the 1/alpha grid.
        res[one_over_alpha] = res.apply(lambda row: get_cosine_similarity_with_JtJ_power(row, row['JtJ'], one_over_alpha).real, axis=1)

    # Melt wide 1/alpha columns into a single long-form column.
    res_melted = res.melt(id_vars=res.columns[:-len(one_over_alpha_values)], value_vars=one_over_alpha_values, var_name='1/alpha', value_name='cosine_similarity_with_JtJ')

    # Drop columns not needed in output files.
    res_melted.drop(columns=['Model', 'Train MSE', 'Learning Rate', 'Weight Decay', 'Final Weight Decay'], inplace=True)
    res_melted.drop(columns=['JtJ'], inplace=True)

    output_file = output_file_unformatted.format(fun='gauss_relu', opt='Everything')

    res_melted.to_csv(f"{output_base}/{output_dir}/{output_file}.csv", index=False)
    res_melted.to_pickle(f"{output_base}/{output_dir}/{output_file}.pkl")
