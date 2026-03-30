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

Ls = [2,3,4,5,6]
rs = [2, 5, 20]
dataset_sizes = [2048]
rnvals = list(itertools.product(rs, dataset_sizes))

wds = [1e-2, 1e-3, 1e-4, 1e-5]
labelnoise = [0, 1]
epochs = [1000*x for x in range(61)] + [60100]  # Saved every 1000 epochs, with final model at epoch 60100.


functions = ["relu"]
function_name = "relu"  # Used for output file naming.
optimizers = ["adam", "gd", "sgd", "gdm", "sgdm"]  # Options: adam, sgd, gdm, sgdm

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
output_dir = "cosine_similarities_during_training"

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

output_file_unformatted = "during_training_" +  job_name

if __name__ == "__main__":

    os.makedirs(f"{output_base}/{output_dir}", exist_ok=True)
    
    # Reset file list before model-loading pass.
    files_found_list = []
    models = {}

    for r, n in tqdm(rnvals):
        for fun, opt, L, wd, ln, epoch in itertools.product(functions, optimizers, Ls, wds, labelnoise, epochs):
            for lr in lr_dict[opt]:
                job_name_formatted = job_name.format(fun=fun, opt=opt)

                paramname = f"{results_dir}/{job_name_formatted}_labelnoise{ln}"+f"/N{n}_L{L}_r{r}_wd{wd}_lr{lr}_epochs{epoch}"

                model_name = paramname + "model.pt"

                if os.path.exists(model_name):
                    # Recreate architecture, then load checkpoint weights.

                    if fun in ["relu_multivariate_output", "multivariate_linear"]:
                        assert last_linear, "relu_multivariate_output should have last linear"
                        output_dim = 21
                    else:
                        output_dim = 1

                    models[r, n, fun, opt, L, wd, ln, lr, epoch] = Llayers(L, d=20, width=width, relu=relu, last_linear=last_linear, all_bias=all_bias, output_dim=output_dim, use_logging=False)
                    models[r, n, fun, opt, L, wd, ln, lr, epoch].to(device)

                    models[r, n, fun, opt, L, wd, ln, lr, epoch].load_state_dict(torch.load(model_name, map_location=device))
                    models[r, n, fun, opt, L, wd, ln, lr, epoch].eval()
                    files_found_list.append((r, n, fun, opt, L, wd, ln, lr, epoch))
                else:
                    print(paramname + "model.pt", "not found")

    # Build records table.

    records = []
    for r, n, fun, opt, L, wd, ln, lr, epoch in files_found_list:
        key = (r, n, fun, opt, L, wd, ln, lr, epoch)
        records.append({
            "function": fun,
            "optimizer": opt,
            "r": r,
            "sigma": ln,
            "n": n,
            "L": L,
            "lambda": wd,
            "lr": lr,
            "epoch": epoch,
            "Model": models[key],
        })

    res = pd.DataFrame.from_records(records)
   
    # Add run-configuration identifier columns.
    res["relu"] = relu
    res["all_linear"] = last_linear
    res["rescaled_first"] = rescaled_first
    res["forced_balanced"] = forced_balanced
    res["width"] = width
    res["all_bias"] = all_bias 

    # Compute JtJ and the corresponding 1/alpha choice.
    if last_linear:
        res["JtJ"] = res.apply(lambda row: get_JtJ_of_layer_output_linear_section(row, row['L']), axis=1)    
        res['one_over_alpha_to_use'] = res['L']
    else:
        res["JtJ"] = res.apply(lambda row: get_JtJ_of_layer_output_linear_section(row, row['L']- 1), axis=1)
        res['one_over_alpha_to_use'] = res['L'] - 1
    print("JtJ calculated")

    res['cosine_similarity_with_JtJ'] = res.apply(lambda row: get_cosine_similarity_with_JtJ_power(row, row['JtJ'], row['one_over_alpha_to_use']).real, axis=1)

    # Drop heavy columns not needed in output files.
    res.drop(columns=['Model'], inplace=True)
    res.drop(columns=['JtJ'], inplace=True)

    output_file = output_file_unformatted.format(fun=function_name, opt='Everything')

    res.to_csv(f"{output_base}/{output_dir}/{output_file}.csv", index=False)
    res.to_pickle(f"{output_base}/{output_dir}/{output_file}.pkl")
