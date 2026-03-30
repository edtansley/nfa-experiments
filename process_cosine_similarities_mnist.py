import numpy as np
import pandas as pd
import torch
import itertools

from utils import (
    Llayers_mnist as Llayers,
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

wds = [1e-2, 1e-3, 1e-4, 1e-5]

epochs = [5*x for x in range(41)] + [205]  # Saved every 5 epochs, with final model at epoch 205.


optimizers = ["adam", "sgdm"]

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

results_dir = "resultsMNIST"
output_base = "processed_resultsMNIST"
output_dir = "cosine_similarities_during_training"

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(device)
else:
    device = torch.device('cpu')

# Set job-name template used for result/model paths.
job_name_parts = [f"width_{width}"]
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

output_file_unformatted = "during_training_" + job_name

if __name__ == "__main__":

    os.makedirs(f"{output_base}/{output_dir}", exist_ok=True)

    # Reset file list before model-loading pass.
    files_found_list = []
    models = {}

    for opt, L, wd, epoch in itertools.product(optimizers, Ls, wds, epochs):
        for lr in lr_dict[opt]:
            job_name_formatted = job_name.format(opt=opt)

            paramname = f"{results_dir}/{job_name_formatted}" + f"/L{L}_wd{wd}_lr{lr}_epochs{epoch}"


            model_name = paramname + "model.pt"


            if os.path.exists(model_name):
                # Recreate architecture, then load checkpoint weights.
                models[opt, L, wd, lr, epoch] = Llayers(L, d=784, width=width, classes=10, relu=relu, last_linear=last_linear, all_bias=all_bias, use_logging=False)
                models[opt, L, wd, lr, epoch].to(device)

                models[opt, L, wd, lr, epoch].load_state_dict(torch.load(model_name, map_location=device))
                models[opt, L, wd, lr, epoch].eval()
                files_found_list.append((opt, L, wd, lr, epoch))
            else:
                print(paramname + "model.pt", "not found")

    # Build records table.

    records = []
    for opt, L, wd, lr, epoch in files_found_list:
        key = (opt, L, wd, lr, epoch)
        records.append({
            "optimizer": opt,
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

    # Compute JtJ for each model.
    res["JtJ"] = res.apply(lambda row: get_JtJ_of_layer_output_linear_section(row, row['L']- 1, uses_flatten=True), axis=1)
    print("JtJ calculated")
   
    # Use alpha = 1/(L-1), i.e. one_over_alpha = L-1.
    res['one_over_alpha_to_use'] = res['L'] - 1
    res['cosine_similarity_with_JtJ'] = res.apply(lambda row: get_cosine_similarity_with_JtJ_power(row, row['JtJ'], row['one_over_alpha_to_use'], uses_flatten=True).real, axis=1)

    # Drop columns not needed in output files.
    res.drop(columns=['Model'], inplace=True)
    res.drop(columns=['JtJ'], inplace=True)

    output_file = output_file_unformatted.format(opt='Everything')

    res.to_csv(f"{output_base}/{output_dir}/{output_file}.csv", index=False)
    res.to_pickle(f"{output_base}/{output_dir}/{output_file}.pkl")
