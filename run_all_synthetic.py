import os
import subprocess
from time import sleep
import itertools

# Make sure to only use a single cpu core
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ['OPENBLAS_NUM_THREADS'] = '1'
runfile = "run_job_synthetic" 

if __name__ == "__main__":
    # Experiment launcher settings.
    cuda_devices = [0]  # GPU IDs to schedule jobs onto (e.g., [0, 1, 2]).
    num_commands = 16  # Max concurrent subprocesses per device (If GPU, this is number per GPU).

    # Network width
    width = 64

    # Functions ranks, depths, weight decay rates, label noise
    rs = [2, 5, 20]
    Ls = [2,3,4,5,6]
    wds = [1e-2, 1e-3, 1e-4, 1e-5]
    labelnoise = [0, 1]  # For multivariate outputs, this is ignored.
    epochs = 60_100

    functions = ["multivariate_linear", "relu", "gauss"]
    optimizers = ["adam", "gd", "sgd", "gdm", "sgdm"]

    # Per-optimizer learning-rates to test.
    lr_dict = {
        "adam": [1e-4],
        "sgdm": [1e-4],
        "gdm": [1e-3],
        "gd": [1e-3],
        "sgd": [1e-4]
    }
    
    datasetsizes = [2048]

    # Architecture toggles (must remain compatible).
    relu = False  # Use ReLU activations throughout hidden layers.
    last_linear = False  # Have all linear layers, including the last layer.
    assert not (relu and last_linear), "Cannot have both relu and last_linear"

    all_bias = False  # Enable bias terms in all hidden layers.
    assert relu == all_bias, "Fully ReLU networks must have all bias terms, and fully linear networks must bias only for penultimate and last layers."

    # Initialization controls.
    rescale_first_layer = False  # Rescale first-layer weights at init.
    force_balanced = False  # Force linear layers to be balanced.
    assert rescale_first_layer == force_balanced, "Either we use default initialisation or we rescale and force balancedness"

    # Track active subprocesses per device for simple round-robin scheduling.
    processes = {device: [] for device in cuda_devices}
    device_index = 0

    # Iterate full experiment grid and launch one training process per configuration.
    for datasetsize, r, ln, function, optimizer in itertools.product(datasetsizes, rs, labelnoise, functions, optimizers):
        for lr in lr_dict[optimizer]:
        
            # Construct a unique job name which gives the output directory.
            jobname_parts = [function, f"width_{width}"]

            if relu:
                jobname_parts.append("all_relu")
            elif last_linear:
                jobname_parts.append("last_linear")

            if force_balanced:
                jobname_parts.append("forced_balanced")

            jobname_parts.append(optimizer)
            jobname = "_".join(jobname_parts)

            if all_bias:
                jobname = f"all_bias_{jobname}"

            filename = f"{jobname}_labelnoise{ln}"

            os.makedirs("results/" + filename, exist_ok=True)
            os.makedirs("log", exist_ok=True)
            os.makedirs(f"log/{filename}", exist_ok=True)
            
            # Layers and weight decay combinations are saved in the same folder
            for L in Ls:
                for weight_decay in wds:
                    paramname = f"N{datasetsize}_L{L}_r{r}_wd{weight_decay}_lr{lr}_epochs{epochs}"

                    if os.path.exists(f'results/{filename}/{paramname}model.pt'):
                        print(f'{filename}/{paramname}model.pt already exists')
                        continue

                    # Find an available GPU
                    while True:
                        cuda_device = cuda_devices[device_index]
                        device_index = (device_index + 1) % len(cuda_devices)

                        if len(processes[cuda_device]) < num_commands:
                            break

                        # Check if any process has finished
                        for p in processes[cuda_device]:
                            if p.poll() is not None:  # Process finished
                                processes[cuda_device].remove(p)
                        sleep(1)

                    params = "--filename {} --datasetsize {} --L {} --r {} --labelnoise {} --weight_decay {} --epochs {} --cuda {} --width {} --function {} --optimizer {} --lr {}"
                    if relu:
                        params += " --relu"
                    if last_linear:
                        params += " --last_linear"
                    if rescale_first_layer:
                        params += " --rescale_first_layer"
                    if force_balanced:
                        params += " --force_balanced"
                    if all_bias:
                        params += " --all_bias"
                    params = params.format(filename, datasetsize, L, r, ln, weight_decay, epochs, cuda_device, width, function, optimizer, lr)

                    command = f"python {runfile}.py " + params
                    print("running command:", command)

                    # Start a new process
                    p = subprocess.Popen(command, shell=True)
                    processes[cuda_device].append(p)

    # Wait for all remaining processes to finish
    for device in cuda_devices:
        for p in processes[device]:
            p.wait()