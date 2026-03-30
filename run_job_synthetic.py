import numpy as np
import torch
from torch import nn
from scipy.stats import ortho_group
import time
from torch.optim.lr_scheduler import MultiStepLR
import logging
import argparse
import os

from utils import (
    expected_f_norm_squared,
    add_weight_decay,
    weight_decay_val,
    Llayers_synthetic as Llayers,
)

# Make sure to only use a single cpu core
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ['OPENBLAS_NUM_THREADS'] = '1'
torch.set_num_threads(1)

def train(dataloader, model, loss_fn, optimizer):
    """
    Train one epoch.
    """
    for _, (X, y) in enumerate(dataloader):
        pred = model(X)

        # For scalar outputs, flatten prediction to match target shape for MSE.
        if pred.shape[1] == 1:
            loss = loss_fn(pred.flatten(), y)
        else:
            loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def gen_data(filename,device,datasetsize,r,seed,trainsize=2**18,testsize=2**10,d=20,funcseed=42,verbose=False,std=0,function="relu"):    
    """
    Generate synthetic train/test data and save teacher parameters.
    """
    np.random.seed(seed)  # Set seed for data generation.
    trainX = np.random.rand(d,trainsize).astype(np.float32)[:,:datasetsize] - 0.5  # Distributed as U[-1/2, 1/2].
    testX = np.random.rand(d,testsize).astype(np.float32) - 0.5  # Distributed as U[-1/2, 1/2].

    k = d+1
    np.random.seed(funcseed)  # Set seed for random teacher function generation.
    U = ortho_group.rvs(k)[:,:r]
    Sigma = np.random.rand(r)*100
    V = ortho_group.rvs(d)[:,:r]
    W = (U * Sigma) @ V.T
    A = np.random.randn(k)
    B = np.random.rand(k) - 1/2
    np.save("results/"+filename+f"/r{r}U",U.copy())
    np.save("results/"+filename+f"/r{r}Sigma",Sigma.copy())
    np.save("results/"+filename+f"/r{r}V",V.copy())
    np.save("results/"+filename+f"/r{r}W",W.copy())
    np.save("results/"+filename+f"/r{r}A",A.copy())
    np.save("results/"+filename+f"/r{r}B",B.copy())

    def relu_func(z):
        hidden_layer = (U*Sigma)@z
        hidden_layer = hidden_layer.T + B
        hidden_layer = np.maximum(0,hidden_layer).T
        return A@hidden_layer
    def gauss_func(z):
        hidden_layer = (U*Sigma)@z
        hidden_layer = hidden_layer.T + B
        hidden_layer = np.exp(-hidden_layer**2).T
        return A@hidden_layer
    def cos_func(z):
        hidden_layer = (U*Sigma)@z
        hidden_layer = hidden_layer.T + B
        hidden_layer = np.cos(hidden_layer).T
        return A@hidden_layer
    def relu_multivariate_output(z):
        hidden_layer = (U*Sigma)@z
        hidden_layer = hidden_layer.T + B
        hidden_layer = np.maximum(0,hidden_layer).T
        return hidden_layer
    def multivariate_linear(z):
        hidden_layer = (U*Sigma)@z
        hidden_layer = hidden_layer.T + B
        return hidden_layer.T

    if function == "relu":
        g = relu_func
    elif function == "gauss":
        g = gauss_func
    elif function == "cos":
        g = cos_func
    elif function == "relu_multivariate_output":
        g = relu_multivariate_output
    elif function == "multivariate_linear":
        g = multivariate_linear
    else:
        raise ValueError("Function must be either relu, gauss, cos or sin_sum_cos")

    def f(x, g):
        if function == "relu_multivariate_output" or function == "multivariate_linear":
            z = V.T@x
            logging.info(x.shape)
            return g(z).T
        else:
            z = V.T@x
            logging.info(x.shape)
            eps = std*np.random.randn(x.shape[1])
            logging.info(eps.shape)
            logging.info(g(z).shape)
            return g(z) + eps
    trainY = f(trainX, g).astype(np.float32)
    testY = f(testX, g).astype(np.float32)

    trainX = torch.from_numpy(trainX).T.to(device)
    trainY = torch.from_numpy(trainY).to(device)
    testX = torch.from_numpy(testX).T.to(device)
    testY = torch.from_numpy(testY).to(device)
    if verbose:
        logging.info("trainX shape = {} trainY shape = {}".format(
            trainX.shape,
            trainY.shape
        ))
        logging.info("first entry of trainY {}".format(
            trainY[0]
        ))
    return trainX,trainY,testX,testY

def train_L_layers(filename,datasetsize,L,r,weight_decay,epochs=30_100,lr=1e-4,
                   trainsize=2**18,testsize=2**10,d=20,funcseed=1,datagenseed=0,
                   initseed=2,batch_size=64,width=1000,verbose=False,
                   no_wd_last_how_many_epochs=100,std=0,
                   scheduler=None, cuda_device=0, relu=False,
                   rescale_first_layer=False, last_linear=False,
                   force_balanced=False, function='relu', all_bias=False, output_dim=1,
                   optimizer="adam", **schedulerkwargs):
    starttime = time.time()
    paramname = f"N{datasetsize}_L{L}_r{r}_wd{weight_decay}_lr{lr}"

    # Use GPU when available.
    if not torch.cuda.is_available():
        logging.info("CUDA is not available. Using CPU instead")
        device = torch.device("cpu")
    else:
        logging.info("CUDA is available")
        device = torch.device(f"cuda:{cuda_device}")
    logging.info(f"{paramname}: device is {device}")

    # Generate data.
    logging.info(f"{paramname}: generating data")
    trainX,trainY,testX,testY = gen_data(filename,device,datasetsize,r,datagenseed,trainsize,testsize,d,funcseed,verbose,std=std, function=function)

    dataset = torch.utils.data.TensorDataset(trainX,trainY)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    torch.manual_seed(initseed)

    model = Llayers(L,d,width,last_linear=last_linear, relu=relu, all_bias=all_bias, output_dim=output_dim, use_logging=True)
    model.to(device)
    logging.info(f"Model has been moved to device")

    if rescale_first_layer:
        logging.info(f"First-layer weights have been rescaled")
        layer_0_in, layer_0_out = model[0].in_features, model[0].out_features

        # Get the second linear layer, skipping a ReLU if present.
        if type(model[1]) is not nn.ReLU:
            layer_1_in, layer_1_out = model[1].in_features, model[1].out_features
        else:
            layer_1_in, layer_1_out = model[2].in_features, model[2].out_features
        layer_0_scaling = expected_f_norm_squared(layer_0_in, layer_0_out)
        layer_1_scaling = expected_f_norm_squared(layer_1_in, layer_1_out)
        # Scale so both layers have the same expected Frobenius norm.
        # The expectation is on squared norm, so take a square root.
        model[0].weight.data *= np.sqrt(layer_1_scaling / layer_0_scaling)

    if force_balanced:
        logging.info(f"Weights have been initialized to be balanced")
        U_prev, Sigma, _ = torch.linalg.svd(model[0].weight.data, full_matrices=False)
        # We have L-1 full-sized linear layers.
        layer_index = 1
        for layer in range(1, L-1):
            # If the layer is a ReLU, skip it.
            while type(model[layer_index]) is nn.ReLU:
                layer_index += 1
            U = torch.from_numpy(ortho_group.rvs(dim=width)[:, :d]).float().to(device)
            model[layer_index].weight.data = U @ torch.diag(Sigma) @ U_prev.T
            U_prev = U
            layer_index += 1
            
    loss_fn = nn.MSELoss()
    paramlist = add_weight_decay(model,weight_decay)
    if optimizer == "adam":
        optimizer = torch.optim.Adam(paramlist, lr=lr)
    elif optimizer == "sgdm":
        optimizer = torch.optim.SGD(paramlist, lr=lr, momentum=0.9)
    elif optimizer == "gdm":
        optimizer = torch.optim.SGD(paramlist, lr=lr, momentum=0.9)
    elif optimizer == "sgd":
        optimizer = torch.optim.SGD(paramlist, lr=lr)
    elif optimizer == "gd":
        optimizer = torch.optim.SGD(paramlist, lr=lr)
    else:
        raise ValueError("Optimizer must be one of adam, gdm, sgdm, or sgd")

    if verbose:
        logging.info(f"{paramname}: lambda = {paramlist[1]['weight_decay']}")

    # Main training loop.
    with torch.no_grad():
        trainmse = torch.zeros(epochs,device=device)
        weightdecay = torch.zeros(epochs,device=device)
        learningrate = torch.zeros(epochs,device=device)
    if verbose:
        printfreq = 1000 if datasetsize > 500 else 5000
    if verbose:
        logging.info("Time: {:.1f} Starting to Train".format(
            time.time()-starttime
        ))
    if scheduler is not None:
        scheduler = scheduler(optimizer,**schedulerkwargs)
    flag = False
    for t in range(epochs):
        # Save model every 1000 epochs before training.
        if t % 1000 == 0:
            model_filename = f"results/{filename}/{paramname}_epochs{t}model.pt"
            torch.save(model.state_dict(), model_filename)
            if verbose:
                logging.info(f"Model saved before epoch {t}: {model_filename}")

        train(dataloader, model, loss_fn, optimizer)

        with torch.no_grad():
            # Record current MSE, weight-decay value, and learning rate.
            pred = model(trainX)
            if pred.shape[1] == 1:
                trainmse[t] = loss_fn(pred.flatten(), trainY)
            else:
                trainmse[t] = loss_fn(pred, trainY)

            for param in model.parameters():
                weightdecay[t] += weight_decay_val(paramlist)
            if scheduler is not None:
                learningrate[t] = scheduler.optimizer.param_groups[0]['lr']

            # Report loss every few epochs.
            if verbose:
                if t % printfreq == 0:
                    logging.info("Time: {:.1f} Epoch: {} Train MSE:{:.6e} Weight Decay:{:.6e}".format(
                        time.time()-starttime,
                        t,
                        trainmse[t],
                        weightdecay[t]
                    ))

        # Adjust learning rate.
        if scheduler is not None:
            scheduler.step()

        # Turn off weight decay for last 100 epochs
        if flag is False and t > epochs - no_wd_last_how_many_epochs:
            optimizer.param_groups[1]['weight_decay'] = 0
            flag = True

    # Report loss at end of training.
    with torch.no_grad():
        pred_test = model(testX)
        if pred_test.shape[1] == 1:
            testmse = loss_fn(pred_test.flatten(), testY).detach().cpu().numpy()
        else:
            testmse = loss_fn(pred_test, testY).detach().cpu().numpy()
            
        if verbose:
            logging.info("Time: {:.1f} Test MSE:{:.6e} Train MSE:{:.6e} Weight Decay:{:.6e}".format(
                time.time()-starttime,
                testmse,
                trainmse[t],
                weightdecay[t]
            ))

    if verbose:
        logging.info(f"{paramname}: trained in {time.time()-starttime} seconds")
    return model,trainmse,weightdecay,learningrate,testmse

if __name__ == "__main__":
    # Parse args.
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", type=str, help = "name of file")
    parser.add_argument("--datasetsize", type=int, help = "number of samples to train with")
    parser.add_argument("--L", type=int, help = "number of layers")
    parser.add_argument("--r", type=int, help = "rank of ground truth function")
    parser.add_argument("--labelnoise", type=float, help = "standard deviation of normally distributed label noise")
    parser.add_argument("--weight_decay", type=float, help = "regularization parameter")
    parser.add_argument("--epochs", type=int, help = "number of epochs to train for")
    parser.add_argument("--cuda", type=int, help = "Cuda device to use")
    parser.add_argument("--relu", action='store_true', help = "Use ReLU layers throughout the network")
    parser.add_argument("--last_linear", action='store_true', help = "Have the last layer be a linear layer")
    parser.add_argument("--rescale_first_layer", action='store_true', help = "Rescale the first layer weights")
    parser.add_argument("--force_balanced", action='store_true', help = "Force the weights to be balanced at initialization")
    parser.add_argument("--width", type=int, default=1000, help = "Width of the layers in the network")
    parser.add_argument("--function", type=str, default="relu", help = "Function to use in the teacher network. Options are relu, gauss, or cos")
    parser.add_argument("--all_bias", action='store_true', help = "Use bias terms in all layers")
    parser.add_argument("--optimizer", type=str, default="adam", help = "Optimizer to use. Options are adam or sgd")
    parser.add_argument("--lr", type=float, default=1e-4, help = "Learning rate for the optimizer")

    args = parser.parse_args()

    # Set args.
    datasetsize = args.datasetsize
    L = args.L
    r = args.r
    std = args.labelnoise
    weight_decay = args.weight_decay
    epochs = args.epochs
    filename = args.filename
    cuda_device = args.cuda
    relu = args.relu
    last_linear = args.last_linear
    rescale_first_layer = args.rescale_first_layer
    force_balanced = args.force_balanced
    width = args.width
    function = args.function
    all_bias = args.all_bias
    optimizer = args.optimizer
    lr = args.lr

    paramname = f"N{datasetsize}_L{L}_r{r}_wd{weight_decay}_lr{lr}_epochs{epochs}"
    assert not (relu and last_linear), "Cannot have both relu and last_linear"

    # Set up logging.
    if not os.path.exists(f"log/{filename}"):
        os.makedirs(f"log/{filename}")
    logging.basicConfig(filename=f"log/{filename}/{paramname}.out", encoding='utf-8', level=logging.INFO)
    
    if optimizer == "gdm" or optimizer == "gd":
        logging.info(f"Using GD variant {optimizer}")
        batch_size = datasetsize
    else:
        logging.info("Using batches of size 64")
        batch_size = 64

    if function == "relu_multivariate_output" or function == "multivariate_linear":
        assert last_linear, "If using relu_multivariate_output or multivariate_linear, last_linear must be set to True"
        output_dim = 21
    else:
        output_dim = 1

    # Do the actual training.
    res = train_L_layers(filename,datasetsize,L,r,weight_decay=weight_decay,epochs=epochs,
                        scheduler=MultiStepLR, milestones=[epochs-100], gamma=0.1, verbose=True,std=std,
                        cuda_device=cuda_device, relu=relu, last_linear=last_linear,
                        force_balanced=force_balanced, rescale_first_layer=rescale_first_layer,
                        width=width, function=function, all_bias=all_bias, optimizer=optimizer,
                        batch_size=batch_size, lr=lr, output_dim=output_dim)
    model,trainmse,weightdecay,learningrate,testmse = res

    logging.info("received results")
    
    # Save results.
    np.save(f"results/{filename}/{paramname}testMSE",testmse.copy())
    np.save(f"results/{filename}/{paramname}trainMSEs",trainmse.clone().detach().cpu().numpy())
    np.save(f"results/{filename}/{paramname}weightdecays",weightdecay.clone().detach().cpu().numpy())
    np.save(f"results/{filename}/{paramname}learningrates",learningrate.clone().detach().cpu().numpy())
    torch.save(model.state_dict(), f"results/{filename}/{paramname}model.pt")
    
    logging.info("saved results")