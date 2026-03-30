import numpy as np
import torch
from torch import nn
from scipy.stats import ortho_group
import time
from torch.optim.lr_scheduler import MultiStepLR
import logging
import argparse
import os
from torchvision import datasets, transforms

from utils import (
    expected_f_norm_squared,
    add_weight_decay,
    weight_decay_val,
    Llayers_mnist as Llayers,
)

# Make sure to only use a single cpu core
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["NUMEXPR_NUM_THREADS"] = "1" 
os.environ["OMP_NUM_THREADS"] = "1"
os.environ['OPENBLAS_NUM_THREADS'] = '1'
torch.set_num_threads(1)

def train(train_loader, model, loss_fn, optimizer, device):
    """
    Train one epoch.
    """
    for _, (X, y) in enumerate(train_loader):
        # Compute prediction and loss
        X, y = X.to(device), y.to(device)  # Move to device
        output = model(X)
        loss = loss_fn(output, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def test(test_loader, model, loss_fn, device):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)  # Move to device
            output = model(data)
            test_loss += loss_fn(output, target).item()  * data.size(0)  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    # Return test loss and accuracy
    return test_loss, 100. * correct / len(test_loader.dataset)

def train_L_layers(filename,L,weight_decay,epochs=30_100,lr=1e-4,
                   trainsize=2**18,testsize=2**10,d=784,funcseed=1,datagenseed=0,
                   initseed=2,batch_size=64,width=1000,verbose=False,
                   no_wd_last_how_many_epochs=100,std=0,
                   scheduler=None, cuda_device=0, relu=False,
                   rescale_first_layer=False, last_linear=False,
                   force_balanced=False, function='relu', all_bias=False,
                   optimizer="adam", **schedulerkwargs):
    starttime = time.time()
    paramname = f"L{L}_wd{weight_decay}_lr{lr}"

    # Check whether CUDA is available. Use CPU if not.
    if not torch.cuda.is_available():
        logging.info("CUDA is not available. Using CPU instead")
        device = torch.device("cpu")
    else:
        logging.info("CUDA is available")
        device = torch.device(f"cuda:{cuda_device}")
    logging.info(f"{paramname}: device is {device}")

    # Set up data.
    logging.info(f"{paramname}: setting up data")


    loss_fn = nn.NLLLoss()

    # Use a standard MNIST normalization.
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
    
    os.makedirs('data', exist_ok=True)

    dataset1 = datasets.MNIST('data', train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST('data', train=False,
                       transform=transform)
    
    train_dataloader = torch.utils.data.DataLoader(dataset1, batch_size=batch_size, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(dataset2, batch_size=1000)

    # Initialize model.
    torch.manual_seed(initseed)  # Set seed for initialization.

    # Set up model and move to device.
    model = Llayers(L,d,width,classes=10,last_linear=last_linear, relu=relu, all_bias=all_bias, use_logging=True)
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
            # Move to the next layer.
            layer_index += 1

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
        trainloss = torch.zeros(epochs,device=device)
        traincorrect = torch.zeros(epochs,device=device)
        weightdecay = torch.zeros(epochs,device=device)
        learningrate = torch.zeros(epochs,device=device)
    if verbose:
        printfreq = 1
    if verbose:
        logging.info("Time: {:.1f} Starting to Train".format(
            time.time()-starttime
        ))
    if scheduler is not None:
        scheduler = scheduler(optimizer,**schedulerkwargs)
    flag = False

    for t in range(epochs):

        if t % 5 == 0:
            model_filename = f"resultsMNIST/{filename}/{paramname}_epochs{t}model.pt"
            torch.save(model.state_dict(), model_filename)

        train(train_dataloader, model, loss_fn, optimizer, device)

        with torch.no_grad():
            # Record current NLL, weight-decay value, and learning rate.
            trainloss[t], traincorrect[t] = test(train_dataloader, model, loss_fn, device)
            for param in model.parameters():
                weightdecay[t] += weight_decay_val(paramlist)
            if scheduler is not None:
                learningrate[t] = scheduler.optimizer.param_groups[0]['lr']

            # Report loss every few epochs.
            if verbose:
                if t % printfreq == 0:
                    logging.info("Time: {:.1f} Epoch: {} Train Loss:{:.6e} Train Correct:{:.6e} Weight Decay:{:.6e}".format(
                        time.time()-starttime,
                        t,
                        trainloss[t],
                        traincorrect[t],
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
        
        testloss, testcorrect = test(test_dataloader, model, loss_fn, device)
        if verbose:
            logging.info("Time: {:.1f} Test NLL:{:.6e} Train NLL:{:.6e} Test Correct:{:.6e} Train Correct: {:.6e} Weight Decay:{:.6e}".format(
                time.time()-starttime,
                testloss,
                trainloss[t],
                testcorrect,
                traincorrect[t],
                weightdecay[t]
            ))

    if verbose:
        logging.info(f"{paramname}: trained in {time.time()-starttime} seconds")
    return model,trainloss,traincorrect,weightdecay,learningrate,testloss,traincorrect

if __name__ == "__main__":
    # Parse args.
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", type=str, help = "name of file")
    parser.add_argument("--L", type=int, help = "number of layers")
    parser.add_argument("--weight_decay", type=float, help = "regularization parameter")
    parser.add_argument("--epochs", type=int, help = "number of epochs to train for")
    parser.add_argument("--cuda", type=int, help = "Cuda device to use")
    parser.add_argument("--relu", action='store_true', help = "Use ReLU layers throughout the network")
    parser.add_argument("--rescale_first_layer", action='store_true', help = "Rescale the first layer weights")
    parser.add_argument("--force_balanced", action='store_true', help = "Force the weights to be balanced at initialization")
    parser.add_argument("--width", type=int, default=1000, help = "Width of the layers in the network")
    parser.add_argument("--all_bias", action='store_true', help = "Use bias terms in all layers")
    parser.add_argument("--optimizer", type=str, default="adam", help = "Optimizer to use. Options are adam or sgd")
    parser.add_argument("--lr", type=float, default=1e-4, help = "Learning rate for the optimizer")

    args = parser.parse_args()

    # Set args.
    L = args.L
    weight_decay = args.weight_decay
    epochs = args.epochs
    filename = args.filename
    cuda_device = args.cuda
    relu = args.relu
    rescale_first_layer = args.rescale_first_layer
    force_balanced = args.force_balanced
    width = args.width
    all_bias = args.all_bias
    optimizer = args.optimizer
    lr = args.lr

    paramname = f"L{L}_wd{weight_decay}_lr{lr}_epochs{epochs}"

    # Set up logging.

    if not os.path.exists(f"logMNIST/{filename}"):
        os.makedirs(f"logMNIST/{filename}")
    logging.basicConfig(filename=f"logMNIST/{filename}/{paramname}.out", encoding='utf-8', level=logging.INFO)
    
    if optimizer == "gdm" or optimizer == "gd":
        logging.info(f"Using GD variant {optimizer}")
        batch_size = 60000
    else:
        logging.info("Using batches of size 64")
        batch_size = 64



    # Do the actual training.
    res = train_L_layers(filename,L,weight_decay=weight_decay,epochs=epochs,
                        scheduler=MultiStepLR, milestones=[epochs-5], gamma=0.1, verbose=True,
                        cuda_device=cuda_device, relu=relu,
                        force_balanced=force_balanced, rescale_first_layer=rescale_first_layer,
                        width=width, all_bias=all_bias, optimizer=optimizer,
                        batch_size=batch_size, lr=lr, no_wd_last_how_many_epochs=5)
    model,trainloss,traincorrect,weightdecay,learningrate,testloss,testcorrect = res

    logging.info("received results")
    
    # Save results.
    np.save(f"resultsMNIST/{filename}/{paramname}testlosses",testloss)
    np.save(f"resultsMNIST/{filename}/{paramname}testcorrect",testcorrect.cpu())
    np.save(f"resultsMNIST/{filename}/{paramname}trainlosses",trainloss.cpu())
    np.save(f"resultsMNIST/{filename}/{paramname}traincorrects",traincorrect.cpu())
    np.save(f"resultsMNIST/{filename}/{paramname}weightdecays",weightdecay.cpu())
    np.save(f"resultsMNIST/{filename}/{paramname}learningrates",learningrate.cpu())
    torch.save(model.state_dict(), f"resultsMNIST/{filename}/{paramname}model.pt")

    logging.info("saved results")