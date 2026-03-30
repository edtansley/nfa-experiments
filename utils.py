import logging
import numpy as np
import torch
from scipy.linalg import fractional_matrix_power
from torch import nn

def add_weight_decay(model, weight_decay, skip_list=()):
    """
    Apply weight decay to weights only (not biases).
    """
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def weight_decay_val(paramlist):
    """
    Compute the value of the weight decay term after an epoch.
    """
    sum = 0.
    for weight in paramlist[1]['params']:
        with torch.no_grad():
            sum += (weight**2).sum()
    return sum.item()

def expected_f_norm_squared(degree_in, degree_out):
    """Return the expected squared Frobenius norm under the initialization model."""
    return (degree_out/degree_in) * ((1/5) + (degree_in +  degree_out - 2)/9) 

def Llayers_synthetic(L,d,width,last_linear=False, relu=False, all_bias=False, output_dim=1, use_logging=False):
    """
    Build an L-layer model with optional ReLU and bias configurations. For Synthetic data
    """

    if L < 2:
        raise ValueError("L must be at least 2")
    if all_bias:
        if use_logging: logging.info("Biases are used in all layers")

    # Linear stack with optional final ReLU before output.
    if not relu:
        if L == 2:
            linear_layers = [nn.Linear(d,width,bias=True)]
        if L > 2:
            linear_layers = [nn.Linear(d,width,bias=all_bias)]
            for l in range(L-3):
                linear_layers.append(nn.Linear(width,width,bias=all_bias))
            # If the output layer is linear, keep the penultimate layer bias-free.
            if last_linear:
                linear_layers.append(nn.Linear(width,width,bias=False))
            else:
                linear_layers.append(nn.Linear(width,width,bias=True))

        last_layer = nn.Linear(width,output_dim)

        if last_linear:
            layers = linear_layers + [last_layer]
            if use_logging: logging.info("Initial layers are linear, last is also linear")
        else:
            layers = linear_layers + [nn.ReLU(),last_layer]
            if use_logging: logging.info("Initial layers are linear, last is ReLU")
        return nn.Sequential(*layers)
    
    # ReLU stack throughout hidden layers.
    else:
        if last_linear:
            raise ValueError("Cannot have both relu and last_linear")
        if L == 2:
            layers = [nn.Linear(d, width, bias=True), nn.ReLU()]
        else:
            layers = [nn.Linear(d, width, bias=all_bias), nn.ReLU()]
            for l in range(L - 3):
                layers.append(nn.Linear(width,width,bias=all_bias))
                layers.append(nn.ReLU())
            # This hidden layer keeps bias regardless of global bias configuration.
            layers.append(nn.Linear(width, width, bias=True))
            layers.append(nn.ReLU())

        last_layer = nn.Linear(width, output_dim)
        layers.append(last_layer)
        if use_logging: logging.info("Layers are all ReLU")
        return nn.Sequential(*layers)

def Llayers_mnist(L,d,width, classes, last_linear=False, relu=False, all_bias=False, use_logging=False):
    """
    Build an L-layer model with optional ReLU and bias configurations.
    """

    if L < 2:
        raise ValueError("L must be at least 2")
    if all_bias:
        if use_logging: logging.info("Biases are used in all layers")

    # In this case, we have linear layers with the potential exception of the last layer
    if not relu:
        if L == 2:
            linear_layers = [nn.Flatten(),  nn.Linear(d,width,bias=True)]
        if L > 2:
            linear_layers = [nn.Flatten(),  nn.Linear(d,width,bias=all_bias)]
            for l in range(L-3):
                linear_layers.append(nn.Linear(width,width,bias=all_bias))
            # This layer should have a bias term regardless of whether the remaining network does
            linear_layers.append(nn.Linear(width,width,bias=True))

        layers = linear_layers + [nn.ReLU()]

        # Add the last layer and softmax
        last_layer = nn.Linear(width, classes)
        logsoftmax = nn.LogSoftmax(dim=1)
        layers.append(last_layer)
        layers.append(logsoftmax)
        if use_logging: logging.info("Layers are all linear except for final ReLU")
        return nn.Sequential(*layers)
    
    # In this case, we have ReLU layers throughout the network
    else:
        if last_linear:
            raise ValueError("Cannot have both relu and last_linear")
        if L == 2:
            layers = [nn.Flatten(),  nn.Linear(d, width, bias=True), nn.ReLU()]
        else:
            layers = [nn.Flatten(),  nn.Linear(d, width, bias=all_bias), nn.ReLU()]
            for l in range(L - 3):
                layers.append(nn.Linear(width,width,bias=all_bias))
                layers.append(nn.ReLU())
            # This layer should have a bias term regardless of whether the remaining network does
            layers.append(nn.Linear(width, width, bias=True))
            layers.append(nn.ReLU())

        # Add the last layer and softmax
        last_layer = nn.Linear(width, classes)
        logsoftmax = nn.LogSoftmax(dim=1)
        layers.append(last_layer)
        layers.append(logsoftmax)

        if use_logging: logging.info("Layers are all ReLU")
        return nn.Sequential(*layers)
    
def get_JtJ_of_layer_output_linear_section(row, layers_to_use, uses_flatten=False):
    """Compute J^T J from the linear section up to `layers_to_use`."""

    # Slice up to the desired layer index.
    if uses_flatten:
        assert type(row["Model"][0]) is nn.Flatten, "First layer should be flatten"
        submodel = row["Model"][1:layers_to_use+1]
    else:
        submodel = row["Model"][:layers_to_use]
    weight_product = submodel[0].weight.data.cpu().numpy().astype(np.float64)
    for layer in submodel[1:]:
        weight_product = layer.weight.data.cpu().numpy().astype(np.float64) @ weight_product

    # `weight_product` is now the effective Jacobian from input to layer output.

    JtJ = weight_product.T @ weight_product

    return JtJ

def get_cosine_similarity_with_JtJ_power(row, JtJ_to_use, one_over_alpha, uses_flatten=False):

    # Raise JtJ to a fractional power after normalization.
    JtJ_norm = np.linalg.norm(JtJ_to_use)
    # Correlation is undefined if JtJ norm is zero or NaN.
    if JtJ_norm == 0 or np.isnan(JtJ_norm):
        return np.nan
    
    JtJ_normalised = JtJ_to_use / np.linalg.norm(JtJ_to_use)

    # Compute fractional power on CPU.
    JtJ_power = (fractional_matrix_power(JtJ_normalised, 1/one_over_alpha)).flatten()

    # Build and normalize W^T W from first-layer weights.
    if uses_flatten:
        assert type(row['Model'][0]) is nn.Flatten, "First layer should be flatten"
        first_layer_index = 1
    else:
        first_layer_index = 0

    first_layer_weights = row['Model'][first_layer_index].weight.data.cpu().numpy().astype(np.float64)
    WtW = (first_layer_weights.T @ first_layer_weights).flatten()
    WtW_normalised = (WtW / np.linalg.norm(WtW)).flatten()

    # Return cosine similarity; renormalize since matrix powers do not preserve norm.
    return np.dot(WtW_normalised, JtJ_power) / ( np.linalg.norm(WtW_normalised) * np.linalg.norm(JtJ_power))