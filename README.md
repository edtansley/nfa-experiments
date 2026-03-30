# About

This folder contains code to accompany the paper "On the Neural Feature Ansatz for Deep Neural Networks". It contains the scripts used to run the synthetic data and MNIST experiments, process cosine-similarity metrics, and produce plots/tables for the paper.

The code for the synthetic data generation is based upon code provided by [1], as is the architecture and training procedure for deep linear networks with a single ReLU layer.

## Files and Roles

### Experiment launchers
- `run_all_synthetic.py`: launches synthetic data experiments by spawning many `run_job_synthetic.py` processes.
- `run_all_mnist.py`: launches MNIST experiments by spawning many `run_job_mnist.py` processes.

### Single-job training scripts
- `run_job_synthetic.py`: trains one synthetic model configuration and saves metrics/checkpoints.
- `run_job_mnist.py`: trains one MNIST model configuration and saves metrics/checkpoints.

### Processing scripts
- `process_cosine_similarities_synthetic.py`: computes cosine similarities (for $\alpha = 1/(L-1)$) over training for synthetic data runs.
- `process_cosine_similarities_end_of_training.py`: computes end-of-training cosine summaries for synthetic data runs.
- `process_cosine_similarities_mnist.py`: computes cosine similarities over training for MNIST runs.

### Plot/table scripts
- `produce_cosine_similarity_plots_over_training.py`: plots cosine similarity (for $\alpha = 1/(L-1)$) against number of epochs epochs.
- `produce_cosine_similarity_plots_vs_scaled_alpha_end_of_training.py`: plots cosine similarity vs scaled $\alpha$ at end of training.
- `produce_appendix_tables.py`: creates appendix tables (LaTeX).
- `produce_figure_1.py`: generates Figure 1 visualizations.

### Utility functions
- `utils.py`: shared functions used across scripts.

## Typical Workflow

Run commands from this directory:

1. Launch training jobs
	- `python run_all_synthetic.py`
	- `python run_all_mnist.py`

2. Process saved results
	- `python process_cosine_similarities_synthetic.py`
	- `python process_cosine_similarities_end_of_training.py`
	- `python process_cosine_similarities_mnist.py`

3. Produce plots/tables from processed results
	- `python produce_cosine_similarity_plots_over_training.py`
	- `python produce_cosine_similarity_plots_vs_scaled_alpha_end_of_training.py`
	- `python produce_appendix_tables.py`
	- `python produce_figure_1.py`

## Default Input/Output Locations

### Raw experiment outputs
- Synthetic data training outputs: `results/`
- MNIST training outputs: `resultsMNIST/`
- Synthetic data logs: `log/`
- MNIST logs: `logMNIST/`

### Processed results
- Synthetic over-training cosine similarities: `processed_results/cosine_similarities_during_training/`
- Synthetic end-of-training cosine similarities: `processed_results/cosine_similarities_end_of_training/`
- MNIST cosine data: `processed_resultsMNIST/cosine_similarities_during_training/`

### Figures and tables
- Main plots: under `plots/` and `plotsMNIST/` (depending on script settings)
- Figure 1 outputs: `plots/figure1/`
- Appendix tables: `tables/`

## Notes

- $L$ denotes total network depth used in experiment naming and saved filenames. **For networks with $L$ layers, the initial linear part has $L-1$** layers.
- Paths are relative to the current working directory, so run scripts from this folder.
- The code for the syntetic data generation is based upon the code provided from Parkinson et al., 2023. The architecture and training procesdure for the networks is also based upon that code.

[1] S. Parkinson, G. Ongie, and R. Willett, ‘ReLU Neural Networks with Linear Layers Are Biased towards Single- and Multi-index Models’, SIAM Journal on Mathematics of Data Science, Jul. 2025, doi: [10.1137/24M1672158](https://doi.org/10.1137/24M1672158).