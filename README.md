# GMAR: Gradient-Manipulated Adaptive Router for Industrial Quality Prediction

## Introduction

This repository is the official implementation of "GMAR: Gradient-Manipulated Adaptive Router for Industrial Quality Prediction".


**Abstract**:

> The precise prediction of quality using multivariate soft sensors is increasingly vital for improving industrial manufacturing efficiencies. However, the application of parameter-sharing in these systems  presents two substantial challenges: (1) catastrophic interference, where indiscriminate parameter sharing across divergent objectives undermines overall performance; (2) seesaw optimization, where conflicting gradients prioritize one objective at the expense of others, leading to imbalanced optimization. To handle these challenges, we introduce the Gradient-Manipulated Adaptive Router (GMAR) framework, designed to handling these specific issues. For the issue (1), we develop an Adaptive Objective Routing (AOR) module, which integrates objective-specific and objective-shared experts through residual gating networks, facilitating objective-aware parameter sharing and thus mitigating catastrophic interference. For the issue (2), we propose a Gradient Manipulating (GMP) module, which employs a strategy to eliminates conflicting gradient components, achieving balanced optimization across objectives and thereby handling seesaw optimization. Our empirical studies on the EPP dataset, originating from erythromycin production processes, confirm that the GMAR framework provides enhanced predictive accuracy and a more balanced optimization approach.


## Requirements

- Python 3.8 or higher
- [PyTorch](https://pytorch.org/) 1.8.0 or higher
- NumPy
- scikit-learn
- pandas
- argparse
- logging



## Data Acquisition
The data will be daily updated after peer review process. Now we have provided a open-sourced industrial data SRU for debugging.



## Usage

The main script to run the DeepFilter model is `main.py`. You can configure various hyperparameters and settings through command-line arguments.

### Command-Line Arguments

Simple run:

```bash
python main.py --help
```


### Example Usage

To train the model on a specific dataset with custom hyperparameters:

```bash
python main.py --data SRU --model aor --seed 2024 --task moe
```

### Logs and Outputs

The output information will be logged into `output/<data>_<model>_<seed>_<task>` directory, which contains:

- Configurations: `config.yaml`
- Model checkpoint: `model.pt`
- Training loss per epoch: `train.yaml`
- Validation metrics per epoch: `eval.yaml`
- Best validation metrics: `eval_best.yaml`
- Test metrics after training: `test.yaml`

## License

[MIT License](LICENSE)
