# GMAR: Gradient-Manipulated Adaptive Router for Industrial Quality Prediction

## Introduction

This repository is the official implementation of "GMAR: Gradient-Manipulated Adaptive Router for Industrial Quality Prediction".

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
