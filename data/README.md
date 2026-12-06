
# Dataset Information

## Dataset
This project uses the handwritten Digits dataset provided by
scikit-learn.

## Dataset characteristics
- 1,797 total samples
- 8 x 8 grayscale handwritten digit images
- 10 target classes (digits 0 to 9)
- 64 flattened input features

## Preparation
The dataset is loaded using scikit-learn.
Pixel values are normalized from 0-16 to 0-1.

The data is divided into training and testing sets using
a stratified split.

## Federated client partitioning
Training samples are distributed among 10 simulated clients.

Two partition strategies are supported:
1. IID random partitioning
2. Non-IID label-skewed shard partitioning

The test dataset is kept separate from client training data.

## Reproducibility
The random seed is set to 42 for the initial experiments.

## Privacy and limitations
This is a local simulation. It demonstrates data locality
within the software architecture but does not establish
formal differential privacy or secure aggregation guarantees.
