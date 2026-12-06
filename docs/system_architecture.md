
# System Architecture

## 1. Introduction

The Adaptive Client Selection for Resource-Efficient Federated Learning project uses a centralized federated learning architecture.

A central coordinator manages simulated clients, performs client selection, distributes the global model, collects locally trained model parameters, and updates the global model through Federated Averaging (FedAvg).

The system is implemented in Python using PyTorch and Scikit-learn. All clients are simulated on a single machine.

## 2. Architectural Overview

The system consists of the following main components:

1. Dataset Loader
2. Data Partitioner
3. Federated Clients
4. Client Profiler
5. Client Selection Module
6. Federated Coordinator
7. Local Training Module
8. Aggregation Module
9. Evaluation Module
10. Experiment and Results Module

## 3. Component Descriptions

### 3.1 Dataset Loader

The dataset loader obtains the Scikit-learn Digits dataset and prepares the training and testing data.

Its responsibilities include:
- Loading the dataset.
- Normalizing input features.
- Separating training and testing samples.
- Returning features and labels.

### 3.2 Data Partitioner

The data partitioner distributes training samples among the simulated clients.

It supports:
- IID partitioning.
- Non-IID partitioning using label-based shards.

### 3.3 Federated Clients

Each client represents an independent participant in the simulated federated learning environment.

Each client:
- Stores its local training dataset.
- Provides batches of local data.
- Performs local model training.
- Returns updated model parameters and training metrics.

### 3.4 Client Profiler

The client profiler generates simulated resource information for each client.

The profile includes:
- Compute capacity.
- Network bandwidth.
- Availability.
- Reliability.
- Number of local samples.

### 3.5 Client Selection Module

The selection module supports two strategies:

**Adaptive selection:** Calculates weighted client scores using compute capacity, network bandwidth, data availability, and participation history.

**Random selection:** Randomly selects clients from the eligible client pool.

Both strategies use the same eligibility requirements.

### 3.6 Federated Coordinator

The coordinator controls the communication rounds and manages the overall training workflow.

Its responsibilities include:
- Initializing the global model.
- Maintaining client participation history.
- Selecting clients.
- Coordinating local training.
- Collecting model updates.
- Triggering aggregation.
- Evaluating the global model.

### 3.7 Local Training Module

Selected clients receive a copy of the current global model and train it using their own local data.

The implementation uses a Multi-Layer Perceptron, Stochastic Gradient Descent, and Cross-Entropy Loss.

### 3.8 Aggregation Module

The aggregation module implements Federated Averaging.

It combines local model parameters using the number of local training samples as aggregation weights.

### 3.9 Evaluation Module

The evaluation module measures the performance of the updated global model using the held-out testing dataset.

It calculates:
- Test accuracy.
- Test loss.

### 3.10 Experiment and Results Module

The experiment module executes experiments using different combinations of partitioning and selection strategies.

It records experiment metrics, logs, and visualizations for later analysis.

## 4. System Workflow

The overall system follows this sequence:

1. Load and preprocess the Digits dataset.
2. Partition the training data among simulated clients.
3. Create the global model.
4. Generate simulated client resource profiles.
5. Start a communication round.
6. Identify eligible clients.
7. Select clients using the configured strategy.
8. Distribute the current global model.
9. Perform local training on selected clients.
10. Collect local model parameters.
11. Aggregate parameters using FedAvg.
12. Evaluate the updated global model.
13. Record the results.
14. Repeat until the configured communication rounds are completed.
15. Save experiment outputs.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Deep learning framework | PyTorch |
| Dataset | Scikit-learn Digits |
| Data processing | NumPy |
| Result analysis | Pandas |
| Visualization | Matplotlib |
| Testing | Pytest |
| Development environment | Visual Studio Code |
| Version control | Git and GitHub |

## 6. Architectural Characteristics

### Centralized Coordination

A central coordinator manages the training process and global model.

### Local Data Storage

Each simulated client retains its local dataset during training. The system exchanges model parameters rather than transferring client training datasets to the coordinator.

### Resource-Aware Selection

The adaptive strategy uses simulated resource characteristics and participation history to rank eligible clients.

### Modular Design

The implementation separates dataset processing, client management, selection, training, aggregation, evaluation, and experiment execution into different Python modules.

### Reproducibility

Random seeds are used in dataset preparation, client profiling, and experiments to support repeatable evaluation.

## 7. Implementation Limitations

The architecture is a single-machine simulation and does not establish communication between physically separate devices.

Resource characteristics are synthetically generated rather than measured from real hardware.

The current implementation does not provide formal differential privacy or secure aggregation.

## 8. Conclusion

The architecture provides a modular environment for evaluating adaptive client selection in simulated federated learning.

It supports comparisons between adaptive and random selection under IID and Non-IID data distributions using a centralized coordinator and sample-weighted model aggregation.
