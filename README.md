# Adaptive Client Selection for Resource-Efficient Federated Learning

## 1. Project Overview

This project implements a simulated Federated Learning (FL) system that compares adaptive client selection with random client selection under IID and Non-IID data distributions.

The adaptive selection strategy ranks clients using simulated resource characteristics, data availability, and participation history. Selected clients perform local model training, and their model updates are combined using Federated Averaging (FedAvg).

The project uses the Scikit-learn Digits dataset and PyTorch to demonstrate the federated learning workflow.

**Important:** This is a single-machine simulation. Client resource profiles are simulated and do not represent measurements from physical devices.

## 2. Objectives

- Implement a simulated federated learning environment.
- Distribute training data across multiple clients.
- Support IID and Non-IID data partitioning.
- Implement adaptive and random client selection strategies.
- Perform local client training and global model aggregation.
- Evaluate model accuracy and loss.
- Compare experimental results across multiple random seeds.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| PyTorch | Neural network and local training |
| Scikit-learn | Digits dataset |
| NumPy | Numerical operations |
| Pandas | Experiment results and CSV files |
| Matplotlib | Result visualization |
| PyYAML | Configuration management |
| Pytest | Unit and integration testing |

## 4. System Architecture

The project follows a centralized federated learning simulation workflow:

1. Load and preprocess the Digits dataset.
2. Split the dataset into training and testing sets.
3. Partition training data among 10 simulated clients.
4. Generate simulated client resource profiles.
5. Select 5 clients per communication round.
6. Train selected clients locally.
7. Aggregate local model updates using FedAvg.
8. Evaluate the updated global model.
9. Save experiment metrics and plots.

Architecture and workflow diagrams are available in `docs/diagrams/`.

## 5. Dataset

The project uses the Scikit-learn Digits dataset.

| Property | Value |
|---|---:|
| Training samples | 1,437 |
| Testing samples | 360 |
| Input features | 64 |
| Classes | 10 |
| Number of simulated clients | 10 |

Features are normalized, and the dataset is split using stratified sampling.

Two data distribution methods are implemented:

- **IID:** Training samples are distributed randomly among clients.
- **Non-IID:** Training samples are distributed using label-based shards.

## 6. Adaptive Client Selection

The adaptive selection strategy calculates a weighted score for each eligible client.

The scoring formula is:

**Selection Score = 0.30C + 0.30N + 0.20D + 0.20H**

Where:

- C = Compute capacity score
- N = Network score
- D = Data availability score
- H = Participation history score

The participation history score is calculated as:

**H = Reliability Ã— (1 âˆ’ Participation Rate)**

The system filters eligible clients and selects the highest-ranked clients according to their scores.

The random selection strategy selects clients randomly from the same eligible client pool.

## 7. Model and Training Configuration

The project uses a Multi-Layer Perceptron (MLP) classifier.

| Parameter | Value |
|---|---:|
| Input features | 64 |
| First hidden layer | 128 neurons |
| Second hidden layer | 64 neurons |
| Output classes | 10 |
| Activation | ReLU |
| Optimizer | SGD |
| Loss function | Cross Entropy |
| Learning rate | 0.01 |
| Batch size | 32 |
| Local epochs | 10 |
| Clients per round | 5 |
| Communication rounds | 10 |

The global model is updated using sample-weighted Federated Averaging.

## 8. Installation and Setup

### Prerequisites

- Python 3.12 or compatible Python version
- Git
- Visual Studio Code (recommended)

### Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Adaptive-Client-Selection-for-Resource-Efficient-Federated-Learning.git
cd Adaptive-Client-Selection-for-Resource-Efficient-Federated-Learning
```

Replace `YOUR-USERNAME` with your GitHub username.

### Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Running the Project

### Prepare the data

```powershell
python scripts/prepare_data.py
```

### Run adaptive selection with IID data

```powershell
python scripts/run_experiment.py --partition iid --strategy adaptive --seed 42
```

### Run random selection with IID data

```powershell
python scripts/run_experiment.py --partition iid --strategy random --seed 42
```

### Run adaptive selection with Non-IID data

```powershell
python scripts/run_experiment.py --partition non_iid --strategy adaptive --seed 42
```

### Run random selection with Non-IID data

```powershell
python scripts/run_experiment.py --partition non_iid --strategy random --seed 42
```

### Analyze experimental results

```powershell
python scripts/analyze_results.py
```

### Generate result plots

```powershell
python scripts/plot_experiment_results.py
```

## 10. Experimental Results

Twenty experiment runs were evaluated using five random seeds: 42, 52, 62, 72, and 82.

### Mean final accuracy

| Data Partition | Selection Strategy | Mean Accuracy | Standard Deviation |
|---|---|---:|---:|
| IID | Adaptive | 49.78% | 13.91% |
| IID | Random | 52.83% | 11.55% |
| Non-IID | Adaptive | 20.72% | 5.27% |
| Non-IID | Random | 27.83% | 21.12% |

### Mean final loss

| Data Partition | Selection Strategy | Mean Loss | Standard Deviation |
|---|---|---:|---:|
| IID | Adaptive | 2.1470 | 0.0137 |
| IID | Random | 2.1473 | 0.0148 |
| Non-IID | Adaptive | 2.4611 | 0.1490 |
| Non-IID | Random | 2.3363 | 0.2015 |

### Result interpretation

The five-seed experiment results show that adaptive selection did not achieve higher mean final accuracy than random selection in either partitioning condition.

The results demonstrate that performance varies across random seeds, particularly under Non-IID data partitioning.

Therefore, the current experiments do not establish an accuracy improvement from adaptive client selection.

### Generated plots

The following plots are generated by the analysis scripts:

- `results/plots/five_seed_accuracy_comparison.png`
- `results/plots/five_seed_loss_comparison.png`
- `results/plots/five_seed_accuracy_by_seed.png`

## 11. Testing

The project uses Pytest for unit and integration testing.

Run the complete test suite:

```powershell
python -m pytest -v
```

**Reported test result: 49 passed.**

Tests cover:

- Data partitioning
- Client selection
- Model creation
- Federated averaging
- Client training
- Model evaluation
- Coordinator functionality
- Client initialization
- End-to-end integration

## 12. Project Structure

The project is organized into separate directories to maintain modularity, readability, and ease of development. Each directory contains files responsible for a specific part of the federated learning system.

```text
Adaptive-Client-Selection-for-Resource-Efficient-Federated-Learning/
│
├── config/
│   └── config.yaml
│
├── data/
│   └── README.md
│
├── docs/
│   ├── methodology.md
│   ├── algorithms.md
│   ├── system_architecture.md
│   ├── test_report.md
│   └── diagrams/
│       ├── architecture.mmd
│       ├── use_case.mmd
│       ├── class_diagram.mmd
│       └── sequence_diagram.mmd
│
├── results/
│   ├── logs/
│   ├── metrics/
│   └── plots/
│
├── scripts/
│   ├── prepare_data.py
│   ├── run_experiment.py
│   ├── check_model_learning.py
│   ├── run_all_experiments.py
│   ├── analyze_results.py
│   └── plot_experiment_results.py
│
├── src/
│   └── federated_learning/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── data_partitioner.py
│       ├── model.py
│       ├── client.py
│       ├── client_profiler.py
│       ├── selection.py
│       ├── aggregation.py
│       ├── coordinator.py
│       ├── evaluation.py
│       └── experiment.py
│
├── tests/
│   ├── conftest.py
│   ├── test_data_partition.py
│   ├── test_selection.py
│   ├── test_model.py
│   ├── test_aggregation.py
│   ├── test_client_training.py
│   ├── test_evaluation.py
│   ├── test_coordinator.py
│   ├── test_client.py
│   └── test_integration.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Directory Description:**

- **config/** – Contains configuration settings for the federated learning experiments.
- **data/** – Contains information about the dataset used in the project.
- **docs/** – Contains project documentation, algorithms, methodology, test reports, and system diagrams.
- **results/** – Stores experiment logs, evaluation metrics, and generated graphs.
- **scripts/** – Contains Python scripts for data preparation, experiment execution, result analysis, and visualization.
- **src/federated_learning/** – Contains the core implementation of the federated learning system, including client management, client selection, model training, aggregation, and evaluation.
- **tests/** – Contains unit and integration tests used to verify the implementation.
- **requirements.txt** – Lists the Python libraries required to run the project.
- **.gitignore** – Specifies files and directories that should not be tracked by Git.
- **README.md** – Provides an overview of the project, installation instructions, execution steps, and results.

## 13. Limitations and Future Scope

### Current limitations

- The federated learning environment is simulated on a single machine.
- Client compute and network characteristics are simulated.
- The project does not use real distributed devices.
- Differential privacy is not implemented.
- Secure aggregation is not implemented.
- The experimental evaluation uses five random seeds and does not include formal statistical significance testing.

### Future improvements

- Test with real distributed client devices.
- Incorporate measured resource and network information.
- Investigate alternative adaptive client selection algorithms.
- Evaluate additional datasets and model architectures.
- Explore differential privacy and secure aggregation.
- Conduct more extensive statistical evaluations.

## 14. Conclusion

This project implements and evaluates an adaptive client selection approach within a simulated federated learning environment.

It supports IID and Non-IID data partitioning, local client training, adaptive and random selection, and FedAvg aggregation.

The implementation passed 49 reported unit and integration tests. Experimental results provide a baseline for further research into resource-aware client selection.

---

**Project:** Adaptive Client Selection for Resource-Efficient Federated Learning  
**Language:** Python  
**Framework:** PyTorch  
**Testing:** Pytest
