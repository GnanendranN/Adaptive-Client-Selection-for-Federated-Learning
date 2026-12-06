
# Test Report

## 1. Introduction

This report describes the software testing and experimental evaluation performed for the Adaptive Client Selection for Resource-Efficient Federated Learning project.

Testing was conducted to verify the correctness of individual modules and the integration of the federated learning workflow.

## 2. Testing Environment

| Component | Details |
|---|---|
| Operating System | Windows |
| Programming Language | Python 3.12.10 |
| Deep Learning Framework | PyTorch |
| Machine Learning Library | Scikit-learn |
| Testing Framework | Pytest |
| Dataset | Scikit-learn Digits |
| Development Environment | Visual Studio Code |

## 3. Unit and Integration Testing

The project uses pytest to test data partitioning, client selection, model creation, aggregation, client training, evaluation, coordinator behavior, and integration.

### 3.1 Test Case Summary

| Test Module | Number of Tests |
|---|---:|
| test_aggregation.py | 6 |
| test_client.py | 8 |
| test_client_training.py | 6 |
| test_coordinator.py | 4 |
| test_data_partition.py | 9 |
| test_evaluation.py | 4 |
| test_integration.py | 1 |
| test_model.py | 3 |
| test_selection.py | 8 |
| **Total** | **49** |

### 3.2 Test Execution Result

The complete test suite was executed using:

```powershell
python -m pytest -v
```

Reported result:

**49 tests passed.**

This indicates that all 49 tests in the executed test suite passed.

## 4. Experimental Evaluation

The system was evaluated using two data partitioning approaches:

- IID partitioning
- Non-IID partitioning

Two client selection strategies were compared:

- Adaptive client selection
- Random client selection

Experiments were conducted using five random seeds: 42, 52, 62, 72, and 82.

This resulted in 20 experiment runs.

### 4.1 Five-Seed Accuracy Results

| Partition | Strategy | Mean Accuracy | Standard Deviation |
|---|---|---:|---:|
| IID | Adaptive | 49.78% | 13.91% |
| IID | Random | 52.83% | 11.55% |
| Non-IID | Adaptive | 20.72% | 5.27% |
| Non-IID | Random | 27.83% | 21.12% |

### 4.2 Five-Seed Loss Results

| Partition | Strategy | Mean Loss | Standard Deviation |
|---|---|---:|---:|
| IID | Adaptive | 2.1470 | 0.0137 |
| IID | Random | 2.1473 | 0.0148 |
| Non-IID | Adaptive | 2.4611 | 0.1490 |
| Non-IID | Random | 2.3363 | 0.2015 |

### 4.3 Interpretation

The five-seed results show that adaptive client selection did not achieve higher mean final accuracy than random selection in either partitioning condition.

For IID partitioning, the mean accuracy difference (adaptive minus random) was -3.06 percentage points.

For Non-IID partitioning, the mean accuracy difference was -7.11 percentage points.

The results also show substantial variation between random seeds, particularly for Non-IID random selection.

Therefore, these experiments do not establish that adaptive selection improves model accuracy. Further investigation and additional experiments would be needed to evaluate its effectiveness.

## 5. Generated Result Files

The experiments generated the following result files:

### Metrics

- `results/metrics/five_seed_individual_results.csv`
- `results/metrics/five_seed_summary.csv`
- `results/metrics/five_seed_adaptive_improvement.csv`

### Plots

- `results/plots/five_seed_accuracy_comparison.png`
- `results/plots/five_seed_loss_comparison.png`
- `results/plots/five_seed_accuracy_by_seed.png`

The plots show accuracy and loss comparisons across communication rounds and experiment seeds.

## 6. Limitations

- Experiments use a simulated federated learning environment on a single machine.
- Client compute and network profiles are simulated rather than measured from physical devices.
- The experiments do not represent deployment across real distributed devices.
- Differential privacy and secure aggregation are not implemented.
- Five random seeds provide a limited experimental sample.
- No formal statistical significance test was performed.

## 7. Conclusion

The software test suite completed successfully, with 49 passing tests.

The experimental evaluation compared adaptive and random client selection under IID and Non-IID data partitioning across five random seeds.

The observed results provide a basis for further investigation but do not demonstrate an accuracy advantage for adaptive client selection.
