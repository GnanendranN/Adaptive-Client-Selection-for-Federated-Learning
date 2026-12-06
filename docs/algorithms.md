
# Algorithms Used in the Project

## 1. Overview

This document describes the main algorithms implemented in the Adaptive Client Selection for Resource-Efficient Federated Learning project.

The system uses simulated federated clients, resource-aware client selection, local model training, and Federated Averaging (FedAvg).

## 2. Algorithm 1: Dataset Partitioning

**Purpose:** Distribute training samples among simulated federated clients.

**Input:**
- Training dataset
- Number of clients (10)
- Partitioning strategy (IID or Non-IID)

**Procedure:**

1. Load and preprocess the Digits dataset.
2. Extract training features and labels.
3. Set the number of simulated clients to 10.
4. If IID partitioning is selected, randomly shuffle the sample indices and distribute them among clients.
5. If Non-IID partitioning is selected, sort samples according to their labels and divide them into label-based shards.
6. Assign the shards to clients.
7. Validate that every training sample is assigned exactly once.

**Output:** Local datasets for all simulated clients.

## 3. Algorithm 2: Client Profiling

**Purpose:** Generate resource profiles for simulated clients.

**Input:**
- Federated client list
- Random seed

**Procedure:**

1. Initialize the random number generator.
2. Iterate through all clients.
3. Generate simulated compute capacity.
4. Generate simulated network bandwidth.
5. Assign availability and reliability values.
6. Record the number of local training samples.
7. Store the generated profile for each client.

**Output:** A collection of simulated client resource profiles.

**Note:** The generated resource characteristics are synthetic and are not measured from actual hardware.

## 4. Algorithm 3: Adaptive Client Selection

**Purpose:** Select eligible clients based on resource characteristics, data availability, and participation history.

**Input:**
- Client resource profiles
- Selection weights
- Number of clients required per round (5)
- Participation counts
- Completed communication rounds

**Selection score:**

Score(i) = 0.30C(i) + 0.30N(i) + 0.20D(i) + 0.20H(i)

Where:

- C(i) = Normalized compute capacity.
- N(i) = Normalized network bandwidth.
- D(i) = Normalized data availability.
- H(i) = Reliability adjusted by participation history.

The history score is:

H(i) = R(i) × (1 - P(i))

Where:

- R(i) = Client reliability.
- P(i) = Participation count divided by completed communication rounds.

**Procedure:**

1. Receive all client resource profiles.
2. Check client availability and minimum resource requirements.
3. Exclude clients that do not satisfy the eligibility conditions.
4. Calculate normalized resource scores for eligible clients.
5. Calculate participation-history scores.
6. Calculate the final weighted score.
7. Sort eligible clients in descending score order.
8. Select the five highest-scoring clients.
9. Update participation counts after the selected clients complete the round.

**Output:** Selected clients for the current communication round.

## 5. Algorithm 4: Random Client Selection

**Purpose:** Provide a baseline strategy for comparison with adaptive selection.

**Input:**
- Eligible client list
- Number of clients required per round (5)
- Random number generator

**Procedure:**

1. Obtain the eligible client list.
2. Check that enough eligible clients are available.
3. Randomly select five clients without replacement.
4. Return the selected clients.

**Output:** Randomly selected eligible clients.

Both adaptive and random strategies use the same eligibility requirements to ensure a fairer comparison of selection strategies.

## 6. Algorithm 5: Local Model Training

**Purpose:** Train a local copy of the global model using each selected client's private local dataset.

**Input:**
- Global model
- Client's local dataset
- Learning rate
- Batch size
- Number of local epochs

**Procedure:**

1. Create a copy of the global model.
2. Set the copied model to training mode.
3. Initialize the Stochastic Gradient Descent optimizer.
4. Initialize Cross-Entropy Loss.
5. Divide the local dataset into batches.
6. Perform forward propagation.
7. Calculate the loss.
8. Perform backpropagation.
9. Update model parameters using the optimizer.
10. Repeat for the configured local epochs.
11. Calculate local training metrics.
12. Return the updated model parameters and training metrics.

**Output:**
- Updated local model parameters.
- Number of local samples.
- Average training loss.
- Training accuracy.

## 7. Algorithm 6: Federated Averaging (FedAvg)

**Purpose:** Combine model parameters received from selected clients into a global model.

**Input:**
- Local model parameters from selected clients
- Number of local samples at each client

**Aggregation formula:**

w_global = Σ (n_k / n) × w_k

Where:

- w_global = Global model parameters.
- w_k = Local model parameters from client k.
- n_k = Number of samples at client k.
- n = Total samples across selected clients.

**Procedure:**

1. Receive local model parameters from selected clients.
2. Validate that the parameter structures are compatible.
3. Calculate the total number of samples across selected clients.
4. Calculate each client's aggregation weight.
5. Multiply each client's model parameters by its aggregation weight.
6. Sum the weighted parameters.
7. Store the resulting parameters in the global model.

**Output:** Updated global model.

## 8. Algorithm 7: Global Model Evaluation

**Purpose:** Evaluate the updated global model after each communication round.

**Input:**
- Updated global model
- Held-out test dataset

**Procedure:**

1. Set the global model to evaluation mode.
2. Disable gradient calculations.
3. Process the test dataset in batches.
4. Calculate prediction loss.
5. Calculate the number of correct predictions.
6. Calculate overall test accuracy.
7. Record the test loss and accuracy.

**Output:** Global model test accuracy and test loss.

## 9. Complete Federated Learning Workflow

The coordinator combines the above algorithms into the following workflow:

1. Load and preprocess the dataset.
2. Partition the training data among clients.
3. Initialize the global model.
4. Generate client resource profiles.
5. Repeat for each communication round:
   - Identify eligible clients.
   - Select clients using adaptive or random selection.
   - Send the current global model to selected clients.
   - Perform local training.
   - Receive local model parameters.
   - Aggregate parameters using FedAvg.
   - Evaluate the updated global model.
   - Record round metrics.
6. Save experiment logs and results.
7. Analyze and visualize experimental performance.

## 10. Summary

The implemented algorithms provide a complete simulated federated learning workflow. The adaptive selection mechanism considers resource characteristics and participation history, while random selection provides a baseline for comparison.

The system evaluates both strategies under IID and Non-IID data partitioning to study their behavior across different experimental conditions.
