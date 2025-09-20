# Plan: Proving Quantum Advantage on a Pre-trained Model

This document outlines the step-by-step plan to demonstrate that quantum-inspired techniques can reduce the parameters of a pre-trained classical deepfake detection model while maintaining its accuracy.

---

## Phase 1: Establish the Classical Baseline

**Objective:** To create a clear, quantitative benchmark of the existing classical model's size and performance.

#### Tasks:
1.  **Load and Analyze Model:** Load the pre-trained TensorFlow/Keras model from the `pretrained_model` directory.
2.  **Count Parameters:** Programmatically inspect the model and record the total number of trainable parameters.
3.  **Benchmark Accuracy:** Run predictions on a standardized test dataset to confirm its baseline accuracy.

#### ⚠️ **Manual Intervention Required:**
*   **Acquiring Test Data:** You will need to provide a test dataset of real and deepfake audio files. This is the most critical manual step for the entire project. See the "Acquiring Sample Data" section below for suggestions.

---

## Phase 2: Design and Train the Quantum-Hybrid Model

**Objective:** To create a new, smaller model by replacing a classical layer with a quantum-inspired equivalent, and then train it to meet the performance of the original.

#### Tasks:
1.  **Identify Target Layer:** Analyze the classical model's architecture to find the most parameter-heavy layer, which is typically the final `Dense` (fully-connected) classification layer.
2.  **Design Quantum Circuit:** Design a Parameterized Quantum Circuit (PQC) using a library like TensorFlow Quantum or PennyLane. This circuit will be designed to have far fewer parameters than the classical layer it replaces.
3.  **Create Hybrid Model:** Construct a new `tf.keras.Model` that chains the initial layers of the classical model with the new PQC layer.
4.  **Train the Hybrid Model:** Re-train this new hybrid model on the same data used for the original model. This training will be a *simulation* of the quantum circuit on classical hardware.

#### ⚠️ **Manual Intervention Required:**
*   **Confirming Target Layer:** While the final dense layer is the most likely candidate, a manual review of the model summary (`model.summary()`) is needed to confirm the best layer to replace.
*   **Providing Training Data:** The same dataset used for testing will be needed here for training the hybrid model.

---

## Phase 3: Validate and Compare

**Objective:** To generate the final proof of the project's hypothesis by directly comparing the two models.

#### Tasks:
1.  **Count Hybrid Model Parameters:** Record the total number of trainable parameters in the new quantum-hybrid model.
2.  **Evaluate Hybrid Model Accuracy:** Measure the accuracy of the new model on the same test dataset used in Phase 1.
3.  **Present Comparison:** Create a clear summary table comparing the two models on parameter count and accuracy to highlight the parameter reduction and performance parity.

#### ⚠️ **Manual Intervention Required:**
*   This phase is fully automated, assuming the previous phases are complete.

---

## Phase 4: Simple Backend Integration

**Objective:** To create a simple backend that can serve either the classical or the quantum-hybrid model, allowing for a direct demonstration.

#### Tasks:
1.  **Save Both Models:** Save the final weights for both the classical and quantum-hybrid models into standardized formats (`models/classical.h5`, `models/quantum.h5`).
2.  **Build a Unified API:** Create a simple Flask or FastAPI web server.
3.  **Implement Model Switching:** Add a mechanism (e.g., a query parameter like `/predict?model=quantum`) that allows the backend to dynamically load and use the specified model for inference. The feature extraction logic will remain identical for both.

#### ⚠️ **Manual Intervention Required:**
*   **Confirm API Design:** You may want to confirm the final API endpoint design and the model switching mechanism.

---

## Acquiring Sample Data for Testing and Training

Based on the `pretrained_model/README.md`, the model was trained on a custom dataset called **`Comb4`**. Custom datasets are often not publicly released. The project overview also mentions the **`DEEP-VOICE`** dataset, which also appears to be private or part of a specific research toolchain.

**Recommendation:**

Your best course of action is to use a well-known, public benchmark dataset for deepfake audio detection.

*   **Primary Suggestion: ASVspoof Dataset**
    *   The **ASVspoof (Automatic Speaker Verification Spoofing and Countermeasures)** challenge datasets are the industry standard for this task. They contain a wide variety of real and synthetically generated speech.
    *   You can find information on accessing the latest version (like ASVspoof 2019 or 2021) through academic or research portals. A web search for "ASVspoof 2019 download" is a good starting point.

*   **Alternative:**
    *   Search for other public "deepfake audio datasets" on platforms like Kaggle or academic dataset repositories.

Using a public dataset will make your results more robust and easily verifiable.
