# QuantumBaes - A Quantum-Hybrid AI for Deepfake Audio Detection


## Problem Statement
Modern deep learning models are incredibly powerful, but their size and computational cost often make them impractical for resource-constrained environments like smartphones. This project directly addresses this challenge by exploring the potential of quantum machine learning to create highly efficient, lightweight AI.

## Objective
Our primary goal is to demonstrate that a hybrid classical-quantum model can achieve comparable accuracy to a traditional deep learning model on a complex deepfake audio detection task, while requiring only a fraction of the trainable parameters. This research serves as a proof-of-concept for the future of on-device AI, where powerful models can run locally without constant reliance on cloud infrastructure.

This application provides a direct, side-by-side comparison, allowing users to see the tangible benefits of the quantum-hybrid approach in action.

## 🚀 Key Features

-   **Classical Baseline Model**: A standard Convolutional Neural Network (CNN) that establishes a benchmark for both performance and **parameter count**.
-   **Quantum-Hybrid Model**: A sophisticated model that replaces the parameter-heavy dense layers of a classical network with a compact quantum variational circuit, aiming for a drastic reduction in model size.
-   **Flask Backend API**: A robust Python backend that serves both trained models, handles complex audio preprocessing, and provides inference results via a RESTful API.
-   **React Frontend**: A modern, responsive user interface built with React, TypeScript, and ShadCN UI for uploading audio, running predictions, and visualizing results in real-time.
-   **Comparative Analysis**: A UI designed to directly compare the classical and quantum models on key metrics: prediction accuracy, processing time, and, most importantly, the **total number of trainable parameters**.
-   **Live Data Visualization**: Charts and graphs that display live model metrics, including a direct comparison of parameter counts, and visualize the training history fetched directly from the backend.

## 🛠️ Tech Stack

-   **Machine Learning & Quantum**: Python, PyTorch, PennyLane, Scikit-learn, Librosa, Pandas
-   **Backend**: Flask, PyYAML
-   **Frontend**: React, TypeScript, Vite, Tailwind CSS, ShadCN UI, Recharts
-   **Core Tools**: Git, Python `venv`

---

## ⚙️ Setup and Running Guide

Follow these steps to set up and run the entire project, from model training to the fully functional web application.

### Prerequisites

-   Python 3.12+
-   Node.js v18+
-   `pip` for Python package management

### Phase 1: Machine Learning Model Training

First, we will train the classical and quantum-hybrid models.

1.  **Navigate & Setup Virtual Environment**:
    Open a terminal and navigate to the model training directory.
    ```bash
    cd qt_model_training
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download Audio Data**:
    Place your audio dataset into the `qt_model_training/data/fake_audio/` directory. The structure should be:
    -   `data/fake_audio/Original_audios/` (contains real human speech `.wav` files)
    -   `data/fake_audio/Fake_audios/` (contains AI-generated `.wav` files)

4.  **Run Training Scripts**:
    Execute the training scripts in the following order. This will create the models, scalers, and results files.
    ```bash
    # Train the classical baseline model first
    python phase1_classical_baseline.py

    # Train the quantum-hybrid model
    python phase2_quantum_hybrid.py
    ```

5.  **Verify Output**:
    After the scripts finish, check that the following files have been created in the `qt_model_training/results/` directory:
    -   `classical_model.pth`
    -   `quantum_hybrid_model.pth`
    -   `scaler.pkl`
    -   `label_encoder.pkl`
    -   `classical_baseline.json` (with training history)
    -   `quantum_hybrid.json` (with training history)

### Phase 2: Backend API Setup

Next, set up the Flask server and provide it with the trained model artifacts.

1.  **Move Artifacts**:
    This is a crucial manual step. Copy the generated files from the training results to the backend directories:
    -   Copy `classical_model.pth`, `quantum_hybrid_model.pth`, `scaler.pkl`, and `label_encoder.pkl` from `qt_model_training/results/` into `backend/models/`.
    -   Create a `results` directory inside `backend` and copy `classical_baseline.json` and `quantum_hybrid.json` from `qt_model_training/results/` into `backend/results/`.

2.  **Navigate & Setup Virtual Environment**:
    In the same terminal (or a new one), navigate to the backend directory.
    ```bash
    cd ../backend  # From qt_model_training directory
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run Backend Server**:
    Start the Flask API server.
    ```bash
    python app.py
    ```
    Watch the terminal output to confirm that both models load successfully without errors. The server will run on `http://localhost:5000`.

### Phase 3: Frontend Setup

Finally, set up and run the React web application.

1.  **Navigate**:
    Open a **new terminal** and navigate to the project's root directory.

2.  **Install Dependencies**:
    ```bash
    npm install
    ```

3.  **Run Frontend Dev Server**:
    ```bash
    npm run dev
    ```
    The frontend will be accessible at the URL provided in the terminal, usually `http://localhost:8080`.

### Usage

Once all three phases are complete, open your web browser to the frontend URL (`http://localhost:8080`). You can now:
-   **Upload an audio file** (`.wav`, `.mp3`) to get predictions from both models.
-   **Click "Run Demo"** to test the system with a pre-generated silent audio clip.
-   **Re-run individual models** using the "Run" button on each model's panel.
-   **View training history** and model parameters in the visualization charts.
