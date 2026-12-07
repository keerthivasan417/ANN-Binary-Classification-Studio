# ANN Binary Classification Studio

### *Interactive Binary Classification & Neural Network Analysis Platform (`make_moons`)*

An interactive full-stack AI and deep learning web platform for exploring non-linear binary classification on Scikit-learn's `make_moons` dataset using **TensorFlow/Keras**, **FastAPI**, and **React + TypeScript**.

Repository: [https://github.com/keerthivasan417/ANN-Binary-Classification-Studio](https://github.com/keerthivasan417/ANN-Binary-Classification-Studio)

---

## Project Overview

**ANN Binary Classification Studio** provides an end-to-end interactive workspace to synthesize non-linear 2D moon-shaped datasets, inspect neural network layer topology, train a multi-layer perceptron in real time, evaluate decision boundaries and ROC/AUC metrics, test point predictions, and trace forward propagation math step by step.

---

## Features (7 Core Studio Modules)

1. **Overview Dashboard:** Executive KPI cards (Accuracy, Precision, Recall, F1-Score, Total Samples), Model Health status, and recent experiment history.
2. **Data Explorer:** Synthesize `make_moons` datasets with configurable sample count and Gaussian noise ($0.05 - 0.50$), interactive Plotly scatter manifold, class balance meters, feature statistics, and CSV export.
3. **ANN Architecture Studio:** Interactive 5-layer computational graph with animated signal propagation, layer inspection, parameter counts, and activation details.
4. **Model Training Center:** Configurable training panel with epochs ($10 - 150$), learning rate ($0.001 - 0.05$), mini-batch size, early stopping patience, live progress polling, and Recharts loss/accuracy curves.
5. **Model Evaluation Center:** Confusion Matrix ($2 \times 2$), Scikit-learn Classification Report, ROC Curve with AUC score, 2D continuous Decision Boundary contour map, and JSON report export.
6. **Prediction Playground:** Sub-millisecond $(X_1, X_2)$ coordinate inference with preset frontier points, probability certainty meters, and decision boundary margin calculation.
7. **Model Explainability:** Step-by-step forward propagation math tracer ($z = Wx + b$, $a = \text{ReLU}(z)$ / $\sigma(z)$), neuron firing heatmaps, and binary cross-entropy loss breakdown.

---

## Technology Stack

### Backend
- **Framework:** FastAPI, Uvicorn, Pydantic v2
- **Machine Learning & Data:** TensorFlow / Keras, Scikit-learn, NumPy, Pandas
- **Testing:** Pytest, HTTPX

### Frontend
- **Core:** React 19, TypeScript, Vite
- **Styling & Animation:** Tailwind CSS, Framer Motion, Lucide React
- **Visualizations:** Plotly.js (`react-plotly.js`), Recharts

---

## Architecture

### System Architecture

```text
+---------------------------------------+
|       Client Browser (React + Vite)   |
|  TypeScript, Tailwind CSS, Recharts,  |
|    Plotly.js, Framer Motion, Lucide   |
+---------------------------------------+
                    |
          REST API (/api proxy)
                    v
+---------------------------------------+
|         FastAPI Backend Server        |
|     Pydantic Schemas & API Routers    |
+---------------------------------------+
       /            |            \
      v             v             v
+------------+ +------------+ +---------------+
|Data Service| |Model Service| |Explain Service|
|(make_moons)| |(TF / Keras) | |(Forward Prop  |
|Scikit-learn| |     ANN     | | & Math Trace) |
+------------+ +------------+ +---------------+
```

### ANN Topology & Specifications

- **Input Layer:** 2 neurons (Feature coordinates $X_1, X_2$)
- **Hidden Layer 1:** 16 neurons with **ReLU** activation — 48 parameters
- **Hidden Layer 2:** 32 neurons with **ReLU** activation — 544 parameters
- **Hidden Layer 3:** 16 neurons with **ReLU** activation — 528 parameters
- **Output Layer:** 1 neuron with **Sigmoid** activation — 17 parameters
- **Total Parameters:** **1,137** (100% trainable)
- **Loss Function:** Binary Cross-Entropy
- **Optimizer:** Adam (default learning rate: `0.01`)

> **Note on Runtime Artifacts:** On startup, the backend automatically generates `backend/datasets/current_moons_dataset.csv` and trains/saves a baseline model (`backend/models/ann_moons_model.keras`) if they are not already present.

---

## Installation Instructions

### Prerequisites
- **Python:** 3.10+ (tested on Python 3.12.10)
- **Node.js & npm:** Node.js 18+ (tested on Node.js 24.12.0 & npm 11.6.2)
- **Git:** 2.x

### 1. Clone the Repository

```bash
git clone https://github.com/keerthivasan417/ANN-Binary-Classification-Studio.git
cd ANN-Binary-Classification-Studio
```

### 2. Backend Setup

#### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### macOS / Linux (Bash)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

---

## Running the Application

Run the backend and frontend in two separate terminals.

### Terminal 1 — Start Backend (FastAPI + Uvicorn)

#### Windows (PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
$env:PYTHONPATH = "."
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

#### macOS / Linux (Bash)
```bash
source venv/bin/activate
PYTHONPATH=. uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- **Backend API:** `http://127.0.0.1:8000`
- **Health Check:** `http://127.0.0.1:8000/api/health`
- **Swagger Docs:** `http://127.0.0.1:8000/docs`

### Terminal 2 — Start Frontend (Vite Dev Server)

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **[http://127.0.0.1:5173](http://127.0.0.1:5173)** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Running Tests

From the project root with the virtual environment activated:

#### Windows (PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
$env:PYTHONPATH = "."
python -m pytest tests/ -v
```

#### macOS / Linux (Bash)
```bash
source venv/bin/activate
PYTHONPATH=. pytest tests/ -v
```

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and service verification |
| `GET` | `/api/model/overview` | Summary KPI metrics, health status, and recent experiment |
| `POST` | `/api/dataset/generate` | Synthesize new `make_moons` dataset with custom noise |
| `GET` | `/api/dataset/current` | Retrieve current dataset preview, scatter points, and statistics |
| `GET` | `/api/dataset/download` | Export current dataset as CSV |
| `GET` | `/api/model/architecture` | 5-layer topological specifications, parameter counts, and shapes |
| `POST` | `/api/train` | Execute backpropagation training cycle with early stopping |
| `GET` | `/api/train/status` | Live polling for epoch progress and training state |
| `GET` | `/api/model/experiments` | List persistent experiment history registry |
| `GET` | `/api/evaluate` | Compute confusion matrix, ROC curve, and decision boundary grid |
| `GET` | `/api/evaluate/report/download` | Export evaluation report as JSON |
| `POST` | `/api/predict` | Compute raw probability, predicted class, and boundary margin for $(X_1, X_2)$ |
| `POST` | `/api/explain` | Step-by-step forward propagation trace and mathematical breakdown |

---

## Screenshots

> Add screenshots of your running application to `docs/screenshots/` and update the links below.

| Module | Preview |
| :--- | :--- |
| **Overview Dashboard** | `![Overview Dashboard](docs/screenshots/overview.png)` |
| **Data Explorer** | `![Data Explorer](docs/screenshots/data-explorer.png)` |
| **ANN Architecture Studio** | `![ANN Architecture Studio](docs/screenshots/architecture.png)` |
| **Model Training Center** | `![Model Training Center](docs/screenshots/training.png)` |
| **Model Evaluation Center** | `![Model Evaluation Center](docs/screenshots/evaluation.png)` |
| **Prediction Playground** | `![Prediction Playground](docs/screenshots/playground.png)` |
| **Model Explainability** | `![Model Explainability](docs/screenshots/explainability.png)` |

---

## Attribution & License

- **Original Project & Author:** Based on [ANN-Binary-Classification-Using-make_moons](https://github.com/vishal-cse185/ANN-Binary-Classification-Using-make_moons) by **vishal-cse185**.
- **License Notice:** The original repository does not include a `LICENSE` file. Please retain original author attribution and respect copyright terms before public redistribution.
