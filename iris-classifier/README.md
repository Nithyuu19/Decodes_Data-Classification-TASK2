# 🌸 Iris Classifier — Frontend + Backend (Node.js)

**Project 2: Data Classification Using AI**  
Iris Flower Dataset · K-Nearest Neighbors (KNN) · Node.js + Express + HTML/CSS/JS

---

## 📁 Project Structure

```
iris-classifier/
│
├── backend/
│   ├── server.js          ← Express API server (port 3001)
│   ├── knn.js             ← KNN classifier (pure JavaScript)
│   └── package.json       ← Node dependencies
│
├── frontend/
│   └── index.html         ← Full UI (served by backend)
│
└── README.md              ← This file
```

---

## ⚙️ Setup in VS Code

### Requirements
- **Node.js** v14 or higher → https://nodejs.org/

### Step 1 — Open the folder in VS Code
```
File → Open Folder → select "iris-classifier"
```

### Step 2 — Open the terminal
```
Terminal → New Terminal   (or Ctrl + ` )
```

### Step 3 — Install dependencies
```bash
cd backend
npm install
```

### Step 4 — Start the server
```bash
node server.js
```

You'll see:
```
🌸  Iris KNN Classifier — Server Starting...
✔  Model trained  | Best k = 5 | Accuracy = 100.00%
✔  Train: 120 samples | Test: 30 samples

🌐  Server running at http://localhost:3001
📊  Open http://localhost:3001 in your browser
```

### Step 5 — Open in browser
Go to: **http://localhost:3001**

---

## 🌐 API Endpoints

| Endpoint          | Method | Description                        |
|-------------------|--------|------------------------------------|
| `/api/dataset`    | GET    | Dataset overview, stats, preview   |
| `/api/eda`        | GET    | Scatter, histogram, box plot data  |
| `/api/training`   | GET    | k-scores, best k, scaler params    |
| `/api/evaluation` | GET    | Accuracy, confusion matrix, report |
| `/api/predict`    | POST   | Classify a new flower sample       |
| `/api/report`     | GET    | Download model_summary_report.txt  |

### Example: POST /api/predict
```json
// Request body:
{ "sepalLength": 5.1, "sepalWidth": 3.5, "petalLength": 1.4, "petalWidth": 0.2 }

// Response:
{ "prediction": "Setosa", "label": 0, "probabilities": [1.0, 0.0, 0.0] }
```

---

## 📊 Features (mirrors the original Python project)

| Step | Tab        | Description                                         |
|------|------------|-----------------------------------------------------|
| 2    | Dataset    | Load, preview 10 rows, statistics, correlation      |
| 3    | EDA Charts | Pie, scatter (sepal/petal), box plot, histogram, heatmap |
| 4–5  | Training   | Preprocessing, scaler, k-vs-accuracy chart          |
| 6–7  | Evaluation | Accuracy, confusion matrix, precision/recall/F1     |
| 8    | Predict    | Enter flower measurements → get prediction + probs  |
| 9    | Report     | View & download model_summary_report.txt            |

---

## 🧠 Algorithm

The KNN classifier is implemented in **pure JavaScript** (no Python, no ML libraries):

- `StandardScaler` — computes mean/std from training data, normalizes features
- `trainTestSplit` — 80/20 stratified split (deterministic)
- `knnPredict` — Euclidean distance to k nearest neighbors, majority vote
- `confusionMatrix` & `classificationReport` — evaluation metrics
- Finds best k by trying k = 1 to 15 on the test set

---

*No Python required. Runs entirely in Node.js.*
