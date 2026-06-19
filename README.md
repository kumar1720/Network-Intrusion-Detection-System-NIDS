# 🔒 Network Intrusion Detection System (NIDS)

An end-to-end Machine Learning pipeline and interactive Streamlit web application designed to detect network intrusion attacks using the **NSL-KDD dataset**. The system utilizes an ensemble voting classifier composed of 5 optimized ML models (Logistic Regression, Random Forest, XGBoost, K-Nearest Neighbors, and Isolation Forest) to maximize detection recall and accuracy.

---

## 🚀 Key Features

*   **11-Phase Machine Learning Pipeline**: Fully documented data preprocessing, exploratory data analysis (EDA), class imbalance handling, feature selection, Optuna hyperparameter optimization, and model evaluation.
*   **Ensemble Modeling**: Combines predictions from both supervised and unsupervised models using a majority vote consensus mechanism to deliver high-confidence connection analysis.
*   **Zero-Day Anomaly Detection**: Integrates an unsupervised **Isolation Forest** model trained only on normal traffic to detect novel (zero-day) attack types that are absent from the training set.
*   **Interactive Web Dashboard**: Streamlit-based web application allowing users to input connection features (duration, protocol, flags, source/destination bytes) and view real-time intrusion analysis with model confidence.

---

## 🛠️ Project Architecture

```mermaid
flowchart TD
    A[User Input / Connection Packet] --> B[Streamlit Web App Input Form]
    B --> C[Standardization & Encoding]
    C --> D[Model Inference Engine]
    subgraph Models [Trained ML Models]
        D1[Logistic Regression]
        D2[Random Forest]
        D3[XGBoost]
        D4[K-Nearest Neighbors]
        D5[Isolation Forest]
    end
    D --> D1 & D2 & D3 & D4 & D5
    D1 & D2 & D3 & D4 & D5 --> E[Ensemble Voting Engine]
    E --> F{Attack Vote >= 50%?}
    F -->|Yes| G[🚨 ATTACK DETECTED]
    F -->|No| H[✅ NORMAL CONNECTION]
```

---

## 📁 Repository Structure

```
.
├── Dataset/                  # NSL-KDD Dataset files (KDDTrain+, KDDTest+)
├── models/                   # Serialized pickle files for trained models
│   ├── scaler.pkl            # Fitted StandardScaler
│   ├── feature_columns.json  # Feature definitions & lists
│   ├── lr_model.pkl          # Logistic Regression model
│   ├── knn_model.pkl         # K-Nearest Neighbors model
│   ├── rf_model.pkl          # Random Forest model
│   ├── xgb_model.pkl         # XGBoost Classifier
│   └── iso_forest_model.pkl  # Isolation Forest model
├── Pipeline.ipynb            # Interactive development notebook
├── app.py                    # Streamlit web application
├── README.md                 # Project documentation
└── .gitignore                # Git ignore configuration
```

---

## 💻 Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.9+** installed on your system.

### 2. Clone and Setup Environment
Navigate to the project root directory and create a virtual environment:

```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate  # On Windows, use: venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

*(Note: If `requirements.txt` is not present, install the core libraries manually)*:
```bash
pip install streamlit pandas numpy joblib scikit-learn xgboost optuna matplotlib seaborn openpyxl
```

---

## 🎮 Running the Application

### Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501` to view the interactive dashboard.

### Run the Experimentation Notebook
```bash
jupyter notebook Pipeline.ipynb
```

---

## 📤 Pushing to GitHub

To push this codebase to a new repository on your GitHub account, run the following commands in your terminal:

```bash
# Initialize git repository
git init

# Add all files to staging (except ignored ones)
git add .

# Create initial commit
git commit -m "Initial commit: NIDS pipeline and Streamlit app"

# Rename branch to main
git branch -M main

# Link your local repository to your remote GitHub repository
# (Replace USERNAME and REPO-NAME with your GitHub details)
git remote add origin https://github.com/USERNAME/REPO-NAME.git

# Push changes to GitHub
git push -u origin main
```

> [!TIP]
> Make sure to create a repository named `REPO-NAME` on GitHub before running the `git remote add` command!
