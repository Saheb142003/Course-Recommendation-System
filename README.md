# 🎓 DHSM Course Recommendation System
> A High-Performance Hybrid Semantic Recommendation Engine with Feature Fusion, Truncated SVD, and FAISS.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B.svg?style=for-the-badge&logo=streamlit)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-1.8%2B-008080.svg?style=for-the-badge&logo=facebook)](https://github.com/facebookresearch/faiss)
[![SentenceTransformers](https://img.shields.io/badge/Sentence--Transformers-3.0%2B-7B68EE.svg?style=for-the-badge)](https://sbert.net/)

---

## 📌 Project Overview

This repository hosts the **DHSM Course Recommendation System**, a state-of-the-art, content-based recommendation system designed to provide semantic course recommendations based on search queries or specific course selections. 

By leveraging advanced deep learning transformers, statistical dimensionality reduction, and high-performance vector search, the engine achieves sub-millisecond retrieval times over thousands of courses.

---

## 🛠️ Architecture & Pipeline

The system is built on a robust multi-stage pipeline designed to transition raw tabular data into highly efficient search vectors:

```mermaid
graph TD
    A[Coursera.csv] --> B[1. Data Hygiene & Cleaning]
    B --> C[2. Text Enrichment & Slicing]
    C --> D[3. Multi-Field Embedding Generation]
    D -->|Title, Skills, Description| E[4. Weighted Feature Fusion]
    E --> F[5. Truncated SVD Compression]
    F --> G[6. L2 Normalization]
    G --> H[7. FAISS Index FlatIP Construction]
    H --> I[Streamlit Interface]
```

### 1. Data Hygiene & Cleaning
- **Raw Input Parsing:** Reads `Coursera.csv` and maps raw features into standardized schemas (`course_title`, `course_description`, `skills`, `difficulty`, `provider`, `url`).
- **Text Standardization:** Utilizes regex rules to strip HTML tags, remove URLs, and eliminate special characters while keeping structural delimiters.
- **Missing Value Strategy:** Fills missing fields cleanly to ensure sentence-embedding models are fed valid string inputs.

### 2. Multi-Field Semantic Embedding
To capture the full contextual meaning of a course, we encode three separate fields using the `all-MiniLM-L6-v2` transformer model (384-dimensional dense vectors):
- **Course Title:** Captures the domain of study.
- **Acquired Skills:** Represents targeted technical competencies.
- **Short Description:** Captures the structural learning objectives.

### 3. Weighted Feature Fusion & Compression
To prevent description length from drowning out title importance, the embeddings are combined using a weighted concatenation scheme:

$$\mathbf{X}_{\text{fused}} = \Big[ w_t \cdot \mathbf{E}_{\text{title}} \;\|\; w_s \cdot \mathbf{E}_{\text{skills}} \;\|\; w_d \cdot \mathbf{E}_{\text{desc}} \Big]$$

Where the empirical weights are:
- $w_t = 0.5$ (Title weight)
- $w_s = 0.2$ (Skills weight)
- $w_d = 0.3$ (Description weight)

To optimize speed and memory constraints, **Truncated SVD** compresses this high-dimensional space down to **256 dimensions**, retaining over 90% of the variance while accelerating similarity scoring.

### 4. Indexing & Vector Search
- Compressed embeddings are $L_2$ normalized to align cosine similarity with standard inner products ($IP$).
- A highly optimized **FAISS IndexFlatIP** is constructed for sub-millisecond retrieval of the top $K$ nearest neighbors.

---

## 📂 Project Directory Structure

```directory
MAJOR 2/
├── .gitignore               # Production-grade Git ignore patterns
├── README.md                # Comprehensive system documentation
├── Coursera.csv             # Raw Kaggle dataset containing course meta-information
├── streamlit_app.py         # Streamlit UI implementation
├── run_pipeline.py          # Unified pipeline script to train models and export indexes
├── requirements.txt         # Core dependency file
├── dhsm_model.ipynb         # Model development & UMAP visualization notebook
├── doxa.txt                 # Original scratch script with pipeline draft
├── course.docx              # Core project documentation report
├── MAJOR PROJECT 2.pdf      # Final report and project documentation (PDF format)
├── artifacts/               # Generated binary models and standardized outputs
│   ├── courses_metadata.csv # Sanitized tabular data
│   ├── svd_truncated.pkl    # Trained Truncated SVD model
│   ├── faiss_index.idx      # Compiled FAISS index
│   └── fused_emb.npy        # Fused vector embeddings
└── venv/                    # Local Python virtual environment
```

---

## ⚡ Setup & Installation

### 1. Clone & Navigate
Ensure you are in your project working directory:
```bash
cd "MAJOR 2"
```

### 2. Configure Virtual Environment
Create and activate a isolated python virtual environment:
```bash
# Create
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Windows CMD)
.\venv\Scripts\activate.bat

# Activate (macOS/Linux)
source venv/bin/activate
```

### 3. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Running the Engine

### Step 1: Execute the Pipeline
To clean the raw dataset, compute embeddings, run feature fusion, and build the FAISS vector index, run:
```bash
python run_pipeline.py
```
*Note: Generating SBERT embeddings might take 1–3 minutes depending on your system's hardware configurations.*

### Step 2: Start the Web App
Launch the interactive Streamlit user interface:
```bash
streamlit run streamlit_app.py
```
Open the provided local URL (typically `http://localhost:8501`) in your web browser.

---

## 🧪 Evaluation Metric

To objectively evaluate recommendation accuracy without explicit user rating logs, the system runs a **Proxy Precision@K** evaluation script:
- For a given course query, it extracts the target course's skills.
- It finds the top $K$ recommendations using FAISS.
- A **hit** is recorded if a recommended course shares one or more skills with the query course.
- **Precision@K** is defined as:

$$\text{Precision@K} = \frac{\sum_{i=1}^{K} \mathbb{I}(\text{skills}(r_i) \cap \text{skills}(q) \neq \emptyset)}{K}$$

This ensures recommendations are highly aligned with the specific competencies users want to acquire.
