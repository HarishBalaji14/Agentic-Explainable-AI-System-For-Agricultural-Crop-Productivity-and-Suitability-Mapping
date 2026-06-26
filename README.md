# 🌾 An Agentic Explainable AI System for Agricultural Crop Production Prediction and Suitability Mapping

## 🧭 Project Overview

This project is an **Integrated Agricultural AI Assistant** with an **agentic, explainable AI (XAI) architecture**, built using Streamlit. It combines traditional machine learning with multi-agent LLM workflows to deliver two powerful capabilities:

1. **Crop Production Analysis** — Autonomously predicts crop production using historical ICRISAT data and explains the results via an AI agent pipeline.
2. **Crop Suitability Mapping** — Predicts and visualizes district-wise crop suitability across Tamil Nadu using a trained Keras deep learning model and an interactive Folium map.

The system doesn't just predict — it **reasons, explains, and recommends**, making it a true agentic XAI application for agricultural decision-making.

---

## 🚀 Key Features

- **Agentic Workflow Architecture**: Uses `phi-agent` with `SqlWorkflowStorage` to orchestrate multi-step reasoning pipelines — a dedicated analysis agent and an explainer agent collaborate to produce final reports.
- **Multi-LLM Integration**: Supports **Google Gemini** (via `phi-agent` and direct `google-generativeai`) and **Groq's Llama-3.1-70B** for AI explanation generation.
- **Crop Production Prediction**: Trains a `RandomForestRegressor` per crop using ICRISAT averaged data, reports MAE and R², and surfaces key feature importances.
- **Crop Suitability Map**: Loads a pre-trained Keras model (`crop_recommendation_model_v3.h5`) to predict district-level crop suitability, rendered as an interactive Folium map with clustered markers.
- **Explainability Reports**: AI agents interpret model outputs (feature importance, predictions) and generate human-readable agricultural insights and safety/usage recommendations.
- **Session Persistence**: Workflow state persisted via SQLite (`combined_agri_workflows.db`) for seamless tab navigation.
- **Interactive UI**: Clean Streamlit interface with tabbed navigation, spinners, progress updates, and map interaction (hover tooltips, click popups, layer controls, legend).

---

## 🛠️ Technology Stack

| Layer | Tools |
|---|---|
| Frontend | Streamlit (Python), custom CSS |
| Machine Learning | Scikit-Learn (RandomForestRegressor), Keras/TensorFlow |
| Agentic Framework | phi-agent (Phidata), SqlWorkflowStorage (SQLite) |
| LLM Providers | Google Gemini (`gemini-1.5-flash-latest`), Groq (`llama-3.1-70b-versatile`) |
| Geospatial Visualization | Folium, MarkerCluster |
| Data Handling | Pandas, NumPy |
| Persistence | Joblib (model artifacts), SQLite (workflow state) |

---

## 🔄 Project Flow & Architecture

### 1. Crop Production Analysis (Tab 1)

```
User selects crop
        ↓
Load ICRISAT CSV → Derive crop columns (Area, Yield, Production)
        ↓
Train RandomForestRegressor (per crop, train/test split)
        ↓
Compute MAE, R², Feature Importances
        ↓
[phi-agent Workflow]
  ├── Analysis Agent (Groq Llama-3.1) → Interprets model metrics
  └── Explainer Agent (Gemini) → Generates actionable insights
        ↓
Display results + AI-generated explanation report
```

### 2. Crop Suitability Mapping (Tab 2)

```
User clicks "Generate Map"
        ↓
Load cleaned_merged_data.csv → feature extraction
        ↓
Load pre-trained Keras model (crop_recommendation_model_v3.h5)
        ↓
Predict suitability per district using [Temperature, Rainfall,
Fertilizer, Pesticides, Latitude, Longitude]
        ↓
Filter predictions by probability threshold (0.05)
        ↓
Plot interactive Folium map (Tamil Nadu, 36 districts)
        ↓
Gemini generates map interpretation & recommendations
```

---

## 📂 File Structure

```
├── Final_Code.py                        # Main Streamlit application
├── ICRISAT-Averaged-Data_Set_agent.csv  # Crop production dataset (ICRISAT)
├── cleaned_merged_data.csv             # District-level suitability dataset
├── crop_recommendation_model_v3.h5     # Pre-trained Keras suitability model
├── label_encoder_v3.pkl                # Label encoder for crop classes
├── scaler_v3.pkl                       # Feature scaler for suitability model
├── combined_agri_workflows.db          # SQLite workflow state (auto-created)
└── tamil_nadu_crop_map_generated.html  # Generated Folium map output
```

---

## 📦 Setup & Installation

### Prerequisites

- Python 3.8 or higher
- API Keys:
  - `GEMINI_API_KEY` — from [Google AI Studio](https://aistudio.google.com/)
  - `GROQ_API_KEY` — from [Groq Console](https://console.groq.com/)

### Installation

1. **Install required libraries:**

```bash
pip install streamlit pandas numpy folium joblib scikit-learn google-generativeai phidata python-dotenv
```

2. **Install TensorFlow** (required for Crop Suitability Map):

```bash
pip install tensorflow       # GPU (if CUDA available)
# OR
pip install tensorflow-cpu   # CPU only (recommended for most users)
```

3. **Set API Keys** — open `Final_Code.py` and update:

```python
GEMINI_API_KEY = "YOUR_ACTUAL_GEMINI_API_KEY"
GROQ_API_KEY   = "YOUR_ACTUAL_GROQ_API_KEY"
```

4. **Update file paths** in `Final_Code.py` to match your local setup:

```python
PRODUCTION_DATA_PATH    = r"path/to/ICRISAT-Averaged-Data_Set_agent.csv"
SUITABILITY_DATA_PATH   = r"path/to/cleaned_merged_data.csv"
MODEL_PATH_SUITABILITY  = r"path/to/crop_recommendation_model_v3.h5"
ENCODER_PATH_SUITABILITY = r"path/to/label_encoder_v3.pkl"
SCALER_PATH_SUITABILITY = r"path/to/scaler_v3.pkl"
```

### Running the Application

```bash
streamlit run Final_Code.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🖥️ Using the Application

### Tab 1 — Crop Production Analysis

1. Select a crop from the dropdown.
2. Click **"Analyze [Crop] Production"**.
3. Wait for the agentic workflow to complete (spinner + progress updates).
4. Review:
   - Model performance metrics (MAE, R²).
   - Top features influencing production.
   - Sample predicted vs. actual values.
   - AI-generated explanation report.

### Tab 2 — Crop Suitability Map

1. Click **"Generate Crop Suitability Map"**.
2. Wait for map generation.
3. Interact with the map:
   - **Pan/Zoom** across Tamil Nadu's 36 districts.
   - **Hover** over markers for brief tooltips.
   - **Click** markers for detailed suitability predictions per district.
   - Use the **layer control** (top-right) to toggle marker clusters.
   - Refer to the **legend** (bottom-left) for crop-to-color mapping.
4. Read the AI-generated map interpretation below.

---

## 🔧 Troubleshooting

| Error | Likely Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | Missing library | `pip install <module_name>` |
| `FileNotFoundError` | Wrong file path | Update paths in `Final_Code.py` |
| `Error configuring Gemini/Groq API` | Invalid API key | Check and update API keys |
| `TensorFlow/Keras not found` | TF not installed | `pip install tensorflow-cpu` |
| `Insufficient data` for a crop | Too few records in CSV | Select a different crop |
| `Prediction Failed` on map marker | Model inference error for district | Check terminal logs for details |
| Blank screen | Python startup error | Check terminal output for stack trace |

---