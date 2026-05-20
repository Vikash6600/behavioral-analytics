# Behavioral Analytics System

A machine learning-powered behavioral analytics system that detects social media addiction risks using behavioral patterns. It features a baseline KNN model and an improved XGBoost model for classification.

## Features

- **Dual-Model System**:
  - Baseline Model: K-Nearest Neighbors (KNN)
  - Improved Model: XGBoost Classifier
- **Real-time Predictions**: classification of addiction risk via API
- **Web Dashboard**: Interactive UI to train and test models
- **Rule-based Fusion**: Hybrid decision making logic
- **REST API**: Endpoints for integration and testing

## Prerequisites

- Python 3.9+
- pip (Python package manager)

## Installation Steps

1. **Unzip the project**
   Extract the contents of `behavioral-analytics.archive` to a folder.

2. **Open a terminal**
   Navigate to the extracted folder:
   ```bash
   cd behavioral-analytics
   ```

3. **Create a virtual environment (Optional but Recommended)**
   ```bash
   python -m venv .venv
   # Windows
   .\.venv\Scripts\activate
   # Mac/Linux
   source .venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. **Start the server**
   ```bash
   python app.py
   ```
   The server will start at `http://127.0.0.1:5000`

2. **Access the Dashboard**
   Open your browser and visit `http://127.0.0.1:5000` to interact with the system.

## Training the Models

If you want to retrain the models with fresh data:

1. **Generate Data (Optional)**
   The system comes with a pre-generated realistic dataset, but you can generate a new one:
   ```bash
   python generate_noisy_data.py
   ```

2. **Train Models**
   Run the training script to train both baseline and XGBoost models:
   ```bash
   python train_model.py
   ```

## Testing the API

To verify that the API is working correctly:
```bash
python test_api.py
```

## Project Structure

- `app.py`: Main Flask application server
- `analytics/`: Core machine learning logic and feature engineering
  - `simulator.py`: Data generation logic
  - `features.py`: Feature engineering pipeline
  - `baselines.py`: Baseline model implementations
  - `xgb_improved.py`: XGBoost model implementation
- `data/`: Contains the dataset (`social_media_data.csv`)
- `artifacts/`: Saved trained models and metadata
- `templates/`: HTML files for the web dashboard
- `static/`: CSS and Javascript assets

## License

This project is for educational and demonstration purposes.
