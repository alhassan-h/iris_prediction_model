# Iris Species Prediction Model

A comprehensive machine learning pipeline for classifying Iris flower species, complete with exploratory data analysis, model training with cross-validation, and an interactive Flask web application for predictions.

![Iris Flowers](https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Iris_versicolor_3.jpg/320px-Iris_versicolor_3.jpg)

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [Exploratory Data Analysis](#exploratory-data-analysis)
  - [Model Training](#model-training)
  - [Running the Web Application](#running-the-web-application)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Deployment](#deployment)
- [Contributing](#contributing)
- [License](#license)

## Overview

This project implements a complete machine learning workflow for the famous Fisher's Iris dataset:

1. **Exploratory Data Analysis (EDA)**: Statistical summaries, visualizations, and correlation analysis
2. **Model Training**: Multiple classifier comparison with cross-validation and performance metrics
3. **Model Serialization**: Pickle-based model storage for deployment
4. **Web Application**: Interactive Flask app for real-time predictions

## Project Structure

```
iris_prediction_model/
├── Iris.csv                    # Dataset file
├── README.md                   # This file
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── eda/
│   │   └── iris_eda.py         # EDA script
│   │
│   ├── training/
│   │   └── train_model.py      # Model training pipeline
│   │
│   └── web_app/
│       ├── app.py              # Flask application
│       └── templates/
│           ├── base.html       # Base template
│           ├── index.html      # Home/prediction page
│           ├── about.html      # About page
│           └── error.html      # Error page
│
├── reports/
│   ├── figures/                # EDA visualizations
│   │   ├── statistical_summary.csv
│   │   ├── extended_statistics.csv
│   │   ├── correlation_matrix.csv
│   │   ├── outlier_summary.csv
│   │   ├── class_distribution.png
│   │   ├── feature_distributions.png
│   │   ├── boxplots_by_species.png
│   │   ├── violinplots_by_species.png
│   │   ├── correlation_heatmap.png
│   │   └── pairplot.png
│   │
│   └── test_metrics.json       # Model evaluation metrics
│
└── models/
    ├── iris_classifier.pkl     # Trained model (pickle)
    └── model_info.json         # Model metadata
```

## Features

### Exploratory Data Analysis
- Statistical summaries (mean, median, std, skewness, kurtosis)
- Class distribution analysis
- Feature distribution visualizations (histograms, KDE, box plots, violin plots)
- Correlation heatmap
- Pair plots for feature relationships
- Outlier detection using IQR method

### Model Training Pipeline
- Multiple classifier comparison (7 algorithms)
- 10-fold stratified cross-validation
- Feature scaling with StandardScaler
- Comprehensive performance metrics
- Model serialization with pickle

### Web Application
- Responsive design (Bootstrap 5)
- Interactive prediction form
- Real-time validation
- Visual probability display
- Error handling
- RESTful API endpoint

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd iris_prediction_model
   ```

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Exploratory Data Analysis

Run the EDA script to generate visualizations and statistical summaries:

```bash
python src/eda/iris_eda.py
```

**Output**: All visualizations and statistics will be saved to `reports/figures/`.

Generated files include:
- `statistical_summary.csv` - Basic descriptive statistics
- `correlation_matrix.csv` - Feature correlations
- `class_distribution.png` - Species distribution chart
- `feature_distributions.png` - Feature histograms by species
- `boxplots_by_species.png` - Box plots comparison
- `correlation_heatmap.png` - Correlation visualization
- `pairplot.png` - Feature pair relationships

### Model Training

Train and evaluate the classification model:

```bash
python src/training/train_model.py
```

**What this does**:
1. Loads and preprocesses the Iris dataset
2. Splits data into training (80%) and testing (20%) sets
3. Trains 7 different classifiers with 10-fold cross-validation
4. Selects the best model based on CV accuracy
5. Evaluates on the test set
6. Serializes the model using pickle
7. Saves metrics and model information

**Output**:
- `models/iris_classifier.pkl` - Trained model pipeline
- `models/model_info.json` - Model metadata
- `reports/test_metrics.json` - Performance metrics

### Running the Web Application

Start the Flask development server:

```bash
python src/web_app/app.py
```

The application will be available at: **http://localhost:5000**

#### Features:
- Enter sepal and petal measurements
- Click "Predict Species" for instant classification
- View confidence levels for each species
- Responsive design works on mobile and desktop

## API Documentation

### Prediction Endpoint

**URL**: `/predict`

**Method**: `POST`

**Content-Type**: `application/json`

**Request Body**:
```json
{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
```

**Response (Success)**:
```json
{
    "success": true,
    "prediction": "Iris-setosa",
    "probabilities": {
        "Iris-setosa": 0.95,
        "Iris-versicolor": 0.04,
        "Iris-virginica": 0.01
    },
    "input_features": {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }
}
```

**Response (Error)**:
```json
{
    "success": false,
    "error": "Invalid value for sepal_length: must be a number"
}
```

### Input Validation

The API validates all inputs:

| Feature | Min | Max |
|---------|-----|-----|
| Sepal Length | 4.0 | 8.0 cm |
| Sepal Width | 2.0 | 4.5 cm |
| Petal Length | 1.0 | 7.0 cm |
| Petal Width | 0.1 | 2.5 cm |

## Model Performance

Typical performance metrics (may vary slightly due to random state):

| Metric | Value |
|--------|-------|
| Accuracy | ~97-98% |
| Precision | ~97-98% |
| Recall | ~97-98% |
| F1-Score | ~97-98% |
| ROC-AUC | ~99%+ |

**Models Evaluated**:
1. Logistic Regression
2. Support Vector Machine (RBF kernel)
3. Random Forest
4. Gradient Boosting
5. K-Nearest Neighbors
6. Decision Tree
7. Naive Bayes

## Deployment

### Production Deployment

For production deployment, consider:

1. **Use a production WSGI server**:
   ```bash
   pip install gunicorn
   gunicorn -w 4 src.web_app.app:app
   ```

2. **Set environment variables**:
   ```bash
   export FLASK_ENV=production
   export FLASK_DEBUG=false
   ```

3. **Docker deployment** (optional):
   ```dockerfile
   FROM python:3.9-slim
   
   WORKDIR /app
   COPY . .
   RUN pip install -r requirements.txt
   
   EXPOSE 5000
   CMD ["gunicorn", "-w", "4", "src.web_app.app:app"]
   ```

### Model Updates

To retrain the model with new data:
1. Replace/update `Iris.csv` with your dataset
2. Run `python src/training/train_model.py`
3. The web app will automatically use the new model on restart

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -am 'Add new feature'`
4. Push to branch: `git push origin feature/new-feature`
5. Submit a Pull Request

## License

This project is open source and available under the MIT License.

## Acknowledgments

- [Fisher's Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
- [scikit-learn](https://scikit-learn.org/)
- [Flask](https://flask.palletsprojects.com/)
- [Bootstrap](https://getbootstrap.com/)

---

**Note**: The Iris dataset is a classic benchmark in machine learning. The model typically achieves 95-98% accuracy, which is excellent for this dataset. However, real-world applications may require more data and careful validation.
