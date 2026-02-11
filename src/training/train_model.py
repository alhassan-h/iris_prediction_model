"""
Iris Classification Model Training Pipeline
===========================================
This script builds and trains a classification model for the Iris dataset with:
- Data preprocessing and feature scaling
- Multiple model comparison
- Cross-validation and performance metrics
- Model serialization using pickle
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

import warnings
warnings.filterwarnings('ignore')

# Configuration - Use absolute paths relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_PATH = PROJECT_ROOT / "Iris.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 10

def load_and_preprocess_data(file_path):
    """Load and preprocess the Iris dataset."""
    print("="*60)
    print("LOADING AND PREPROCESSING DATA")
    print("="*60)
    
    df = pd.read_csv(file_path)
    print(f"\nDataset shape: {df.shape}")
    
    # Drop unnecessary columns
    if 'Id' in df.columns:
        df = df.drop('Id', axis=1)
        print("Dropped 'Id' column")
    
    # Separate features and target
    X = df.drop('Species', axis=1)
    y = df['Species']
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"\nTarget classes: {y.unique()}")
    print(f"Class distribution:\n{y.value_counts()}")
    
    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"\nLabel encoding mapping:")
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"  {class_name} -> {i}")
    
    return X, y, y_encoded, label_encoder

def split_data(X, y_encoded, test_size, random_state):
    """Split data into training and testing sets."""
    print("\n" + "="*60)
    print("SPLITTING DATA")
    print("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y_encoded
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test

def create_models():
    """Create a dictionary of models to evaluate."""
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=RANDOM_STATE
        ),
        'Support Vector Machine': SVC(
            kernel='rbf', 
            probability=True,
            random_state=RANDOM_STATE
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, 
            random_state=RANDOM_STATE
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, 
            random_state=RANDOM_STATE
        ),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'Naive Bayes': GaussianNB()
    }
    
    return models

def evaluate_models_with_cv(models, X_train, y_train, cv_folds):
    """Evaluate models using cross-validation."""
    print("\n" + "="*60)
    print(f"CROSS-VALIDATION EVALUATION ({cv_folds}-FOLD)")
    print("="*60)
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    
    print("\nEvaluating models...")
    print("-" * 50)
    
    for name, model in models.items():
        # Perform cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        
        results[name] = {
            'mean_accuracy': cv_scores.mean(),
            'std_accuracy': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }
        
        print(f"\n{name}:")
        print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        print(f"  Individual fold scores: {[f'{s:.4f}' for s in cv_scores]}")
    
    return results

def train_final_model(models, X_train, y_train, best_model_name):
    """Train the best model on the full training set."""
    print("\n" + "="*60)
    print("TRAINING FINAL MODEL")
    print("="*60)
    
    best_model = models[best_model_name]
    
    # Create pipeline with scaler and model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', best_model)
    ])
    
    # Train the pipeline
    pipeline.fit(X_train, y_train)
    
    print(f"\nBest model: {best_model_name}")
    print("Pipeline created with StandardScaler + classifier")
    
    return pipeline

def evaluate_on_test_set(pipeline, X_test, y_test, label_encoder):
    """Evaluate the trained model on the test set."""
    print("\n" + "="*60)
    print("TEST SET EVALUATION")
    print("="*60)
    
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # ROC-AUC (one-vs-rest)
    roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
    
    print(f"\nPerformance Metrics:")
    print("-" * 40)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    # Classification report
    print(f"\nClassification Report:")
    print("-" * 40)
    class_names = label_encoder.classes_
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)
    
    # Confusion matrix
    print("Confusion Matrix:")
    print("-" * 40)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Classes: {class_names.tolist()}")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'predictions': y_pred.tolist(),
        'probabilities': y_pred_proba.tolist()
    }

def save_model(pipeline, label_encoder, model_name):
    """Save the trained model and label encoder using pickle."""
    print("\n" + "="*60)
    print("SERIALIZING MODEL")
    print("="*60)
    
    # Create model package
    model_package = {
        'model': pipeline,
        'label_encoder': label_encoder,
        'model_name': model_name,
        'feature_names': ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'],
        'training_date': datetime.now().isoformat(),
        'random_state': RANDOM_STATE
    }
    
    # Save with pickle
    model_path = MODEL_DIR / "iris_classifier.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    print(f"\nModel saved to: {model_path}")
    
    return model_path

def save_model_info(cv_results, test_metrics, best_model_name):
    """Save model information and metrics to JSON."""
    print("\n" + "="*60)
    print("SAVING MODEL INFORMATION")
    print("="*60)
    
    # Prepare data for JSON
    model_info = {
        'model_name': best_model_name,
        'training_date': datetime.now().isoformat(),
        'random_state': RANDOM_STATE,
        'test_size': TEST_SIZE,
        'cv_folds': CV_FOLDS,
        'cv_results': {
            name: {
                'mean_accuracy': res['mean_accuracy'],
                'std_accuracy': res['std_accuracy']
            }
            for name, res in cv_results.items()
        },
        'test_metrics': {
            'accuracy': test_metrics['accuracy'],
            'precision': test_metrics['precision'],
            'recall': test_metrics['recall'],
            'f1_score': test_metrics['f1_score'],
            'roc_auc': test_metrics['roc_auc']
        }
    }
    
    # Save to JSON
    info_path = MODEL_DIR / "model_info.json"
    with open(info_path, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print(f"Model info saved to: {info_path}")
    
    # Save detailed metrics
    metrics_path = REPORTS_DIR / "test_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    print(f"Test metrics saved to: {metrics_path}")

def print_summary(cv_results, test_metrics, best_model_name):
    """Print final summary."""
    print("\n" + "="*60)
    print("MODEL TRAINING SUMMARY")
    print("="*60)
    
    print(f"\nBest Model: {best_model_name}")
    
    print(f"\nCross-Validation Results:")
    print("-" * 50)
    for name, res in sorted(cv_results.items(), key=lambda x: x[1]['mean_accuracy'], reverse=True):
        print(f"  {name}: {res['mean_accuracy']:.4f} (+/- {res['std_accuracy']*2:.4f})")
    
    print(f"\nTest Set Performance:")
    print("-" * 50)
    print(f"  Accuracy:  {test_metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    
    print(f"\nOutput Files:")
    print("-" * 50)
    print(f"  - models/iris_classifier.pkl")
    print(f"  - models/model_info.json")
    print(f"  - reports/test_metrics.json")

def main():
    """Main function to run the model training pipeline."""
    print("\n" + "="*60)
    print("IRIS CLASSIFICATION MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Load and preprocess data
    X, y, y_encoded, label_encoder = load_and_preprocess_data(DATA_PATH)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(
        X, y_encoded, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE
    )
    
    # Create models
    models = create_models()
    
    # Evaluate models with cross-validation
    cv_results = evaluate_models_with_cv(models, X_train, y_train, CV_FOLDS)
    
    # Find best model
    best_model_name = max(cv_results, key=lambda x: cv_results[x]['mean_accuracy'])
    print(f"\n*** Best Model (by CV Accuracy): {best_model_name} ***")
    
    # Train final model
    pipeline = train_final_model(models, X_train, y_train, best_model_name)
    
    # Evaluate on test set
    test_metrics = evaluate_on_test_set(pipeline, X_test, y_test, label_encoder)
    
    # Save model
    model_path = save_model(pipeline, label_encoder, best_model_name)
    
    # Save model info
    save_model_info(cv_results, test_metrics, best_model_name)
    
    # Print summary
    print_summary(cv_results, test_metrics, best_model_name)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    
    return pipeline, label_encoder, test_metrics

if __name__ == "__main__":
    main()
