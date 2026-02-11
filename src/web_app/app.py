"""
Flask Web Application for Iris Species Prediction
=================================================
An interactive web application that predicts Iris species based on user-provided
feature values using a pre-trained machine learning model.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'iris_prediction_secret_key'

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "training" / "models"
MODEL_PATH = MODEL_DIR / "iris_classifier.pkl"

# Load the trained model
def load_model():
    """Load the pre-trained model from pickle file."""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_package = pickle.load(f)
        logger.info("Model loaded successfully")
        return model_package
    except FileNotFoundError:
        logger.error(f"Model file not found at {MODEL_PATH}")
        return None
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

# Global model variable
model_package = None

@app.route('/')
def index():
    """Render the main prediction page."""
    return render_template('index.html')

@app.route('/about')
def about():
    """Render the about page."""
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests.
    
    Expected JSON input:
    {
        "sepal_length": float,
        "sepal_width": float,
        "petal_length": float,
        "petal_width": float
    }
    """
    global model_package
    
    # Load model if not already loaded
    if model_package is None:
        model_package = load_model()
        if model_package is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please ensure the model has been trained first.'
            }), 500
    
    try:
        # Get input data from request
        data = request.get_json()
        
        if data is None:
            return jsonify({
                'success': False,
                'error': 'No input data provided'
            }), 400
        
        # Extract and validate features
        required_features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        features = []
        
        for feature in required_features:
            value = data.get(feature)
            
            # Validate feature exists
            if value is None:
                return jsonify({
                    'success': False,
                    'error': f'Missing required feature: {feature}'
                }), 400
            
            # Convert to float
            try:
                value = float(value)
            except (TypeError, ValueError):
                return jsonify({
                    'success': False,
                    'error': f'Invalid value for {feature}: must be a number'
                }), 400
            
            # Validate range (based on Iris dataset statistics)
            if feature == 'sepal_length':
                if not (4.0 <= value <= 8.0):
                    return jsonify({
                        'success': False,
                        'error': 'Sepal length must be between 4.0 and 8.0 cm'
                    }), 400
            elif feature == 'sepal_width':
                if not (2.0 <= value <= 4.5):
                    return jsonify({
                        'success': False,
                        'error': 'Sepal width must be between 2.0 and 4.5 cm'
                    }), 400
            elif feature == 'petal_length':
                if not (1.0 <= value <= 7.0):
                    return jsonify({
                        'success': False,
                        'error': 'Petal length must be between 1.0 and 7.0 cm'
                    }), 400
            elif feature == 'petal_width':
                if not (0.1 <= value <= 2.5):
                    return jsonify({
                        'success': False,
                        'error': 'Petal width must be between 0.1 and 2.5 cm'
                    }), 400
            
            features.append(value)
        
        # Make prediction
        features_array = np.array([features])
        pipeline = model_package['model']
        label_encoder = model_package['label_encoder']
        
        # Predict
        prediction = pipeline.predict(features_array)
        prediction_proba = pipeline.predict_proba(features_array)
        
        # Get prediction label
        predicted_species = label_encoder.inverse_transform(prediction)[0]
        
        # Get probability for each class
        class_names = label_encoder.classes_
        probabilities = {
            class_names[i]: float(prediction_proba[0][i])
            for i in range(len(class_names))
        }
        
        # Sort by probability
        sorted_probs = dict(sorted(probabilities.items(), key=lambda x: x[1], reverse=True))
        
        logger.info(f"Prediction: {predicted_species} with features {features}")
        
        return jsonify({
            'success': True,
            'prediction': predicted_species,
            'probabilities': sorted_probs,
            'input_features': {
                'sepal_length': features[0],
                'sepal_width': features[1],
                'petal_length': features[2],
                'petal_width': features[3]
            }
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': 'An error occurred during prediction. Please try again.'
        }), 500

@app.errorhandler(404)
def page_not_found(e):
    """Handle 404 errors."""
    return render_template('error.html', error_code=404, error_message='Page not found'), 404

@app.errorhandler(500)
def internal_server_error(e):
    """Handle 500 errors."""
    return render_template('error.html', error_code=500, error_message='Internal server error'), 500

@app.errorhandler(400)
def bad_request(e):
    """Handle 400 errors."""
    return render_template('error.html', error_code=400, error_message='Bad request'), 400

if __name__ == '__main__':
    # Load model at startup
    model_package = load_model()
    
    if model_package is None:
        logger.warning("Model not found. Please train the model first.")
        print("\nWARNING: Model file not found!")
        print(f"Expected location: {MODEL_PATH}")
        print("\nTo train the model, run:")
        print("  python src/training/train_model.py")
        print("\nStarting Flask app without model...")
    
    # Run the app
    print("\n" + "="*60)
    print("Iris Species Prediction Web Application")
    print("="*60)
    print("\nStarting Flask server...")
    print("Access the application at: http://localhost:5000")
    print("Press Ctrl+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
