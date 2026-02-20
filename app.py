"""
Flask Web Application and API
Provides endpoints for pathway prediction and data upload
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from data_preparation import DataPreparation
from data_collection import DataCollector
import os
from datetime import datetime

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Load trained model and preprocessors
MODEL_PATH = 'models/pathway_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
ENCODER_PATH = 'models/label_encoder.pkl'

model = None
scaler = None
label_encoder = None
feature_names = None
data_collector = None

def load_model_artifacts():
    """Load model and preprocessors"""
    global model, scaler, label_encoder, feature_names, data_collector
    
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("✓ Model loaded successfully")
    
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Scaler loaded successfully")
    
    if os.path.exists(ENCODER_PATH):
        with open(ENCODER_PATH, 'rb') as f:
            label_encoder = pickle.load(f)
        print("✓ Label encoder loaded successfully")
    
    prep = DataPreparation()
    prep.load_data()
    prep.prepare_features_and_target()
    feature_names = prep.X.columns.tolist()
    
    data_collector = DataCollector()

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_data():
    """Upload CSV file with student data"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are accepted'}), 400
        
        temp_path = os.path.join('uploads', f"temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        os.makedirs('uploads', exist_ok=True)
        file.save(temp_path)
        
        success, message, df = data_collector.upload_and_validate(temp_path)
        
        if success:
            data_collector.save_upload_metadata(file.filename, df)
            
            return jsonify({
                'success': True,
                'message': message,
                'data_summary': {
                    'total_students': len(df),
                    'total_columns': len(df.columns),
                    'class_distribution': df['recommended_track'].value_counts().to_dict()
                }
            }), 200
        else:
            return jsonify({'error': message}), 400
    
    except Exception as e:
        return jsonify({'error': f'Upload error: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict pathway for single student"""
    try:
        data = request.json
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        input_df = pd.DataFrame([data])
        
        missing_features = [f for f in feature_names if f not in data]
        if missing_features:
            return jsonify({
                'error': f'Missing features: {missing_features}'
            }), 400
        
        input_df = input_df[feature_names]
        input_scaled = scaler.transform(input_df)
        
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        pathway = label_encoder.inverse_transform([prediction])[0]
        
        response = {
            'recommended_pathway': pathway,
            'confidence': float(max(probabilities)),
            'probabilities': {
                label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Batch prediction for multiple students"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files accepted'}), 400
        
        df = pd.read_csv(file)
        
        is_valid, message = data_collector.validate_csv_structure(df)
        if not is_valid:
            return jsonify({'error': message}), 400
        
        predictions = []
        for idx, row in df.iterrows():
            student_data = row.to_dict()
            
            if any(pd.isna(v) for v in student_data.values()):
                continue
            
            try:
                input_df = pd.DataFrame([student_data])
                input_df = input_df[feature_names]
                input_scaled = scaler.transform(input_df)
                
                pred = model.predict(input_scaled)[0]
                proba = model.predict_proba(input_scaled)[0]
                pathway = label_encoder.inverse_transform([pred])[0]
                
                predictions.append({
                    'student_id': student_data.get('student_id', f'Student_{idx}'),
                    'predicted_pathway': pathway,
                    'confidence': float(max(proba))
                })
            except:
                continue
        
        return jsonify({
            'total_predictions': len(predictions),
            'predictions': predictions
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'encoder_loaded': label_encoder is not None,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get list of required features"""
    features_by_level = {}
    for level in ['s1', 's2', 's3']:
        features_by_level[level] = [f for f in feature_names if f'{level}_' in f]
    
    return jsonify({
        'total_features': len(feature_names),
        'features': feature_names,
        'features_by_level': features_by_level
    }), 200

if __name__ == '__main__':
    load_model_artifacts()
    app.run(debug=True, host='0.0.0.0', port=5000)