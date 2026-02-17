"""
Prediction script for defect severity
"""
import pandas as pd
import joblib
import json
import sys

def load_model(model_path, features_path):
    """Load trained model and feature columns"""
    model = joblib.load(model_path)
    with open(features_path, 'r') as f:
        feature_columns = json.load(f)
    return model, feature_columns

def prepare_input(data_dict, feature_columns):
    """Prepare input data for prediction"""
    # Create DataFrame from input
    df = pd.DataFrame([data_dict])
    
    # Feature engineering (same as training)
    if 'lines_changed' in df.columns and 'files_affected' in df.columns:
        df['complexity_score'] = (df['lines_changed'] * df['files_affected']) / 100
    if 'test_coverage_pct' in df.columns and 'code_review_score' in df.columns:
        df['quality_score'] = df['test_coverage_pct'] * df['code_review_score'] / 100
    
    # Encode categorical variables
    df_encoded = pd.get_dummies(df, columns=['component', 'defect_type', 'environment'], 
                                 prefix=['comp', 'type', 'env'])
    
    # Ensure all required columns exist
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Select only required features in correct order
    X = df_encoded[feature_columns]
    
    return X

def predict_severity(model_path, features_path, input_data):
    """Predict defect severity"""
    model, feature_columns = load_model(model_path, features_path)
    X = prepare_input(input_data, feature_columns)
    
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    result = {
        'predicted_severity': prediction,
        'confidence': {
            class_: float(prob) 
            for class_, prob in zip(model.classes_, probabilities)
        }
    }
    
    return result

if __name__ == "__main__":
    # Example usage
    sample_defect = {
        'component': 'Authentication',
        'defect_type': 'Security',
        'lines_changed': 150,
        'files_affected': 5,
        'dev_experience_years': 4,
        'test_coverage_pct': 65,
        'code_review_score': 7,
        'environment': 'Production',
        'reopened_count': 0,
        'is_critical_component': 1,
        'is_production': 1
    }
    
    # Get latest model (you'll need to update these paths)
    model_path = './models/defect_model_20260216_181636.pkl'  # Update with actual timestamp
    features_path = './models/feature_columns_20260216_181636.json'  # Update with actual timestamp
    
    try:
        result = predict_severity(model_path, features_path, sample_defect)
        print("\nPrediction Result:")
        print(f"Predicted Severity: {result['predicted_severity']}")
        print("\nConfidence Scores:")
        for severity, prob in result['confidence'].items():
            print(f"  {severity}: {prob:.3f}")
    except FileNotFoundError:
        print("Model files not found. Please train the model first using train_model.py")