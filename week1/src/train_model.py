"""
Training script for defect severity prediction model
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import json
from datetime import datetime

def load_and_prepare_data(data_path):
    """Load and prepare data for training"""
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Feature engineering
    df['complexity_score'] = (df['lines_changed'] * df['files_affected']) / 100
    df['quality_score'] = df['test_coverage_pct'] * df['code_review_score'] / 100
    df['is_critical_component'] = df['component'].isin(['Security', 'Authentication', 'Database']).astype(int)
    df['is_production'] = (df['environment'] == 'Production').astype(int)
    
    # Encode categorical variables
    df_encoded = pd.get_dummies(df, columns=['component', 'defect_type', 'environment'], 
                                 prefix=['comp', 'type', 'env'])
    
    # Select features
    feature_columns = [
        'lines_changed', 'files_affected', 'dev_experience_years',
        'test_coverage_pct', 'code_review_score', 'reopened_count',
        'complexity_score', 'quality_score', 'is_critical_component', 'is_production'
    ]
    
    feature_columns_encoded = [col for col in df_encoded.columns 
                               if col.startswith(('comp_', 'type_', 'env_'))] + feature_columns
    
    X = df_encoded[feature_columns_encoded]
    y = df['severity']
    
    return X, y, feature_columns_encoded

def train_model(X, y):
    """Train Random Forest model"""
    print("\nTraining model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    
    print(f"\nTraining Accuracy: {train_accuracy:.3f}")
    print(f"Test Accuracy: {test_accuracy:.3f}")
    print(f"Cross-validation Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    
    print("\nTest Set Classification Report:")
    print(classification_report(y_test, test_predictions))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Important Features:")
    print(feature_importance.head(10))
    
    return model, test_accuracy, feature_importance

def save_model(model, feature_columns, metrics, output_dir='../models'):
    """Save trained model and metadata"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model
    model_path = f"{output_dir}/defect_model_{timestamp}.pkl"
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save feature columns
    features_path = f"{output_dir}/feature_columns_{timestamp}.json"
    with open(features_path, 'w') as f:
        json.dump(feature_columns, f)
    print(f"Feature columns saved to: {features_path}")
    
    # Save metadata
    metadata = {
        'timestamp': timestamp,
        'accuracy': float(metrics),
        'model_type': 'RandomForestClassifier',
        'n_features': len(feature_columns)
    }
    metadata_path = f"{output_dir}/metadata_{timestamp}.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")
    
    return model_path

if __name__ == "__main__":
    # Train model
    X, y, feature_columns = load_and_prepare_data('../data/defects.csv')
    model, accuracy, feature_importance = train_model(X, y)
    model_path = save_model(model, feature_columns, accuracy)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)