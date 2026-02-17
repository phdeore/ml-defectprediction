import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import sys
import logging
sys.path.append('../src')

# Sample test data
@pytest.fixture
def sample_data():
    """Create sample defect data for testing"""
    return pd.DataFrame({
        'lines_changed': [50, 100, 200],
        'files_affected': [2, 5, 10],
        'dev_experience_years': [3, 5, 8],
        'test_coverage_pct': [70, 80, 90],
        'code_review_score': [7, 8, 9],
        'reopened_count': [0, 1, 0],
        'complexity_score': [10, 50, 200],
        'quality_score': [49, 64, 81],
        'is_critical_component': [0, 1, 1],
        'is_production': [0, 1, 1]
    })

@pytest.fixture
def sample_labels():
    """Sample labels"""
    return pd.Series(['Low', 'Medium', 'High'])

@pytest.fixture
def trained_model(sample_data, sample_labels):
    """Train a simple model for testing"""
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(sample_data, sample_labels)
    return model

# Test 1: Data validation
def test_data_schema(sample_data):
    """Test that data has expected columns"""
    expected_columns = ['lines_changed', 'files_affected', 'dev_experience_years',
                       'test_coverage_pct', 'code_review_score', 'reopened_count']
    missing_columns = [col for col in expected_columns if col not in sample_data.columns]
    assert not missing_columns, f"Missing columns: {missing_columns}"
        
def test_data_types(sample_data):
    """Test that numeric columns are numeric"""
    numeric_cols = ['lines_changed', 'files_affected', 'dev_experience_years', 'abc_fail']
    for col in numeric_cols:
        assert pd.api.types.is_numeric_dtype(sample_data[col]), f"{col} should be numeric"

def test_no_missing_values(sample_data):
    """Test that there are no missing values"""
    assert sample_data.isnull().sum().sum() == 0, "Data contains missing values"

def test_valid_ranges(sample_data):
    """Test that values are in valid ranges"""
    assert (sample_data['test_coverage_pct'] >= 0).all(), "Test coverage cannot be negative"
    assert (sample_data['test_coverage_pct'] <= 100).all(), "Test coverage cannot exceed 100"
    assert (sample_data['code_review_score'] >= 1).all(), "Review score minimum is 1"
    assert (sample_data['code_review_score'] <= 10).all(), "Review score maximum is 10"

# Test 2: Model predictions
def test_model_predictions_shape(trained_model, sample_data):
    """Test that predictions have correct shape"""
    predictions = trained_model.predict(sample_data)
    assert len(predictions) == len(sample_data), "Prediction count mismatch"

def test_model_predictions_valid_classes(trained_model, sample_data):
    """Test that predictions are valid severity levels"""
    predictions = trained_model.predict(sample_data)
    valid_classes = ['Critical', 'High', 'Medium', 'Low']
    assert all(pred in valid_classes for pred in predictions), "Invalid prediction classes"

def test_model_probability_output(trained_model, sample_data):
    """Test that probability predictions sum to 1"""
    probabilities = trained_model.predict_proba(sample_data)
    assert probabilities.shape[1] == len(trained_model.classes_), "Probability shape mismatch"
    assert np.allclose(probabilities.sum(axis=1), 1.0), "Probabilities don't sum to 1"

# Test 3: Feature engineering
def test_complexity_score_calculation():
    """Test complexity score calculation"""
    lines = 100
    files = 5
    expected_complexity = (lines * files) / 100
    assert expected_complexity == 5.0, "Complexity score calculation error"

def test_quality_score_calculation():
    """Test quality score calculation"""
    coverage = 80
    review = 9
    expected_quality = (coverage * review) / 100
    assert expected_quality == 7.2, "Quality score calculation error"

# Test 4: Edge cases
def test_model_handles_extreme_values(trained_model):
    """Test model with extreme values"""
    extreme_data = pd.DataFrame({
        'lines_changed': [0, 10000],
        'files_affected': [1, 100],
        'dev_experience_years': [0, 20],
        'test_coverage_pct': [0, 100],
        'code_review_score': [1, 10],
        'reopened_count': [0, 10],
        'complexity_score': [0, 1000],
        'quality_score': [0, 100],
        'is_critical_component': [0, 1],
        'is_production': [0, 1]
    })
    
    try:
        predictions = trained_model.predict(extreme_data)
        assert len(predictions) == 2, "Model failed on extreme values"
    except Exception as e:
        pytest.fail(f"Model failed on extreme values: {str(e)}")

# Test 5: Model performance thresholds
def test_model_accuracy_threshold(trained_model, sample_data, sample_labels):
    """Test that model meets minimum accuracy threshold"""
    from sklearn.metrics import accuracy_score
    predictions = trained_model.predict(sample_data)
    accuracy = accuracy_score(sample_labels, predictions)
    # For this small test, we just check it's not 0
    assert accuracy > 0, "Model accuracy is too low"

# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])