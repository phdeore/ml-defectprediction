# Defect Severity Prediction Model

## Overview
Machine learning model to predict bug severity based on defect characteristics and code metrics.

## Problem Statement
Predicting defect severity early in the bug lifecycle helps with:
- Resource allocation
- Priority setting
- Sprint planning
- Team workload distribution

## Dataset
- **Records**: 1000 synthetic defect records
- **Features**: 12 (component, defect type, code metrics, test coverage, etc.)
- **Target**: Severity (Critical, High, Medium, Low)

## Model Performance
- **Algorithm**: Random Forest Classifier
- **Accuracy**: ~XX% (check your results)
- **Cross-validation**: 5-fold CV

## Project Structure
```
week1/
├── data/
│   └── defects.csv
├── notebooks/
│   ├── day3_data_exploration.ipynb
│   └── day4_model_training.ipynb
├── src/
│   ├── generate_bug_data.py
│   ├── train_model.py
│   └── predict.py
├── tests/
│   └── test_defect_model.py
├── models/
│   └── (trained models)
└── requirements.txt
```

## Usage

### Training
```bash
python src/train_model.py
```

### Prediction
```python
from predict import predict_severity

defect = {
    'component': 'Authentication',
    'defect_type': 'Security',
    'lines_changed': 150,
    # ... other features
}

result = predict_severity(model_path, features_path, defect)
print(result)
```

### Testing
```bash
pytest tests/test_defect_model.py -v
```

## Key Insights
1. Test coverage and code review scores significantly impact severity
2. Security and Authentication components tend to have higher severity
3. Production environment defects are prioritized higher

## Next Steps
- [ ] Deploy as REST API
- [ ] Add real-time monitoring
- [ ] Implement A/B testing framework