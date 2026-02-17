# week1/src/generate_bug_data.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

def generate_defect_dataset(n_samples=1000):
    """
    Generate synthetic defect data based on real QA patterns
    """
    
    # Components (from Qualys experience)
    components = ['Authentication', 'API', 'Database', 'UI', 'Backend', 
                  'Integration', 'Security', 'Performance']
    
    # Defect types
    defect_types = ['Functional', 'Performance', 'Security', 'UI/UX', 
                    'Integration', 'Configuration']
    
    # Severity levels
    severities = ['Critical', 'High', 'Medium', 'Low']
    severity_weights = [0.1, 0.25, 0.45, 0.2]   # Likelihood or probability of each severity being assigned to a bug
    
    # Priority levels
    priorities = ['P1', 'P2', 'P3', 'P4']
    
    data = []
    
    for i in range(n_samples):
        # Generate features
        component = random.choice(components)
        defect_type = random.choice(defect_types)
        
        # Realistic patterns
        # Security & Performance bugs are often higher severity
        if defect_type in ['Security', 'Performance']:
            severity = np.random.choice(severities, p=[0.2, 0.4, 0.3, 0.1])
        else:
            severity = np.random.choice(severities, p=severity_weights)
        
        # Code complexity (lines changed)
        lines_changed = int(np.random.exponential(50))
        
        # Number of files affected
        files_affected = max(1, int(np.random.exponential(3)))
        
        # Developer experience (years)
        dev_experience = max(0, int(np.random.normal(5, 3)))
        
        # Test coverage (%)
        test_coverage = max(0, min(100, int(np.random.normal(70, 15))))
        
        # Code review score (1-10)
        review_score = max(1, min(10, int(np.random.normal(7, 2))))
        
        # Time to fix (hours) - our target variable
        base_time = 8
        if severity == 'Critical':
            base_time = 24
        elif severity == 'High':
            base_time = 16
        elif severity == 'Medium':
            base_time = 8
        else:
            base_time = 4
            
        # Add complexity factors
        time_to_fix = base_time * (1 + lines_changed/100) * (1 + files_affected/5)
        time_to_fix = time_to_fix / (1 + dev_experience/10)
        time_to_fix = max(1, int(time_to_fix + np.random.normal(0, 5)))
        
        # Priority often correlates with severity
        priority_map = {'Critical': 'P1', 'High': 'P2', 'Medium': 'P3', 'Low': 'P4'}
        priority = priority_map.get(severity, 'P3')
        # Add some noise
        if random.random() > 0.7:
            priority = random.choice(priorities)
        
        # Environment
        environment = random.choice(['Development', 'QA', 'Staging', 'Production'])
        
        # Reopened count
        reopened_count = np.random.choice([0, 1, 2, 3], p=[0.7, 0.2, 0.08, 0.02])
        
        data.append({
            'defect_id': f'BUG-{i+1000}',
            'component': component,
            'defect_type': defect_type,
            'severity': severity,
            'priority': priority,
            'lines_changed': lines_changed,
            'files_affected': files_affected,
            'dev_experience_years': dev_experience,
            'test_coverage_pct': test_coverage,
            'code_review_score': review_score,
            'environment': environment,
            'reopened_count': reopened_count,
            'time_to_fix_hours': time_to_fix
        })
    
    return pd.DataFrame(data)

# Generate dataset
df = generate_defect_dataset(1000)
os.makedirs("../data", exist_ok=True)
try:
    df.to_csv('../data/defects.csv', index=False)
    print(f"Generated {len(df)} defect records")
    print(df.head())
except Exception as e:
    print(f"Error saving file: {e}")
