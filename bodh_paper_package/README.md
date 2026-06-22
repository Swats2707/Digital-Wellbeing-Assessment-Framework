# Bodh: Digital Wellbeing Risk Assessment Framework

## Package Contents

This package contains all files related to the Bodh framework for digital wellbeing risk assessment.

### Directory Structure

```
bodh_paper_package/
├── README.md                    # This file
├── paper/
│   ├── JOURNAL_PAPER.md        # Full journal paper (ready for submission)
│   └── README_FULL.md          # Technical documentation
├── code/
│   ├── feature_engineering.py  # Feature engineering pipeline
│   ├── training.py             # Model training pipeline
│   ├── evaluation.py           # Model evaluation
│   ├── correlation_analysis.py # Correlation analysis (classical + quantum)
│   └── *.py                    # Other pipeline modules
├── models/
│   ├── manifest.json           # Model registry
│   ├── 8-17/                   # Children model (QGA + SVM, 97.2% acc)
│   ├── 18-25/                  # Young adults model (ARISE + LogReg, 93.1% acc)
│   ├── 25-40/                  # Adults model (QGA + SVM, 89.3% acc)
│   └── 40plus/                 # Older adults model (QGA + GB, 96.0% acc)
├── data/
│   ├── age_8_17_features.csv   # Children dataset (537 samples)
│   ├── age_18_25_features.csv  # Young adults dataset (288 samples)
│   ├── age_25_40_features.csv  # Adults dataset (605 samples)
│   ├── age_40_plus_features.csv # Older adults dataset (995 samples)
│   └── school_children_screentime.csv # Raw data source
├── webapp/
│   ├── app.py                  # Flask web application
│   ├── recommendations.py      # Recommendation engine
│   └── templates/              # HTML templates
└── results/
    └── *.csv, *.json           # Training results and comparisons
```

### Quick Start

1. **Run the webapp:**
```bash
cd webapp
python app.py
# Open http://localhost:5000
```

2. **Train models:**
```bash
cd code
python training.py
```

3. **Read the paper:**
Open `paper/JOURNAL_PAPER.md`

### Key Results

| Age Group | Best Model | Accuracy | F1 Score |
|-----------|------------|----------|----------|
| 8-17 | QGA + SVM | 97.2% | 0.976 |
| 18-25 | ARISE + LogReg | 93.1% | 0.897 |
| 25-40 | QGA + SVM | 89.3% | 0.883 |
| 40+ | QGA + GradientBoosting | 96.0% | 0.954 |

### Ablation Study Summary

| Comparison | RAW Features | Engineered Features | Improvement |
|------------|--------------|---------------------|-------------|
| Average Accuracy | 80.3% | 86.9% | **+6.58%** |
| Best Model | 93.5% | 97.2% | +3.7% |

### Citation

If you use this work, please cite:
```
@article{bodh2024,
  title={Bodh: A Weak Supervision Framework for Digital Wellbeing Risk Assessment Using Metaheuristic Feature Selection},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

### License

[Add license information]
