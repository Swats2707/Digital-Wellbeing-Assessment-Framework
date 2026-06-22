"""
Feature Engineering Comparison Training

Compares model performance:
1. RAW features only (direct user inputs)
2. ENGINEERED features (derived ratios, z-scores, indices, interactions)

This demonstrates the value added by feature engineering.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.base import clone
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import FeatureEngineeringPipeline, RiskLevel


# =============================================================================
# CONFIGURATION
# =============================================================================

AGE_GROUPS = ["8-17", "18-25", "25-40", "40+"]

DATA_PATHS = {
    "8-17": "/home/ubuntu/yogya/age_8_17_features.csv",
    "18-25": "/home/ubuntu/yogya/age_18_25_features.csv",
    "25-40": "/home/ubuntu/yogya/age_25_40_features.csv",
    "40+": "/home/ubuntu/yogya/age_40_plus_features.csv",
}

# Define RAW features (direct user inputs) vs ENGINEERED features
FEATURE_SETS = {
    "8-17": {
        "raw": [
            "age", "gender", "screen_time_hours", "outdoor_play_hours",
            "attention_psc", "internalizing_psc", "externalizing_psc",
            "educational_ratio_mean", "spence_anxiety_sum"
        ],
        "engineered": [
            "age", "gender", "screen_time_hours", "outdoor_play_hours",
            "attention_psc", "internalizing_psc", "externalizing_psc",
            "educational_ratio_mean", "spence_anxiety_sum",
            # Derived features
            "psc_total", "screen_dominance_ratio", "outdoor_play_ratio",
            "physical_play_deficit", "cognitive_load_index",
            "attention_burden", "internalizing_burden", "externalizing_burden",
            "emotional_dysregulation_index", "executive_dysfunction_index",
            "anxiety_screen_interaction", "z_screen_time", "z_psc_total"
        ]
    },
    "18-25": {
        "raw": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score"
        ],
        "engineered": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score",
            # Derived features
            "distress_sum", "distress_mean", "anxiety_ratio", "depression_ratio",
            "screen_to_mindfulness_ratio", "mindfulness_to_screen_ratio",
            "screen_to_mental_health_ratio", "distress_to_mental_health_ratio",
            "self_regulation_buffer", "screen_dominance_ratio",
            "z_screen_time", "z_distress_sum", "z_mental_health_score",
            "anxiety_screen_interaction", "depression_screen_interaction"
        ]
    },
    "25-40": {
        "raw": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score"
        ],
        "engineered": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score",
            # Derived features
            "distress_sum", "distress_mean", "anxiety_ratio", "depression_ratio",
            "screen_to_mindfulness_ratio", "regulation_balance",
            "screen_to_mental_health_ratio", "distress_to_mental_health_ratio",
            "screen_dominance_ratio", "distress_screen_interaction",
            "z_screen_time", "z_distress_sum"
        ]
    },
    "40+": {
        "raw": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score",
            "work_life_balance", "stress_level"
        ],
        "engineered": [
            "age", "gender", "daily_screen_time_hours",
            "weekly_anxiety_score", "weekly_depression_score",
            "mindfulness_minutes_per_day", "mental_health_score",
            "work_life_balance", "stress_level",
            # Derived features
            "distress_sum", "distress_mean", "anxiety_ratio", "depression_ratio",
            "stress_dominance", "wlb_buffer", "screen_stress_ratio",
            "screen_to_wlb_ratio", "wlb_to_screen_ratio",
            "screen_to_mental_health_ratio", "distress_to_mental_health_ratio",
            "screen_dominance_ratio", "regulation_balance",
            "z_screen_time", "z_stress", "z_mental_health_score", "z_distress_sum"
        ]
    }
}

CLASSIFIERS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def load_and_prepare(age_group: str, feature_type: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load data and prepare features for training."""
    df = pd.read_csv(DATA_PATHS[age_group])

    # Encode gender if present
    if 'gender' in df.columns:
        df['gender'] = df['gender'].apply(
            lambda x: 1 if str(x).lower() in ['m', 'male', '1', '1.0'] else 0
        )

    # Get feature list
    feature_names = FEATURE_SETS[age_group][feature_type]

    # Filter to available features
    available = [f for f in feature_names if f in df.columns]
    missing = [f for f in feature_names if f not in df.columns]

    if missing:
        print(f"  Note: {len(missing)} features not in CSV, skipping: {missing[:3]}...")

    # Prepare X
    X = df[available].fillna(0).values

    # Generate labels
    pipeline = FeatureEngineeringPipeline(age_group)
    labels = []
    for _, row in df.iterrows():
        features = row.to_dict()
        label = pipeline.generate_label(features)
        labels.append(label)

    y = np.array(labels)

    return X, y, available


def train_and_evaluate(X: np.ndarray, y: np.ndarray,
                       classifier_name: str) -> Dict:
    """Train a model and return metrics."""
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train
    clf = clone(CLASSIFIERS[classifier_name])
    clf.fit(X_train_scaled, y_train)

    # Predict
    y_pred = clf.predict(X_test_scaled)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clone(clf), X_train_scaled, y_train, cv=cv, scoring='accuracy')

    return {
        'accuracy': accuracy,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }


def run_comparison():
    """Run full comparison between raw and engineered features."""

    print("\n" + "="*80)
    print("FEATURE ENGINEERING COMPARISON")
    print("RAW Features vs ENGINEERED Features")
    print("="*80)

    results = []

    for age_group in AGE_GROUPS:
        print(f"\n{'='*60}")
        print(f"Age Group: {age_group}")
        print(f"{'='*60}")

        try:
            # Load both feature sets
            X_raw, y_raw, raw_features = load_and_prepare(age_group, "raw")
            X_eng, y_eng, eng_features = load_and_prepare(age_group, "engineered")

            print(f"\n  RAW features: {len(raw_features)}")
            print(f"  ENGINEERED features: {len(eng_features)}")
            print(f"  Samples: {len(X_raw)}")

            # Check label distribution
            unique, counts = np.unique(y_raw, return_counts=True)
            print(f"  Labels: {dict(zip([RiskLevel(u).name for u in unique], counts))}")

            if min(counts) < 5:
                print(f"  ⚠️ Insufficient samples, skipping...")
                continue

            print(f"\n  Training classifiers...")

            for clf_name in CLASSIFIERS.keys():
                # Train with RAW features
                raw_metrics = train_and_evaluate(X_raw, y_raw, clf_name)

                # Train with ENGINEERED features
                eng_metrics = train_and_evaluate(X_eng, y_eng, clf_name)

                # Calculate improvement
                acc_improvement = (eng_metrics['accuracy'] - raw_metrics['accuracy']) * 100
                f1_improvement = (eng_metrics['f1'] - raw_metrics['f1']) * 100

                results.append({
                    'age_group': age_group,
                    'classifier': clf_name,
                    'raw_features': len(raw_features),
                    'eng_features': len(eng_features),
                    'raw_accuracy': raw_metrics['accuracy'],
                    'eng_accuracy': eng_metrics['accuracy'],
                    'acc_improvement': acc_improvement,
                    'raw_f1': raw_metrics['f1'],
                    'eng_f1': eng_metrics['f1'],
                    'f1_improvement': f1_improvement,
                    'raw_cv': raw_metrics['cv_mean'],
                    'eng_cv': eng_metrics['cv_mean']
                })

                # Print result
                symbol = "✓" if acc_improvement > 0 else "✗"
                print(f"    {clf_name:20} | RAW: {raw_metrics['accuracy']:.3f} | "
                      f"ENG: {eng_metrics['accuracy']:.3f} | "
                      f"{symbol} {acc_improvement:+.1f}%")

        except Exception as e:
            print(f"  Error: {e}")
            continue

    return results


def generate_report(results: List[Dict]):
    """Generate and print comparison report."""

    if not results:
        print("\nNo results to report!")
        return

    df = pd.DataFrame(results)

    print("\n" + "="*80)
    print("COMPARISON REPORT: Feature Engineering Value")
    print("="*80)

    # Overall summary
    print("\n" + "-"*60)
    print("OVERALL SUMMARY")
    print("-"*60)

    avg_raw_acc = df['raw_accuracy'].mean()
    avg_eng_acc = df['eng_accuracy'].mean()
    avg_improvement = df['acc_improvement'].mean()

    print(f"\n  Average RAW Accuracy:        {avg_raw_acc:.3f}")
    print(f"  Average ENGINEERED Accuracy: {avg_eng_acc:.3f}")
    print(f"  Average Improvement:         {avg_improvement:+.2f}%")

    # By age group
    print("\n" + "-"*60)
    print("BY AGE GROUP")
    print("-"*60)

    for age_group in df['age_group'].unique():
        age_df = df[df['age_group'] == age_group]
        print(f"\n  {age_group}:")
        print(f"    RAW features: {age_df['raw_features'].iloc[0]}, "
              f"ENGINEERED features: {age_df['eng_features'].iloc[0]}")
        print(f"    Avg RAW accuracy:  {age_df['raw_accuracy'].mean():.3f}")
        print(f"    Avg ENG accuracy:  {age_df['eng_accuracy'].mean():.3f}")
        print(f"    Avg Improvement:   {age_df['acc_improvement'].mean():+.2f}%")

    # By classifier
    print("\n" + "-"*60)
    print("BY CLASSIFIER")
    print("-"*60)

    clf_summary = df.groupby('classifier').agg({
        'raw_accuracy': 'mean',
        'eng_accuracy': 'mean',
        'acc_improvement': 'mean'
    }).round(3)

    print(f"\n{'Classifier':<20} {'RAW Acc':>10} {'ENG Acc':>10} {'Improvement':>12}")
    print("-"*55)
    for clf, row in clf_summary.iterrows():
        print(f"{clf:<20} {row['raw_accuracy']:>10.3f} {row['eng_accuracy']:>10.3f} "
              f"{row['acc_improvement']:>+10.1f}%")

    # Best improvements
    print("\n" + "-"*60)
    print("BIGGEST IMPROVEMENTS FROM FEATURE ENGINEERING")
    print("-"*60)

    top5 = df.nlargest(5, 'acc_improvement')
    for _, row in top5.iterrows():
        print(f"  {row['age_group']:6} + {row['classifier']:20} : {row['acc_improvement']:+.1f}%")

    # Cases where raw was better (if any)
    worse = df[df['acc_improvement'] < 0]
    if len(worse) > 0:
        print("\n" + "-"*60)
        print("⚠️ CASES WHERE RAW FEATURES PERFORMED BETTER")
        print("-"*60)
        for _, row in worse.iterrows():
            print(f"  {row['age_group']:6} + {row['classifier']:20} : {row['acc_improvement']:+.1f}%")

    # Save results
    output_dir = Path("/home/ubuntu/yogya/results")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"feature_engineering_comparison_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n\nResults saved to: {csv_path}")

    return df


def main():
    """Run the comparison."""
    print("\n" + "="*80)
    print("DIGITAL WELLBEING RISK ASSESSMENT")
    print("Feature Engineering Value Analysis")
    print("="*80)
    print("\nThis compares model performance with:")
    print("  1. RAW features (direct user inputs only)")
    print("  2. ENGINEERED features (derived ratios, z-scores, indices)")
    print("\nThis demonstrates the value added by feature engineering.\n")

    # Run comparison
    results = run_comparison()

    # Generate report
    generate_report(results)

    print("\n" + "="*80)
    print("COMPARISON COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
