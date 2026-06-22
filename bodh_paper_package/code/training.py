"""
ML Training Pipeline for Digital Wellbeing Risk Assessment

This module handles:
1. Data loading and preprocessing
2. Model training for all 16 configurations (4 age groups × 4 algorithms)
3. Model evaluation and comparison
4. Results persistence
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import warnings


def convert_to_native_types(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj
warnings.filterwarnings('ignore')

from feature_engineering import (
    FeatureEngineeringPipeline,
    FEATURE_CONFIG,
    get_feature_names,
    analyze_label_distribution,
    RiskLevel
)
from correlation_analysis import (
    CorrelationAnalyzer,
    analyze_features_for_training,
    generate_correlation_report
)


# =============================================================================
# CONFIGURATION
# =============================================================================

AGE_GROUPS = ["8-17", "18-25", "25-40", "40+"]
ALGORITHMS = ["GA", "QGA", "ARISE", "META"]

# File paths for datasets
DATA_PATHS = {
    "8-17": "/home/ubuntu/yogya/age_8_17_features.csv",
    "18-25": "/home/ubuntu/yogya/age_18_25_features.csv",
    "25-40": "/home/ubuntu/yogya/age_25_40_features.csv",
    "40+": "/home/ubuntu/yogya/age_40_plus_features.csv",
}

# Output directory
OUTPUT_DIR = Path("/home/ubuntu/yogya/results")

# Model configurations
CLASSIFIERS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ModelMetrics:
    """Store metrics for a single model."""
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    roc_auc_ovr: float
    cv_accuracy_mean: float
    cv_accuracy_std: float


@dataclass
class ModelResult:
    """Store complete results for a model configuration."""
    age_group: str
    algorithm: str
    classifier_name: str
    n_features: int
    feature_names: List[str]
    metrics: ModelMetrics
    confusion_matrix: List[List[int]]
    label_distribution: Dict[str, int]
    training_samples: int
    test_samples: int
    timestamp: str


@dataclass
class ComparisonResult:
    """Store comparison across all models."""
    best_by_accuracy: Dict[str, str]  # age_group -> algorithm
    best_by_f1: Dict[str, str]
    best_by_parsimony: Dict[str, str]  # Fewest features with acceptable performance
    all_results: List[ModelResult]


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(age_group: str) -> pd.DataFrame:
    """
    Load dataset for a specific age group.
    """
    path = DATA_PATHS.get(age_group)
    if not path:
        raise ValueError(f"Unknown age group: {age_group}")

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} samples for age group {age_group}")

    return df


def prepare_features_from_csv(df: pd.DataFrame,
                              age_group: str,
                              algorithm: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Prepare features directly from CSV (features already engineered).

    This is used when the CSV already contains engineered features.
    """
    config = FEATURE_CONFIG[age_group]
    feature_names = config['anchors'] + config[algorithm]

    # Check which features are available
    available = [f for f in feature_names if f in df.columns]
    missing = [f for f in feature_names if f not in df.columns]

    if missing:
        print(f"  Warning: Missing features for {algorithm}: {missing}")

    # Use available features
    X = df[available].fillna(0).values

    # Generate labels using labeling function
    pipeline = FeatureEngineeringPipeline(age_group)

    labels = []
    for _, row in df.iterrows():
        # Create feature dict from row
        features = row.to_dict()
        label = pipeline.generate_label(features)
        labels.append(label)

    y = np.array(labels)

    return X, y, available


# =============================================================================
# MODEL TRAINING
# =============================================================================

def train_single_model(X_train: np.ndarray,
                      y_train: np.ndarray,
                      X_test: np.ndarray,
                      y_test: np.ndarray,
                      classifier_name: str,
                      n_classes: int = 3) -> Tuple[object, ModelMetrics]:
    """
    Train a single model and compute metrics.
    """
    # Get classifier
    clf = CLASSIFIERS[classifier_name]

    # Clone to avoid state issues
    from sklearn.base import clone
    clf = clone(clf)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train
    clf.fit(X_train_scaled, y_train)

    # Predict
    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled) if hasattr(clf, 'predict_proba') else None

    # Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    # ROC-AUC (handle binary/multiclass)
    if y_proba is not None and len(np.unique(y_test)) > 1:
        try:
            if n_classes == 2:
                roc_auc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
        except:
            roc_auc = 0.0
    else:
        roc_auc = 0.0

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clone(clf), X_train_scaled, y_train, cv=cv, scoring='accuracy')

    metrics = ModelMetrics(
        accuracy=accuracy,
        precision_macro=precision,
        recall_macro=recall,
        f1_macro=f1,
        roc_auc_ovr=roc_auc,
        cv_accuracy_mean=cv_scores.mean(),
        cv_accuracy_std=cv_scores.std()
    )

    return clf, scaler, metrics


def train_all_models_for_config(X: np.ndarray,
                               y: np.ndarray,
                               age_group: str,
                               algorithm: str,
                               feature_names: List[str],
                               test_size: float = 0.2) -> Tuple[List[ModelResult], Dict]:
    """
    Train all classifier types for a single age group + algorithm configuration.
    Returns both results and trained models/scalers.
    """
    results = []
    trained_models = {}  # Store trained models and scalers

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    n_classes = len(np.unique(y))

    # Label distribution
    unique, counts = np.unique(y, return_counts=True)
    label_dist = {RiskLevel(u).name: int(c) for u, c in zip(unique, counts)}

    for clf_name in CLASSIFIERS.keys():
        print(f"    Training {clf_name}...")

        try:
            clf, scaler, metrics = train_single_model(
                X_train, y_train, X_test, y_test, clf_name, n_classes
            )

            # Confusion matrix
            X_test_scaled = scaler.transform(X_test)
            y_pred = clf.predict(X_test_scaled)
            cm = confusion_matrix(y_test, y_pred).tolist()

            result = ModelResult(
                age_group=age_group,
                algorithm=algorithm,
                classifier_name=clf_name,
                n_features=len(feature_names),
                feature_names=feature_names,
                metrics=metrics,
                confusion_matrix=cm,
                label_distribution=label_dist,
                training_samples=len(X_train),
                test_samples=len(X_test),
                timestamp=datetime.now().isoformat()
            )

            results.append(result)

            # Store trained model and scaler
            trained_models[clf_name] = {
                'model': clf,
                'scaler': scaler,
                'feature_names': feature_names,
                'metrics': metrics
            }

        except Exception as e:
            print(f"    Error training {clf_name}: {e}")

    return results, trained_models


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================

class TrainingPipeline:
    """
    Main pipeline for training and comparing all 16 model configurations.
    """

    def __init__(self, output_dir: Optional[Path] = None, run_correlation: bool = True):
        self.output_dir = output_dir or OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path("/home/ubuntu/yogya/models")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.all_results: List[ModelResult] = []
        self.all_trained_models: Dict[str, Dict] = {}  # {age_group: {algorithm: {classifier: model_data}}}
        self.correlation_results: Dict[str, Dict] = {}
        self.run_correlation = run_correlation

    def analyze_correlations(self,
                            df: pd.DataFrame,
                            age_group: str,
                            algorithm: str) -> Dict:
        """
        Run correlation analysis (classical + quantum) for a configuration.

        Parameters:
        -----------
        df : pd.DataFrame
            Training data
        age_group : str
            Age group identifier
        algorithm : str
            Algorithm name

        Returns:
        --------
        Dict : Correlation analysis results
        """
        config = FEATURE_CONFIG[age_group]
        features = config['anchors'] + config[algorithm]

        print(f"\n  Running correlation analysis for {age_group}/{algorithm}...")
        analyzer = CorrelationAnalyzer(df, features)
        results = analyzer.run_full_analysis(threshold=0.7, sample_size=1000)

        # Store results
        key = f"{age_group}_{algorithm}"
        self.correlation_results[key] = results

        return results

    def save_correlation_reports(self):
        """
        Save all correlation analysis reports.
        """
        corr_dir = self.output_dir / "correlation_reports"
        corr_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for key, results in self.correlation_results.items():
            report_path = corr_dir / f"correlation_{key}_{timestamp}.txt"
            generate_correlation_report(results, str(report_path))

        # Save summary JSON
        summary = {}
        for key, results in self.correlation_results.items():
            summary[key] = {
                'n_pearson_high': len(results.get('pearson_high', [])),
                'n_spearman_high': len(results.get('spearman_high', [])),
                'pearson_high_pairs': [(p[0], p[1], float(p[2])) for p in results.get('pearson_high', [])[:10]],
                'spearman_high_pairs': [(p[0], p[1], float(p[2])) for p in results.get('spearman_high', [])[:10]],
            }

        summary_path = corr_dir / f"correlation_summary_{timestamp}.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved correlation summary to: {summary_path}")

    def train_age_group(self,
                       age_group: str,
                       df: Optional[pd.DataFrame] = None) -> List[ModelResult]:
        """
        Train all algorithm configurations for a single age group.
        """
        print(f"\n{'='*60}")
        print(f"Training Age Group: {age_group}")
        print(f"{'='*60}")

        if df is None:
            df = load_data(age_group)

        results = []

        for algorithm in ALGORITHMS:
            print(f"\n  Algorithm: {algorithm}")
            print(f"  {'-'*40}")

            # Prepare features
            X, y, feature_names = prepare_features_from_csv(df, age_group, algorithm)

            print(f"  Features: {len(feature_names)}")
            print(f"  Samples: {len(X)}")

            # Run correlation analysis BEFORE training (if enabled)
            if self.run_correlation:
                try:
                    self.analyze_correlations(df, age_group, algorithm)
                except Exception as e:
                    print(f"  Warning: Correlation analysis failed: {e}")

            # Analyze label distribution
            analyze_label_distribution(y, f"{age_group}/{algorithm}")

            # Check if we have enough samples per class
            unique, counts = np.unique(y, return_counts=True)
            min_samples = counts.min()

            if min_samples < 5:
                print(f"  ⚠️  Insufficient samples in some classes (min={min_samples})")
                print(f"  Skipping this configuration.")
                continue

            # Train all classifiers
            config_results, trained_models = train_all_models_for_config(
                X, y, age_group, algorithm, feature_names
            )

            results.extend(config_results)

            # Store trained models
            if age_group not in self.all_trained_models:
                self.all_trained_models[age_group] = {}
            self.all_trained_models[age_group][algorithm] = trained_models

        return results

    def train_all(self) -> List[ModelResult]:
        """
        Train all 16 configurations (4 age groups × 4 algorithms).
        """
        print("\n" + "="*70)
        print("DIGITAL WELLBEING RISK ASSESSMENT - FULL TRAINING PIPELINE")
        print("="*70)
        print(f"Age Groups: {AGE_GROUPS}")
        print(f"Algorithms: {ALGORITHMS}")
        print(f"Classifiers: {list(CLASSIFIERS.keys())}")
        print(f"Total Configurations: {len(AGE_GROUPS) * len(ALGORITHMS)}")

        all_results = []

        for age_group in AGE_GROUPS:
            try:
                results = self.train_age_group(age_group)
                all_results.extend(results)
            except Exception as e:
                print(f"Error training {age_group}: {e}")

        self.all_results = all_results
        return all_results

    def generate_comparison_report(self) -> pd.DataFrame:
        """
        Generate comparison DataFrame from all results.
        """
        rows = []

        for result in self.all_results:
            row = {
                'age_group': result.age_group,
                'algorithm': result.algorithm,
                'classifier': result.classifier_name,
                'n_features': result.n_features,
                'accuracy': result.metrics.accuracy,
                'precision': result.metrics.precision_macro,
                'recall': result.metrics.recall_macro,
                'f1': result.metrics.f1_macro,
                'roc_auc': result.metrics.roc_auc_ovr,
                'cv_mean': result.metrics.cv_accuracy_mean,
                'cv_std': result.metrics.cv_accuracy_std,
                'train_samples': result.training_samples,
                'test_samples': result.test_samples,
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def find_best_models(self, df: pd.DataFrame) -> Dict:
        """
        Find best performing models by various criteria.
        """
        best = {}

        for age_group in AGE_GROUPS:
            age_df = df[df['age_group'] == age_group]

            if len(age_df) == 0:
                continue

            best[age_group] = {
                'best_accuracy': {
                    'algorithm': age_df.loc[age_df['accuracy'].idxmax(), 'algorithm'],
                    'classifier': age_df.loc[age_df['accuracy'].idxmax(), 'classifier'],
                    'value': age_df['accuracy'].max()
                },
                'best_f1': {
                    'algorithm': age_df.loc[age_df['f1'].idxmax(), 'algorithm'],
                    'classifier': age_df.loc[age_df['f1'].idxmax(), 'classifier'],
                    'value': age_df['f1'].max()
                },
                'most_parsimonious': {
                    # Best accuracy among models with fewest features
                    'algorithm': None,
                    'n_features': None,
                    'accuracy': None
                }
            }

            # Find most parsimonious (fewest features with >85% of best accuracy)
            best_acc = age_df['accuracy'].max()
            threshold = best_acc * 0.85

            acceptable = age_df[age_df['accuracy'] >= threshold]
            if len(acceptable) > 0:
                min_features_idx = acceptable['n_features'].idxmin()
                best[age_group]['most_parsimonious'] = {
                    'algorithm': acceptable.loc[min_features_idx, 'algorithm'],
                    'n_features': acceptable.loc[min_features_idx, 'n_features'],
                    'accuracy': acceptable.loc[min_features_idx, 'accuracy']
                }

        return best

    def save_results(self):
        """
        Save all results to files.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save comparison CSV
        df = self.generate_comparison_report()
        csv_path = self.output_dir / f"comparison_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nSaved comparison to: {csv_path}")

        # Save detailed results JSON
        results_data = []
        for result in self.all_results:
            data = {
                'age_group': result.age_group,
                'algorithm': result.algorithm,
                'classifier_name': result.classifier_name,
                'n_features': result.n_features,
                'feature_names': result.feature_names,
                'metrics': asdict(result.metrics),
                'confusion_matrix': result.confusion_matrix,
                'label_distribution': result.label_distribution,
                'training_samples': result.training_samples,
                'test_samples': result.test_samples,
                'timestamp': result.timestamp
            }
            results_data.append(data)

        json_path = self.output_dir / f"detailed_results_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(convert_to_native_types(results_data), f, indent=2)
        print(f"Saved detailed results to: {json_path}")

        # Save best models summary
        best = self.find_best_models(df)
        best_path = self.output_dir / f"best_models_{timestamp}.json"
        with open(best_path, 'w') as f:
            json.dump(convert_to_native_types(best), f, indent=2)
        print(f"Saved best models to: {best_path}")

        # Save trained models to disk
        self.save_trained_models(best)

        # Save correlation reports (if correlation analysis was run)
        if self.run_correlation and self.correlation_results:
            self.save_correlation_reports()

        return df, best

    def save_trained_models(self, best_models: Dict):
        """
        Save the best trained model for each age group to disk.

        Parameters:
        -----------
        best_models : Dict
            Dictionary with best model info per age group from find_best_models()
        """
        print("\n" + "-"*70)
        print("SAVING BEST MODELS TO DISK")
        print("-"*70)

        # Create a manifest for the webapp to know which models to load
        manifest = {}

        for age_group, info in best_models.items():
            best_algo = info['best_accuracy']['algorithm']
            best_clf = info['best_accuracy']['classifier']
            best_acc = info['best_accuracy']['value']

            print(f"\n{age_group}: Saving {best_algo} + {best_clf} (acc={best_acc:.3f})")

            # Get the trained model data
            if age_group in self.all_trained_models:
                if best_algo in self.all_trained_models[age_group]:
                    if best_clf in self.all_trained_models[age_group][best_algo]:
                        model_data = self.all_trained_models[age_group][best_algo][best_clf]

                        # Create age group directory
                        age_dir = self.models_dir / age_group.replace('+', 'plus')
                        age_dir.mkdir(parents=True, exist_ok=True)

                        # Save model
                        model_path = age_dir / "model.pkl"
                        with open(model_path, 'wb') as f:
                            pickle.dump(model_data['model'], f)

                        # Save scaler
                        scaler_path = age_dir / "scaler.pkl"
                        with open(scaler_path, 'wb') as f:
                            pickle.dump(model_data['scaler'], f)

                        # Save feature names and config
                        config_path = age_dir / "config.json"
                        config = {
                            'age_group': age_group,
                            'algorithm': best_algo,
                            'classifier': best_clf,
                            'feature_names': model_data['feature_names'],
                            'accuracy': best_acc,
                            'f1': info['best_f1']['value']
                        }
                        with open(config_path, 'w') as f:
                            json.dump(config, f, indent=2)

                        manifest[age_group] = {
                            'algorithm': best_algo,
                            'classifier': best_clf,
                            'accuracy': best_acc,
                            'model_path': str(model_path),
                            'scaler_path': str(scaler_path),
                            'config_path': str(config_path)
                        }

                        print(f"  Saved to: {age_dir}/")
                    else:
                        print(f"  ⚠️  Classifier {best_clf} not found in trained models")
                else:
                    print(f"  ⚠️  Algorithm {best_algo} not found in trained models")
            else:
                print(f"  ⚠️  Age group {age_group} not found in trained models")

        # Save manifest
        manifest_path = self.models_dir / "manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f"\nSaved model manifest to: {manifest_path}")

    def print_summary(self):
        """
        Print summary of results.
        """
        df = self.generate_comparison_report()
        best = self.find_best_models(df)

        print("\n" + "="*70)
        print("TRAINING SUMMARY")
        print("="*70)

        print(f"\nTotal models trained: {len(self.all_results)}")

        print("\n" + "-"*70)
        print("BEST MODELS BY AGE GROUP")
        print("-"*70)

        for age_group, results in best.items():
            print(f"\n{age_group}:")
            print(f"  Best Accuracy: {results['best_accuracy']['algorithm']} + "
                  f"{results['best_accuracy']['classifier']} "
                  f"({results['best_accuracy']['value']:.3f})")
            print(f"  Best F1: {results['best_f1']['algorithm']} + "
                  f"{results['best_f1']['classifier']} "
                  f"({results['best_f1']['value']:.3f})")
            if results['most_parsimonious']['algorithm']:
                print(f"  Most Parsimonious: {results['most_parsimonious']['algorithm']} "
                      f"({results['most_parsimonious']['n_features']} features, "
                      f"acc={results['most_parsimonious']['accuracy']:.3f})")

        print("\n" + "-"*70)
        print("ALGORITHM COMPARISON (Average across age groups)")
        print("-"*70)

        algo_summary = df.groupby('algorithm').agg({
            'accuracy': 'mean',
            'f1': 'mean',
            'n_features': 'mean'
        }).round(3)

        print(algo_summary.to_string())

        print("\n" + "-"*70)
        print("CLASSIFIER COMPARISON (Average across configurations)")
        print("-"*70)

        clf_summary = df.groupby('classifier').agg({
            'accuracy': 'mean',
            'f1': 'mean',
            'cv_mean': 'mean'
        }).round(3)

        print(clf_summary.to_string())


# =============================================================================
# INFERENCE PIPELINE
# =============================================================================

class InferencePipeline:
    """
    Pipeline for making predictions on new data.
    Uses trained models WITHOUT rule overrides.
    """

    def __init__(self, model_path: str, scaler_path: str, age_group: str, algorithm: str):
        """
        Load a trained model for inference.
        """
        self.age_group = age_group
        self.algorithm = algorithm

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        self.feature_pipeline = FeatureEngineeringPipeline(age_group)
        self.feature_names = get_feature_names(age_group, algorithm)

    def predict(self, user_input) -> Tuple[int, np.ndarray]:
        """
        Make prediction for a single user input.

        Returns:
        --------
        Tuple[int, np.ndarray] : (predicted_class, class_probabilities)
        """
        # Engineer features
        features = self.feature_pipeline.engineer_features(user_input)

        # Select features for this algorithm
        feature_vector = np.array([[features.get(name, 0.0) for name in self.feature_names]])

        # Scale
        feature_vector_scaled = self.scaler.transform(feature_vector)

        # Predict
        prediction = self.model.predict(feature_vector_scaled)[0]
        probabilities = self.model.predict_proba(feature_vector_scaled)[0]

        return prediction, probabilities

    def predict_with_explanation(self, user_input) -> Dict:
        """
        Make prediction with feature importance explanation.
        """
        prediction, probabilities = self.predict(user_input)

        # Get feature values
        features = self.feature_pipeline.engineer_features(user_input)
        feature_values = {name: features.get(name, 0.0) for name in self.feature_names}

        # Get feature importance if available
        feature_importance = {}
        if hasattr(self.model, 'feature_importances_'):
            for name, importance in zip(self.feature_names, self.model.feature_importances_):
                feature_importance[name] = importance

        return {
            'prediction': RiskLevel(prediction).name,
            'prediction_code': prediction,
            'probabilities': {
                RiskLevel(i).name: prob for i, prob in enumerate(probabilities)
            },
            'feature_values': feature_values,
            'feature_importance': feature_importance,
            'age_group': self.age_group,
            'algorithm': self.algorithm
        }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Run the full training pipeline.
    """
    # Create pipeline
    pipeline = TrainingPipeline()

    # Train all models
    pipeline.train_all()

    # Print summary
    pipeline.print_summary()

    # Save results
    pipeline.save_results()

    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
