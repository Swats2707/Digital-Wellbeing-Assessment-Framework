"""
RAW vs ENGINEERED Feature Comparison with Algorithm Selection

Compares:
1. RAW features → GA/QGA/ARISE/META selection → Train → Results
2. RAW + ENGINEERED features → GA/QGA/ARISE/META selection → Train → Results

This demonstrates the value of feature engineering when both go through
the same feature selection algorithm pipeline.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import random
import json

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone
import warnings
warnings.filterwarnings('ignore')

from feature_engineering import FeatureEngineeringPipeline, RiskLevel
from correlation_analysis import CorrelationAnalyzer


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

# RAW features only (direct inputs, no derived features)
RAW_FEATURES = {
    "8-17": [
        "screen_time_hours", "outdoor_play_hours", "psc_total",
        "attention_psc", "internalizing_psc", "externalizing_psc",
        "educational_ratio_mean", "spence_anxiety_sum"
    ],
    "18-25": [
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score"
    ],
    "25-40": [
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score"
    ],
    "40+": [
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score",
        "work_life_balance", "stress_level"
    ]
}

# RAW + ENGINEERED features (includes derived ratios, z-scores, indices)
ALL_FEATURES = {
    "8-17": [
        # Raw
        "screen_time_hours", "outdoor_play_hours", "psc_total",
        "attention_psc", "internalizing_psc", "externalizing_psc",
        "educational_ratio_mean", "spence_anxiety_sum",
        # Engineered
        "screen_dominance_ratio", "outdoor_play_ratio", "physical_play_deficit",
        "cognitive_load_index", "attention_burden", "internalizing_burden",
        "externalizing_burden", "emotional_dysregulation_index",
        "executive_dysfunction_index", "anxiety_screen_interaction",
        "z_screen_time", "z_psc_total"
    ],
    "18-25": [
        # Raw
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score",
        # Engineered
        "distress_sum", "distress_mean", "anxiety_ratio", "depression_ratio",
        "screen_to_mindfulness_ratio", "mindfulness_to_screen_ratio",
        "screen_to_mental_health_ratio", "distress_to_mental_health_ratio",
        "self_regulation_buffer", "screen_dominance_ratio",
        "z_screen_time", "z_distress_sum", "z_mental_health_score",
        "anxiety_screen_interaction", "depression_screen_interaction"
    ],
    "25-40": [
        # Raw
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score",
        # Engineered
        "distress_sum", "distress_mean", "anxiety_ratio", "depression_ratio",
        "regulation_balance", "screen_to_mental_health_ratio",
        "distress_to_mental_health_ratio", "screen_dominance_ratio",
        "distress_screen_interaction", "z_screen_time", "z_distress_sum"
    ],
    "40+": [
        # Raw
        "daily_screen_time_hours", "weekly_anxiety_score", "weekly_depression_score",
        "mindfulness_minutes_per_day", "mental_health_score",
        "work_life_balance", "stress_level",
        # Engineered
        "average_screen_time", "distress_sum", "distress_mean",
        "anxiety_ratio", "depression_ratio", "stress_dominance", "wlb_buffer",
        "screen_stress_ratio", "screen_to_mental_health_ratio",
        "distress_to_mental_health_ratio", "screen_dominance_ratio",
        "wlb_to_screen_ratio", "z_screen_time", "z_stress",
        "z_mental_health_score", "z_distress_sum"
    ]
}

CLASSIFIERS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

# Algorithm parameters
MIN_K, MAX_K = 4, 8  # Feature count constraints


# =============================================================================
# FEATURE SELECTION ALGORITHMS
# =============================================================================

def ga_fitness(X, subset, priors, alpha=1.0, beta=0.6, gamma=0.4):
    """Fitness function for GA/QGA."""
    if subset.sum() == 0:
        return -np.inf

    X_sel = X[:, subset == 1]
    priors_sel = priors[subset == 1]

    # Information (variance weighted by priors)
    info = np.mean(np.var(X_sel, axis=0) * priors_sel)

    # Redundancy (correlation)
    if X_sel.shape[1] > 1:
        corr = np.corrcoef(X_sel, rowvar=False)
        corr = np.nan_to_num(corr)
        redundancy = np.mean(np.abs(corr[np.triu_indices_from(corr, k=1)]))
    else:
        redundancy = 0.0

    # Size penalty
    k = subset.sum()
    if k < MIN_K:
        size_penalty = (MIN_K - k) / MIN_K
    elif k > MAX_K:
        size_penalty = (k - MAX_K) / MAX_K
    else:
        size_penalty = 0.0

    return alpha * info - beta * redundancy - gamma * size_penalty


def repair_chromosome(chrom, variance_rank):
    """Ensure minimum features selected."""
    if chrom.sum() < MIN_K:
        for idx in variance_rank:
            chrom[idx] = 1
            if chrom.sum() >= MIN_K:
                break
    return chrom


def run_ga(X, feature_names, pop_size=30, generations=40):
    """Classical Genetic Algorithm for feature selection."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    # Initialize population
    population = [np.random.randint(0, 2, n_features) for _ in range(pop_size)]

    best_chrom = None
    best_fit = -np.inf

    for gen in range(generations):
        fitnesses = [ga_fitness(X, ind, priors) for ind in population]

        for ind, fit in zip(population, fitnesses):
            if fit > best_fit:
                best_fit = fit
                best_chrom = ind.copy()

        new_population = [best_chrom.copy()]  # Elitism

        while len(new_population) < pop_size:
            # Tournament selection
            candidates = random.sample(list(zip(population, fitnesses)), 3)
            candidates.sort(key=lambda x: x[1], reverse=True)
            p1 = candidates[0][0].copy()

            candidates = random.sample(list(zip(population, fitnesses)), 3)
            candidates.sort(key=lambda x: x[1], reverse=True)
            p2 = candidates[0][0].copy()

            # Crossover
            if random.random() < 0.9:
                point = random.randint(1, n_features - 2)
                c1 = np.concatenate([p1[:point], p2[point:]])
                c2 = np.concatenate([p2[:point], p1[point:]])
            else:
                c1, c2 = p1.copy(), p2.copy()

            # Mutation
            for c in [c1, c2]:
                for i in range(n_features):
                    if random.random() < 0.05:
                        c[i] ^= 1
                c = repair_chromosome(c, variance_rank)

            new_population.extend([c1, c2])

        population = new_population[:pop_size]

    selected = [feature_names[i] for i in np.where(best_chrom == 1)[0]]
    return selected


def run_qga(X, feature_names, pop_size=30, generations=40):
    """Quantum-inspired Genetic Algorithm for feature selection."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    # Initialize quantum chromosomes (probability amplitudes)
    q_pop = [np.full(n_features, np.pi/4) for _ in range(pop_size)]

    best_chrom = None
    best_fit = -np.inf

    for gen in range(generations):
        # Collapse quantum states to binary
        population = []
        for q in q_pop:
            binary = (np.random.random(n_features) < np.cos(q)**2).astype(int)
            binary = repair_chromosome(binary, variance_rank)
            population.append(binary)

        fitnesses = [ga_fitness(X, ind, priors) for ind in population]

        for ind, fit in zip(population, fitnesses):
            if fit > best_fit:
                best_fit = fit
                best_chrom = ind.copy()

        # Quantum rotation
        for i, (q, ind, fit) in enumerate(zip(q_pop, population, fitnesses)):
            for j in range(n_features):
                if best_chrom[j] != ind[j]:
                    delta = 0.01 * np.pi * (1 if best_chrom[j] == 1 else -1)
                    q_pop[i][j] = np.clip(q[j] + delta, 0.01, np.pi/2 - 0.01)

    selected = [feature_names[i] for i in np.where(best_chrom == 1)[0]]
    return selected


def run_arise(X, feature_names, iterations=50):
    """ARISE metaheuristic for feature selection."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    # Initialize with variance-based selection
    current = np.zeros(n_features, dtype=int)
    for idx in variance_rank[:MIN_K]:
        current[idx] = 1

    best_chrom = current.copy()
    best_fit = ga_fitness(X, current, priors)

    for it in range(iterations):
        # Adaptive perturbation
        candidate = current.copy()
        n_flips = max(1, int(n_features * 0.2 * (1 - it/iterations)))

        flip_indices = random.sample(range(n_features), n_flips)
        for idx in flip_indices:
            candidate[idx] ^= 1

        candidate = repair_chromosome(candidate, variance_rank)
        fit = ga_fitness(X, candidate, priors)

        # Accept if better or probabilistically
        if fit > best_fit or random.random() < 0.1 * (1 - it/iterations):
            current = candidate.copy()
            if fit > best_fit:
                best_fit = fit
                best_chrom = candidate.copy()

    selected = [feature_names[i] for i in np.where(best_chrom == 1)[0]]
    return selected


def run_meta(X, feature_names, iterations=50):
    """Simple metaheuristic baseline for feature selection."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    # Start with top variance features
    current = np.zeros(n_features, dtype=int)
    for idx in variance_rank[:MIN_K]:
        current[idx] = 1

    best_chrom = current.copy()
    best_fit = ga_fitness(X, current, priors)

    for it in range(iterations):
        candidate = current.copy()

        # Random single flip
        idx = random.randint(0, n_features - 1)
        candidate[idx] ^= 1
        candidate = repair_chromosome(candidate, variance_rank)

        fit = ga_fitness(X, candidate, priors)

        if fit > best_fit:
            best_fit = fit
            best_chrom = candidate.copy()
            current = candidate.copy()

    selected = [feature_names[i] for i in np.where(best_chrom == 1)[0]]
    return selected


ALGORITHMS = {
    "GA": run_ga,
    "QGA": run_qga,
    "ARISE": run_arise,
    "META": run_meta
}


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def load_data(age_group: str) -> pd.DataFrame:
    """Load dataset for age group."""
    df = pd.read_csv(DATA_PATHS[age_group])
    return df


def prepare_features(df: pd.DataFrame, feature_list: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Prepare feature matrix from dataframe."""
    available = [f for f in feature_list if f in df.columns]
    X = df[available].fillna(0).values
    X = StandardScaler().fit_transform(X)
    return X, available


def generate_labels(df: pd.DataFrame, age_group: str) -> np.ndarray:
    """Generate weak supervision labels."""
    pipeline = FeatureEngineeringPipeline(age_group)
    labels = []
    for _, row in df.iterrows():
        features = row.to_dict()
        label = pipeline.generate_label(features)
        labels.append(label)
    return np.array(labels)


def train_and_evaluate(X: np.ndarray, y: np.ndarray, clf_name: str) -> Dict:
    """Train model and return metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = clone(CLASSIFIERS[clf_name])
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clone(clf), X_train_scaled, y_train, cv=cv, scoring='accuracy')

    return {
        'accuracy': accuracy,
        'f1': f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }


# =============================================================================
# MAIN COMPARISON
# =============================================================================

def run_comparison():
    """Run full comparison: RAW-only vs RAW+ENGINEERED through algorithms."""

    print("\n" + "="*80)
    print("FEATURE SELECTION ALGORITHM COMPARISON")
    print("RAW Features vs RAW+ENGINEERED Features")
    print("Both go through GA/QGA/ARISE/META selection")
    print("="*80)

    results = []

    for age_group in AGE_GROUPS:
        print(f"\n{'='*60}")
        print(f"Age Group: {age_group}")
        print(f"{'='*60}")

        try:
            df = load_data(age_group)
            y = generate_labels(df, age_group)

            # Check label distribution
            unique, counts = np.unique(y, return_counts=True)
            print(f"Samples: {len(df)}, Labels: {dict(zip([RiskLevel(u).name for u in unique], counts))}")

            if min(counts) < 5:
                print("⚠️ Insufficient samples, skipping...")
                continue

            # Prepare RAW features
            X_raw, raw_features = prepare_features(df, RAW_FEATURES[age_group])
            print(f"\nRAW features available: {len(raw_features)}")

            # Prepare ALL features (RAW + ENGINEERED)
            X_all, all_features = prepare_features(df, ALL_FEATURES[age_group])
            print(f"RAW+ENG features available: {len(all_features)}")

            # Run correlation analysis on RAW features
            print(f"\n  Running Correlation Analysis on RAW features...")
            raw_analyzer = CorrelationAnalyzer(df, raw_features)
            raw_corr_results = raw_analyzer.run_full_analysis(threshold=0.7, sample_size=min(1000, len(df)))
            raw_high_corr = len(raw_corr_results.get('pearson_high', []))
            print(f"    High correlations found: {raw_high_corr}")

            # Run correlation analysis on ALL features
            print(f"\n  Running Correlation Analysis on RAW+ENG features...")
            all_analyzer = CorrelationAnalyzer(df, all_features)
            all_corr_results = all_analyzer.run_full_analysis(threshold=0.7, sample_size=min(1000, len(df)))
            all_high_corr = len(all_corr_results.get('pearson_high', []))
            print(f"    High correlations found: {all_high_corr}")

            for algo_name, algo_func in ALGORITHMS.items():
                print(f"\n  Algorithm: {algo_name}")
                print(f"  {'-'*40}")

                # Run algorithm on RAW features
                if algo_name in ["GA", "QGA"]:
                    raw_selected = algo_func(X_raw, raw_features, pop_size=20, generations=30)
                else:
                    raw_selected = algo_func(X_raw, raw_features, iterations=40)

                # Run algorithm on ALL features
                if algo_name in ["GA", "QGA"]:
                    all_selected = algo_func(X_all, all_features, pop_size=20, generations=30)
                else:
                    all_selected = algo_func(X_all, all_features, iterations=40)

                print(f"    RAW selected: {len(raw_selected)} features")
                print(f"    ALL selected: {len(all_selected)} features")

                # Prepare selected feature matrices
                X_raw_sel = df[[f for f in raw_selected if f in df.columns]].fillna(0).values
                X_all_sel = df[[f for f in all_selected if f in df.columns]].fillna(0).values

                # Train classifiers
                for clf_name in CLASSIFIERS.keys():
                    raw_metrics = train_and_evaluate(X_raw_sel, y, clf_name)
                    all_metrics = train_and_evaluate(X_all_sel, y, clf_name)

                    improvement = (all_metrics['accuracy'] - raw_metrics['accuracy']) * 100

                    results.append({
                        'age_group': age_group,
                        'algorithm': algo_name,
                        'classifier': clf_name,
                        'raw_n_features': len(raw_selected),
                        'all_n_features': len(all_selected),
                        'raw_selected': raw_selected,
                        'all_selected': all_selected,
                        'raw_accuracy': raw_metrics['accuracy'],
                        'all_accuracy': all_metrics['accuracy'],
                        'improvement': improvement,
                        'raw_f1': raw_metrics['f1'],
                        'all_f1': all_metrics['f1'],
                        'raw_high_correlations': raw_high_corr,
                        'all_high_correlations': all_high_corr,
                    })

                    symbol = "✓" if improvement > 0 else "✗"
                    print(f"    {clf_name:20} | RAW: {raw_metrics['accuracy']:.3f} | "
                          f"ALL: {all_metrics['accuracy']:.3f} | {symbol} {improvement:+.1f}%")

        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    return results


def generate_report(results: List[Dict]):
    """Generate comparison report."""

    if not results:
        print("\nNo results to report!")
        return None

    df = pd.DataFrame(results)

    # Remove list columns for aggregation
    df_agg = df.drop(columns=['raw_selected', 'all_selected'])

    print("\n" + "="*80)
    print("COMPARISON REPORT: RAW vs RAW+ENGINEERED (with Algorithm Selection)")
    print("="*80)

    # Overall summary
    print("\n" + "-"*60)
    print("OVERALL SUMMARY")
    print("-"*60)

    avg_raw = df_agg['raw_accuracy'].mean()
    avg_all = df_agg['all_accuracy'].mean()
    avg_imp = df_agg['improvement'].mean()

    print(f"\n  Average RAW-only Accuracy:     {avg_raw:.3f}")
    print(f"  Average RAW+ENG Accuracy:      {avg_all:.3f}")
    print(f"  Average Improvement:           {avg_imp:+.2f}%")

    # Correlation summary
    print("\n" + "-"*60)
    print("CORRELATION ANALYSIS SUMMARY")
    print("-"*60)

    corr_summary = df_agg.groupby('age_group').agg({
        'raw_high_correlations': 'first',
        'all_high_correlations': 'first'
    })
    print(f"\n{'Age Group':<10} {'RAW High Corr':>15} {'ALL High Corr':>15}")
    print("-"*45)
    for age, row in corr_summary.iterrows():
        print(f"{age:<10} {int(row['raw_high_correlations']):>15} {int(row['all_high_correlations']):>15}")

    # By algorithm
    print("\n" + "-"*60)
    print("BY ALGORITHM")
    print("-"*60)

    algo_summary = df_agg.groupby('algorithm').agg({
        'raw_accuracy': 'mean',
        'all_accuracy': 'mean',
        'improvement': 'mean',
        'raw_n_features': 'mean',
        'all_n_features': 'mean'
    }).round(3)

    print(f"\n{'Algorithm':<10} {'RAW Acc':>10} {'ALL Acc':>10} {'Improve':>10} {'RAW #F':>8} {'ALL #F':>8}")
    print("-"*60)
    for algo, row in algo_summary.iterrows():
        print(f"{algo:<10} {row['raw_accuracy']:>10.3f} {row['all_accuracy']:>10.3f} "
              f"{row['improvement']:>+9.1f}% {row['raw_n_features']:>8.1f} {row['all_n_features']:>8.1f}")

    # By age group
    print("\n" + "-"*60)
    print("BY AGE GROUP")
    print("-"*60)

    for age_group in df_agg['age_group'].unique():
        age_df = df_agg[df_agg['age_group'] == age_group]
        print(f"\n  {age_group}:")
        print(f"    Avg RAW accuracy:  {age_df['raw_accuracy'].mean():.3f}")
        print(f"    Avg ALL accuracy:  {age_df['all_accuracy'].mean():.3f}")
        print(f"    Avg Improvement:   {age_df['improvement'].mean():+.2f}%")

    # Best improvements
    print("\n" + "-"*60)
    print("TOP 10 IMPROVEMENTS FROM FEATURE ENGINEERING")
    print("-"*60)

    top10 = df_agg.nlargest(10, 'improvement')
    for _, row in top10.iterrows():
        print(f"  {row['age_group']:6} + {row['algorithm']:6} + {row['classifier']:20} : {row['improvement']:+.1f}%")

    # Cases where RAW was better
    worse = df_agg[df_agg['improvement'] < 0]
    if len(worse) > 0:
        print("\n" + "-"*60)
        print(f"⚠️ CASES WHERE RAW-ONLY PERFORMED BETTER ({len(worse)} cases)")
        print("-"*60)
        for _, row in worse.head(10).iterrows():
            print(f"  {row['age_group']:6} + {row['algorithm']:6} + {row['classifier']:20} : {row['improvement']:+.1f}%")

    # Save results
    output_dir = Path("/home/ubuntu/yogya/results")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"raw_vs_engineered_algo_comparison_{timestamp}.csv"
    df_agg.to_csv(csv_path, index=False)
    print(f"\n\nResults saved to: {csv_path}")

    # Save detailed results with selected features
    json_path = output_dir / f"raw_vs_engineered_algo_detailed_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Detailed results saved to: {json_path}")

    return df_agg


def main():
    """Run the comparison."""
    print("\n" + "="*80)
    print("DIGITAL WELLBEING RISK ASSESSMENT")
    print("RAW vs RAW+ENGINEERED Feature Comparison")
    print("(Both processed through GA/QGA/ARISE/META algorithms)")
    print("="*80)

    results = run_comparison()
    generate_report(results)

    print("\n" + "="*80)
    print("COMPARISON COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
