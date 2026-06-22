"""
RAW Features Only Pipeline

Runs: RAW features → Correlation Analysis → Feature Selection (GA/QGA/ARISE/META) → Train

Then compares with existing RAW+ENGINEERED results.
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

CLASSIFIERS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

MIN_K, MAX_K = 4, 8


# =============================================================================
# FEATURE SELECTION ALGORITHMS
# =============================================================================

def ga_fitness(X, subset, priors, alpha=1.0, beta=0.6, gamma=0.4):
    """Fitness function for GA/QGA."""
    if subset.sum() == 0:
        return -np.inf

    X_sel = X[:, subset == 1]
    priors_sel = priors[subset == 1]

    info = np.mean(np.var(X_sel, axis=0) * priors_sel)

    if X_sel.shape[1] > 1:
        corr = np.corrcoef(X_sel, rowvar=False)
        corr = np.nan_to_num(corr)
        redundancy = np.mean(np.abs(corr[np.triu_indices_from(corr, k=1)]))
    else:
        redundancy = 0.0

    k = subset.sum()
    if k < MIN_K:
        size_penalty = (MIN_K - k) / MIN_K
    elif k > MAX_K:
        size_penalty = (k - MAX_K) / MAX_K
    else:
        size_penalty = 0.0

    return alpha * info - beta * redundancy - gamma * size_penalty


def repair_chromosome(chrom, variance_rank):
    if chrom.sum() < MIN_K:
        for idx in variance_rank:
            chrom[idx] = 1
            if chrom.sum() >= MIN_K:
                break
    return chrom


def run_ga(X, feature_names, pop_size=30, generations=40):
    """Classical Genetic Algorithm."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    population = [np.random.randint(0, 2, n_features) for _ in range(pop_size)]
    best_chrom, best_fit = None, -np.inf

    for gen in range(generations):
        fitnesses = [ga_fitness(X, ind, priors) for ind in population]
        for ind, fit in zip(population, fitnesses):
            if fit > best_fit:
                best_fit, best_chrom = fit, ind.copy()

        new_population = [best_chrom.copy()]
        while len(new_population) < pop_size:
            candidates = random.sample(list(zip(population, fitnesses)), 3)
            p1 = max(candidates, key=lambda x: x[1])[0].copy()
            candidates = random.sample(list(zip(population, fitnesses)), 3)
            p2 = max(candidates, key=lambda x: x[1])[0].copy()

            if random.random() < 0.9:
                point = random.randint(1, n_features - 2)
                c1 = np.concatenate([p1[:point], p2[point:]])
                c2 = np.concatenate([p2[:point], p1[point:]])
            else:
                c1, c2 = p1.copy(), p2.copy()

            for c in [c1, c2]:
                for i in range(n_features):
                    if random.random() < 0.05:
                        c[i] ^= 1
                repair_chromosome(c, variance_rank)
            new_population.extend([c1, c2])
        population = new_population[:pop_size]

    return [feature_names[i] for i in np.where(best_chrom == 1)[0]]


def run_qga(X, feature_names, pop_size=30, generations=40):
    """Quantum-inspired Genetic Algorithm."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    q_pop = [np.full(n_features, np.pi/4) for _ in range(pop_size)]
    best_chrom, best_fit = None, -np.inf

    for gen in range(generations):
        population = []
        for q in q_pop:
            binary = (np.random.random(n_features) < np.cos(q)**2).astype(int)
            repair_chromosome(binary, variance_rank)
            population.append(binary)

        fitnesses = [ga_fitness(X, ind, priors) for ind in population]
        for ind, fit in zip(population, fitnesses):
            if fit > best_fit:
                best_fit, best_chrom = fit, ind.copy()

        for i, (q, ind) in enumerate(zip(q_pop, population)):
            for j in range(n_features):
                if best_chrom[j] != ind[j]:
                    delta = 0.01 * np.pi * (1 if best_chrom[j] == 1 else -1)
                    q_pop[i][j] = np.clip(q[j] + delta, 0.01, np.pi/2 - 0.01)

    return [feature_names[i] for i in np.where(best_chrom == 1)[0]]


def run_arise(X, feature_names, iterations=50):
    """ARISE metaheuristic."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    current = np.zeros(n_features, dtype=int)
    for idx in variance_rank[:MIN_K]:
        current[idx] = 1

    best_chrom, best_fit = current.copy(), ga_fitness(X, current, priors)

    for it in range(iterations):
        candidate = current.copy()
        n_flips = max(1, int(n_features * 0.2 * (1 - it/iterations)))
        for idx in random.sample(range(n_features), min(n_flips, n_features)):
            candidate[idx] ^= 1
        repair_chromosome(candidate, variance_rank)

        fit = ga_fitness(X, candidate, priors)
        if fit > best_fit or random.random() < 0.1 * (1 - it/iterations):
            current = candidate.copy()
            if fit > best_fit:
                best_fit, best_chrom = fit, candidate.copy()

    return [feature_names[i] for i in np.where(best_chrom == 1)[0]]


def run_meta(X, feature_names, iterations=50):
    """Simple metaheuristic baseline."""
    n_features = X.shape[1]
    priors = np.ones(n_features)
    variance_rank = np.argsort(-np.var(X, axis=0))

    current = np.zeros(n_features, dtype=int)
    for idx in variance_rank[:MIN_K]:
        current[idx] = 1

    best_chrom, best_fit = current.copy(), ga_fitness(X, current, priors)

    for it in range(iterations):
        candidate = current.copy()
        idx = random.randint(0, n_features - 1)
        candidate[idx] ^= 1
        repair_chromosome(candidate, variance_rank)

        fit = ga_fitness(X, candidate, priors)
        if fit > best_fit:
            best_fit, best_chrom = fit, candidate.copy()
            current = candidate.copy()

    return [feature_names[i] for i in np.where(best_chrom == 1)[0]]


ALGORITHMS = {"GA": run_ga, "QGA": run_qga, "ARISE": run_arise, "META": run_meta}


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def generate_labels(df: pd.DataFrame, age_group: str) -> np.ndarray:
    pipeline = FeatureEngineeringPipeline(age_group)
    return np.array([pipeline.generate_label(row.to_dict()) for _, row in df.iterrows()])


def train_and_evaluate(X: np.ndarray, y: np.ndarray, clf_name: str) -> Dict:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = clone(CLASSIFIERS[clf_name])
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clone(CLASSIFIERS[clf_name]), X_train_scaled, y_train, cv=cv, scoring='accuracy')

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'cv_mean': cv_scores.mean()
    }


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def run_raw_only_pipeline():
    """Run full pipeline for RAW features only."""

    print("\n" + "="*80)
    print("RAW FEATURES ONLY PIPELINE")
    print("RAW → Correlation → Algorithm Selection → Train")
    print("="*80)

    results = []
    correlation_results = {}

    for age_group in AGE_GROUPS:
        print(f"\n{'='*60}")
        print(f"Age Group: {age_group}")
        print(f"{'='*60}")

        try:
            df = pd.read_csv(DATA_PATHS[age_group])
            y = generate_labels(df, age_group)

            unique, counts = np.unique(y, return_counts=True)
            print(f"Samples: {len(df)}, Labels: {dict(zip([RiskLevel(u).name for u in unique], counts))}")

            if min(counts) < 5:
                print("⚠️ Insufficient samples, skipping...")
                continue

            # Get RAW features
            raw_features = [f for f in RAW_FEATURES[age_group] if f in df.columns]
            print(f"\nRAW features: {len(raw_features)}")
            print(f"  {raw_features}")

            # Prepare data
            X_raw = df[raw_features].fillna(0).values
            X_raw = StandardScaler().fit_transform(X_raw)

            # STEP 1 & 2: Algorithm Selection → Correlation → Training
            for algo_name, algo_func in ALGORITHMS.items():
                print(f"\n  STEP 1: Feature Extraction with {algo_name}")

                if algo_name in ["GA", "QGA"]:
                    selected = algo_func(X_raw, raw_features, pop_size=20, generations=30)
                else:
                    selected = algo_func(X_raw, raw_features, iterations=40)

                print(f"    Selected {len(selected)} features: {selected}")

                # STEP 2: Correlation Analysis on SELECTED features
                print(f"\n  STEP 2: Correlation Analysis on selected features")
                analyzer = CorrelationAnalyzer(df, selected)
                corr_results = analyzer.run_full_analysis(threshold=0.7, sample_size=min(1000, len(df)))

                high_corr_count = len(corr_results.get('pearson_high', []))
                print(f"    High correlations in selected features: {high_corr_count}")

                correlation_results[f"{age_group}_{algo_name}"] = {
                    'n_features': len(selected),
                    'high_correlations': high_corr_count,
                    'pearson_high': corr_results.get('pearson_high', [])
                }

                # Prepare selected features
                X_sel = df[[f for f in selected if f in df.columns]].fillna(0).values

                print(f"\n  STEP 3: Training Classifiers")
                for clf_name in CLASSIFIERS.keys():
                    metrics = train_and_evaluate(X_sel, y, clf_name)

                    results.append({
                        'age_group': age_group,
                        'algorithm': algo_name,
                        'classifier': clf_name,
                        'n_features': len(selected),
                        'selected_features': selected,
                        'accuracy': metrics['accuracy'],
                        'f1': metrics['f1'],
                        'cv_mean': metrics['cv_mean'],
                        'high_correlations': high_corr_count
                    })

                    print(f"    {clf_name:20} | Accuracy: {metrics['accuracy']:.3f} | F1: {metrics['f1']:.3f}")

        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

    return results, correlation_results


def load_engineered_results():
    """Load existing RAW+ENGINEERED results."""
    results_dir = Path("/home/ubuntu/yogya/results")

    # Find latest comparison file
    comparison_files = list(results_dir.glob("comparison_*.csv"))
    if not comparison_files:
        print("No existing results found!")
        return None

    latest = max(comparison_files, key=lambda x: x.stat().st_mtime)
    print(f"\nLoading existing RAW+ENGINEERED results from: {latest}")

    return pd.read_csv(latest)


def compare_results(raw_results: List[Dict], eng_df: pd.DataFrame):
    """Compare RAW-only vs RAW+ENGINEERED results."""

    print("\n" + "="*80)
    print("COMPARISON: RAW-only vs RAW+ENGINEERED")
    print("="*80)

    raw_df = pd.DataFrame(raw_results)

    # Overall comparison
    print("\n" + "-"*60)
    print("OVERALL SUMMARY")
    print("-"*60)

    raw_avg = raw_df['accuracy'].mean()
    eng_avg = eng_df['accuracy'].mean()
    improvement = (eng_avg - raw_avg) * 100

    print(f"\n  RAW-only Average Accuracy:     {raw_avg:.3f}")
    print(f"  RAW+ENG Average Accuracy:      {eng_avg:.3f}")
    print(f"  Improvement from Engineering:  {improvement:+.2f}%")

    # By algorithm
    print("\n" + "-"*60)
    print("BY ALGORITHM")
    print("-"*60)

    raw_algo = raw_df.groupby('algorithm')['accuracy'].mean()
    eng_algo = eng_df.groupby('algorithm')['accuracy'].mean()

    print(f"\n{'Algorithm':<10} {'RAW Acc':>12} {'ENG Acc':>12} {'Improvement':>12}")
    print("-"*50)
    for algo in ALGORITHMS.keys():
        raw_acc = raw_algo.get(algo, 0)
        eng_acc = eng_algo.get(algo, 0)
        imp = (eng_acc - raw_acc) * 100
        print(f"{algo:<10} {raw_acc:>12.3f} {eng_acc:>12.3f} {imp:>+11.1f}%")

    # By age group
    print("\n" + "-"*60)
    print("BY AGE GROUP")
    print("-"*60)

    raw_age = raw_df.groupby('age_group')['accuracy'].mean()
    eng_age = eng_df.groupby('age_group')['accuracy'].mean()

    print(f"\n{'Age Group':<10} {'RAW Acc':>12} {'ENG Acc':>12} {'Improvement':>12}")
    print("-"*50)
    for age in AGE_GROUPS:
        raw_acc = raw_age.get(age, 0)
        eng_acc = eng_age.get(age, 0)
        imp = (eng_acc - raw_acc) * 100
        print(f"{age:<10} {raw_acc:>12.3f} {eng_acc:>12.3f} {imp:>+11.1f}%")

    # By classifier
    print("\n" + "-"*60)
    print("BY CLASSIFIER")
    print("-"*60)

    raw_clf = raw_df.groupby('classifier')['accuracy'].mean()
    eng_clf = eng_df.groupby('classifier')['accuracy'].mean()

    print(f"\n{'Classifier':<20} {'RAW Acc':>10} {'ENG Acc':>10} {'Improve':>10}")
    print("-"*55)
    for clf in CLASSIFIERS.keys():
        raw_acc = raw_clf.get(clf, 0)
        eng_acc = eng_clf.get(clf, 0)
        imp = (eng_acc - raw_acc) * 100
        print(f"{clf:<20} {raw_acc:>10.3f} {eng_acc:>10.3f} {imp:>+9.1f}%")

    # Best RAW-only results
    print("\n" + "-"*60)
    print("BEST RAW-ONLY RESULTS")
    print("-"*60)

    for age in AGE_GROUPS:
        age_df = raw_df[raw_df['age_group'] == age]
        if len(age_df) > 0:
            best = age_df.loc[age_df['accuracy'].idxmax()]
            print(f"  {age}: {best['algorithm']} + {best['classifier']} = {best['accuracy']:.3f}")

    # Save results
    output_dir = Path("/home/ubuntu/yogya/results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = output_dir / f"raw_only_results_{timestamp}.csv"
    raw_df.to_csv(csv_path, index=False)
    print(f"\n\nRAW-only results saved to: {csv_path}")

    # Save comparison
    comparison = {
        'raw_avg_accuracy': raw_avg,
        'eng_avg_accuracy': eng_avg,
        'improvement': improvement,
        'by_algorithm': {algo: {'raw': float(raw_algo.get(algo, 0)), 'eng': float(eng_algo.get(algo, 0))} for algo in ALGORITHMS.keys()},
        'by_age_group': {age: {'raw': float(raw_age.get(age, 0)), 'eng': float(eng_age.get(age, 0))} for age in AGE_GROUPS}
    }

    json_path = output_dir / f"raw_vs_engineered_comparison_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison saved to: {json_path}")

    return raw_df


def main():
    print("\n" + "="*80)
    print("DIGITAL WELLBEING - RAW vs ENGINEERED COMPARISON")
    print("="*80)

    # Run RAW-only pipeline
    raw_results, corr_results = run_raw_only_pipeline()

    # Load existing engineered results
    eng_df = load_engineered_results()

    if eng_df is not None and raw_results:
        # Compare
        compare_results(raw_results, eng_df)

    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
