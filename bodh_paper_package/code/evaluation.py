"""
Evaluation and Comparison Framework for Digital Wellbeing Risk Assessment

This module handles:
1. Visualization of results
2. Statistical comparison of algorithms
3. Report generation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
from scipy import stats
import json

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_algorithm_comparison(df: pd.DataFrame,
                             metric: str = 'accuracy',
                             output_path: Optional[str] = None):
    """
    Plot algorithm comparison across age groups.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    age_groups = df['age_group'].unique()

    for idx, age_group in enumerate(age_groups):
        ax = axes[idx]
        age_df = df[df['age_group'] == age_group]

        # Pivot for grouped bar plot
        pivot = age_df.groupby(['algorithm', 'classifier'])[metric].mean().unstack()

        pivot.plot(kind='bar', ax=ax, width=0.8)
        ax.set_title(f'Age Group: {age_group}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Algorithm')
        ax.set_ylabel(metric.capitalize())
        ax.legend(title='Classifier', bbox_to_anchor=(1.02, 1), loc='upper left')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f', fontsize=8)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {output_path}")

    return fig


def plot_feature_count_vs_performance(df: pd.DataFrame,
                                      output_path: Optional[str] = None):
    """
    Plot relationship between feature count and performance.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Color by age group
    colors = {'8-17': 'blue', '18-25': 'green', '25-40': 'orange', '40+': 'red'}
    markers = {'GA': 'o', 'QGA': 's', 'ARISE': '^', 'META': 'D'}

    for age_group in df['age_group'].unique():
        for algo in df['algorithm'].unique():
            subset = df[(df['age_group'] == age_group) & (df['algorithm'] == algo)]
            if len(subset) > 0:
                ax.scatter(
                    subset['n_features'],
                    subset['accuracy'],
                    c=colors.get(age_group, 'gray'),
                    marker=markers.get(algo, 'o'),
                    s=100,
                    alpha=0.7,
                    label=f"{age_group}/{algo}"
                )

    ax.set_xlabel('Number of Features', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Feature Count vs Performance', fontsize=14, fontweight='bold')

    # Create legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(),
              bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def plot_heatmap_comparison(df: pd.DataFrame,
                           metric: str = 'f1',
                           output_path: Optional[str] = None):
    """
    Plot heatmap of algorithm × classifier performance.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    age_groups = df['age_group'].unique()

    for idx, age_group in enumerate(age_groups):
        ax = axes[idx]
        age_df = df[df['age_group'] == age_group]

        pivot = age_df.pivot_table(
            values=metric,
            index='algorithm',
            columns='classifier',
            aggfunc='mean'
        )

        sns.heatmap(
            pivot,
            annot=True,
            fmt='.3f',
            cmap='YlGnBu',
            ax=ax,
            vmin=0.5,
            vmax=1.0
        )
        ax.set_title(f'{age_group}: {metric.upper()}', fontsize=12, fontweight='bold')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def plot_cv_comparison(df: pd.DataFrame, output_path: Optional[str] = None):
    """
    Plot cross-validation scores with error bars.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    age_groups = df['age_group'].unique()

    for idx, age_group in enumerate(age_groups):
        ax = axes[idx]
        age_df = df[df['age_group'] == age_group]

        # Group by algorithm
        algo_stats = age_df.groupby('algorithm').agg({
            'cv_mean': 'mean',
            'cv_std': 'mean'
        }).reset_index()

        x = range(len(algo_stats))
        ax.bar(x, algo_stats['cv_mean'], yerr=algo_stats['cv_std'],
               capsize=5, color=sns.color_palette("husl", len(algo_stats)))

        ax.set_xticks(x)
        ax.set_xticklabels(algo_stats['algorithm'])
        ax.set_ylabel('CV Accuracy')
        ax.set_title(f'{age_group}: Cross-Validation Performance', fontsize=12, fontweight='bold')
        ax.set_ylim(0.5, 1.0)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def plot_confusion_matrices(results: List[Dict],
                           age_group: str,
                           algorithm: str,
                           output_path: Optional[str] = None):
    """
    Plot confusion matrices for a specific configuration.
    """
    # Filter results
    config_results = [r for r in results
                     if r['age_group'] == age_group and r['algorithm'] == algorithm]

    if not config_results:
        print(f"No results found for {age_group}/{algorithm}")
        return None

    n_classifiers = len(config_results)
    fig, axes = plt.subplots(1, n_classifiers, figsize=(4*n_classifiers, 4))

    if n_classifiers == 1:
        axes = [axes]

    labels = ['LOW', 'MOD', 'HIGH']

    for idx, result in enumerate(config_results):
        ax = axes[idx]
        cm = np.array(result['confusion_matrix'])

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=ax,
            xticklabels=labels,
            yticklabels=labels
        )
        ax.set_title(f"{result['classifier_name']}\nAcc: {result['metrics']['accuracy']:.3f}")
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    fig.suptitle(f'{age_group} / {algorithm}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================

def statistical_comparison(df: pd.DataFrame, metric: str = 'accuracy') -> pd.DataFrame:
    """
    Perform statistical comparison between algorithms.
    Uses paired t-tests between algorithms within each age group.
    """
    results = []

    for age_group in df['age_group'].unique():
        age_df = df[df['age_group'] == age_group]
        algorithms = age_df['algorithm'].unique()

        for i, algo1 in enumerate(algorithms):
            for algo2 in algorithms[i+1:]:
                scores1 = age_df[age_df['algorithm'] == algo1][metric].values
                scores2 = age_df[age_df['algorithm'] == algo2][metric].values

                if len(scores1) > 0 and len(scores2) > 0:
                    # Perform t-test
                    t_stat, p_value = stats.ttest_ind(scores1, scores2)

                    results.append({
                        'age_group': age_group,
                        'comparison': f"{algo1} vs {algo2}",
                        'algo1_mean': scores1.mean(),
                        'algo2_mean': scores2.mean(),
                        'difference': scores1.mean() - scores2.mean(),
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    })

    return pd.DataFrame(results)


def rank_algorithms(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank algorithms by average performance across metrics.
    """
    metrics = ['accuracy', 'f1', 'precision', 'recall']

    rankings = []

    for age_group in df['age_group'].unique():
        age_df = df[df['age_group'] == age_group]

        algo_scores = age_df.groupby('algorithm')[metrics].mean()

        # Rank for each metric (higher is better, so ascending=False)
        for metric in metrics:
            algo_scores[f'{metric}_rank'] = algo_scores[metric].rank(ascending=False)

        # Average rank
        rank_cols = [f'{m}_rank' for m in metrics]
        algo_scores['avg_rank'] = algo_scores[rank_cols].mean(axis=1)

        algo_scores['age_group'] = age_group
        rankings.append(algo_scores.reset_index())

    return pd.concat(rankings, ignore_index=True)


# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_markdown_report(df: pd.DataFrame,
                            best_models: Dict,
                            output_path: str):
    """
    Generate a comprehensive Markdown report.
    """
    lines = []

    lines.append("# Digital Wellbeing Risk Assessment - Training Results\n")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    lines.append("## Executive Summary\n")
    lines.append(f"- Total models trained: {len(df)}")
    lines.append(f"- Age groups: {', '.join(df['age_group'].unique())}")
    lines.append(f"- Algorithms: {', '.join(df['algorithm'].unique())}")
    lines.append(f"- Classifiers: {', '.join(df['classifier'].unique())}\n")

    # Best models per age group
    lines.append("## Best Models by Age Group\n")

    for age_group, results in best_models.items():
        lines.append(f"### {age_group}\n")
        lines.append(f"| Criterion | Algorithm | Classifier | Score |")
        lines.append(f"|-----------|-----------|------------|-------|")

        if results['best_accuracy']['algorithm']:
            lines.append(f"| Best Accuracy | {results['best_accuracy']['algorithm']} | "
                        f"{results['best_accuracy']['classifier']} | "
                        f"{results['best_accuracy']['value']:.3f} |")

        if results['best_f1']['algorithm']:
            lines.append(f"| Best F1 | {results['best_f1']['algorithm']} | "
                        f"{results['best_f1']['classifier']} | "
                        f"{results['best_f1']['value']:.3f} |")

        if results['most_parsimonious']['algorithm']:
            lines.append(f"| Most Parsimonious | {results['most_parsimonious']['algorithm']} | "
                        f"({results['most_parsimonious']['n_features']} features) | "
                        f"{results['most_parsimonious']['accuracy']:.3f} |")

        lines.append("")

    # Algorithm comparison
    lines.append("## Algorithm Comparison\n")

    algo_summary = df.groupby('algorithm').agg({
        'accuracy': ['mean', 'std'],
        'f1': ['mean', 'std'],
        'n_features': 'mean'
    }).round(3)

    lines.append("| Algorithm | Accuracy (mean±std) | F1 (mean±std) | Avg Features |")
    lines.append("|-----------|---------------------|---------------|--------------|")

    for algo in algo_summary.index:
        acc_mean = algo_summary.loc[algo, ('accuracy', 'mean')]
        acc_std = algo_summary.loc[algo, ('accuracy', 'std')]
        f1_mean = algo_summary.loc[algo, ('f1', 'mean')]
        f1_std = algo_summary.loc[algo, ('f1', 'std')]
        n_feat = algo_summary.loc[algo, ('n_features', 'mean')]

        lines.append(f"| {algo} | {acc_mean:.3f}±{acc_std:.3f} | "
                    f"{f1_mean:.3f}±{f1_std:.3f} | {n_feat:.1f} |")

    lines.append("")

    # Statistical comparison
    lines.append("## Statistical Comparison\n")

    stat_df = statistical_comparison(df)
    if len(stat_df) > 0:
        lines.append("| Age Group | Comparison | Difference | p-value | Significant |")
        lines.append("|-----------|------------|------------|---------|-------------|")

        for _, row in stat_df.iterrows():
            sig = "✓" if row['significant'] else ""
            lines.append(f"| {row['age_group']} | {row['comparison']} | "
                        f"{row['difference']:+.3f} | {row['p_value']:.4f} | {sig} |")

    lines.append("")

    # Detailed results table
    lines.append("## Detailed Results\n")
    lines.append("| Age | Algo | Classifier | Features | Acc | F1 | ROC-AUC |")
    lines.append("|-----|------|------------|----------|-----|----|---------| ")

    for _, row in df.iterrows():
        lines.append(f"| {row['age_group']} | {row['algorithm']} | {row['classifier']} | "
                    f"{row['n_features']} | {row['accuracy']:.3f} | {row['f1']:.3f} | "
                    f"{row['roc_auc']:.3f} |")

    # Write to file
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"Report saved to: {output_path}")


def generate_latex_tables(df: pd.DataFrame, output_path: str):
    """
    Generate LaTeX tables for publication.
    """
    lines = []

    lines.append("% Algorithm Comparison Table")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Algorithm Performance Comparison}")
    lines.append("\\label{tab:algorithm_comparison}")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("Algorithm & Accuracy & F1-Score & Features & CV Accuracy \\\\")
    lines.append("\\midrule")

    algo_summary = df.groupby('algorithm').agg({
        'accuracy': 'mean',
        'f1': 'mean',
        'n_features': 'mean',
        'cv_mean': 'mean'
    }).round(3)

    for algo in algo_summary.index:
        row = algo_summary.loc[algo]
        lines.append(f"{algo} & {row['accuracy']:.3f} & {row['f1']:.3f} & "
                    f"{row['n_features']:.1f} & {row['cv_mean']:.3f} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"LaTeX tables saved to: {output_path}")


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================

def run_full_evaluation(results_csv: str,
                       detailed_json: str,
                       output_dir: str):
    """
    Run complete evaluation and generate all outputs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    df = pd.read_csv(results_csv)

    with open(detailed_json, 'r') as f:
        detailed_results = json.load(f)

    print("Generating visualizations...")

    # Generate plots
    plot_algorithm_comparison(df, 'accuracy',
                             str(output_dir / 'algorithm_comparison_accuracy.png'))

    plot_algorithm_comparison(df, 'f1',
                             str(output_dir / 'algorithm_comparison_f1.png'))

    plot_feature_count_vs_performance(df,
                                     str(output_dir / 'features_vs_performance.png'))

    plot_heatmap_comparison(df, 'accuracy',
                           str(output_dir / 'heatmap_accuracy.png'))

    plot_heatmap_comparison(df, 'f1',
                           str(output_dir / 'heatmap_f1.png'))

    plot_cv_comparison(df, str(output_dir / 'cv_comparison.png'))

    # Generate confusion matrices for best models
    for age_group in df['age_group'].unique():
        for algo in df['algorithm'].unique():
            plot_confusion_matrices(
                detailed_results,
                age_group,
                algo,
                str(output_dir / f'confusion_{age_group}_{algo}.png')
            )

    print("Generating reports...")

    # Statistical analysis
    stat_df = statistical_comparison(df)
    stat_df.to_csv(output_dir / 'statistical_comparison.csv', index=False)

    # Rankings
    rank_df = rank_algorithms(df)
    rank_df.to_csv(output_dir / 'algorithm_rankings.csv', index=False)

    # Find best models
    from training import TrainingPipeline
    pipeline = TrainingPipeline(output_dir)
    best_models = pipeline.find_best_models(df)

    # Generate reports
    generate_markdown_report(df, best_models,
                            str(output_dir / 'RESULTS_REPORT.md'))

    generate_latex_tables(df, str(output_dir / 'latex_tables.tex'))

    print(f"\nEvaluation complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 4:
        run_full_evaluation(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        print("Usage: python evaluation.py <results.csv> <detailed.json> <output_dir>")
