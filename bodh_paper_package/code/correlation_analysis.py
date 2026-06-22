"""
Feature Correlation Analysis Module

This module provides two correlation analysis methods:
1. Classical correlation (Pearson & Spearman)
2. Quantum-inspired correlation using quantum mutual information principles

The correlation analysis is performed BEFORE model training to:
- Identify highly correlated features (potential redundancy)
- Validate feature independence assumptions
- Guide feature selection refinement
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.linalg import expm
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# CLASSICAL CORRELATION ANALYSIS
# =============================================================================

def compute_pearson_correlation(df: pd.DataFrame,
                                features: List[str]) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix for selected features.

    Pearson correlation measures linear relationships between features.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the features
    features : List[str]
        List of feature names to analyze

    Returns:
    --------
    pd.DataFrame : Correlation matrix
    """
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < 2:
        return pd.DataFrame()

    return df[available_features].corr(method='pearson')


def compute_spearman_correlation(df: pd.DataFrame,
                                 features: List[str]) -> pd.DataFrame:
    """
    Compute Spearman rank correlation matrix for selected features.

    Spearman correlation measures monotonic relationships (more robust to outliers).

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the features
    features : List[str]
        List of feature names to analyze

    Returns:
    --------
    pd.DataFrame : Correlation matrix
    """
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < 2:
        return pd.DataFrame()

    return df[available_features].corr(method='spearman')


def identify_high_correlations(corr_matrix: pd.DataFrame,
                               threshold: float = 0.7) -> List[Tuple[str, str, float]]:
    """
    Identify feature pairs with correlation above threshold.

    Parameters:
    -----------
    corr_matrix : pd.DataFrame
        Correlation matrix
    threshold : float
        Correlation threshold (default 0.7)

    Returns:
    --------
    List[Tuple[str, str, float]] : List of (feature1, feature2, correlation)
    """
    high_corrs = []
    features = corr_matrix.columns.tolist()

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            corr = abs(corr_matrix.iloc[i, j])
            if corr >= threshold:
                high_corrs.append((features[i], features[j], corr_matrix.iloc[i, j]))

    return sorted(high_corrs, key=lambda x: abs(x[2]), reverse=True)


# =============================================================================
# QUANTUM-INSPIRED CORRELATION ANALYSIS
# =============================================================================

def _normalize_data(X: np.ndarray) -> np.ndarray:
    """Normalize data to [0, 1] range for quantum state encoding."""
    X_min = np.min(X, axis=0)
    X_max = np.max(X, axis=0)
    range_vals = X_max - X_min
    range_vals[range_vals == 0] = 1  # Avoid division by zero
    return (X - X_min) / range_vals


def _encode_quantum_state(x: np.ndarray) -> np.ndarray:
    """
    Encode normalized data point as quantum amplitude state.

    Uses amplitude encoding: |ψ⟩ = Σ αᵢ|i⟩ where Σ|αᵢ|² = 1
    """
    # Ensure positive values
    x_positive = np.abs(x) + 1e-10
    # Normalize to unit norm (quantum state requirement)
    norm = np.sqrt(np.sum(x_positive ** 2))
    return x_positive / norm


def _von_neumann_entropy(rho: np.ndarray) -> float:
    """
    Compute Von Neumann entropy of a density matrix.

    S(ρ) = -Tr(ρ log ρ)
    """
    # Compute eigenvalues
    eigenvalues = np.real(np.linalg.eigvalsh(rho))
    # Remove very small negative values (numerical errors)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]

    if len(eigenvalues) == 0:
        return 0.0

    # Compute entropy
    entropy = -np.sum(eigenvalues * np.log2(eigenvalues + 1e-12))
    return max(0.0, entropy)


def _create_density_matrix(data: np.ndarray) -> np.ndarray:
    """
    Create a density matrix from data using outer product averaging.

    ρ = (1/n) Σᵢ |ψᵢ⟩⟨ψᵢ|
    """
    n_samples = data.shape[0]
    n_features = data.shape[1]

    rho = np.zeros((n_features, n_features), dtype=complex)

    for i in range(n_samples):
        psi = _encode_quantum_state(data[i])
        rho += np.outer(psi, np.conj(psi))

    rho /= n_samples
    return rho


def _partial_trace(rho: np.ndarray,
                   keep_indices: List[int],
                   total_dim: int) -> np.ndarray:
    """
    Compute partial trace of density matrix.

    For simplicity, we use a projection-based approach for subsystem entropy.
    """
    # Extract subsystem by selecting rows and columns
    subsystem_rho = rho[np.ix_(keep_indices, keep_indices)]

    # Renormalize trace to 1
    trace = np.trace(subsystem_rho)
    if trace > 1e-12:
        subsystem_rho = subsystem_rho / trace

    return subsystem_rho


def compute_quantum_mutual_information(df: pd.DataFrame,
                                       features: List[str],
                                       sample_size: int = 1000) -> pd.DataFrame:
    """
    Compute quantum mutual information between feature pairs.

    Quantum Mutual Information: I(A:B) = S(ρ_A) + S(ρ_B) - S(ρ_AB)

    This captures both classical and quantum correlations, potentially
    identifying non-linear relationships that classical correlation misses.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the features
    features : List[str]
        List of feature names to analyze
    sample_size : int
        Number of samples to use (for efficiency)

    Returns:
    --------
    pd.DataFrame : Quantum mutual information matrix
    """
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < 2:
        return pd.DataFrame()

    # Sample data if too large
    data = df[available_features].dropna().values
    if len(data) > sample_size:
        indices = np.random.choice(len(data), sample_size, replace=False)
        data = data[indices]

    # Normalize data
    data_norm = _normalize_data(data)

    n_features = len(available_features)
    qmi_matrix = np.zeros((n_features, n_features))

    # Compute quantum mutual information for each pair
    for i in range(n_features):
        for j in range(i, n_features):
            if i == j:
                qmi_matrix[i, j] = 0  # Self-information is 0 for this purpose
            else:
                # Create joint system with just these two features
                joint_data = data_norm[:, [i, j]]

                # Individual feature data
                data_i = data_norm[:, [i]]
                data_j = data_norm[:, [j]]

                # Create density matrices
                rho_joint = _create_density_matrix(joint_data)
                rho_i = _create_density_matrix(data_i)
                rho_j = _create_density_matrix(data_j)

                # Compute entropies
                S_joint = _von_neumann_entropy(rho_joint)
                S_i = _von_neumann_entropy(rho_i)
                S_j = _von_neumann_entropy(rho_j)

                # Quantum mutual information
                qmi = S_i + S_j - S_joint
                qmi_matrix[i, j] = max(0, qmi)  # Ensure non-negative
                qmi_matrix[j, i] = qmi_matrix[i, j]

    return pd.DataFrame(qmi_matrix,
                       index=available_features,
                       columns=available_features)


def compute_quantum_entanglement_measure(df: pd.DataFrame,
                                         features: List[str],
                                         sample_size: int = 1000) -> pd.DataFrame:
    """
    Compute quantum entanglement-based correlation measure.

    Uses concurrence-inspired metric to measure feature entanglement:
    - Higher values indicate stronger non-classical correlations
    - Captures non-linear dependencies classical methods may miss

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the features
    features : List[str]
        List of feature names to analyze
    sample_size : int
        Number of samples to use

    Returns:
    --------
    pd.DataFrame : Entanglement measure matrix
    """
    available_features = [f for f in features if f in df.columns]
    if len(available_features) < 2:
        return pd.DataFrame()

    data = df[available_features].dropna().values
    if len(data) > sample_size:
        indices = np.random.choice(len(data), sample_size, replace=False)
        data = data[indices]

    data_norm = _normalize_data(data)
    n_features = len(available_features)
    entanglement_matrix = np.zeros((n_features, n_features))

    for i in range(n_features):
        for j in range(i + 1, n_features):
            # Create joint quantum state
            joint_data = data_norm[:, [i, j]]
            rho = _create_density_matrix(joint_data)

            # Compute purity of joint state: Tr(ρ²)
            purity = np.real(np.trace(rho @ rho))

            # For a 2-feature system, maximum mixedness indicates entanglement
            # Entanglement measure: 1 - 2*purity (normalized)
            # Pure product state: purity ≈ 1, entangled: purity < 1
            entanglement = max(0, 1 - purity)

            entanglement_matrix[i, j] = entanglement
            entanglement_matrix[j, i] = entanglement

    return pd.DataFrame(entanglement_matrix,
                       index=available_features,
                       columns=available_features)


# =============================================================================
# COMBINED CORRELATION ANALYSIS
# =============================================================================

class CorrelationAnalyzer:
    """
    Combined classical and quantum correlation analyzer.

    Performs comprehensive correlation analysis before model training.
    """

    def __init__(self, df: pd.DataFrame, features: List[str]):
        """
        Initialize correlation analyzer.

        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame containing the features
        features : List[str]
            List of feature names to analyze
        """
        self.df = df
        self.features = [f for f in features if f in df.columns]
        self.results = {}

    def run_classical_analysis(self, threshold: float = 0.7) -> Dict:
        """
        Run classical correlation analysis (Pearson & Spearman).
        """
        print("\n" + "=" * 60)
        print("CLASSICAL CORRELATION ANALYSIS")
        print("=" * 60)

        # Pearson correlation
        pearson_corr = compute_pearson_correlation(self.df, self.features)
        self.results['pearson'] = pearson_corr

        # Spearman correlation
        spearman_corr = compute_spearman_correlation(self.df, self.features)
        self.results['spearman'] = spearman_corr

        # Identify high correlations
        pearson_high = identify_high_correlations(pearson_corr, threshold)
        spearman_high = identify_high_correlations(spearman_corr, threshold)

        print(f"\n[Pearson Correlation] High correlations (|r| >= {threshold}):")
        if pearson_high:
            for f1, f2, corr in pearson_high[:10]:  # Top 10
                print(f"  {f1} <-> {f2}: {corr:.3f}")
        else:
            print("  No high correlations found")

        print(f"\n[Spearman Correlation] High correlations (|r| >= {threshold}):")
        if spearman_high:
            for f1, f2, corr in spearman_high[:10]:
                print(f"  {f1} <-> {f2}: {corr:.3f}")
        else:
            print("  No high correlations found")

        self.results['pearson_high'] = pearson_high
        self.results['spearman_high'] = spearman_high

        return {
            'pearson': pearson_corr,
            'spearman': spearman_corr,
            'pearson_high': pearson_high,
            'spearman_high': spearman_high
        }

    def run_quantum_analysis(self, sample_size: int = 1000) -> Dict:
        """
        Run quantum-inspired correlation analysis.
        """
        print("\n" + "=" * 60)
        print("QUANTUM-INSPIRED CORRELATION ANALYSIS")
        print("=" * 60)

        # Quantum mutual information
        print("\nComputing Quantum Mutual Information...")
        qmi = compute_quantum_mutual_information(self.df, self.features, sample_size)
        self.results['quantum_mutual_info'] = qmi

        # Quantum entanglement measure
        print("Computing Quantum Entanglement Measure...")
        entanglement = compute_quantum_entanglement_measure(self.df, self.features, sample_size)
        self.results['quantum_entanglement'] = entanglement

        # Find highest quantum correlations
        if not qmi.empty:
            print("\n[Quantum Mutual Information] Top feature pairs:")
            qmi_pairs = []
            for i in range(len(self.features)):
                for j in range(i + 1, len(self.features)):
                    if i < qmi.shape[0] and j < qmi.shape[1]:
                        qmi_pairs.append((self.features[i], self.features[j], qmi.iloc[i, j]))

            qmi_pairs.sort(key=lambda x: x[2], reverse=True)
            for f1, f2, val in qmi_pairs[:10]:
                print(f"  {f1} <-> {f2}: {val:.4f}")

        if not entanglement.empty:
            print("\n[Quantum Entanglement] Top feature pairs:")
            ent_pairs = []
            for i in range(len(self.features)):
                for j in range(i + 1, len(self.features)):
                    if i < entanglement.shape[0] and j < entanglement.shape[1]:
                        ent_pairs.append((self.features[i], self.features[j], entanglement.iloc[i, j]))

            ent_pairs.sort(key=lambda x: x[2], reverse=True)
            for f1, f2, val in ent_pairs[:10]:
                print(f"  {f1} <-> {f2}: {val:.4f}")

        return {
            'quantum_mutual_info': qmi,
            'quantum_entanglement': entanglement
        }

    def run_full_analysis(self,
                         threshold: float = 0.7,
                         sample_size: int = 1000) -> Dict:
        """
        Run complete correlation analysis (classical + quantum).
        """
        classical = self.run_classical_analysis(threshold)
        quantum = self.run_quantum_analysis(sample_size)

        # Combine results
        self.results.update(classical)
        self.results.update(quantum)

        # Summary
        print("\n" + "=" * 60)
        print("CORRELATION ANALYSIS SUMMARY")
        print("=" * 60)
        print(f"Features analyzed: {len(self.features)}")
        print(f"High Pearson correlations: {len(classical['pearson_high'])}")
        print(f"High Spearman correlations: {len(classical['spearman_high'])}")

        # Compare classical vs quantum
        if classical['pearson_high'] and not quantum['quantum_mutual_info'].empty:
            print("\n[Comparison: Classical vs Quantum]")
            classical_pairs = set((min(p[0], p[1]), max(p[0], p[1]))
                                  for p in classical['pearson_high'])

            # Find top quantum pairs
            qmi = quantum['quantum_mutual_info']
            quantum_pairs = []
            for i in range(qmi.shape[0]):
                for j in range(i + 1, qmi.shape[1]):
                    quantum_pairs.append((qmi.index[i], qmi.columns[j], qmi.iloc[i, j]))
            quantum_pairs.sort(key=lambda x: x[2], reverse=True)
            top_quantum = set((min(p[0], p[1]), max(p[0], p[1]))
                             for p in quantum_pairs[:len(classical_pairs)])

            overlap = classical_pairs & top_quantum
            print(f"  Classical high-correlation pairs: {len(classical_pairs)}")
            print(f"  Top quantum pairs: {len(top_quantum)}")
            print(f"  Overlap: {len(overlap)} pairs")

            # Unique quantum findings
            unique_quantum = top_quantum - classical_pairs
            if unique_quantum:
                print(f"  Unique quantum correlations: {len(unique_quantum)}")
                for pair in list(unique_quantum)[:5]:
                    print(f"    {pair[0]} <-> {pair[1]}")

        return self.results

    def get_correlation_summary(self) -> Dict:
        """
        Get a summary of correlation findings.
        """
        return {
            'n_features': len(self.features),
            'n_pearson_high': len(self.results.get('pearson_high', [])),
            'n_spearman_high': len(self.results.get('spearman_high', [])),
            'pearson_matrix': self.results.get('pearson'),
            'spearman_matrix': self.results.get('spearman'),
            'quantum_mutual_info': self.results.get('quantum_mutual_info'),
            'quantum_entanglement': self.results.get('quantum_entanglement')
        }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def analyze_features_for_training(df: pd.DataFrame,
                                  age_group: str,
                                  algorithm: str,
                                  feature_config: Dict) -> Dict:
    """
    Perform correlation analysis for features before model training.

    Parameters:
    -----------
    df : pd.DataFrame
        Training data
    age_group : str
        Age group (e.g., '8-17', '18-25', '25-40', '40+')
    algorithm : str
        Algorithm name (e.g., 'GA', 'QGA', 'ARISE', 'META')
    feature_config : Dict
        Feature configuration dictionary

    Returns:
    --------
    Dict : Correlation analysis results
    """
    config = feature_config.get(age_group, {})
    features = config.get('anchors', []) + config.get(algorithm, [])

    print(f"\n{'#' * 70}")
    print(f"CORRELATION ANALYSIS: {age_group} - {algorithm}")
    print(f"Features: {features}")
    print(f"{'#' * 70}")

    analyzer = CorrelationAnalyzer(df, features)
    results = analyzer.run_full_analysis()

    return results


def generate_correlation_report(results: Dict,
                                output_path: Optional[str] = None) -> str:
    """
    Generate a text report from correlation analysis results.

    Parameters:
    -----------
    results : Dict
        Results from CorrelationAnalyzer.run_full_analysis()
    output_path : Optional[str]
        If provided, save report to this file

    Returns:
    --------
    str : Report text
    """
    report_lines = [
        "=" * 70,
        "FEATURE CORRELATION ANALYSIS REPORT",
        "=" * 70,
        ""
    ]

    # Classical correlations
    report_lines.append("CLASSICAL CORRELATION ANALYSIS")
    report_lines.append("-" * 40)

    if 'pearson_high' in results:
        report_lines.append(f"\nHigh Pearson Correlations (|r| >= 0.7):")
        for f1, f2, corr in results['pearson_high'][:15]:
            report_lines.append(f"  {f1} <-> {f2}: {corr:.4f}")

    if 'spearman_high' in results:
        report_lines.append(f"\nHigh Spearman Correlations (|r| >= 0.7):")
        for f1, f2, corr in results['spearman_high'][:15]:
            report_lines.append(f"  {f1} <-> {f2}: {corr:.4f}")

    # Quantum correlations
    report_lines.append("\n\nQUANTUM-INSPIRED CORRELATION ANALYSIS")
    report_lines.append("-" * 40)

    if 'quantum_mutual_info' in results and results['quantum_mutual_info'] is not None:
        qmi = results['quantum_mutual_info']
        if not qmi.empty:
            report_lines.append("\nQuantum Mutual Information Matrix:")
            report_lines.append(qmi.to_string())

    if 'quantum_entanglement' in results and results['quantum_entanglement'] is not None:
        ent = results['quantum_entanglement']
        if not ent.empty:
            report_lines.append("\nQuantum Entanglement Measure Matrix:")
            report_lines.append(ent.to_string())

    report = "\n".join(report_lines)

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        print(f"Report saved to: {output_path}")

    return report


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Example usage with synthetic data
    print("Feature Correlation Analysis Module")
    print("=" * 50)

    # Create synthetic data for demonstration
    np.random.seed(42)
    n_samples = 500

    # Simulate correlated features
    base = np.random.randn(n_samples)
    data = {
        'feature_a': base + np.random.randn(n_samples) * 0.2,
        'feature_b': base * 0.8 + np.random.randn(n_samples) * 0.3,
        'feature_c': np.random.randn(n_samples),
        'feature_d': -base * 0.5 + np.random.randn(n_samples) * 0.4,
        'feature_e': np.sin(base) + np.random.randn(n_samples) * 0.1,  # Non-linear
    }

    df = pd.DataFrame(data)
    features = list(data.keys())

    print("\nRunning correlation analysis on synthetic data...")
    analyzer = CorrelationAnalyzer(df, features)
    results = analyzer.run_full_analysis()

    print("\n\nGenerated Report:")
    print("-" * 50)
    report = generate_correlation_report(results)
    print(report)
