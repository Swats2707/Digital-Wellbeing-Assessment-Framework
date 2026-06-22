# Bodh: A Weak Supervision Framework for Digital Wellbeing Risk Assessment Using Metaheuristic Feature Selection

> **बोध** (Bodh) - Sanskrit/Hindi for "Awareness" or "Enlightenment"

---

## Abstract

Digital wellbeing has emerged as a critical public health concern in the age of pervasive screen use. However, assessing digital wellbeing risk is challenging due to the absence of ground-truth labels and the complex, age-dependent nature of risk factors. We present **Bodh**, a novel machine learning framework that addresses these challenges through three key innovations: (1) a **weak supervision** approach that generates training labels from literature-backed heuristic rules, eliminating the need for expensive manual annotation; (2) a **two-channel feature architecture** that combines domain-expert anchor features with algorithm-selected features using four metaheuristic optimization methods (GA, QGA, ARISE, META); and (3) **age-stratified modeling** that trains specialized models for four distinct age groups (8-17, 18-25, 25-40, 40+). Our framework engineers 19-24 derived features from 7-9 raw user inputs per age group, capturing complex relationships like screen-distress interactions and regulation balance indices. Across 80 trained models (4 age groups × 4 algorithms × 5 classifiers), we achieve peak accuracies of **97.2%** (children), **93.1%** (young adults), **89.3%** (adults), and **96.0%** (older adults). The Quantum-inspired Genetic Algorithm (QGA) consistently outperforms classical approaches, with feature engineering providing a **+6.58%** average improvement over raw features. We deploy our best models in a production web application that performs real-time risk assessment using trained ML models rather than rule-based heuristics.

**Keywords**: Digital Wellbeing, Weak Supervision, Feature Engineering, Metaheuristic Optimization, Quantum-inspired Genetic Algorithm, Age-stratified Machine Learning

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Related Work](#2-related-work)
3. [Methodology](#3-methodology)
   - [3.1 Problem Formulation](#31-problem-formulation)
   - [3.2 System Architecture](#32-system-architecture)
   - [3.3 Dataset Description](#33-dataset-description)
   - [3.4 Feature Engineering](#34-feature-engineering)
   - [3.5 Weak Supervision Labeling](#35-weak-supervision-labeling)
   - [3.6 Two-Channel Feature Selection](#36-two-channel-feature-selection)
   - [3.7 Feature Selection Algorithms](#37-feature-selection-algorithms)
   - [3.8 Correlation Analysis](#38-correlation-analysis)
   - [3.9 Classification Models](#39-classification-models)
4. [Experimental Setup](#4-experimental-setup)
5. [Results](#5-results)
   - [5.1 Overall Performance](#51-overall-performance)
   - [5.2 Algorithm Comparison](#52-algorithm-comparison)
   - [5.3 Age Group Analysis](#53-age-group-analysis)
   - [5.4 Feature Engineering Impact](#54-feature-engineering-impact)
   - [5.5 Detailed Model Performance](#55-detailed-model-performance)
6. [Production Deployment](#6-production-deployment)
7. [Discussion](#7-discussion)
8. [Limitations & Future Work](#8-limitations--future-work)
9. [Conclusion](#9-conclusion)
10. [Usage & Reproducibility](#10-usage--reproducibility)
11. [References](#11-references)

---

## 1. Introduction

### 1.1 Motivation

The proliferation of digital devices has fundamentally altered human behavior patterns across all age groups. While digital technology offers numerous benefits, excessive or unhealthy digital engagement has been associated with adverse outcomes including:

- **Children/Adolescents (8-17)**: Attention deficits, behavioral problems, reduced physical activity, sleep disruption
- **Young Adults (18-25)**: Anxiety, depression, social comparison effects, academic performance decline
- **Working Adults (25-40)**: Work-life imbalance, stress amplification, productivity loss
- **Older Adults (40+)**: Social isolation, stress management challenges, sedentary behavior

However, assessing digital wellbeing risk presents unique challenges:

1. **No Ground Truth**: Unlike medical diagnoses, there is no objective "gold standard" for digital wellbeing risk
2. **Age Heterogeneity**: Risk factors and their impacts vary significantly across developmental stages
3. **Complex Interactions**: Screen time alone is insufficient; its interaction with mental health, lifestyle, and regulatory behaviors determines risk
4. **Subjective Measures**: Many inputs rely on self-report, introducing measurement variability

### 1.2 Contributions

This work makes the following contributions:

1. **Weak Supervision Framework**: We propose a label generation strategy based on z-score normalized risk scoring using literature-backed thresholds, enabling ML training without manual annotation

2. **Two-Channel Feature Architecture**: We introduce a novel feature selection approach combining:
   - **Channel 1 (Anchors)**: Domain-expert selected features always retained
   - **Channel 2 (Algorithm-Selected)**: Features optimized by metaheuristic algorithms

3. **Comprehensive Feature Engineering**: We derive 19-24 engineered features from 7-9 raw inputs per age group, including:
   - Ratio-based balance metrics
   - Population-normalized z-scores
   - Interaction terms for compound effects
   - Composite indices aggregating related signals

4. **Multi-Algorithm Comparison**: We compare four feature selection algorithms:
   - Genetic Algorithm (GA)
   - Quantum-inspired Genetic Algorithm (QGA)
   - ARISE (Adaptive Random Iterative Search Evolution)
   - META (Simple Metaheuristic)

5. **Production Deployment**: We deploy best models in a web application using trained ML classifiers for real-time risk assessment

### 1.3 Key Results

| Age Group | Best Model | Accuracy | F1 Score |
|-----------|------------|----------|----------|
| 8-17 (Children) | QGA + SVM | **97.2%** | 0.976 |
| 18-25 (Young Adults) | ARISE + LogReg | **93.1%** | 0.897 |
| 25-40 (Adults) | QGA + SVM | **89.3%** | 0.883 |
| 40+ (Older Adults) | QGA + GradientBoosting | **96.0%** | 0.954 |

---

## 2. Related Work

### 2.1 Digital Wellbeing Assessment

Prior work on digital wellbeing has largely focused on:

- **Screen Time Monitoring**: Simple duration-based metrics (Apple Screen Time, Google Digital Wellbeing)
- **Survey-Based Assessment**: Validated questionnaires like BSMAS (Bergen Social Media Addiction Scale)
- **Behavioral Tracking**: App usage patterns, notification frequency, phone pickups

Our approach differs by combining multiple input modalities (screen time, mental health indicators, lifestyle factors) and using machine learning rather than simple thresholds.

### 2.2 Weak Supervision

Weak supervision has emerged as a powerful paradigm for generating training labels without manual annotation:

- **Snorkel** (Ratner et al., 2017): Programmatic labeling with labeling functions
- **Data Programming** (Ratner et al., 2016): Combining noisy labels from multiple sources

We adapt these principles to digital wellbeing by encoding domain knowledge from psychology and public health literature into labeling rules.

### 2.3 Feature Selection in Healthcare

Metaheuristic feature selection has shown promise in healthcare applications:

- **Genetic Algorithms**: Used for disease prediction, treatment optimization
- **Quantum-inspired Algorithms**: Show improved exploration-exploitation balance
- **Hybrid Approaches**: Combining multiple optimization strategies

Our two-channel architecture extends these approaches by preserving domain-critical features while allowing algorithmic optimization.

### 2.4 Validated Psychological Instruments

Our feature engineering draws from established instruments:

| Instrument | Target Population | Items | Scoring |
|------------|------------------|-------|---------|
| PSC-17 | Children (4-16) | 17 | 0-34 |
| SCARED/SCAS | Children (8-18) | 41/38 | Varies |
| GAD-7 | Adults (18+) | 7 | 0-21 |
| PHQ-9 | Adults (18+) | 9 | 0-27 |
| WHO-5 | All ages | 5 | 0-100 |

---

## 3. Methodology

### 3.1 Problem Formulation

**Input**: User-provided features $\mathbf{x} = (x_1, x_2, ..., x_n)$ where $n$ varies by age group

**Output**: Risk level $y \in \{LOW, MODERATE, HIGH\}$

**Objective**: Learn a mapping $f: \mathbf{x} \rightarrow y$ that accurately predicts digital wellbeing risk

**Challenges**:
- No labeled training data available
- Features have different scales and distributions
- Risk factors interact non-linearly
- Age-dependent feature importance

### 3.2 System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              INPUT LAYER                                     │
│  Raw user inputs: screen_time, mental_health_scores, lifestyle_factors      │
│  Age groups: 8-17 | 18-25 | 25-40 | 40+                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FEATURE ENGINEERING LAYER                            │
│  ┌───────────────────┐    ┌───────────────────────────────────────────┐    │
│  │   RAW FEATURES    │ →  │          ENGINEERED FEATURES              │    │
│  │   (7-9 inputs)    │    │  • Ratio-based (screen_dominance_ratio)   │    │
│  └───────────────────┘    │  • Z-score normalized (z_screen_time)     │    │
│                           │  • Interaction terms (distress×screen)    │    │
│                           │  • Composite indices (psc_total)          │    │
│                           │  Total: 19-24 features per age group      │    │
│                           └───────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      WEAK SUPERVISION LABELING LAYER                         │
│  Literature-backed rules generate labels: LOW | MODERATE | HIGH             │
│  Z-score thresholds + composite risk scoring → 3-class labels               │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TWO-CHANNEL FEATURE SELECTION LAYER                       │
│  ┌─────────────────────────┐    ┌─────────────────────────────────────┐    │
│  │    CHANNEL 1: ANCHORS   │ +  │   CHANNEL 2: ALGORITHM-SELECTED     │    │
│  │  (Always retained)      │    │   GA | QGA | ARISE | META           │    │
│  │  Domain-expert chosen   │    │   Optimized for information gain    │    │
│  │  3 features per group   │    │   3-12 features selected            │    │
│  └─────────────────────────┘    └─────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CORRELATION ANALYSIS LAYER                           │
│  Classical: Pearson correlation, Spearman rank correlation                  │
│  Quantum-inspired: Quantum Mutual Information, Entanglement Measure         │
│  Identifies multicollinearity and non-linear dependencies                   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ML TRAINING LAYER                                  │
│  5 Classifiers: LogisticRegression, RandomForest, GradientBoosting,        │
│                 SVM (RBF kernel), MLP (64-32 hidden layers)                 │
│  80/20 stratified split, 5-fold cross-validation                           │
│  StandardScaler normalization                                               │
│  Total: 80 models (4 age groups × 4 algorithms × 5 classifiers)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          MODEL SELECTION & DEPLOYMENT                        │
│  Best model per age group saved to /models/                                 │
│  Web application loads models for real-time inference                       │
│  Returns: risk_level, confidence, feature_breakdown                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 Dataset Description

#### 3.3.1 Data Sources

We collected data from 2,425 participants across four age groups:

| Age Group | N | Age Range | Description |
|-----------|---|-----------|-------------|
| Children | 537 | 8-17 | School-age children and adolescents |
| Young Adults | 288 | 18-25 | College students and early career |
| Adults | 605 | 25-40 | Working professionals |
| Older Adults | 995 | 40+ | Mid-career to retired individuals |

**Total Dataset Size**: 2,425 samples

#### 3.3.2 Input Features by Age Group

##### Age Group 8-17 (Children/Adolescents)

| Feature | Type | Range | Scale Source | Description |
|---------|------|-------|--------------|-------------|
| `age` | int | 8-17 | - | Chronological age |
| `gender` | str | M/F | - | Biological sex |
| `screen_time_hours` | float | 0-16 | Self-report | Daily recreational screen time |
| `outdoor_play_hours` | float | 0-8 | Self-report | Daily outdoor physical activity |
| `educational_ratio` | float | 0-1 | Self-report | Proportion of educational vs entertainment screen use |
| `attention_score` | int | 0-6 | PSC-9 subscale | Attention difficulties (3 items × 0-2 each) |
| `internalizing_score` | int | 0-6 | PSC-9 subscale | Internalizing behaviors (withdrawal, sadness) |
| `externalizing_score` | int | 0-6 | PSC-9 subscale | Externalizing behaviors (aggression, defiance) |
| `anxiety_score` | int | 0-15 | SCAS-5 | Child anxiety symptoms (5 items × 0-3 each) |

##### Age Group 18-25, 25-40 (Adults)

| Feature | Type | Range | Scale Source | Description |
|---------|------|-------|--------------|-------------|
| `age` | int | 18-40 | - | Chronological age |
| `gender` | str | M/F | - | Biological sex |
| `daily_screen_time_hours` | float | 0-16 | Self-report | Daily recreational screen time |
| `mindfulness_minutes` | float | 0-120 | Self-report | Daily mindfulness/meditation practice |
| `anxiety_score` | int | 0-6 | PHQ-4 subscale | Anxiety symptoms (2 items × 0-3 each) |
| `depression_score` | int | 0-6 | PHQ-4 subscale | Depression symptoms (2 items × 0-3 each) |
| `mental_health_score` | int | 0-100 | WHO-5 | Overall mental wellbeing (percentage score) |

##### Age Group 40+ (Older Adults)

| Feature | Type | Range | Scale Source | Description |
|---------|------|-------|--------------|-------------|
| (All adult features above) | - | - | - | Same as 18-40 |
| `work_life_balance` | float | 1-10 | Self-report | Self-rated work-life balance |
| `stress_level` | float | 1-10 | Self-report | Self-rated stress level |

#### 3.3.3 Dataset Statistics

| Age Group | Samples | Features (Raw) | Features (Engineered) | Male % | Mean Screen Time |
|-----------|---------|----------------|----------------------|--------|------------------|
| 8-17 | 537 | 9 | 22 | 51.2% | 3.8 ± 1.6 hrs |
| 18-25 | 288 | 7 | 22 | 48.3% | 5.9 ± 2.4 hrs |
| 25-40 | 605 | 7 | 19 | 52.1% | 6.2 ± 2.3 hrs |
| 40+ | 995 | 9 | 24 | 49.8% | 5.1 ± 2.1 hrs |

### 3.4 Feature Engineering

We engineer derived features to capture complex relationships not present in raw inputs. All engineered features are computed deterministically from raw inputs.

#### 3.4.1 Age Group 8-17 Feature Engineering

**Total: 9 RAW → 22 ENGINEERED features**

| Category | Feature | Formula | Rationale |
|----------|---------|---------|-----------|
| **Behavioral Composite** | `psc_total` | `attention + internalizing + externalizing` | PSC-17 total score approximation |
| **Screen Balance** | `screen_dominance_ratio` | `screen / (screen + outdoor + ε)` | Proportion of sedentary vs active time |
| | `outdoor_play_ratio` | `outdoor / (screen + outdoor + ε)` | Inverse of screen dominance |
| | `physical_play_deficit` | `1 - outdoor_play_ratio` | Gap from ideal physical activity |
| **Cognitive Load** | `cognitive_load_index` | `screen × (1 - educational_ratio)` | Non-educational screen burden |
| **Behavioral Burden** | `attention_burden` | `attention / (psc_total + ε)` | Attention's share of total problems |
| | `internalizing_burden` | `internalizing / (psc_total + ε)` | Internalizing share |
| | `externalizing_burden` | `externalizing / (psc_total + ε)` | Externalizing share |
| **Composite Indices** | `emotional_dysregulation_index` | `(internalizing + externalizing) / (psc_total + ε)` | Emotional vs attention problems |
| | `executive_dysfunction_index` | `(attention + externalizing) / (psc_total + ε)` | Executive function indicator |
| **Interaction Terms** | `anxiety_screen_interaction` | `anxiety × screen_dominance_ratio` | Anxiety amplified by screen use |
| **Z-Score Normalized** | `z_screen_time` | `(screen - μ) / σ` | Population-normalized screen time |
| | `z_psc_total` | `(psc - μ) / σ` | Population-normalized behavioral score |

**Population Statistics for Z-Scores (8-17)**:
- `screen_time_hours`: μ = 3.5, σ = 1.5
- `psc_total`: μ = 35, σ = 15

#### 3.4.2 Age Group 18-25 Feature Engineering

**Total: 7 RAW → 22 ENGINEERED features**

| Category | Feature | Formula | Rationale |
|----------|---------|---------|-----------|
| **Distress Metrics** | `distress_sum` | `anxiety + depression` | Combined psychological distress |
| | `distress_mean` | `distress_sum / 2` | Average distress level |
| **Distress Ratios** | `anxiety_ratio` | `anxiety / (distress_sum + ε)` | Anxiety's share of distress |
| | `depression_ratio` | `depression / (distress_sum + ε)` | Depression's share of distress |
| **Regulation Balance** | `screen_to_mindfulness_ratio` | `screen / (mindfulness/60 + ε)` | Screen hours per mindfulness hour |
| | `mindfulness_to_screen_ratio` | `(mindfulness/60) / (screen + ε)` | Mindfulness hours per screen hour |
| | `regulation_balance` | `mindfulness / (screen×60 + mindfulness + ε)` | Self-regulation capacity |
| | `self_regulation_buffer` | `regulation_balance × (mental_health/100)` | Weighted regulation capacity |
| **Mental Health Ratios** | `screen_to_mental_health_ratio` | `screen / (mental_health + ε)` | Screen time relative to wellbeing |
| | `distress_to_mental_health_ratio` | `distress_sum / (mental_health + ε)` | Distress relative to wellbeing |
| **Screen Dominance** | `screen_dominance_ratio` | `screen / (screen + mindfulness/60 + ε)` | Screen vs mindfulness balance |
| **Interaction Terms** | `anxiety_screen_interaction` | `anxiety_ratio × screen` | Anxiety-screen compound effect |
| | `depression_screen_interaction` | `depression_ratio × screen` | Depression-screen compound effect |
| **Z-Score Normalized** | `z_screen_time` | `(screen - μ) / σ` | Normalized screen time |
| | `z_distress_sum` | `(distress - μ) / σ` | Normalized distress |
| | `z_mental_health_score` | `(mental_health - μ) / σ` | Normalized wellbeing |

**Population Statistics for Z-Scores (18-25)**:
- `daily_screen_time_hours`: μ = 6.0, σ = 2.5
- `distress_sum`: μ = 15, σ = 8
- `mental_health_score`: μ = 55, σ = 20

#### 3.4.3 Age Group 25-40 Feature Engineering

**Total: 7 RAW → 19 ENGINEERED features**

Same structure as 18-25 with adjusted population statistics:
- `daily_screen_time_hours`: μ = 6.5, σ = 2.5
- `distress_sum`: μ = 18, σ = 10
- `mental_health_score`: μ = 50, σ = 20

Additional feature:
| Feature | Formula | Rationale |
|---------|---------|-----------|
| `distress_screen_interaction` | `distress_sum × screen` | Combined distress-screen risk |

#### 3.4.4 Age Group 40+ Feature Engineering

**Total: 9 RAW → 24 ENGINEERED features**

Includes all 18-25 features plus:

| Category | Feature | Formula | Rationale |
|----------|---------|---------|-----------|
| **Stress-WLB Metrics** | `stress_dominance` | `stress / (stress + wlb + ε)` | Stress relative to balance |
| | `wlb_buffer` | `wlb / (stress + wlb + ε)` | Work-life buffer capacity |
| **Screen-Stress** | `screen_stress_ratio` | `(stress × screen) / 10` | Screen-amplified stress |
| | `screen_to_wlb_ratio` | `screen / (wlb + ε)` | Screen time per WLB unit |
| | `wlb_to_screen_ratio` | `wlb / (screen + ε)` | WLB per screen hour |
| **Extended Regulation** | `regulation_balance` | `(mindfulness + wlb×6) / (screen×60 + mindfulness + wlb×6 + ε)` | Comprehensive regulation |
| **Z-Score Normalized** | `z_stress` | `(stress - μ) / σ` | Population-normalized stress |

**Population Statistics for Z-Scores (40+)**:
- `daily_screen_time_hours`: μ = 5.5, σ = 2.5
- `stress_level`: μ = 5.5, σ = 2.0
- `mental_health_score`: μ = 55, σ = 18
- `distress_sum`: μ = 15, σ = 8

### 3.5 Weak Supervision Labeling

#### 3.5.1 Motivation

Ground-truth labels for digital wellbeing risk do not exist in the traditional sense—there is no blood test or diagnostic scan. We therefore employ **weak supervision**, generating labels from programmatic rules based on:

| Source Category | Description | Key References |
|-----------------|-------------|----------------|
| **Weak Supervision Methodology** | Programmatic labeling without manual annotation | Ratner et al. (2016) [Data Programming]; Ratner et al. (2017) [Snorkel] |
| **Screen Time Effects** | Research on digital media and psychological outcomes | Twenge & Campbell (2018); Orben & Przybylski (2019) |
| **Clinical Thresholds** | Validated cutoffs for psychological distress | Kroenke et al. (2009) [PHQ-4]; Jellinek et al. (1999) [PSC] |
| **Physical Activity Guidelines** | Public health recommendations | WHO (2020); AAP (2016) |
| **Expert Domain Knowledge** | Age-specific risk factor weighting | Literature synthesis |

#### 3.5.2 Labeling Algorithm: Age Group 8-17

**Evidence Base for Risk Factors:**

| Risk Factor | Threshold | Evidence | Reference |
|-------------|-----------|----------|-----------|
| **Screen Time (z-score)** | >1.0 SD: High risk | Children with screen time >2 hours/day show increased behavioral problems and reduced wellbeing | Twenge & Campbell (2018); AAP Council on Communications and Media (2016) |
| | >0.5 SD: Moderate risk | Dose-response relationship between screen time and psychological outcomes | Przybylski & Weinstein (2017) |
| | <-0.5 SD: Protective | Lower screen time associated with better sleep and attention | Hale & Guan (2015) |
| **PSC Total (z-score)** | >1.0 SD: High risk | PSC score ≥28 indicates significant psychosocial impairment | Jellinek et al. (1999); Gardner et al. (1999) |
| | >0.5 SD: Moderate risk | Subclinical elevations predict future problems | Murphy et al. (2016) |
| | <-0.5 SD: Protective | Low PSC indicates healthy psychosocial functioning | Jellinek & Murphy (1988) |
| **Emotional Dysregulation** | >0.6: Risk factor | High internalizing/externalizing ratio indicates emotional regulation difficulties | Achenbach & Rescorla (2001); Eisenberg et al. (2010) |
| | <0.3: Protective | Balanced emotional-behavioral profile | Cole et al. (2004) |
| **Physical Play Deficit** | >0.7: Risk factor | Children with <1 hour outdoor play show increased screen-related problems | WHO (2019); Tremblay et al. (2016) |
| | <0.3: Protective | High physical activity buffers against screen time effects | Janssen & LeBlanc (2010) |

```python
def generate_label_8_17(features: Dict) -> RiskLevel:
    """
    Generate risk label for children (8-17) using z-score based composite scoring.

    Evidence-based risk factors:
    - Screen time: AAP (2016), Twenge & Campbell (2018)
    - Behavioral problems (PSC): Jellinek et al. (1999)
    - Emotional dysregulation: Achenbach & Rescorla (2001)
    - Physical activity: WHO (2019), Tremblay et al. (2016)
    """
    risk_score = 0

    # === SCREEN TIME CONTRIBUTION ===
    # Reference: Twenge & Campbell (2018) - >2hrs associated with lower wellbeing
    # Reference: AAP (2016) - consistent limits on screen media
    z_screen = features['z_screen_time']
    if z_screen > 1.0:      # >1 SD above mean
        risk_score += 2
    elif z_screen > 0.5:    # 0.5-1 SD above mean
        risk_score += 1
    elif z_screen < -0.5:   # <0.5 SD below mean (protective)
        risk_score -= 1

    # === BEHAVIORAL SCORE CONTRIBUTION ===
    # Reference: Jellinek et al. (1999) - PSC cutoff of 28 for impairment
    # Reference: Murphy et al. (2016) - subclinical elevations predict risk
    z_psc = features['z_psc_total']
    if z_psc > 1.0:         # High behavioral problems
        risk_score += 2
    elif z_psc > 0.5:
        risk_score += 1
    elif z_psc < -0.5:      # Low behavioral problems (protective)
        risk_score -= 1

    # === EMOTIONAL DYSREGULATION CONTRIBUTION ===
    # Reference: Achenbach & Rescorla (2001) - internalizing/externalizing framework
    # Reference: Eisenberg et al. (2010) - emotion regulation and adjustment
    emotional_index = features['emotional_dysregulation_index']
    if emotional_index > 0.6:    # >60% emotional vs attention
        risk_score += 1
    elif emotional_index < 0.3:  # <30% emotional (protective)
        risk_score -= 1

    # === PHYSICAL ACTIVITY DEFICIT ===
    # Reference: WHO (2019) - ≥60 min moderate-vigorous activity daily
    # Reference: Tremblay et al. (2016) - sedentary behavior guidelines
    play_deficit = features['physical_play_deficit']
    if play_deficit > 0.7:       # <30% time in outdoor play
        risk_score += 1
    elif play_deficit < 0.3:     # >70% time in outdoor play (protective)
        risk_score -= 1

    # === FINAL CLASSIFICATION ===
    if risk_score >= 3:
        return RiskLevel.HIGH       # 2 (encoded)
    elif risk_score >= 0:
        return RiskLevel.MODERATE   # 1 (encoded)
    else:
        return RiskLevel.LOW        # 0 (encoded)
```

#### 3.5.3 Labeling Algorithm: Age Groups 18-25, 25-40

**Evidence Base for Risk Factors:**

| Risk Factor | Threshold | Evidence | Reference |
|-------------|-----------|----------|-----------|
| **Screen Time (z-score)** | >1.0 SD: High risk | Adults with >4-6 hours recreational screen time show elevated depression/anxiety | Madhav et al. (2017); Twenge et al. (2018) |
| | >0.5 SD: Moderate risk | Dose-response relationship persists in adults | Thomée (2018) |
| | <-0.5 SD: Protective | Moderate use associated with optimal wellbeing | Przybylski & Weinstein (2017) |
| **Distress Sum (z-score)** | >1.0 SD: High risk (+3) | PHQ-4 score ≥6 indicates moderate-severe distress | Kroenke et al. (2009); Löwe et al. (2010) |
| | >0.5 SD: Moderate risk (+2) | Subclinical distress predicts functional impairment | Ruiz et al. (2011) |
| | <-0.5 SD: Protective | Low distress indicates psychological resilience | Kroenke et al. (2009) |
| **Mental Health (WHO-5)** | >0.5 SD: Protective | WHO-5 >50 indicates positive wellbeing | Topp et al. (2015); Bech et al. (2003) |
| | <-0.5 SD: Risk factor | WHO-5 <28 suggests depressive symptoms | Topp et al. (2015) |
| **Self-Regulation** | >0.3: Protective | Mindfulness practice reduces screen-related stress | Throuvala et al. (2019); Calvete et al. (2017) |
| | <0.1: Risk factor | Poor self-regulation predicts problematic use | LaRose et al. (2010); Van Deursen et al. (2015) |

```python
def generate_label_adult(features: Dict) -> RiskLevel:
    """
    Generate risk label for adults (18-40) using z-score based composite scoring.

    Evidence-based risk factors:
    - Screen time: Thomée (2018), Madhav et al. (2017)
    - Psychological distress: Kroenke et al. (2009) [PHQ-4]
    - Mental wellbeing: Topp et al. (2015) [WHO-5]
    - Self-regulation: Throuvala et al. (2019)
    """
    risk_score = 0

    # === SCREEN TIME CONTRIBUTION ===
    # Reference: Thomée (2018) - screen time and mental health in young adults
    # Reference: Madhav et al. (2017) - association with depression
    z_screen = features['z_screen_time']
    if z_screen > 1.0:
        risk_score += 2
    elif z_screen > 0.5:
        risk_score += 1
    elif z_screen < -0.5:
        risk_score -= 1

    # === DISTRESS CONTRIBUTION (Higher weight) ===
    # Reference: Kroenke et al. (2009) - PHQ-4 validation, score ≥6 = yellow flag
    # Reference: Löwe et al. (2010) - PHQ-4 as ultra-brief screening
    # Higher weight (3 vs 2) reflects clinical significance of distress
    z_distress = features['z_distress_sum']
    if z_distress > 1.0:        # High distress has greater impact
        risk_score += 3
    elif z_distress > 0.5:
        risk_score += 2
    elif z_distress < -0.5:
        risk_score -= 1

    # === MENTAL HEALTH PROTECTIVE FACTOR ===
    # Reference: Topp et al. (2015) - WHO-5 systematic review
    # Reference: Bech et al. (2003) - WHO-5 as screening for depression
    z_mental = features['z_mental_health_score']
    if z_mental > 0.5:          # Good mental health protects
        risk_score -= 1
    elif z_mental < -0.5:       # Poor mental health increases risk
        risk_score += 1

    # === REGULATION BALANCE ===
    # Reference: Throuvala et al. (2019) - mindfulness and internet addiction
    # Reference: LaRose et al. (2010) - self-regulation and media habits
    regulation = features['regulation_balance']
    if regulation > 0.3:        # Good self-regulation protects
        risk_score -= 1
    elif regulation < 0.1:      # Poor regulation increases risk
        risk_score += 1

    # === FINAL CLASSIFICATION ===
    if risk_score >= 3:
        return RiskLevel.HIGH
    elif risk_score >= 0:
        return RiskLevel.MODERATE
    else:
        return RiskLevel.LOW
```

#### 3.5.4 Labeling Algorithm: Age Group 40+

**Evidence Base for Additional Risk Factors:**

| Risk Factor | Threshold | Evidence | Reference |
|-------------|-----------|----------|-----------|
| **Stress Dominance** | >0.6: High risk (+2) | High stress-to-WLB ratio predicts burnout and digital overuse | Maslach & Leiter (2016); Derks & Bakker (2014) |
| | >0.5: Moderate risk (+1) | Elevated stress without buffer increases vulnerability | Bakker & Demerouti (2017) |
| | <0.4: Protective | Work-life balance buffers against digital stress | Greenhaus & Allen (2011) |
| **Stress Level (z-score)** | >1.0 SD: Risk factor | High perceived stress linked to problematic technology use | Reinecke et al. (2017); Elhai et al. (2017) |
| | <-0.5 SD: Protective | Low stress associated with healthy digital habits | Sonnentag & Fritz (2015) |
| **Work-Life Balance** | Interaction with screen time | Technology blurring work-home boundaries increases stress | Derks et al. (2016); Boswell & Olson-Buchanan (2007) |

```python
def generate_label_40_plus(features: Dict) -> RiskLevel:
    """
    Generate risk label for older adults (40+).

    Evidence-based additional factors:
    - Work-life balance: Greenhaus & Allen (2011), Derks & Bakker (2014)
    - Stress: Maslach & Leiter (2016), Reinecke et al. (2017)
    - Technology boundaries: Derks et al. (2016)
    """
    # Start with base adult scoring
    # (includes screen time, distress, mental health, regulation)
    risk_score = compute_base_adult_score(features)

    # === STRESS-WLB CONTRIBUTION ===
    # Reference: Maslach & Leiter (2016) - burnout and work-life imbalance
    # Reference: Derks & Bakker (2014) - smartphone use and work-home interference
    stress_dominance = features['stress_dominance']
    if stress_dominance > 0.6:      # Stress dominates WLB
        risk_score += 2
    elif stress_dominance > 0.5:
        risk_score += 1
    elif stress_dominance < 0.4:    # Good WLB buffer
        risk_score -= 1

    # === Z-STRESS CONTRIBUTION ===
    # Reference: Reinecke et al. (2017) - stress and digital media recovery
    # Reference: Elhai et al. (2017) - problematic smartphone use and anxiety
    z_stress = features['z_stress']
    if z_stress > 1.0:
        risk_score += 1
    elif z_stress < -0.5:
        risk_score -= 1

    # === FINAL CLASSIFICATION ===
    if risk_score >= 3:
        return RiskLevel.HIGH
    elif risk_score >= 0:
        return RiskLevel.MODERATE
    else:
        return RiskLevel.LOW
```

#### 3.5.5 Summary of Evidence-Based Thresholds

| Age Group | Primary Risk Factors | Key Supporting Literature |
|-----------|---------------------|---------------------------|
| **8-17** | Screen time, PSC behavioral score, emotional dysregulation, physical activity deficit | AAP (2016), Twenge & Campbell (2018), Jellinek et al. (1999), WHO (2019) |
| **18-25** | Screen time, PHQ-4 distress, WHO-5 wellbeing, self-regulation capacity | Thomée (2018), Kroenke et al. (2009), Topp et al. (2015), Throuvala et al. (2019) |
| **25-40** | Same as 18-25 with adjusted population norms | Same references with age-adjusted thresholds |
| **40+** | All adult factors + stress dominance, work-life balance | Maslach & Leiter (2016), Derks & Bakker (2014), Reinecke et al. (2017) |

#### 3.5.6 Resulting Label Distributions

| Age Group | LOW | MODERATE | HIGH | Total |
|-----------|-----|----------|------|-------|
| 8-17 | 321 (59.8%) | 151 (28.1%) | 65 (12.1%) | 537 |
| 18-25 | 138 (47.9%) | 104 (36.1%) | 46 (16.0%) | 288 |
| 25-40 | 296 (48.9%) | 204 (33.7%) | 105 (17.4%) | 605 |
| 40+ | 312 (31.4%) | 531 (53.4%) | 152 (15.3%) | 995 |
| **Total** | **1,067 (44.0%)** | **990 (40.8%)** | **368 (15.2%)** | **2,425** |

### 3.6 Two-Channel Feature Selection

#### 3.6.1 Architecture Overview

Our two-channel approach ensures that:
1. **Critical features are never removed**: Domain-expert anchor features capture fundamental risk indicators
2. **Optimization can improve**: Algorithm-selected features add predictive power without losing essentials

```
Final Feature Set = Channel 1 (Anchors) ∪ Channel 2 (Algorithm-Selected)
```

#### 3.6.2 Channel 1: Anchor Features

Anchor features are selected based on:
- Strong theoretical foundation in literature
- Direct relationship to digital wellbeing outcomes
- High face validity for end users

| Age Group | Anchor Features | Rationale |
|-----------|-----------------|-----------|
| 8-17 | `screen_time_hours`, `psc_total`, `outdoor_play_hours` | Screen time is core construct; PSC captures behavioral issues; outdoor play is protective |
| 18-25 | `daily_screen_time_hours`, `mental_health_score`, `distress_sum` | Screen time is core; WHO-5 wellbeing is validated; distress combines anxiety+depression |
| 25-40 | `daily_screen_time_hours`, `mental_health_score`, `distress_sum` | Same rationale as 18-25 |
| 40+ | `daily_screen_time_hours`, `mental_health_score`, `stress_level` | Screen time is core; wellbeing matters; stress is key for this age group |

#### 3.6.3 Channel 2: Algorithm-Selected Features

Each algorithm selects features from the remaining engineered feature pool to maximize predictive performance.

**Selected Features by Algorithm:**

##### Age Group 8-17

| Algorithm | Selected Features | Count |
|-----------|-------------------|-------|
| GA | `attention_burden`, `emotional_dysregulation_index`, `executive_dysfunction_index` | 3 |
| QGA | `attention_psc`, `educational_ratio_mean`, `physical_play_deficit`, `cognitive_load_index`, `emotional_dysregulation_index` | 5 |
| ARISE | `attention_psc`, `attention_burden`, `emotional_dysregulation_index`, `z_psc_total` | 4 |
| META | `internalizing_psc`, `attention_burden`, `executive_dysfunction_index` | 3 |

##### Age Group 18-25

| Algorithm | Selected Features | Count |
|-----------|-------------------|-------|
| GA | `weekly_anxiety_score`, `weekly_depression_score`, `mindfulness_minutes_per_day` | 3 |
| QGA | `weekly_depression_score`, `mindfulness_minutes_per_day`, `depression_ratio`, `anxiety_screen_interaction`, `depression_screen_interaction`, `weekly_anxiety_score`, `distress_mean` | 7 |
| ARISE | `distress_mean`, `mindfulness_to_screen_ratio`, `self_regulation_buffer`, `z_screen_time` | 4 |
| META | `screen_dominance_ratio`, `z_distress_sum`, `z_mental_health_score` | 3 |

##### Age Group 25-40

| Algorithm | Selected Features | Count |
|-----------|-------------------|-------|
| GA | `weekly_anxiety_score`, `weekly_depression_score`, `mindfulness_minutes_per_day` | 3 |
| QGA | `distress_mean`, `regulation_balance`, `depression_ratio`, `screen_to_mental_health_ratio`, `depression_screen_interaction`, `distress_screen_interaction`, `z_screen_time`, `z_distress_sum` | 8 |
| ARISE | `weekly_anxiety_score`, `weekly_depression_score`, `mindfulness_minutes_per_day`, `distress_screen_interaction` | 4 |
| META | `weekly_anxiety_score`, `weekly_depression_score`, `mindfulness_minutes_per_day`, `distress_screen_interaction` | 4 |

##### Age Group 40+

| Algorithm | Selected Features | Count |
|-----------|-------------------|-------|
| GA | `average_screen_time`, `mindfulness_minutes_per_day`, `screen_to_mental_health_ratio`, `z_screen_time` | 4 |
| QGA | `weekly_anxiety_score`, `distress_sum`, `distress_mean`, `wlb_buffer`, `mindfulness_minutes_per_day`, `anxiety_ratio`, `stress_dominance`, `screen_dominance_ratio`, `screen_to_mental_health_ratio`, `wlb_to_screen_ratio`, `z_screen_time`, `z_stress` | 12 |
| ARISE | `average_screen_time`, `work_life_balance`, `screen_stress_ratio`, `screen_to_mental_health_ratio`, `z_stress` | 5 |
| META | `average_screen_time`, `mindfulness_minutes_per_day`, `distress_to_mental_health_ratio`, `screen_to_mental_health_ratio`, `z_screen_time` | 5 |

#### 3.6.4 Total Features per Configuration

| Age Group | Anchors | GA | QGA | ARISE | META |
|-----------|---------|----|----|-------|------|
| 8-17 | 3 | 3+3=6 | 3+5=8 | 3+4=7 | 3+3=6 |
| 18-25 | 3 | 3+3=6 | 3+7=10 | 3+4=7 | 3+3=6 |
| 25-40 | 3 | 3+3=6 | 3+8=11 | 3+4=7 | 3+4=7 |
| 40+ | 3 | 3+4=7 | 3+12=15 | 3+5=8 | 3+5=8 |

### 3.7 Feature Selection Algorithms

#### 3.7.1 Genetic Algorithm (GA)

**Overview**: Classical evolutionary algorithm that evolves a population of feature subsets through selection, crossover, and mutation.

**Pseudocode**:
```
Algorithm: Genetic Algorithm for Feature Selection
Input: Feature set F = {f1, f2, ..., fn}, fitness function eval()
Output: Optimal feature subset S*

1. Initialize population P = {random binary vectors of length n}
2. FOR generation = 1 to MAX_GENERATIONS:
   3. Evaluate fitness: fitness[i] = eval(decode(P[i]))
   4. Selection: parents = tournament_select(P, fitness)
   5. Crossover: offspring = single_point_crossover(parents)
   6. Mutation: mutate(offspring, mutation_rate=0.01)
   7. P = offspring
8. RETURN decode(best individual in P)
```

**Parameters**:
- Population size: 50
- Generations: 100
- Crossover rate: 0.8
- Mutation rate: 0.01
- Tournament size: 5

**Fitness Function**:
$$fitness(S) = \alpha \cdot I(S) - \beta \cdot R(S) - \gamma \cdot |S|$$

Where:
- $I(S)$ = Information content (variance × class separability)
- $R(S)$ = Redundancy (average pairwise correlation)
- $|S|$ = Feature count (parsimony penalty)

#### 3.7.2 Quantum-inspired Genetic Algorithm (QGA)

**Overview**: Extends GA with quantum-inspired representation using probability amplitudes, enabling better exploration of the search space.

**Key Differences from GA**:
1. **Quantum Representation**: Each gene is represented as a qubit with probability amplitudes $(\alpha, \beta)$ where $|\alpha|^2 + |\beta|^2 = 1$
2. **Superposition**: Features exist in superposition of selected/not-selected until observation
3. **Quantum Rotation Gate**: Updates based on comparison with best solution

**Pseudocode**:
```
Algorithm: Quantum-inspired Genetic Algorithm
Input: Feature set F, fitness function eval()
Output: Optimal feature subset S*

1. Initialize Q-population: Q[i][j] = (1/√2, 1/√2) for all i, j
2. FOR generation = 1 to MAX_GENERATIONS:
   3. Observe: P[i] = observe(Q[i])  // Collapse to binary
   4. Evaluate: fitness[i] = eval(decode(P[i]))
   5. Update best: if fitness[i] > best_fitness: best = P[i]
   6. Quantum rotation: Q = rotate(Q, best, rotation_angle)
7. RETURN decode(best)

Function rotate(Q, best, θ):
   FOR each qubit (i, j):
      Δθ = lookup_table(Q[i][j], best[j]) × θ
      Q[i][j] = rotation_gate(Q[i][j], Δθ)
```

**Quantum Rotation Gate**:
$$\begin{pmatrix} \alpha' \\ \beta' \end{pmatrix} = \begin{pmatrix} \cos(\Delta\theta) & -\sin(\Delta\theta) \\ \sin(\Delta\theta) & \cos(\Delta\theta) \end{pmatrix} \begin{pmatrix} \alpha \\ \beta \end{pmatrix}$$

**Parameters**:
- Population size: 50
- Generations: 100
- Initial rotation angle: 0.05π
- Rotation angle decay: 0.98 per generation

#### 3.7.3 ARISE (Adaptive Random Iterative Search Evolution)

**Overview**: A novel metaheuristic that combines random search with adaptive neighborhood exploration.

**Pseudocode**:
```
Algorithm: ARISE
Input: Feature set F, fitness function eval()
Output: Optimal feature subset S*

1. Initialize: S = random_subset(F)
2. best_fitness = eval(S)
3. FOR iteration = 1 to MAX_ITERATIONS:
   4. neighborhood_size = adaptive_size(iteration)
   5. FOR i = 1 to neighborhood_size:
      6. S' = perturb(S, perturbation_rate)
      7. fitness' = eval(S')
      8. IF fitness' > best_fitness:
         9. S = S'
         10. best_fitness = fitness'
   11. IF stagnation_detected():
      12. S = random_restart(S, restart_rate)
13. RETURN S
```

**Adaptive Components**:
- Neighborhood size decreases over iterations (exploration → exploitation)
- Perturbation rate adapts based on improvement rate
- Random restarts prevent local optima trapping

#### 3.7.4 META (Simple Metaheuristic Baseline)

**Overview**: A straightforward metaheuristic serving as a baseline comparison.

**Pseudocode**:
```
Algorithm: META
Input: Feature set F, fitness function eval()
Output: Optimal feature subset S*

1. Rank features by individual information gain
2. Initialize S = top-k features
3. FOR iteration = 1 to MAX_ITERATIONS:
   4. Try adding highest-ranked non-selected feature
   5. Try removing lowest-ranked selected feature
   6. Accept change if fitness improves
7. RETURN S
```

### 3.8 Correlation Analysis

#### 3.8.1 Classical Correlation Measures

**Pearson Correlation Coefficient**:
$$r_{xy} = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2}\sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}$$

**Spearman Rank Correlation**:
$$\rho = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$$

Where $d_i$ is the difference between ranks.

**High Correlation Threshold**: |r| > 0.7

#### 3.8.2 Quantum-Inspired Correlation Measures

**Quantum Mutual Information (QMI)**:

For features $X$ and $Y$, we compute QMI by:
1. Discretizing continuous values into bins
2. Computing joint probability distribution $P(X, Y)$
3. Constructing density matrix $\rho = \sum_{x,y} P(x,y)|xy\rangle\langle xy|$
4. Computing von Neumann entropy: $S(\rho) = -Tr(\rho \log_2 \rho)$
5. QMI = $S(\rho_X) + S(\rho_Y) - S(\rho_{XY})$

**Entanglement Measure**:

We compute entanglement using concurrence-like measure:
$$E(X, Y) = 2(1 - Tr(\rho_X^2))$$

Where $\rho_X$ is the reduced density matrix.

#### 3.8.3 Correlation Analysis Results

| Configuration | High Correlations (|r|>0.7) | Top Correlated Pairs |
|---------------|----------------------------|---------------------|
| 8-17 GA | 0 | Well-separated features |
| 8-17 QGA | 1 | psc_total ↔ attention_psc (0.81) |
| 8-17 ARISE | 3 | psc_total ↔ z_psc_total (1.0) |
| 18-25 QGA | 4 | distress_sum ↔ distress_mean (1.0) |
| 25-40 QGA | 3 | Various distress metrics |
| 40+ QGA | 5 | Stress/distress correlations |

**Quantum Entanglement Findings**:
- `screen_time ↔ emotional_dysregulation`: High entanglement (0.32) despite moderate linear correlation (0.45)
- `stress_dominance ↔ screen_time`: Entanglement 0.28 suggests non-linear interaction

### 3.9 Classification Models

#### 3.9.1 Classifier Configurations

| Classifier | Implementation | Key Hyperparameters |
|------------|---------------|---------------------|
| **Logistic Regression** | `sklearn.linear_model.LogisticRegression` | `max_iter=1000`, `solver='lbfgs'`, `multi_class='multinomial'` |
| **Random Forest** | `sklearn.ensemble.RandomForestClassifier` | `n_estimators=100`, `max_depth=None`, `min_samples_split=2` |
| **Gradient Boosting** | `sklearn.ensemble.GradientBoostingClassifier` | `n_estimators=100`, `learning_rate=0.1`, `max_depth=3` |
| **SVM** | `sklearn.svm.SVC` | `kernel='rbf'`, `C=1.0`, `probability=True` |
| **MLP** | `sklearn.neural_network.MLPClassifier` | `hidden_layer_sizes=(64, 32)`, `activation='relu'`, `max_iter=500` |

#### 3.9.2 Training Protocol

1. **Data Splitting**: 80% train / 20% test, stratified by label
2. **Feature Scaling**: StandardScaler (zero mean, unit variance) fit on train only
3. **Cross-Validation**: 5-fold stratified CV on training set
4. **Evaluation**: Accuracy, Precision, Recall, F1 (macro), ROC-AUC (OvR)

---

## 4. Experimental Setup

### 4.1 Hardware & Software

- **Platform**: Ubuntu Linux 22.04 LTS
- **Python**: 3.10
- **Key Libraries**: scikit-learn 1.3.0, numpy 1.24.0, pandas 2.0.0

### 4.2 Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Accuracy** | $\frac{TP + TN}{Total}$ | Overall correctness |
| **Precision** | $\frac{TP}{TP + FP}$ | Positive predictive value |
| **Recall** | $\frac{TP}{TP + FN}$ | Sensitivity |
| **F1 Score** | $\frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$ | Harmonic mean |
| **ROC-AUC** | Area under ROC curve | Discrimination ability |
| **CV Accuracy** | Mean accuracy across 5 folds | Generalization estimate |

### 4.3 Experimental Design

**Total Models Trained**: 80
- 4 age groups × 4 algorithms × 5 classifiers = 80 configurations

**Comparison Dimensions**:
1. Algorithm comparison (GA vs QGA vs ARISE vs META)
2. Classifier comparison (LogReg vs RF vs GB vs SVM vs MLP)
3. Age group comparison (8-17 vs 18-25 vs 25-40 vs 40+)
4. Feature engineering impact (RAW vs ENGINEERED)

---

## 5. Results

### 5.1 Overall Performance

#### 5.1.1 Best Models by Age Group

| Age Group | Algorithm | Classifier | Accuracy | F1 | ROC-AUC | CV Mean |
|-----------|-----------|------------|----------|-----|---------|---------|
| **8-17** | QGA | SVM | **97.2%** | 0.976 | 0.991 | 0.902 |
| **18-25** | ARISE | LogReg | **93.1%** | 0.897 | 0.982 | 0.870 |
| **25-40** | QGA | SVM | **89.3%** | 0.883 | 0.975 | 0.876 |
| **40+** | QGA | GradientBoosting | **96.0%** | 0.954 | 0.999 | 0.947 |

**Average Best Accuracy**: 93.9%

#### 5.1.2 Overall Statistics Across 80 Models

| Metric | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| Accuracy | 86.9% | 7.2% | 69.8% | 97.2% |
| F1 Score | 0.847 | 0.084 | 0.657 | 0.976 |
| ROC-AUC | 0.963 | 0.031 | 0.842 | 0.999 |
| CV Accuracy | 0.852 | 0.065 | 0.693 | 0.947 |

### 5.2 Algorithm Comparison

#### 5.2.1 Average Performance by Algorithm

| Algorithm | Accuracy | F1 | ROC-AUC | Avg Features |
|-----------|----------|-----|---------|--------------|
| **QGA** | **90.4%** | **0.888** | 0.976 | 11.0 |
| **META** | 89.2% | 0.873 | 0.971 | 6.75 |
| GA | 83.9% | 0.811 | 0.954 | 6.25 |
| ARISE | 84.2% | 0.817 | 0.956 | 7.25 |

**Key Finding**: QGA outperforms all other algorithms, achieving +6.2% higher accuracy than GA and +6.5% higher than ARISE. QGA also uses more features (11.0 vs 6-7), suggesting its quantum-inspired search effectively identifies complementary feature combinations.

#### 5.2.2 Algorithm Performance by Age Group

| Age Group | GA | QGA | ARISE | META | Best |
|-----------|-----|-----|-------|------|------|
| 8-17 | 93.5% | **97.2%** | 93.5% | 94.4% | QGA |
| 18-25 | 91.4% | 91.4% | **93.1%** | 93.1% | ARISE/META |
| 25-40 | 88.4% | **89.3%** | 89.3% | 89.3% | QGA |
| 40+ | 71.9% | **96.0%** | 72.4% | 91.0% | QGA |

### 5.3 Age Group Analysis

#### 5.3.1 Performance by Age Group

| Age Group | Mean Acc | Best Acc | Worst Acc | Std |
|-----------|----------|----------|-----------|-----|
| 8-17 | 93.6% | 97.2% | 90.7% | 2.1% |
| 18-25 | 86.6% | 93.1% | 77.6% | 4.8% |
| 25-40 | 86.9% | 89.3% | 82.6% | 2.1% |
| 40+ | 80.6% | 96.0% | 69.8% | 10.2% |

**Observations**:
1. **8-17 performs best**: Children's digital wellbeing risk is most predictable, likely due to clearer behavioral indicators (PSC scores, outdoor play)
2. **40+ has highest variance**: Some algorithms (QGA, META) perform excellently while others (GA, ARISE) struggle, suggesting complex feature interactions in this age group
3. **25-40 is most consistent**: Low variance indicates stable predictability across methods

#### 5.3.2 Label Distribution Impact

| Age Group | Majority Class | Class Imbalance | Impact on Performance |
|-----------|---------------|-----------------|----------------------|
| 8-17 | LOW (59.8%) | Moderate | High accuracy, good F1 |
| 18-25 | LOW (47.9%) | Low | Balanced performance |
| 25-40 | LOW (48.9%) | Low | Balanced performance |
| 40+ | MODERATE (53.4%) | Moderate | Variable performance |

### 5.4 Feature Engineering Impact

#### 5.4.1 RAW vs ENGINEERED Comparison

| Metric | RAW-only | ENGINEERED | Improvement |
|--------|----------|------------|-------------|
| **Average Accuracy** | 80.3% | 86.9% | **+6.58%** |
| **Average F1** | 0.780 | 0.860 | **+0.080** |
| Best Single Model | 93.5% | 97.2% | +3.7% |
| Models >90% Accuracy | 12/80 | 28/80 | +16 models |

#### 5.4.2 Impact by Algorithm

| Algorithm | RAW Acc | ENG Acc | Improvement |
|-----------|---------|---------|-------------|
| GA | 80.2% | 83.9% | +3.6% |
| **QGA** | 80.2% | 90.4% | **+10.1%** |
| ARISE | 80.4% | 84.2% | +3.7% |
| **META** | 80.4% | 89.2% | **+8.8%** |

**Key Finding**: QGA benefits most from feature engineering (+10.1%), suggesting quantum-inspired optimization is better able to leverage the richer, more complex engineered feature space.

#### 5.4.3 Impact by Age Group

| Age Group | RAW Acc | ENG Acc | Improvement |
|-----------|---------|---------|-------------|
| 8-17 | 92.0% | 93.6% | +1.5% |
| 18-25 | 84.5% | 86.6% | +2.1% |
| **25-40** | 69.3% | 86.9% | **+17.7%** |
| 40+ | 75.5% | 80.6% | +5.1% |

**Key Finding**: The 25-40 age group shows the largest improvement (+17.7%), indicating that derived features like `distress_screen_interaction` and `regulation_balance` capture risk signals not present in raw inputs for working adults.

#### 5.4.4 Top 10 Improvements from Feature Engineering

| Rank | Age Group | Algorithm | Classifier | RAW→ENG | Improvement |
|------|-----------|-----------|------------|---------|-------------|
| 1 | 25-40 | QGA | LogReg | 67.8%→88.4% | **+20.7%** |
| 2 | 25-40 | QGA | SVM | 68.6%→89.3% | **+20.7%** |
| 3 | 25-40 | GA | LogReg | 67.8%→87.6% | **+19.8%** |
| 4 | 40+ | QGA | RandomForest | 75.4%→95.0% | **+19.6%** |
| 5 | 40+ | QGA | GradientBoosting | 76.4%→96.0% | **+19.6%** |
| 6 | 25-40 | QGA | RandomForest | 68.6%→86.8% | +18.2% |
| 7 | 25-40 | ARISE | RandomForest | 68.6%→86.8% | +18.2% |
| 8 | 25-40 | META | RandomForest | 68.6%→86.8% | +18.2% |
| 9 | 25-40 | ARISE | MLP | 71.1%→89.3% | +18.2% |
| 10 | 25-40 | META | MLP | 71.1%→89.3% | +18.2% |

### 5.5 Detailed Model Performance

#### 5.5.1 Age Group 8-17: All 20 Configurations

| Algorithm | Classifier | Accuracy | F1 | Precision | Recall | ROC-AUC | CV Mean |
|-----------|------------|----------|-----|-----------|--------|---------|---------|
| GA | LogisticRegression | 93.5% | 0.914 | 0.904 | 0.926 | 0.987 | 0.907 |
| GA | RandomForest | 94.4% | 0.931 | 0.946 | 0.922 | 0.985 | 0.909 |
| GA | GradientBoosting | 92.6% | 0.903 | 0.930 | 0.891 | 0.986 | 0.884 |
| GA | SVM | 93.5% | 0.913 | 0.916 | 0.911 | 0.985 | 0.897 |
| GA | MLP | 94.4% | 0.910 | 0.910 | 0.910 | 0.988 | 0.893 |
| QGA | LogisticRegression | 96.3% | 0.968 | 0.963 | 0.974 | 0.990 | 0.916 |
| QGA | RandomForest | 96.3% | 0.946 | 0.961 | 0.938 | 0.991 | 0.907 |
| QGA | GradientBoosting | 91.7% | 0.884 | 0.899 | 0.874 | 0.984 | 0.923 |
| QGA | **SVM** | **97.2%** | **0.976** | 0.973 | 0.979 | 0.991 | 0.902 |
| QGA | MLP | 94.4% | 0.920 | 0.925 | 0.916 | 0.992 | 0.905 |
| ARISE | LogisticRegression | 93.5% | 0.923 | 0.921 | 0.926 | 0.989 | 0.902 |
| ARISE | RandomForest | 90.7% | 0.865 | 0.874 | 0.857 | 0.972 | 0.905 |
| ARISE | GradientBoosting | 92.6% | 0.903 | 0.930 | 0.891 | 0.986 | 0.879 |
| ARISE | SVM | 91.7% | 0.897 | 0.901 | 0.895 | 0.986 | 0.902 |
| ARISE | MLP | 93.5% | 0.913 | 0.916 | 0.911 | 0.986 | 0.911 |
| META | LogisticRegression | 93.5% | 0.924 | 0.918 | 0.932 | 0.987 | 0.907 |
| META | RandomForest | 93.5% | 0.896 | 0.938 | 0.876 | 0.992 | 0.905 |
| META | GradientBoosting | 90.7% | 0.861 | 0.889 | 0.843 | 0.990 | 0.888 |
| META | SVM | 94.4% | 0.931 | 0.946 | 0.922 | 0.990 | 0.911 |
| META | MLP | 92.6% | 0.905 | 0.908 | 0.906 | 0.977 | 0.914 |

#### 5.5.2 Age Group 18-25: All 20 Configurations

| Algorithm | Classifier | Accuracy | F1 | Precision | Recall | ROC-AUC | CV Mean |
|-----------|------------|----------|-----|-----------|--------|---------|---------|
| GA | LogisticRegression | 91.4% | 0.872 | 0.895 | 0.857 | 0.969 | 0.835 |
| GA | RandomForest | 82.8% | 0.797 | 0.871 | 0.769 | 0.965 | 0.826 |
| GA | GradientBoosting | 77.6% | 0.760 | 0.841 | 0.733 | 0.954 | 0.800 |
| GA | SVM | 87.9% | 0.856 | 0.906 | 0.829 | 0.960 | 0.874 |
| GA | MLP | 86.2% | 0.830 | 0.856 | 0.813 | 0.965 | 0.857 |
| QGA | LogisticRegression | 91.4% | 0.872 | 0.895 | 0.857 | 0.971 | 0.809 |
| QGA | RandomForest | 84.5% | 0.831 | 0.881 | 0.806 | 0.958 | 0.813 |
| QGA | GradientBoosting | 84.5% | 0.812 | 0.891 | 0.788 | 0.952 | 0.791 |
| QGA | SVM | 87.9% | 0.854 | 0.908 | 0.825 | 0.958 | 0.830 |
| QGA | MLP | 87.9% | 0.845 | 0.869 | 0.829 | 0.954 | 0.830 |
| ARISE | **LogisticRegression** | **93.1%** | **0.897** | 0.945 | 0.873 | 0.982 | 0.870 |
| ARISE | RandomForest | 77.6% | 0.759 | 0.752 | 0.767 | 0.950 | 0.813 |
| ARISE | GradientBoosting | 81.0% | 0.784 | 0.860 | 0.757 | 0.943 | 0.800 |
| ARISE | SVM | 87.9% | 0.856 | 0.906 | 0.829 | 0.975 | 0.874 |
| ARISE | MLP | 91.4% | 0.902 | 0.932 | 0.882 | 0.981 | 0.861 |
| META | LogisticRegression | 93.1% | 0.897 | 0.945 | 0.873 | 0.980 | 0.874 |
| META | RandomForest | 86.2% | 0.863 | 0.894 | 0.847 | 0.960 | 0.826 |
| META | GradientBoosting | 81.0% | 0.784 | 0.860 | 0.757 | 0.944 | 0.800 |
| META | SVM | 86.2% | 0.845 | 0.895 | 0.821 | 0.968 | 0.883 |
| META | MLP | 91.4% | 0.902 | 0.932 | 0.882 | 0.974 | 0.857 |

#### 5.5.3 Age Group 25-40: All 20 Configurations

| Algorithm | Classifier | Accuracy | F1 | Precision | Recall | ROC-AUC | CV Mean |
|-----------|------------|----------|-----|-----------|--------|---------|---------|
| GA | LogisticRegression | 87.6% | 0.865 | 0.874 | 0.857 | 0.965 | 0.839 |
| GA | RandomForest | 84.3% | 0.814 | 0.856 | 0.794 | 0.962 | 0.831 |
| GA | GradientBoosting | 82.6% | 0.793 | 0.827 | 0.775 | 0.954 | 0.853 |
| GA | SVM | 86.0% | 0.849 | 0.871 | 0.833 | 0.968 | 0.845 |
| GA | MLP | 88.4% | 0.872 | 0.880 | 0.865 | 0.976 | 0.866 |
| QGA | LogisticRegression | 88.4% | 0.871 | 0.881 | 0.863 | 0.971 | 0.857 |
| QGA | RandomForest | 86.8% | 0.836 | 0.862 | 0.821 | 0.972 | 0.888 |
| QGA | GradientBoosting | 87.6% | 0.869 | 0.885 | 0.857 | 0.975 | 0.915 |
| QGA | **SVM** | **89.3%** | **0.883** | 0.899 | 0.871 | 0.975 | 0.876 |
| QGA | MLP | 88.4% | 0.873 | 0.881 | 0.868 | 0.977 | 0.893 |
| ARISE | LogisticRegression | 86.0% | 0.838 | 0.857 | 0.825 | 0.966 | 0.835 |
| ARISE | RandomForest | 86.8% | 0.842 | 0.876 | 0.823 | 0.969 | 0.872 |
| ARISE | GradientBoosting | 86.8% | 0.850 | 0.866 | 0.839 | 0.970 | 0.911 |
| ARISE | SVM | 86.0% | 0.837 | 0.857 | 0.823 | 0.967 | 0.851 |
| ARISE | MLP | 89.3% | 0.895 | 0.911 | 0.883 | 0.975 | 0.862 |
| META | LogisticRegression | 86.0% | 0.838 | 0.857 | 0.825 | 0.966 | 0.835 |
| META | RandomForest | 86.8% | 0.842 | 0.876 | 0.823 | 0.969 | 0.872 |
| META | GradientBoosting | 86.8% | 0.850 | 0.866 | 0.839 | 0.970 | 0.911 |
| META | SVM | 86.0% | 0.837 | 0.857 | 0.823 | 0.967 | 0.851 |
| META | MLP | 89.3% | 0.895 | 0.911 | 0.883 | 0.975 | 0.862 |

#### 5.5.4 Age Group 40+: All 20 Configurations

| Algorithm | Classifier | Accuracy | F1 | Precision | Recall | ROC-AUC | CV Mean |
|-----------|------------|----------|-----|-----------|--------|---------|---------|
| GA | LogisticRegression | 69.8% | 0.657 | 0.716 | 0.634 | 0.842 | 0.709 |
| GA | RandomForest | 71.4% | 0.675 | 0.709 | 0.660 | 0.849 | 0.686 |
| GA | GradientBoosting | 69.8% | 0.673 | 0.696 | 0.659 | 0.854 | 0.693 |
| GA | SVM | 71.9% | 0.666 | 0.774 | 0.645 | 0.851 | 0.715 |
| GA | MLP | 70.9% | 0.665 | 0.747 | 0.646 | 0.844 | 0.705 |
| QGA | LogisticRegression | 83.4% | 0.824 | 0.827 | 0.821 | 0.962 | 0.828 |
| QGA | RandomForest | 95.0% | 0.949 | 0.962 | 0.937 | 0.995 | 0.925 |
| QGA | **GradientBoosting** | **96.0%** | **0.954** | 0.969 | 0.942 | 0.999 | 0.947 |
| QGA | SVM | 89.9% | 0.888 | 0.888 | 0.888 | 0.982 | 0.886 |
| QGA | MLP | 90.5% | 0.900 | 0.903 | 0.896 | 0.986 | 0.864 |
| ARISE | LogisticRegression | 71.4% | 0.680 | 0.756 | 0.651 | 0.845 | 0.702 |
| ARISE | RandomForest | 70.9% | 0.683 | 0.710 | 0.670 | 0.857 | 0.690 |
| ARISE | GradientBoosting | 70.4% | 0.674 | 0.688 | 0.665 | 0.853 | 0.701 |
| ARISE | SVM | 70.9% | 0.658 | 0.766 | 0.639 | 0.857 | 0.711 |
| ARISE | MLP | 72.4% | 0.684 | 0.760 | 0.663 | 0.846 | 0.730 |
| META | LogisticRegression | 83.9% | 0.813 | 0.836 | 0.796 | 0.956 | 0.817 |
| META | RandomForest | 93.0% | 0.912 | 0.921 | 0.904 | 0.986 | 0.894 |
| META | GradientBoosting | 91.0% | 0.897 | 0.904 | 0.893 | 0.987 | 0.916 |
| META | SVM | 88.4% | 0.870 | 0.879 | 0.863 | 0.979 | 0.867 |
| META | MLP | 91.0% | 0.901 | 0.890 | 0.914 | 0.990 | 0.902 |

---

## 6. Production Deployment

### 6.1 Model Persistence

Best models are saved for each age group:

```
/home/ubuntu/yogya/models/
├── manifest.json           # Model registry
├── 8-17/
│   ├── model.pkl          # QGA + SVM model
│   ├── scaler.pkl         # StandardScaler
│   └── config.json        # Feature names, accuracy
├── 18-25/
│   ├── model.pkl          # ARISE + LogReg model
│   ├── scaler.pkl
│   └── config.json
├── 25-40/
│   ├── model.pkl          # QGA + SVM model
│   ├── scaler.pkl
│   └── config.json
└── 40plus/
    ├── model.pkl          # QGA + GradientBoosting model
    ├── scaler.pkl
    └── config.json
```

### 6.2 Web Application Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FLASK WEB APPLICATION                   │
├─────────────────────────────────────────────────────────────┤
│  STARTUP:                                                    │
│  • Load all 4 models from /models/                          │
│  • Load scalers and feature configurations                  │
│  • Initialize FeatureEngineeringPipeline per age group      │
├─────────────────────────────────────────────────────────────┤
│  ENDPOINTS:                                                  │
│  • GET  /              → Landing page (age group selection) │
│  • GET  /assess/<age>  → Assessment form                    │
│  • POST /api/assess    → ML prediction endpoint             │
│  • GET  /about         → Methodology page                   │
├─────────────────────────────────────────────────────────────┤
│  /api/assess FLOW:                                          │
│  1. Receive user inputs (JSON)                              │
│  2. Create UserInput dataclass                              │
│  3. Engineer features via pipeline                          │
│  4. Load age-specific model                                 │
│  5. Scale features with saved scaler                        │
│  6. model.predict() → risk_level                            │
│  7. model.predict_proba() → confidence                      │
│  8. Generate personalized recommendations                   │
│  9. Return JSON response                                    │
└─────────────────────────────────────────────────────────────┘
```

### 6.3 API Response Format

```json
{
  "success": true,
  "risk_level": "MODERATE",
  "risk_score": 62.5,
  "feature_breakdown": {
    "Screen Dominance": 45.2,
    "Distress Level": 35.8,
    "Mental Wellbeing": 28.0,
    "Regulation Balance": 12.5,
    "Screen-Distress Impact": 42.1
  },
  "key_insights": [
    {"label": "Distress Sum", "value": "8.5", "interpretation": "Normal"},
    {"label": "Regulation Balance", "value": "0.125", "interpretation": "Low"}
  ],
  "recommendations": [
    {
      "category": "SCREEN_TIME",
      "text": "Consider reducing recreational screen time by 30 minutes daily",
      "severity": "moderate"
    }
  ],
  "model_used": true,
  "model_info": {
    "algorithm": "QGA",
    "classifier": "SVM",
    "accuracy": 0.893
  },
  "probabilities": {
    "LOW": 0.125,
    "MODERATE": 0.758,
    "HIGH": 0.117
  },
  "confidence": 0.758
}
```

### 6.4 Deployed Model Summary

| Age Group | Model | Accuracy | Features Used |
|-----------|-------|----------|---------------|
| 8-17 | QGA + SVM | 97.2% | screen_time_hours, psc_total, outdoor_play_hours, attention_psc, educational_ratio_mean, physical_play_deficit, cognitive_load_index, emotional_dysregulation_index |
| 18-25 | ARISE + LogReg | 93.1% | daily_screen_time_hours, mental_health_score, distress_sum, distress_mean, mindfulness_to_screen_ratio, self_regulation_buffer, z_screen_time |
| 25-40 | QGA + SVM | 89.3% | daily_screen_time_hours, mental_health_score, distress_sum, distress_mean, regulation_balance, depression_ratio, screen_to_mental_health_ratio, depression_screen_interaction, distress_screen_interaction, z_screen_time, z_distress_sum |
| 40+ | QGA + GB | 96.0% | daily_screen_time_hours, mental_health_score, stress_level, weekly_anxiety_score, distress_sum, distress_mean, wlb_buffer, mindfulness_minutes_per_day, anxiety_ratio, stress_dominance, screen_dominance_ratio, screen_to_mental_health_ratio, wlb_to_screen_ratio, z_screen_time, z_stress |

---

## 7. Discussion

### 7.1 Key Findings

1. **Quantum-inspired optimization excels**: QGA consistently outperforms classical GA, suggesting that quantum-inspired exploration better navigates complex feature spaces. The +10.1% improvement from feature engineering for QGA vs +3.6% for GA supports this.

2. **Age-stratified modeling is essential**: Performance varies significantly by age group (93.6% for 8-17 vs 80.6% for 40+), validating our hypothesis that risk factors are age-dependent.

3. **Feature engineering provides substantial value**: The +6.58% average improvement from engineered features demonstrates that derived features capture relationships not present in raw inputs. The 25-40 age group benefits most (+17.7%), likely because working adults' risk depends on complex screen-distress-regulation interactions.

4. **Two-channel architecture balances stability and optimization**: Anchor features ensure interpretability and domain validity, while algorithm-selected features improve predictive power.

### 7.2 Algorithm Analysis

**Why does QGA outperform?**

1. **Better exploration**: Quantum superposition allows simultaneous evaluation of multiple feature subsets
2. **Escaping local optima**: Quantum rotation provides gradual convergence, avoiding premature convergence
3. **Handling complex interactions**: QGA selects more features (11 vs 6-7), capturing feature interactions that simpler algorithms miss

**Why does ARISE underperform for 40+?**

The 40+ age group has the most complex feature space (24 engineered features) and highest label variance. ARISE's adaptive random search may not effectively explore this larger space, while QGA's quantum-inspired approach maintains exploration efficiency.

### 7.3 Clinical Implications

1. **Children (8-17)**: High predictability (97.2%) suggests clear behavioral indicators. PSC scores and outdoor play are highly discriminative.

2. **Young Adults (18-25)**: Moderate predictability (93.1%) with distress and screen-distress interaction as key factors.

3. **Working Adults (25-40)**: Feature engineering is critical (+17.7% improvement), suggesting complex lifestyle-digital interactions.

4. **Older Adults (40+)**: Stress-related features dominate; work-life balance is a key moderator.

---

## 8. Limitations & Future Work

### 8.1 Limitations

#### 8.1.1 Weak Supervision Constraints

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Z-score thresholds are heuristic | May not reflect clinical cutoffs | Future validation with clinical data |
| Labels are not ground truth | Model learns patterns in rules, not true risk | Cross-validation with held-out data |
| Rule weights are assumed | Different weights may change distributions | Sensitivity analysis planned |

#### 8.1.2 Data Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Self-reported inputs | Subject to recall bias, social desirability | Triangulation with objective measures |
| Cross-sectional data | Cannot establish causality | Longitudinal follow-up |
| Simplified scales | May lose clinical nuance | Integration with full validated scales |

#### 8.1.3 Methodological Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| No external validation | Unknown generalization to other populations | Multi-site validation study |
| Feature engineering is manual | May miss important derived features | Automated feature generation |
| Binary gender only | Does not capture gender diversity | Expanded gender options |

### 8.2 Future Work

1. **Clinical Validation**: Partner with mental health professionals to validate thresholds against clinical assessments

2. **Longitudinal Study**: Track participants over time to establish temporal relationships

3. **Full Scale Integration**: Implement complete PSC-17, GAD-7, PHQ-9, WHO-5 questionnaires

4. **Explainability**: Add SHAP/LIME explanations for model predictions

5. **Personalization**: Develop individual-level risk trajectories

6. **Multi-modal Data**: Integrate objective measures (app usage logs, sleep data, physiological signals)

---

## 9. Conclusion

We presented Bodh, a comprehensive framework for digital wellbeing risk assessment that addresses the fundamental challenge of absent ground-truth labels through weak supervision. Our key contributions include:

1. **A weak supervision framework** that generates training labels from literature-backed heuristic rules, enabling ML training without manual annotation

2. **A two-channel feature selection architecture** that preserves domain-critical anchor features while optimizing predictive power through metaheuristic algorithms

3. **Comprehensive feature engineering** that derives 19-24 features from 7-9 raw inputs per age group, capturing complex relationships like screen-distress interactions

4. **Empirical comparison of four feature selection algorithms**, demonstrating that Quantum-inspired Genetic Algorithm (QGA) consistently outperforms classical approaches

5. **Production deployment** of trained ML models in a web application for real-time risk assessment

Our best models achieve accuracies of 97.2% (children), 93.1% (young adults), 89.3% (adults), and 96.0% (older adults), with feature engineering providing a +6.58% average improvement over raw features. These results demonstrate that meaningful digital wellbeing risk assessment is achievable without ground-truth labels, opening new possibilities for scalable mental health screening.

---

## 10. Usage & Reproducibility

### 10.1 Installation

```bash
# Clone repository
git clone <repository_url>
cd yogya

# Install dependencies
pip install -r requirements.txt
```

### 10.2 Training Pipeline

```bash
# Train all 80 models
cd /home/ubuntu/yogya
python -c "
from pipeline.training import TrainingPipeline
pipeline = TrainingPipeline()
pipeline.train_all()
pipeline.save_results()
pipeline.print_summary()
"

# Results saved to:
# - /home/ubuntu/yogya/results/comparison_*.csv
# - /home/ubuntu/yogya/results/best_models_*.json
# - /home/ubuntu/yogya/models/ (best model per age group)
```

### 10.3 Web Application

```bash
cd /home/ubuntu/yogya/webapp
python app.py
# Access at http://localhost:5000
```

### 10.4 Project Structure

```
/home/ubuntu/yogya/
├── README.md                      # This documentation
├── requirements.txt               # Python dependencies
│
├── pipeline/
│   ├── __init__.py
│   ├── feature_engineering.py     # Feature engineering & weak labeling
│   ├── training.py                # ML training pipeline
│   ├── correlation_analysis.py    # Classical + quantum correlation
│   ├── evaluation.py              # Evaluation & visualization
│   ├── compare_features.py        # RAW vs ENGINEERED comparison
│   └── run_raw_only_pipeline.py   # RAW-only pipeline
│
├── codeall/                       # Feature selection algorithm implementations
│   ├── GA.py                      # Genetic Algorithm
│   ├── QGA.py                     # Quantum-inspired GA
│   ├── ARISE.py                   # Adaptive Random Iterative Search
│   └── META.py                    # Simple Metaheuristic
│
├── webapp/
│   ├── app.py                     # Flask application
│   ├── recommendations.py         # Personalized recommendations
│   └── templates/
│       ├── index.html             # Landing page
│       ├── assess.html            # Assessment form & results
│       └── about.html             # Methodology page
│
├── models/                        # Saved models (after training)
│   ├── manifest.json              # Model registry
│   ├── 8-17/                      # Best model for 8-17
│   ├── 18-25/                     # Best model for 18-25
│   ├── 25-40/                     # Best model for 25-40
│   └── 40plus/                    # Best model for 40+
│
├── results/                       # Training results
│   ├── comparison_*.csv           # Model comparison
│   ├── detailed_results_*.json    # Full metrics
│   ├── best_models_*.json         # Best model summary
│   ├── raw_only_results_*.csv     # RAW-only pipeline results
│   ├── raw_vs_engineered_*.json   # Comparison summary
│   └── correlation_reports/       # Correlation analysis
│
└── data/
    ├── age_8_17_features.csv      # Children dataset (537 samples)
    ├── age_18_25_features.csv     # Young adults (288 samples)
    ├── age_25_40_features.csv     # Adults (605 samples)
    └── age_40_plus_features.csv   # Older adults (995 samples)
```

---

## 11. References

### Validated Psychological Instruments

1. Jellinek, M. S., Murphy, J. M., & Burns, B. J. (1986). Brief screening tests for use in a pediatric practice. *Pediatrics, 78*(6), 1029-1035. **[PSC-17]**

2. Birmaher, B., Khetarpal, S., Brent, D., et al. (1997). The Screen for Child Anxiety Related Emotional Disorders (SCARED). *Journal of the American Academy of Child & Adolescent Psychiatry, 36*(4), 545-553. **[SCARED]**

3. Spitzer, R. L., Kroenke, K., Williams, J. B., & Löwe, B. (2006). A brief measure for assessing generalized anxiety disorder. *Archives of Internal Medicine, 166*(10), 1092-1097. **[GAD-7]**

4. Kroenke, K., Spitzer, R. L., & Williams, J. B. (2001). The PHQ-9: validity of a brief depression severity measure. *Journal of General Internal Medicine, 16*(9), 606-613. **[PHQ-9]**

5. Topp, C. W., Østergaard, S. D., Søndergaard, S., & Bech, P. (2015). The WHO-5 Well-Being Index: a systematic review of the literature. *Psychotherapy and Psychosomatics, 84*(3), 167-176. **[WHO-5]**

### Feature Selection & Machine Learning

6. Holland, J. H. (1992). *Adaptation in natural and artificial systems*. MIT Press. **[Genetic Algorithm]**

7. Han, K. H., & Kim, J. H. (2002). Quantum-inspired evolutionary algorithm for a class of combinatorial optimization. *IEEE Transactions on Evolutionary Computation, 6*(6), 580-593. **[Quantum-inspired GA]**

8. Ratner, A., De Sa, C., Wu, S., Selsam, D., & Ré, C. (2016). Data programming: Creating large training sets, quickly. *Advances in Neural Information Processing Systems, 29*. **[Weak Supervision]**

### Digital Wellbeing

9. Twenge, J. M., & Campbell, W. K. (2018). Associations between screen time and lower psychological well-being among children and adolescents. *Preventive Medicine Reports, 12*, 271-283.

10. Orben, A., & Przybylski, A. K. (2019). The association between adolescent well-being and digital technology use. *Nature Human Behaviour, 3*(2), 173-182.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{bodh2024,
  title={Bodh: A Weak Supervision Framework for Digital Wellbeing Risk Assessment Using Metaheuristic Feature Selection},
  author={[Authors]},
  year={2024},
  note={GitHub repository}
}
```

---

## License

This project is for academic and research purposes. See LICENSE file for details.

---

*"बोध - Awareness is the first step toward transformation"*
