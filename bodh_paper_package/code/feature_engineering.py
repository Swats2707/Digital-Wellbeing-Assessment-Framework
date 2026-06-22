"""
Feature Engineering Pipeline for Digital Wellbeing Risk Assessment

This module handles:
1. User input validation
2. Feature engineering (raw -> derived)
3. Weak label generation
4. Feature selection per algorithm (GA, QGA, ARISE, META)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum


# =============================================================================
# CONSTANTS AND CONFIGURATION
# =============================================================================

class AgeGroup(Enum):
    CHILDREN = "8-17"
    EMERGING_ADULT = "18-25"
    ADULT = "25-40"
    OLDER_ADULT = "40+"


class RiskLevel(Enum):
    LOW = 0
    MODERATE = 1
    HIGH = 2


class Algorithm(Enum):
    GA = "GA"
    QGA = "QGA"
    ARISE = "ARISE"
    META = "META"


# Age vulnerability multipliers for children (8-17)
AGE_VULNERABILITY_8_17 = {
    8: 1.45, 9: 1.40, 10: 1.35, 11: 1.30,
    12: 1.25, 13: 1.15, 14: 1.10, 15: 1.05,
    16: 1.02, 17: 1.00
}


# =============================================================================
# FEATURE CONFIGURATION
# =============================================================================

# =============================================================================
# FEATURE CONFIGURATION - Two-Channel Architecture
# Channel 1: ANCHOR features (always retained, research-backed)
# Channel 2: ALGORITHM-SELECTED features (from actual GA/QGA/ARISE/META outputs)
# =============================================================================

FEATURE_CONFIG = {
    # =========================================================================
    # AGE GROUP 8-17 (Children/Adolescents)
    # =========================================================================
    "8-17": {
        "anchors": ["screen_time_hours", "psc_total", "outdoor_play_hours"],
        "GA": [
            "attention_burden",
            "emotional_dysregulation_index",
            "executive_dysfunction_index"
        ],
        "QGA": [
            "attention_psc",
            "educational_ratio_mean",
            "physical_play_deficit",
            "cognitive_load_index",
            "emotional_dysregulation_index"
        ],
        "ARISE": [
            "attention_psc",
            "attention_burden",
            "emotional_dysregulation_index",
            "z_psc_total"
        ],
        "META": [
            "internalizing_psc",
            "attention_burden",
            "executive_dysfunction_index"
        ],
    },
    # =========================================================================
    # AGE GROUP 18-25 (Young Adults)
    # =========================================================================
    "18-25": {
        "anchors": ["daily_screen_time_hours", "mental_health_score", "distress_sum"],
        "GA": [
            "weekly_anxiety_score",
            "weekly_depression_score",
            "mindfulness_minutes_per_day"
        ],
        "QGA": [
            "weekly_depression_score",
            "mindfulness_minutes_per_day",
            "depression_ratio",
            "anxiety_screen_interaction",
            "depression_screen_interaction",
            "weekly_anxiety_score",
            "distress_mean"
        ],
        "ARISE": [
            "distress_mean",
            "mindfulness_to_screen_ratio",
            "self_regulation_buffer",
            "z_screen_time"
        ],
        "META": [
            "screen_dominance_ratio",
            "z_distress_sum",
            "z_mental_health_score"
        ],
    },
    # =========================================================================
    # AGE GROUP 25-40 (Working Adults)
    # =========================================================================
    "25-40": {
        "anchors": ["daily_screen_time_hours", "mental_health_score", "distress_sum"],
        "GA": [
            "weekly_anxiety_score",
            "weekly_depression_score",
            "mindfulness_minutes_per_day"
        ],
        "QGA": [
            "distress_mean",
            "regulation_balance",
            "depression_ratio",
            "screen_to_mental_health_ratio",
            "depression_screen_interaction",
            "distress_screen_interaction",
            "z_screen_time",
            "z_distress_sum"
        ],
        "ARISE": [
            "weekly_anxiety_score",
            "weekly_depression_score",
            "mindfulness_minutes_per_day",
            "distress_screen_interaction"
        ],
        "META": [
            "weekly_anxiety_score",
            "weekly_depression_score",
            "mindfulness_minutes_per_day",
            "distress_screen_interaction"
        ],
    },
    # =========================================================================
    # AGE GROUP 40+ (Older Adults)
    # =========================================================================
    "40+": {
        "anchors": ["daily_screen_time_hours", "mental_health_score", "stress_level"],
        "GA": [
            "average_screen_time",
            "mindfulness_minutes_per_day",
            "screen_to_mental_health_ratio",
            "z_screen_time"
        ],
        "QGA": [
            "weekly_anxiety_score",
            "distress_sum",
            "distress_mean",
            "wlb_buffer",
            "mindfulness_minutes_per_day",
            "anxiety_ratio",
            "stress_dominance",
            "screen_dominance_ratio",
            "screen_to_mental_health_ratio",
            "wlb_to_screen_ratio",
            "z_screen_time",
            "z_stress"
        ],
        "ARISE": [
            "average_screen_time",
            "work_life_balance",
            "screen_stress_ratio",
            "screen_to_mental_health_ratio",
            "z_stress"
        ],
        "META": [
            "average_screen_time",
            "mindfulness_minutes_per_day",
            "distress_to_mental_health_ratio",
            "screen_to_mental_health_ratio",
            "z_screen_time"
        ],
    }
}


# Population statistics for z-score normalization (from training data)
# Updated to match actual training data statistics
POPULATION_STATS = {
    "8-17": {
        "screen_time_hours": {"mean": 3.06, "std": 1.22},  # From training data
        "psc_total": {"mean": 37.57, "std": 11.64},        # From training data
        "outdoor_play_hours": {"mean": 4.72, "std": 1.29}, # From training data
    },
    "18-25": {
        "daily_screen_time_hours": {"mean": 6.0, "std": 2.5},
        "distress_sum": {"mean": 15, "std": 8},
        "mental_health_score": {"mean": 55, "std": 20},
    },
    "25-40": {
        "daily_screen_time_hours": {"mean": 6.5, "std": 2.5},
        "distress_sum": {"mean": 18, "std": 10},
        "mental_health_score": {"mean": 50, "std": 20},
    },
    "40+": {
        "daily_screen_time_hours": {"mean": 5.5, "std": 2.5},
        "stress_level": {"mean": 5.5, "std": 2.0},
        "mental_health_score": {"mean": 55, "std": 18},
        "distress_sum": {"mean": 15, "std": 8},
    }
}


# =============================================================================
# USER INPUT SCHEMAS
# =============================================================================

@dataclass
class UserInput_8_17:
    """User input schema for children (8-17)"""
    age: int
    gender: str
    screen_time_hours: float
    outdoor_play_hours: float
    educational_ratio: float  # 0-1
    # PSC-9 subscales (sum of 3 questions each, 0-6 range)
    attention_score: int      # 0-6
    internalizing_score: int  # 0-6
    externalizing_score: int  # 0-6
    # SCAS-5 (sum of 5 questions, 0-15 range)
    anxiety_score: int        # 0-15


@dataclass
class UserInput_18_25:
    """User input schema for emerging adults (18-25)"""
    age: int
    gender: str
    daily_screen_time_hours: float
    mindfulness_minutes: float
    # PHQ-4 (2 anxiety + 2 depression questions, 0-3 each)
    anxiety_score: int     # 0-6
    depression_score: int  # 0-6
    mental_health_score: float  # 1-100


@dataclass
class UserInput_25_40:
    """User input schema for adults (25-40)"""
    age: int
    gender: str
    daily_screen_time_hours: float
    mindfulness_minutes: float
    anxiety_score: int     # 0-6
    depression_score: int  # 0-6
    mental_health_score: float  # 1-100


@dataclass
class UserInput_40_Plus:
    """User input schema for older adults (40+)"""
    age: int
    gender: str
    daily_screen_time_hours: float
    mindfulness_minutes: float
    work_life_balance: float  # 1-10
    stress_level: float       # 1-10
    anxiety_score: int        # 0-6
    depression_score: int     # 0-6
    mental_health_score: float  # 1-100


# =============================================================================
# FEATURE ENGINEERING FUNCTIONS
# =============================================================================

def engineer_features_8_17(user_input: UserInput_8_17) -> Dict[str, float]:
    """
    Engineer all features for age group 8-17.

    Parameters:
    -----------
    user_input : UserInput_8_17
        Raw user inputs

    Returns:
    --------
    Dict[str, float] : All engineered features
    """
    features = {}

    # Raw features
    features['age'] = user_input.age
    features['gender'] = 1 if user_input.gender.lower() in ['m', 'male'] else 0
    features['screen_time_hours'] = user_input.screen_time_hours
    features['outdoor_play_hours'] = user_input.outdoor_play_hours
    features['educational_ratio_mean'] = user_input.educational_ratio

    # PSC subscales - scale user input (0-6) to match training data ranges
    # Training data: attention_psc (0-10), internalizing_psc (0-11), externalizing_psc (0-16)
    features['attention_psc'] = user_input.attention_score * (10/6)
    features['internalizing_psc'] = user_input.internalizing_score * (11/6)
    features['externalizing_psc'] = user_input.externalizing_score * (16/6)

    # PSC total: Training data has full PSC-35 total (not sum of subscales)
    # Linear regression from training: psc_total = 1.84 * subscale_sum + 5.5 (R²=0.83)
    subscale_sum = features['attention_psc'] + features['internalizing_psc'] + features['externalizing_psc']
    features['psc_total'] = 1.84 * subscale_sum + 5.5

    # Anxiety features
    features['spence_anxiety_mean'] = user_input.anxiety_score / 5.0
    features['spence_anxiety_sum'] = user_input.anxiety_score

    # Derived ratios
    screen_outdoor_sum = user_input.screen_time_hours + user_input.outdoor_play_hours + 0.1
    features['screen_dominance_ratio'] = user_input.screen_time_hours / screen_outdoor_sum
    features['outdoor_play_ratio'] = user_input.outdoor_play_hours / screen_outdoor_sum
    features['physical_play_deficit'] = 1 - features['outdoor_play_ratio']

    # Cognitive and behavioral indices
    features['cognitive_load_index'] = (user_input.screen_time_hours *
                                        (1 - user_input.educational_ratio))

    psc_safe = features['psc_total'] + 1  # Avoid division by zero
    features['attention_burden'] = features['attention_psc'] / psc_safe
    features['internalizing_burden'] = features['internalizing_psc'] / psc_safe
    features['externalizing_burden'] = features['externalizing_psc'] / psc_safe
    features['emotional_dysregulation_index'] = ((features['internalizing_psc'] +
                                                  features['externalizing_psc']) / psc_safe)
    features['executive_dysfunction_index'] = ((features['attention_psc'] +
                                                features['externalizing_psc']) / psc_safe)

    # Interaction terms
    features['anxiety_screen_interaction'] = (features['spence_anxiety_mean'] *
                                              features['screen_dominance_ratio'])

    # Z-scores
    stats = POPULATION_STATS["8-17"]
    features['z_screen_time'] = ((user_input.screen_time_hours - stats['screen_time_hours']['mean']) /
                                  stats['screen_time_hours']['std'])
    features['z_psc_total'] = ((features['psc_total'] - stats['psc_total']['mean']) /
                               stats['psc_total']['std'])

    return features


def engineer_features_18_25(user_input: UserInput_18_25) -> Dict[str, float]:
    """
    Engineer all features for age group 18-25.
    """
    features = {}

    # Raw features
    features['age'] = user_input.age
    features['gender'] = 1 if user_input.gender.lower() in ['m', 'male'] else 0
    features['daily_screen_time_hours'] = user_input.daily_screen_time_hours
    features['mindfulness_minutes'] = user_input.mindfulness_minutes
    features['mindfulness_minutes_per_day'] = user_input.mindfulness_minutes
    features['mental_health_score'] = user_input.mental_health_score

    # Scale PHQ-4 to weekly equivalent
    features['weekly_anxiety_score'] = user_input.anxiety_score * 3.5
    features['weekly_depression_score'] = user_input.depression_score * 3.5

    # Distress metrics
    features['distress_sum'] = features['weekly_anxiety_score'] + features['weekly_depression_score']
    features['distress_mean'] = features['distress_sum'] / 2

    # Ratios
    distress_safe = features['distress_sum'] + 1
    features['anxiety_ratio'] = features['weekly_anxiety_score'] / distress_safe
    features['depression_ratio'] = features['weekly_depression_score'] / distress_safe

    # Screen-mindfulness balance
    mindfulness_hours = user_input.mindfulness_minutes / 60
    features['screen_to_mindfulness_ratio'] = (user_input.daily_screen_time_hours /
                                                (mindfulness_hours + 0.1))
    features['mindfulness_to_screen_ratio'] = (mindfulness_hours /
                                                (user_input.daily_screen_time_hours + 0.1))

    # Regulation balance
    screen_mins = user_input.daily_screen_time_hours * 60
    features['regulation_balance'] = (user_input.mindfulness_minutes /
                                      (screen_mins + user_input.mindfulness_minutes + 1))

    # Mental health ratios
    mh_safe = user_input.mental_health_score + 1
    features['screen_to_mental_health_ratio'] = user_input.daily_screen_time_hours / mh_safe
    features['distress_to_mental_health_ratio'] = features['distress_sum'] / mh_safe

    # Self-regulation buffer
    features['self_regulation_buffer'] = (features['regulation_balance'] *
                                           user_input.mental_health_score / 100)

    # Screen dominance
    features['screen_dominance_ratio'] = (user_input.daily_screen_time_hours /
                                           (user_input.daily_screen_time_hours +
                                            mindfulness_hours + 0.1))

    # Interaction terms
    features['anxiety_screen_interaction'] = (features['anxiety_ratio'] *
                                               user_input.daily_screen_time_hours)
    features['depression_screen_interaction'] = (features['depression_ratio'] *
                                                  user_input.daily_screen_time_hours)

    # Z-scores
    stats = POPULATION_STATS["18-25"]
    features['z_screen_time'] = ((user_input.daily_screen_time_hours -
                                  stats['daily_screen_time_hours']['mean']) /
                                 stats['daily_screen_time_hours']['std'])
    features['z_distress_sum'] = ((features['distress_sum'] - stats['distress_sum']['mean']) /
                                  stats['distress_sum']['std'])
    features['z_mental_health_score'] = ((user_input.mental_health_score -
                                          stats['mental_health_score']['mean']) /
                                         stats['mental_health_score']['std'])

    return features


def engineer_features_25_40(user_input: UserInput_25_40) -> Dict[str, float]:
    """
    Engineer all features for age group 25-40.
    Similar to 18-25 with additional distress_screen_interaction.
    """
    # Start with 18-25 features (same base inputs)
    input_18_25 = UserInput_18_25(
        age=user_input.age,
        gender=user_input.gender,
        daily_screen_time_hours=user_input.daily_screen_time_hours,
        mindfulness_minutes=user_input.mindfulness_minutes,
        anxiety_score=user_input.anxiety_score,
        depression_score=user_input.depression_score,
        mental_health_score=user_input.mental_health_score
    )
    features = engineer_features_18_25(input_18_25)

    # Additional 25-40 specific features
    features['distress_screen_interaction'] = (features['distress_sum'] *
                                                user_input.daily_screen_time_hours)

    # Update z-scores with 25-40 population stats
    stats = POPULATION_STATS["25-40"]
    features['z_screen_time'] = ((user_input.daily_screen_time_hours -
                                  stats['daily_screen_time_hours']['mean']) /
                                 stats['daily_screen_time_hours']['std'])
    features['z_distress_sum'] = ((features['distress_sum'] - stats['distress_sum']['mean']) /
                                  stats['distress_sum']['std'])

    return features


def engineer_features_40_plus(user_input: UserInput_40_Plus) -> Dict[str, float]:
    """
    Engineer all features for age group 40+.
    """
    features = {}

    # Raw features
    features['age'] = user_input.age
    features['gender'] = 1 if user_input.gender.lower() in ['m', 'male'] else 0
    features['daily_screen_time_hours'] = user_input.daily_screen_time_hours
    features['average_screen_time'] = user_input.daily_screen_time_hours  # Alias
    features['mindfulness_minutes'] = user_input.mindfulness_minutes
    features['mindfulness_minutes_per_day'] = user_input.mindfulness_minutes
    features['work_life_balance'] = user_input.work_life_balance
    features['stress_level'] = user_input.stress_level
    features['mental_health_score'] = user_input.mental_health_score

    # Weekly scores (scaled from PHQ-4)
    features['weekly_anxiety_score'] = user_input.anxiety_score * 3.5
    features['weekly_depression_score'] = user_input.depression_score * 3.5

    # Distress metrics
    features['distress_sum'] = features['weekly_anxiety_score'] + features['weekly_depression_score']
    features['distress_mean'] = features['distress_sum'] / 2

    # Ratios
    distress_safe = features['distress_sum'] + 1
    features['anxiety_ratio'] = features['weekly_anxiety_score'] / distress_safe
    features['depression_ratio'] = features['weekly_depression_score'] / distress_safe

    # Stress and WLB metrics
    stress_wlb_sum = user_input.stress_level + user_input.work_life_balance + 0.1
    features['stress_dominance'] = user_input.stress_level / stress_wlb_sum
    features['wlb_buffer'] = user_input.work_life_balance / stress_wlb_sum

    # Screen-stress interactions
    features['screen_stress_ratio'] = (user_input.stress_level *
                                        user_input.daily_screen_time_hours / 10)
    features['stress_screen_ratio'] = user_input.daily_screen_time_hours / (user_input.stress_level + 0.1)

    # Screen-WLB ratios
    features['screen_to_wlb_ratio'] = user_input.daily_screen_time_hours / (user_input.work_life_balance + 0.1)
    features['wlb_to_screen_ratio'] = user_input.work_life_balance / (user_input.daily_screen_time_hours + 0.1)

    # Mental health ratios
    mh_safe = user_input.mental_health_score + 1
    features['screen_to_mental_health_ratio'] = user_input.daily_screen_time_hours / mh_safe
    features['distress_to_mental_health_ratio'] = features['distress_sum'] / mh_safe

    # Screen dominance
    mindfulness_hours = user_input.mindfulness_minutes / 60
    features['screen_dominance_ratio'] = (user_input.daily_screen_time_hours /
                                           (user_input.daily_screen_time_hours +
                                            mindfulness_hours + 0.1))

    # Regulation balance (includes WLB)
    screen_mins = user_input.daily_screen_time_hours * 60
    wlb_mins = user_input.work_life_balance * 6  # Scale 1-10 to minutes equivalent
    features['regulation_balance'] = ((user_input.mindfulness_minutes + wlb_mins) /
                                       (screen_mins + user_input.mindfulness_minutes + wlb_mins + 1))

    # Z-scores
    stats = POPULATION_STATS["40+"]
    features['z_screen_time'] = ((user_input.daily_screen_time_hours -
                                  stats['daily_screen_time_hours']['mean']) /
                                 stats['daily_screen_time_hours']['std'])
    features['z_stress'] = ((user_input.stress_level - stats['stress_level']['mean']) /
                            stats['stress_level']['std'])
    features['z_mental_health_score'] = ((user_input.mental_health_score -
                                          stats['mental_health_score']['mean']) /
                                         stats['mental_health_score']['std'])
    features['z_distress_sum'] = ((features['distress_sum'] - stats['distress_sum']['mean']) /
                                  stats['distress_sum']['std'])

    return features


# =============================================================================
# LABELING FUNCTIONS (Percentile-based for balanced distribution)
# =============================================================================

def label_8_17(features: Dict[str, float]) -> int:
    """
    Generate weak label for age 8-17 using z-score based thresholds.
    Aims for ~30% LOW, ~40% MODERATE, ~30% HIGH distribution.
    """
    # Use z-scores as primary indicators (already normalized)
    z_screen = features.get('z_screen_time', 0)
    z_psc = features.get('z_psc_total', 0)

    # Compute composite risk score
    risk_score = 0

    # Screen time contribution
    if z_screen > 1.0:
        risk_score += 2
    elif z_screen > 0.5:
        risk_score += 1
    elif z_screen < -0.5:
        risk_score -= 1

    # PSC contribution
    if z_psc > 1.0:
        risk_score += 2
    elif z_psc > 0.5:
        risk_score += 1
    elif z_psc < -0.5:
        risk_score -= 1

    # Emotional dysregulation (mean ~0.33, use relative thresholds)
    emo_dysreg = features.get('emotional_dysregulation_index', 0.33)
    if emo_dysreg > 0.40:
        risk_score += 1
    elif emo_dysreg < 0.28:
        risk_score -= 1

    # Screen dominance
    screen_dom = features.get('screen_dominance_ratio', 0.5)
    if screen_dom > 0.65:
        risk_score += 1
    elif screen_dom < 0.40:
        risk_score -= 1

    # Outdoor play (protective factor)
    outdoor = features.get('outdoor_play_hours', 3)
    if outdoor > 4:
        risk_score -= 1
    elif outdoor < 2:
        risk_score += 1

    # Map score to risk level
    if risk_score >= 3:
        return RiskLevel.HIGH.value
    elif risk_score >= 0:
        return RiskLevel.MODERATE.value
    else:
        return RiskLevel.LOW.value


def label_18_25(features: Dict[str, float]) -> int:
    """
    Generate weak label for age 18-25 using z-score based thresholds.
    """
    risk_score = 0

    # Z-scores
    z_screen = features.get('z_screen_time', 0)
    z_distress = features.get('z_distress_sum', 0)
    z_mh = features.get('z_mental_health_score', 0)

    # Screen time
    if z_screen > 1.0:
        risk_score += 2
    elif z_screen > 0.5:
        risk_score += 1
    elif z_screen < -0.5:
        risk_score -= 1

    # Distress (higher is worse)
    if z_distress > 1.0:
        risk_score += 2
    elif z_distress > 0.5:
        risk_score += 1
    elif z_distress < -0.5:
        risk_score -= 1

    # Mental health (higher is better, so invert)
    if z_mh < -1.0:
        risk_score += 2
    elif z_mh < -0.5:
        risk_score += 1
    elif z_mh > 0.5:
        risk_score -= 1

    # Screen dominance
    screen_dom = features.get('screen_dominance_ratio', 0.5)
    if screen_dom > 0.85:
        risk_score += 1
    elif screen_dom < 0.7:
        risk_score -= 1

    # Distress-mental health ratio
    distress_mh_ratio = features.get('distress_to_mental_health_ratio', 0.4)
    if distress_mh_ratio > 0.5:
        risk_score += 1
    elif distress_mh_ratio < 0.3:
        risk_score -= 1

    if risk_score >= 3:
        return RiskLevel.HIGH.value
    elif risk_score >= 0:
        return RiskLevel.MODERATE.value
    else:
        return RiskLevel.LOW.value


def label_25_40(features: Dict[str, float]) -> int:
    """
    Generate weak label for age 25-40 using z-score based thresholds.
    """
    risk_score = 0

    z_screen = features.get('z_screen_time', 0)
    z_distress = features.get('z_distress_sum', 0)
    z_mh = features.get('z_mental_health_score', 0)

    # Screen time
    if z_screen > 1.0:
        risk_score += 2
    elif z_screen > 0.5:
        risk_score += 1
    elif z_screen < -0.5:
        risk_score -= 1

    # Distress
    if z_distress > 1.0:
        risk_score += 2
    elif z_distress > 0.5:
        risk_score += 1
    elif z_distress < -0.5:
        risk_score -= 1

    # Mental health (invert - higher is better)
    if z_mh < -1.0:
        risk_score += 2
    elif z_mh < -0.5:
        risk_score += 1
    elif z_mh > 0.5:
        risk_score -= 1

    # Distress-screen interaction (if available)
    distress_interact = features.get('distress_screen_interaction', 0)
    # Mean is ~120 based on data (distress ~20 * screen ~6)
    if distress_interact > 150:
        risk_score += 1
    elif distress_interact < 80:
        risk_score -= 1

    # Regulation balance (if available) - higher is better
    reg_balance = features.get('regulation_balance', 0.1)
    if reg_balance > 0.15:
        risk_score -= 1
    elif reg_balance < 0.05:
        risk_score += 1

    if risk_score >= 3:
        return RiskLevel.HIGH.value
    elif risk_score >= 0:
        return RiskLevel.MODERATE.value
    else:
        return RiskLevel.LOW.value


def label_40_plus(features: Dict[str, float]) -> int:
    """
    Generate weak label for age 40+ using z-score based thresholds.
    """
    risk_score = 0

    z_screen = features.get('z_screen_time', 0)
    z_distress = features.get('z_distress_sum', 0)
    z_mh = features.get('z_mental_health_score', 0)
    z_stress = features.get('z_stress', 0)

    # Screen time
    if z_screen > 1.0:
        risk_score += 2
    elif z_screen > 0.5:
        risk_score += 1
    elif z_screen < -0.5:
        risk_score -= 1

    # Distress
    if z_distress > 1.0:
        risk_score += 2
    elif z_distress > 0.5:
        risk_score += 1
    elif z_distress < -0.5:
        risk_score -= 1

    # Mental health (higher is better)
    if z_mh < -1.0:
        risk_score += 2
    elif z_mh < -0.5:
        risk_score += 1
    elif z_mh > 0.5:
        risk_score -= 1

    # Stress (if available)
    if z_stress > 1.0:
        risk_score += 1
    elif z_stress < -0.5:
        risk_score -= 1

    # Work-life balance buffer (higher is better)
    wlb_buffer = features.get('wlb_buffer', 0.5)
    if wlb_buffer > 0.55:
        risk_score -= 1
    elif wlb_buffer < 0.4:
        risk_score += 1

    # Stress dominance
    stress_dom = features.get('stress_dominance', 0.5)
    if stress_dom > 0.6:
        risk_score += 1
    elif stress_dom < 0.45:
        risk_score -= 1

    if risk_score >= 3:
        return RiskLevel.HIGH.value
    elif risk_score >= 0:
        return RiskLevel.MODERATE.value
    else:
        return RiskLevel.LOW.value


LABELING_FUNCTIONS = {
    "8-17": label_8_17,
    "18-25": label_18_25,
    "25-40": label_25_40,
    "40+": label_40_plus,
}


# =============================================================================
# FEATURE SELECTION
# =============================================================================

def select_features(features: Dict[str, float],
                   age_group: str,
                   algorithm: str) -> Dict[str, float]:
    """
    Select features based on age group and algorithm.

    Returns ANCHOR + ALGORITHM-SELECTED features (two-channel architecture).
    """
    config = FEATURE_CONFIG[age_group]
    # Two-channel: anchors (always retained) + algorithm-selected features
    selected_names = config['anchors'] + config[algorithm]

    selected = {}
    for name in selected_names:
        if name in features:
            selected[name] = features[name]
        else:
            # Feature not available, use 0 (should log warning in production)
            selected[name] = 0.0

    return selected


def get_feature_vector(features: Dict[str, float],
                      age_group: str,
                      algorithm: str) -> np.ndarray:
    """
    Get ordered feature vector for model input.

    Returns ANCHOR + ALGORITHM-SELECTED features (two-channel architecture).
    """
    selected = select_features(features, age_group, algorithm)
    config = FEATURE_CONFIG[age_group]
    # Two-channel: anchors + algorithm-selected features
    feature_order = config['anchors'] + config[algorithm]

    return np.array([selected.get(name, 0.0) for name in feature_order])


def get_feature_names(age_group: str, algorithm: str) -> List[str]:
    """Get ordered feature names for a given age group and algorithm.

    Returns ANCHOR + ALGORITHM-SELECTED features (two-channel architecture).
    """
    config = FEATURE_CONFIG[age_group]
    return config['anchors'] + config[algorithm]


# =============================================================================
# MAIN PIPELINE CLASS
# =============================================================================

class FeatureEngineeringPipeline:
    """
    Main pipeline for feature engineering and label generation.
    """

    def __init__(self, age_group: str):
        """
        Initialize pipeline for a specific age group.

        Parameters:
        -----------
        age_group : str
            One of: '8-17', '18-25', '25-40', '40+'
        """
        if age_group not in FEATURE_CONFIG:
            raise ValueError(f"Unknown age group: {age_group}")

        self.age_group = age_group
        self.labeling_func = LABELING_FUNCTIONS[age_group]

    def engineer_features(self, user_input) -> Dict[str, float]:
        """
        Engineer all features from user input.
        """
        if self.age_group == "8-17":
            return engineer_features_8_17(user_input)
        elif self.age_group == "18-25":
            return engineer_features_18_25(user_input)
        elif self.age_group == "25-40":
            return engineer_features_25_40(user_input)
        elif self.age_group == "40+":
            return engineer_features_40_plus(user_input)

    def generate_label(self, features: Dict[str, float]) -> int:
        """
        Generate weak supervision label.
        """
        return self.labeling_func(features)

    def get_training_data(self,
                         user_input,
                         algorithm: str) -> Tuple[np.ndarray, int]:
        """
        Get feature vector and label for training.

        Parameters:
        -----------
        user_input : UserInput_*
            User input dataclass
        algorithm : str
            One of: 'GA', 'QGA', 'ARISE', 'META'

        Returns:
        --------
        Tuple[np.ndarray, int] : (feature_vector, label)
        """
        features = self.engineer_features(user_input)
        label = self.generate_label(features)
        feature_vector = get_feature_vector(features, self.age_group, algorithm)

        return feature_vector, label

    def process_dataframe(self,
                         df: pd.DataFrame,
                         algorithm: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a pandas DataFrame to get training data.

        Assumes DataFrame has columns matching user input fields.
        """
        X_list = []
        y_list = []

        for _, row in df.iterrows():
            user_input = self._row_to_input(row)
            X, y = self.get_training_data(user_input, algorithm)
            X_list.append(X)
            y_list.append(y)

        return np.array(X_list), np.array(y_list)

    def _row_to_input(self, row: pd.Series):
        """Convert DataFrame row to UserInput dataclass."""
        if self.age_group == "8-17":
            return UserInput_8_17(
                age=int(row.get('age', 12)),
                gender=str(row.get('gender', 'M')),
                screen_time_hours=float(row.get('screen_time_hours', 0)),
                outdoor_play_hours=float(row.get('outdoor_play_hours', 0)),
                educational_ratio=float(row.get('educational_ratio_mean', 0.5)),
                attention_score=int(row.get('attention_psc', 0) / 2.33),
                internalizing_score=int(row.get('internalizing_psc', 0) / 1.67),
                externalizing_score=int(row.get('externalizing_psc', 0) / 2.33),
                anxiety_score=int(row.get('spence_anxiety_sum', 0))
            )
        elif self.age_group in ["18-25", "25-40"]:
            InputClass = UserInput_18_25 if self.age_group == "18-25" else UserInput_25_40
            return InputClass(
                age=int(row.get('age', 22)),
                gender=str(row.get('gender', 'M')),
                daily_screen_time_hours=float(row.get('daily_screen_time_hours', 0)),
                mindfulness_minutes=float(row.get('mindfulness_minutes_per_day', 0)),
                anxiety_score=int(row.get('weekly_anxiety_score', 0) / 3.5),
                depression_score=int(row.get('weekly_depression_score', 0) / 3.5),
                mental_health_score=float(row.get('mental_health_score', 50))
            )
        elif self.age_group == "40+":
            return UserInput_40_Plus(
                age=int(row.get('age', 50)),
                gender=str(row.get('gender', 'M')),
                daily_screen_time_hours=float(row.get('daily_screen_time_hours', 0)),
                mindfulness_minutes=float(row.get('mindfulness_minutes_per_day', 0)),
                work_life_balance=float(row.get('work_life_balance', 5)),
                stress_level=float(row.get('stress_level', 5)),
                anxiety_score=int(row.get('weekly_anxiety_score', 0) / 3.5),
                depression_score=int(row.get('weekly_depression_score', 0) / 3.5),
                mental_health_score=float(row.get('mental_health_score', 50))
            )


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def update_population_stats(df: pd.DataFrame, age_group: str) -> Dict:
    """
    Compute population statistics from training data for z-score normalization.
    """
    stats = {}

    if age_group == "8-17":
        stats['screen_time_hours'] = {
            'mean': df['screen_time_hours'].mean(),
            'std': df['screen_time_hours'].std()
        }
        stats['psc_total'] = {
            'mean': df['psc_total'].mean(),
            'std': df['psc_total'].std()
        }

    elif age_group in ["18-25", "25-40"]:
        stats['daily_screen_time_hours'] = {
            'mean': df['daily_screen_time_hours'].mean(),
            'std': df['daily_screen_time_hours'].std()
        }
        stats['distress_sum'] = {
            'mean': df['distress_sum'].mean(),
            'std': df['distress_sum'].std()
        }
        stats['mental_health_score'] = {
            'mean': df['mental_health_score'].mean(),
            'std': df['mental_health_score'].std()
        }

    elif age_group == "40+":
        stats['daily_screen_time_hours'] = {
            'mean': df['daily_screen_time_hours'].mean(),
            'std': df['daily_screen_time_hours'].std()
        }
        stats['stress_level'] = {
            'mean': df['stress_level'].mean(),
            'std': df['stress_level'].std()
        }
        stats['mental_health_score'] = {
            'mean': df['mental_health_score'].mean(),
            'std': df['mental_health_score'].std()
        }

    return stats


def analyze_label_distribution(y: np.ndarray, age_group: str) -> Dict:
    """
    Analyze and report label distribution.
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)

    distribution = {}
    for label, count in zip(unique, counts):
        label_name = RiskLevel(label).name
        distribution[label_name] = {
            'count': int(count),
            'percentage': count / total * 100
        }

    print(f"\n=== {age_group} Label Distribution ===")
    for name, stats in distribution.items():
        print(f"{name}: {stats['count']} ({stats['percentage']:.1f}%)")

    # Warnings
    high_risk_pct = distribution.get('HIGH', {}).get('percentage', 0)
    low_risk_pct = distribution.get('LOW', {}).get('percentage', 0)

    if high_risk_pct < 10:
        print("⚠️  WARNING: <10% HIGH_RISK - consider adjusting thresholds")
    if low_risk_pct < 10:
        print("⚠️  WARNING: <10% LOW_RISK - consider adjusting thresholds")

    return distribution


if __name__ == "__main__":
    # Example usage
    print("Feature Engineering Pipeline - Example Usage")
    print("=" * 50)

    # Example for 8-17 age group
    pipeline = FeatureEngineeringPipeline("8-17")

    user_input = UserInput_8_17(
        age=10,
        gender="M",
        screen_time_hours=4.5,
        outdoor_play_hours=1.0,
        educational_ratio=0.3,
        attention_score=4,
        internalizing_score=3,
        externalizing_score=4,
        anxiety_score=8
    )

    features = pipeline.engineer_features(user_input)
    label = pipeline.generate_label(features)

    print(f"\nAge Group: 8-17")
    print(f"Risk Label: {RiskLevel(label).name}")

    for algo in ['GA', 'QGA', 'ARISE', 'META']:
        feature_vector, _ = pipeline.get_training_data(user_input, algo)
        feature_names = get_feature_names("8-17", algo)
        print(f"\n{algo} Features ({len(feature_names)}):")
        for name, val in zip(feature_names, feature_vector):
            print(f"  {name}: {val:.3f}")
