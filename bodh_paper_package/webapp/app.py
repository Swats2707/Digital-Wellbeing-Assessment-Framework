#!/usr/bin/env python3
"""
Digital Wellbeing Risk Assessment - Web Application
A modern, impressive web interface for the risk assessment system.
Uses trained ML models for age-specific risk prediction.
"""

import sys
import json
import pickle
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify

# Add pipeline to path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'pipeline'))

from pipeline.feature_engineering import (
    FeatureEngineeringPipeline,
    UserInput_8_17,
    UserInput_18_25,
    UserInput_25_40,
    UserInput_40_Plus,
    RiskLevel,
    FEATURE_CONFIG
)
from recommendations import generate_personalized_recommendations, get_recommendation_summary

app = Flask(__name__)

# =============================================================================
# MODEL LOADING
# =============================================================================

MODELS_DIR = Path(__file__).parent.parent / "models"
LOADED_MODELS = {}  # {age_group: {'model': model, 'scaler': scaler, 'config': config}}


def load_models():
    """Load all trained models on startup."""
    global LOADED_MODELS

    manifest_path = MODELS_DIR / "manifest.json"
    if not manifest_path.exists():
        print("⚠️  No model manifest found. Using rule-based fallback.")
        return False

    with open(manifest_path) as f:
        manifest = json.load(f)

    for age_group, info in manifest.items():
        age_dir = MODELS_DIR / age_group.replace('+', 'plus')

        model_path = age_dir / "model.pkl"
        scaler_path = age_dir / "scaler.pkl"
        config_path = age_dir / "config.json"

        if model_path.exists() and scaler_path.exists() and config_path.exists():
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            with open(config_path) as f:
                config = json.load(f)

            LOADED_MODELS[age_group] = {
                'model': model,
                'scaler': scaler,
                'config': config,
                'feature_names': config['feature_names']
            }
            print(f"✓ Loaded model for {age_group}: {config['algorithm']} + {config['classifier']} (acc={config['accuracy']:.3f})")
        else:
            print(f"⚠️  Missing model files for {age_group}")

    return len(LOADED_MODELS) > 0


def predict_with_model(age_group: str, features: dict) -> tuple:
    """
    Predict risk level using the trained ML model.

    Returns:
        (risk_level: int, probabilities: list, confidence: float)
    """
    if age_group not in LOADED_MODELS:
        return None, None, None

    model_data = LOADED_MODELS[age_group]
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']

    # Features that were NaN/0 in training data and should be set to 0 for prediction
    # These features don't contribute to model predictions as they had no variance in training
    TRAINING_ZERO_FEATURES = {
        '8-17': ['educational_ratio_mean', 'cognitive_load_index'],
    }

    zero_features = TRAINING_ZERO_FEATURES.get(age_group, [])

    # Build feature vector in correct order
    feature_vector = []
    for fname in feature_names:
        if fname in zero_features:
            # Use 0 to match training data (these features were all NaN/0 in training)
            feature_vector.append(0.0)
        elif fname in features:
            feature_vector.append(features[fname])
        else:
            print(f"⚠️  Missing feature: {fname}")
            feature_vector.append(0.0)

    # Scale and predict
    X = np.array(feature_vector).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]
    probabilities = model.predict_proba(X_scaled)[0].tolist()
    confidence = max(probabilities)

    return int(prediction), probabilities, confidence


# Load models on startup
print("\n" + "="*50)
print("Loading trained ML models...")
print("="*50)
MODELS_LOADED = load_models()
if MODELS_LOADED:
    print(f"\n✓ Successfully loaded {len(LOADED_MODELS)} models")
else:
    print("\n⚠️  No models loaded - will use rule-based fallback")
print("="*50 + "\n")


@app.route('/')
def index():
    """Main landing page."""
    return render_template('index.html')


@app.route('/assess/<age_group>')
def assess(age_group):
    """Assessment form page for specific age group."""
    age_group_names = {
        '8-17': 'Child/Adolescent (8-17)',
        '18-25': 'Young Adult (18-25)',
        '25-40': 'Adult (25-40)',
        '40+': 'Older Adult (40+)'
    }
    return render_template('assess.html',
                         age_group=age_group,
                         age_group_name=age_group_names.get(age_group, age_group))


@app.route('/api/assess', methods=['POST'])
def api_assess():
    """API endpoint for risk assessment."""
    data = request.json
    age_group = data.get('age_group')

    try:
        pipeline = FeatureEngineeringPipeline(age_group)

        if age_group == '8-17':
            user_input = UserInput_8_17(
                age=int(data['age']),
                gender=data['gender'],
                screen_time_hours=float(data['screen_time']),
                outdoor_play_hours=float(data['outdoor_play']),
                educational_ratio=float(data['educational_ratio']),
                attention_score=int(data['attention']),
                internalizing_score=int(data['internalizing']),
                externalizing_score=int(data['externalizing']),
                anxiety_score=int(data['anxiety'])
            )
        elif age_group == '18-25':
            user_input = UserInput_18_25(
                age=int(data['age']),
                gender=data['gender'],
                daily_screen_time_hours=float(data['screen_time']),
                mindfulness_minutes=float(data['mindfulness']),
                anxiety_score=int(data['anxiety']),
                depression_score=int(data['depression']),
                mental_health_score=int(data['mental_health'])
            )
        elif age_group == '25-40':
            user_input = UserInput_25_40(
                age=int(data['age']),
                gender=data['gender'],
                daily_screen_time_hours=float(data['screen_time']),
                mindfulness_minutes=float(data['mindfulness']),
                anxiety_score=int(data['anxiety']),
                depression_score=int(data['depression']),
                mental_health_score=int(data['mental_health'])
            )
        else:  # 40+
            user_input = UserInput_40_Plus(
                age=int(data['age']),
                gender=data['gender'],
                daily_screen_time_hours=float(data['screen_time']),
                mindfulness_minutes=float(data['mindfulness']),
                work_life_balance=float(data['work_life_balance']),
                stress_level=float(data['stress']),
                anxiety_score=int(data['anxiety']),
                depression_score=int(data['depression']),
                mental_health_score=int(data['mental_health'])
            )

        # Engineer features
        features = pipeline.engineer_features(user_input)

        # Use ML model if available, otherwise fallback to rule-based
        if age_group in LOADED_MODELS:
            prediction, probabilities, confidence = predict_with_model(age_group, features)
            if prediction is not None:
                label = prediction
                risk_level = RiskLevel(label).name
                # Add model info to response
                model_info = LOADED_MODELS[age_group]['config']
            else:
                # Fallback to rule-based
                label = pipeline.generate_label(features)
                risk_level = RiskLevel(label).name
                probabilities = None
                confidence = None
                model_info = None
        else:
            # Fallback to rule-based
            label = pipeline.generate_label(features)
            risk_level = RiskLevel(label).name
            probabilities = None
            confidence = None
            model_info = None

        # Calculate risk score (0-100) for visualization based on model prediction
        if probabilities is not None:
            # Use model probabilities: LOW=0-33, MODERATE=34-66, HIGH=67-100
            # Risk score = weighted average based on class probabilities
            risk_score = probabilities[0] * 16.5 + probabilities[1] * 50 + probabilities[2] * 83.5
        else:
            # Fallback: use label-based score
            if risk_level == 'LOW':
                risk_score = 25
            elif risk_level == 'MODERATE':
                risk_score = 50
            else:
                risk_score = 85

        # Prepare feature breakdown for charts
        if age_group == '8-17':
            feature_breakdown = {
                'Screen Dominance': min(100, features.get('screen_dominance_ratio', 0) * 100),
                'Behavioral (PSC)': min(100, features.get('psc_total', 0) / 50 * 100),
                'Emotional Index': min(100, features.get('emotional_dysregulation_index', 0) * 100),
                'Cognitive Load': min(100, features.get('cognitive_load_index', 0) / 10 * 100),
                'Anxiety Level': min(100, features.get('anxiety_score', 0) / 25 * 100)
            }
            key_insights = [
                {'label': 'Screen Dominance Ratio', 'value': f"{features.get('screen_dominance_ratio', 0):.2f}", 'interpretation': 'High' if features.get('screen_dominance_ratio', 0) > 0.6 else 'Normal'},
                {'label': 'PSC Total Score', 'value': f"{features.get('psc_total', 0):.1f}", 'interpretation': 'Elevated' if features.get('psc_total', 0) > 28 else 'Normal'},
                {'label': 'Emotional Dysregulation', 'value': f"{features.get('emotional_dysregulation_index', 0):.2f}", 'interpretation': 'Concerning' if features.get('emotional_dysregulation_index', 0) > 0.5 else 'Normal'},
                {'label': 'Cognitive Load Index', 'value': f"{features.get('cognitive_load_index', 0):.2f}", 'interpretation': 'High' if features.get('cognitive_load_index', 0) > 5 else 'Normal'}
            ]
        elif age_group in ['18-25', '25-40']:
            feature_breakdown = {
                'Screen Time': min(100, features.get('daily_screen_time_hours', 0) / 12 * 100),
                'Distress Level': min(100, features.get('distress_sum', 0) / 20 * 100),
                'Mental Wellbeing': max(0, 100 - features.get('mental_health_score', 50)),
                'Regulation Balance': min(100, features.get('regulation_balance', 0) * 500),
                'Screen-Distress Impact': min(100, features.get('distress_screen_interaction', 0) / 100 * 100)
            }
            key_insights = [
                {'label': 'Distress Sum', 'value': f"{features.get('distress_sum', 0):.1f}", 'interpretation': 'High' if features.get('distress_sum', 0) > 10 else 'Normal'},
                {'label': 'Regulation Balance', 'value': f"{features.get('regulation_balance', 0):.3f}", 'interpretation': 'Low' if features.get('regulation_balance', 0) < 0.1 else 'Healthy'},
                {'label': 'Mental Health Score', 'value': f"{features.get('mental_health_score', 0):.0f}/100", 'interpretation': 'Below Average' if features.get('mental_health_score', 0) < 50 else 'Good'},
                {'label': 'Screen-Distress Interaction', 'value': f"{features.get('distress_screen_interaction', 0):.1f}", 'interpretation': 'Elevated' if features.get('distress_screen_interaction', 0) > 50 else 'Normal'}
            ]
        else:  # 40+
            feature_breakdown = {
                'Stress Level': min(100, features.get('stress_level', 0) * 10),
                'Work-Life Balance': max(0, 100 - features.get('work_life_balance', 5) * 10),
                'Screen Time': min(100, features.get('daily_screen_time_hours', 0) / 12 * 100),
                'Distress Level': min(100, features.get('distress_sum', 0) / 20 * 100),
                'Mental Wellbeing': max(0, 100 - features.get('mental_health_score', 50))
            }
            key_insights = [
                {'label': 'Stress Dominance', 'value': f"{features.get('stress_dominance', 0):.2f}", 'interpretation': 'High' if features.get('stress_dominance', 0) > 1.5 else 'Normal'},
                {'label': 'Work-Life Buffer', 'value': f"{features.get('wlb_buffer', 0):.2f}", 'interpretation': 'Low' if features.get('wlb_buffer', 0) < 0 else 'Healthy'},
                {'label': 'Screen-Stress Ratio', 'value': f"{features.get('screen_stress_ratio', 0):.2f}", 'interpretation': 'Elevated' if features.get('screen_stress_ratio', 0) > 1 else 'Normal'},
                {'label': 'Mental Health Score', 'value': f"{features.get('mental_health_score', 0):.0f}/100", 'interpretation': 'Below Average' if features.get('mental_health_score', 0) < 50 else 'Good'}
            ]

        # Generate personalized recommendations based on features
        personalized_recs = generate_personalized_recommendations(features, age_group, risk_level)
        rec_summary = get_recommendation_summary(personalized_recs)

        response_data = {
            'success': True,
            'risk_level': risk_level,
            'risk_score': round(risk_score, 1),
            'feature_breakdown': feature_breakdown,
            'key_insights': key_insights,
            'recommendations': personalized_recs,
            'recommendation_summary': rec_summary,
            'age_group': age_group,
            'model_used': model_info is not None
        }

        # Add model details if ML model was used
        if model_info:
            response_data['model_info'] = {
                'algorithm': model_info['algorithm'],
                'classifier': model_info['classifier'],
                'accuracy': model_info['accuracy']
            }
            if probabilities:
                response_data['probabilities'] = {
                    'LOW': round(probabilities[0], 3),
                    'MODERATE': round(probabilities[1], 3),
                    'HIGH': round(probabilities[2], 3)
                }
                response_data['confidence'] = round(confidence, 3)

        return jsonify(response_data)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/about')
def about():
    """About page with methodology."""
    return render_template('about.html')


@app.route('/api/feature-config')
def get_feature_config():
    """Get feature configuration for display."""
    return jsonify(FEATURE_CONFIG)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
