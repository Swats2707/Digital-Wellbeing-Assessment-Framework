"""
Dynamic Personalized Recommendation Engine

Generates recommendations based on:
1. Individual feature values (which factors are problematic)
2. Age group (age-appropriate language and advice)
3. Risk level (severity of recommendations)
4. Feature priorities (address most critical issues first)
"""

from typing import Dict, List, Tuple


# =============================================================================
# RECOMMENDATION TEMPLATES BY FEATURE AND AGE GROUP
# =============================================================================

RECOMMENDATION_TEMPLATES = {
    # =========================================================================
    # AGE GROUP 8-17 (Children/Adolescents)
    # =========================================================================
    "8-17": {
        "screen_time_high": {
            "threshold": lambda f: f.get('screen_time_hours', 0) > 4,
            "severity": lambda f: "high" if f.get('screen_time_hours', 0) > 6 else "moderate",
            "recommendations": {
                "high": [
                    "Screen time of {screen_time:.1f} hours/day is significantly above recommended limits. The American Academy of Pediatrics suggests no more than 2 hours for children. Work with your child to gradually reduce by 30 minutes each week.",
                    "Create a family media plan with specific screen-free times (meals, 1 hour before bed, homework time).",
                    "Replace 1-2 hours of screen time with physical activities your child enjoys (sports, cycling, playground)."
                ],
                "moderate": [
                    "Screen time of {screen_time:.1f} hours/day is above recommended levels. Consider setting a daily limit of 2-3 hours.",
                    "Use built-in screen time controls on devices to set automatic limits.",
                    "Encourage alternative activities like reading, arts and crafts, or outdoor play."
                ]
            }
        },
        "outdoor_play_low": {
            "threshold": lambda f: f.get('outdoor_play_hours', 0) < 2,
            "severity": lambda f: "high" if f.get('outdoor_play_hours', 0) < 1 else "moderate",
            "recommendations": {
                "high": [
                    "Only {outdoor_play:.1f} hours of outdoor play is concerning. Children need at least 1-2 hours of physical activity daily for healthy development.",
                    "Schedule outdoor time immediately after school before any screen use.",
                    "Join your child in outdoor activities - walks, bike rides, or playing catch can make it more engaging."
                ],
                "moderate": [
                    "Increase outdoor play from {outdoor_play:.1f} hours to at least 2 hours daily.",
                    "Consider enrolling in after-school sports or outdoor programs.",
                    "Make weekends outdoor-focused with family activities in parks or nature."
                ]
            }
        },
        "screen_dominance_high": {
            "threshold": lambda f: f.get('screen_dominance_ratio', 0) > 0.7,
            "severity": lambda f: "high" if f.get('screen_dominance_ratio', 0) > 0.8 else "moderate",
            "recommendations": {
                "high": [
                    "Screen time dominates {screen_dom_pct:.0f}% of your child's leisure time. This imbalance can affect physical and social development.",
                    "Implement a '1-for-1' rule: for every hour of screen time, require an hour of physical activity.",
                    "Create a visual chart tracking screen vs. active time to help your child see the balance."
                ],
                "moderate": [
                    "Work toward a healthier balance between screen time and physical activities.",
                    "Identify specific times when screens can be replaced with other activities."
                ]
            }
        },
        "attention_issues": {
            "threshold": lambda f: f.get('attention_psc', 0) > 8,
            "severity": lambda f: "high" if f.get('attention_psc', 0) > 12 else "moderate",
            "recommendations": {
                "high": [
                    "Attention scores indicate significant difficulties. Consider consulting with a pediatrician or child psychologist for a comprehensive evaluation.",
                    "Break tasks into smaller, manageable chunks with short breaks between.",
                    "Reduce fast-paced, stimulating content (video games, rapid videos) which can worsen attention issues."
                ],
                "moderate": [
                    "Support attention development with structured routines and clear expectations.",
                    "Limit multitasking and background screens during homework or focused activities.",
                    "Consider mindfulness exercises designed for children (breathing exercises, yoga)."
                ]
            }
        },
        "emotional_dysregulation": {
            "threshold": lambda f: f.get('emotional_dysregulation_index', 0) > 0.5,
            "severity": lambda f: "high" if f.get('emotional_dysregulation_index', 0) > 0.65 else "moderate",
            "recommendations": {
                "high": [
                    "Emotional regulation scores suggest your child may be struggling with managing emotions. This is common but may benefit from professional support.",
                    "Teach and practice emotional vocabulary - help your child name their feelings.",
                    "Model healthy emotional regulation - children learn by watching adults manage frustration and stress."
                ],
                "moderate": [
                    "Practice calming strategies together: deep breathing, counting to 10, taking a break.",
                    "Create a 'calm down corner' with sensory items (stress balls, coloring books).",
                    "Validate emotions while setting limits on behavior: 'It's okay to feel angry, but we don't hit.'"
                ]
            }
        },
        "anxiety_high": {
            "threshold": lambda f: f.get('spence_anxiety_sum', 0) > 10,
            "severity": lambda f: "high" if f.get('spence_anxiety_sum', 0) > 15 else "moderate",
            "recommendations": {
                "high": [
                    "Anxiety scores are elevated. Consider consulting with a child mental health professional for evaluation.",
                    "Reduce exposure to anxiety-inducing content (news, scary videos, social media comparisons).",
                    "Establish consistent, predictable routines which help anxious children feel secure."
                ],
                "moderate": [
                    "Practice relaxation techniques together: progressive muscle relaxation, guided imagery.",
                    "Encourage gradual exposure to feared situations rather than avoidance.",
                    "Ensure adequate sleep (9-12 hours for school-age children) as sleep affects anxiety levels."
                ]
            }
        },
        "educational_content_low": {
            "threshold": lambda f: f.get('educational_ratio_mean', 1) < 0.3,
            "severity": lambda f: "moderate",
            "recommendations": {
                "moderate": [
                    "Only {edu_pct:.0f}% of screen time is educational. Shift toward educational apps, documentaries, or learning games.",
                    "Use co-viewing to make entertainment more educational through discussion and questions.",
                    "Set a rule: educational content first, then entertainment time."
                ]
            }
        },
        "cognitive_load_high": {
            "threshold": lambda f: f.get('cognitive_load_index', 0) > 4,
            "severity": lambda f: "high" if f.get('cognitive_load_index', 0) > 6 else "moderate",
            "recommendations": {
                "high": [
                    "High non-educational screen time ({cog_load:.1f} hours) may be affecting cognitive development.",
                    "Prioritize active, creative screen use over passive consumption.",
                    "Ensure screen time doesn't interfere with homework, sleep, or family time."
                ],
                "moderate": [
                    "Balance entertainment with educational content and creative activities.",
                    "Choose quality content: slower-paced, narrative-driven shows over rapid, flashy content."
                ]
            }
        }
    },

    # =========================================================================
    # AGE GROUP 18-25 (Young Adults)
    # =========================================================================
    "18-25": {
        "screen_time_high": {
            "threshold": lambda f: f.get('daily_screen_time_hours', 0) > 6,
            "severity": lambda f: "high" if f.get('daily_screen_time_hours', 0) > 8 else "moderate",
            "recommendations": {
                "high": [
                    "Screen time of {screen_time:.1f} hours/day is significantly high. Consider a digital detox: start with 2-hour screen-free blocks.",
                    "Use app timers and 'Do Not Disturb' schedules to create boundaries.",
                    "Identify your main screen time drivers (social media, streaming, work) and address the biggest one first."
                ],
                "moderate": [
                    "Reduce screen time from {screen_time:.1f} hours by scheduling specific offline activities.",
                    "Try the 20-20-20 rule: every 20 minutes, look at something 20 feet away for 20 seconds.",
                    "Move phone charging station outside the bedroom to reduce evening screen use."
                ]
            }
        },
        "anxiety_high": {
            "threshold": lambda f: f.get('weekly_anxiety_score', 0) > 10,
            "severity": lambda f: "high" if f.get('weekly_anxiety_score', 0) > 15 else "moderate",
            "recommendations": {
                "high": [
                    "Your anxiety levels are significantly elevated. Consider speaking with a mental health professional or using resources like campus counseling services.",
                    "Limit social media exposure, especially comparison-inducing content on Instagram/TikTok.",
                    "Practice daily anxiety management: 10 minutes of deep breathing or meditation apps like Headspace or Calm."
                ],
                "moderate": [
                    "Your anxiety score of {anxiety:.1f} is above normal. Regular exercise (30 min/day) can significantly reduce anxiety.",
                    "Reduce caffeine intake and improve sleep hygiene to lower baseline anxiety.",
                    "Try journaling to identify anxiety triggers and patterns."
                ]
            }
        },
        "depression_high": {
            "threshold": lambda f: f.get('weekly_depression_score', 0) > 10,
            "severity": lambda f: "high" if f.get('weekly_depression_score', 0) > 15 else "moderate",
            "recommendations": {
                "high": [
                    "Your depression scores indicate significant symptoms. Please consider reaching out to a mental health professional, crisis line, or trusted person.",
                    "Maintain basic routines (sleep, meals, hygiene) even when motivation is low - these support recovery.",
                    "Reduce isolation: schedule one social interaction daily, even if brief."
                ],
                "moderate": [
                    "Depression scores suggest low mood. Increase physical activity - even a 15-minute walk can improve mood.",
                    "Limit passive scrolling which can worsen depressive symptoms. Set specific times for social media.",
                    "Practice behavioral activation: schedule enjoyable activities even if you don't feel like it."
                ]
            }
        },
        "mindfulness_low": {
            "threshold": lambda f: f.get('mindfulness_minutes_per_day', 0) < 10,
            "severity": lambda f: "moderate",
            "recommendations": {
                "moderate": [
                    "You currently practice only {mindfulness:.0f} minutes of mindfulness. Start with just 5 minutes daily using guided apps.",
                    "Try habit stacking: attach mindfulness to an existing routine (after brushing teeth, before bed).",
                    "Even brief mindfulness breaks between screen sessions can reduce stress and improve focus."
                ]
            }
        },
        "distress_high": {
            "threshold": lambda f: f.get('distress_sum', 0) > 15,
            "severity": lambda f: "high" if f.get('distress_sum', 0) > 25 else "moderate",
            "recommendations": {
                "high": [
                    "Your combined distress score is significantly elevated. This indicates your mental wellbeing needs immediate attention.",
                    "Prioritize stress reduction: identify your top 3 stressors and address one this week.",
                    "Build a support network: share how you're feeling with trusted friends, family, or a counselor."
                ],
                "moderate": [
                    "Moderate distress levels detected. Implement daily stress management routines.",
                    "Balance digital consumption with physical activity and social connection.",
                    "Consider apps like Woebot or Wysa for daily mental health check-ins and coping strategies."
                ]
            }
        },
        "mental_health_low": {
            "threshold": lambda f: f.get('mental_health_score', 100) < 50,
            "severity": lambda f: "high" if f.get('mental_health_score', 100) < 30 else "moderate",
            "recommendations": {
                "high": [
                    "Your mental wellbeing score of {mental_health:.0f}/100 indicates you may be struggling. Professional support can help.",
                    "Focus on basics: regular sleep schedule, balanced nutrition, daily movement.",
                    "Reduce digital overwhelm by unfollowing negative accounts and curating your feed for positivity."
                ],
                "moderate": [
                    "Your mental health score of {mental_health:.0f}/100 has room for improvement.",
                    "Schedule 'wellness time' daily: activities that genuinely recharge you (not passive scrolling).",
                    "Track your mood and screen time together to identify patterns."
                ]
            }
        },
        "screen_dominance_high": {
            "threshold": lambda f: f.get('screen_dominance_ratio', 0) > 0.85,
            "severity": lambda f: "high" if f.get('screen_dominance_ratio', 0) > 0.9 else "moderate",
            "recommendations": {
                "high": [
                    "Screens dominate {screen_dom_pct:.0f}% of your day. This level of digital immersion affects mental and physical health.",
                    "Designate screen-free zones (bedroom, dining area) and times (first hour after waking, last hour before bed).",
                    "Replace one hour of daily screen time with exercise, hobbies, or face-to-face socializing."
                ],
                "moderate": [
                    "Work on reducing screen dominance by scheduling offline activities.",
                    "Use grayscale mode on your phone to make it less appealing."
                ]
            }
        }
    },

    # =========================================================================
    # AGE GROUP 25-40 (Working Adults)
    # =========================================================================
    "25-40": {
        "screen_time_high": {
            "threshold": lambda f: f.get('daily_screen_time_hours', 0) > 7,
            "severity": lambda f: "high" if f.get('daily_screen_time_hours', 0) > 9 else "moderate",
            "recommendations": {
                "high": [
                    "Total screen time of {screen_time:.1f} hours (work + personal) is very high. Separate work and personal screen use.",
                    "Implement 'no screens after 9 PM' rule to protect sleep and family time.",
                    "Take a 5-minute break every hour during work to reduce eye strain and mental fatigue."
                ],
                "moderate": [
                    "Consider tracking personal vs. work screen time separately to identify reduction opportunities.",
                    "Replace some digital entertainment with offline hobbies.",
                    "Use website blockers during focused work to reduce total screen exposure."
                ]
            }
        },
        "distress_screen_interaction": {
            "threshold": lambda f: f.get('distress_screen_interaction', 0) > 100,
            "severity": lambda f: "high" if f.get('distress_screen_interaction', 0) > 150 else "moderate",
            "recommendations": {
                "high": [
                    "Your distress levels combined with high screen time create a concerning pattern. When stressed, we often turn to screens, which can worsen anxiety and depression.",
                    "Create a 'stress response plan' with non-digital coping strategies: walking, calling a friend, exercise.",
                    "Consider whether work-related screen stress is bleeding into personal time. Set boundaries."
                ],
                "moderate": [
                    "Monitor the relationship between your screen use and stress levels.",
                    "When feeling stressed, try a 10-minute walk instead of scrolling.",
                    "Use screen time data to identify stress-triggering apps or times."
                ]
            }
        },
        "anxiety_high": {
            "threshold": lambda f: f.get('weekly_anxiety_score', 0) > 12,
            "severity": lambda f: "high" if f.get('weekly_anxiety_score', 0) > 18 else "moderate",
            "recommendations": {
                "high": [
                    "Anxiety levels are significantly elevated. Consider professional support through your employer's EAP or a therapist.",
                    "Reduce work-related anxiety by setting clearer boundaries: no email after work hours, scheduled focus time.",
                    "Practice anxiety-reduction techniques: box breathing, progressive muscle relaxation."
                ],
                "moderate": [
                    "Moderate anxiety detected. Regular exercise and sleep hygiene can significantly help.",
                    "Limit news consumption and social media during high-stress periods.",
                    "Build micro-breaks into your day: 5 minutes of stretching or stepping outside."
                ]
            }
        },
        "depression_high": {
            "threshold": lambda f: f.get('weekly_depression_score', 0) > 12,
            "severity": lambda f: "high" if f.get('weekly_depression_score', 0) > 18 else "moderate",
            "recommendations": {
                "high": [
                    "Depression scores are elevated. Please consider speaking with a mental health professional.",
                    "Prioritize activities that bring genuine satisfaction, even when motivation is low.",
                    "Connect with your support network - isolation worsens depression."
                ],
                "moderate": [
                    "Low mood indicators detected. Ensure you're getting regular sunlight and exercise.",
                    "Limit passive entertainment (scrolling, binge-watching) in favor of active engagement.",
                    "Schedule meaningful activities: hobbies, social time, creative pursuits."
                ]
            }
        },
        "regulation_balance_low": {
            "threshold": lambda f: f.get('regulation_balance', 1) < 0.05,
            "severity": lambda f: "high" if f.get('regulation_balance', 1) < 0.02 else "moderate",
            "recommendations": {
                "high": [
                    "Your self-regulation balance is very low - too much screen time, too little mindfulness/recovery.",
                    "Start with just 5 minutes of daily meditation - apps like Calm or Headspace can help.",
                    "Create 'buffer zones' between work and personal time with non-digital transition activities."
                ],
                "moderate": [
                    "Improve your regulation balance by adding short mindfulness breaks throughout the day.",
                    "Try a 'digital sunset': no screens 1 hour before bed, replaced with reading or relaxation."
                ]
            }
        },
        "mental_health_low": {
            "threshold": lambda f: f.get('mental_health_score', 100) < 45,
            "severity": lambda f: "high" if f.get('mental_health_score', 100) < 30 else "moderate",
            "recommendations": {
                "high": [
                    "Your wellbeing score of {mental_health:.0f}/100 suggests you need support. Please reach out to a professional.",
                    "Focus on foundational health: sleep, nutrition, movement, connection.",
                    "Consider taking time off if possible to reset and recover."
                ],
                "moderate": [
                    "Wellbeing score of {mental_health:.0f}/100 indicates room for improvement.",
                    "Audit your daily routine for energy drains vs. energy sources.",
                    "Invest in relationships and activities that genuinely fulfill you."
                ]
            }
        }
    },

    # =========================================================================
    # AGE GROUP 40+ (Older Adults)
    # =========================================================================
    "40+": {
        "screen_time_high": {
            "threshold": lambda f: f.get('daily_screen_time_hours', 0) > 6,
            "severity": lambda f: "high" if f.get('daily_screen_time_hours', 0) > 8 else "moderate",
            "recommendations": {
                "high": [
                    "Screen time of {screen_time:.1f} hours/day may be affecting your physical and mental health. Consider gradual reduction.",
                    "Prioritize face-to-face social connections over digital communication.",
                    "Replace some screen time with physical activity - walking, gardening, or exercise classes."
                ],
                "moderate": [
                    "Monitor screen time and set specific limits for recreational use.",
                    "Ensure screens aren't replacing important activities: exercise, hobbies, family time.",
                    "Use blue light filters in the evening to protect sleep quality."
                ]
            }
        },
        "stress_high": {
            "threshold": lambda f: f.get('stress_level', 0) > 6,
            "severity": lambda f: "high" if f.get('stress_level', 0) > 8 else "moderate",
            "recommendations": {
                "high": [
                    "Your stress level of {stress:.1f}/10 is significantly elevated. Chronic stress has serious health implications at this life stage.",
                    "Identify your top stressors and address what you can control. Consider delegating or letting go of what you can't.",
                    "Practice daily stress management: meditation, gentle exercise, time in nature."
                ],
                "moderate": [
                    "Moderate stress levels of {stress:.1f}/10 detected. Build regular relaxation into your routine.",
                    "Consider stress-reduction activities: yoga, tai chi, deep breathing exercises.",
                    "Ensure adequate sleep (7-8 hours) as sleep affects stress resilience."
                ]
            }
        },
        "work_life_balance_poor": {
            "threshold": lambda f: f.get('work_life_balance', 10) < 5,
            "severity": lambda f: "high" if f.get('work_life_balance', 10) < 3 else "moderate",
            "recommendations": {
                "high": [
                    "Work-life balance score of {wlb:.1f}/10 suggests work is dominating your life. This is unsustainable long-term.",
                    "Set firm boundaries: no work emails after hours, protected weekend time.",
                    "Schedule non-negotiable personal time as you would important meetings."
                ],
                "moderate": [
                    "Work-life balance of {wlb:.1f}/10 could be improved. Identify one boundary to implement this week.",
                    "Prioritize activities that restore you: hobbies, family, rest.",
                    "Learn to delegate and say no to non-essential commitments."
                ]
            }
        },
        "stress_dominance_high": {
            "threshold": lambda f: f.get('stress_dominance', 0) > 0.6,
            "severity": lambda f: "high" if f.get('stress_dominance', 0) > 0.7 else "moderate",
            "recommendations": {
                "high": [
                    "Stress is dominating over work-life balance ({stress_dom_pct:.0f}% stress dominance). This pattern increases health risks.",
                    "Consider professional support: therapy, coaching, or stress management programs.",
                    "Make immediate lifestyle changes: reduce commitments, increase recovery time."
                ],
                "moderate": [
                    "Work on shifting the balance from stress toward wellbeing.",
                    "Add protective activities: regular exercise, social connection, hobbies."
                ]
            }
        },
        "anxiety_high": {
            "threshold": lambda f: f.get('weekly_anxiety_score', 0) > 10,
            "severity": lambda f: "high" if f.get('weekly_anxiety_score', 0) > 15 else "moderate",
            "recommendations": {
                "high": [
                    "Elevated anxiety at this life stage warrants attention. Consider speaking with your doctor or a therapist.",
                    "Limit news and social media consumption which can fuel anxiety.",
                    "Practice relaxation techniques daily: deep breathing, progressive muscle relaxation, meditation."
                ],
                "moderate": [
                    "Moderate anxiety detected. Regular physical activity is one of the most effective treatments.",
                    "Reduce caffeine and alcohol which can worsen anxiety.",
                    "Maintain strong social connections as a buffer against anxiety."
                ]
            }
        },
        "depression_high": {
            "threshold": lambda f: f.get('weekly_depression_score', 0) > 10,
            "severity": lambda f: "high" if f.get('weekly_depression_score', 0) > 15 else "moderate",
            "recommendations": {
                "high": [
                    "Depression scores are concerning. Please consult with a healthcare provider - depression is very treatable.",
                    "Maintain daily routines and social connections even when motivation is low.",
                    "Consider that physical health issues can contribute to depression at this age - get a check-up."
                ],
                "moderate": [
                    "Low mood indicators present. Ensure you're engaging in meaningful activities daily.",
                    "Stay connected with friends and family - isolation worsens depression.",
                    "Regular exercise and time outdoors can significantly improve mood."
                ]
            }
        },
        "mental_health_low": {
            "threshold": lambda f: f.get('mental_health_score', 100) < 45,
            "severity": lambda f: "high" if f.get('mental_health_score', 100) < 30 else "moderate",
            "recommendations": {
                "high": [
                    "Wellbeing score of {mental_health:.0f}/100 indicates you need support. Please reach out to a healthcare provider.",
                    "Focus on life satisfaction: what gives your life meaning? Prioritize those activities.",
                    "Build a strong support network - connection is crucial for wellbeing at this life stage."
                ],
                "moderate": [
                    "Wellbeing score of {mental_health:.0f}/100 could be improved.",
                    "Invest in activities and relationships that bring genuine fulfillment.",
                    "Consider what changes would most improve your quality of life."
                ]
            }
        },
        "mindfulness_low": {
            "threshold": lambda f: f.get('mindfulness_minutes_per_day', 0) < 5,
            "severity": lambda f: "moderate",
            "recommendations": {
                "moderate": [
                    "Adding mindfulness practice can significantly improve wellbeing and reduce stress.",
                    "Start with 5 minutes daily - guided meditations make it easier to begin.",
                    "Consider gentle yoga or tai chi which combine movement with mindfulness."
                ]
            }
        }
    }
}


# =============================================================================
# GENERAL RECOMMENDATIONS BY RISK LEVEL
# =============================================================================

GENERAL_RECOMMENDATIONS = {
    "LOW": [
        "Your digital wellbeing appears healthy. Continue maintaining your current balance.",
        "Stay mindful of your habits during stressful periods when screen time tends to increase.",
        "Consider sharing your healthy habits with friends or family who might benefit."
    ],
    "MODERATE": [
        "Your results suggest some areas for improvement in your digital wellbeing.",
        "Small, consistent changes are more sustainable than dramatic ones.",
        "Track your progress over time and reassess monthly."
    ],
    "HIGH": [
        "Your results indicate significant concerns about digital wellbeing and mental health.",
        "Please consider reaching out to a healthcare provider or mental health professional.",
        "Focus on one or two changes at a time rather than trying to change everything at once."
    ]
}


# =============================================================================
# RECOMMENDATION GENERATOR
# =============================================================================

def generate_personalized_recommendations(features: Dict, age_group: str, risk_level: str) -> List[Dict]:
    """
    Generate personalized recommendations based on individual features.

    Parameters:
    -----------
    features : Dict
        All engineered features for this user
    age_group : str
        One of: '8-17', '18-25', '25-40', '40+'
    risk_level : str
        One of: 'LOW', 'MODERATE', 'HIGH'

    Returns:
    --------
    List[Dict] : List of recommendation objects with category, severity, and text
    """
    recommendations = []
    templates = RECOMMENDATION_TEMPLATES.get(age_group, {})

    # Prepare format values
    format_values = {
        'screen_time': features.get('screen_time_hours', features.get('daily_screen_time_hours', 0)),
        'outdoor_play': features.get('outdoor_play_hours', 0),
        'screen_dom_pct': features.get('screen_dominance_ratio', 0) * 100,
        'edu_pct': features.get('educational_ratio_mean', 0) * 100,
        'cog_load': features.get('cognitive_load_index', 0),
        'anxiety': features.get('weekly_anxiety_score', features.get('spence_anxiety_sum', 0)),
        'depression': features.get('weekly_depression_score', 0),
        'mindfulness': features.get('mindfulness_minutes_per_day', features.get('mindfulness_minutes', 0)),
        'mental_health': features.get('mental_health_score', 50),
        'stress': features.get('stress_level', 5),
        'wlb': features.get('work_life_balance', 5),
        'stress_dom_pct': features.get('stress_dominance', 0.5) * 100,
        'distress': features.get('distress_sum', 0),
    }

    # Check each feature template
    triggered_recommendations = []

    for feature_key, template in templates.items():
        try:
            # Check if threshold is met
            if template['threshold'](features):
                severity = template['severity'](features)
                recs = template['recommendations'].get(severity, [])

                for rec_text in recs:
                    try:
                        formatted_text = rec_text.format(**format_values)
                    except (KeyError, ValueError):
                        formatted_text = rec_text

                    triggered_recommendations.append({
                        'category': feature_key.replace('_', ' ').title(),
                        'severity': severity,
                        'text': formatted_text,
                        'priority': 1 if severity == 'high' else 2
                    })
        except Exception as e:
            continue

    # Sort by priority (high severity first)
    triggered_recommendations.sort(key=lambda x: x['priority'])

    # Limit to top recommendations (avoid overwhelming)
    max_recs = 6 if risk_level == 'HIGH' else (4 if risk_level == 'MODERATE' else 3)
    recommendations = triggered_recommendations[:max_recs]

    # Add general recommendation if we have few specific ones
    if len(recommendations) < 2:
        general = GENERAL_RECOMMENDATIONS.get(risk_level, [])
        for text in general[:2]:
            recommendations.append({
                'category': 'General',
                'severity': 'info',
                'text': text,
                'priority': 3
            })

    return recommendations


def get_recommendation_summary(recommendations: List[Dict]) -> Dict:
    """
    Generate a summary of recommendations.
    """
    high_priority = [r for r in recommendations if r['severity'] == 'high']
    moderate_priority = [r for r in recommendations if r['severity'] == 'moderate']

    return {
        'total_recommendations': len(recommendations),
        'high_priority_count': len(high_priority),
        'moderate_priority_count': len(moderate_priority),
        'categories': list(set(r['category'] for r in recommendations)),
        'primary_concern': high_priority[0]['category'] if high_priority else (
            moderate_priority[0]['category'] if moderate_priority else 'General Wellbeing'
        )
    }
