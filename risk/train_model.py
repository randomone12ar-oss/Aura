"""
AURA — Risk Model Training
Generates synthetic training data and trains an XGBoost classifier
to predict accident severity: LOW / MEDIUM / HIGH.
"""

import sys
import os
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier

import config
from risk.feature_extractor import FEATURE_NAMES


def generate_synthetic_data(n_samples=3000, random_state=42):
    """
    Generate synthetic accident data with realistic feature distributions.

    Severity logic:
    - LOW:    Low speeds, small overlap, few vehicles, small angle
    - MEDIUM: Moderate speeds/overlap/angle
    - HIGH:   High speeds, large overlap, many vehicles, sharp angles
    """
    rng = np.random.RandomState(random_state)
    samples_per_class = n_samples // 3

    data = []
    labels = []

    # ── LOW severity ──
    for _ in range(samples_per_class):
        data.append({
            "speed_before_impact": rng.uniform(10, 50),
            "max_speed": rng.uniform(15, 60),
            "speed_differential": rng.uniform(0, 20),
            "num_vehicles": rng.choice([2.0, 2.0, 2.0, 3.0]),
            "overlap_area": rng.uniform(100, 3000),
            "overlap_iou": rng.uniform(0.05, 0.25),
            "impact_angle": rng.uniform(0, 30),
            "vehicle_size_ratio": rng.uniform(1.0, 1.5),
            "deceleration_rate": rng.uniform(5, 30),
        })
        labels.append(0)

    # ── MEDIUM severity ──
    for _ in range(samples_per_class):
        data.append({
            "speed_before_impact": rng.uniform(40, 120),
            "max_speed": rng.uniform(50, 140),
            "speed_differential": rng.uniform(10, 60),
            "num_vehicles": rng.choice([2.0, 2.0, 3.0, 3.0]),
            "overlap_area": rng.uniform(2000, 8000),
            "overlap_iou": rng.uniform(0.2, 0.5),
            "impact_angle": rng.uniform(20, 90),
            "vehicle_size_ratio": rng.uniform(1.2, 2.5),
            "deceleration_rate": rng.uniform(25, 80),
        })
        labels.append(1)

    # ── HIGH severity ──
    for _ in range(samples_per_class):
        data.append({
            "speed_before_impact": rng.uniform(80, 250),
            "max_speed": rng.uniform(100, 300),
            "speed_differential": rng.uniform(40, 150),
            "num_vehicles": rng.choice([2.0, 3.0, 3.0, 4.0, 5.0]),
            "overlap_area": rng.uniform(5000, 20000),
            "overlap_iou": rng.uniform(0.4, 0.85),
            "impact_angle": rng.uniform(60, 180),
            "vehicle_size_ratio": rng.uniform(1.5, 4.0),
            "deceleration_rate": rng.uniform(60, 200),
        })
        labels.append(2)

    # Convert to numpy array with consistent feature order
    X = np.array([[sample[f] for f in FEATURE_NAMES] for sample in data])
    y = np.array(labels)

    return X, y


def train_risk_model():
    """Train and save the risk severity model."""
    print("=" * 60)
    print("AURA — Risk Severity Model Training")
    print("=" * 60)

    # Generate data
    print("\n[1/4] Generating synthetic training data...")
    X, y = generate_synthetic_data(n_samples=3000)
    print(f"  Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Class distribution: LOW={sum(y==0)}, MEDIUM={sum(y==1)}, HIGH={sum(y==2)}")

    # Split
    print("\n[2/4] Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # Train XGBoost
    print("\n[3/4] Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=3,
        random_state=42,
        eval_metric="mlogloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)

    # Evaluate
    print("\n[4/4] Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = (y_pred == y_test).mean()

    print(f"\n  Accuracy: {accuracy:.2%}")
    print(f"\n  Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["LOW", "MEDIUM", "HIGH"],
        digits=3,
    ))

    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"           Predicted")
    print(f"           LOW  MED  HIGH")
    for i, label in enumerate(["LOW ", "MED ", "HIGH"]):
        print(f"  Actual {label} {cm[i]}")

    # Feature importance
    print("\n  Feature Importance:")
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    for i in sorted_idx:
        bar = "#" * int(importances[i] * 40)
        print(f"    {FEATURE_NAMES[i]:25s} {importances[i]:.3f} {bar}")

    # Save model
    model_path = config.RISK_MODEL_PATH
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n[OK] Model saved to: {model_path}")
    print("=" * 60)

    return model


if __name__ == "__main__":
    train_risk_model()
