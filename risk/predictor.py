"""
AURA — Risk Severity Predictor
Loads the trained model and predicts accident severity.
"""

import sys
import os
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config
from risk.feature_extractor import FEATURE_NAMES


class RiskPredictor:
    """Predicts accident severity (LOW / MEDIUM / HIGH)."""

    def __init__(self, model_path=None):
        """
        Load the trained risk model.

        Args:
            model_path: Path to the pickled model file.
        """
        self.model_path = model_path or config.RISK_MODEL_PATH
        self.labels = config.RISK_LABELS

        if not os.path.exists(self.model_path):
            print(f"[RISK] ⚠️  Model not found at {self.model_path}")
            print("[RISK] Run 'python risk/train_model.py' to train the model first.")
            self.model = None
            return

        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        print(f"[RISK] Model loaded from {self.model_path}")

    def predict(self, features_dict):
        """
        Predict severity from a feature dictionary.

        Args:
            features_dict: dict of feature_name → value

        Returns:
            (severity_label, confidence) e.g. ("HIGH", 0.87)
        """
        if self.model is None:
            # Fallback: simple rule-based prediction
            return self._fallback_predict(features_dict)

        # Build feature vector in correct order
        X = np.array([[features_dict[f] for f in FEATURE_NAMES]])

        # Predict class and probabilities
        pred_class = int(self.model.predict(X)[0])
        pred_proba = self.model.predict_proba(X)[0]
        confidence = float(pred_proba[pred_class])

        severity = self.labels.get(pred_class, "UNKNOWN")
        return severity, confidence

    def _fallback_predict(self, features):
        """Simple rule-based fallback if model isn't trained yet."""
        speed = features.get("speed_before_impact", 0)
        iou = features.get("overlap_iou", 0)

        if speed > 100 and iou > 0.4:
            return "HIGH", 0.6
        elif speed > 50 or iou > 0.3:
            return "MEDIUM", 0.5
        else:
            return "LOW", 0.5


# ── Quick test ──────────────────────────────────
if __name__ == "__main__":
    predictor = RiskPredictor()

    test_cases = [
        {
            "speed_before_impact": 30, "max_speed": 35, "speed_differential": 10,
            "num_vehicles": 2, "overlap_area": 1500, "overlap_iou": 0.15,
            "impact_angle": 15, "vehicle_size_ratio": 1.2, "deceleration_rate": 20,
        },
        {
            "speed_before_impact": 80, "max_speed": 100, "speed_differential": 40,
            "num_vehicles": 3, "overlap_area": 5000, "overlap_iou": 0.35,
            "impact_angle": 60, "vehicle_size_ratio": 2.0, "deceleration_rate": 50,
        },
        {
            "speed_before_impact": 180, "max_speed": 220, "speed_differential": 100,
            "num_vehicles": 3, "overlap_area": 12000, "overlap_iou": 0.7,
            "impact_angle": 140, "vehicle_size_ratio": 3.0, "deceleration_rate": 150,
        },
    ]

    for i, features in enumerate(test_cases):
        severity, conf = predictor.predict(features)
        print(f"  Test {i+1}: {severity} (confidence: {conf:.1%})")
