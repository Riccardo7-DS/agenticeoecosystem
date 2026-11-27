import time
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class Detection:
    satellite: str
    detected: bool
    confidence: float  # 0-1
    timestamp: float  # Unix timestamp

class FireBeliefUpdater:
    def __init__(self, prior: float = 0.05, decay_rate: float = 0.95):
        """
        Initialize belief updater
        prior: Initial fire probability (0-1)
        decay_rate: Belief decay per hour (0.95 = 5% decay/hour)
        """
        self.belief = prior
        self.decay_rate = decay_rate
        self.last_update_time: Optional[float] = None  # set by the first detection
        self.likelihoods = {
            "sentinel-1": 0.90,
            "sentinel-2": 0.95,
            "sentinel-3-slstr": 0.92,
            "sentinel-3-olci": 0.80,  # Smoke detection is less certain
            "msg-seviri": 0.85,
            "mtg-fci": 0.88,
            "modis": 0.88,
            "goes": 0.87,
            "phisat-2": 0.90,
        }
        self.false_positives = {
            "sentinel-1": 0.01,
            "sentinel-2": 0.02,
            "sentinel-3-slstr": 0.03,
            "sentinel-3-olci": 0.05,
            "msg-seviri": 0.05,
            "mtg-fci": 0.04,
            "modis": 0.04,
            "goes": 0.05,
            "phisat-2": 0.02,
        }
        self.weights = {
            "sentinel-1": 1.0,
            "sentinel-2": 1.2,  # High trust in Sentinel-2
            "sentinel-3-slstr": 1.1,
            "sentinel-3-olci": 0.9,
            "msg-seviri": 1.0,
            "mtg-fci": 1.1,
            "modis": 0.9,
            "goes": 1.0,
            "phisat-2": 1.1,
        }

    def _apply_decay(self, current_time: float):
        """Apply temporal decay to belief"""
        if self.last_update_time is None:  # first detection: nothing to decay from
            self.last_update_time = current_time
            return
        time_elapsed_hours = (current_time - self.last_update_time) / 3600.0
        decay_factor = self.decay_rate ** time_elapsed_hours
        self.belief *= decay_factor
        self.belief = max(self.belief, 0.01)  # Minimum belief
        self.last_update_time = current_time

    def update(self, detection: Detection):
        """
        Update belief with a new detection
        Returns updated belief (0-1)
        """
        current_time = detection.timestamp
        self._apply_decay(current_time)

        # Get model parameters
        satellite = detection.satellite
        p_d_given_f = self.likelihoods.get(satellite, 0.85)
        p_d_given_not_f = self.false_positives.get(satellite, 0.05)
        weight = self.weights.get(satellite, 1.0)

        # Adjust likelihoods by confidence if available
        if detection.confidence < 1.0:
            p_d_given_f = p_d_given_f * detection.confidence
            p_d_given_not_f = p_d_given_not_f * (1 - detection.confidence)

        # Bayesian update
        if detection.detected:
            p_d = p_d_given_f * self.belief + p_d_given_not_f * (1 - self.belief)
            if p_d > 0:  # Avoid division by zero
                self.belief = (p_d_given_f * self.belief) / p_d
        else:
            p_not_d = (1 - p_d_given_f) * self.belief + (1 - p_d_given_not_f) * (1 - self.belief)
            if p_not_d > 0:
                self.belief = ((1 - p_d_given_f) * self.belief) / p_not_d

        # Apply weight (for multi-sensor consensus)
        self.belief = self.belief * weight + (1 - weight) * self.belief

        return self.belief

    def get_state(self) -> Dict:
        """Get current state as dictionary"""
        return {
            "belief": self.belief,
            "confidence": "high" if self.belief > 0.8 else "medium" if self.belief > 0.5 else "low",
            "last_update": self.last_update_time,
            "fire_probability": f"{self.belief:.1%}"
        }

# === USAGE EXAMPLE ===
if __name__ == "__main__":
    updater = FireBeliefUpdater(prior=0.05, decay_rate=0.95)

    # Simulate detections
    detections = [
        Detection(satellite="sentinel-2", detected=True, confidence=0.9, timestamp=time.time()),
        Detection(satellite="msg-seviri", detected=True, confidence=0.8, timestamp=time.time() + 900),  # 15 min later
        Detection(satellite="modis", detected=False, confidence=0.0, timestamp=time.time() + 1800),  # 30 min later
        Detection(satellite="sentinel-3-slstr", detected=True, confidence=0.95, timestamp=time.time() + 2700),  # 45 min later
    ]

    print("\n🚀 Production-Ready Belief Updater Demo")
    print("=" * 50)
    for det in detections:
        belief = updater.update(det)
        state = updater.get_state()
        print(f"{time.strftime('%H:%M', time.localtime(det.timestamp))} | "
              f"{det.satellite.upper():15} | "
              f"{'DETECTED' if det.detected else 'NO DETECT':10} | "
              f"Belief: {state['fire_probability']} | "
              f"Confidence: {state['confidence']}")