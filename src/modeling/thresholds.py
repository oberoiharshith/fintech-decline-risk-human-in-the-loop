import numpy as np

def expected_value_threshold(p_decline: np.ndarray, amount: np.ndarray, cost_per_decline: float = 3.0, margin_rate: float = 0.015) -> np.ndarray:
    """
    Simple decision rule for an intervention queue.

    Interpretations (example):
    - If a transaction is likely to decline, we might trigger a human review or
      an automated step-up flow. That has a cost.
    - Approving a legitimate transaction yields some margin.

    We enqueue if expected net value is positive:
      EV = p_decline * (savings_if_prevented_decline) - intervention_cost
    Where savings_if_prevented_decline ~ amount * margin_rate

    Returns: boolean mask (True => enqueue)
    """
    savings = amount * margin_rate
    ev = p_decline * savings - cost_per_decline
    return ev > 0
