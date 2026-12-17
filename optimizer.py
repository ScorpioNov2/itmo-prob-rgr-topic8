from copy import deepcopy
import numpy as np

from config import (
    ACCEL_PARAMS,
    BASE_PARAMS,
    MAX_BUDGET,
    MAX_DAYS,
    N_SIM,
    SEED,
)
from generator import run_monte_carlo


def build_interpolated_params(alpha: float) -> dict:
    """Линейная интерполяция параметров этапа dev между BASE (alpha=0) и ACCEL (alpha=1)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    params = deepcopy(BASE_PARAMS)

    for metric in ("T", "C"):
        for param_key in ("a", "c", "b"):
            v_base = float(BASE_PARAMS["dev"][metric][param_key])
            v_accel = float(ACCEL_PARAMS["dev"][metric][param_key])
            params["dev"][metric][param_key] = (1.0 - alpha) * v_base + alpha * v_accel

    return params


def find_optimal_scenario(steps: int = 101) -> dict:
    """Поиск оптимального уровня ускорения alpha по максимуму P(T <= MAX_DAYS и C <= MAX_BUDGET)."""
    alphas = np.linspace(0.0, 1.0, steps)
    curve = []

    for a in alphas:
        alpha_val = round(float(a), 4)
        params = build_interpolated_params(alpha_val)
        sim = run_monte_carlo(params, n_sim=N_SIM, seed=SEED)

        t_total = sim["T_total"]
        c_total = sim["C_total"]

        p_success = float(np.mean((t_total <= MAX_DAYS) & (c_total <= MAX_BUDGET)))
        p_over_days = float(np.mean(t_total > MAX_DAYS))
        p_over_budget = float(np.mean(c_total > MAX_BUDGET))

        curve.append({
            "alpha": alpha_val,
            "P_success": round(p_success, 6),
            "P_over_days": round(p_over_days, 6),
            "P_over_budget": round(p_over_budget, 6),
        })

    best = max(curve, key=lambda row: row["P_success"])
    return {
        "best": best,
        "curve": curve,
    }
