"""Control-theoretic baseline governors compatible with the current API."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..fitness import fitness_dept
from ..hierarchy import Hierarchy, clamp01


def _clone_hierarchy(h: Hierarchy) -> Hierarchy:
    """Create a deep copy of ``Hierarchy`` for controller simulations."""

    return Hierarchy(
        C=h.C,
        U_per_C=h.U_per_C,
        D_per_U=h.D_per_U,
        dims=h.dims,
        dept_vecs=h.dept_vecs.copy(),
        dept_vels=h.dept_vels.copy(),
        pbest=h.pbest.copy(),
        pbest_fit=h.pbest_fit.copy(),
        country_weights=h.country_weights.copy(),
        rg_graph=h.rg_graph.copy(),
    )


def _broadcast_target(h: Hierarchy, target: Optional[np.ndarray]) -> np.ndarray:
    """Return a target array shaped like ``dept_vecs``.

    ``target`` may be ``None`` (defaults to country weights), ``(dims,)``,
    ``(C, dims)`` or already ``(C, U, D, dims)``.
    """

    if target is None:
        base = h.country_weights[:, None, None, :]
        return np.broadcast_to(base, h.dept_vecs.shape).copy()

    arr = np.asarray(target, dtype=float)
    if arr.shape == (h.dims,):
        arr = arr.reshape(1, 1, 1, -1)
    elif arr.shape == (h.C, h.dims):
        arr = arr[:, None, None, :]
    if arr.shape != h.dept_vecs.shape:
        raise ValueError(
            f"target must broadcast to (C, U, D, dims); got {arr.shape}"
        )
    return np.broadcast_to(arr, h.dept_vecs.shape).copy()


class EWMA:
    """Exponentially Weighted Moving Average controller."""

    def __init__(self, beta: float = 0.1):
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be within [0, 1]")
        self.beta = beta
        self.name = f"EWMA(β={beta:.2f})"

    def update(self, h: Hierarchy, target: Optional[np.ndarray] = None) -> Hierarchy:
        tgt = _broadcast_target(h, target)
        h.dept_vecs = clamp01((1.0 - self.beta) * h.dept_vecs + self.beta * tgt)
        h.dept_vels.fill(0.0)
        return h


class MPC0:
    """Model predictive controller with dead-zone bang-bang behaviour."""

    def __init__(self, lambda_cost: float = 0.1):
        if lambda_cost < 0:
            raise ValueError("lambda_cost must be non-negative")
        self.lambda_cost = lambda_cost
        self.name = f"MPC-0(λ={lambda_cost:.2f})"

    def update(self, h: Hierarchy) -> Hierarchy:
        for c in range(h.C):
            target = h.country_weights[c]
            for u in range(h.U_per_C):
                for d in range(h.D_per_U):
                    x = h.dept_vecs[c, u, d]
                    error = target - x  # compliance error
                    control = np.zeros_like(x)
                    # Dead-zone bang-bang: only act if error exceeds threshold
                    upper = error > self.lambda_cost  # under-compliant: push up
                    lower = error < -self.lambda_cost  # over-compliant: push down
                    control[upper] = 1.0 - x[upper]
                    control[lower] = -x[lower]
                    h.dept_vecs[c, u, d] = clamp01(x + control)
        h.dept_vels.fill(0.0)
        return h


class PIDController:
    """PID controller with per-department integration and anti-windup."""

    def __init__(self, kp: float = 0.5, ki: float = 0.1, kd: float = 0.05):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral: Optional[np.ndarray] = None
        self.prev_error: Optional[np.ndarray] = None
        self.name = f"PID(kp={kp:.2f},ki={ki:.2f},kd={kd:.2f})"

    def update(self, h: Hierarchy, target: Optional[np.ndarray] = None) -> Hierarchy:
        tgt = _broadcast_target(h, target)
        error = tgt - h.dept_vecs

        if self.integral is None or self.integral.shape != error.shape:
            self.integral = np.zeros_like(error)
        if self.prev_error is None or self.prev_error.shape != error.shape:
            self.prev_error = np.zeros_like(error)

        p_term = self.kp * error
        self.integral += self.ki * error
        d_term = self.kd * (error - self.prev_error)

        self.integral = np.clip(self.integral, -1.0, 1.0)
        control = p_term + self.integral + d_term
        h.dept_vecs = clamp01(h.dept_vecs + control)

        self.prev_error = error
        h.dept_vels.fill(0.0)
        return h


def run_controller(
    controller,
    hierarchy: Hierarchy,
    n_iterations: int = 120,
    fitness_fn=None,
    **kwargs,
) -> Dict:
    """Run a control-theoretic baseline and record scalar fitness history."""

    if fitness_fn is None:
        fitness_fn = fitness_dept

    h = _clone_hierarchy(hierarchy)
    fitness_history = []

    for _ in range(n_iterations):
        h = controller.update(h)
        fit = fitness_fn(h, **kwargs)
        scalar = float(np.mean(fit)) if isinstance(fit, np.ndarray) else float(fit)
        fitness_history.append(scalar)

    convergence_idx = next(
        (i for i, value in enumerate(fitness_history) if value >= 0.95),
        n_iterations,
    )

    return {
        "controller": getattr(controller, "name", controller.__class__.__name__),
        "fitness_history": fitness_history,
        "final_fitness": fitness_history[-1] if fitness_history else None,
        "final_hierarchy": _clone_hierarchy(h),
        "convergence_time": convergence_idx,
    }
