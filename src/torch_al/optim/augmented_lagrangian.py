import torch
from torch.optim import Optimizer
from typing import Iterable, Dict, Any, Optional, Tuple

__all__ = ["AugmentedLagrangian"]

class AugmentedLagrangian(Optimizer):
    """
    Augmented Lagrangian optimizer wrapper.

    Parameters
    ----------
    params : iterable
        Model parameters to optimize.
    closure_requires : {"objective", "eq", "ineq"}
        A set indicating what the closure returns.
        Closure must return a dict with keys:
            - "objective": scalar tensor
            - "eq": tensor of equality constraint values (shape [m_eq]) or None
            - "ineq": tensor of inequality constraint values (shape [m_in]) or None
    base_optimizer_cls : torch.optim.Optimizer subclass
        Inner/base optimizer class (e.g., torch.optim.Adam).
    base_optimizer_kwargs : dict
        Keyword args for the base optimizer (e.g., lr=1e-3).
    rho : float
        Initial penalty parameter (ρ > 0).
    rho_scale : float
        Factor to increase ρ when constraints stall (e.g., 10.0).
    max_rho : float
        Upper bound on ρ to avoid blow-up.
    eq_dual_init : float
        Initial value for equality multipliers λ_eq.
    ineq_dual_init : float
        Initial value for inequality multipliers λ_in (projected to ≥0 after first update).
    eq_tolerance : float
        Tolerance for equality feasibility (L2 norm).
    ineq_tolerance : float
        Tolerance for inequality feasibility (violation hinge L2 norm).
    auto_increase_rho : bool
        If True, increases ρ when feasibility stalls.
    """
    def __init__(
        self,
        params,
        closure_requires=("objective", "eq", "ineq"),
        *,
        base_optimizer_cls=torch.optim.Adam,
        base_optimizer_kwargs=None,
        rho=1.0,
        rho_scale=10.0,
        max_rho=1e6,
        eq_dual_init=0.0,
        ineq_dual_init=0.0,
        eq_tolerance=1e-4,
        ineq_tolerance=1e-4,
        auto_increase_rho=True,
    ):
        if base_optimizer_kwargs is None:
            base_optimizer_kwargs = dict(lr=1e-3)
        if rho <= 0:
            raise ValueError("rho must be > 0")

        # >>> important: snapshot params so we can pass them twice
        params = list(params)
        if len(params) == 0:
            raise ValueError("AugmentedLagrangian received an empty parameter list")

        self.base_optimizer = base_optimizer_cls(params, **base_optimizer_kwargs)

        self.rho = float(rho)
        self.rho_scale = float(rho_scale)
        self.max_rho = float(max_rho)
        self.eq_tol = float(eq_tolerance)
        self.in_tol = float(ineq_tolerance)
        self.auto_increase_rho = bool(auto_increase_rho)

        self.closure_requires = set(closure_requires)
        if "objective" not in self.closure_requires:
            raise ValueError('closure must return key "objective"')

        # Will be initialized lazily on first closure call (to match device/dtype)
        self.eq_lambda = None
        self.in_lambda = None

        # For stall detection
        self._last_eq_norm = None
        self._last_in_norm = None

        # Store defaults to satisfy Optimizer API (even though we delegate)
        defaults = dict()
        super().__init__(params, defaults)

        self._eq_dual_init = float(eq_dual_init)
        self._ineq_dual_init = float(ineq_dual_init)

    def state_dict(self):
        sd = super().state_dict()
        # Add our extras
        sd["_al_state"] = {
            "rho": self.rho,
            "eq_lambda": None if self.eq_lambda is None else self.eq_lambda.detach().cpu(),
            "in_lambda": None if self.in_lambda is None else self.in_lambda.detach().cpu(),
            "last_eq_norm": self._last_eq_norm,
            "last_in_norm": self._last_in_norm,
        }
        # Include base optimizer state
        sd["_base"] = self.base_optimizer.state_dict()
        return sd

    def load_state_dict(self, state_dict):
        _al = state_dict.get("_al_state", {})
        self.rho = _al.get("rho", self.rho)
        self._last_eq_norm = _al.get("last_eq_norm", None)
        self._last_in_norm = _al.get("last_in_norm", None)
        # Lambdas loaded lazily on next step to pick device/dtype from closure outputs

        base_sd = state_dict.get("_base", None)
        if base_sd is not None:
            self.base_optimizer.load_state_dict(base_sd)
        super().load_state_dict(state_dict)

    def zero_grad(self, set_to_none: bool = False):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def _maybe_init_duals(self, eq, ineq):
        # Initialize duals to match device/dtype and shapes
        if eq is not None and self.eq_lambda is None:
            self.eq_lambda = torch.full_like(eq, self._eq_dual_init)
        if ineq is not None and self.in_lambda is None:
            self.in_lambda = torch.full_like(ineq, self._ineq_dual_init).clamp_min_(0.0)

    def _augmented_loss(self, objective, eq, ineq):
        """
        Build L_rho(θ, λ) = f(θ) + λ_eq^T c(θ) + (ρ/2)||c(θ)||^2
                             + (ρ/2)||[g(θ) + λ_in/ρ]_+||^2 - (1/(2ρ))||λ_in||^2
        The last constant term (in λ) does not affect gradient w.r.t. θ, so we omit it.
        """
        L = objective
        if eq is not None and eq.numel() > 0:
            L = L + (self.eq_lambda * eq).sum() + 0.5 * self.rho * (eq.pow(2).sum())
        if ineq is not None and ineq.numel() > 0:
            hinge = torch.relu(ineq + (self.in_lambda / self.rho))
            L = L + 0.5 * self.rho * (hinge.pow(2).sum())
        return L

    @torch.no_grad()
    def _update_duals(self, eq, ineq):
        if eq is not None and eq.numel() > 0:
            self.eq_lambda.add_(self.rho * eq)
        if ineq is not None and ineq.numel() > 0:
            self.in_lambda.add_(self.rho * ineq)
            self.in_lambda.clamp_min_(0.0)  # inequality duals must be ≥ 0

    def _feasibility_norms(self, eq, ineq):
        eq_norm = eq.norm().item() if (eq is not None and eq.numel() > 0) else 0.0
        in_norm = torch.relu(ineq).norm().item() if (ineq is not None and ineq.numel() > 0) else 0.0
        return eq_norm, in_norm

    def _maybe_increase_rho(self, eq_norm, in_norm):
        if not self.auto_increase_rho:
            return
        stalled = False
        if self._last_eq_norm is not None and eq_norm > 0.9 * self._last_eq_norm and eq_norm > self.eq_tol:
            stalled = True
        if self._last_in_norm is not None and in_norm > 0.9 * self._last_in_norm and in_norm > self.in_tol:
            stalled = True
        if stalled and self.rho < self.max_rho:
            self.rho = min(self.max_rho, self.rho * self.rho_scale)

        self._last_eq_norm, self._last_in_norm = eq_norm, in_norm

    def step(self, closure):
        """
        Step requires a closure that:
          - recomputes forward pass
          - returns dict: {"objective": scalar, "eq": tensor|None, "ineq": tensor|None}

        Typical usage:
            def closure():
                optimizer.zero_grad()
                f, ceq, cineq = compute_objective_and_constraints(...)
                # Build-only loss here; gradients will be taken on AL-augmented loss inside step()
                # So we return raw components.
                return {"objective": f, "eq": ceq, "ineq": cineq}
            loss = optimizer.step(closure)
        """
        with torch.enable_grad():
            out = closure()
            f = out["objective"]
            ceq = out.get("eq", None)
            cineq = out.get("ineq", None)

            self._maybe_init_duals(ceq, cineq)
            L = self._augmented_loss(f, ceq, cineq)
            self.base_optimizer.zero_grad()
            L.backward()

        # Inner/base optimizer update on θ
        self.base_optimizer.step()

        # Re-evaluate constraints at the new θ for dual updates & monitoring
        with torch.no_grad():
            out2 = closure()
            f2 = out2["objective"]
            ceq2 = out2.get("eq", None)
            cineq2 = out2.get("ineq", None)

            # Initialize duals if still None (e.g., first step when one kind appears later)
            self._maybe_init_duals(ceq2, cineq2)

            self._update_duals(ceq2, cineq2)
            eq_norm, in_norm = self._feasibility_norms(ceq2, cineq2)
            self._maybe_increase_rho(eq_norm, in_norm)

        # Return the *augmented* loss value for logging
        return L.detach()