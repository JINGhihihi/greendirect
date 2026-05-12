from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from shell.green_direct.alliance_config import AllianceUnitConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_JSON = PROJECT_ROOT / "Analysis" / "GreenDirect" / "data_indus_audit.json"
DEFAULT_AUDIT_TXT = PROJECT_ROOT / "Analysis" / "GreenDirect" / "data_indus_audit.txt"
BACKEND_PRIORITY = ["python_stn", "python_callable", "matlab_engine", "csv_template", "fallback_synthetic"]


def _resolve_model_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _to_24_point_curve(price_curve_yuan_mwh: np.ndarray) -> np.ndarray:
    curve = np.asarray(price_curve_yuan_mwh, dtype=float)
    if curve.size == 24:
        return curve
    if curve.size != 96:
        raise ValueError(f"price_curve_yuan_mwh must have length 96 or 24, got {curve.size}.")
    return curve.reshape(24, 4).mean(axis=1)


def _expand_24_to_96(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 96:
        return values
    if values.size != 24:
        raise ValueError(f"Expected 24 or 96 values, got {values.size}.")
    return np.repeat(values, 4)


def _fallback_profile_csv(model_path: Path, industry_type: str) -> Path | None:
    # The default market experiment intentionally keeps all alliances on the
    # same powder_stn load model and varies only scale. Other aliases are kept
    # here for later sensitivity analysis, not mixed into the default training.
    candidates = {
        "powder": "stn_flexibility_steelpowder.csv",
        "powder_stn": "stn_flexibility_steelpowder.csv",
        "steelpowder": "stn_flexibility_steelpowder.csv",
        "cement": "stn_flexibility_cement.csv",
        "cement_stn": "stn_flexibility_cement.csv",
        "continuous_load": "stn_flexibility_steelpowder.csv",
        "steelmaking": "rtn_flexibility_steelmaking.csv",
        "steel": "rtn_flexibility_steelmaking.csv",
        "steel_rtn": "rtn_flexibility_steelmaking.csv",
    }
    filename = candidates.get(industry_type.lower(), "stn_flexibility_steelpowder.csv")
    candidate = model_path / filename
    if candidate.exists():
        return candidate
    matches = sorted(model_path.glob("*flexibility*.csv"))
    return matches[0] if matches else None


def _normalize_profile(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return np.ones_like(values)
    values = np.nan_to_num(values, nan=float(np.nanmean(values)))
    mean = float(values.mean())
    if mean <= 1e-9:
        return np.ones_like(values)
    return values / mean


def _discover_python_callable(model_path: Path) -> tuple[Callable | None, str | None]:
    candidate_names = {
        "solve_day",
        "optimize_day",
        "solve_industry_day",
        "run_model",
    }
    if not model_path.exists():
        return None, None
    for py_path in sorted(model_path.rglob("*.py")):
        if py_path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"_green_direct_industry_{py_path.stem}", py_path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            continue
        for name in candidate_names:
            fn = getattr(module, name, None)
            if callable(fn):
                return fn, str(py_path)
    return None, None


def inspect_data_indus(data_indus_path: str | Path) -> dict[str, Any]:
    path = _resolve_model_path(data_indus_path)
    files = sorted([p for p in path.rglob("*") if p.is_file()]) if path.exists() else []
    file_type_counts: dict[str, int] = {}
    csv_columns: dict[str, list[str]] = {}
    mat_variables: dict[str, list[str]] = {}

    for file_path in files:
        suffix = file_path.suffix.lower() or "<none>"
        file_type_counts[suffix] = file_type_counts.get(suffix, 0) + 1
        rel = str(file_path.relative_to(PROJECT_ROOT))
        if suffix == ".csv":
            try:
                csv_columns[rel] = list(pd.read_csv(file_path, nrows=0).columns)
            except Exception as exc:
                csv_columns[rel] = [f"<unreadable: {exc}>"]
        elif suffix == ".mat":
            try:
                from scipy.io import loadmat

                mat = loadmat(file_path, variable_names=None)
                mat_variables[rel] = sorted(k for k in mat.keys() if not k.startswith("__"))
            except Exception as exc:
                mat_variables[rel] = [f"<unreadable: {exc}>"]

    py_callable, py_callable_path = _discover_python_callable(path)
    matlab_scripts = [str(p.relative_to(PROJECT_ROOT)) for p in files if p.suffix.lower() == ".m"]
    typical_load_csvs = [
        str(p.relative_to(PROJECT_ROOT))
        for p in files
        if p.suffix.lower() == ".csv" and "flexibility" in p.name.lower()
    ]
    stn_param_files = [
        str(p.relative_to(PROJECT_ROOT))
        for p in files
        if "stn" in str(p).lower() and p.suffix.lower() in {".xlsx", ".mat", ".m"}
    ]

    return {
        "data_indus_path": str(path),
        "exists": path.exists(),
        "files": [str(p.relative_to(PROJECT_ROOT)) for p in files],
        "file_type_counts": file_type_counts,
        "has_python_callable": py_callable is not None,
        "python_callable_path": py_callable_path,
        "has_matlab_main_script": any("demo" in p.lower() or "main" in p.lower() for p in matlab_scripts),
        "matlab_main_scripts": [
            p for p in matlab_scripts if "demo" in p.lower() or "main" in p.lower()
        ],
        "has_typical_load_csv": bool(typical_load_csvs),
        "typical_load_csvs": typical_load_csvs,
        "has_stn_parameter_file": bool(stn_param_files),
        "stn_parameter_files": stn_param_files,
        "csv_columns": csv_columns,
        "mat_variables": mat_variables,
    }


def write_data_indus_audit(audit: dict[str, Any]) -> tuple[Path, Path]:
    DEFAULT_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_AUDIT_JSON.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    lines = [
        f"data_indus_path: {audit['data_indus_path']}",
        f"exists: {audit['exists']}",
        f"file_type_counts: {audit['file_type_counts']}",
        f"has_python_callable: {audit['has_python_callable']}",
        f"python_callable_path: {audit['python_callable_path']}",
        f"has_matlab_main_script: {audit['has_matlab_main_script']}",
        f"has_typical_load_csv: {audit['has_typical_load_csv']}",
        f"has_stn_parameter_file: {audit['has_stn_parameter_file']}",
        "matlab_main_scripts:",
        *[f"  - {p}" for p in audit["matlab_main_scripts"]],
        "typical_load_csvs:",
        *[f"  - {p}" for p in audit["typical_load_csvs"]],
    ]
    DEFAULT_AUDIT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return DEFAULT_AUDIT_JSON, DEFAULT_AUDIT_TXT


def default_stn_params(industry_type: str) -> dict[str, Any]:
    """
    Compact Python STN defaults for smoke-testable green-direct resources.

    The MATLAB STN code includes process-specific units; some e terms are scaled
    down by /1000 there. Here e is MW by mode and g is ton/hour by mode. The
    load_scale, energy_scale, and production_scale hooks keep unit calibration
    explicit for later replacement with audited plant parameters.
    """
    key = industry_type.lower()
    if key in {"cement", "cement_stn"}:
        return {
            "g": [[0.0, 0.45, 0.90], [0.0, 0.35, 0.75]],
            "e": [[0.0, 1.20, 2.60], [0.0, 1.40, 3.00]],
            "Smax": [80.0, 80.0],
            "S0": [8.0, 8.0],
            "Starget": [12.0, 12.0],
            "load_smooth_penalty": 0.0,
        }
    if key in {"steel", "steelmaking", "steel_rtn"}:
        return {
            "g": [[0.0, 0.60, 1.25], [0.0, 0.50, 1.10]],
            "e": [[0.0, 1.80, 4.20], [0.0, 1.70, 3.80]],
            "Smax": [100.0, 100.0],
            "S0": [10.0, 10.0],
            "Starget": [14.0, 14.0],
            "load_smooth_penalty": 0.0,
        }
    return {
        "g": [[0.0, 0.55, 1.10], [0.0, 0.45, 0.95]],
        "e": [[0.0, 1.50, 3.30], [0.0, 1.60, 3.60]],
        "Smax": [90.0, 90.0],
        "S0": [8.0, 8.0],
        "Starget": [13.0, 13.0],
        "load_smooth_penalty": 0.0,
    }


class STNIndustrialLoadOptimizer:
    def __init__(self, solver_preference: str = "gurobi") -> None:
        self.solver_preference = solver_preference

    def solve_stn_day(
        self,
        price_curve_yuan_mwh: np.ndarray,
        q_direct_forecast_mw: np.ndarray,
        stn_params: dict,
        horizon: int = 96,
        dt_hours: float = 0.25,
    ) -> dict[str, Any]:
        price = np.asarray(price_curve_yuan_mwh, dtype=float)
        q_direct = np.asarray(q_direct_forecast_mw, dtype=float)
        if price.size != horizon or q_direct.size != horizon:
            raise ValueError("price_curve_yuan_mwh and q_direct_forecast_mw must match horizon.")

        if not bool(stn_params.get("use_milp", False)):
            return self._solve_fast_dispatch(price, q_direct, stn_params, horizon, dt_hours)

        try:
            return self._solve_with_gurobi(price, q_direct, stn_params, horizon, dt_hours)
        except Exception as gurobi_exc:
            try:
                return self._solve_with_scipy(price, q_direct, stn_params, horizon, dt_hours)
            except Exception as scipy_exc:
                return self._solve_heuristic(
                    price,
                    q_direct,
                    stn_params,
                    horizon,
                    dt_hours,
                    f"gurobi failed: {gurobi_exc}; scipy milp failed: {scipy_exc}",
                )

    def _solve_fast_dispatch(
        self,
        price: np.ndarray,
        q_direct: np.ndarray,
        stn_params: dict,
        horizon: int,
        dt_hours: float,
    ) -> dict[str, Any]:
        g, e, smax, s0, starget = self._arrays(stn_params)
        n_proc, n_modes = g.shape
        load_scale = float(stn_params.get("load_scale", 1.0))
        energy_scale = float(stn_params.get("energy_scale", 1.0))
        production_scale = float(stn_params.get("production_scale", 1.0))

        score = (q_direct - float(np.median(q_direct))) - 0.002 * (price - float(np.median(price)))
        best_slots = np.argsort(score)[::-1]
        modes = np.zeros((n_proc, horizon), dtype=int)

        for n in range(n_proc):
            remaining = float(starget[n])
            for t in best_slots:
                if remaining <= 1e-9:
                    break
                feasible_modes = [
                    m for m in range(1, n_modes)
                    if s0[n] + starget[n] <= smax[n] + 1e-9 and g[n, m] > 0
                ]
                if not feasible_modes:
                    continue
                mode = max(feasible_modes, key=lambda m: g[n, m])
                modes[n, int(t)] = int(mode)
                remaining -= g[n, mode] * dt_hours * production_scale

            if remaining > 1e-9:
                for t in best_slots:
                    if modes[n, int(t)] == 0:
                        modes[n, int(t)] = n_modes - 1
                        remaining -= g[n, n_modes - 1] * dt_hours * production_scale
                        if remaining <= 1e-9:
                            break

        load = np.zeros(horizon, dtype=float)
        production_by_proc = np.zeros((n_proc, horizon), dtype=float)
        inventory = np.zeros((n_proc, horizon), dtype=float)
        for t in range(horizon):
            for n in range(n_proc):
                mode = int(modes[n, t])
                load[t] += e[n, mode] * load_scale * energy_scale
                production_by_proc[n, t] = g[n, mode] * load_scale * production_scale * dt_hours
                inventory[n, t] = min(float(smax[n]), float(s0[n]) + production_by_proc[n, : t + 1].sum())

        return self._format_solution(
            load=load,
            production=production_by_proc[-1],
            inventory=inventory,
            modes=modes,
            objective_value=float(np.sum(price * np.maximum(load - q_direct, 0.0) * dt_hours)),
            solver_status="python_stn_fast_dispatch",
        )

    def _arrays(self, stn_params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = np.asarray(stn_params["g"], dtype=float)
        e = np.asarray(stn_params["e"], dtype=float)
        smax = np.asarray(stn_params["Smax"], dtype=float)
        s0 = np.asarray(stn_params["S0"], dtype=float)
        starget = np.asarray(stn_params["Starget"], dtype=float)
        if g.shape != e.shape:
            raise ValueError("STN g and e must have the same shape.")
        return g, e, smax, s0, starget

    def _solve_with_gurobi(
        self,
        price: np.ndarray,
        q_direct: np.ndarray,
        stn_params: dict,
        horizon: int,
        dt_hours: float,
    ) -> dict[str, Any]:
        import gurobipy as gp
        from gurobipy import GRB

        g, e, smax, s0, starget = self._arrays(stn_params)
        n_proc, n_modes = g.shape
        load_scale = float(stn_params.get("load_scale", 1.0))
        energy_scale = float(stn_params.get("energy_scale", 1.0))
        production_scale = float(stn_params.get("production_scale", 1.0))

        model = gp.Model("green_direct_python_stn")
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = float(stn_params.get("time_limit_seconds", 20.0))

        x = model.addVars(n_proc, n_modes, horizon, vtype=GRB.BINARY, name="I")
        s = model.addVars(n_proc, horizon + 1, lb=0.0, name="S")
        d = model.addVars(horizon, lb=0.0, name="def")

        for n in range(n_proc):
            model.addConstr(s[n, 0] == float(s0[n]))
            for t in range(horizon):
                model.addConstr(gp.quicksum(x[n, m, t] for m in range(n_modes)) == 1)
                production = gp.quicksum(g[n, m] * x[n, m, t] for m in range(n_modes))
                model.addConstr(s[n, t + 1] == s[n, t] + production * dt_hours * production_scale)
                model.addConstr(s[n, t + 1] <= float(smax[n]))
            model.addConstr(s[n, horizon] >= float(s0[n] + starget[n]))

        for t in range(horizon):
            load_expr = gp.quicksum(e[n, m] * x[n, m, t] for n in range(n_proc) for m in range(n_modes))
            load_expr = load_expr * load_scale * energy_scale
            model.addConstr(d[t] >= load_expr - float(q_direct[t]))

        model.setObjective(gp.quicksum(float(price[t]) * d[t] * dt_hours for t in range(horizon)), GRB.MINIMIZE)
        model.optimize()
        if model.Status not in {GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL}:
            raise RuntimeError(f"Gurobi STN status={model.Status}")

        modes = np.zeros((n_proc, horizon), dtype=int)
        load = np.zeros(horizon, dtype=float)
        production_by_proc = np.zeros((n_proc, horizon), dtype=float)
        inventory = np.zeros((n_proc, horizon), dtype=float)
        for t in range(horizon):
            for n in range(n_proc):
                mode_values = [x[n, m, t].X for m in range(n_modes)]
                mode = int(np.argmax(mode_values))
                modes[n, t] = mode
                production_by_proc[n, t] = g[n, mode] * load_scale * production_scale * dt_hours
                inventory[n, t] = s[n, t + 1].X
                load[t] += e[n, mode] * load_scale * energy_scale

        return self._format_solution(
            load=load,
            production=production_by_proc[-1],
            inventory=inventory,
            modes=modes,
            objective_value=float(model.ObjVal),
            solver_status=f"gurobi_status_{model.Status}",
        )

    def _solve_with_scipy(
        self,
        price: np.ndarray,
        q_direct: np.ndarray,
        stn_params: dict,
        horizon: int,
        dt_hours: float,
    ) -> dict[str, Any]:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix, vstack

        g, e, smax, s0, starget = self._arrays(stn_params)
        n_proc, n_modes = g.shape
        load_scale = float(stn_params.get("load_scale", 1.0))
        energy_scale = float(stn_params.get("energy_scale", 1.0))
        production_scale = float(stn_params.get("production_scale", 1.0))

        n_x = n_proc * n_modes * horizon
        n_s = n_proc * (horizon + 1)
        n_d = horizon
        total_vars = n_x + n_s + n_d

        def x_idx(n: int, m: int, t: int) -> int:
            return (n * n_modes + m) * horizon + t

        def s_idx(n: int, t: int) -> int:
            return n_x + n * (horizon + 1) + t

        def d_idx(t: int) -> int:
            return n_x + n_s + t

        c = np.zeros(total_vars, dtype=float)
        for t in range(horizon):
            c[d_idx(t)] = price[t] * dt_hours

        integrality = np.zeros(total_vars, dtype=int)
        integrality[:n_x] = 1
        lb = np.zeros(total_vars, dtype=float)
        ub = np.full(total_vars, np.inf, dtype=float)
        ub[:n_x] = 1.0
        for n in range(n_proc):
            for t in range(horizon + 1):
                ub[s_idx(n, t)] = smax[n]

        rows = []
        lower = []
        upper = []

        for n in range(n_proc):
            row = lil_matrix((1, total_vars))
            row[0, s_idx(n, 0)] = 1.0
            rows.append(row)
            lower.append(s0[n])
            upper.append(s0[n])

            for t in range(horizon):
                row = lil_matrix((1, total_vars))
                for m in range(n_modes):
                    row[0, x_idx(n, m, t)] = 1.0
                rows.append(row)
                lower.append(1.0)
                upper.append(1.0)

                row = lil_matrix((1, total_vars))
                row[0, s_idx(n, t + 1)] = 1.0
                row[0, s_idx(n, t)] = -1.0
                for m in range(n_modes):
                    row[0, x_idx(n, m, t)] = -g[n, m] * dt_hours * production_scale
                rows.append(row)
                lower.append(0.0)
                upper.append(0.0)

            row = lil_matrix((1, total_vars))
            row[0, s_idx(n, horizon)] = 1.0
            rows.append(row)
            lower.append(s0[n] + starget[n])
            upper.append(np.inf)

        for t in range(horizon):
            row = lil_matrix((1, total_vars))
            row[0, d_idx(t)] = 1.0
            for n in range(n_proc):
                for m in range(n_modes):
                    row[0, x_idx(n, m, t)] = -e[n, m] * load_scale * energy_scale
            rows.append(row)
            lower.append(-q_direct[t])
            upper.append(np.inf)

        matrix = vstack(rows, format="csr")
        constraint = LinearConstraint(matrix.tocsr(), np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
        result = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraint)
        if not result.success:
            raise RuntimeError(result.message)

        z = result.x
        modes = np.zeros((n_proc, horizon), dtype=int)
        load = np.zeros(horizon, dtype=float)
        production_by_proc = np.zeros((n_proc, horizon), dtype=float)
        inventory = np.zeros((n_proc, horizon), dtype=float)
        for t in range(horizon):
            for n in range(n_proc):
                mode_values = [z[x_idx(n, m, t)] for m in range(n_modes)]
                mode = int(np.argmax(mode_values))
                modes[n, t] = mode
                production_by_proc[n, t] = g[n, mode] * load_scale * production_scale * dt_hours
                inventory[n, t] = z[s_idx(n, t + 1)]
                load[t] += e[n, mode] * load_scale * energy_scale

        return self._format_solution(
            load=load,
            production=production_by_proc[-1],
            inventory=inventory,
            modes=modes,
            objective_value=float(result.fun),
            solver_status=f"scipy_milp_{result.message}",
        )

    def _solve_heuristic(
        self,
        price: np.ndarray,
        q_direct: np.ndarray,
        stn_params: dict,
        horizon: int,
        dt_hours: float,
        reason: str,
    ) -> dict[str, Any]:
        g, e, _smax, s0, starget = self._arrays(stn_params)
        n_proc, n_modes = g.shape
        load_scale = float(stn_params.get("load_scale", 1.0))
        energy_scale = float(stn_params.get("energy_scale", 1.0))
        production_scale = float(stn_params.get("production_scale", 1.0))

        score = (q_direct - np.median(q_direct)) - 0.002 * (price - np.median(price))
        active_slots = np.argsort(score)[-max(1, int(0.35 * horizon)) :]
        modes = np.zeros((n_proc, horizon), dtype=int)
        modes[:, active_slots] = n_modes - 1
        load = np.zeros(horizon, dtype=float)
        production_by_proc = np.zeros((n_proc, horizon), dtype=float)
        inventory = np.zeros((n_proc, horizon), dtype=float)
        for t in range(horizon):
            for n in range(n_proc):
                mode = modes[n, t]
                load[t] += e[n, mode] * load_scale * energy_scale
                production_by_proc[n, t] = g[n, mode] * load_scale * production_scale * dt_hours
                inventory[n, t] = s0[n] + production_by_proc[n, : t + 1].sum()

        return self._format_solution(
            load=load,
            production=production_by_proc[-1],
            inventory=inventory,
            modes=modes,
            objective_value=float(np.sum(price * np.maximum(load - q_direct, 0.0) * dt_hours)),
            solver_status=f"heuristic_python_stn_fallback: {reason}",
        )

    @staticmethod
    def _format_solution(
        *,
        load: np.ndarray,
        production: np.ndarray,
        inventory: np.ndarray,
        modes: np.ndarray,
        objective_value: float,
        solver_status: str,
    ) -> dict[str, Any]:
        operation_mode = ["|".join(f"p{n}:m{int(modes[n, t])}" for n in range(modes.shape[0])) for t in range(load.size)]
        inventory_state = [";".join(f"{inventory[n, t]:.4f}" for n in range(inventory.shape[0])) for t in range(load.size)]
        return {
            "industrial_load_forecast_mw": np.asarray(load, dtype=float),
            "industrial_load_actual_mw": np.asarray(load, dtype=float),
            "product_output_forecast_ton": np.asarray(production, dtype=float),
            "product_output_actual_ton": np.asarray(production, dtype=float),
            "inventory_state": inventory_state,
            "operation_mode": operation_mode,
            "objective_value": float(objective_value),
            "solver_status": solver_status,
        }


class IndustryLoadOptimizerAdapter:
    def __init__(
        self,
        model_path: str | Path = "data_indus",
        model_name: str = "data_indus",
        backend: str = "auto",
    ) -> None:
        self.model_path = _resolve_model_path(model_path)
        self.model_name = model_name
        self.backend = backend
        self._callable, self._callable_path = _discover_python_callable(self.model_path)
        self.stn_optimizer = STNIndustrialLoadOptimizer()
        self.used_fallback = False
        self.fallback_reason = ""
        self.last_backend = ""
        self.last_solver_status = ""
        self._warned_fallback = False

    def solve_day(
        self,
        trade_date,
        price_curve_yuan_mwh: np.ndarray,
        alliance_config: AllianceUnitConfig,
        context: dict | None = None,
    ) -> pd.DataFrame:
        curve = np.asarray(price_curve_yuan_mwh, dtype=float)
        if curve.size != 96:
            raise ValueError(f"price_curve_yuan_mwh must have length 96, got {curve.size}.")
        if not np.isfinite(curve).all():
            raise ValueError("price_curve_yuan_mwh contains non-finite values.")

        context = context or {}
        q_direct = np.asarray(context.get("q_direct_forecast_mw", np.zeros(96)), dtype=float)
        if q_direct.size != 96:
            raise ValueError(f"q_direct_forecast_mw must have length 96, got {q_direct.size}.")

        requested = getattr(alliance_config, "industry_backend", self.backend)
        backends = BACKEND_PRIORITY if requested in {"auto", ""} else [requested]
        errors: list[str] = []
        for backend in backends:
            try:
                if backend == "python_stn":
                    return self._solve_with_python_stn(trade_date, curve, q_direct, alliance_config)
                if backend == "python_callable":
                    return self._solve_with_callable(trade_date, curve, alliance_config, context)
                if backend == "matlab_engine":
                    raise RuntimeError("MATLAB Engine backend is optional and not wired as the main path.")
                if backend == "csv_template":
                    return self._solve_with_csv_template(trade_date, curve, alliance_config)
                if backend == "fallback_synthetic":
                    return self._solve_with_fallback_synthetic(trade_date, curve, alliance_config)
                raise ValueError(f"Unknown industry backend: {backend!r}")
            except Exception as exc:
                errors.append(f"{backend}: {exc}")

        self.fallback_reason = "; ".join(errors)
        return self._solve_with_fallback_synthetic(trade_date, curve, alliance_config)

    def _solve_with_python_stn(
        self,
        trade_date,
        price_curve: np.ndarray,
        q_direct: np.ndarray,
        alliance_config: AllianceUnitConfig,
    ) -> pd.DataFrame:
        params = default_stn_params(alliance_config.industry_type)
        params["load_scale"] = float(getattr(alliance_config, "load_scale", 1.0))
        params["energy_scale"] = float(getattr(alliance_config, "energy_scale", 1.0))
        params["production_scale"] = float(getattr(alliance_config, "production_scale", 1.0))
        params["use_milp"] = bool(getattr(alliance_config, "stn_use_milp", False))
        solution = self.stn_optimizer.solve_stn_day(
            price_curve_yuan_mwh=price_curve,
            q_direct_forecast_mw=q_direct,
            stn_params=params,
            horizon=96,
            dt_hours=0.25,
        )
        self.last_backend = "python_stn"
        self.last_solver_status = str(solution["solver_status"])
        self.used_fallback = "heuristic_python_stn_fallback" in self.last_solver_status
        df = pd.DataFrame(
            {
                "trade_date": pd.Timestamp(trade_date).normalize(),
                "slot_96": np.arange(96, dtype=int),
                "industrial_load_forecast_mw": solution["industrial_load_forecast_mw"],
                "industrial_load_actual_mw": solution["industrial_load_actual_mw"],
                "product_output_forecast_ton": solution["product_output_forecast_ton"],
                "product_output_actual_ton": solution["product_output_actual_ton"],
                "inventory_state": solution["inventory_state"],
                "operation_mode": solution["operation_mode"],
                "process_state": solution["solver_status"],
                "objective_value": solution["objective_value"],
                "solver_status": solution["solver_status"],
                "industry_backend": "python_stn",
            }
        )
        self._validate_result(df)
        return df

    def _solve_with_callable(
        self,
        trade_date,
        price_curve: np.ndarray,
        alliance_config: AllianceUnitConfig,
        context: dict | None,
    ) -> pd.DataFrame:
        if self._callable is None:
            raise RuntimeError("data_indus Python callable not found.")
        result = self._callable(  # type: ignore[misc]
            trade_date=trade_date,
            price_curve_yuan_mwh=price_curve,
            alliance_config=alliance_config,
            context=context or {},
        )
        df = pd.DataFrame(result).copy()
        if len(df) == 24:
            df = self._expand_result_df(df)
        df["industry_backend"] = "python_callable"
        self.last_backend = "python_callable"
        self.last_solver_status = "python_callable"
        self._validate_result(df)
        return df

    def _solve_with_csv_template(
        self,
        trade_date,
        price_curve: np.ndarray,
        alliance_config: AllianceUnitConfig,
    ) -> pd.DataFrame:
        csv_path = _fallback_profile_csv(self.model_path, alliance_config.industry_type)
        if csv_path is None:
            raise RuntimeError("No data_indus flexibility CSV found.")
        return self._template_schedule(trade_date, price_curve, alliance_config, csv_path, "csv_template")

    def _solve_with_fallback_synthetic(
        self,
        trade_date,
        price_curve: np.ndarray,
        alliance_config: AllianceUnitConfig,
    ) -> pd.DataFrame:
        self.used_fallback = True
        if not self._warned_fallback:
            print("[Warning] data_indus model not callable; using fallback industrial load schedule.")
            if self.fallback_reason:
                print(f"[Warning] fallback reason: {self.fallback_reason}")
            self._warned_fallback = True
        csv_path = _fallback_profile_csv(self.model_path, alliance_config.industry_type)
        return self._template_schedule(trade_date, price_curve, alliance_config, csv_path, "fallback_synthetic")

    def _template_schedule(
        self,
        trade_date,
        price_curve: np.ndarray,
        alliance_config: AllianceUnitConfig,
        csv_path: Path | None,
        backend_name: str,
    ) -> pd.DataFrame:
        price_24 = _to_24_point_curve(price_curve)
        if csv_path is not None:
            base = pd.read_csv(csv_path)
            day1 = base.loc[base["Day"].astype(int) == 1].sort_values("Hour")
            load_24 = pd.to_numeric(day1["P_optimal"], errors="coerce").to_numpy(dtype=float)
            if load_24.size != 24:
                load_24 = np.resize(load_24, 24)
        else:
            load_24 = np.ones(24, dtype=float)

        profile = _normalize_profile(load_24)
        price_centered = price_24 - float(np.mean(price_24))
        price_scale = float(np.std(price_24)) or 1.0
        price_response = np.clip(1.0 - 0.08 * price_centered / price_scale, 0.85, 1.15)

        avg_load_mw = max(1.0, float(alliance_config.line_capacity_mw) * 0.85)
        avg_load_mw *= float(getattr(alliance_config, "load_scale", 1.0))
        actual_24 = np.clip(avg_load_mw * profile * price_response, 0.0, None)
        forecast_24 = np.clip(avg_load_mw * profile, 0.0, None)

        actual_96 = _expand_24_to_96(actual_24)
        forecast_96 = _expand_24_to_96(forecast_24)
        product_actual = actual_96 * 0.25 * float(alliance_config.product_output_ton_per_mwh)
        product_forecast = forecast_96 * 0.25 * float(alliance_config.product_output_ton_per_mwh)

        self.last_backend = backend_name
        self.last_solver_status = backend_name
        out = pd.DataFrame(
            {
                "trade_date": pd.Timestamp(trade_date).normalize(),
                "slot_96": np.arange(96, dtype=int),
                "industrial_load_forecast_mw": forecast_96,
                "industrial_load_actual_mw": actual_96,
                "product_output_forecast_ton": product_forecast,
                "product_output_actual_ton": product_actual,
                "operation_mode": backend_name,
                "inventory_state": pd.NA,
                "process_state": backend_name,
                "objective_value": float("nan"),
                "solver_status": backend_name,
                "industry_backend": backend_name,
            }
        )
        self._validate_result(out)
        return out

    @staticmethod
    def _expand_result_df(df: pd.DataFrame) -> pd.DataFrame:
        repeated = df.loc[df.index.repeat(4)].reset_index(drop=True).copy()
        repeated["slot_96"] = np.arange(96, dtype=int)
        return repeated

    @staticmethod
    def _validate_result(df: pd.DataFrame) -> None:
        required = {
            "trade_date",
            "slot_96",
            "industrial_load_forecast_mw",
            "industrial_load_actual_mw",
            "product_output_forecast_ton",
            "product_output_actual_ton",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Industry load result missing columns: {sorted(missing)}")
        if len(df) != 96:
            raise ValueError(f"Industry load result must contain 96 rows, got {len(df)}.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect or exercise the data_indus adapter.")
    parser.add_argument("--inspect_data_indus", action="store_true")
    parser.add_argument("--data_indus_path", type=str, default="data_indus")
    return parser


def _run_inspect(data_indus_path: str) -> None:
    audit = inspect_data_indus(data_indus_path)
    json_path, txt_path = write_data_indus_audit(audit)
    print(f"data_indus_path: {audit['data_indus_path']}")
    print(f"file_type_counts: {audit['file_type_counts']}")
    print(f"has_python_callable: {audit['has_python_callable']}")
    print(f"has_matlab_main_script: {audit['has_matlab_main_script']}")
    print(f"has_typical_load_csv: {audit['has_typical_load_csv']}")
    print(f"has_stn_parameter_file: {audit['has_stn_parameter_file']}")
    print(f"Saved data_indus audit -> {json_path}")
    print(f"Saved data_indus audit text -> {txt_path}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.inspect_data_indus:
        _run_inspect(args.data_indus_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
