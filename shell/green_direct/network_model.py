from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from shell.green_direct.alliance_config import (
    AllianceUnitConfig,
    default_calibrated_config_path,
    default_config_path,
    load_green_direct_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GREEN_DIRECT_ANALYSIS_DIR = PROJECT_ROOT / "Analysis" / "GreenDirect"
NETWORK_SMOKE_OUTPUT = GREEN_DIRECT_ANALYSIS_DIR / "network_smoke_test.csv"


@dataclass(frozen=True)
class NetworkLine:
    line_id: str
    from_node: int
    to_node: int
    capacity_mw: float
    reactance: float = 0.1
    loss_rate: float = 0.0


@dataclass(frozen=True)
class NetworkConfig:
    nodes: list[int]
    lines: list[NetworkLine]
    slack_node: int
    alliance_node_mapping: dict[str, dict]

    def lines_for_alliance(self, alliance_id: str) -> list[NetworkLine]:
        line_ids = set(self.alliance_node_mapping[alliance_id]["line_ids"])
        return [line for line in self.lines if line.line_id in line_ids]

    def line_by_id(self, line_id: str) -> NetworkLine:
        for line in self.lines:
            if line.line_id == line_id:
                return line
        raise KeyError(line_id)


def load_network_config_from_alliances(
    alliance_configs: list[AllianceUnitConfig],
    *,
    slack_node: int = 0,
    default_loss_rate: float = 0.01,
) -> NetworkConfig:
    nodes = {int(slack_node)}
    lines: list[NetworkLine] = []
    mapping: dict[str, dict] = {}

    for idx, cfg in enumerate(alliance_configs):
        pcc_node_id = 10000 + idx
        nodes.add(pcc_node_id)
        nodes.update(int(n) for n in cfg.re_node_ids)
        nodes.update(int(n) for n in cfg.load_node_ids)

        line_ids: list[str] = []
        for node in cfg.re_node_ids:
            line = NetworkLine(
                line_id=f"{cfg.alliance_id}_re_{int(node)}_to_pcc",
                from_node=int(node),
                to_node=pcc_node_id,
                capacity_mw=float(cfg.line_capacity_mw),
                reactance=0.1,
                loss_rate=default_loss_rate,
            )
            lines.append(line)
            line_ids.append(line.line_id)

        for node in cfg.load_node_ids:
            line = NetworkLine(
                line_id=f"{cfg.alliance_id}_pcc_to_load_{int(node)}",
                from_node=pcc_node_id,
                to_node=int(node),
                capacity_mw=float(cfg.line_capacity_mw),
                reactance=0.1,
                loss_rate=default_loss_rate,
            )
            lines.append(line)
            line_ids.append(line.line_id)

        line = NetworkLine(
            line_id=f"{cfg.alliance_id}_pcc_to_slack",
            from_node=pcc_node_id,
            to_node=int(slack_node),
            capacity_mw=float(cfg.line_capacity_mw),
            reactance=0.1,
            loss_rate=default_loss_rate,
        )
        lines.append(line)
        line_ids.append(line.line_id)

        mapping[cfg.alliance_id] = {
            "alliance_id": cfg.alliance_id,
            "re_node_ids": list(cfg.re_node_ids),
            "load_node_ids": list(cfg.load_node_ids),
            "pcc_node_id": pcc_node_id,
            "line_ids": line_ids,
        }

    return NetworkConfig(
        nodes=sorted(nodes),
        lines=lines,
        slack_node=int(slack_node),
        alliance_node_mapping=mapping,
    )


def _alliance_capacity(network_config: NetworkConfig, alliance_id: str) -> tuple[float, str, float]:
    lines = network_config.lines_for_alliance(alliance_id)
    if not lines:
        raise ValueError(f"No lines found for alliance_id={alliance_id}.")
    binding = min(lines, key=lambda line: line.capacity_mw)
    avg_loss = sum(line.loss_rate for line in lines) / len(lines)
    return float(binding.capacity_mw), binding.line_id, float(avg_loss)


def compute_network_limits(
    alliance_id: str,
    requested_direct_mw: float,
    requested_spot_mw: float,
    network_state: dict,
) -> dict:
    network_config: NetworkConfig = network_state["network_config"]
    capacity_mw, binding_line_id, loss_rate = _alliance_capacity(network_config, alliance_id)

    requested_direct = max(0.0, float(requested_direct_mw))
    requested_spot = max(0.0, float(requested_spot_mw))

    network_available_direct_mw = min(requested_direct, capacity_mw)
    remaining_capacity = max(capacity_mw - network_available_direct_mw, 0.0)
    network_available_spot_mw = min(requested_spot, remaining_capacity)

    delivered_green_mw = network_available_direct_mw + network_available_spot_mw
    line_loss_mw = delivered_green_mw * loss_rate
    projected_total = network_available_direct_mw + network_available_spot_mw
    requested_total = requested_direct + requested_spot
    projected_mw = max(requested_total - projected_total, 0.0)

    return {
        "network_available_direct_mw": float(network_available_direct_mw),
        "network_available_spot_mw": float(network_available_spot_mw),
        "delivered_green_mw": float(delivered_green_mw),
        "line_loss_mw": float(line_loss_mw),
        "network_congestion_penalty": float(projected_mw),
        "network_feasible": bool(projected_mw <= 1e-9),
        "binding_line_id": binding_line_id if projected_mw > 1e-9 else "",
    }


def _default_config_for_smoke() -> Path:
    calibrated = default_calibrated_config_path()
    return calibrated if calibrated.exists() else default_config_path()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test green direct network topology.")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--config", type=str, default=str(_default_config_for_smoke()))
    return parser


def _run_smoke_test(config_path: str | Path) -> None:
    _environment, alliances = load_green_direct_config(config_path)
    network = load_network_config_from_alliances(alliances)

    print("network_nodes:", network.nodes)
    print("network_lines:")
    for line in network.lines:
        print(
            f"  {line.line_id}: {line.from_node}->{line.to_node}, "
            f"capacity_mw={line.capacity_mw:.4f}, loss_rate={line.loss_rate:.4f}"
        )

    rows: list[dict] = []
    for cfg in alliances:
        result = compute_network_limits(
            cfg.alliance_id,
            requested_direct_mw=0.75 * cfg.line_capacity_mw,
            requested_spot_mw=0.50 * cfg.line_capacity_mw,
            network_state={"network_config": network},
        )
        row = {
            "alliance_id": cfg.alliance_id,
            "requested_direct_mw": 0.75 * cfg.line_capacity_mw,
            "requested_spot_mw": 0.50 * cfg.line_capacity_mw,
            **result,
        }
        rows.append(row)
        print(
            f"{cfg.alliance_id}: network_available_direct_mw={result['network_available_direct_mw']:.4f}, "
            f"network_available_spot_mw={result['network_available_spot_mw']:.4f}, "
            f"binding_line_id={result['binding_line_id']}"
        )

    GREEN_DIRECT_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(NETWORK_SMOKE_OUTPUT, index=False)
    print(f"Saved network smoke test -> {NETWORK_SMOKE_OUTPUT}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test(args.config)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
