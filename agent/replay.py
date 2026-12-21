"""Run the agent on stored simulator output, before the live pipeline exists.

Stands in for the router (T16) and the MCP server (T17): features are rebuilt
with the shared FeatureBuilder, every payment is scored with the current
model, and the medium-band ones become AgentRequests. The tools read the same
stored records through LocalTools.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agent.loop import Agent, AgentConfig
from agent.schemas import AgentDecision, AgentRequest
from agent.tools import LocalTools
from etl.loader import dedupe, load_table
from etl.pipeline import build_features
from simulator.profiles import load_yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "simulator.yaml"


def load_cases(source: str | Path, scorer: Any) -> tuple[list[AgentRequest], LocalTools]:
    txns = dedupe(load_table("transactions", source))
    ctx = dedupe(load_table("context_events", source))
    rows = build_features(txns, ctx)
    scores = scorer.score_many(rows) if rows else []
    payment = {t["event_id"]: t for t in txns}
    version = int(scorer.meta["version"])
    requests = [
        AgentRequest.build(payment[r["event_id"]], r, float(s), "medium", version)
        for r, s in zip(rows, scores)
        if scorer.risk_band(float(s)) == "medium"
    ]
    return requests, LocalTools(txns, ctx, scorer, feature_rows=rows)


def build_agent(tools: LocalTools, scorer: Any, llm: Any = None, config_path: str | Path = CONFIG) -> Agent:
    cfg = load_yaml(config_path)
    return Agent(
        llm=llm,
        tools=tools,
        config=AgentConfig.from_dict(cfg.get("agent")),
        costs=cfg.get("costs"),
        bands=scorer.meta.get("risk_bands"),
    )


def summarize(decisions: list[AgentDecision], requests: list[AgentRequest],
              truth: dict[str, bool] | None, costs: dict[str, float] | None) -> dict[str, Any]:
    """Counts, and against ground truth (if given) the cost of the decisions.

    Same cost model as the T12 baseline, on the simulated mix (not re-weighted
    to the real fraud rate): the benchmark (T28) does the full comparison.
    """
    out: dict[str, Any] = {
        "cases": len(decisions),
        "actions": dict(Counter(d.action for d in decisions)),
        "sources": dict(Counter(d.source for d in decisions)),
        "with_unknowns": sum(1 for d in decisions if d.unknowns),
    }
    if truth:
        c = {"alert_eur": 1.0, "wrong_cancel_eur": 25.0, "legit_miss_alert_prob": 0.10, **(costs or {})}
        amount = {r.event_id: float(r.payment.get("amount") or 0.0) for r in requests}
        fraud = [d for d in decisions if truth.get(d.event_id) is True]
        legit = [d for d in decisions if truth.get(d.event_id) is False]
        out["no_truth"] = len(decisions) - len(fraud) - len(legit)   # left out of the cost
        cost = sum(c["alert_eur"] if d.action == "ALERT_USER" else amount[d.event_id] for d in fraud)
        cost += sum(c["alert_eur"] + c["legit_miss_alert_prob"] * c["wrong_cancel_eur"]
                    for d in legit if d.action == "ALERT_USER")
        out.update({
            "fraud_cases": len(fraud),
            "fraud_alerted": sum(d.action == "ALERT_USER" for d in fraud),
            "legit_cases": len(legit),
            "legit_alerted": sum(d.action == "ALERT_USER" for d in legit),
            "expected_cost_eur": round(cost, 2),
            "cost_if_all_allowed_eur": round(sum(amount[d.event_id] for d in fraud), 2),
        })
    return out


def sample_cases(requests: list[AgentRequest], truth: dict[str, bool] | None, n: int,
                 seed: int = 7) -> list[AgentRequest]:
    """``n`` requests at random, keeping the share of fraud cases, in arrival order.

    The labels only choose which cases are evaluated; the agent never sees them.
    The same seed gives the same cases, so every model is run on the same sample.
    """
    if n >= len(requests):
        return list(requests)
    rng = random.Random(seed)
    groups: dict[object, list[AgentRequest]] = {}
    for r in requests:
        groups.setdefault(None if truth is None else truth.get(r.event_id), []).append(r)
    picked: list[AgentRequest] = []
    for key in sorted(groups, key=str):
        g = groups[key]
        picked += rng.sample(g, min(len(g), max(1, round(n * len(g) / len(requests)))))
    order = {r.event_id: i for i, r in enumerate(requests)}
    return sorted(rng.sample(picked, min(n, len(picked))), key=lambda r: order[r.event_id])


def load_truth(source: str | Path) -> dict[str, bool] | None:
    try:
        return {r["event_id"]: bool(r["is_fraud"]) for r in load_table("ground_truth", source)}
    except FileNotFoundError:
        return None


def write_decisions(decisions: list[AgentDecision], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d.to_dict()) + "\n")
    return p
