"""Compare the fallback rule (T23) with alternatives on stored simulator output.

    python -m agent.compare_fallback --input RUN_DIR [RUN_DIR ...]

Every policy decides the same medium-band payments; the router's part (low is
allowed, high is alerted) is the same for all. The costs are those of the T12
baseline. A run has far more fraud than reality, so fraud is weighted down to
``model.target_fraud_rate``, and the result is EUR per 1,000 payments.

What an alert does to the rest of an attack depends on how fast the user
answers, so the cost is given for both extremes:

    slow   an alert stops only its own payment
    fast   the first alert of an attack, also one of the router, stops all its later payments

The ground truth is used only to add up the costs, never to decide.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.fallback import cost_rule
from agent.prompt import DEFAULT_COSTS
from agent.replay import CONFIG
from agent.schemas import AgentRequest
from etl.loader import dedupe, load_table
from etl.pipeline import build_features
from simulator.profiles import load_yaml

BURST_PAYMENTS = 2  # earlier payments of the card in 10 minutes

Policy = Callable[[AgentRequest, dict[str, float]], str]


def _burst_rule(req: AgentRequest, costs: dict[str, float]) -> str:
    if (req.features["txn_count_10m"] or 0) >= BURST_PAYMENTS:
        return "ALERT_USER"
    return cost_rule(req, costs)[0]


POLICIES: dict[str, Policy] = {
    "allow all": lambda req, costs: "ALLOW",
    "alert all": lambda req, costs: "ALERT_USER",
    "cost rule": lambda req, costs: cost_rule(req, costs)[0],
    "cost rule + bursts": _burst_rule,
}


@dataclass(frozen=True)
class Case:
    """One payment of a run, in arrival order."""

    band: str
    amount: float
    attack: str | None              # None: legitimate
    request: AgentRequest | None    # only for the medium band


def load_run(source: str | Path, scorer: Any) -> list[Case]:
    payments = {p["event_id"]: p for p in dedupe(load_table("transactions", source))}
    truth = {t["event_id"]: t for t in load_table("ground_truth", source)}
    rows = build_features(list(payments.values()), load_table("context_events", source))
    version = int(scorer.meta["version"])
    cases = []
    for row, score in zip(rows, scorer.score_many(rows)):
        event_id, score = row["event_id"], float(score)
        band, payment, known = scorer.risk_band(score), payments[event_id], truth[event_id]
        cases.append(Case(
            band=band,
            amount=float(payment["amount"]),
            attack=(known.get("attack_id") or event_id) if known["is_fraud"] else None,
            request=AgentRequest.build(payment, row, score, band, version) if band == "medium" else None,
        ))
    return cases


def evaluate(cases: Iterable[Case], policy: Policy, costs: dict[str, float], target_rate: float) -> dict[str, float]:
    """Counts in the medium band, and the cost of all payments per 1,000 at ``target_rate``."""
    c = {**DEFAULT_COSTS, **costs}
    legit_alert = c["alert_eur"] + c["legit_miss_alert_prob"] * c["wrong_cancel_eur"]
    n = {"fraud": 0, "legit": 0}
    out = {"fraud_alerted": 0, "fraud_medium": 0, "legit_alerted": 0, "legit_medium": 0}
    legit_cost = slow = fast = 0.0
    stopped: set[str] = set()
    for case in cases:
        kind = "legit" if case.attack is None else "fraud"
        n[kind] += 1
        action = policy(case.request, c) if case.request else "ALERT_USER" if case.band == "high" else "ALLOW"
        alerted = action == "ALERT_USER"
        if case.request:
            out[f"{kind}_medium"] += 1
            out[f"{kind}_alerted"] += alerted
        if case.attack is None:
            legit_cost += legit_alert * alerted
            continue
        cost = c["alert_eur"] if alerted else case.amount
        slow += cost
        if case.attack not in stopped:
            fast += cost
        if alerted:
            stopped.add(case.attack)
    if not n["fraud"] or not n["legit"]:
        raise ValueError("the runs need both fraudulent and legitimate payments")

    def per_1000(fraud_cost: float) -> float:
        return 1000 * (target_rate * fraud_cost / n["fraud"] + (1 - target_rate) * legit_cost / n["legit"])

    return {**out, "slow": per_1000(slow), "fast": per_1000(fast)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m agent.compare_fallback", description=__doc__.splitlines()[0])
    p.add_argument("--input", nargs="+", required=True, help="directories with the simulator output")
    args = p.parse_args(argv)
    from ml.score import Scorer

    cfg, scorer = load_yaml(CONFIG), Scorer.load()
    # Attack ids are only unique inside a run.
    cases = []
    for number, source in enumerate(args.input):
        cases += [Case(c.band, c.amount, c.attack and f"{number}/{c.attack}", c.request)
                  for c in load_run(source, scorer)]
    print(f"{len(cases)} payments, {sum(c.request is not None for c in cases)} medium, "
          f"{len({c.attack for c in cases} - {None})} attacks, model v{scorer.meta['version']}")
    print(f"{'':20}{'medium band alerted':>24}{'EUR per 1,000 payments':>28}")
    print(f"{'policy':20}{'fraud':>12}{'legit':>12}{'slow answers':>15}{'fast answers':>13}")
    for name, policy in POLICIES.items():
        r = evaluate(cases, policy, cfg.get("costs") or {}, float(cfg["model"]["target_fraud_rate"]))
        fraud, legit = f"{r['fraud_alerted']}/{r['fraud_medium']}", f"{r['legit_alerted']}/{r['legit_medium']}"
        print(f"{name:20}{fraud:>12}{legit:>12}{r['slow']:>15.2f}{r['fast']:>13.2f}")


if __name__ == "__main__":
    main()
