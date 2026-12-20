"""Command line for the agent on stored simulator output.

    python -m agent cases  --input out_week3_24h                 # medium-band payments
    python -m agent prompt --input out_week3_24h --event-id ID   # exact text the LLM gets
    python -m agent replay --input out_week3_24h --output out/agent_decisions.jsonl

``replay`` has no LLM yet, so every decision comes from the fallback cost rule
(source="fallback"). Once the LLM client exists, the same command runs the agent.
``prompt`` prints the messages so they can be tried by hand in a chat window.
"""

from __future__ import annotations

import argparse
import json

from agent.context import describe_case
from agent.prompt import build_messages
from agent.replay import build_agent, load_cases, load_truth, summarize, write_decisions
from agent.tools import TOOL_SPECS
from ml.score import Scorer


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m agent", description="T18 agent on stored simulator output")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("cases", "prompt", "replay"):
        s = sub.add_parser(name)
        s.add_argument("--input", default="out", help="directory with the simulator output")
        if name == "prompt":
            s.add_argument("--event-id", help="payment to show (default: the first medium-band one)")
            s.add_argument("--tools", action="store_true", help="also print the tool definitions")
        if name == "replay":
            s.add_argument("--output", default="out/agent_decisions.jsonl")
            s.add_argument("--limit", type=int, help="only the first N cases")
    args = p.parse_args(argv)

    scorer = Scorer.load()
    requests, tools = load_cases(args.input, scorer)

    if args.cmd == "cases":
        print(f"{len(requests)} medium-band payments")
        for r in requests:
            print(f"{r.event_id}  {r.score_time}  score {r.score:6.3f}  EUR {r.payment.get('amount')}")
        return

    agent = build_agent(tools, scorer)
    if args.cmd == "prompt":
        if not requests:
            raise SystemExit("no medium-band payment in this input")
        req = next((r for r in requests if r.event_id == args.event_id), None) if args.event_id else requests[0]
        if req is None:
            raise SystemExit(f"{args.event_id} is not a medium-band payment of this input")
        cfg = agent.config
        history = tools.get_user_history(req.card_id, req.score_time, req.ingest_seq, cfg.history_hours)
        context = tools.get_location_context(req.card_id, req.score_time, req.ingest_seq, cfg.context_hours)
        case = describe_case(req, history[-cfg.max_items:], context[-cfg.max_items:],
                             agent.bands, cfg.history_hours, cfg.context_hours)
        for m in build_messages(case.text, agent.costs):
            print(f"===== {m['role']} =====\n{m['content']}\n")
        if args.tools:
            print("===== tools =====\n" + json.dumps(TOOL_SPECS, indent=2))
        return

    cases = requests[: args.limit] if args.limit else requests
    decisions = [agent.decide(r) for r in cases]
    path = write_decisions(decisions, args.output)
    print(json.dumps(summarize(decisions, cases, load_truth(args.input), agent.costs), indent=2))
    print(f"decisions written to {path}")


if __name__ == "__main__":
    main()
