"""Command line for the agent on stored simulator output.

    python -m agent models                                       # model ids the endpoint offers
    python -m agent ping                                         # one tiny request: key, URL, JSON ok?
    python -m agent cases  --input out_week3_24h                 # medium-band payments
    python -m agent prompt --input out_week3_24h --event-id ID   # exact text the LLM gets
    python -m agent replay --input out_week3_24h --limit 10      # decide, compare with ground truth
    python -m agent replay --input out_week3_24h --workers 4     # 4 cases at a time
    python -m agent replay --input out_week3_24h --sample 25     # 25 cases, same fraud share, seeded

The LLM endpoint comes from ``agent.llm`` in config/simulator.yaml and from
``SLAI_LLM_BASE_URL`` / ``SLAI_LLM_MODEL`` overrides; the key from the environment
variable named by ``agent.llm.api_key_env`` (LLMHUB_API_KEY), or .env.
Without one (or with ``replay --no-llm``) every decision comes from the
fallback cost rule (source="fallback").
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent.context import describe_case
from agent.llm import LLMError
from agent.openai_client import client_from_config
from agent.prompt import RESPONSE_SCHEMA, build_messages
from agent.replay import CONFIG, build_agent, load_cases, load_truth, sample_cases, summarize, write_decisions
from agent.tools import TOOL_SPECS
from simulator.profiles import load_yaml


def _llm(required: bool):
    cfg = (load_yaml(CONFIG).get("agent") or {}).get("llm") or {}
    llm = client_from_config(cfg)
    if llm is None and required:
        raise SystemExit("no LLM configured: set agent.llm.base_url and model in config/simulator.yaml "
                         "(or SLAI_LLM_BASE_URL / SLAI_LLM_MODEL)")
    if llm is not None and not llm.settings.api_key:
        var = cfg.get("api_key_env") or "SLAI_LLM_API_KEY"
        print(f"warning: {var} is not set, requests will be refused (set it in the environment or .env)")
    return llm


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m agent", description="T18 agent on stored simulator output")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list the model ids of the configured endpoint")
    sub.add_parser("ping", help="send one tiny request to the configured LLM")
    for name in ("cases", "prompt", "replay"):
        s = sub.add_parser(name)
        s.add_argument("--input", default="out", help="directory with the simulator output")
        if name == "prompt":
            s.add_argument("--event-id", help="payment to show (default: the first medium-band one)")
            s.add_argument("--tools", action="store_true", help="also print the tool definitions")
        if name == "replay":
            s.add_argument("--output", default="out/agent_decisions.jsonl")
            s.add_argument("--limit", type=int, help="only the first N cases")
            s.add_argument("--sample", type=int,
                           help="N cases picked at random (seeded), keeping the fraud/legit mix of all cases")
            s.add_argument("--seed", type=int, default=7, help="seed for --sample (same seed = same cases)")
            s.add_argument("--no-llm", action="store_true", help="fallback rule only, even if an LLM is set")
            s.add_argument("--workers", type=int, default=1,
                           help="cases sent to the LLM at the same time (e.g. 4); same results, less waiting")
    args = p.parse_args(argv)

    if args.cmd in ("models", "ping"):
        llm = _llm(required=True)
        try:
            if args.cmd == "models":
                for m in llm.list_models():
                    print(m)
                return
            print(f"model {llm.settings.model} at {llm.settings.base_url}")
            start = time.perf_counter()
            reply = llm.chat(
                [{"role": "system", "content": "Answer with JSON only."},
                 {"role": "user", "content": 'Return {"action": "ALLOW", "reason": "connection test"}.'}],
                None, RESPONSE_SCHEMA)
            print(f"reply in {time.perf_counter() - start:.1f} s: {reply.content}")
        except LLMError as exc:
            raise SystemExit(f"LLM error: {exc}") from None
        return

    from ml.score import Scorer   # only now: models/ping do not need the model or the data

    scorer = Scorer.load()
    requests, tools = load_cases(args.input, scorer)

    if args.cmd == "cases":
        print(f"{len(requests)} medium-band payments")
        for r in requests:
            print(f"{r.event_id}  {r.score_time}  score {r.score:6.3f}  EUR {r.payment.get('amount')}")
        return

    if args.cmd == "prompt":
        agent = build_agent(tools, scorer)
        if not requests:
            raise SystemExit("no medium-band payment in this input")
        req = next((r for r in requests if r.event_id == args.event_id), None) if args.event_id else requests[0]
        if req is None:
            raise SystemExit(f"{args.event_id} is not a medium-band payment of this input")
        cfg = agent.config
        history = tools.get_user_history(req.card_id, req.score_time, req.ingest_seq, cfg.history_hours)
        context = tools.get_location_context(req.card_id, req.score_time, req.ingest_seq, cfg.context_hours)
        case = describe_case(req, history[-cfg.max_items:], context[-cfg.max_items:],
                             agent.bands, cfg.history_hours, cfg.context_hours, len(history), len(context))
        for m in build_messages(case.text, agent.costs):
            print(f"===== {m['role']} =====\n{m['content']}\n")
        if args.tools:
            print("===== tools =====\n" + json.dumps(TOOL_SPECS, indent=2))
        return

    llm = None if args.no_llm else _llm(required=False)
    print(f"LLM: {llm.settings.model} at {llm.settings.base_url}" if llm else "LLM: none (fallback rule only)")
    agent = build_agent(tools, scorer, llm=llm)
    truth = load_truth(args.input)
    cases = requests[: args.limit] if args.limit else requests
    if args.sample:
        cases = sample_cases(cases, truth, args.sample, args.seed)
        print(f"sample of {len(cases)} cases (seed {args.seed})")
    def timed(r):
        start = time.perf_counter()
        return agent.decide(r), time.perf_counter() - start

    wall = time.perf_counter()
    results: list = [None] * len(cases)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(timed, r): i for i, r in enumerate(cases)}
        for n, fut in enumerate(as_completed(futures), 1):
            i = futures[fut]
            results[i] = fut.result()
            if llm:
                d, sec = results[i]
                print(f"[{n}/{len(cases)}] {d.event_id} {d.action:10s} {d.source:8s} {sec:5.1f} s", flush=True)
    decisions = [d for d, _ in results]          # same order as the cases, whatever finished first
    seconds = [sec for _, sec in results]
    path = write_decisions(decisions, args.output)
    summary = summarize(decisions, cases, truth, agent.costs)
    if seconds:
        summary["seconds_per_case"] = {
            "mean": round(statistics.mean(seconds), 2),
            "p95": round(sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1], 2),
            "max": round(max(seconds), 2),
            "total_wall": round(time.perf_counter() - wall, 1),
        }
    if llm:
        fallback_why = [d.reason.rsplit("(fallback: ", 1)[-1].rstrip(")") for d in decisions if d.source == "fallback"]
        summary["fallback_reasons"] = dict(sorted(
            {w: fallback_why.count(w) for w in set(fallback_why)}.items(), key=lambda kv: -kv[1])[:5])
    print(json.dumps(summary, indent=2))
    print(f"decisions written to {path}")


if __name__ == "__main__":
    main()
