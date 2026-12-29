# The fallback rule (T23)

When the LLM does not decide a medium-risk payment, `agent.fallback.cost_rule` does. It compares two expected
costs and picks the cheaper action; a tie is allowed:

| Action | Expected cost |
|---|---|
| `ALLOW` | P(fraud) x amount |
| `ALERT_USER` | `alert_eur` + P(legit) x `legit_miss_alert_prob` x `wrong_cancel_eur` |

P(fraud) is the calibrated score / 100. The costs are `costs:` in `config/simulator.yaml`. With model v2 the rule
alerts from about EUR 89 at the top of the medium band and from about EUR 866 at the bottom.

An unknown amount (missing, not a number, not positive) is alerted: the possible loss has no limit then.

## Where it is used

- **Now:** by the agent, when no LLM is configured, it cannot be reached, or its answer is invalid. The action API
  stores these decisions as `fallback_policy`.
- **T24 (circuit breaker):** can call it directly instead of the agent. It needs only the request from the queue: no
  LLM, no MCP server, no database.

```python
action, reason = cost_rule(request, costs)     # request: AgentRequest, costs: the costs: section
```

## Why this rule

Compared on four new simulations (seeds 101-104, 15:00-21:00, 10,000 cardholders, 3% fraud), which the model has
never seen: 45,840 payments, 252 of them medium risk, 146 attacks. Costs are for all payments, weighted to the real
0.1% fraud rate.

| Policy for the medium band | Fraud alerted | Legitimate alerted | EUR per 1,000, slow answers | EUR per 1,000, fast answers |
|---|---|---|---|---|
| Allow all | 0 of 75 | 0 of 177 | 42.46 | 39.90 |
| Alert all | 75 of 75 | 177 of 177 | 22.64 | 20.13 |
| **Cost rule** | 25 of 75 | 147 of 177 | 21.54 | 18.49 |
| Cost rule + bursts | 68 of 75 | 147 of 177 | 21.02 | 18.49 |

*Slow*: an alert stops only its own payment. *Fast*: the first alert of an attack stops the rest of it.

"Cost rule + bursts" also alerts when the card had 2 or more payments in the last 10 minutes, to catch card testing.
It looks better in the fraud column, but it is **not used**:

- All 43 extra alerts were on cards that the router had already alerted in the same attack.
- The saving comes from 2 of those 43 payments, and is zero when the user answers fast.
- With 10 times more payments per card, as in the Black Friday test (T26), genuine customers have bursts too: 97
  instead of 86 false alerts in 30,159 legitimate payments (two seeds, 2,000 cardholders, 4 hours). That costs more than the bursts
  save, and overload is when the fallback is needed most.

## Limits

- The rule still alerts most legitimate medium-risk payments with a high amount (147 of 177). It sees only the score and
  the amount; telling these customers apart is what the LLM is for.
- The result varies a lot between runs. With seed 101 allowing everything was cheapest (9.72 against 19.76, slow answers);
  with seed 103 alerting everything was (17.89 against 19.94).
- The costs are the team's proposal. Other costs move the break-even amount.

## Comparing again

After a new model or new costs, on one or more simulator output directories (with `ground_truth.jsonl`):

```
python -m agent.compare_fallback --input RUN_DIR [RUN_DIR ...]
```

Use runs the model was not trained on: `out_week3_24h` is the training data of model v2.
