from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import heapq
import json
from pathlib import Path
from typing import Any

import numpy as np

from simulator.clock import SimulatedClock, ensure_utc, format_utc_iso_ms
from simulator.models import (
    AlertOutcome,
    Card,
    Cardholder,
    DecisionAction,
    DelayedRecord,
    PendingAlert,
    ScenarioName,
    TruthRecord,
)
from simulator.profiles import build_population, load_yaml
from simulator.transactions import generate as generate_normal_transactions

GeneratorFn = Callable[..., list[dict[str, Any]]]


@dataclass
class ScenarioHandler:
    """Optional hook interface implemented by fraud scenario modules.

    If ``wants_step_transactions`` is True, ``generate`` is called with one
    extra positional argument: the normal transactions produced in this step
    (same order as the context stream). A scenario can use it to keep the
    fraud share close to ``fraud_rate``. Default False keeps the 5-argument
    signature unchanged.
    """

    generate: GeneratorFn
    on_blocked: Callable[[str, datetime], None] | None = None
    wants_step_transactions: bool = False


@dataclass
class SimulationEngine:
    """Step-based UTC fraud simulation engine."""

    config: dict[str, Any]
    clock: SimulatedClock
    rng: np.random.Generator
    cardholders: dict[str, Cardholder] = field(default_factory=dict)
    cards: dict[str, Card] = field(default_factory=dict)

    normal_generator: GeneratorFn = generate_normal_transactions
    scenarios: dict[str, ScenarioHandler] = field(default_factory=dict)
    context_generator: GeneratorFn | None = None

    output_dir: Path = field(default_factory=lambda: Path("out"))
    alert_timeout_seconds: float = 300.0

    _child_rngs: dict[str, np.random.Generator] = field(
        default_factory=dict, init=False
    )
    _delayed_heap: list[tuple[float, int, DelayedRecord]] = field(
        default_factory=list, init=False
    )
    _delay_seq: int = field(default_factory=int, init=False)
    _ingest_seq: int = field(default_factory=int, init=False)

    _truth_by_event_id: dict[str, TruthRecord] = field(
        default_factory=dict, init=False
    )
    _pending_alerts: dict[str, PendingAlert] = field(
        default_factory=dict, init=False
    )

    _transactions_sink: list[dict[str, Any]] = field(
        default_factory=list, init=False
    )
    _context_sink: list[dict[str, Any]] = field(
        default_factory=list, init=False
    )
    _truth_sink: list[dict[str, Any]] = field(
        default_factory=list, init=False
    )
    _support_tickets: list[dict[str, Any]] = field(
        default_factory=list, init=False
    )

    def __post_init__(self) -> None:
        self._init_child_rngs()
        if not self.cardholders and not self.cards:
            self._init_population()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        scenarios: dict[str, ScenarioHandler] | None = None,
        context_generator: GeneratorFn | None = None,
        normal_generator: GeneratorFn = generate_normal_transactions,
        output_dir: str | Path = "out",
    ) -> SimulationEngine:
        engine_cfg = config.get("engine") or {}
        seed = int(engine_cfg.get("seed", 42))
        clock = SimulatedClock.from_config(
            start_time=engine_cfg.get("start_time", "2026-12-14T00:00:00Z"),
            step_seconds=float(engine_cfg.get("step_seconds", 1.0)),
            mode=engine_cfg.get("mode", "fast"),
            duration_hours=engine_cfg.get("duration_hours", 24.0),
        )
        root_rng = np.random.default_rng(seed)
        return cls(
            config=config,
            clock=clock,
            rng=root_rng,
            normal_generator=normal_generator,
            scenarios=scenarios or {},
            context_generator=context_generator,
            output_dir=Path(output_dir),
            alert_timeout_seconds=float(
                engine_cfg.get("alert_timeout_seconds", 300.0)
            ),
        )

    def _init_child_rngs(self) -> None:
        engine_cfg = self.config.get("engine") or {}
        seed = int(engine_cfg.get("seed", 42))
        names = ["population", "normal_txns", "context_stream"] + sorted(
            self.scenarios.keys()
        )
        seq = np.random.SeedSequence(seed)
        children = seq.spawn(len(names))
        self._child_rngs = {
            name: np.random.default_rng(child)
            for name, child in zip(names, children)
        }

    def _init_population(self) -> None:
        engine_cfg = self.config.get("engine") or {}
        cal_cfg = engine_cfg.get("calibration") or {}
        cis_cal = load_yaml(cal_cfg["cis"]) if cal_cfg.get("cis") else {}
        ecom_cal = (
            load_yaml(cal_cfg["ecommerce"])
            if cal_cfg.get("ecommerce")
            else {}
        )
        n_cardholders = int(engine_cfg.get("n_cardholders", 1000))
        pop_rng = self._child_rngs.get("population", self.rng)
        self.cardholders, self.cards = build_population(
            rng=pop_rng,
            n_cardholders=n_cardholders,
            cardholders_cfg=self.config.get("cardholders") or {},
            cis_calibration=cis_cal,
            ecommerce_calibration=ecom_cal,
        )

    def _serialize_record(self, record: dict[str, Any]) -> dict[str, Any]:
        serialized = dict(record)
        for ts_field in ("event_time", "timestamp"):
            if ts_field in serialized and isinstance(
                serialized[ts_field], datetime
            ):
                serialized[ts_field] = format_utc_iso_ms(serialized[ts_field])
        return serialized

    def _ingest_generated_records(
        self, records: list[dict[str, Any]], now: datetime
    ) -> list[dict[str, Any]]:
        """Extract `_truth`, apply `_delay_seconds` if present, and return immediate records."""
        utc_now = ensure_utc(now)
        immediate: list[dict[str, Any]] = []

        for raw_rec in records:
            rec = dict(raw_rec)
            truth_payload = rec.pop("_truth", None)
            delay_sec = float(rec.pop("_delay_seconds", 0.0) or 0.0)
            # Any other "_" field is internal to a step (interface section 6)
            # and must never reach an output stream.
            for key in [k for k in rec if k.startswith("_")]:
                del rec[key]

            event_id = str(rec.get("event_id", ""))
            card_id = str(rec.get("card_id", ""))

            if truth_payload is not None:
                truth = TruthRecord(
                    event_id=str(truth_payload.get("event_id", event_id)),
                    card_id=str(truth_payload.get("card_id", card_id)),
                    is_fraud=bool(truth_payload.get("is_fraud", False)),
                    scenario=truth_payload.get("scenario"),
                    attack_id=truth_payload.get("attack_id"),
                )
                self._truth_by_event_id[truth.event_id] = truth
                self._truth_sink.append(truth.to_dict())

            if delay_sec > 0.0:
                emit_at = utc_now + timedelta(seconds=delay_sec)
                self._delay_seq += 1
                heapq.heappush(
                    self._delayed_heap,
                    (
                        emit_at.timestamp(),
                        self._delay_seq,
                        DelayedRecord(emit_at=emit_at, record=rec),
                    ),
                )
            else:
                immediate.append(rec)

        return immediate

    def _flush_due_delayed_records(
        self, now: datetime
    ) -> list[dict[str, Any]]:
        utc_now = ensure_utc(now)
        now_ts = utc_now.timestamp()
        due: list[dict[str, Any]] = []

        while self._delayed_heap and self._delayed_heap[0][0] <= now_ts:
            _, _, delayed = heapq.heappop(self._delayed_heap)
            due.append(delayed.record)

        return due

    @staticmethod
    def _arrival_order(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Within one step, context events arrive before transactions.

        A step's context describes the session that leads to the purchase
        (login, device, VPN), so it reaches the system just before the
        purchase. ``ingest_seq`` records this order.
        """
        ctx = [r for r in records if r.get("stream") == "user.context.events"]
        txn = [r for r in records if r.get("stream") != "user.context.events"]
        return ctx + txn

    def _emit_records(
        self, records: list[dict[str, Any]], now: datetime | None = None
    ) -> None:
        # ingest_time = simulated moment the record arrives (it is emitted);
        # ingest_seq = its position in the arrival order (total order, like a
        # stream offset). A late record keeps its original event_time and gets
        # a later ingest_time. The offline ETL and the online processor use
        # both to decide what was known at a given moment
        # (docs/WEEK2_CONTRACTS.md section 2).
        ingest_time = format_utc_iso_ms(ensure_utc(now)) if now else None
        for rec in records:
            stream = rec.get("stream", "transactions.raw")
            out_rec = self._serialize_record(rec)
            if ingest_time is not None:
                out_rec["ingest_time"] = ingest_time
                self._ingest_seq += 1
                out_rec["ingest_seq"] = self._ingest_seq
            if stream == "user.context.events":
                self._context_sink.append(out_rec)
            else:
                self._transactions_sink.append(out_rec)

    def _expire_alerts(self, now: datetime) -> None:
        utc_now = ensure_utc(now)
        for alert in self._pending_alerts.values():
            if alert.outcome is None and utc_now >= alert.expires_at:
                # The payment is cancelled, but a timeout proves nothing: the label stays uncertain.
                alert.outcome = "uncertain"
                alert.resolved_at = alert.expires_at
                alert.resolved_by = "alert_timeout"
                self._open_ticket_if_legit(alert, "alert_timeout")
                self._stop_attack(alert.event_id, alert.expires_at)

    def _open_ticket_if_legit(self, alert: PendingAlert, reason: str) -> None:
        """A cancelled legitimate payment becomes a support ticket."""
        if alert.is_fraud:
            return
        costs = self.config.get("costs") or {}
        self._support_tickets.append(
            {
                "event_id": alert.event_id,
                "card_id": alert.card_id,
                "user_id": alert.user_id,
                "reason": reason,
                "created_at": format_utc_iso_ms(alert.resolved_at),
                "penalty_eur": float(costs.get("wrong_cancel_eur", 25.0)),
            }
        )

    def _stop_attack(self, event_id: str, at: datetime) -> None:
        """Tell the scenario that a payment was cancelled; nothing happens if its attack is already over."""
        truth = self._truth_by_event_id.get(event_id)
        if truth and truth.is_fraud and truth.attack_id and truth.scenario:
            handler = self.scenarios.get(truth.scenario)
            if handler and handler.on_blocked is not None:
                handler.on_blocked(truth.attack_id, at)

    def step(self) -> dict[str, int]:
        """Execute one fixed time step in required generator order."""
        now = ensure_utc(self.clock.now)
        step_seconds = self.clock.step_seconds

        # 0. Expire timed-out alerts before new step activity
        self._expire_alerts(now)

        # 1. Normal traffic -> transactions
        normal_cfg = dict(self.config.get("transactions") or {})
        normal_cfg.setdefault("step_seconds", step_seconds)
        normal_raw = self.normal_generator(
            self._child_rngs["normal_txns"],
            now,
            self.cardholders,
            self.cards,
            normal_cfg,
        )
        step_transactions: list[dict[str, Any]] = [
            dict(r) for r in normal_raw if r.get("stream") == "transactions.raw"
        ]
        ready_records = self._ingest_generated_records(normal_raw, now)

        # 2. Fraud scenarios -> transactions + scenario context events
        fraud_cfg = self.config.get("fraud_scenarios") or {}
        normal_step_transactions = list(step_transactions)
        for name, handler in self.scenarios.items():
            scen_cfg = dict(fraud_cfg.get(name) or {})
            scen_cfg.setdefault("fraud_rate", fraud_cfg.get("fraud_rate", 0.001))
            scen_cfg.setdefault("mix", fraud_cfg.get("mix") or {})
            scen_cfg.setdefault("step_seconds", step_seconds)

            scen_args = [
                self._child_rngs[name],
                now,
                self.cardholders,
                self.cards,
                scen_cfg,
            ]
            if handler.wants_step_transactions:
                scen_args.append(normal_step_transactions)
            scen_raw = handler.generate(*scen_args)
            for r in scen_raw:
                if r.get("stream") == "transactions.raw":
                    step_transactions.append(dict(r))
            ready_records.extend(self._ingest_generated_records(scen_raw, now))

        # 3. Context stream -> receives transactions from steps 1-2
        if self.context_generator is not None:
            ctx_cfg = dict(self.config.get("context_stream") or {})
            ctx_cfg.setdefault("step_seconds", step_seconds)
            ctx_raw = self.context_generator(
                self._child_rngs["context_stream"],
                now,
                self.cardholders,
                self.cards,
                ctx_cfg,
                step_transactions,
            )
            ready_records.extend(self._ingest_generated_records(ctx_raw, now))

        # Flush any previously delayed records whose simulated arrival time has arrived
        due_delayed = self._flush_due_delayed_records(now)
        emitted = self._arrival_order(due_delayed + ready_records)
        self._emit_records(emitted, now)

        # Advance clock to next step
        self.clock.tick()

        return {
            "emitted_this_step": len(emitted),
            "pending_delayed": len(self._delayed_heap),
            "total_transactions": len(self._transactions_sink),
            "total_context_events": len(self._context_sink),
        }

    def apply_decision(
        self,
        event_id: str,
        action: DecisionAction,
        responder: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Apply a downstream decision (`ALLOW`, `ALERT_USER`, `CANCEL`) between steps."""
        decision_time = ensure_utc(now or self.clock.now)
        truth = self._truth_by_event_id.get(event_id)
        card = self.cards.get(truth.card_id) if truth else None

        alert = self._pending_alerts.get(event_id)
        if (
            action in ("ALLOW", "CANCEL")
            and alert is not None
            and alert.outcome is None
            and decision_time >= alert.expires_at
        ):
            self._expire_alerts(decision_time)
            return {
                "event_id": event_id,
                "action": action,
                "status": "alert_timed_out",
                "outcome": "uncertain",
            }

        if action == "ALLOW":
            if alert is not None and alert.outcome is None:
                alert.outcome = "confirmed"
                alert.resolved_at = decision_time
                alert.response_action = "ALLOW"
                alert.resolved_by = responder or "user_reply"
            return {"event_id": event_id, "action": action, "status": "allowed"}

        if action == "ALERT_USER":
            expires_at = decision_time + timedelta(
                seconds=self.alert_timeout_seconds
            )
            alert = PendingAlert(
                event_id=event_id,
                card_id=truth.card_id if truth else "",
                user_id=card.user_id if card else "",
                is_fraud=truth.is_fraud if truth else False,
                scenario=truth.scenario if truth else None,
                attack_id=truth.attack_id if truth else None,
                created_at=decision_time,
                expires_at=expires_at,
                outcome=None,
            )
            self._pending_alerts[event_id] = alert
            return {
                "event_id": event_id,
                "action": action,
                "status": "alert_pending",
                "expires_at": format_utc_iso_ms(expires_at),
            }

        if action == "CANCEL":
            outcome: AlertOutcome = "cancelled"
            if alert is not None and alert.outcome is None:
                alert.outcome = "cancelled"
                alert.resolved_at = decision_time
                alert.response_action = "CANCEL"
                alert.resolved_by = responder or "user_reply"
                self._open_ticket_if_legit(alert, "legit_payment_cancelled")
            self._stop_attack(event_id, decision_time)

            return {
                "event_id": event_id,
                "action": action,
                "status": "cancelled",
                "outcome": outcome,
                "responder": responder,
            }

        raise ValueError(f"Unsupported decision action: {action}")

    def pending_alert_for_feedback(self, event_id: str) -> PendingAlert:
        """Return the active alert to the in-process user simulator, not to the agent."""
        alert = self._pending_alerts.get(event_id)
        if alert is None or alert.outcome is not None:
            raise ValueError(f"no active alert for simulated user response: {event_id}")
        return alert

    def resolved_alerts(self) -> list[PendingAlert]:
        return [alert for alert in self._pending_alerts.values() if alert.outcome is not None]

    def support_ticket_for_alert(self, event_id: str) -> dict[str, Any] | None:
        return next((ticket for ticket in self._support_tickets if ticket["event_id"] == event_id), None)

    def finalize_alerts(self) -> None:
        """Resolve alerts that would time out after the final transaction step."""
        unresolved = [alert.expires_at for alert in self._pending_alerts.values() if alert.outcome is None]
        if unresolved:
            self._expire_alerts(max(unresolved))

    def write_jsonl_sinks(self) -> dict[str, Path]:
        """Write buffered streams, ground truth, alert outcomes, and tickets to JSONL."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        txn_path = self.output_dir / "transactions.raw.jsonl"
        ctx_path = self.output_dir / "user.context.events.jsonl"
        truth_path = self.output_dir / "ground_truth.jsonl"
        alerts_path = self.output_dir / "alert_outcomes.jsonl"
        alert_labels_path = self.output_dir / "labels.alerts.jsonl"
        tickets_path = self.output_dir / "support_tickets.jsonl"

        with txn_path.open("w", encoding="utf-8") as f:
            for row in self._transactions_sink:
                f.write(json.dumps(row) + "\n")

        with ctx_path.open("w", encoding="utf-8") as f:
            for row in self._context_sink:
                f.write(json.dumps(row) + "\n")

        with truth_path.open("w", encoding="utf-8") as f:
            for row in self._truth_sink:
                f.write(json.dumps(row) + "\n")

        with alerts_path.open("w", encoding="utf-8") as f:
            for alert in sorted(self._pending_alerts.values(), key=lambda item: (item.created_at, item.event_id)):
                row = {
                    "event_id": alert.event_id,
                    "card_id": alert.card_id,
                    "user_id": alert.user_id,
                    "is_fraud": alert.is_fraud,
                    "scenario": alert.scenario,
                    "attack_id": alert.attack_id,
                    "alert_at": format_utc_iso_ms(alert.created_at),
                    "expires_at": format_utc_iso_ms(alert.expires_at),
                    "resolved_at": format_utc_iso_ms(alert.resolved_at) if alert.resolved_at else None,
                    "outcome": alert.outcome,
                    "response_action": alert.response_action,
                    "resolved_by": alert.resolved_by,
                }
                f.write(json.dumps(row) + "\n")

        with alert_labels_path.open("w", encoding="utf-8") as f:
            for alert in sorted(self._pending_alerts.values(), key=lambda item: (item.created_at, item.event_id)):
                if alert.outcome is None or alert.resolved_at is None:
                    continue
                label, source = {
                    "confirmed": ("legit", "alert_reply"),
                    "cancelled": ("fraud", "alert_reply"),
                    "uncertain": ("uncertain", "alert_timeout"),
                }[alert.outcome]
                f.write(
                    json.dumps(
                        {
                            "label_id": f"alert_{alert.event_id}",
                            "event_id": alert.event_id,
                            "card_id": alert.card_id,
                            "label": label,
                            "label_source": source,
                            "label_time": format_utc_iso_ms(alert.resolved_at),
                        }
                    )
                    + "\n"
                )

        with tickets_path.open("w", encoding="utf-8") as f:
            for row in self._support_tickets:
                f.write(json.dumps(row) + "\n")

        return {
            "transactions": txn_path,
            "context": ctx_path,
            "ground_truth": truth_path,
            "alert_outcomes": alerts_path,
            "alert_labels": alert_labels_path,
            "support_tickets": tickets_path,
        }

    def run(self) -> dict[str, Path]:
        """Run the simulation until the clock reaches `end_time` and write outputs."""
        while self.clock.has_next_step():
            self.step()
        self.drain_delayed()
        return self.write_jsonl_sinks()

    def drain_delayed(self) -> int:
        """Emit records still held back when the run ends, at their own arrival time.

        Without this, events delayed past the end of the run (e.g. the
        >24h-late context events) would never be written.
        """
        n = 0
        while self._delayed_heap:
            emit_ts = self._delayed_heap[0][0]
            batch = []
            while self._delayed_heap and self._delayed_heap[0][0] == emit_ts:
                _, _, delayed = heapq.heappop(self._delayed_heap)
                batch.append(delayed.record)
                arrival = delayed.emit_at
            self._emit_records(self._arrival_order(batch), arrival)
            n += len(batch)
        return n