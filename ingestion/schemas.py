"""Validation and normalization of the ingested records (T07).

Rules: docs/WEEK2_CONTRACTS.md section 6 (field rules) and section 3 (labels).

- :func:`parse_json_object`: payload (bytes / str / mapping) -> dict, or :class:`InvalidJsonError`.
- :func:`validate`: dict -> normalized data, or ``pydantic.ValidationError``.
- :func:`describe_errors`: ``ValidationError`` -> (reason_code, error text) for the dead-letter queue.

Normalization never changes a meaning: strings are stripped, codes get their canonical case, times
become UTC with millisecond precision, amounts are rounded half-up to 2 decimals. An empty string
counts as missing. A missing optional field stays None, it never gets a default.

Fields the contract does not list are ignored (with one warning per field), so a field added to the
simulator does not send every record to the dead-letter queue.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from ingestion.contracts import (
    FIELDS_BY_STREAM,
    REASON_CODES,
    STREAM_CONTEXT,
    STREAM_LABELS,
    STREAM_TRANSACTIONS,
    ReasonCode,
)

logger = logging.getLogger(__name__)

CURRENCY_PATTERN = re.compile(r"[A-Z]{3}")
COUNTRY_PATTERN = re.compile(r"[A-Z]{2}")

CARD_TYPES = frozenset({"debit", "credit"})
CHANNELS = frozenset({"W", "H", "C", "S", "R"})
EVENT_TYPES = frozenset({"session", "vpn_proxy", "new_device", "login_anomaly"})
VPN_PROXY_SOURCES = frozenset({"synthetic", "ieee"})
LABELS = frozenset({"fraud", "legit", "uncertain"})
LABEL_SOURCES = frozenset({"fraud_report", "alert_reply", "alert_timeout"})

_CENT = Decimal("0.01")
AMOUNT_LIMIT = Decimal(10) ** 10  # NUMERIC(12, 2)
INGEST_SEQ_LIMIT = 2**63  # BIGINT

# Lone UTF-16 surrogates: valid in a Python str (JSON "\ud800" decodes to one), not encodable as UTF-8.
_SURROGATES = re.compile("[\ud800-\udfff]")


class InvalidJsonError(ValueError):
    """The payload is not a JSON object."""


def _bad_type(message: str) -> PydanticCustomError:
    return PydanticCustomError("bad_type", message)


def _bad_value(message: str) -> PydanticCustomError:
    return PydanticCustomError("bad_value", message)


# -- field converters (the error type is the dead-letter reason code) -------------------------------


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise _bad_type("must be a string")
    if "\x00" in value:
        raise _bad_value("must not contain NUL characters")
    if _SURROGATES.search(value):
        raise _bad_value("must be valid Unicode (lone surrogate found)")
    return value


def _choice(value: Any, choices: frozenset[str], *, upper: bool = False) -> str:
    text = _text(value)
    normalized = text.upper() if upper else text.lower()
    if not text.isascii() or normalized not in choices:
        raise _bad_value(f"must be one of {', '.join(sorted(choices))}")
    return normalized


def _code(value: Any, pattern: re.Pattern[str], what: str) -> str:
    text = _text(value)
    # isascii: "ß".upper() is "SS"
    if not text.isascii() or not pattern.fullmatch(text.upper()):
        raise _bad_value(f"must be {what}")
    return text.upper()


def _utc_datetime(value: Any) -> datetime:
    if isinstance(value, str):
        text = _text(value)
        try:
            parsed = datetime.fromisoformat(text if text.isascii() else "")
        except ValueError:
            raise _bad_type("must be an ISO 8601 timestamp") from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise _bad_type("must be an ISO 8601 timestamp")
    if parsed.utcoffset() is None:
        raise _bad_value("must have a time zone")
    try:
        utc = parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise _bad_value("is out of range") from None
    return utc.replace(microsecond=utc.microsecond // 1000 * 1000)


def _ingest_seq(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad_type("must be an integer")
    if not 0 < value < INGEST_SEQ_LIMIT:
        raise _bad_value("must be a positive 64-bit integer")
    return value


def _amount(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise _bad_type("must be a number")
    if isinstance(value, str):
        value = _text(value)
        # Decimal() also accepts "1_000" and non-ASCII digits
        if not value.isascii() or "_" in value:
            raise _bad_type("must be a number")
    try:
        number = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise _bad_type("must be a number") from None
    if not number.is_finite():
        raise _bad_value("must be a finite number")
    if not 0 < number < AMOUNT_LIMIT:
        raise _bad_value("must be > 0 and fit NUMERIC(12, 2)")
    rounded = number.quantize(_CENT, rounding=ROUND_HALF_UP)
    if not 0 < rounded < AMOUNT_LIMIT:  # 0.004 becomes 0.00
        raise _bad_value("must be > 0 and fit NUMERIC(12, 2) after rounding to 2 decimals")
    return float(rounded)


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise _bad_type("must be a boolean")


# -- models --------------------------------------------------------------------------------------------


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore")

    STREAM: ClassVar[str]
    _warned: ClassVar[set[tuple[str, str]]] = set()

    stream: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _clean(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Strip strings; drop nulls and empty strings (= missing) and unknown fields."""
        cleaned: dict[str, Any] = {}
        for key, value in data.items():
            if key not in cls.model_fields:
                cls._warn_unknown(key)
                continue
            if isinstance(value, str):
                value = value.strip()
            if value is not None and value != "":
                cleaned[key] = value
        return cleaned

    @classmethod
    def _warn_unknown(cls, key: str) -> None:
        # Bounded, so made-up keys cannot grow the set (or the log) forever.
        if (cls.STREAM, key) not in cls._warned and len(cls._warned) < 100:
            cls._warned.add((cls.STREAM, key))
            logger.warning("%s: ignoring field %a, it is not in docs/WEEK2_CONTRACTS.md", cls.STREAM, key[:80])

    @field_validator("stream", mode="before")
    @classmethod
    def _check_stream(cls, value: Any) -> str:
        if value != cls.STREAM:
            raise _bad_value(f"must be {cls.STREAM}, the stream the record arrived on")
        return cls.STREAM


class _EventRecord(_Record):
    """Fields shared by both live streams."""

    event_id: str
    event_time: datetime
    ingest_time: datetime
    ingest_seq: int
    user_id: str
    card_id: str

    _ids = field_validator("event_id", "user_id", "card_id", mode="before")(_text)
    _times = field_validator("event_time", "ingest_time", mode="before")(_utc_datetime)
    _seq = field_validator("ingest_seq", mode="before")(_ingest_seq)

    @model_validator(mode="after")
    def _check_arrival(self) -> _EventRecord:
        if self.event_time > self.ingest_time:
            raise PydanticCustomError("event_after_ingest", "event_time is after ingest_time")
        return self


class TransactionRecord(_EventRecord):
    STREAM: ClassVar[str] = STREAM_TRANSACTIONS

    card_type: str
    amount: float
    currency: str
    channel: str
    merchant_category: str
    merchant_id: str
    billing_country: str | None = None
    shipping_country: str | None = None
    ip_country: str | None = None
    device_hash: str | None = None
    email_domain: str | None = None

    _texts = field_validator("merchant_id", "device_hash", mode="before")(_text)
    _amounts = field_validator("amount", mode="before")(_amount)

    @field_validator("card_type", mode="before")
    @classmethod
    def _check_card_type(cls, value: Any) -> str:
        return _choice(value, CARD_TYPES)

    @field_validator("currency", mode="before")
    @classmethod
    def _check_currency(cls, value: Any) -> str:
        return _code(value, CURRENCY_PATTERN, "3 letters")

    @field_validator("channel", mode="before")
    @classmethod
    def _check_channel(cls, value: Any) -> str:
        return _choice(value, CHANNELS, upper=True)

    @field_validator("merchant_category", "email_domain", mode="before")
    @classmethod
    def _check_lower_text(cls, value: Any) -> str:
        return _text(value).lower()

    @field_validator("billing_country", "shipping_country", "ip_country", mode="before")
    @classmethod
    def _check_country(cls, value: Any) -> str:
        return _code(value, COUNTRY_PATTERN, "2 letters")


class ContextEventRecord(_EventRecord):
    STREAM: ClassVar[str] = STREAM_CONTEXT

    event_type: str
    vpn_proxy: bool
    vpn_proxy_source: str | None = None
    new_device: bool
    device_first_seen: datetime | None = None
    login_anomaly: bool

    _flags = field_validator("vpn_proxy", "new_device", "login_anomaly", mode="before")(_boolean)
    _first_seen = field_validator("device_first_seen", mode="before")(_utc_datetime)

    @field_validator("event_type", mode="before")
    @classmethod
    def _check_event_type(cls, value: Any) -> str:
        return _choice(value, EVENT_TYPES)

    @field_validator("vpn_proxy_source", mode="before")
    @classmethod
    def _check_vpn_proxy_source(cls, value: Any) -> str:
        return _choice(value, VPN_PROXY_SOURCES)

    @model_validator(mode="after")
    def _check_flag_details(self) -> ContextEventRecord:
        if self.vpn_proxy_source is not None and not self.vpn_proxy:
            raise _bad_value("vpn_proxy_source is set but vpn_proxy is false")
        if self.device_first_seen is not None and not self.new_device:
            raise _bad_value("device_first_seen is set but new_device is false")
        return self


class LabelRecord(_Record):
    """A delayed label. Whether event_id is a known transaction is checked by the pipeline."""

    STREAM: ClassVar[str] = STREAM_LABELS

    label_id: str
    event_id: str
    card_id: str
    label: str
    label_source: str
    label_time: datetime

    _ids = field_validator("label_id", "event_id", "card_id", mode="before")(_text)
    _times = field_validator("label_time", mode="before")(_utc_datetime)

    @field_validator("label", mode="before")
    @classmethod
    def _check_label(cls, value: Any) -> str:
        return _choice(value, LABELS)

    @field_validator("label_source", mode="before")
    @classmethod
    def _check_label_source(cls, value: Any) -> str:
        return _choice(value, LABEL_SOURCES)


MODELS: dict[str, type[_Record]] = {
    STREAM_TRANSACTIONS: TransactionRecord,
    STREAM_CONTEXT: ContextEventRecord,
    STREAM_LABELS: LabelRecord,
}


# -- entry points --------------------------------------------------------------------------------------


def validate(stream: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalized record with exactly ``FIELDS_BY_STREAM[stream]``, in that order."""
    model = MODELS[stream].model_validate(record)
    return {name: getattr(model, name) for name in FIELDS_BY_STREAM[stream]}


def describe_errors(exc: ValidationError) -> tuple[ReasonCode, str]:
    """One reason code (the first of REASON_CODES that occurs) and a text naming every bad field."""
    found: set[str] = set()
    parts: list[str] = []
    for err in exc.errors(include_url=False, include_input=False):
        if err["type"] == "missing":
            reason, message = "missing_field", "is required"
        else:
            reason = err["type"] if err["type"] in REASON_CODES else "bad_type"
            message = err["msg"]
        found.add(reason)
        where = ".".join(str(part) for part in err["loc"])
        parts.append(f"{where}: {message}" if where else message)
    return next(code for code in REASON_CODES if code in found), "; ".join(parts)


def storable_text(payload: Any) -> str:
    """Any message or text in a form PostgreSQL can store: valid UTF-8, no NUL."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        text = bytes(payload).decode("utf-8", errors="replace")
    elif isinstance(payload, str):
        text = payload
    else:
        try:
            text = json.dumps(payload, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 - must never fail on message content
            text = f"<unserializable {type(payload).__name__} payload>"
    return _SURROGATES.sub("�", text).replace("\x00", "�")


def parse_json_object(payload: Any) -> dict[str, Any]:
    """Parse a payload (JSON bytes/str, or an already-parsed mapping) into a dict."""
    if isinstance(payload, Mapping):
        obj: Any = payload
    else:
        try:
            obj = json.loads(payload if isinstance(payload, str) else bytes(payload).decode("utf-8"))
        except RecursionError:
            raise InvalidJsonError("not valid JSON: nested too deeply") from None
        except (ValueError, TypeError) as exc:  # bad UTF-8, bad JSON, int digit limit, odd payload type
            raise InvalidJsonError(f"not valid JSON: {exc}") from None
    if not isinstance(obj, Mapping) or not all(isinstance(key, str) for key in obj):
        raise InvalidJsonError("not a JSON object")
    return dict(obj)
