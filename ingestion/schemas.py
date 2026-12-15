"""Validation and normalization of the two raw simulator streams (T07).

Entry points:

- :func:`parse_json_object`: payload (bytes / str / mapping) -> dict, or :class:`InvalidJsonError`.
- :func:`validate_message`: dict -> (normalized data, ``emitted_at``), or ``pydantic.ValidationError``.
- :func:`validate`: the same without the envelope time.
- :func:`json_safe_errors`: pydantic (or any) error list -> JSON-safe list for the dead-letter queue.

Rules (plan v2, "Normalization and validation rules"):

- Strict schema: unknown keys are errors. The envelope keys ``stream`` (optional, must equal the stream
  the message arrived on) and ``emitted_at`` (optional, ISO with timezone, within
  ``[event_time - 60 s, event_time + 7 days]``) are validated but never part of the output.
- Strings are stripped; an empty string or null counts as missing; a string containing NUL (``\\x00``)
  or a lone UTF-16 surrogate (JSON ``"\\ud800"``) is an error (PostgreSQL and Parquet cannot store it).
- Types are stricter than pydantic's lax mode: ``amount`` rejects bool; datetimes accept only ISO strings
  or ``datetime`` (no unix times), need a timezone, become UTC truncated to milliseconds; booleans accept
  only bool, int 0/1 and "true"/"false" (any case).
- Codes, enums, booleans-as-strings, datetime strings and amount strings must be ASCII before any case
  mapping or number parsing (``"ß".upper() == "SS"``, ``Decimal("١٢") == 12``); amount strings must
  not contain ``_`` (``Decimal("1_000") == 1000``).
- ``amount`` is rounded half-up to 2 decimals first, then range-checked ``0 < amount <= 1_000_000``.

Everything placed in a dead-letter :class:`~ingestion.contracts.Rejection` by these helpers
(``errors``, ``raw_payload``, ``event_id``) is UTF-8 encodable: lone surrogates become U+FFFD.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator, model_validator

from ingestion.contracts import FIELDS_BY_STREAM, STREAM_CONTEXT, STREAM_TRANSACTIONS, STREAMS

__all__ = [
    "InvalidJsonError",
    "ValidationError",
    "TransactionRecord",
    "ContextEventRecord",
    "MODELS",
    "parse_json_object",
    "payload_text",
    "best_effort_emitted_at",
    "best_effort_event_id",
    "validate",
    "validate_message",
    "json_safe_errors",
    "utf8_safe",
]

EVENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
CURRENCY_PATTERN = re.compile(r"^[A-Z]{3}$")
COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")
MAX_ID_LENGTH = 64

CARD_TYPES = frozenset({"debit", "credit"})
CHANNELS = frozenset({"W", "H", "C", "S", "R"})
EVENT_TYPES = frozenset({"new_device", "login_anomaly", "vpn_proxy", "session"})
VPN_PROXY_SOURCES = frozenset({"ieee", "synthetic"})

AMOUNT_MAX = Decimal(1_000_000)
_CENT = Decimal("0.01")

ENVELOPE_FIELDS: tuple[str, ...] = ("stream", "emitted_at")

# emitted_at must lie within [event_time - EMITTED_AT_MAX_LEAD, event_time + EMITTED_AT_MAX_DELAY]:
# it becomes ingest_time (the deduplicator's clock) when there is no arrival time, so a bogus value
# (e.g. year 9999) must not get through. 7 days covers the simulator's very late events (<= 48 h).
EMITTED_AT_MAX_LEAD = timedelta(seconds=60)
EMITTED_AT_MAX_DELAY = timedelta(days=7)

# Deeper values in error details are replaced by a placeholder (no recursion blow-up on hostile input).
_MAX_ERROR_DEPTH = 32
# Integers in error details at or beyond this magnitude become strings (JSON readers lose precision,
# and str() of a huge int raises ValueError beyond sys.get_int_max_str_digits()).
_MAX_JSON_INT = 2**63
# Integer event_ids at or beyond this magnitude are not reported in the dead-letter queue.
_MAX_EVENT_ID_INT = 10**64

# Lone UTF-16 surrogates: valid in a Python str (JSON "\ud800" decodes to one), not encodable as UTF-8.
_SURROGATES = re.compile("[\ud800-\udfff]")


class InvalidJsonError(ValueError):
    """The payload is not a JSON object."""


def utf8_safe(text: str) -> str:
    """``text`` with lone surrogates replaced by U+FFFD, so that it always encodes as UTF-8."""
    if text.isascii():
        return text
    return _SURROGATES.sub("�", text)


# --------------------------------------------------------------------------------------------------
# Field-level converters (used by the "before" validators; they raise ValueError on bad input)
# --------------------------------------------------------------------------------------------------


def _text(value: Any) -> str:
    """A string without NUL characters or lone surrogates (already stripped by the model pre-pass)."""
    if not isinstance(value, str):
        raise ValueError("Input should be a valid string")
    if "\x00" in value:
        raise ValueError("string must not contain NUL characters (\\x00)")
    if not value.isascii():
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                "string must be valid Unicode: lone UTF-16 surrogates (e.g. \\ud800) cannot be stored"
            ) from None
    return value


def _ascii_text(value: Any, message: str) -> str:
    """Like :func:`_text`, and ASCII only (checked before any case mapping or number parsing)."""
    text = _text(value)
    if not text.isascii():
        raise ValueError(message)
    return text


def _short_id(value: Any) -> str:
    text = _text(value)
    if len(text) > MAX_ID_LENGTH:
        raise ValueError(f"must be at most {MAX_ID_LENGTH} characters")
    return text


def _choice(value: Any, choices: frozenset[str], *, upper: bool = False) -> str:
    message = f"must be one of {sorted(choices)}"
    text = _ascii_text(value, message)
    text = text.upper() if upper else text.lower()
    if text not in choices:
        raise ValueError(message)
    return text


def _pattern(value: Any, pattern: re.Pattern[str], what: str) -> str:
    text = _ascii_text(value, f"must be {what}").upper()
    if not pattern.fullmatch(text):
        raise ValueError(f"must be {what}")
    return text


def _utc_datetime(value: Any) -> datetime:
    """ISO 8601 string or datetime, with timezone -> UTC datetime truncated to milliseconds."""
    if isinstance(value, str):
        text = _ascii_text(value, "must be an ISO 8601 datetime string with timezone (ASCII only)")
        if text.endswith("z"):
            text = text[:-1] + "Z"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError("must be an ISO 8601 datetime string with timezone") from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        # int/float unix times, bools, dates and everything else.
        raise ValueError("must be an ISO 8601 datetime string with timezone (unix times are not accepted)")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timezone required (naive datetime)")
    try:
        utc = parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        raise ValueError("datetime out of range") from None
    return utc.replace(microsecond=utc.microsecond // 1000 * 1000)


def _amount(value: Any) -> float:
    """int/float/numeric string -> finite, rounded half-up to 2 decimals, then 0 < amount <= 1e6."""
    if isinstance(value, bool):
        raise ValueError("must be a number, not a boolean")
    try:
        if isinstance(value, int):
            number = Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("must be a finite number")
            number = Decimal(repr(value))
        elif isinstance(value, Decimal):
            number = value
        elif isinstance(value, str):
            text = _text(value)
            # Decimal() also accepts "1_000" and non-ASCII digits ("١٢"): only plain ASCII numbers here.
            if not text.isascii() or "_" in text:
                raise ValueError("must be a number or a numeric string (ASCII digits, no underscores)")
            number = Decimal(text)
        else:
            raise ValueError("must be a number or a numeric string")
    except (InvalidOperation, ArithmeticError):
        raise ValueError("must be a number or a numeric string") from None
    if not number.is_finite():
        raise ValueError("must be a finite number")
    if number.adjusted() > 7:  # >= 1e8: out of range whatever the rounding
        raise ValueError("must be > 0 and <= 1000000 after rounding to 2 decimals")
    try:
        rounded = number.quantize(_CENT, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ArithmeticError):
        raise ValueError("must be a number or a numeric string") from None
    if not (rounded > 0 and rounded <= AMOUNT_MAX):
        raise ValueError("must be > 0 and <= 1000000 after rounding to 2 decimals")
    return float(rounded)


def _emitted_at_in_window(emitted_at: datetime, event_time: datetime) -> bool:
    # A difference, not event_time +/- a timedelta: that would overflow near datetime.min/max.
    return -EMITTED_AT_MAX_LEAD <= emitted_at - event_time <= EMITTED_AT_MAX_DELAY


def _boolean(value: Any) -> bool:
    """bool, int 0/1, or "true"/"false" (case-insensitive)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    message = 'must be a boolean: true/false, 0/1 or "true"/"false"'
    if isinstance(value, str):
        text = _ascii_text(value, message).lower()
        if text == "true":
            return True
        if text == "false":
            return False
    raise ValueError(message)


# --------------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------------


class _EventRecord(BaseModel):
    """Fields shared by both streams, plus the envelope keys."""

    model_config = ConfigDict(extra="forbid")

    STREAM: ClassVar[str] = ""

    stream: str | None = None

    event_id: str
    event_time: datetime
    # Declared after event_time: fields are validated in order, and the emitted_at window needs it.
    emitted_at: datetime | None = None
    user_id: str
    card_id: str

    @model_validator(mode="before")
    @classmethod
    def _strip_and_drop_missing(cls, data: Any) -> Any:
        """Strip strings of known fields; empty strings and nulls become missing.

        Unknown keys are left untouched so ``extra="forbid"`` still reports them.
        """
        if not isinstance(data, Mapping):
            return data
        known = cls.model_fields
        cleaned: dict[Any, Any] = {}
        for key, value in data.items():
            if key in known:
                if isinstance(value, str):
                    value = value.strip()
                    if not value:
                        continue
                elif value is None:
                    continue
            cleaned[key] = value
        return cleaned

    @field_validator("stream", mode="before")
    @classmethod
    def _check_stream(cls, value: Any) -> str:
        text = _text(value)
        if text != cls.STREAM:
            raise ValueError(f"must equal the stream the message arrived on ({cls.STREAM!r})")
        return text

    @field_validator("emitted_at", "event_time", mode="before")
    @classmethod
    def _check_datetime(cls, value: Any) -> datetime:
        return _utc_datetime(value)

    @field_validator("emitted_at", mode="after")
    @classmethod
    def _check_emitted_at_window(cls, value: datetime, info: ValidationInfo) -> datetime:
        """``event_time - 60 s <= emitted_at <= event_time + 7 days`` (skipped if event_time is invalid)."""
        event_time = info.data.get("event_time")
        if isinstance(event_time, datetime) and not _emitted_at_in_window(value, event_time):
            raise ValueError(
                "emitted_at must be between event_time - 60 s and event_time + 7 days "
                f"(emitted_at {value.isoformat()}, event_time {event_time.isoformat()})"
            )
        return value

    @field_validator("event_id", mode="before")
    @classmethod
    def _check_event_id(cls, value: Any) -> str:
        text = _text(value)
        if not EVENT_ID_PATTERN.fullmatch(text):
            raise ValueError("must match ^[A-Za-z0-9_.:-]{1,64}$")
        return text

    @field_validator("user_id", "card_id", mode="before")
    @classmethod
    def _check_short_id(cls, value: Any) -> str:
        return _short_id(value)


class TransactionRecord(_EventRecord):
    """One ``transactions.raw`` record."""

    STREAM: ClassVar[str] = STREAM_TRANSACTIONS

    card_type: str
    amount: float
    currency: str
    channel: str
    merchant_category: str
    merchant_id: str
    billing_country: str
    shipping_country: str | None = None
    ip_country: str | None = None
    device_hash: str | None = None
    email_domain: str | None = None

    @field_validator("card_type", mode="before")
    @classmethod
    def _check_card_type(cls, value: Any) -> str:
        return _choice(value, CARD_TYPES)

    @field_validator("amount", mode="before")
    @classmethod
    def _check_amount(cls, value: Any) -> float:
        return _amount(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _check_currency(cls, value: Any) -> str:
        return _pattern(value, CURRENCY_PATTERN, "a 3-letter currency code")

    @field_validator("channel", mode="before")
    @classmethod
    def _check_channel(cls, value: Any) -> str:
        return _choice(value, CHANNELS, upper=True)

    @field_validator("merchant_category", "email_domain", mode="before")
    @classmethod
    def _check_lower_text(cls, value: Any) -> str:
        return _text(value).lower()

    @field_validator("merchant_id", mode="before")
    @classmethod
    def _check_merchant_id(cls, value: Any) -> str:
        return _short_id(value)

    @field_validator("billing_country", "shipping_country", "ip_country", mode="before")
    @classmethod
    def _check_country(cls, value: Any) -> str:
        return _pattern(value, COUNTRY_PATTERN, "a 2-letter ISO country code")

    @field_validator("device_hash", mode="before")
    @classmethod
    def _check_device_hash(cls, value: Any) -> str:
        return _text(value)


class ContextEventRecord(_EventRecord):
    """One ``user.context.events`` record."""

    STREAM: ClassVar[str] = STREAM_CONTEXT

    event_type: str
    vpn_proxy: bool
    vpn_proxy_source: str | None = None
    new_device: bool
    device_first_seen: datetime | None = None
    login_anomaly: bool

    @field_validator("event_type", mode="before")
    @classmethod
    def _check_event_type(cls, value: Any) -> str:
        return _choice(value, EVENT_TYPES)

    @field_validator("vpn_proxy", "new_device", "login_anomaly", mode="before")
    @classmethod
    def _check_boolean(cls, value: Any) -> bool:
        return _boolean(value)

    @field_validator("vpn_proxy_source", mode="before")
    @classmethod
    def _check_vpn_proxy_source(cls, value: Any) -> str:
        return _choice(value, VPN_PROXY_SOURCES)

    @field_validator("device_first_seen", mode="before")
    @classmethod
    def _check_device_first_seen(cls, value: Any) -> datetime:
        return _utc_datetime(value)

    @model_validator(mode="after")
    def _check_cross_fields(self) -> ContextEventRecord:
        if self.vpn_proxy_source is not None and not self.vpn_proxy:
            raise ValueError("vpn_proxy_source must be null when vpn_proxy is false")
        if self.device_first_seen is not None and not self.new_device:
            raise ValueError("device_first_seen must be null when new_device is false")
        return self


MODELS: dict[str, type[_EventRecord]] = {
    STREAM_TRANSACTIONS: TransactionRecord,
    STREAM_CONTEXT: ContextEventRecord,
}

_OUTPUT_FIELDS: dict[str, tuple[str, ...]] = {
    stream: tuple(name for name in fields if name != "ingest_time") for stream, fields in FIELDS_BY_STREAM.items()
}


# --------------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------------


def validate_message(stream: str, record: Mapping[str, Any]) -> tuple[dict[str, Any], datetime | None]:
    """Validate one parsed record that arrived on ``stream``.

    Returns ``(data, emitted_at)``: ``data`` has exactly ``FIELDS_BY_STREAM[stream]`` minus
    ``ingest_time``, in that order; ``emitted_at`` is the envelope time (UTC, ms) or None.
    Raises ``pydantic.ValidationError`` for invalid records and ``ValueError`` for an unknown stream.
    """
    model_cls = MODELS.get(stream)
    if model_cls is None:
        raise ValueError(f"unknown stream {stream!r}; expected one of {list(STREAMS)}")
    model = model_cls.model_validate(record)
    data = {name: getattr(model, name) for name in _OUTPUT_FIELDS[stream]}
    return data, model.emitted_at


def validate(stream: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalized record with exactly ``FIELDS_BY_STREAM[stream]`` minus ``ingest_time``."""
    return validate_message(stream, record)[0]


def payload_text(payload: Any) -> str:
    """The message as text for the dead-letter queue, always UTF-8 encodable.

    Bytes are decoded as UTF-8 with replacement; lone surrogates in text become U+FFFD.
    """
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload).decode("utf-8", errors="replace")
    if isinstance(payload, str):
        return utf8_safe(payload)
    try:
        text = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001 - must never fail on message content
        return f"<unserializable {type(payload).__name__} payload>"
    return utf8_safe(text)


def parse_json_object(payload: Any) -> dict[str, Any]:
    """Parse a payload (JSON bytes/str, or an already-parsed mapping) into a dict.

    Raises :class:`InvalidJsonError` unless the result is a JSON object with string keys.
    ``NaN``/``Infinity`` tokens are accepted here; validation rejects them where they matter.
    """
    if isinstance(payload, Mapping):
        obj: Any = payload
    else:
        if isinstance(payload, (bytes, bytearray, memoryview)):
            try:
                text = bytes(payload).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InvalidJsonError(f"payload is not valid UTF-8: {exc}") from None
        elif isinstance(payload, str):
            text = payload
        else:
            raise InvalidJsonError(f"payload must be JSON text or a mapping, got {type(payload).__name__}")
        try:
            obj = json.loads(text)
        except RecursionError:
            raise InvalidJsonError("payload is nested too deeply") from None
        except ValueError as exc:  # JSONDecodeError, and int-digit-limit errors
            raise InvalidJsonError(f"invalid JSON: {exc}") from None
    if not isinstance(obj, Mapping):
        raise InvalidJsonError(f"payload must be a JSON object, got {type(obj).__name__}")
    if not all(isinstance(key, str) for key in obj):
        raise InvalidJsonError("object keys must be strings")
    return dict(obj)


def best_effort_emitted_at(record: Any) -> datetime | None:
    """The record's ``emitted_at`` envelope time (UTC, ms) if present and valid, else None.

    Valid as in validation: parsable, and within the event_time window when the record's event_time
    parses (a bogus emitted_at such as year 9999 is not used as the rejection's received_at).
    """
    if not isinstance(record, Mapping):
        return None
    emitted_at = _best_effort_datetime(record.get("emitted_at"))
    if emitted_at is None:
        return None
    event_time = _best_effort_datetime(record.get("event_time"))
    if event_time is not None and not _emitted_at_in_window(emitted_at, event_time):
        return None
    return emitted_at


def _best_effort_datetime(value: Any) -> datetime | None:
    if isinstance(value, str):
        value = value.strip()
    if value is None or value == "":
        return None
    try:
        return _utc_datetime(value)
    except ValueError:
        return None


def best_effort_event_id(record: Any) -> str | None:
    """The record's event_id for the dead-letter queue, if it has a usable one (UTF-8 encodable)."""
    if not isinstance(record, Mapping):
        return None
    value = record.get("event_id")
    if isinstance(value, str):
        text = utf8_safe(value).strip()
    elif isinstance(value, int) and not isinstance(value, bool) and -_MAX_EVENT_ID_INT < value < _MAX_EVENT_ID_INT:
        text = str(int(value))  # bounded: str() of a huge int raises ValueError
    else:
        return None
    return text or None


def _int_text(value: int) -> str:
    """str() of an int, or a placeholder beyond ``sys.get_int_max_str_digits()``."""
    try:
        return str(int(value))
    except ValueError:
        digits = int(value.bit_length() * math.log10(2)) + 1
        return f"<int with about {digits} digits>"


def _json_safe(value: Any, depth: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if -_MAX_JSON_INT < value < _MAX_JSON_INT else _int_text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return utf8_safe(value.replace("\x00", ""))
    if depth >= _MAX_ERROR_DEPTH:
        return f"<{type(value).__name__}>"
    if isinstance(value, Mapping):
        return {_json_safe_key(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v, depth + 1) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace").replace("\x00", "")
    try:
        text = str(value)
    except Exception:  # noqa: BLE001 - must never fail on message content
        text = f"<{type(value).__name__}>"
    return utf8_safe(text.replace("\x00", ""))


def _json_safe_key(key: Any) -> str:
    text = key if isinstance(key, str) else str(_json_safe(key, _MAX_ERROR_DEPTH))
    return utf8_safe(text.replace("\x00", ""))


def json_safe_errors(errors: Any) -> list[dict[str, Any]]:
    """Error details that pass ``json.dumps(errors, allow_nan=False)`` and encode as UTF-8.

    Non-JSON values (exceptions in ``ctx``, odd ``input`` values) become strings, NaN/Inf become
    strings, integers with ``abs >= 2**63`` become strings (a placeholder beyond Python's int digit
    limit), NUL characters are removed, lone surrogates become U+FFFD, tuples become lists.
    Non-dict items become ``{"msg": ...}``.
    """
    if isinstance(errors, Mapping) or not isinstance(errors, (list, tuple)):
        errors = [errors]
    result: list[dict[str, Any]] = []
    for item in errors:
        if isinstance(item, Mapping):
            result.append({_json_safe_key(k): _json_safe(v, 1) for k, v in item.items()})
        else:
            result.append({"msg": _json_safe(item, 1) if isinstance(item, str) else str(_json_safe(item, 1))})
    return result
