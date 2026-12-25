"""The response envelope, the error taxonomy, and the tool wrapper.

Every tool returns `Envelope[T]` — including failures. That is a deliberate
departure from the MCP-idiomatic "raise and get `isError: true`": the contract
defines business error *codes* inside the envelope, and a client reading
`error.code` cannot do that if the SDK has flattened the failure into a text
block. Protocol-level faults (unknown tool, unparseable arguments) still raise
through the SDK, because those never reach a handler.

The wrapper exists because the envelope has to be *declared* in the tool's
return annotation for the SDK to advertise an `outputSchema`. Wrapping after
the fact would advertise the bare payload, and a structured client would then
validate our envelope against it and fail.
"""
from __future__ import annotations

import functools
import inspect
import logging
import time
import uuid
from typing import Any, Callable, Generic, TypeVar

from pydantic import BaseModel, Field

from kb_mcp.config import SCHEMA_VERSION

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# ------------------------------------------------------------------ error codes
INVALID_ARGUMENT = "INVALID_ARGUMENT"
DIMENSION_MISMATCH = "DIMENSION_MISMATCH"
NOT_FOUND = "NOT_FOUND"
TIMEOUT = "TIMEOUT"
UNAVAILABLE = "UNAVAILABLE"
INTERNAL = "INTERNAL"

#: Codes that mean "the same call may succeed later". The spec's `retryable`
#: is a promise about the *service*, not about the arguments: a 1024-dim
#: check will fail identically on every retry, so it is not retryable.
RETRYABLE = frozenset({TIMEOUT, UNAVAILABLE})


class ErrorBody(BaseModel):
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class Envelope(BaseModel, Generic[T]):
    """The uniform business response (spec §2.4).

    `data` and `error` are mutually exclusive by convention rather than by
    validator: a pydantic refinement here would surface as a 500 on an
    already-formed response, which is a worse failure than a mis-shaped
    envelope that the client can at least log.
    """

    schema_version: str = SCHEMA_VERSION
    request_id: str = ""
    ok: bool = True
    data: T | None = None
    error: ErrorBody | None = None


class KbError(Exception):
    """A failure that maps to a documented error code.

    Adapters raise this for conditions they can name (a timeout, an
    unreachable backend); services raise it for contract violations (bad
    dimension, unknown filter key). Anything else that escapes a handler
    becomes `INTERNAL`, so an unexpected bug still produces a valid envelope.
    """

    def __init__(self, code: str, message: str, *,
                 retryable: bool | None = None,
                 details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = (code in RETRYABLE) if retryable is None else retryable
        self.details = details or {}

    def to_body(self) -> ErrorBody:
        return ErrorBody(code=self.code, message=self.message,
                         retryable=self.retryable, details=self.details)


def invalid(message: str, **details: Any) -> KbError:
    return KbError(INVALID_ARGUMENT, message, details=details)


def dimension_mismatch(message: str, **details: Any) -> KbError:
    return KbError(DIMENSION_MISMATCH, message, details=details)


def not_found(message: str, **details: Any) -> KbError:
    return KbError(NOT_FOUND, message, details=details)


def timeout(message: str, **details: Any) -> KbError:
    return KbError(TIMEOUT, message, details=details)


def unavailable(message: str, **details: Any) -> KbError:
    return KbError(UNAVAILABLE, message, details=details)


def internal(message: str, **details: Any) -> KbError:
    return KbError(INTERNAL, message, details=details)


# -------------------------------------------------------------------- wrapper
def _failed(exc: BaseException) -> ErrorBody:
    """Map any escaping exception onto the documented taxonomy."""
    if isinstance(exc, KbError):
        return exc.to_body()
    # An unexpected exception's text can carry a DSN or a query; log it in
    # full, but only tell the caller that something unforeseen happened.
    logger.exception("unhandled error in tool")
    return ErrorBody(code=INTERNAL, message=f"{type(exc).__name__}: {exc}", retryable=False)


def envelope_tool(fn: Callable[..., BaseModel], data_type: type[BaseModel]) -> Callable[..., Any]:
    """Wrap a handler so it returns `Envelope[data_type]` and never raises.

    The wrapper's signature is the handler's with the return annotation
    replaced, so the SDK's schema generation sees `Envelope[data_type]` while
    the handler keeps returning the bare payload. `request_id` comes from the
    MCP request when available (it is the id the client correlates on) and is
    generated otherwise.
    """
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Envelope[Any]:
        started = time.perf_counter()
        request_id = _request_id(kwargs)
        try:
            payload = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - the envelope is the contract
            body = _failed(exc)
            logger.warning("tool failed request_id=%s code=%s retryable=%s latency_ms=%.1f",
                           request_id, body.code, body.retryable,
                           (time.perf_counter() - started) * 1000)
            return Envelope(request_id=request_id, ok=False,
                            data=None, error=body)
        logger.info("tool ok request_id=%s latency_ms=%.1f",
                    request_id, (time.perf_counter() - started) * 1000)
        return Envelope(request_id=request_id, ok=True, data=payload)

    signature = inspect.signature(fn)
    wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
        return_annotation=Envelope[data_type])
    return wrapper


def _request_id(kwargs: dict[str, Any]) -> str:
    """The MCP request id, or a fresh one.

    `Context.request_id` is a JSON-RPC id (a small integer for most clients),
    so it is stringified — the envelope's field is a string by spec.
    """
    ctx = kwargs.get("ctx")
    value = getattr(ctx, "request_id", None)
    return str(value) if value is not None else f"kb-{uuid.uuid4().hex[:12]}"


def strip_ctx(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop the injected `Context` before calling a service.

    Services must not depend on the MCP layer — they are what the contract
    tests exercise without a transport.
    """
    return {k: v for k, v in kwargs.items() if k != "ctx"}
