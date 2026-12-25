"""Argument strictness: reject undeclared arguments instead of ignoring them.

The SDK validates a `tools/call` against the tool's generated argument model
with pydantic's default `extra="ignore"`, so `{"top_k": 5, "topk": 50}` runs
with the default `top_k` and reports success. That is the same class of failure
the filter whitelist exists to prevent — a caller's typo answered as if it were
a valid request — and it is worse here because nothing in the response hints
that a parameter was dropped.

Middleware is the only layer that sees the raw arguments before validation,
which is why this lives there rather than in each tool. The declared parameter
names are recovered from the tool's own `inputSchema`, so a tool that gains a
parameter needs no change here.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.shared.exceptions import MCPError

logger = logging.getLogger(__name__)

#: JSON-RPC "Invalid params". An undeclared argument is a malformed request,
#: not a business failure — the contract has no code for "you sent a field I
#: do not have", and the caller must fix the call rather than retry it.
ERROR_INVALID_PARAMS = -32602


class StrictArgumentsMiddleware:
    """Reject a `tools/call` that carries an argument the tool does not declare."""

    def __init__(self, tool_parameters: Mapping[str, frozenset[str]]):
        self._parameters = dict(tool_parameters)

    async def __call__(self, ctx: ServerRequestContext[Any, Any],
                       call_next: CallNext) -> HandlerResult:
        if ctx.method != "tools/call":
            return await call_next(ctx)
        params = ctx.params or {}
        if not isinstance(params, Mapping):
            return await call_next(ctx)
        tool = str(params.get("name") or "")
        declared = self._parameters.get(tool)
        arguments = params.get("arguments") or {}
        if declared is None or not isinstance(arguments, Mapping):
            # An unknown tool is the SDK's error to raise, with its own code.
            return await call_next(ctx)
        unknown = sorted(set(arguments) - declared)
        if unknown:
            logger.warning("tool rejected for unknown arguments tool=%s unknown=%s",
                           tool, unknown)
            raise MCPError(
                ERROR_INVALID_PARAMS,
                f"tool {tool!r} received undeclared argument(s): {', '.join(unknown)}; "
                f"it accepts: {', '.join(sorted(declared)) or '(none)'}",
                {"tool": tool, "unknown": unknown, "accepted": sorted(declared)})
        return await call_next(ctx)
