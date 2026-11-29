"""Default-deny switch for external model requests.

With ``EVIDENCEDESK_BLOCK_PAID_REQUESTS=1`` (exported by the test suite and honoured by the
evaluation runner), every provider HTTP client that would reach the network gets a transport that
raises before a connection is opened, so nothing is transmitted or billed. Injected in-memory
transports such as ``httpx.MockTransport`` never reach the network and are left untouched.
"""

from __future__ import annotations

import os

import httpx

BLOCK_PAID_REQUESTS_VARIABLE = "EVIDENCEDESK_BLOCK_PAID_REQUESTS"


class ExternalRequestBlockedError(RuntimeError):
    """An external model request was refused before anything was sent."""


def external_requests_blocked() -> bool:
    return os.environ.get(BLOCK_PAID_REQUESTS_VARIABLE, "").strip() == "1"


class _BlockedTransport(httpx.BaseTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise ExternalRequestBlockedError(
            f"External model request to {request.url.host} refused because "
            f"{BLOCK_PAID_REQUESTS_VARIABLE}=1; nothing was sent."
        )


def guarded_transport(transport: httpx.BaseTransport | None) -> httpx.BaseTransport | None:
    """The transport a provider client should use, honouring the default-deny switch."""
    if external_requests_blocked() and (transport is None or isinstance(transport, httpx.HTTPTransport)):
        return _BlockedTransport()
    return transport
