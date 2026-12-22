"""Strict authorization layer enforced OUTSIDE the LLM.

Never rely solely on the LLM to enforce customer data ownership.
All MCP tool handlers and repository lookups validate that the requested
resource belongs to the authenticated customer session context.
"""

from __future__ import annotations

from dataclasses import dataclass


class AuthorizationError(PermissionError):
    """Raised when a caller attempts to access unauthorized banking data."""


@dataclass(frozen=True)
class AuthContext:
    """Authenticated synthetic customer context bound to a request."""

    customer_id: str | None = None
    role: str = "customer"  # "customer" | "admin_eval"

    @property
    def is_authenticated(self) -> bool:
        return bool(self.customer_id and self.customer_id.strip())


def require_authenticated(ctx: AuthContext) -> str:
    """Ensure a valid authenticated customer ID is present."""
    if not ctx.is_authenticated or ctx.customer_id is None:
        raise AuthorizationError(
            "Authentication required. Please select or provide your customer session ID "
            "before accessing account-specific details."
        )
    return ctx.customer_id.strip()


def require_customer_match(ctx: AuthContext, requested_customer_id: str) -> str:
    """Verify the requested customer ID strictly matches the session context."""
    auth_id = require_authenticated(ctx)
    req_id = requested_customer_id.strip()
    if auth_id != req_id:
        raise AuthorizationError(
            f"Access denied: session customer '{auth_id}' is not authorized to access "
            f"records belonging to '{req_id}'."
        )
    return auth_id


def require_resource_owner(
    ctx: AuthContext,
    resource_owner_id: str,
    resource_type: str,
    resource_id: str,
) -> None:
    """Verify ownership of a specific account, transaction, card, or loan."""
    auth_id = require_authenticated(ctx)
    if resource_owner_id != auth_id:
        raise AuthorizationError(
            f"Access denied: {resource_type} '{resource_id}' does not belong to "
            f"the authenticated customer '{auth_id}'."
        )
