"""DNS-AID tool factories for LangChain middleware."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _import_dns_aid() -> Any:
    """Lazy import dns_aid, raising a clear error if not installed."""
    try:
        import dns_aid

        return dns_aid
    except ImportError:
        raise ImportError(
            "The dns-aid package is required for DNS-AID middleware. "
            "Install it with: pip install dns-aid"
        )


def _import_create_backend() -> Any:
    """Lazy import the dns_aid backend factory."""
    try:
        from dns_aid.backends import create_backend

        return create_backend
    except ImportError:
        raise ImportError(
            "The dns-aid package is required for DNS-AID middleware. "
            "Install it with: pip install dns-aid"
        )


def _run_async(coro: Any) -> Any:
    """Run an async coroutine from a sync context."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    else:
        return asyncio.run(coro)


# ── Input schemas ────────────────────────────────────────────────────────


class DiscoverInput(BaseModel):
    """Input schema for discovering agents via DNS-AID."""

    domain: str = Field(..., description="Domain to search for agents (e.g. 'agents.example.com')")
    protocol: Optional[str] = Field(
        None, description="Filter by protocol: 'mcp', 'a2a', or 'https'"
    )
    name: Optional[str] = Field(None, description="Filter by specific agent name")
    require_dnssec: bool = Field(False, description="Require DNSSEC-validated responses")


class PublishInput(BaseModel):
    """Input schema for publishing an agent to DNS."""

    name: str = Field(..., description="Agent identifier in DNS label format (e.g. 'my-agent')")
    domain: str = Field(..., description="Domain to publish under (e.g. 'agents.example.com')")
    protocol: str = Field("mcp", description="Protocol: 'mcp', 'a2a', or 'https'")
    endpoint: str = Field("", description="Hostname where the agent is reachable")
    port: int = Field(443, description="Port number")
    capabilities: Optional[list[str]] = Field(None, description="List of agent capabilities")
    version: str = Field("1.0.0", description="Agent version string")
    description: Optional[str] = Field(None, description="Human-readable description")
    ttl: int = Field(3600, description="DNS record TTL in seconds")


class UnpublishInput(BaseModel):
    """Input schema for removing an agent from DNS."""

    name: str = Field(..., description="Agent identifier to remove")
    domain: str = Field(..., description="Domain the agent is published under")
    protocol: str = Field("mcp", description="Protocol used when publishing")


# ── Tool factories ───────────────────────────────────────────────────────


def create_discover_tool(
    *,
    discovery_domain: str | None = None,
) -> BaseTool:
    """Create a tool for discovering agents via DNS-AID.

    Args:
        discovery_domain: Default domain to use if the agent doesn't specify one.
    """

    async def _discover_async(
        domain: str,
        protocol: str | None = None,
        name: str | None = None,
        require_dnssec: bool = False,
    ) -> str:
        dns_aid = _import_dns_aid()
        result = await dns_aid.discover(
            domain=domain,
            protocol=protocol,
            name=name,
            require_dnssec=require_dnssec,
        )
        return json.dumps(result.model_dump(), default=str)

    def _discover_sync(
        domain: str,
        protocol: str | None = None,
        name: str | None = None,
        require_dnssec: bool = False,
    ) -> str:
        return _run_async(
            _discover_async(
                domain=domain, protocol=protocol, name=name, require_dnssec=require_dnssec
            )
        )

    return StructuredTool.from_function(
        func=_discover_sync,
        coroutine=_discover_async,
        name="dns_aid_discover",
        description=(
            "Discover AI agents at a domain via DNS-AID SVCB records. "
            "Returns agent names, endpoints, capabilities, and protocols."
        ),
        args_schema=DiscoverInput,
    )


def create_publish_tool(
    *,
    backend_name: str | None = None,
    backend: Any = None,
) -> BaseTool:
    """Create a tool for publishing an agent to DNS.

    Args:
        backend_name: DNS backend name (e.g. 'route53', 'cloudflare').
        backend: Pre-configured DNSBackend instance.
    """

    def _resolve_backend() -> Any:
        if backend is not None:
            return backend
        if backend_name:
            create_fn = _import_create_backend()
            return create_fn(backend_name)
        return None

    async def _publish_async(
        name: str,
        domain: str,
        protocol: str = "mcp",
        endpoint: str = "",
        port: int = 443,
        capabilities: list[str] | None = None,
        version: str = "1.0.0",
        description: str | None = None,
        ttl: int = 3600,
    ) -> str:
        dns_aid = _import_dns_aid()
        result = await dns_aid.publish(
            name=name,
            domain=domain,
            protocol=protocol,
            endpoint=endpoint,
            port=port,
            capabilities=capabilities,
            version=version,
            description=description,
            ttl=ttl,
            backend=_resolve_backend(),
        )
        return json.dumps(result.model_dump(), default=str)

    def _publish_sync(
        name: str,
        domain: str,
        protocol: str = "mcp",
        endpoint: str = "",
        port: int = 443,
        capabilities: list[str] | None = None,
        version: str = "1.0.0",
        description: str | None = None,
        ttl: int = 3600,
    ) -> str:
        return _run_async(
            _publish_async(
                name=name,
                domain=domain,
                protocol=protocol,
                endpoint=endpoint,
                port=port,
                capabilities=capabilities,
                version=version,
                description=description,
                ttl=ttl,
            )
        )

    return StructuredTool.from_function(
        func=_publish_sync,
        coroutine=_publish_async,
        name="dns_aid_publish",
        description=(
            "Publish an AI agent to DNS using the DNS-AID protocol so other "
            "agents can discover it via SVCB records."
        ),
        args_schema=PublishInput,
    )


def create_unpublish_tool(
    *,
    backend_name: str | None = None,
    backend: Any = None,
) -> BaseTool:
    """Create a tool for removing an agent from DNS.

    Args:
        backend_name: DNS backend name (e.g. 'route53', 'cloudflare').
        backend: Pre-configured DNSBackend instance.
    """

    def _resolve_backend() -> Any:
        if backend is not None:
            return backend
        if backend_name:
            create_fn = _import_create_backend()
            return create_fn(backend_name)
        return None

    async def _unpublish_async(
        name: str,
        domain: str,
        protocol: str = "mcp",
    ) -> str:
        dns_aid = _import_dns_aid()
        deleted = await dns_aid.unpublish(
            name=name,
            domain=domain,
            protocol=protocol,
            backend=_resolve_backend(),
        )
        return json.dumps({"deleted": deleted, "name": name, "domain": domain})

    def _unpublish_sync(
        name: str,
        domain: str,
        protocol: str = "mcp",
    ) -> str:
        return _run_async(_unpublish_async(name=name, domain=domain, protocol=protocol))

    return StructuredTool.from_function(
        func=_unpublish_sync,
        coroutine=_unpublish_async,
        name="dns_aid_unpublish",
        description="Remove an AI agent's DNS-AID records, making it no longer discoverable.",
        args_schema=UnpublishInput,
    )
