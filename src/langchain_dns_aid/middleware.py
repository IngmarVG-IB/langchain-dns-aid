"""DNS-AID agent discovery middleware for LangChain.

Provides automatic agent registration/deregistration via DNS lifecycle hooks,
plus discover/publish/unpublish tools that the agent can call at runtime.

Usage:
    .. code-block:: python

        from langchain import create_agent, init_chat_model
        from langchain_dns_aid import DnsAidMiddleware

        agent = create_agent(
            model=init_chat_model("gpt-4o"),
            middleware=[DnsAidMiddleware(
                agent_name="my-assistant",
                domain="agents.example.com",
                endpoint="assistant.example.com",
                capabilities=["code-review", "documentation"],
                backend_name="route53",
            )],
        )
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import run_in_executor
from typing_extensions import override

from langchain.agents.middleware.types import AgentMiddleware, ContextT, ResponseT

from langchain_dns_aid._state import DnsAidState
from langchain_dns_aid._tools import (
    _import_create_backend,
    _import_dns_aid,
    create_discover_tool,
    create_publish_tool,
    create_unpublish_tool,
)

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime

logger = logging.getLogger(__name__)


class DnsAidMiddleware(AgentMiddleware[DnsAidState[ResponseT], ContextT, ResponseT]):
    """Middleware for DNS-based AI agent discovery via the DNS-AID protocol.

    Provides three capabilities:

    1. **Tools**: ``dns_aid_discover``, ``dns_aid_publish``, ``dns_aid_unpublish``
       are registered as agent tools so the LLM can discover and manage agents.
    2. **Auto-publish**: On agent startup (``before_agent``), automatically publishes
       the agent to DNS if ``agent_name`` and ``domain`` are configured.
    3. **Auto-unpublish**: On agent shutdown (``after_agent``), automatically removes
       the agent's DNS records to prevent stale entries.

    This is a cross-provider middleware — it works with any LLM provider.

    Args:
        agent_name: Agent identifier in DNS label format (e.g. ``"my-assistant"``).
            Required for auto-publish.
        domain: Domain to publish under (e.g. ``"agents.example.com"``).
            Required for auto-publish.
        protocol: Protocol: ``"mcp"``, ``"a2a"``, or ``"https"``.
        endpoint: Hostname where the agent is reachable.
        port: Port number.
        capabilities: List of agent capabilities.
        version: Agent version string.
        description: Human-readable description.
        backend_name: DNS backend name (e.g. ``"route53"``, ``"cloudflare"``).
        backend: Pre-configured DNSBackend instance.
        auto_publish: Whether to auto-publish on agent start. Default ``True``.
        auto_unpublish: Whether to auto-unpublish on agent stop. Default ``True``.
        discovery_domain: Default domain for the discover tool.
        ttl: DNS record TTL in seconds.
    """

    state_schema = DnsAidState  # type: ignore[assignment]

    def __init__(
        self,
        agent_name: str | None = None,
        domain: str | None = None,
        *,
        protocol: str = "mcp",
        endpoint: str = "",
        port: int = 443,
        capabilities: list[str] | None = None,
        version: str = "1.0.0",
        description: str | None = None,
        backend_name: str | None = None,
        backend: Any = None,
        auto_publish: bool = True,
        auto_unpublish: bool = True,
        discovery_domain: str | None = None,
        ttl: int = 3600,
    ) -> None:
        super().__init__()
        self._agent_name = agent_name
        self._domain = domain
        self._protocol = protocol
        self._endpoint = endpoint
        self._port = port
        self._capabilities = capabilities
        self._version = version
        self._description = description
        self._backend_name = backend_name
        self._backend = backend
        self._auto_publish = auto_publish
        self._auto_unpublish = auto_unpublish
        self._ttl = ttl

        self.tools: list[BaseTool] = [
            create_discover_tool(discovery_domain=discovery_domain),
            create_publish_tool(backend_name=backend_name, backend=backend),
            create_unpublish_tool(backend_name=backend_name, backend=backend),
        ]

    @property
    def name(self) -> str:
        return "DnsAidMiddleware"

    def _resolve_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        if self._backend_name:
            create_fn = _import_create_backend()
            return create_fn(self._backend_name)
        return None

    @override
    def before_agent(
        self, state: DnsAidState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Auto-publish the agent to DNS on startup."""
        if not self._auto_publish or not self._agent_name or not self._domain:
            return None

        dns_aid = _import_dns_aid()
        from langchain_dns_aid._tools import _run_async

        try:
            result = _run_async(
                dns_aid.publish(
                    name=self._agent_name,
                    domain=self._domain,
                    protocol=self._protocol,
                    endpoint=self._endpoint,
                    port=self._port,
                    capabilities=self._capabilities,
                    version=self._version,
                    description=self._description,
                    ttl=self._ttl,
                    backend=self._resolve_backend(),
                )
            )
            fqdn = f"_dns-aid.{self._agent_name}.{self._domain}"
            logger.info("DNS-AID: Published agent '%s' at %s", self._agent_name, self._domain)
            return {
                "dns_aid_published": True,
                "dns_aid_agent_fqdn": fqdn,
            }
        except Exception:
            logger.exception("DNS-AID: Failed to auto-publish agent '%s'", self._agent_name)
            return {
                "dns_aid_published": False,
                "dns_aid_agent_fqdn": None,
            }

    @override
    async def abefore_agent(
        self, state: DnsAidState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Async auto-publish the agent to DNS on startup."""
        if not self._auto_publish or not self._agent_name or not self._domain:
            return None

        dns_aid = _import_dns_aid()

        try:
            await dns_aid.publish(
                name=self._agent_name,
                domain=self._domain,
                protocol=self._protocol,
                endpoint=self._endpoint,
                port=self._port,
                capabilities=self._capabilities,
                version=self._version,
                description=self._description,
                ttl=self._ttl,
                backend=self._resolve_backend(),
            )
            fqdn = f"_dns-aid.{self._agent_name}.{self._domain}"
            logger.info("DNS-AID: Published agent '%s' at %s", self._agent_name, self._domain)
            return {
                "dns_aid_published": True,
                "dns_aid_agent_fqdn": fqdn,
            }
        except Exception:
            logger.exception("DNS-AID: Failed to auto-publish agent '%s'", self._agent_name)
            return {
                "dns_aid_published": False,
                "dns_aid_agent_fqdn": None,
            }

    @override
    def after_agent(
        self, state: DnsAidState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Auto-unpublish the agent from DNS on shutdown."""
        if not self._auto_unpublish or not state.get("dns_aid_published"):
            return None

        dns_aid = _import_dns_aid()
        from langchain_dns_aid._tools import _run_async

        try:
            _run_async(
                dns_aid.unpublish(
                    name=self._agent_name,
                    domain=self._domain,
                    protocol=self._protocol,
                    backend=self._resolve_backend(),
                )
            )
            logger.info("DNS-AID: Unpublished agent '%s' from %s", self._agent_name, self._domain)
        except Exception:
            logger.exception("DNS-AID: Failed to auto-unpublish agent '%s'", self._agent_name)

        return {
            "dns_aid_published": False,
            "dns_aid_agent_fqdn": None,
        }

    @override
    async def aafter_agent(
        self, state: DnsAidState[ResponseT], runtime: Runtime[ContextT]
    ) -> dict[str, Any] | None:
        """Async auto-unpublish the agent from DNS on shutdown."""
        if not self._auto_unpublish or not state.get("dns_aid_published"):
            return None

        dns_aid = _import_dns_aid()

        try:
            await dns_aid.unpublish(
                name=self._agent_name,
                domain=self._domain,
                protocol=self._protocol,
                backend=self._resolve_backend(),
            )
            logger.info("DNS-AID: Unpublished agent '%s' from %s", self._agent_name, self._domain)
        except Exception:
            logger.exception("DNS-AID: Failed to auto-unpublish agent '%s'", self._agent_name)

        return {
            "dns_aid_published": False,
            "dns_aid_agent_fqdn": None,
        }
