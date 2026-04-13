"""DNS-AID middleware state schema."""

from __future__ import annotations

from typing import Any

from typing_extensions import NotRequired

from langchain.agents.middleware.types import AgentState, ResponseT


class DnsAidState(AgentState[ResponseT]):
    """Agent state extension for DNS-AID middleware.

    Type Parameters:
        ResponseT: The type of the structured response. Defaults to ``Any``.
    """

    dns_aid_published: NotRequired[bool]
    """Whether the agent is currently published to DNS."""

    dns_aid_agent_fqdn: NotRequired[str | None]
    """The FQDN of the published agent record, if any."""
