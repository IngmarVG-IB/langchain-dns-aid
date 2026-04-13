"""Shared test fixtures for langchain-dns-aid tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture()
def mock_dns_aid():
    """Return a mock dns_aid module with discover/publish/unpublish."""
    mod = MagicMock()

    # discover returns a DiscoveryResult-like object
    discover_result = MagicMock()
    discover_result.model_dump.return_value = {
        "query": "_agents.example.com",
        "domain": "example.com",
        "agents": [
            {
                "name": "agent-1",
                "target_host": "agent1.example.com",
                "port": 443,
                "protocol": "mcp",
                "capabilities": ["search"],
                "version": "1.0.0",
                "description": "First agent",
            },
        ],
        "dnssec_validated": False,
        "cached": False,
        "query_time_ms": 42.0,
    }
    mod.discover = AsyncMock(return_value=discover_result)

    # publish returns a PublishResult-like object
    publish_result = MagicMock()
    publish_result.model_dump.return_value = {
        "success": True,
        "agent": {"name": "my-agent"},
        "records_created": 2,
        "zone": "example.com",
        "backend": "mock",
        "message": "Published successfully",
    }
    publish_result.success = True
    mod.publish = AsyncMock(return_value=publish_result)

    # unpublish returns a bool
    mod.unpublish = AsyncMock(return_value=True)

    return mod


@pytest.fixture()
def mock_create_backend():
    """Return a mock create_backend function."""
    backend = MagicMock()
    return MagicMock(return_value=backend)
