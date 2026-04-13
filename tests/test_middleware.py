"""Unit tests for DnsAidMiddleware."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_dns_aid import DnsAidMiddleware, DnsAidState


class TestMiddlewareInit:
    """Tests for middleware construction."""

    def test_default_name(self) -> None:
        mw = DnsAidMiddleware()
        assert mw.name == "DnsAidMiddleware"

    def test_registers_three_tools(self) -> None:
        mw = DnsAidMiddleware()
        assert len(mw.tools) == 3
        names = {t.name for t in mw.tools}
        assert names == {"dns_aid_discover", "dns_aid_publish", "dns_aid_unpublish"}

    def test_state_schema(self) -> None:
        mw = DnsAidMiddleware()
        assert mw.state_schema is DnsAidState

    def test_stores_config(self) -> None:
        mw = DnsAidMiddleware(
            agent_name="test",
            domain="example.com",
            protocol="a2a",
            endpoint="test.example.com",
            port=8080,
            capabilities=["search"],
            version="2.0.0",
            description="Test agent",
            backend_name="route53",
            auto_publish=False,
            auto_unpublish=False,
            ttl=600,
        )
        assert mw._agent_name == "test"
        assert mw._domain == "example.com"
        assert mw._protocol == "a2a"
        assert mw._auto_publish is False
        assert mw._auto_unpublish is False


class TestBeforeAgent:
    """Tests for before_agent lifecycle hook."""

    def test_skips_when_auto_publish_disabled(self) -> None:
        mw = DnsAidMiddleware(
            agent_name="test",
            domain="example.com",
            auto_publish=False,
        )
        result = mw.before_agent({}, MagicMock())
        assert result is None

    def test_skips_when_no_agent_name(self) -> None:
        mw = DnsAidMiddleware(domain="example.com")
        result = mw.before_agent({}, MagicMock())
        assert result is None

    def test_skips_when_no_domain(self) -> None:
        mw = DnsAidMiddleware(agent_name="test")
        result = mw.before_agent({}, MagicMock())
        assert result is None

    def test_publishes_on_startup(self, mock_dns_aid) -> None:
        mw = DnsAidMiddleware(
            agent_name="test-agent",
            domain="agents.example.com",
            endpoint="test.example.com",
            capabilities=["search"],
            backend_name="mock",
        )

        with (
            patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid),
            patch("langchain_dns_aid.middleware._import_create_backend"),
        ):
            result = mw.before_agent({}, MagicMock())

        assert result is not None
        assert result["dns_aid_published"] is True
        assert "test-agent" in result["dns_aid_agent_fqdn"]
        mock_dns_aid.publish.assert_called_once()

    def test_handles_publish_failure(self, mock_dns_aid) -> None:
        mock_dns_aid.publish = AsyncMock(side_effect=RuntimeError("DNS error"))

        mw = DnsAidMiddleware(
            agent_name="test-agent",
            domain="agents.example.com",
        )

        with patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid):
            result = mw.before_agent({}, MagicMock())

        assert result is not None
        assert result["dns_aid_published"] is False
        assert result["dns_aid_agent_fqdn"] is None


class TestAfterAgent:
    """Tests for after_agent lifecycle hook."""

    def test_skips_when_auto_unpublish_disabled(self) -> None:
        mw = DnsAidMiddleware(
            agent_name="test",
            domain="example.com",
            auto_unpublish=False,
        )
        state = {"dns_aid_published": True}
        result = mw.after_agent(state, MagicMock())
        assert result is None

    def test_skips_when_not_published(self) -> None:
        mw = DnsAidMiddleware(agent_name="test", domain="example.com")
        state = {"dns_aid_published": False}
        result = mw.after_agent(state, MagicMock())
        assert result is None

    def test_skips_when_no_state(self) -> None:
        mw = DnsAidMiddleware(agent_name="test", domain="example.com")
        result = mw.after_agent({}, MagicMock())
        assert result is None

    def test_unpublishes_on_shutdown(self, mock_dns_aid) -> None:
        mw = DnsAidMiddleware(
            agent_name="test-agent",
            domain="agents.example.com",
            backend_name="mock",
        )
        state = {
            "dns_aid_published": True,
            "dns_aid_agent_fqdn": "_dns-aid.test-agent.agents.example.com",
        }

        with (
            patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid),
            patch("langchain_dns_aid.middleware._import_create_backend"),
        ):
            result = mw.after_agent(state, MagicMock())

        assert result is not None
        assert result["dns_aid_published"] is False
        assert result["dns_aid_agent_fqdn"] is None
        mock_dns_aid.unpublish.assert_called_once()

    def test_handles_unpublish_failure(self, mock_dns_aid) -> None:
        mock_dns_aid.unpublish = AsyncMock(side_effect=RuntimeError("DNS error"))

        mw = DnsAidMiddleware(agent_name="test-agent", domain="agents.example.com")
        state = {"dns_aid_published": True}

        with patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid):
            result = mw.after_agent(state, MagicMock())

        # Should still return unpublished state even on failure
        assert result is not None
        assert result["dns_aid_published"] is False


class TestAsyncHooks:
    """Tests for async lifecycle hooks."""

    @pytest.mark.asyncio
    async def test_abefore_agent_publishes(self, mock_dns_aid) -> None:
        mw = DnsAidMiddleware(
            agent_name="test-agent",
            domain="agents.example.com",
        )

        with (
            patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid),
            patch("langchain_dns_aid.middleware._import_create_backend"),
        ):
            result = await mw.abefore_agent({}, MagicMock())

        assert result is not None
        assert result["dns_aid_published"] is True
        mock_dns_aid.publish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_aafter_agent_unpublishes(self, mock_dns_aid) -> None:
        mw = DnsAidMiddleware(
            agent_name="test-agent",
            domain="agents.example.com",
        )
        state = {"dns_aid_published": True}

        with (
            patch("langchain_dns_aid.middleware._import_dns_aid", return_value=mock_dns_aid),
            patch("langchain_dns_aid.middleware._import_create_backend"),
        ):
            result = await mw.aafter_agent(state, MagicMock())

        assert result is not None
        assert result["dns_aid_published"] is False
        mock_dns_aid.unpublish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_abefore_agent_skips_when_disabled(self) -> None:
        mw = DnsAidMiddleware(auto_publish=False)
        result = await mw.abefore_agent({}, MagicMock())
        assert result is None

    @pytest.mark.asyncio
    async def test_aafter_agent_skips_when_not_published(self) -> None:
        mw = DnsAidMiddleware(agent_name="test", domain="example.com")
        result = await mw.aafter_agent({"dns_aid_published": False}, MagicMock())
        assert result is None
