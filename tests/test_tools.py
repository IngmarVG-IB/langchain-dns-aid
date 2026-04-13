"""Unit tests for DNS-AID tool factories."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_dns_aid._tools import (
    DiscoverInput,
    PublishInput,
    UnpublishInput,
    create_discover_tool,
    create_publish_tool,
    create_unpublish_tool,
)


class TestDiscoverTool:
    """Tests for dns_aid_discover tool."""

    def test_tool_name(self) -> None:
        tool = create_discover_tool()
        assert tool.name == "dns_aid_discover"

    def test_tool_has_description(self) -> None:
        tool = create_discover_tool()
        assert "discover" in tool.description.lower()

    def test_tool_schema(self) -> None:
        tool = create_discover_tool()
        schema = tool.args_schema.model_json_schema()
        assert "domain" in schema["properties"]

    @pytest.mark.asyncio
    async def test_async_invocation(self, mock_dns_aid) -> None:
        tool = create_discover_tool()

        with patch("langchain_dns_aid._tools._import_dns_aid", return_value=mock_dns_aid):
            result = await tool.ainvoke({"domain": "example.com"})

        mock_dns_aid.discover.assert_awaited_once()
        data = json.loads(result)
        assert "agents" in data

    @pytest.mark.asyncio
    async def test_passes_protocol_filter(self, mock_dns_aid) -> None:
        tool = create_discover_tool()

        with patch("langchain_dns_aid._tools._import_dns_aid", return_value=mock_dns_aid):
            await tool.ainvoke({"domain": "example.com", "protocol": "mcp"})

        call_kwargs = mock_dns_aid.discover.call_args.kwargs
        assert call_kwargs["protocol"] == "mcp"


class TestPublishTool:
    """Tests for dns_aid_publish tool."""

    def test_tool_name(self) -> None:
        tool = create_publish_tool()
        assert tool.name == "dns_aid_publish"

    def test_tool_schema(self) -> None:
        tool = create_publish_tool()
        schema = tool.args_schema.model_json_schema()
        assert "name" in schema["properties"]
        assert "domain" in schema["properties"]

    @pytest.mark.asyncio
    async def test_async_invocation(self, mock_dns_aid) -> None:
        tool = create_publish_tool()

        with patch("langchain_dns_aid._tools._import_dns_aid", return_value=mock_dns_aid):
            result = await tool.ainvoke({
                "name": "test-agent",
                "domain": "example.com",
                "endpoint": "test.example.com",
            })

        mock_dns_aid.publish.assert_awaited_once()
        data = json.loads(result)
        assert data["success"] is True

    @pytest.mark.asyncio
    async def test_uses_backend(self, mock_dns_aid) -> None:
        mock_backend = MagicMock()
        tool = create_publish_tool(backend=mock_backend)

        with patch("langchain_dns_aid._tools._import_dns_aid", return_value=mock_dns_aid):
            await tool.ainvoke({
                "name": "test",
                "domain": "example.com",
                "endpoint": "test.example.com",
            })

        call_kwargs = mock_dns_aid.publish.call_args.kwargs
        assert call_kwargs["backend"] is mock_backend


class TestUnpublishTool:
    """Tests for dns_aid_unpublish tool."""

    def test_tool_name(self) -> None:
        tool = create_unpublish_tool()
        assert tool.name == "dns_aid_unpublish"

    def test_tool_schema(self) -> None:
        tool = create_unpublish_tool()
        schema = tool.args_schema.model_json_schema()
        assert "name" in schema["properties"]
        assert "domain" in schema["properties"]

    @pytest.mark.asyncio
    async def test_async_invocation(self, mock_dns_aid) -> None:
        tool = create_unpublish_tool()

        with patch("langchain_dns_aid._tools._import_dns_aid", return_value=mock_dns_aid):
            result = await tool.ainvoke({
                "name": "test-agent",
                "domain": "example.com",
            })

        mock_dns_aid.unpublish.assert_awaited_once()
        data = json.loads(result)
        assert data["deleted"] is True


class TestInputSchemas:
    """Tests for Pydantic input schemas."""

    def test_discover_input_required_fields(self) -> None:
        inp = DiscoverInput(domain="example.com")
        assert inp.domain == "example.com"
        assert inp.protocol is None
        assert inp.require_dnssec is False

    def test_publish_input_defaults(self) -> None:
        inp = PublishInput(name="test", domain="example.com")
        assert inp.protocol == "mcp"
        assert inp.port == 443
        assert inp.version == "1.0.0"
        assert inp.ttl == 3600

    def test_unpublish_input_defaults(self) -> None:
        inp = UnpublishInput(name="test", domain="example.com")
        assert inp.protocol == "mcp"


class TestImportErrors:
    """Tests for lazy import error handling."""

    def test_import_dns_aid_raises_when_missing(self) -> None:
        from langchain_dns_aid._tools import _import_dns_aid

        with patch.dict("sys.modules", {"dns_aid": None}):
            with pytest.raises(ImportError, match="dns-aid"):
                _import_dns_aid()

    def test_import_create_backend_raises_when_missing(self) -> None:
        from langchain_dns_aid._tools import _import_create_backend

        with patch.dict(
            "sys.modules",
            {"dns_aid": None, "dns_aid.backends": None},
        ):
            with pytest.raises(ImportError, match="dns-aid"):
                _import_create_backend()
