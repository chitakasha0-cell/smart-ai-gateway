"""Tests for Project 03: Smart AI Gateway."""

from __future__ import annotations

import unittest

from ai_core.models import ChatMessage, CompletionRequest, ModelTier
from ai_core.telemetry import invoke_asgi
from smart_gateway.api import create_app
from smart_gateway.gateway import SmartGateway


class FailingProvider:
    def complete(self, request: CompletionRequest):
        raise ConnectionError("Primary inference cluster unreachable")


class SmartGatewayTests(unittest.TestCase):
