"""CLI demo for Project 03: Smart AI Gateway."""

from __future__ import annotations

import argparse
import json

from ai_core.models import ChatMessage, CompletionRequest
from smart_gateway.gateway import SmartGateway
