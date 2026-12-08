from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Response:
    content: str = ""
    reasoning: str = ""
    tool_call: dict | None = None
    metadata: dict | None = None