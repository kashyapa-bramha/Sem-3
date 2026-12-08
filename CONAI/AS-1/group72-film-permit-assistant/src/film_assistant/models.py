"""Shared data types."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionStatus(str, Enum):
    """Every backend action reports exactly one of these; the bot never invents success."""

    SUCCESS = "SUCCESS"  # the operation really happened (e.g. a row written to the local DB)
    SIMULATED = "SIMULATED"  # a pretend external action; nothing left the system
    FAILED = "FAILED"  # the operation was attempted and did not complete
    PENDING_APPROVAL = "PENDING APPROVAL"  # recorded, but a human/authority must decide
    BLOCKED = "BLOCKED"  # refused by a business rule; nothing was executed


@dataclass
class ToolResult:
    status: ActionStatus
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    extras: list["ToolResult"] = field(default_factory=list)

    def all(self) -> list["ToolResult"]:
        return [self, *self.extras]


@dataclass
class Entities:
    location_id: str | None = None
    location_candidates: list[str] = field(default_factory=list)
    unknown_location: str | None = None
    date: str | None = None
    invalid_date: str | None = None
    crew_size: int | None = None
    bare_number: int | None = None
    production_title: str | None = None
    new_production_title: str | None = None
    permit_type: str | None = None
    flags: dict[str, bool] = field(default_factory=dict)
    booking_id: int | None = None
    loc_type: str | None = None
    choice_index: int | None = None
    asks_crew_limit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None and v is not False and v != [] and v != {}}


@dataclass
class NLUResult:
    intent: str
    entities: Entities
    confidence: float
    text: str = ""


@dataclass
class BotReply:
    text: str
    intent: str
    statuses: list[str] = field(default_factory=list)
    awaiting: str | None = None
    entities: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
