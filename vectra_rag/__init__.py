"""Vectra Logistics IT knowledge-base assistant."""
from .pipeline import AssistantUnavailable, answer, answer_with_trace

__all__ = ["answer", "answer_with_trace", "AssistantUnavailable"]
