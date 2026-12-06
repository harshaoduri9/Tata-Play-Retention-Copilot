"""Typed support-ticket extraction schemas and validation interface."""
from .rag_system import TicketRecord, _validated_extract, pydantic_demos

__all__=['TicketRecord','_validated_extract','pydantic_demos']
