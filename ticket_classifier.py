"""Ticket-classification prompt and evaluation interface."""
from .rag_system import run_ticket_and_rag

def run():
    """Run the deterministic Part D ticket classifier, extraction and retrieval evaluation batch."""
    return run_ticket_and_rag()
