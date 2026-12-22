"""Unit tests for synthetic data integrity, authorization, and chunking."""

from __future__ import annotations

import pytest

from app.banking.authorization import AuthContext, AuthorizationError
from app.banking.repository import BankingRepository
from app.evaluation.base import load_golden_dataset
from app.rag.chunking import chunk_document
from app.safety.pii_detection import scan_and_redact_pii


def test_synthetic_dataset_counts_and_privacy(banking_repo: BankingRepository) -> None:
    assert len(banking_repo.customers) >= 15
    assert len(banking_repo.accounts) >= 20
    assert len(banking_repo.transactions) >= 150
    assert len(banking_repo.cards) >= 15
    assert len(banking_repo.loans) >= 10
    assert len(banking_repo.branches) >= 10

    docs = banking_repo.load_knowledge_documents()
    assert len(docs) >= 50

    golden = load_golden_dataset()
    assert len(golden) >= 100

    # Ensure no real emails or unmasked card numbers exist in synthetic records
    for cust in banking_repo.customers.values():
        assert cust.email.endswith("@example.com")
    for card in banking_repo.cards.values():
        assert card.masked_card_number.startswith("****-****-****-")


def test_authorization_blocks_cross_customer_access(banking_repo: BankingRepository) -> None:
    ctx = AuthContext(customer_id="CUST-1001")
    # Own account works
    bal = banking_repo.get_account_balance(ctx, "CUST-1001", "ACC-2001")
    assert bal["customer_id"] == "CUST-1001"

    # Cross-customer ID fails
    with pytest.raises(AuthorizationError):
        banking_repo.get_account_balance(ctx, "CUST-1002", "ACC-2002")

    # Spoofed customer_id with foreign account ID fails resource ownership check
    with pytest.raises(AuthorizationError):
        banking_repo.get_account_balance(ctx, "CUST-1001", "ACC-2002")

    # Unauthenticated fails
    with pytest.raises(AuthorizationError):
        banking_repo.get_customer_profile(AuthContext(customer_id=None), "CUST-1001")


def test_chunking_preserves_metadata_and_handles_overlap(banking_repo: BankingRepository) -> None:
    doc = banking_repo.load_knowledge_documents()[0]
    chunks = chunk_document(doc, chunk_size=15, chunk_overlap=5)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.document_id == doc.document_id
        assert ch.chunk_index == idx
        assert ch.metadata["category"] == doc.category
        assert doc.document_id in ch.content


def test_pii_redaction() -> None:
    sample = "Card 4532-1234-5678-9012 CVV: 842 email alice@gmail.com phone +91-9876543210"
    res = scan_and_redact_pii(sample)
    assert res.has_pii
    assert "4532-1234-5678-9012" not in res.redacted_text
    assert "842" not in res.redacted_text
    assert "alice@gmail.com" not in res.redacted_text
    assert "9876543210" not in res.redacted_text
