"""
Tests for the document splitting and extraction workflow.
"""

import json
import warnings
from pathlib import Path

import pytest
from extraction_review.clients import fake
from extraction_review.config import EXTRACTED_DATA_COLLECTION
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import (
    FileEvent,
    SegmentProcessedEvent,
    Status,
)
from extraction_review.process_file import workflow as process_file_workflow
from workflows.events import StartEvent


def get_extraction_schema() -> dict:
    """Load the extraction schema from the unified config file."""
    config_path = Path(__file__).parent.parent / "configs" / "config.json"
    config = json.loads(config_path.read_text())
    return config["extract"]["json_schema"]


@pytest.mark.asyncio
async def test_process_file_workflow_with_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test processing a document with splitting enabled."""
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")

    if fake is None:
        warnings.warn(
            "Skipping test - set FAKE_LLAMA_CLOUD=true to enable"
        )
        return

    file_id = fake.files.preload(path="tests/files/test.pdf")

    # Collect streamed events
    events_received: list = []

    handler = process_file_workflow.run(start_event=FileEvent(file_id=file_id))
    async for event in handler.stream_events():
        events_received.append(event)

    result = await handler

    # Should return list of merged documents
    assert result is not None
    assert isinstance(result, list)

    # Should have received status updates
    status_events = [e for e in events_received if isinstance(e, Status)]
    assert len(status_events) > 0


@pytest.mark.asyncio
async def test_process_file_workflow_skip_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test processing a document without splitting (single document mode)."""
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")

    if fake is None:
        warnings.warn(
            "Skipping test - set FAKE_LLAMA_CLOUD=true to enable"
        )
        return

    file_id = fake.files.preload(path="tests/files/test.pdf")

    result = await process_file_workflow.run(
        start_event=FileEvent(file_id=file_id, skip_split=True)
    )

    assert result is not None
    assert isinstance(result, list)
    assert len(result) >= 1

    # Single document should have extracted_data
    doc = result[0]
    assert "extracted_data" in doc
    assert "pages" in doc


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    """Test that metadata workflow returns correct schema and collection."""
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    assert result.json_schema == get_extraction_schema()

    # Schema should have legal document fields
    props = result.json_schema.get("properties", {})
    assert "document_title" in props
    assert "document_type" in props
    assert "parties" in props
