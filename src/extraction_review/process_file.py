"""
Workflow for splitting documents and extracting structured data with parallel processing.

Key optimizations:
- Parallel extraction: Up to 8 segments processed concurrently
- Smart merging: Documents with the same title are combined
- Large document handling: Batched processing to avoid API limits
- Streaming status: Real-time progress updates
"""

import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.extraction.extract_config_param import ExtractConfigParam
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import get_llama_cloud_client, project_id
from .config import (
    ExtractConfig,
    SplitConfig,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}

# Limits for large document handling
MAX_PARALLEL_EXTRACTIONS = 8
MAX_SEGMENTS_WARNING = 20

# Token optimization: skip split for small documents
SMALL_DOCUMENT_PAGES = 5


def validate_file_format(filename: str) -> str | None:
    """Return error message if file format is not supported, None otherwise."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        return f"Формат {ext or 'без расширения'} не поддерживается. Используйте: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    return None


class FileFormatError(Exception):
    """Raised when file format is not supported."""

    def __init__(self, filename: str, extension: str):
        self.filename = filename
        self.extension = extension
        super().__init__(f"Unsupported file format: {extension}")


class FileEvent(StartEvent):
    """Start processing a document file."""

    file_id: str
    file_hash: str | None = None


class Status(Event):
    """Progress status update for the client."""

    level: Literal["info", "warning", "error"]
    message: str


class SegmentProcessedEvent(Event):
    """Notification that a segment was found during splitting."""

    category: str
    pages: list[int]


class SplitCompletedEvent(Event):
    """Split job completed, ready to extract from segments."""

    pass


class SegmentReadyEvent(Event):
    """A segment is ready for extraction (used for parallel fan-out)."""

    index: int
    category: str
    pages: list[int]
    page_range: str


class SegmentExtractedEvent(Event):
    """A segment has been extracted (used for parallel fan-in)."""

    index: int
    category: str
    pages: list[int]
    extracted_data: dict[str, Any] | None


class Segment(BaseModel):
    """A document segment identified during splitting."""

    category: str
    pages: list[int]
    confidence: str


class ProcessingState(BaseModel):
    """Workflow state for document processing."""

    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    is_single_document: bool = False
    segments: list[Segment] = []
    total_segments: int = 0
    results: list[dict[str, Any]] = []


class ProcessFileWorkflow(Workflow):
    """Split documents and extract structured data with parallel processing.

    Handles multi-page PDFs by splitting into logical segments (contracts, invoices, etc.),
    then extracts data from each segment in parallel for maximum speed.
    Similar documents are automatically merged based on title.
    """

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Split Settings",
                description="Categories for document splitting",
            ),
        ],
    ) -> SplitCompletedEvent:
        """Analyze document structure and split into logical segments."""
        file_id = event.file_id

        # Get file metadata
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        filename = file_metadata.name
        file_hash = event.file_hash or file_metadata.external_file_id

        ctx.write_event_to_stream(
            Status(level="info", message=f"Анализ документа: {filename}")
        )

        # Check file size to decide if splitting is worth it
        file_size_bytes = getattr(file_metadata, "size", None) or 0
        is_small_document = file_size_bytes > 0 and file_size_bytes < SMALL_DOCUMENT_PAGES * 50_000

        # Skip split for small documents (saves tokens)
        if not split_config.categories or is_small_document:
            async with ctx.store.edit_state() as state:
                state.file_id = file_id
                state.filename = filename
                state.file_hash = file_hash
                state.is_single_document = True
                state.segments = [Segment(category="document", pages=[1], confidence="high")]
                state.total_segments = 1
            return SplitCompletedEvent()

        # Start split job
        ctx.write_event_to_stream(
            Status(level="info", message="Разделение на логические блоки...")
        )

        categories = [
            {"name": cat.name, "description": cat.description}
            for cat in split_config.categories
        ]

        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
            splitting_strategy={
                "allow_uncategorized": "include"
                if split_config.settings.splitting_strategy.allow_uncategorized
                else "omit"
            },
            project_id=project_id,
        )

        # Wait for split completion with progress updates
        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            split_job.id,
            polling_interval=2.0,
        )

        # Process segments
        segments: list[Segment] = []
        total_pages = 0

        if completed_job.result and completed_job.result.segments:
            for seg in completed_job.result.segments:
                if seg.category == "uncategorized":
                    continue
                segments.append(
                    Segment(
                        category=seg.category,
                        pages=seg.pages,
                        confidence=seg.confidence_category or "medium",
                    )
                )
                total_pages += len(seg.pages)
                ctx.write_event_to_stream(
                    SegmentProcessedEvent(category=seg.category, pages=seg.pages)
                )

        if not segments:
            segments = [Segment(category="document", pages=[1], confidence="high")]

        # Merge adjacent segments with same category (saves extraction tokens)
        segments = self._merge_adjacent_segments(segments)

        # Warn about large documents
        if len(segments) > MAX_SEGMENTS_WARNING:
            ctx.write_event_to_stream(
                Status(
                    level="warning",
                    message=f"Большой документ: {len(segments)} частей, ~{total_pages} страниц. Обработка займёт время.",
                )
            )

        ctx.write_event_to_stream(
            Status(level="info", message=f"Найдено {len(segments)} документов ({total_pages} стр.)")
        )

        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.filename = filename
            state.file_hash = file_hash
            state.segments = segments
            state.total_segments = len(segments)

        return SplitCompletedEvent()

    @step()
    async def dispatch_extractions(
        self,
        event: SplitCompletedEvent,
        ctx: Context[ProcessingState],
    ) -> SegmentReadyEvent:
        """Dispatch all segments for parallel extraction."""
        state = await ctx.store.get_state()

        batches = (len(state.segments) + MAX_PARALLEL_EXTRACTIONS - 1) // MAX_PARALLEL_EXTRACTIONS
        if batches > 1:
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Извлечение данных: {len(state.segments)} сегментов в {batches} потоках",
                )
            )
        else:
            ctx.write_event_to_stream(
                Status(level="info", message=f"Извлечение данных из {len(state.segments)} сегментов...")
            )

        # Fan-out: send events for parallel processing
        for idx, segment in enumerate(state.segments):
            page_range = ",".join(str(p) for p in segment.pages)
            ctx.send_event(
                SegmentReadyEvent(
                    index=idx,
                    category=segment.category,
                    pages=segment.pages,
                    page_range=page_range,
                )
            )

        # Return dummy event (all real events sent via send_event)
        first_segment = state.segments[0]
        return SegmentReadyEvent(
            index=-1,
            category=first_segment.category,
            pages=first_segment.pages,
            page_range=",".join(str(p) for p in first_segment.pages),
        )

    @step(num_workers=MAX_PARALLEL_EXTRACTIONS)
    async def extract_segment(
        self,
        event: SegmentReadyEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Extraction Settings",
                description="Schema and settings for data extraction",
            ),
        ],
    ) -> SegmentExtractedEvent:
        """Extract data from a single segment (runs in parallel)."""
        # Skip dummy dispatch event
        if event.index == -1:
            return SegmentExtractedEvent(
                index=-1,
                category=event.category,
                pages=event.pages,
                extracted_data=None,
            )

        state = await ctx.store.get_state()

        # Configure extraction with page range (skip for single documents)
        config = ExtractConfigParam(
            **extract_config.settings.model_dump(),
            page_range=event.page_range if not state.is_single_document else None,
        )

        # Run extraction
        extract_job = await llama_cloud_client.extraction.run(
            config=config,
            data_schema=extract_config.json_schema,
            file_id=state.file_id,
            project_id=project_id,
        )

        await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)
        result = await llama_cloud_client.extraction.jobs.get_result(extract_job.id)

        return SegmentExtractedEvent(
            index=event.index,
            category=event.category,
            pages=event.pages,
            extracted_data=result.data,
        )

    @step()
    async def collect_results(
        self,
        event: SegmentExtractedEvent,
        ctx: Context[ProcessingState],
    ) -> StopEvent | None:
        """Collect extraction results and merge similar documents."""
        # Skip dummy events
        if event.index == -1:
            return None

        # Store result
        async with ctx.store.edit_state() as s:
            s.results.append({
                "index": event.index,
                "category": event.category,
                "pages": event.pages,
                "extracted_data": event.extracted_data,
            })

        # Check if all results collected
        state = await ctx.store.get_state()
        progress = len(state.results)
        total = state.total_segments

        if progress < total:
            # Show progress every few segments or for small documents
            if total <= 5 or progress % 3 == 0:
                ctx.write_event_to_stream(
                    Status(level="info", message=f"Обработано: {progress}/{total}")
                )
            return None

        # All done - merge and return
        results = sorted(state.results, key=lambda x: x["index"])
        merged = self._merge_by_title(results)

        ctx.write_event_to_stream(
            Status(level="info", message=f"Готово! {len(merged)} документов")
        )

        return StopEvent(result=merged)

    def _merge_adjacent_segments(self, segments: list[Segment]) -> list[Segment]:
        """Merge adjacent segments with same category to reduce extraction calls."""
        if len(segments) <= 1:
            return segments

        merged: list[Segment] = []
        current = segments[0]

        for next_seg in segments[1:]:
            if current.category == next_seg.category:
                # Merge pages
                current = Segment(
                    category=current.category,
                    pages=sorted(set(current.pages + next_seg.pages)),
                    confidence=current.confidence,
                )
            else:
                merged.append(current)
                current = next_seg

        merged.append(current)
        return merged

    def _merge_by_title(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge consecutive segments with the same document title."""
        if not results:
            return []

        merged = []
        current = results[0].copy()

        for next_doc in results[1:]:
            curr_data = current.get("extracted_data") or {}
            next_data = next_doc.get("extracted_data") or {}

            curr_title = curr_data.get("document_title") or current.get("category")
            next_title = next_data.get("document_title") or next_doc.get("category")

            if curr_title and curr_title == next_title:
                current["pages"] = sorted(set(current["pages"] + next_doc["pages"]))
            else:
                merged.append(current)
                current = next_doc.copy()

        merged.append(current)
        return merged


workflow = ProcessFileWorkflow(timeout=None)
