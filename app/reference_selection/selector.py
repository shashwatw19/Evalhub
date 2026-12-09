"""Bounded metadata-based historical reference selection with anti-leakage guards."""

from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

from app.models.dataset import EphemeralTestCase, HistoricalCaseRecord
from app.storage.interfaces import BlobStore, EvaluationMetadataStore


class ReferenceSelector:
    """
    Select bounded relevant historical examples for a test case.
    Enforces:
    - approved == True
    - reviewed_at < evaluation_cutoff and case_date <= evaluation_cutoff
    - exclusion of test_id itself and duplicate case IDs
    """

    def __init__(
        self,
        metadata_store: EvaluationMetadataStore,
        blob_store: BlobStore,
        max_examples: int = 3,
    ) -> None:
        self.metadata_store = metadata_store
        self.blob_store = blob_store
        self.max_examples = max_examples

    def select_for_test_case(
        self,
        test_case: EphemeralTestCase,
        reference_dataset_id: str | None,
        reference_dataset_version: int | None,
    ) -> Tuple[List[HistoricalCaseRecord], List[str]]:
        if not reference_dataset_id or not reference_dataset_version or self.max_examples <= 0:
            return [], []

        candidates = self.metadata_store.query_reference_cases(
            dataset_id=reference_dataset_id,
            dataset_version=reference_dataset_version,
            case_type=test_case.case_type,
            evaluation_cutoff=test_case.evaluation_cutoff,
            exclude_case_id=test_case.test_id,
            limit=self.max_examples * 2,
        )

        # Defense-in-depth anti-leakage & deduplication filter in memory
        eligible = []
        seen_ids = set()
        for meta in candidates:
            if not meta.approved:
                continue
            if meta.case_id == test_case.test_id or meta.case_id in seen_ids:
                continue
            if meta.reviewed_at >= test_case.evaluation_cutoff:
                continue
            if meta.case_date > test_case.evaluation_cutoff:
                continue
            seen_ids.add(meta.case_id)
            eligible.append(meta)
            if len(eligible) >= self.max_examples:
                break

        if not eligible:
            return [], []

        by_object = defaultdict(list)
        for meta in eligible:
            by_object[(meta.gcs_uri, meta.gcs_generation)].append(meta.record_locator)

        hydrated_by_id = {}
        for (uri, gen), locators in by_object.items():
            loaded = self.blob_store.read_reference_records(uri, gen, locators)
            hydrated_by_id.update(loaded)

        selected_records: List[HistoricalCaseRecord] = []
        selected_ids: List[str] = []
        for meta in eligible:
            record = hydrated_by_id.get(meta.record_locator)
            if record is not None:
                selected_records.append(record)
                selected_ids.append(record.case_id)

        return selected_records, selected_ids
