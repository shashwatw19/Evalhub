"""Storage package exports and factory."""

from __future__ import annotations

from typing import Tuple

from app.config.loader import StorageSettings
from app.storage.bigquery_store import BigQueryMetadataStore
from app.storage.gcs_store import GCSArtifactStore
from app.storage.interfaces import BlobStore, EvaluationMetadataStore
from app.storage.local_store import InMemoryMetadataStore, LocalBlobStore


def create_stores(settings: StorageSettings) -> Tuple[EvaluationMetadataStore, BlobStore]:
    """Instantiate configured storage backend ('local' for dev/tests or 'gcp' for BigQuery+GCS)."""
    if settings.backend == "gcp":
        if not settings.gcp_project_id or not settings.gcs_bucket:
            raise ValueError(
                "storage.gcp_project_id and storage.gcs_bucket are required when backend='gcp'."
            )
        meta = BigQueryMetadataStore(
            project_id=settings.gcp_project_id,
            dataset_id=settings.bigquery_dataset,
        )
        blobs = GCSArtifactStore(bucket_name=settings.gcs_bucket)
        return meta, blobs
    return InMemoryMetadataStore(), LocalBlobStore()


__all__ = [
    "BigQueryMetadataStore",
    "BlobStore",
    "EvaluationMetadataStore",
    "GCSArtifactStore",
    "InMemoryMetadataStore",
    "LocalBlobStore",
    "create_stores",
]
