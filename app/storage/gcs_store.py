"""Google Cloud Storage artifact and temporary staging store."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from google.cloud import storage

from app.models.dataset import HistoricalCaseRecord


class GCSArtifactStore:
    """Manages versioned skills/references and ephemeral staging objects in Cloud Storage."""

    def __init__(
        self,
        bucket_name: str,
        client: Optional[storage.Client] = None,
    ) -> None:
        if not bucket_name or not bucket_name.strip():
            raise ValueError("GCS bucket_name must not be blank.")
        self.bucket_name = bucket_name.strip()
        self.client = client or storage.Client()
        self._bucket = self.client.bucket(self.bucket_name)

    def _uri(self, object_name: str) -> str:
        return f"gs://{self.bucket_name}/{object_name}"

    @staticmethod
    def _parse_uri(gcs_uri: str) -> Tuple[str, str]:
        parsed = urlsplit(gcs_uri)
        if parsed.scheme != "gs" or not parsed.netloc or not parsed.path:
            raise ValueError(f"Invalid GCS URI: '{gcs_uri}'.")
        return parsed.netloc, parsed.path.lstrip("/")

    def upload_skill(
        self, skill_id: str, version: int, filename: str, raw_bytes: bytes
    ) -> Tuple[str, str]:
        safe_name = Path(filename or f"skill_v{version}.md").name
        obj_name = f"skills/{skill_id}/v{version}/{safe_name}"
        blob = self._bucket.blob(obj_name)
        blob.upload_from_string(raw_bytes, content_type="text/plain; charset=utf-8")
        return self._uri(obj_name), str(blob.generation)

    def upload_reference_dataset(
        self,
        dataset_id: str,
        version: int,
        records: List[HistoricalCaseRecord],
    ) -> Tuple[str, str]:
        obj_name = f"references/{dataset_id}/v{version}/records.json"
        payload = json.dumps(
            {rec.case_id: rec.model_dump(mode="json") for rec in records},
            ensure_ascii=False,
        ).encode("utf-8")
        blob = self._bucket.blob(obj_name)
        blob.upload_from_string(payload, content_type="application/json")
        return self._uri(obj_name), str(blob.generation)

    def read_reference_records(
        self,
        gcs_uri: str,
        gcs_generation: str,
        locators: List[str],
    ) -> Dict[str, HistoricalCaseRecord]:
        bucket_name, obj_name = self._parse_uri(gcs_uri)
        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(obj_name, generation=int(gcs_generation))
        raw = json.loads(blob.download_as_bytes().decode("utf-8"))
        out: Dict[str, HistoricalCaseRecord] = {}
        for loc in locators:
            if loc in raw:
                out[loc] = HistoricalCaseRecord.model_validate(raw[loc])
        return out

    def stage_test_file(self, run_id: str, filename: str, raw_bytes: bytes) -> str:
        safe_name = Path(filename or "tests.json").name
        obj_name = f"staging/{run_id}/{safe_name}"
        blob = self._bucket.blob(obj_name)
        blob.metadata = {"run_id": run_id, "ephemeral": "true"}
        blob.upload_from_string(raw_bytes, content_type="application/octet-stream")
        return self._uri(obj_name)

    def read_staged_tests(self, staging_ref: str) -> Tuple[str, bytes]:
        bucket_name, obj_name = self._parse_uri(staging_ref)
        blob = self.client.bucket(bucket_name).blob(obj_name)
        return Path(obj_name).name, blob.download_as_bytes()

    def delete_staging(self, staging_ref: str) -> None:
        if not staging_ref:
            return
        bucket_name, obj_name = self._parse_uri(staging_ref)
        blob = self.client.bucket(bucket_name).blob(obj_name)
        if blob.exists():
            blob.delete()

    def purge_expired_staging(self, ttl_seconds: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=ttl_seconds)
        deleted = 0
        for blob in self.client.list_blobs(self.bucket_name, prefix="staging/"):
            if blob.time_created and blob.time_created < cutoff:
                blob.delete()
                deleted += 1
        return deleted
