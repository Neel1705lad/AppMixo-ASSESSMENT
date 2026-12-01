"""Pinecone document index for Gemini embeddings and Kubernetes source metadata."""

import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Mapping

from langchain_core.documents import Document

from k8s_docs_qa.core.config import Settings, get_settings
from k8s_docs_qa.core.exceptions import EmbeddingError, StoreError
from k8s_docs_qa.embeddings.google_embedding_service import (
    GoogleEmbeddingService,
    get_embedding_service,
)

logger = logging.getLogger(__name__)

_SEARCH_FIELDS = [
    "text",
    "source_url",
    "title",
    "section",
    "heading_id",
    "anchor_url",
    "content_hash",
    "page_id",
    "chunk_index",
]
_MAX_METADATA_BYTES = 35 * 1024
_WRITE_VISIBILITY_TIMEOUT_SECONDS = 60


def _value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


class PineconeVectorStore:
    """Create and query the configured Pinecone serverless document index."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: GoogleEmbeddingService | None = None,
        client: Any = None,
        region_validator: Callable[[str, str], None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or get_embedding_service(self.settings)
        self._client = client
        self._index = None
        self._region_validator = region_validator or self._validate_cloud_region
        self.manifest_path = Path(self.settings.pinecone_manifest_path)

    @staticmethod
    def _validate_cloud_region(cloud: str, region: str) -> None:
        try:
            from pinecone import (
                AwsRegion,
                AzureRegion,
                CloudProvider,
                GcpRegion,
            )
        except ImportError as exc:
            raise StoreError("The pinecone package is required for vector storage") from exc

        region_types = {
            "aws": AwsRegion,
            "gcp": GcpRegion,
            "azure": AzureRegion,
        }
        try:
            CloudProvider(cloud)
            region_type = region_types[cloud]
            region_type(region)
        except (KeyError, ValueError, TypeError) as exc:
            raise StoreError(
                f"Unsupported Pinecone cloud/region: {cloud}/{region}"
            ) from exc

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.pinecone_api_key:
            raise StoreError("PINECONE_API_KEY is missing")

        try:
            from pinecone import Pinecone

            self._region_validator(self.settings.pinecone_cloud, self.settings.pinecone_region)
            self._client = Pinecone(api_key=self.settings.pinecone_api_key.get_secret_value())
        except StoreError:
            raise
        except ImportError as exc:
            raise StoreError("The pinecone package is required for vector storage") from exc
        except Exception as exc:
            raise StoreError(
                f"Failed to initialize Pinecone client ({type(exc).__name__})"
            ) from exc
        return self._client

    @staticmethod
    def _names(index_list: Any) -> set[str]:
        items = _value(index_list, "indexes", index_list)
        if hasattr(items, "names"):
            return set(items.names())
        return {
            str(name)
            for item in items
            if (name := _value(item, "name")) is not None
        }

    def _describe(self, client: Any) -> Any:
        try:
            return client.indexes.describe(self.settings.pinecone_index_name)
        except Exception as exc:
            raise StoreError(
                f"Failed to describe Pinecone index '{self.settings.pinecone_index_name}' "
                f"({type(exc).__name__})"
            ) from exc

    def _validate_index(self, description: Any) -> tuple[int, str, bool]:
        schema = _value(description, "schema", {})
        fields = _value(schema, "fields", {})
        dense_field = _value(fields, "embedding", {})
        dimension = _value(
            dense_field,
            "dimension",
            _value(description, "dimension"),
        )
        metric = _value(dense_field, "metric", _value(description, "metric"))
        if dimension is None or metric is None:
            raise StoreError("Pinecone did not return the index dimension and metric")

        actual_dimension = int(dimension)
        actual_metric = str(getattr(metric, "value", metric)).lower()
        if actual_dimension != self.settings.google_embedding_dimension:
            raise StoreError(
                f"Pinecone index dimension is {actual_dimension}; expected "
                f"{self.settings.google_embedding_dimension}. Set a new index name; "
                "the existing index was not modified."
            )
        if actual_metric != "cosine":
            raise StoreError(
                f"Pinecone index metric is {actual_metric}; expected cosine. "
                "Set a new index name; the existing index was not modified."
            )

        status = _value(description, "status", {})
        return actual_dimension, actual_metric, bool(_value(status, "ready", False))

    def _ensure_index(self) -> Any:
        if self._index is not None:
            return self._index
        client = self._get_client()
        names = self._names(client.indexes.list())
        index_name = self.settings.pinecone_index_name
        created = False

        if index_name not in names:
            self._region_validator(self.settings.pinecone_cloud, self.settings.pinecone_region)
            try:
                client.indexes.create(
                    name=index_name,
                    schema={
                        "fields": {
                            "embedding": {
                                "type": "dense_vector",
                                "dimension": self.settings.google_embedding_dimension,
                                "metric": "cosine",
                            }
                        }
                    },
                    deployment={
                        "deployment_type": "managed",
                        "cloud": self.settings.pinecone_cloud,
                        "region": self.settings.pinecone_region,
                    },
                    timeout=120,
                )
                created = True
            except Exception as exc:
                # Another process may have created the index after the list call.
                if index_name not in self._names(client.indexes.list()):
                    raise StoreError(
                        f"Failed to create Pinecone index '{index_name}' "
                        f"({type(exc).__name__})"
                    ) from exc
                created = True

        deadline = time.monotonic() + 120
        while True:
            try:
                description = self._describe(client)
                break
            except StoreError:
                if not created or time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        dimension, metric, ready = self._validate_index(description)
        while not ready and time.monotonic() < deadline:
            time.sleep(1)
            description = self._describe(client)
            dimension, metric, ready = self._validate_index(description)
        if not ready:
            raise StoreError(f"Pinecone index '{index_name}' did not become ready")

        self._index = client.index(name=index_name)
        logger.info(
            "Connected to Pinecone index '%s' (%s dimensions, %s)",
            index_name,
            dimension,
            metric,
        )
        return self._index

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"pages": {}}
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), dict):
                raise ValueError("manifest must contain a pages object")
            return manifest
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise StoreError(f"Failed to read Pinecone index manifest: {exc}") from exc

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.manifest_path.with_suffix(
            self.manifest_path.suffix + ".tmp"
        )
        try:
            temporary_path.write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(self.manifest_path)
        except OSError as exc:
            raise StoreError(f"Failed to save Pinecone index manifest: {exc}") from exc

    def _wait_for_document_ids(
        self,
        index: Any,
        document_ids: list[str],
        should_exist: bool,
    ) -> None:
        if not document_ids:
            return

        wanted = set(document_ids)
        deadline = time.monotonic() + _WRITE_VISIBILITY_TIMEOUT_SECONDS
        while True:
            found = self._fetch_document_ids(index, document_ids)
            if (wanted.issubset(found) if should_exist else wanted.isdisjoint(found)):
                return
            if time.monotonic() >= deadline:
                state = "appear" if should_exist else "be deleted"
                raise StoreError(
                    f"Pinecone documents did not {state} within "
                    f"{_WRITE_VISIBILITY_TIMEOUT_SECONDS} seconds"
                )
            time.sleep(1)

    def _fetch_document_ids(self, index: Any, document_ids: list[str]) -> set[str]:
        found: set[str] = set()
        batch_size = max(1, self.settings.pinecone_batch_size)
        try:
            for start in range(0, len(document_ids), batch_size):
                response = index.documents.fetch(
                    namespace=self.settings.pinecone_namespace,
                    ids=document_ids[start : start + batch_size],
                    include_fields=["text"],
                )
                documents = _value(response, "documents", {}) or {}
                found.update(str(document_id) for document_id in documents)
        except Exception as exc:
            raise StoreError(
                f"Failed to verify Pinecone document writes ({type(exc).__name__})"
            ) from exc
        return found

    def get_page_fingerprint(self, page_id: str) -> str | None:
        entry = self._load_manifest()["pages"].get(page_id)
        if not entry:
            return None
        chunk_ids = entry.get("chunk_ids", [])
        if chunk_ids:
            existing_ids = self._fetch_document_ids(self._ensure_index(), chunk_ids)
            if not set(chunk_ids).issubset(existing_ids):
                return None
        elif not entry.get("fingerprint"):
            return None
        return entry.get("fingerprint")

    def list_indexed_urls(self) -> list[str]:
        return [
            entry["url"]
            for entry in self._load_manifest()["pages"].values()
            if entry.get("url")
        ]

    def get_index_stats(self) -> dict[str, Any]:
        index = self._ensure_index()
        client = self._get_client()
        description = self._describe(client)
        dimension, metric, ready = self._validate_index(description)
        try:
            stats = index.describe_index_stats()
            namespaces = _value(stats, "namespaces", {}) or {}
            namespace_stats = _value(namespaces, self.settings.pinecone_namespace, {})
            vector_count = _value(namespace_stats, "vector_count", 0) or 0
            total_vector_count = _value(stats, "total_vector_count", 0) or 0
        except Exception as exc:
            raise StoreError(
                f"Failed to read Pinecone index statistics ({type(exc).__name__})"
            ) from exc

        return {
            "index_name": self.settings.pinecone_index_name,
            "namespace": self.settings.pinecone_namespace,
            "vector_count": int(vector_count),
            "total_vector_count": int(total_vector_count),
            "dimension": dimension,
            "metric": metric,
            "ready": ready,
            "embedding_model": self.settings.google_embedding_model,
        }

    def health_check(self) -> dict[str, Any]:
        return self.get_index_stats()

    def count(self) -> int:
        stats = self.get_index_stats()
        vector_count = int(stats["vector_count"])
        if vector_count:
            return vector_count

        manifest_ids = {
            chunk_id
            for page in self._load_manifest()["pages"].values()
            for chunk_id in page.get("chunk_ids", [])
        }
        if not manifest_ids:
            return 0
        existing_ids = self._fetch_document_ids(
            self._ensure_index(),
            sorted(manifest_ids),
        )
        return len(existing_ids)

    def upsert_page_chunks(
        self,
        page_id: str,
        normalized_url: str,
        chunks: list[Document],
        fingerprint: str,
    ) -> None:
        if not chunks:
            manifest = self._load_manifest()
            previous = manifest["pages"].get(page_id, {})
            previous_ids = previous.get("chunk_ids", [])
            if previous_ids:
                try:
                    index = self._ensure_index()
                    index.documents.delete(
                        namespace=self.settings.pinecone_namespace,
                        ids=previous_ids,
                    )
                    self._wait_for_document_ids(index, previous_ids, should_exist=False)
                except Exception as exc:
                    if isinstance(exc, StoreError):
                        raise
                    raise StoreError(
                        f"Failed to remove obsolete Pinecone chunks for page {page_id} "
                        f"({type(exc).__name__})"
                    ) from exc
            manifest["pages"][page_id] = {
                "url": normalized_url,
                "fingerprint": fingerprint,
                "chunk_ids": [],
            }
            self._save_manifest(manifest)
            return

        texts = [document.page_content for document in chunks]
        titles = [str(document.metadata.get("title", "")) for document in chunks]
        vectors = self.embedding_service.embed_documents(texts, titles=titles)
        if len(vectors) != len(chunks):
            raise StoreError(
                f"Embedding count mismatch: expected {len(chunks)}, received {len(vectors)}"
            )

        records: list[dict[str, Any]] = []
        for document, vector in zip(chunks, vectors):
            if len(vector) != self.settings.google_embedding_dimension:
                raise StoreError(
                    f"Embedding dimension mismatch for {document.metadata.get('chunk_id')}: "
                    f"expected {self.settings.google_embedding_dimension}, received {len(vector)}"
                )
            metadata = document.metadata
            heading_id = str(metadata.get("heading_id") or "")
            clean_url = normalized_url.rstrip("/") + "/"
            anchor_url = (
                f"{clean_url}#{heading_id}"
                if heading_id and heading_id != "overview"
                else clean_url
            )
            record = {
                "_id": str(metadata["chunk_id"]),
                "embedding": vector,
                "text": document.page_content,
                "source_url": normalized_url,
                "title": titles[len(records)],
                "section": str(metadata.get("section", "General")),
                "heading_id": heading_id,
                "anchor_url": str(metadata.get("anchor_url") or anchor_url),
                "content_hash": str(metadata.get("content_hash", "")),
                "page_id": page_id,
                "fingerprint": fingerprint,
                "chunk_index": int(metadata.get("chunk_index", len(records))),
            }
            metadata_bytes = len(
                json.dumps(
                    {
                        key: value
                        for key, value in record.items()
                        if key not in {"_id", "embedding"}
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            if metadata_bytes > _MAX_METADATA_BYTES:
                raise StoreError(
                    f"Chunk {record['_id']} exceeds Pinecone's supported metadata size"
                )
            records.append(record)

        index = self._ensure_index()
        manifest = self._load_manifest()
        previous_ids = set(manifest["pages"].get(page_id, {}).get("chunk_ids", []))
        try:
            response = index.documents.batch_upsert(
                namespace=self.settings.pinecone_namespace,
                documents=records,
                batch_size=self.settings.pinecone_batch_size,
                max_concurrency=2,
                total_timeout=600,
            )
            response_result = _value(response, "result", response)
            errors = _value(response_result, "errors", []) or []
            failed_items = _value(response_result, "failed_items", []) or []
            if errors or failed_items:
                raise StoreError(
                    f"Pinecone batch upsert failed for {len(failed_items)} documents "
                    f"across {len(errors)} batches"
                )
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(
                f"Pinecone upsert failed ({type(exc).__name__})"
            ) from exc

        new_ids = {record["_id"] for record in records}
        self._wait_for_document_ids(index, sorted(new_ids), should_exist=True)
        obsolete_ids = sorted(previous_ids - new_ids)
        if obsolete_ids:
            try:
                index.documents.delete(
                    namespace=self.settings.pinecone_namespace,
                    ids=obsolete_ids,
                )
                self._wait_for_document_ids(index, obsolete_ids, should_exist=False)
            except Exception as exc:
                if isinstance(exc, StoreError):
                    raise
                raise StoreError(
                    f"Pinecone accepted the replacement chunks but failed to delete "
                    f"obsolete chunks ({type(exc).__name__})"
                ) from exc

        manifest["pages"][page_id] = {
            "url": normalized_url,
            "fingerprint": fingerprint,
            "chunk_ids": sorted(new_ids),
        }
        self._save_manifest(manifest)

    def delete_page_chunks(self, page_id: str) -> None:
        manifest = self._load_manifest()
        page = manifest["pages"].get(page_id)
        if not page:
            return
        chunk_ids = page.get("chunk_ids", [])
        if chunk_ids:
            try:
                index = self._ensure_index()
                index.documents.delete(
                    namespace=self.settings.pinecone_namespace,
                    ids=chunk_ids,
                )
                self._wait_for_document_ids(index, chunk_ids, should_exist=False)
            except Exception as exc:
                if isinstance(exc, StoreError):
                    raise
                raise StoreError(
                    f"Failed to delete Pinecone vectors for page {page_id} "
                    f"({type(exc).__name__})"
                ) from exc
        del manifest["pages"][page_id]
        self._save_manifest(manifest)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        if k <= 0:
            return []
        embedding_started = time.perf_counter()
        try:
            query_vector = self.embedding_service.embed_query(query)
        except EmbeddingError as exc:
            logger.error(
                "Failed to embed Pinecone query",
                extra={
                    "embedding_duration_ms": round(
                        (time.perf_counter() - embedding_started) * 1000, 2
                    ),
                    "embedding_model": self.settings.google_embedding_model,
                },
            )
            raise StoreError("Failed to create a query embedding") from exc
        embedding_duration_ms = round((time.perf_counter() - embedding_started) * 1000, 2)
        if len(query_vector) != self.settings.google_embedding_dimension:
            raise StoreError(
                f"Query embedding dimension mismatch: expected "
                f"{self.settings.google_embedding_dimension}, received {len(query_vector)}"
            )
        logger.info(
            "Pinecone query embedding created",
            extra={
                "embedding_duration_ms": embedding_duration_ms,
                "embedding_model": self.settings.google_embedding_model,
                "embedding_dimension": len(query_vector),
            },
        )

        search_started = time.perf_counter()
        try:
            response = self._ensure_index().documents.search(
                namespace=self.settings.pinecone_namespace,
                top_k=k,
                score_by=[
                    {
                        "type": "dense_vector",
                        "field": "embedding",
                        "values": query_vector,
                    }
                ],
                include_fields=_SEARCH_FIELDS,
                filter=metadata_filter,
            )
        except Exception as exc:
            logger.error(
                "Pinecone similarity search failed",
                exc_info=(type(exc), exc, exc.__traceback__),
                extra={
                    "pinecone_search_duration_ms": round(
                        (time.perf_counter() - search_started) * 1000, 2
                    ),
                    "pinecone_index": self.settings.pinecone_index_name,
                    "pinecone_namespace": self.settings.pinecone_namespace,
                },
            )
            raise StoreError(
                f"Pinecone similarity search failed ({type(exc).__name__})"
            ) from exc

        results: list[tuple[Document, float]] = []
        result = _value(response, "result", response)
        matches = _value(result, "hits", _value(result, "matches", [])) or []
        for match in matches:
            fields = _value(match, "fields", {}) or {}

            def field(name: str, default: Any = None) -> Any:
                return _value(match, name, _value(fields, name, default))

            metadata = {
                "chunk_id": field("id", field("_id", "")),
                "url": field("source_url", ""),
                "title": field("title", ""),
                "section": field("section", ""),
                "heading_id": field("heading_id", ""),
                "anchor_url": field("anchor_url", ""),
                "content_hash": field("content_hash", ""),
                "page_id": field("page_id", ""),
                "chunk_index": field("chunk_index", 0),
            }
            results.append(
                (
                    Document(page_content=field("text", ""), metadata=metadata),
                    float(field("score", field("_score", 0.0))),
                )
            )
        logger.info(
            "Pinecone similarity search completed",
            extra={
                "pinecone_search_duration_ms": round(
                    (time.perf_counter() - search_started) * 1000, 2
                ),
                "pinecone_index": self.settings.pinecone_index_name,
                "pinecone_namespace": self.settings.pinecone_namespace,
                "requested_top_k": k,
                "returned_results": len(results),
            },
        )
        return results

    def close(self) -> None:
        if self._index is not None and hasattr(self._index, "close"):
            self._index.close()


_pinecone_store_instance: PineconeVectorStore | None = None


def get_vector_store(settings: Settings | None = None) -> PineconeVectorStore:
    """Return the process-wide Pinecone store."""
    global _pinecone_store_instance
    if _pinecone_store_instance is None:
        _pinecone_store_instance = PineconeVectorStore(settings=settings)
    return _pinecone_store_instance
