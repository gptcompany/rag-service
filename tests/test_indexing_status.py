"""A job may claim ``indexed`` only when LightRAG's doc_status says ``processed``.

The fakes mirror the pinned libraries:
- lightrag-hku 1.4.9.10: ``ainsert`` swallows indexing errors and records them in
  doc_status (lightrag.py, ``DocStatus.FAILED`` + ``error_msg``); ``get_by_id``
  returns the raw dict or None; ``DocStatus`` is a ``str`` enum.
- raganything: ``parse_document`` returns the content list and its content-based
  ``doc_id``; ``insert_content_list`` indexes that list and returns None.
- LightRAG drops what ``index_done_callback`` returns: a failed save says False.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import threading
import time
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest


svc = importlib.import_module("scripts.raganything_service")

DOC_ID = "doc-content-based"
PAPER_ID = "paper:5388"
STORES = ("entities_vdb", "relationships_vdb", "chunks_vdb", "chunk_entity_relation_graph")


class DocStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class FakeDocStatusStorage:
    def __init__(self):
        self.records: dict[str, dict] = {}
        self.reads = 0

    async def get_by_id(self, doc_id):
        self.reads += 1
        return self.records.get(doc_id)


class FakeRag:
    def __init__(self, record, broken_parsers=(), delay=0.0, init_error=None):
        self.record = record
        self.broken_parsers = broken_parsers
        self.delay = delay
        self.init_error = init_error
        self.config = SimpleNamespace(parser=None)
        self.lightrag = None  # created lazily, as in the real library
        self.doc_status = FakeDocStatusStorage()
        self.processed: list[str] = []
        self.saves: dict[str, object] = {}  # what a store's save gives instead of True
        self.events: list[str] = []

    def _store(self, name):
        async def index_done_callback():
            self.events.append(name)
            outcome = self.saves.get(name, True)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return SimpleNamespace(index_done_callback=index_done_callback)

    async def _ensure_lightrag_initialized(self):
        if self.init_error:
            return {"success": False, "error": self.init_error}
        stores = {name: self._store(name) for name in STORES}
        self.lightrag = SimpleNamespace(doc_status=self.doc_status, **stores)
        return {"success": True}

    async def parse_document(self, file_path, output_dir=None, parse_method=None, display_stats=None):
        assert self.lightrag is not None, "the parse cache exists only after initialization"
        if self.config.parser in self.broken_parsers:
            raise RuntimeError(f"{self.config.parser} broken")
        (Path(output_dir) / "paper.md").write_text("# parsed")
        return [{"type": "text", "text": "parsed"}], DOC_ID

    async def insert_content_list(self, content_list, file_path="", doc_id=None, **_kwargs):
        await asyncio.sleep(self.delay)
        self.processed.append(doc_id)
        if self.record is not None:
            self.doc_status.records[doc_id] = self.record

    async def process_document_complete(self, file_path, output_dir=None, doc_id=None, **_kwargs):
        """Parses again before inserting: not for use under the service's lock."""
        content, content_doc_id = await self.parse_document(file_path, output_dir)
        await self.insert_content_list(content, file_path, doc_id=doc_id or content_doc_id)


@pytest.fixture
def run_job(tmp_path, monkeypatch):
    """Run one job end to end against a fake RAG; the hash store is a real one on disk."""
    pdf = tmp_path / "paper-5388.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    store = svc.PDFHashStore(str(tmp_path / "kb" / "processed_pdfs.json"))
    breaker = svc.CircuitBreaker()
    monkeypatch.setattr(svc, "OUTPUT_BASE", str(tmp_path / "out"))
    monkeypatch.setattr(svc, "_HOST_PATH_PREFIX", "")
    monkeypatch.setattr(svc, "circuit_breaker", breaker)
    monkeypatch.setattr(svc, "get_hash_store", lambda: store)
    monkeypatch.setattr(svc, "select_parser", lambda _path: "mineru")

    def run(rag, existing=None):
        monkeypatch.setattr(svc, "get_rag_instance", lambda: rag)
        pdf_hash = store.get_pdf_hash(str(pdf))
        if existing is not None:
            store.hashes[pdf_hash] = existing
        job = svc.Job(job_id="job1", paper_id=PAPER_ID, pdf_path=str(pdf))
        svc.AsyncJobQueue(max_workers=1)._process_job(job)
        return job, store.hashes.get(pdf_hash)

    run.store = store
    run.breaker = breaker
    return run


def _hash_entry(**extra):
    return {"paper_id": "paper:old", "output_dir": "/old", "parser": "docling", **extra}


# --- Characterization: behaviour that must survive the fix -------------------


def test_processed_document_is_indexed_and_marked(run_job):
    job, entry = run_job(FakeRag({"status": DocStatus.PROCESSED}))

    assert job.status is svc.JobStatus.COMPLETED
    assert job.result["success"] is True
    assert job.result["indexed"] is True
    assert job.result["markdown_length"] == len("# parsed")
    assert entry["paper_id"] == PAPER_ID
    assert entry["parser"] == "mineru"


def test_broken_parser_falls_back_to_docling(run_job):
    job, entry = run_job(FakeRag({"status": "processed"}, broken_parsers=("mineru",)))

    assert job.result["parser"] == "docling"
    assert entry["parser"] == "docling"


def test_all_parsers_broken_fails_the_job(run_job):
    job, entry = run_job(FakeRag({"status": "processed"}, broken_parsers=("mineru", "docling")))

    assert job.status is svc.JobStatus.FAILED
    assert job.error == "docling broken"
    assert entry is None


def test_initialization_failure_fails_the_job(run_job):
    job, entry = run_job(FakeRag({"status": "processed"}, init_error="no storage"))

    assert job.status is svc.JobStatus.FAILED
    assert job.error == "LightRAG initialization failed: no storage"
    assert entry is None


def test_timeout_after_markdown_is_salvaged_but_not_indexed(run_job, monkeypatch):
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 0.2)
    job, entry = run_job(FakeRag({"status": "processed"}, delay=1))

    assert job.result["salvaged"] is True
    assert job.result["indexed"] is False
    assert entry is None


def test_known_hash_with_processed_document_is_skipped(run_job):
    rag = FakeRag({"status": "processed"})
    rag.doc_status.records["doc-old"] = {"status": DocStatus.PROCESSED}
    job, _ = run_job(rag, existing=_hash_entry(doc_id="doc-old"))

    assert job.result["skipped"] is True
    assert job.result["indexed"] is True
    assert job.result["output_dir"] == "/old"
    assert rag.processed == []


# --- The service must tell the truth -----------------------------------------


@pytest.mark.parametrize(
    ("record", "status", "cause"),
    [
        (
            {"status": DocStatus.FAILED, "error_msg": "'list' object has no attribute 'size'"},
            "failed",
            "'list' object has no attribute 'size'",
        ),
        ({"status": "failed", "error_msg": "Worker execution timeout"}, "failed", "Worker execution timeout"),
        ({"status": DocStatus.PENDING}, "pending", "no error recorded"),
        ({"status": DocStatus.PROCESSING, "error_msg": ""}, "processing", "no error recorded"),
        (None, "absent", "no doc_status record"),
    ],
)
def test_unindexed_document_fails_the_job_and_is_not_marked(run_job, capsys, monkeypatch, record, status, cause):
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 0.5)  # no status is waited for: one read decides
    rag = FakeRag(record)
    job, entry = run_job(rag)

    assert job.status is svc.JobStatus.FAILED
    assert job.result is None
    assert f"status={status}" in job.error
    assert cause in job.error
    assert "job budget" not in job.error
    assert rag.doc_status.reads == 1
    assert entry is None
    assert not Path(run_job.store.db_path).exists()
    assert run_job.breaker.get_status()["recent_failures"] == 1
    # Indexing failed, not parsing: a second parser would only add a duplicate document.
    assert len(rag.processed) == 1
    log = [line for line in capsys.readouterr().out.splitlines() if "ERROR" in line]
    assert len(log) == 1
    for expected in (PAPER_ID, DOC_ID, f"status={status}", cause):
        assert expected in log[0]


def test_marked_hash_records_the_verified_document(run_job):
    _, entry = run_job(FakeRag({"status": "processed"}))

    assert entry["doc_id"] == DOC_ID
    on_disk = json.loads(Path(run_job.store.db_path).read_text())
    assert [item["doc_id"] for item in on_disk.values()] == [DOC_ID]


@pytest.mark.parametrize(
    ("existing", "old_record"),
    [
        (_hash_entry(doc_id="doc-old"), {"status": "failed", "error_msg": "boom"}),
        (_hash_entry(doc_id="doc-old"), None),
        (_hash_entry(), None),  # entries written before doc_id was recorded
    ],
    ids=["failed", "absent", "legacy"],
)
def test_known_hash_without_processed_document_is_reprocessed(run_job, existing, old_record):
    rag = FakeRag({"status": "processed"})
    if old_record is not None:
        rag.doc_status.records["doc-old"] = old_record
    job, entry = run_job(rag, existing=existing)

    assert "skipped" not in job.result
    assert job.result["indexed"] is True
    assert rag.processed == [DOC_ID]
    assert entry["doc_id"] == DOC_ID


def test_known_hash_still_failing_never_claims_indexed(run_job):
    job, _ = run_job(FakeRag({"status": "failed", "error_msg": "boom"}), existing=_hash_entry())

    assert job.status is svc.JobStatus.FAILED
    assert job.result is None
    assert "boom" in job.error


@pytest.mark.parametrize(
    ("store", "outcome", "cause"),
    [
        ("chunks_vdb", False, "chunks_vdb=False"),
        ("chunk_entity_relation_graph", False, "chunk_entity_relation_graph=False"),
        ("entities_vdb", OSError("disk full"), "disk full"),
        ("relationships_vdb", None, "relationships_vdb=None"),  # only True confirms a save
    ],
    ids=["vector", "graph", "raises", "not-true"],
)
def test_unconfirmed_save_fails_the_job_and_is_not_marked(run_job, capsys, store, outcome, cause):
    rag = FakeRag({"status": "processed"})
    rag.saves[store] = outcome
    job, entry = run_job(rag)

    assert job.status is svc.JobStatus.FAILED
    assert job.result is None
    assert cause in job.error and DOC_ID in job.error
    assert entry is None
    assert not Path(run_job.store.db_path).exists()
    assert rag.events == list(STORES)  # every store is asked, also after a failure
    assert len([line for line in capsys.readouterr().out.splitlines() if "ERROR" in line]) == 1


# --- Shared pipeline and job budget ------------------------------------------


def _wait_until(condition):
    give_up = time.monotonic() + 5  # bounds a broken run of this test, never the service
    while not condition() and time.monotonic() < give_up:
        time.sleep(0.01)
    return condition()


class PipelineRag(FakeRag):
    """Indexing that can be held or blocked, to watch who writes when."""

    def __init__(self):
        super().__init__({"status": "processed"})
        self.inits, self.parsed, self.indexing = 0, [], []
        self.held, self.blocked, self.release = set(), set(), threading.Event()
        self.doc_status.get_by_id = self._get_status

    async def _hang_while(self, key, keys):
        while key in keys and not self.release.is_set():
            await asyncio.sleep(0.01)

    async def _get_status(self, doc_id):
        if doc_id == "doc-old" or doc_id in self.indexing:  # an old entry, or a read after indexing
            await self._hang_while(doc_id, self.blocked)
        return self.doc_status.records.get(doc_id)

    async def _ensure_lightrag_initialized(self):
        self.inits += 1
        await self._hang_while("init", self.blocked)
        return await super()._ensure_lightrag_initialized()

    async def parse_document(self, file_path, output_dir=None, **_kwargs):
        (Path(output_dir) / "paper.md").write_text("# parsed")
        self.parsed.append(f"doc-{Path(file_path).stem}")
        return [], self.parsed[-1]

    async def insert_content_list(self, content_list, file_path="", doc_id=None, **_kwargs):
        self.indexing.append(doc_id)
        self.events.append(doc_id)
        await self._hang_while(doc_id, self.held)
        self.doc_status.records[doc_id] = {"status": "processed"}


@pytest.fixture
def pipeline(run_job, tmp_path, monkeypatch):
    """A real two-worker job queue over PipelineRag."""
    rag, queue = PipelineRag(), svc.AsyncJobQueue(max_workers=2)
    monkeypatch.setattr(svc, "get_rag_instance", lambda: rag)

    def submit(name):
        (tmp_path / f"{name}.pdf").write_bytes(name.encode())
        return queue.submit_job(name, str(tmp_path / f"{name}.pdf"))

    def finished(job):
        return _wait_until(lambda: job in queue.job_history)

    yield SimpleNamespace(rag=rag, submit=submit, finished=finished, store=run_job.store)
    rag.release.set()
    queue.executor.shutdown(wait=True)


def test_expired_job_finishes_its_writes_before_the_next_one_writes(pipeline, monkeypatch):
    rag = pipeline.rag
    rag.held.add("doc-a")
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 0.5)
    a = pipeline.submit("a")
    assert _wait_until(lambda: "doc-a" in rag.indexing)
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 1)
    b = pipeline.submit("b")

    assert pipeline.finished(a) and a.result["indexed"] is False
    assert _wait_until(lambda: "doc-b" in rag.parsed)  # parsing does not wait for the index
    time.sleep(1.5)  # longer than b's whole budget: waiting for the index is not charged to it
    assert rag.indexing == ["doc-a"] and b.status is svc.JobStatus.PROCESSING
    rag.held.clear()

    assert pipeline.finished(b) and b.status is svc.JobStatus.COMPLETED
    assert b.result["indexed"] is True
    assert rag.events == ["doc-a", *STORES, "doc-b", *STORES]
    assert [entry["paper_id"] for entry in pipeline.store.hashes.values()] == ["b"]


def test_known_hash_is_not_judged_while_another_job_writes(pipeline):
    rag = pipeline.rag
    rag.doc_status.records["doc-old"] = {"status": "processed"}
    pipeline.store.hashes[hashlib.sha256(b"b").hexdigest()] = _hash_entry(doc_id="doc-old")
    rag.held.add("doc-a")
    a = pipeline.submit("a")
    assert _wait_until(lambda: "doc-a" in rag.indexing)
    b = pipeline.submit("b")
    time.sleep(0.2)
    assert b.status is svc.JobStatus.PROCESSING
    rag.held.clear()

    assert pipeline.finished(a) and pipeline.finished(b)
    assert b.result["skipped"] is True


def test_initialization_lock_serializes_and_is_freed_by_a_timeout(pipeline, monkeypatch):
    rag = pipeline.rag
    rag.blocked.add("init")
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 0.5)
    a = pipeline.submit("a")
    assert _wait_until(lambda: rag.inits == 1)
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 30)
    b = pipeline.submit("b")
    time.sleep(0.2)
    assert rag.inits == 1  # b waits for the shared initialization instead of starting another

    assert pipeline.finished(a) and "Processing timeout" in a.error
    assert _wait_until(lambda: rag.inits == 2)  # a's timeout released the lock
    rag.blocked.clear()
    assert pipeline.finished(b) and b.status is svc.JobStatus.COMPLETED


@pytest.mark.parametrize(("blocked", "status"), [("doc-old", "failed"), ("doc-a", "completed")])
def test_blocked_doc_status_read_does_not_stop_the_job(pipeline, monkeypatch, blocked, status):
    if blocked == "doc-old":
        pipeline.store.hashes[hashlib.sha256(b"a").hexdigest()] = _hash_entry(doc_id="doc-old")
    pipeline.rag.blocked.add(blocked)
    monkeypatch.setattr(svc, "PROCESS_TIMEOUT", 0.3)
    job = pipeline.submit("a")

    assert pipeline.finished(job)
    assert job.status.value == status
    if status == "failed":
        assert "Processing timeout" in job.error
    else:  # the markdown is there: salvaged, never claimed as indexed
        assert job.result["salvaged"] is True and job.result["indexed"] is False
    assert all(entry["paper_id"] != "a" for entry in pipeline.store.hashes.values())
