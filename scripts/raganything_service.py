#!/usr/bin/env python3
"""
RAGanything HTTP service for n8n integration.
Full RAG capabilities: document processing + semantic query.

v3.3 - Async job processing + Smart features:
- Async job queue with webhook callbacks
- Background processing for long-running PDFs
- Job status polling endpoint
- Circuit breaker and rate limiting
- PDF hash deduplication (skip already processed)
- MinerU parser with docling fallback
"""

import os
import re
import sys
import json
import asyncio
import threading
import time
import uuid
import hashlib
import hmac
import socket
import ipaddress
import requests
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import urlsplit

from collections import deque, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# Prefer the installed raganything package by default. The local checkout can be
# re-enabled explicitly for development, but forcing it in production caused the
# service to diverge from the venv-tested package behavior.
_USE_LOCAL_RAGANYTHING = os.getenv("RAGANYTHING_LOCAL_SOURCE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
if _USE_LOCAL_RAGANYTHING:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "raganything"))


def _read_text_file(path: str) -> Optional[str]:
    """Read a small text file and strip it. Returns None when unreadable."""
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _detect_cgroup_cpu_limit() -> tuple[Optional[int], str]:
    """Return CPU limit from cgroups as integer CPUs (if constrained)."""
    # cgroup v2
    cpu_max = _read_text_file("/sys/fs/cgroup/cpu.max")
    if cpu_max:
        try:
            quota_str, period_str = cpu_max.split()
            if quota_str != "max":
                quota = int(quota_str)
                period = int(period_str)
                if quota > 0 and period > 0:
                    return max(1, (quota + period - 1) // period), "cgroup-v2"
        except (ValueError, TypeError):
            print("[Config] WARNING: Invalid /sys/fs/cgroup/cpu.max; ignoring cgroup CPU quota")

    # cgroup v1
    for base in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
        quota_text = _read_text_file(f"{base}/cpu.cfs_quota_us")
        period_text = _read_text_file(f"{base}/cpu.cfs_period_us")
        if quota_text is None or period_text is None:
            continue
        try:
            quota = int(quota_text)
            period = int(period_text)
            if quota > 0 and period > 0:
                return max(1, (quota + period - 1) // period), "cgroup-v1"
        except (ValueError, TypeError):
            print(f"[Config] WARNING: Invalid cgroup v1 CPU quota files under {base}; ignoring")

    return None, "none"


def _detect_effective_cpu_capacity() -> dict:
    """Detect CPU capacity visible to this process (host/affinity/cgroup aware)."""
    host_cpu_count = os.cpu_count() or 1

    affinity_cpu_count = None
    try:
        affinity_cpu_count = len(os.sched_getaffinity(0))  # Linux
    except (AttributeError, OSError):
        affinity_cpu_count = None

    cgroup_cpu_limit, cgroup_source = _detect_cgroup_cpu_limit()

    candidates = [host_cpu_count]
    source_parts = ["cpu_count"]
    if affinity_cpu_count and affinity_cpu_count > 0:
        candidates.append(affinity_cpu_count)
        source_parts.append("affinity")
    if cgroup_cpu_limit and cgroup_cpu_limit > 0:
        candidates.append(cgroup_cpu_limit)
        source_parts.append(cgroup_source)

    effective_cpu_count = max(1, min(candidates))
    return {
        "host_cpu_count": host_cpu_count,
        "affinity_cpu_count": affinity_cpu_count,
        "cgroup_cpu_limit": cgroup_cpu_limit,
        "effective_cpu_count": effective_cpu_count,
        "effective_cpu_source": "+".join(source_parts),
    }


def _parse_optional_int_env(name: str, *, min_value: int) -> Optional[int]:
    """Parse an optional integer env var with bounds. Returns None when unset/invalid."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        print(f"[Config] WARNING: {name} must be an integer; got '{raw}'. Using auto value.")
        return None
    if value < min_value:
        print(f"[Config] WARNING: {name} must be >= {min_value}; got {value}. Using auto value.")
        return None
    return value


def _parse_optional_bool_env(name: str, *, default: bool) -> bool:
    """Parse optional boolean env var with forgiving values."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    print(f"[Config] WARNING: {name} must be a boolean; got '{raw}'. Using default={default}.")
    return default


def _auto_max_concurrent_jobs(effective_cpu_count: int) -> int:
    """Conservative default for CPU-heavy PDF parsing (MinerU on CPU)."""
    if effective_cpu_count <= 48:
        return 1
    if effective_cpu_count <= 96:
        return 2
    return min(4, max(3, effective_cpu_count // 48))


def _auto_queue_depth(max_concurrent_jobs: int) -> int:
    """Keep queue finite but useful for non-technical users."""
    return min(16, max(8, max_concurrent_jobs * 4))


def _auto_cpu_threads(effective_cpu_count: int, max_concurrent_jobs: int) -> int:
    """Conservative per-process thread budget for CPU-bound parsing/inference."""
    workers = max(1, max_concurrent_jobs)
    per_job_budget = max(1, effective_cpu_count // workers)
    if per_job_budget <= 4:
        return per_job_budget
    return min(16, max(4, per_job_budget))


def _auto_torch_interop_threads(cpu_threads: int) -> int:
    """Keep inter-op thread count low to reduce scheduling overhead."""
    if cpu_threads <= 8:
        return 1
    return 2


def _resolve_runtime_queue_tuning() -> dict:
    """Resolve queue tuning with env override > auto-discovery > fallback."""
    cpu_info = _detect_effective_cpu_capacity()
    effective_cpu_count = int(cpu_info["effective_cpu_count"])

    env_max_workers = _parse_optional_int_env("RAG_MAX_CONCURRENT_JOBS", min_value=1)
    if env_max_workers is not None:
        max_workers = env_max_workers
        max_workers_source = "env:RAG_MAX_CONCURRENT_JOBS"
    else:
        max_workers = _auto_max_concurrent_jobs(effective_cpu_count)
        max_workers_source = "auto:cpu-discovery"

    env_queue_depth = _parse_optional_int_env("RAG_MAX_QUEUE_DEPTH", min_value=0)
    if env_queue_depth is not None:
        queue_depth = env_queue_depth
        queue_depth_source = "env:RAG_MAX_QUEUE_DEPTH"
    else:
        queue_depth = _auto_queue_depth(max_workers)
        queue_depth_source = "auto:4x-workers"

    return {
        **cpu_info,
        "max_concurrent_jobs": max_workers,
        "max_concurrent_jobs_source": max_workers_source,
        "max_queue_depth": queue_depth,
        "max_queue_depth_source": queue_depth_source,
    }


def _apply_runtime_cpu_thread_tuning(runtime_queue_tuning: dict) -> dict:
    """Apply conservative CPU thread env defaults unless user already set them."""
    enabled = _parse_optional_bool_env("RAG_AUTO_CPU_THREAD_TUNING", default=True)
    if not enabled:
        return {
            "enabled": False,
            "source": "env:RAG_AUTO_CPU_THREAD_TUNING=false",
            "recommended_threads": None,
            "recommended_torch_interop_threads": None,
            "applied_env": {},
            "preserved_env": {},
        }

    effective_cpu_count = int(runtime_queue_tuning["effective_cpu_count"])
    max_workers = int(runtime_queue_tuning["max_concurrent_jobs"])
    cpu_threads = _auto_cpu_threads(effective_cpu_count, max_workers)
    torch_interop_threads = _auto_torch_interop_threads(cpu_threads)

    # Only fill defaults when the user/deployment has not already configured them.
    desired = {
        "OMP_NUM_THREADS": str(cpu_threads),
        "OMP_DYNAMIC": "FALSE",
        "OMP_WAIT_POLICY": "PASSIVE",
        "MKL_NUM_THREADS": str(cpu_threads),
        "MKL_DYNAMIC": "FALSE",
        "OPENBLAS_NUM_THREADS": str(cpu_threads),
        "NUMEXPR_NUM_THREADS": str(cpu_threads),
        "TORCH_NUM_THREADS": str(cpu_threads),
        "TORCH_NUM_INTEROP_THREADS": str(torch_interop_threads),
        "TOKENIZERS_PARALLELISM": "false",
    }
    applied_env: dict[str, str] = {}
    preserved_env: dict[str, str] = {}
    for key, value in desired.items():
        existing = os.getenv(key)
        if existing is None or existing == "":
            os.environ[key] = value
            applied_env[key] = value
        else:
            preserved_env[key] = existing

    return {
        "enabled": True,
        "source": "auto-defaults-if-unset",
        "recommended_threads": cpu_threads,
        "recommended_torch_interop_threads": torch_interop_threads,
        "applied_env": applied_env,
        "preserved_env": preserved_env,
    }

# Configuration
HOST = os.getenv("RAG_HOST", "0.0.0.0")
PORT = int(os.getenv("RAG_PORT", "8767"))
_SERVICE_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = os.getenv("RAG_OUTPUT_BASE", str(_SERVICE_ROOT / "data" / "extracted"))
RAG_STORAGE = os.getenv("RAG_STORAGE_DIR", str(_SERVICE_ROOT / "data" / "rag_knowledge_base"))
PROCESS_TIMEOUT = 14400  # 4 hours (MinerU on CPU is very slow)
RUNTIME_QUEUE_TUNING = _resolve_runtime_queue_tuning()
RUNTIME_CPU_THREAD_TUNING = _apply_runtime_cpu_thread_tuning(RUNTIME_QUEUE_TUNING)
RUNTIME_TUNING = {
    **RUNTIME_QUEUE_TUNING,
    "cpu_thread_tuning": RUNTIME_CPU_THREAD_TUNING,
}
MAX_CONCURRENT_JOBS = int(RUNTIME_QUEUE_TUNING["max_concurrent_jobs"])
MAX_QUEUE_DEPTH = int(RUNTIME_QUEUE_TUNING["max_queue_depth"])
MAX_JOB_HISTORY = 100  # Keep last N completed jobs

# API Keys (optional - fallback to local if not available)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Embedding model config (local)
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
EMBEDDING_DIM = int(os.getenv("RAG_EMBEDDING_DIM", "1024"))

# LLM config
OPENAI_MODEL = os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "qwen3:8b")

# Vision processing (expensive - uses GPT-4o)
# Set to False to skip image analysis and save API costs
ENABLE_VISION = os.getenv("RAG_ENABLE_VISION", "false").lower() == "true"

# Rerank config (local model - free, improves query quality)
ENABLE_RERANK = os.getenv("RAG_ENABLE_RERANK", "true").lower() == "true"
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# Parser config (MinerU primary, docling fallback)
PARSER_PAGE_THRESHOLD = int(os.getenv("RAG_PARSER_THRESHOLD", "15"))  # Pages
DEFAULT_PARSER = os.getenv("RAG_DEFAULT_PARSER", "mineru")

# Path mapping: host ↔ container translation (for Docker/container deployments)
# Set RAG_HOST_PATH_PREFIX and RAG_CONTAINER_PATH_PREFIX to enable path translation.
# Set RAG_PATH_MAPPINGS for multiple mappings: "container_prefix:host_prefix,..."
_HOST_PATH_PREFIX = os.getenv("RAG_HOST_PATH_PREFIX", "")
_CONTAINER_PATH_PREFIX = os.getenv("RAG_CONTAINER_PATH_PREFIX", "/workspace/")
_PATH_MAPPINGS = os.getenv("RAG_PATH_MAPPINGS", "")  # e.g. "/workspace/data/:/srv/data/,/workspace/alt/:/mnt/alt/"
_ALLOWED_PDF_ROOTS_RAW = os.getenv("RAG_ALLOWED_PDF_ROOTS", "")
ALLOW_UNSAFE_PDF_PATHS = os.getenv("RAG_ALLOW_UNSAFE_PDF_PATHS", "false").lower() == "true"
MAX_REQUEST_BODY_BYTES = int(os.getenv("RAG_MAX_REQUEST_BODY_BYTES", "1048576"))  # 1 MiB
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RAG_RATE_LIMIT_WINDOW_SEC", "60"))
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RAG_RATE_LIMIT_MAX_REQUESTS", "120"))
TRUST_PROXY_HEADERS = os.getenv("RAG_TRUST_PROXY_HEADERS", "false").lower() == "true"
try:
    TRUSTED_PROXY_HOPS = max(1, int(os.getenv("RAG_TRUSTED_PROXY_HOPS", "1")))
except ValueError:
    TRUSTED_PROXY_HOPS = 1
    print("[Config] WARNING: Invalid RAG_TRUSTED_PROXY_HOPS; using 1")
SERVICE_API_KEY = os.getenv("RAG_API_KEY", "").strip()
_AUTH_EXEMPT_PATHS_RAW = os.getenv("RAG_AUTH_EXEMPT_PATHS", "/health,/status")
AUTH_EXEMPT_PATHS = tuple(p.strip() for p in _AUTH_EXEMPT_PATHS_RAW.split(",") if p.strip())
ALLOW_PRIVATE_WEBHOOK_HOSTS = os.getenv("RAG_ALLOW_PRIVATE_WEBHOOK_HOSTS", "false").lower() == "true"
_ALLOWED_WEBHOOK_HOSTS_RAW = os.getenv("RAG_ALLOWED_WEBHOOK_HOSTS", "")
ALLOWED_WEBHOOK_HOSTS = tuple(h.strip().lower() for h in _ALLOWED_WEBHOOK_HOSTS_RAW.split(",") if h.strip())
for _wh_pattern in ALLOWED_WEBHOOK_HOSTS:
    if not _wh_pattern.startswith(".") and "." not in _wh_pattern:
        print(f"[Config] WARNING: RAG_ALLOWED_WEBHOOK_HOSTS pattern '{_wh_pattern}' has no dot — use '.{_wh_pattern}' for suffix matching")

# PDF hash deduplication storage
PDF_HASH_DB = os.path.join(RAG_STORAGE, "processed_pdfs.json")


def _build_allowed_pdf_roots() -> tuple[Path, ...]:
    """Build canonical allowlist for incoming PDF paths."""
    configured_roots: list[str] = []

    if _ALLOWED_PDF_ROOTS_RAW.strip():
        configured_roots.extend(p.strip() for p in _ALLOWED_PDF_ROOTS_RAW.split(",") if p.strip())
    else:
        # Default allowlist derived from other configs
        if _HOST_PATH_PREFIX:
            configured_roots.append(_HOST_PATH_PREFIX)
        for mapping in _PATH_MAPPINGS.split(","):
            if ":" not in mapping:
                continue
            _, host_pfx = mapping.split(":", 1)
            host_pfx = host_pfx.strip()
            if host_pfx:
                configured_roots.append(host_pfx)
        configured_roots.append(str(_SERVICE_ROOT / "data"))
        
        print(f"[Config] INFO: No RAG_ALLOWED_PDF_ROOTS set. Derived default allowlist: {', '.join(configured_roots)}")

    roots: list[Path] = []
    seen: set[str] = set()
    for raw_root in configured_roots:
        try:
            root = Path(raw_root).expanduser().resolve(strict=False)
        except Exception:
            continue
        root_key = str(root)
        if root_key in seen:
            continue
        seen.add(root_key)
        roots.append(root)
    return tuple(roots)


ALLOWED_PDF_ROOTS = _build_allowed_pdf_roots()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def translate_container_to_host_path(pdf_path: str) -> str:
    """Translate container paths to host paths using configured mappings."""
    mapped_path = pdf_path

    if mapped_path.startswith(_CONTAINER_PATH_PREFIX) and _PATH_MAPPINGS:
        for mapping in _PATH_MAPPINGS.split(","):
            if ":" not in mapping:
                continue
            container_pfx, host_pfx = mapping.split(":", 1)
            container_pfx = container_pfx.strip()
            host_pfx = host_pfx.strip()
            if container_pfx and mapped_path.startswith(container_pfx):
                return mapped_path.replace(container_pfx, host_pfx, 1)

    if mapped_path.startswith(_CONTAINER_PATH_PREFIX) and _HOST_PATH_PREFIX:
        return mapped_path.replace(_CONTAINER_PATH_PREFIX, _HOST_PATH_PREFIX, 1)

    return mapped_path


def _extract_api_key(headers) -> Optional[str]:
    """Extract API key from X-API-Key or Authorization: Bearer."""
    def clean(val: str) -> str:
        # Strip and remove control/non-printable characters
        return "".join(c for c in val.strip() if c.isprintable()).strip()

    api_key = clean(headers.get("X-API-Key", ""))
    if api_key:
        return api_key

    auth_header = clean(headers.get("Authorization", ""))
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token

    return None


def _extract_client_ip_from_xff(x_forwarded_for: str, trusted_hops: int = 1) -> Optional[str]:
    """Extract the client/peer IP from XFF using trusted-proxy hop count.

    We assume trusted proxies append entries to the right. The selected IP is the
    Nth address from the right, where N = trusted_hops.
    """
    parts = [part.strip() for part in x_forwarded_for.split(",") if part.strip()]
    if not parts:
        return None
    hops = max(1, trusted_hops)
    if len(parts) < hops:
        return parts[0]
    return parts[-hops]


def _host_allowed_by_pattern(hostname: str, allowed_patterns: tuple[str, ...]) -> bool:
    host = hostname.lower()
    for pattern in allowed_patterns:
        if pattern.startswith("."):
            if host.endswith(pattern):
                return True
        elif host == pattern:
            return True
    return False


def _is_public_ip(ip_text: str) -> bool:
    """Return True if IP is globally routable."""
    try:
        return ipaddress.ip_address(ip_text).is_global
    except ValueError:
        return False


def _resolve_webhook_ips(hostname: str, port: int) -> set[str]:
    """Resolve hostname to IP strings for SSRF checks."""
    resolved_ips: set[str] = set()
    for family, _, _, _, sockaddr in socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM):
        if family == socket.AF_INET:
            resolved_ips.add(sockaddr[0])
        elif family == socket.AF_INET6:
            resolved_ips.add(sockaddr[0])
    return resolved_ips


def sanitize_webhook_url(webhook_url: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Validate callback URL and apply SSRF protections. Returns (url, resolved_ip)."""
    if webhook_url is None:
        return None, None
    if not isinstance(webhook_url, str):
        raise ValueError("webhook_url must be a string")

    raw_url = webhook_url.strip()
    if not raw_url:
        return None, None
    if len(raw_url) > 2048:
        raise ValueError("webhook_url is too long")

    parsed = urlsplit(raw_url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("webhook_url must use http or https")
    if parsed.username or parsed.password:
        raise ValueError("webhook_url must not include credentials")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("webhook_url is invalid")

    hostname = parsed.hostname.lower()
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("webhook_url has invalid port") from exc

    if _host_allowed_by_pattern(hostname, ALLOWED_WEBHOOK_HOSTS) or ALLOW_PRIVATE_WEBHOOK_HOSTS:
        try:
            resolved_ips = _resolve_webhook_ips(hostname, port)
            return raw_url, list(resolved_ips)[0] if resolved_ips else None
        except Exception:
            return raw_url, None

    if hostname in {"localhost"} or hostname.endswith(".localhost") or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise PermissionError("webhook_url host is not allowed")

    # Literal IP (v4/v6)
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if not ip_obj.is_global:
            raise PermissionError("webhook_url host is not allowed")
        return raw_url, str(ip_obj)

    try:
        resolved_ips = _resolve_webhook_ips(hostname, port)
    except socket.gaierror as exc:
        raise ValueError("webhook_url host could not be resolved") from exc

    if not resolved_ips:
        raise ValueError("webhook_url host could not be resolved")

    # Use first resolved IP for the pinning
    primary_ip = list(resolved_ips)[0]

    if any(not _is_public_ip(ip) for ip in resolved_ips):
        raise PermissionError("webhook_url host is not allowed")

    return raw_url, primary_ip


def sanitize_pdf_path(pdf_path: str) -> str:
    """Validate and canonicalize pdf_path from API input."""
    if not isinstance(pdf_path, str):
        raise ValueError("pdf_path must be a string")

    raw_path = pdf_path.strip()
    if not raw_path:
        raise ValueError("pdf_path is empty")
    if "\x00" in raw_path:
        raise ValueError("pdf_path contains invalid characters")

    translated_path = translate_container_to_host_path(raw_path)
    candidate = Path(translated_path).expanduser()
    if not candidate.is_absolute():
        raise ValueError("pdf_path must be an absolute path")

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise FileNotFoundError("PDF not found")
    except OSError as exc:
        raise ValueError("Invalid pdf_path") from exc

    if not resolved.is_file():
        raise FileNotFoundError("PDF not found")
    if resolved.suffix.lower() != ".pdf":
        raise ValueError("pdf_path must point to a .pdf file")
    if not os.access(resolved, os.R_OK):
        raise PermissionError("PDF is not readable")

    if not ALLOW_UNSAFE_PDF_PATHS and ALLOWED_PDF_ROOTS:
        allowed = any(_is_relative_to(resolved, root) for root in ALLOWED_PDF_ROOTS)
        if not allowed:
            raise PermissionError("pdf_path is outside allowed directories")

    return str(resolved)


# =============================================================================
# PDF HASH DEDUPLICATION
# =============================================================================
class PDFHashStore:
    """Persistent storage for processed PDF hashes."""

    def __init__(self, db_path: str = PDF_HASH_DB):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._load()

    def _load(self):
        """Load hash database from disk."""
        try:
            if os.path.exists(self.db_path):
                with open(self.db_path, "r") as f:
                    self.hashes = json.load(f)
            else:
                self.hashes = {}
        except Exception as e:
            print(f"[HashStore] Failed to load: {e}, starting fresh")
            self.hashes = {}

    def _save(self):
        """Save hash database to disk."""
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            with open(self.db_path, "w") as f:
                json.dump(self.hashes, f, indent=2)
        except Exception as e:
            print(f"[HashStore] Failed to save: {e}")

    def get_pdf_hash(self, pdf_path: str) -> str:
        """Calculate SHA256 hash of PDF file."""
        sha256 = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def is_processed(self, pdf_hash: str) -> bool:
        """Check if PDF hash has been processed."""
        with self.lock:
            return pdf_hash in self.hashes

    def get_existing(self, pdf_hash: str) -> Optional[dict]:
        """Get info about already processed PDF."""
        with self.lock:
            return self.hashes.get(pdf_hash)

    def mark_processed(
        self, pdf_hash: str, paper_id: str, output_dir: str, parser_used: str, doc_id: Optional[str] = None
    ):
        """Mark PDF as processed; without doc_id the entry cannot be verified in LightRAG."""
        with self.lock:
            self.hashes[pdf_hash] = {
                "paper_id": paper_id,
                "output_dir": output_dir,
                "parser": parser_used,
                "doc_id": doc_id,
                "processed_at": datetime.now().isoformat(),
            }
            self._save()

    def get_stats(self) -> dict:
        """Get hash store statistics."""
        with self.lock:
            return {
                "total_processed": len(self.hashes),
                "by_parser": {
                    "mineru": sum(1 for v in self.hashes.values() if v.get("parser") == "mineru"),
                    "docling": sum(1 for v in self.hashes.values() if v.get("parser") == "docling"),
                },
            }


# =============================================================================
# PARSER ROUTER (MinerU primary, docling fallback)
# =============================================================================
def get_pdf_page_count(pdf_path: str) -> int:
    """Get number of pages in PDF."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        return len(reader.pages)
    except Exception as e:
        print(f"[ParserRouter] Failed to count pages: {e}")
        return -1  # Unknown


def select_parser(pdf_path: str, page_threshold: int = PARSER_PAGE_THRESHOLD) -> str:
    """Select parser based on PDF page count.

    Currently uses MinerU for all PDFs because:
    - Docling is only ~6% faster (3.1 vs 3.3 sec/page) - not worth extra 500MB deps
    - MinerU is already installed and working

    The page counting is preserved for logging/metrics purposes.
    """
    num_pages = get_pdf_page_count(pdf_path)

    if num_pages < 0:
        print(f"[ParserRouter] Cannot read page count, using default: {DEFAULT_PARSER}")
        return DEFAULT_PARSER

    print(f"[ParserRouter] {num_pages} pages → mineru")
    return DEFAULT_PARSER


# Global hash store instance
pdf_hash_store = None


def get_hash_store() -> PDFHashStore:
    """Get or create singleton hash store."""
    global pdf_hash_store
    if pdf_hash_store is None:
        pdf_hash_store = PDFHashStore()
    return pdf_hash_store


if OPENAI_API_KEY:
    print(f"[Config] OpenAI available - primary LLM: {OPENAI_MODEL}")
else:
    print(f"[Config] OpenAI not available - using Ollama: {OLLAMA_MODEL}")
print(f"[Config] Embeddings: {EMBEDDING_MODEL} (local, dim={EMBEDDING_DIM})")
print(f"[Config] Vision: {'ENABLED (GPT-4o)' if ENABLE_VISION else 'DISABLED'}")
print(f"[Config] Rerank: {'ENABLED (' + RERANK_MODEL + ')' if ENABLE_RERANK else 'DISABLED'}")


# =============================================================================
# SHARED EVENT LOOP - Fix for async object binding across threads
# =============================================================================
_shared_loop = None
_loop_thread = None
_loop_lock = threading.Lock()


def get_shared_loop():
    """Get or create a shared event loop running in a background thread."""
    global _shared_loop, _loop_thread

    with _loop_lock:
        if _shared_loop is None or not _shared_loop.is_running():
            # Create new event loop
            _shared_loop = asyncio.new_event_loop()

            def run_loop():
                asyncio.set_event_loop(_shared_loop)
                _shared_loop.run_forever()

            _loop_thread = threading.Thread(target=run_loop, daemon=True)
            _loop_thread.start()
            print("[EventLoop] Started shared event loop in background thread")

        return _shared_loop


def run_in_shared_loop(coro):
    """Run a coroutine in the shared event loop and wait for result."""
    loop = get_shared_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result()  # Block until complete


class JobStatus(Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    paper_id: str
    pdf_path: str
    status: JobStatus = JobStatus.QUEUED
    webhook_url: Optional[str] = None
    resolved_webhook_ip: Optional[str] = None
    force_parser: Optional[str] = None  # Force specific parser (mineru/docling)
    force_reprocess: bool = False  # Skip hash dedup check
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    result: Optional[dict] = None
    error: Optional[str] = None
    progress: int = 0  # 0-100

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "paper_id": self.paper_id,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "result": self.result,
            "error": self.error,
            "progress": self.progress,
        }


class CircuitBreaker:
    """Circuit breaker to prevent cascading failures."""

    def __init__(self, failure_threshold=3, recovery_timeout=300):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = deque(maxlen=10)
        self.state = "closed"
        self.last_failure_time = None
        self.lock = threading.Lock()

    def record_failure(self):
        with self.lock:
            now = datetime.now()
            self.failures.append(now)
            self.last_failure_time = now
            recent = [f for f in self.failures if now - f < timedelta(minutes=5)]
            if len(recent) >= self.failure_threshold:
                self.state = "open"
                print(f"[CircuitBreaker] OPEN - {len(recent)} failures in 5 min")

    def record_success(self):
        with self.lock:
            self.state = "closed"

    def can_proceed(self) -> bool:
        with self.lock:
            if self.state == "closed":
                return True
            if self.state == "open":
                if self.last_failure_time:
                    elapsed = (datetime.now() - self.last_failure_time).total_seconds()
                    if elapsed >= self.recovery_timeout:
                        self.state = "half-open"
                        print("[CircuitBreaker] Half-open - allowing test request")
                        return True
                return False
            return True  # half-open allows one request

    def reset(self):
        """Manually reset circuit breaker."""
        with self.lock:
            self.failures.clear()
            self.state = "closed"
            self.last_failure_time = None
            print("[CircuitBreaker] Manually reset to CLOSED")

    def get_status(self) -> dict:
        with self.lock:
            return {
                "state": self.state,
                "recent_failures": len([f for f in self.failures if datetime.now() - f < timedelta(minutes=5)]),
            }


class IpRateLimiter:
    """Simple sliding-window per-IP rate limiter."""

    def __init__(self, max_requests: int = RATE_LIMIT_MAX_REQUESTS, window_sec: int = RATE_LIMIT_WINDOW_SEC):
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._requests = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> tuple[bool, int]:
        if self.max_requests <= 0 or self.window_sec <= 0:
            return True, 0

        now = time.monotonic()
        with self._lock:
            bucket = self._requests[client_ip]
            while bucket and (now - bucket[0]) >= self.window_sec:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_sec - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)

            # Evict stale buckets to prevent unbounded memory growth
            if len(self._requests) > 2000:
                cutoff = now - self.window_sec
                stale = [ip for ip, bkt in self._requests.items() if not bkt or bkt[-1] < cutoff]
                for ip in stale:
                    del self._requests[ip]

            return True, 0


class PinnedHostAdapter(HTTPAdapter):
    """HTTPAdapter that pins connections to a pre-resolved IP.

    For HTTPS, preserves SNI (server_hostname) and certificate hostname
    validation (assert_hostname) so that TLS works correctly even though
    the TCP connection targets the numeric IP.
    """

    def __init__(
        self,
        pinned_ip: str,
        hostname: str | None = None,
        scheme: str | None = None,
        **kwargs,
    ):
        self.pinned_ip = pinned_ip
        self.hostname = hostname
        self.scheme = (scheme or "").lower()
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        if self.hostname and self.scheme == "https":
            # assert_hostname → cert CN/SAN check uses original hostname
            # server_hostname → SNI extension sends original hostname
            kwargs["assert_hostname"] = self.hostname
            kwargs["server_hostname"] = self.hostname
        self.poolmanager = _PinnedPoolManager(self.pinned_ip, *args, **kwargs)


class _PinnedPoolManager(PoolManager):
    """PoolManager that routes all connections to a fixed IP."""

    def __init__(self, pinned_ip: str, *args, **kwargs):
        self.pinned_ip = pinned_ip
        super().__init__(*args, **kwargs)

    def connection_from_host(self, host, port=None, scheme="http", pool_kwargs=None):
        return super().connection_from_host(self.pinned_ip, port, scheme, pool_kwargs)


async def _read_doc_status(rag, doc_id: Optional[str]) -> tuple[str, str]:
    """Return (status, cause) of a document as recorded by LightRAG."""
    if not doc_id:
        return "unknown", "no doc_id recorded"
    record = await rag.lightrag.doc_status.get_by_id(doc_id)
    if not record:
        return "absent", "no doc_status record"
    status = record.get("status")
    return str(getattr(status, "value", status)), record.get("error_msg") or "no error recorded"


INDEX_STORES = ("entities_vdb", "relationships_vdb", "chunks_vdb", "chunk_entity_relation_graph")


async def _write_index(rag, content_list: list, pdf_path: str, doc_id: str) -> tuple[str, str]:
    """Index parsed content, have the four index stores confirm their save, then read doc_status.

    LightRAG records ``processed`` before saving and drops a False from the save,
    so the stores are asked again. One writer at a time: the caller holds the lock.
    """
    await rag.insert_content_list(content_list, file_path=pdf_path, doc_id=doc_id)
    results = await asyncio.gather(
        *(getattr(rag.lightrag, name).index_done_callback() for name in INDEX_STORES), return_exceptions=True
    )
    unsaved = ", ".join(f"{name}={result!r}" for name, result in zip(INDEX_STORES, results) if result is not True)
    if unsaved:
        print(f"[JobQueue] Index not saved: doc_id={doc_id} {unsaved}")  # seen even if the job gave up
        return "unsaved", unsaved
    return await _read_doc_status(rag, doc_id)


class AsyncJobQueue:
    """Async job queue with background processing."""

    def __init__(self, max_workers=MAX_CONCURRENT_JOBS):
        self.jobs: dict[str, Job] = {}
        self.job_history: deque = deque(maxlen=MAX_JOB_HISTORY)
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.max_workers = max_workers
        self._active_count = 0
        self.init_lock = asyncio.Lock()
        self.index_lock = asyncio.Lock()  # one writer of the index at a time
        self.writer: Optional[asyncio.Task] = None

    def submit_job(
        self,
        paper_id: str,
        pdf_path: str,
        webhook_url: Optional[str] = None,
        resolved_webhook_ip: Optional[str] = None,
        force_parser: Optional[str] = None,
        force_reprocess: bool = False,
    ) -> Job:
        """Submit a new job and return immediately."""
        job_id = str(uuid.uuid4())[:8]
        job = Job(
            job_id=job_id,
            paper_id=paper_id,
            pdf_path=pdf_path,
            webhook_url=webhook_url,
            resolved_webhook_ip=resolved_webhook_ip,
            force_parser=force_parser,
            force_reprocess=force_reprocess,
        )

        with self.lock:
            self.jobs[job_id] = job

        # Submit to thread pool
        self.executor.submit(self._process_job, job)
        print(f"[JobQueue] Submitted job {job_id} for {paper_id}")

        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        """Get job by ID."""
        with self.lock:
            return self.jobs.get(job_id)

    def get_active_count(self) -> int:
        """Get number of active jobs."""
        with self.lock:
            return sum(1 for j in self.jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PROCESSING))

    def can_accept(self) -> bool:
        """Check if queue can accept more jobs."""
        return self.get_active_count() < (self.max_workers + MAX_QUEUE_DEPTH)

    def find_active_duplicate(self, paper_id: str, pdf_path: str) -> Optional[Job]:
        """Return a queued/processing job for the same paper/pdf pair, if any."""
        with self.lock:
            for job in self.jobs.values():
                if job.status not in (JobStatus.QUEUED, JobStatus.PROCESSING):
                    continue
                if job.paper_id == paper_id and job.pdf_path == pdf_path:
                    return job
        return None

    def attach_webhook_if_missing(
        self,
        job: Job,
        webhook_url: Optional[str],
        resolved_webhook_ip: Optional[str],
    ) -> None:
        """Attach callback info to an existing job without replacing it."""
        if not webhook_url:
            return
        with self.lock:
            if not job.webhook_url:
                job.webhook_url = webhook_url
            if not job.resolved_webhook_ip:
                job.resolved_webhook_ip = resolved_webhook_ip

    def _process_job(self, job: Job):
        """Process job in background thread."""
        try:
            with self.lock:
                job.status = JobStatus.PROCESSING
                job.started_at = datetime.now().isoformat()

            print(f"[JobQueue] Processing {job.job_id}: {job.paper_id}")

            # Run async processing in shared event loop
            result = run_in_shared_loop(self._do_process(job))

            with self.lock:
                job.completed_at = datetime.now().isoformat()
                if result.get("success"):
                    job.status = JobStatus.COMPLETED
                    job.result = result
                    circuit_breaker.record_success()
                else:
                    job.status = JobStatus.FAILED
                    job.error = result.get("error", "Unknown error")
                    circuit_breaker.record_failure()

            print(f"[JobQueue] Completed {job.job_id}: {job.status.value}")

            # Call webhook if configured
            if job.webhook_url:
                self._call_webhook(job)

            # Move to history
            with self.lock:
                if job.job_id in self.jobs:
                    self.job_history.append(self.jobs.pop(job.job_id))

        except Exception as e:
            print(f"[JobQueue] Error processing {job.job_id}: {e}")
            with self.lock:
                job.status = JobStatus.FAILED
                job.error = str(e)
                job.completed_at = datetime.now().isoformat()
            circuit_breaker.record_failure()

            if job.webhook_url:
                self._call_webhook(job)

    async def _initialize_rag(self, rag):
        """Lock the shared initialization only, never a document; cancellation frees the lock."""
        async with self.init_lock:
            init = await rag._ensure_lightrag_initialized()
        if not init.get("success"):
            raise RuntimeError(f"LightRAG initialization failed: {init.get('error', 'unknown')}")

    def _release_index(self, writer: asyncio.Task):
        """Free the index when its writes are over, also if no job is waiting for them any more."""
        self.index_lock.release()
        if not writer.cancelled() and writer.exception():
            print(f"[JobQueue] Index writer failed: {writer.exception()!r}")

    async def _do_process(self, job: Job) -> dict:
        """Actual document processing with smart parser selection."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PROCESS_TIMEOUT

        def in_budget(awaitable):
            return asyncio.wait_for(awaitable, deadline - loop.time())

        async def lock_index():
            nonlocal deadline
            since = loop.time()
            await self.index_lock.acquire()
            deadline += loop.time() - since  # the budget is frozen while another job holds the index

        try:
            # Calculate PDF hash for deduplication
            hash_store = get_hash_store()
            pdf_hash = hash_store.get_pdf_hash(job.pdf_path)

            # doc_status and the parse cache exist only after initialization
            rag = get_rag_instance()
            await in_budget(self._initialize_rag(rag))

            # Check if already processed (by hash) - skip if force_reprocess
            if not job.force_reprocess:
                existing = hash_store.get_existing(pdf_hash)
                if existing:
                    # The hash only proves a past run: LightRAG says whether it was indexed
                    await lock_index()  # "processed" proves nothing while a writer is at work
                    try:
                        doc_status, cause = await in_budget(_read_doc_status(rag, existing.get("doc_id")))
                    finally:
                        self.index_lock.release()
                    if doc_status == "processed":
                        print(f"[JobQueue] SKIP (hash match): {job.paper_id} - same as {existing['paper_id']}")
                        output_dir_container = existing["output_dir"]
                        if _HOST_PATH_PREFIX and not output_dir_container.startswith(_CONTAINER_PATH_PREFIX):
                            output_dir_container = existing["output_dir"].replace(
                                _HOST_PATH_PREFIX, _CONTAINER_PATH_PREFIX
                            )
                        return {
                            "success": True,
                            "indexed": True,
                            "output_dir": output_dir_container,
                            "skipped": True,
                            "reason": f"Already processed as {existing['paper_id']}",
                            "parser": existing.get("parser", "unknown"),
                        }
                    print(
                        f"[JobQueue] Hash match not trusted, reprocessing {job.paper_id}: "
                        f"doc_id={existing.get('doc_id')} status={doc_status} cause={cause}"
                    )

            # Select parser (forced or auto-detected)
            if job.force_parser:
                selected_parser = job.force_parser
                print(f"[JobQueue] Forced parser: {selected_parser} for {job.paper_id}")
            else:
                selected_parser = select_parser(job.pdf_path)

            # Create output directory
            safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", job.paper_id.replace("arxiv:", ""))
            output_dir = os.path.join(OUTPUT_BASE, safe_id)
            os.makedirs(output_dir, exist_ok=True)

            # Download and save LaTeX macros for arXiv papers
            if job.paper_id.startswith("arxiv:"):
                try:
                    from raganything.latex_macros import extract_and_save_macros
                    arxiv_id = job.paper_id.replace("arxiv:", "")
                    macros = extract_and_save_macros(arxiv_id, output_dir)
                    if macros:
                        print(f"[JobQueue] Extracted {len(macros)} LaTeX macros for {arxiv_id}")
                except Exception as e:
                    print(f"[JobQueue] LaTeX macro extraction failed (non-fatal): {e}")

            # Try primary parser, fallback to docling if fails
            parsers_to_try = [selected_parser]
            if selected_parser != "docling":
                parsers_to_try.append("docling")  # Fallback

            last_error = None
            for parser in parsers_to_try:
                try:
                    selected_parser = parser
                    rag.config.parser = parser
                    print(f"[JobQueue] Trying parser: {parser} for {job.paper_id}")
                    if parser != parsers_to_try[0]:
                        deadline = loop.time() + PROCESS_TIMEOUT  # a fallback parser has its own budget

                    # Parsed outside the lock; the list is kept so that nothing is parsed again under it
                    content_list, doc_id = await in_budget(
                        rag.parse_document(
                            file_path=job.pdf_path, output_dir=output_dir, parse_method="auto", display_stats=False
                        )
                    )
                    break  # Success, exit loop
                except Exception as e:
                    last_error = e
                    if parser != parsers_to_try[-1]:
                        print(f"[JobQueue] {parser} failed: {e}, trying fallback...")
                    continue
            else:
                # All parsers failed
                raise last_error

            # LightRAG swallows indexing and save errors: the saves and doc_status tell.
            # The writer is shielded: a job that expires leaves it to finish, holding the lock.
            await lock_index()
            self.writer = asyncio.create_task(_write_index(rag, content_list, job.pdf_path, doc_id))
            self.writer.add_done_callback(self._release_index)
            doc_status, cause = await in_budget(asyncio.shield(self.writer))
            if doc_status != "processed":
                error = f"Document not indexed: doc_id={doc_id} status={doc_status} cause={cause}"
                print(f"[JobQueue] ERROR {job.job_id} {job.paper_id}: {error}")
                return {"success": False, "error": error}

            # Find generated markdown
            md_files = list(Path(output_dir).rglob("*.md"))
            markdown_length = sum(f.stat().st_size for f in md_files)

            # Convert path for container
            if _HOST_PATH_PREFIX:
                output_dir_container = output_dir.replace(_HOST_PATH_PREFIX, _CONTAINER_PATH_PREFIX)
            else:
                output_dir_container = output_dir

            # Mark as processed with hash
            hash_store.mark_processed(pdf_hash, job.paper_id, output_dir, selected_parser, doc_id)
            print(f"[JobQueue] Marked processed: {job.paper_id} (hash: {pdf_hash[:12]}...)")

            return {
                "success": True,
                "indexed": True,
                "output_dir": output_dir_container,
                "markdown_length": markdown_length,
                "entities_extracted": True,
                "parser": selected_parser,
                "pdf_hash": pdf_hash[:12],
            }

        except asyncio.TimeoutError:
            salvage_files = []
            if "output_dir" in locals():
                started_at = None
                if job.started_at:
                    try:
                        started_at = datetime.fromisoformat(job.started_at)
                    except ValueError:
                        started_at = None
                for candidate in Path(output_dir).rglob("*.md"):
                    try:
                        modified_at = datetime.fromtimestamp(candidate.stat().st_mtime)
                    except OSError:
                        continue
                    if started_at is None or modified_at >= started_at:
                        salvage_files.append(candidate)

            if salvage_files:
                markdown_length = sum(f.stat().st_size for f in salvage_files)
                if _HOST_PATH_PREFIX:
                    output_dir_container = output_dir.replace(_HOST_PATH_PREFIX, _CONTAINER_PATH_PREFIX)
                else:
                    output_dir_container = output_dir
                print(
                    f"[JobQueue] Salvaged timed-out job {job.job_id}: "
                    f"{len(salvage_files)} fresh markdown file(s) already present for {job.paper_id}"
                )
                return {
                    "success": True,
                    "indexed": False,
                    "salvaged": True,
                    "output_dir": output_dir_container,
                    "markdown_length": markdown_length,
                    "entities_extracted": False,
                    "parser": selected_parser,
                    "warning": f"Processing timeout ({PROCESS_TIMEOUT}s) after markdown generation",
                }
            return {
                "success": False,
                "error": f"Processing timeout ({PROCESS_TIMEOUT}s)",
            }
        except Exception as e:
            import traceback

            traceback.print_exc()
            return {"success": False, "error": str(e)}

    def _call_webhook(self, job: Job):
        """Call webhook URL with job result, using pinned IP to prevent DNS rebinding."""
        if not job.webhook_url:
            return

        session = requests.Session()
        try:
            payload = {
                "job_id": job.job_id,
                "paper_id": job.paper_id,
                "status": job.status.value,
                "result": job.result,
                "error": job.error,
            }

            parsed = urlsplit(job.webhook_url)
            if job.resolved_webhook_ip:
                hostname = parsed.hostname
                adapter = PinnedHostAdapter(
                    job.resolved_webhook_ip,
                    hostname=hostname,
                    scheme=parsed.scheme,
                )
                prefix = f"{parsed.scheme}://{parsed.netloc}"
                session.mount(prefix, adapter)

            response = session.post(
                job.webhook_url,
                json=payload,
                timeout=30,
                headers={"Content-Type": "application/json"},
            )
            print(f"[Webhook] Called {job.webhook_url} (IP: {job.resolved_webhook_ip or 'auto'}): {response.status_code}")
        except Exception as e:
            print(f"[Webhook] Failed to call {job.webhook_url}: {e}")
        finally:
            session.close()

    def get_status(self) -> dict:
        with self.lock:
            active = [j.to_dict() for j in self.jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PROCESSING)]
            return {
                "active_jobs": len(active),
                "max_workers": self.max_workers,
                "max_queue_depth": MAX_QUEUE_DEPTH,
                "queue_capacity": self.max_workers + MAX_QUEUE_DEPTH,
                "jobs": active,
                "completed_in_history": len(self.job_history),
            }


# Global instances
circuit_breaker = CircuitBreaker()
ip_rate_limiter = IpRateLimiter()
job_queue = AsyncJobQueue()
rag_instance = None
rag_lock = threading.Lock()


def get_rag_instance():
    """Get or create singleton RAGAnything instance."""
    global rag_instance

    with rag_lock:
        if rag_instance is not None:
            return rag_instance

        print("[RAG] Initializing RAGAnything with hybrid local/cloud...")

        try:
            from raganything import RAGAnything, RAGAnythingConfig
            from lightrag.utils import EmbeddingFunc
            from sentence_transformers import SentenceTransformer
            import numpy as np

            # Ensure storage directory exists
            os.makedirs(RAG_STORAGE, exist_ok=True)

            # RAGAnything configuration
            config = RAGAnythingConfig(
                working_dir=RAG_STORAGE,
                parser=DEFAULT_PARSER,
                parse_method="auto",
                enable_image_processing=True,
                enable_table_processing=True,
                enable_equation_processing=True,
            )

            # ===== LOCAL EMBEDDINGS (sentence-transformers) =====
            print(f"[RAG] Loading embedding model: {EMBEDDING_MODEL}...")
            embed_model = SentenceTransformer(EMBEDDING_MODEL)

            async def local_embed(texts):
                """Generate embeddings using local sentence-transformers."""
                if isinstance(texts, str):
                    texts = [texts]
                loop = asyncio.get_event_loop()
                embeddings = await loop.run_in_executor(
                    None, lambda: embed_model.encode(texts, normalize_embeddings=True)
                )
                return np.array(embeddings).tolist()

            embedding_func = EmbeddingFunc(
                embedding_dim=EMBEDDING_DIM,
                max_token_size=8192,
                func=local_embed,
            )
            print(f"[RAG] Embeddings ready: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")

            # ===== HYBRID LLM (OpenAI → Ollama fallback) =====
            def call_ollama(prompt, system_prompt=None, **kwargs):
                """Call Ollama API for local LLM."""
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                response = requests.post(
                    f"{OLLAMA_HOST}/api/chat",
                    json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
                    timeout=120,
                )
                response.raise_for_status()
                return response.json()["message"]["content"]

            def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
                """Hybrid LLM: try OpenAI first, fallback to Ollama."""
                if OPENAI_API_KEY:
                    try:
                        from lightrag.llm.openai import openai_complete_if_cache

                        return openai_complete_if_cache(
                            OPENAI_MODEL,
                            prompt,
                            system_prompt=system_prompt,
                            history_messages=history_messages,
                            api_key=OPENAI_API_KEY,
                            **kwargs,
                        )
                    except Exception as e:
                        print(f"[LLM] OpenAI failed, falling back to Ollama: {e}")

                return call_ollama(prompt, system_prompt, **kwargs)

            # ===== VISION MODEL (OpenAI only, optional) =====
            def vision_model_func(
                prompt,
                system_prompt=None,
                history_messages=[],
                image_data=None,
                messages=None,
                **kwargs,
            ):
                """Vision model - requires OpenAI (no local fallback for vision)."""
                if not ENABLE_VISION:
                    return "[Vision processing disabled - set RAG_ENABLE_VISION=true to enable]"
                if not OPENAI_API_KEY:
                    return "[Vision processing requires OpenAI API key]"

                try:
                    from lightrag.llm.openai import openai_complete_if_cache

                    if messages:
                        return openai_complete_if_cache(
                            "gpt-4o",
                            "",
                            messages=messages,
                            api_key=OPENAI_API_KEY,
                            **kwargs,
                        )
                    elif image_data:
                        return openai_complete_if_cache(
                            "gpt-4o",
                            "",
                            messages=[
                                {"role": "system", "content": system_prompt} if system_prompt else None,
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": prompt},
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                                        },
                                    ],
                                },
                            ],
                            api_key=OPENAI_API_KEY,
                            **kwargs,
                        )
                    else:
                        return llm_model_func(prompt, system_prompt, history_messages, **kwargs)
                except Exception as e:
                    print(f"[Vision] Failed: {e}")
                    return f"[Vision processing failed: {e}]"

            # ===== RERANKER (local, optional) =====
            rerank_func = None
            if ENABLE_RERANK:
                try:
                    from FlagEmbedding import FlagReranker

                    print(f"[RAG] Loading reranker: {RERANK_MODEL}...")
                    reranker = FlagReranker(RERANK_MODEL, use_fp16=True)

                    async def rerank_func(query: str, documents: list[str], top_n: int = 5):
                        """Rerank documents using local model.

                        Returns index-based results as expected by LightRAG:
                        [{"index": i, "relevance_score": score}, ...]
                        """
                        if not documents:
                            return []
                        pairs = [[query, d] for d in documents]
                        scores = reranker.compute_score(pairs)
                        if isinstance(scores, float):
                            scores = [scores]
                        indexed = sorted(
                            enumerate(scores), key=lambda x: x[1], reverse=True
                        )
                        return [
                            {"index": i, "relevance_score": s}
                            for i, s in indexed[:top_n]
                        ]

                    print(f"[RAG] Reranker ready: {RERANK_MODEL}")
                except Exception as e:
                    print(f"[RAG] Reranker failed to load: {e}")
                    rerank_func = None

            # Initialize RAGAnything with reranker
            lightrag_kwargs = {}
            if rerank_func:
                lightrag_kwargs["rerank_model_func"] = rerank_func

            rag_instance = RAGAnything(
                config=config,
                llm_model_func=llm_model_func,
                vision_model_func=vision_model_func,
                embedding_func=embedding_func,
                lightrag_kwargs=lightrag_kwargs,
            )

            print(f"[RAG] Initialized successfully. Storage: {RAG_STORAGE}")
            print(f"[RAG] LLM: {'OpenAI ' + OPENAI_MODEL + ' → ' if OPENAI_API_KEY else ''}Ollama {OLLAMA_MODEL}")
            return rag_instance

        except Exception as e:
            print(f"[RAG] Failed to initialize: {e}")
            import traceback

            traceback.print_exc()
            raise


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """HTTP server that handles each request in a new thread."""

    daemon_threads = True


class RAGAnythingHandler(BaseHTTPRequestHandler):
    """Handler for RAG service requests."""

    def send_json(self, status_code: int, data: dict):
        """Send JSON response."""
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _send_internal_error(self, _exc: Exception):
        """Log full error server-side, return generic error to clients."""
        import traceback

        traceback.print_exc()
        self.send_json(500, {"success": False, "error": "Internal server error"})

    def _path_without_query(self) -> str:
        return self.path.split("?", 1)[0]

    def _requires_auth(self, path: str) -> bool:
        return bool(SERVICE_API_KEY) and path not in AUTH_EXEMPT_PATHS

    def _enforce_auth(self) -> bool:
        path = self._path_without_query()
        if not self._requires_auth(path):
            return True

        provided_key = _extract_api_key(self.headers)
        if provided_key and hmac.compare_digest(provided_key, SERVICE_API_KEY):
            return True

        self.send_json(401, {"success": False, "error": "Unauthorized"})
        return False

    def _get_client_ip(self) -> str:
        """Return client IP; proxy headers are opt-in."""
        if TRUST_PROXY_HEADERS:
            forwarded_for = self.headers.get("X-Forwarded-For", "")
            if forwarded_for:
                forwarded_ip = _extract_client_ip_from_xff(forwarded_for, TRUSTED_PROXY_HOPS)
                if forwarded_ip:
                    return forwarded_ip
        return self.client_address[0] if self.client_address else "unknown"

    def _should_rate_limit(self, path: str) -> bool:
        """Keep health/status endpoints accessible for monitoring."""
        return path not in ("/health", "/status")

    def _enforce_rate_limit(self) -> bool:
        path = self._path_without_query()
        if not self._should_rate_limit(path):
            return True

        client_ip = self._get_client_ip()
        allowed, retry_after = ip_rate_limiter.allow(client_ip)
        if allowed:
            return True

        self.send_json(
            429,
            {
                "success": False,
                "error": "Rate limit exceeded",
                "retry_after": retry_after,
            },
        )
        return False

    def read_json_body(self) -> dict:
        """Read JSON from request body."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc

        if content_length < 0:
            raise ValueError("Invalid Content-Length header")
        if content_length > MAX_REQUEST_BODY_BYTES:
            raise ValueError(f"Request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)")

        body = self.rfile.read(content_length).decode("utf-8")
        if not body:
            return {}

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON body") from exc

    def do_POST(self):
        """Handle POST requests."""
        if not self._enforce_rate_limit():
            return
        if not self._enforce_auth():
            return

        if self.path == "/process":
            self.handle_process()
        elif self.path == "/process/sync":
            self.handle_process_sync()  # Legacy sync endpoint
        elif self.path == "/query":
            self.handle_query()
        else:
            self.send_error(404, "Not found. Use /process, /process/sync, or /query")

    def handle_process(self):
        """Submit document for async processing."""
        try:
            # Circuit breaker check
            if not circuit_breaker.can_proceed():
                self.send_json(
                    503,
                    {
                        "success": False,
                        "error": "Service temporarily unavailable (circuit breaker open)",
                        "retry_after": circuit_breaker.recovery_timeout,
                    },
                )
                return

            data = self.read_json_body()
            pdf_path = data.get("pdf_path", "")
            paper_id = data.get("paper_id", "")
            webhook_url, resolved_webhook_ip = sanitize_webhook_url(data.get("webhook_url"))  # Optional callback URL
            force_parser = data.get("force_parser")
            if force_parser and force_parser not in ("mineru", "docling", "paddleocr"):
                self.send_json(
                    400,
                    {
                        "success": False,
                        "error": f"Invalid parser: {force_parser}. Must be one of: mineru, docling, paddleocr",
                    },
                )
                return

            if not pdf_path or not paper_id:
                self.send_json(400, {"success": False, "error": "Missing pdf_path or paper_id"})
                return

            # Check for force_reprocess flag
            force_reprocess = data.get("force_reprocess", False)

            # DEDUPLICATION CHECK (before PDF check - cached don't need PDF)
            safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", paper_id.replace("arxiv:", ""))
            output_dir = os.path.join(OUTPUT_BASE, safe_id)

            if not force_reprocess and os.path.exists(output_dir):
                # Check if actually has processed content (markdown files)
                md_files = list(Path(output_dir).rglob("*.md"))
                if md_files:
                    # Already processed - return cached result
                    markdown_length = sum(f.stat().st_size for f in md_files)
                    if _HOST_PATH_PREFIX:
                        output_dir_container = output_dir.replace(_HOST_PATH_PREFIX, _CONTAINER_PATH_PREFIX)
                    else:
                        output_dir_container = output_dir

                    print(f"[RAG] SKIP (cached): {paper_id} - already processed")

                    # Call webhook with cached result if configured
                    if webhook_url:
                        try:
                            cached_result = {
                                "success": True,
                                "cached": True,
                                "output_dir": output_dir_container,
                                "markdown_length": markdown_length,
                            }
                            cached_job = Job(
                                job_id="cached",
                                paper_id=paper_id,
                                pdf_path=pdf_path,
                                webhook_url=webhook_url,
                                resolved_webhook_ip=resolved_webhook_ip,
                            )
                            cached_job.status = JobStatus.COMPLETED
                            cached_job.result = cached_result
                            cached_job.error = None
                            job_queue._call_webhook(cached_job)
                        except Exception as e:
                            print(f"[Webhook] Failed for cached result: {e}")

                    self.send_json(
                        200,  # OK (not 202 Accepted)
                        {
                            "success": True,
                            "cached": True,
                            "message": "Already processed - returning cached result",
                            "paper_id": paper_id,
                            "output_dir": output_dir_container,
                            "markdown_length": markdown_length,
                            "hint": "Use force_reprocess=true to reprocess",
                        },
                    )
                    return

            pdf_path = sanitize_pdf_path(pdf_path)

            # Active-job dedupe should bypass queue pressure so repeated
            # submissions from upstream services do not clog the queue.
            if not force_reprocess:
                existing_job = job_queue.find_active_duplicate(paper_id, pdf_path)
                if existing_job is not None:
                    job_queue.attach_webhook_if_missing(
                        existing_job, webhook_url, resolved_webhook_ip
                    )
                    self.send_json(
                        202,
                        {
                            "success": True,
                            "duplicate": True,
                            "message": "Job already queued or processing",
                            "job_id": existing_job.job_id,
                            "paper_id": existing_job.paper_id,
                            "status": existing_job.status.value,
                            "poll_url": f"/jobs/{existing_job.job_id}",
                            "webhook_configured": existing_job.webhook_url is not None,
                        },
                    )
                    return

            # Capacity check should run only after cached/duplicate short-circuits.
            if not job_queue.can_accept():
                self.send_json(
                    429,
                    {
                        "success": False,
                        "error": f"Too many jobs queued (max {MAX_CONCURRENT_JOBS + MAX_QUEUE_DEPTH})",
                        "retry_after": 300,
                    },
                )
                return

            # Submit job (returns immediately)
            job = job_queue.submit_job(paper_id, pdf_path, webhook_url, resolved_webhook_ip, force_parser, force_reprocess)

            self.send_json(
                202,  # Accepted
                {
                    "success": True,
                    "message": "Job submitted for processing",
                    "job_id": job.job_id,
                    "paper_id": paper_id,
                    "status": job.status.value,
                    "poll_url": f"/jobs/{job.job_id}",
                    "webhook_configured": webhook_url is not None,
                },
            )

        except ValueError as e:
            self.send_json(400, {"success": False, "error": str(e)})
        except PermissionError as e:
            self.send_json(403, {"success": False, "error": str(e)})
        except FileNotFoundError as e:
            self.send_json(404, {"success": False, "error": str(e)})
        except Exception as e:
            self._send_internal_error(e)

    def handle_process_sync(self):
        """Legacy synchronous processing (for small files only)."""
        # Redirect to async with warning
        self.send_json(
            400,
            {
                "success": False,
                "error": "Sync processing deprecated. Use POST /process for async processing with webhook callback.",
                "migration": {
                    "new_endpoint": "POST /process",
                    "new_params": {
                        "pdf_path": "path to PDF",
                        "paper_id": "document ID",
                        "webhook_url": "optional callback URL when processing completes",
                    },
                    "poll_endpoint": "GET /jobs/{job_id}",
                },
            },
        )

    def handle_query(self):
        """Query the knowledge graph."""
        try:
            data = self.read_json_body()
            query = data.get("query", "")
            mode = data.get("mode", "hybrid")  # hybrid, local, global
            context_only = data.get("context_only", False)

            if not query:
                self.send_json(400, {"success": False, "error": "Missing query"})
                return

            # Query RAGAnything (sync)
            result = self._query_sync(query, mode, context_only=context_only)
            self.send_json(200, result)

        except ValueError as e:
            self.send_json(400, {"success": False, "error": str(e)})
        except Exception as e:
            self._send_internal_error(e)

    def _query_sync(self, query: str, mode: str, context_only: bool = False) -> dict:
        """Query the knowledge graph (sync version)."""
        try:
            rag = get_rag_instance()

            print(f"[RAG] Query: {query[:50]}... (mode={mode}, context_only={context_only})")

            # Use sync query since our LLM functions are synchronous
            # Disable VLM enhanced to avoid async issues with sync vision func
            result = rag.query(
                query, mode=mode, vlm_enhanced=False,
                only_need_context=context_only,
            )

            response = {
                "success": True,
                "query": query,
                "mode": mode,
                "context_only": context_only,
            }
            if context_only:
                response["context"] = result
            else:
                response["answer"] = result
            return response

        except Exception as e:
            import traceback

            traceback.print_exc()
            return {"success": False, "error": "Internal query error"}

    def do_GET(self):
        """Handle GET requests."""
        if not self._enforce_rate_limit():
            return
        if not self._enforce_auth():
            return

        if self.path == "/health":
            rag_ready = rag_instance is not None
            hash_store = get_hash_store()
            self.send_json(
                200,
                {
                    "status": "ok",
                    "service": "RAGanything",
                    "version": os.environ.get("RAG_VERSION", "1.1.1"), "engine_version": "3.3-smart", "commit_sha": os.environ.get("RAG_COMMIT_SHA", "unknown"), "build_at": os.environ.get("RAG_BUILD_AT", "unknown"),
                    "port": PORT,
                    "rag_initialized": rag_ready,
                    "storage": RAG_STORAGE,
                    "circuit_breaker": circuit_breaker.get_status(),
                    "jobs": job_queue.get_status(),
                    "hash_store": hash_store.get_stats(),
                    "runtime_tuning": RUNTIME_TUNING,
                    "parser_router": {
                        "threshold_pages": PARSER_PAGE_THRESHOLD,
                        "default_parser": DEFAULT_PARSER,
                    },
                    "features": [
                        "async_processing",
                        "webhook_callbacks",
                        "full_rag",
                        "knowledge_graph",
                        "semantic_query",
                        "multimodal",
                        "equation_processing",
                        "pdf_hash_dedup",
                        "smart_parser_router",
                    ],
                },
            )
        elif self.path == "/status":
            self.send_json(
                200,
                {
                    "circuit_breaker": circuit_breaker.get_status(),
                    "jobs": job_queue.get_status(),
                    "rag_initialized": rag_instance is not None,
                },
            )
        elif self.path.startswith("/jobs/"):
            job_id = self.path.split("/jobs/")[1]
            job = job_queue.get_job(job_id)
            if job:
                self.send_json(200, job.to_dict())
            else:
                # Check history
                for hist_job in job_queue.job_history:
                    if hist_job.job_id == job_id:
                        self.send_json(200, hist_job.to_dict())
                        return
                self.send_json(404, {"error": f"Job {job_id} not found"})
        elif self.path == "/jobs":
            self.send_json(200, job_queue.get_status())
        elif self.path == "/reset-circuit-breaker":
            circuit_breaker.reset()
            self.send_json(200, {"success": True, "message": "Circuit breaker reset"})
        else:
            self.send_error(404, "Not found")

    def log_message(self, format, *args):
        print(f"[RAGService] {args[0]}")


class ReusableThreadingServer(ThreadingHTTPServer):
    """HTTP server with SO_REUSEADDR to avoid 'Address already in use' errors."""

    allow_reuse_address = True


def initialize_rag_at_startup():
    """Pre-initialize RAG instance at startup to load existing knowledge base."""
    import asyncio

    print("[RAG] Pre-initializing RAGAnything at startup...")
    try:
        rag = get_rag_instance()

        # Run async initialization
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            result = loop.run_until_complete(rag._ensure_lightrag_initialized())
            if result.get("success"):
                print("[RAG] LightRAG initialized successfully from existing storage")
            else:
                print(f"[RAG] LightRAG initialization warning: {result.get('error', 'unknown')}")
        finally:
            loop.close()

        return True
    except Exception as e:
        print(f"[RAG] Pre-initialization failed (will retry on first request): {e}")
        return False


if __name__ == "__main__":
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    os.makedirs(RAG_STORAGE, exist_ok=True)

    server = ReusableThreadingServer((HOST, PORT), RAGAnythingHandler)

    print(f"RAGanything service v3.3-smart starting on http://{HOST}:{PORT}")
    print(f"Knowledge base storage: {RAG_STORAGE}")
    print(f"Output directory: {OUTPUT_BASE}")
    print(
        f"Timeout: {PROCESS_TIMEOUT}s | Queue tuning: "
        f"workers={MAX_CONCURRENT_JOBS} ({RUNTIME_QUEUE_TUNING['max_concurrent_jobs_source']}), "
        f"queue={MAX_QUEUE_DEPTH} ({RUNTIME_QUEUE_TUNING['max_queue_depth_source']})"
    )
    print(
        "[Config] CPU discovery: "
        f"effective={RUNTIME_QUEUE_TUNING['effective_cpu_count']} "
        f"(host={RUNTIME_QUEUE_TUNING['host_cpu_count']}, "
        f"affinity={RUNTIME_QUEUE_TUNING['affinity_cpu_count']}, "
        f"cgroup={RUNTIME_QUEUE_TUNING['cgroup_cpu_limit']}; "
        f"source={RUNTIME_QUEUE_TUNING['effective_cpu_source']})"
    )
    print(
        "[Config] CPU thread tuning: "
        f"enabled={RUNTIME_CPU_THREAD_TUNING['enabled']} "
        f"recommended={RUNTIME_CPU_THREAD_TUNING['recommended_threads']} "
        f"torch_interop={RUNTIME_CPU_THREAD_TUNING['recommended_torch_interop_threads']} "
        f"applied={len(RUNTIME_CPU_THREAD_TUNING['applied_env'])} "
        f"preserved={len(RUNTIME_CPU_THREAD_TUNING['preserved_env'])}"
    )
    print("\nEndpoints:")
    print("  POST /process      - Submit async job (returns job_id)")
    print("  GET  /jobs/{id}    - Poll job status")
    print("  GET  /jobs         - List all active jobs")
    print("  POST /query        - Query knowledge graph")
    print("  GET  /health       - Health check")
    print("  GET  /reset-circuit-breaker - Reset circuit breaker")

    # Pre-initialize RAG to load existing knowledge base
    print("\nPre-initializing RAG...")
    initialize_rag_at_startup()
    print("\nReady to serve requests!")

    server.serve_forever()
