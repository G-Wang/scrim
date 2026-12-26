#!/usr/bin/env python3
"""Safe Vast.ai warm GPU helper for headless Scrim hardware Vulkan rendering.

Implements strict single-instance lifecycle hygiene:
- Acquires an exclusive lockfile before renting so concurrent invocations cannot
  double-rent or overwrite an active receipt.
- Records ONLY this helper's rented `instance_id` in a gitignored `0600` receipt
  (`.scrim-out/vast-receipt.json`) with zero API keys or secrets.
- `down` destroys ONLY the `instance_id` stored in that receipt and polls the
  Vast.ai API (strictly validating JSON responses) until the instance disappears.
  Never touches, stops, or destroys any other Vast.ai instance on the account.
- `sync` uses `rsync -rz --no-links` with case-insensitive exclusions so secrets,
  keys, tokens, symlinks, `.git/`, and local caches never leave the host, while
  preserving the remote Cargo `target/` cache for fast rebuilds.
- Artifact pulls from the rented box use `--no-links --no-devices --no-specials`
  and refuse symlinked local paths to prevent remote-to-local file overwrites.
- Emits strict RFC 8259 JSON (`allow_nan=False`) on stdout and logs on stderr.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import http.client
import json
import math
import os
import re
import secrets
import shlex
import stat
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

API_BASE = "https://console.vast.ai/api/v0"
ALLOWED_API_HOSTS = frozenset({"console.vast.ai", "cloud.vast.ai"})
DEFAULT_IMAGE = "nvidia/cuda:12.6.3-base-ubuntu24.04"
DEFAULT_REMOTE_WORKDIR = "/root/scrim-work"
DEFAULT_SSH_KEY = "~/.ssh/id_ed25519_vast"
DEFAULT_MAX_DPH = 0.25
HARD_MAX_DPH_CAP = 5.0
DEFAULT_DISK_GB = 40
DEFAULT_MIN_VRAM_GB = 8
DEFAULT_MIN_RELIABILITY = 0.98
DEFAULT_TTL_MINUTES = 60
MAX_TTL_MINUTES = 480
DEFAULT_BOOT_TIMEOUT_S = 240
DEFAULT_TEARDOWN_TIMEOUT_S = 90
SCHEMA_VERSION = 1

# Use \Z (not $) so trailing newlines never pass regex validation.
SAFE_HOST_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9.\-]*\Z")
SAFE_WORKDIR_SEG_RE = re.compile(r"\A[A-Za-z0-9._\-]+\Z")
SAFE_PACKAGE_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_\-]*\Z")
SAFE_TOOLCHAIN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._\-]*\Z")
SAFE_IMAGE_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._/@:\-]*\Z")

ALLOWED_SSH_KEY_TYPES = frozenset(
    {
        "ssh-ed25519",
        "ssh-rsa",
        "ecdsa-sha2-nistp256",
        "ecdsa-sha2-nistp384",
        "ecdsa-sha2-nistp521",
        "sk-ssh-ed25519@openssh.com",
        "sk-ecdsa-sha2-nistp256@openssh.com",
    }
)


def _ci_glob(pattern: str) -> str:
    """Converts ASCII letters in a glob pattern to case-insensitive char classes."""
    out: list[str] = []
    for ch in pattern:
        if "a" <= ch <= "z" or "A" <= ch <= "Z":
            out.append(f"[{ch.lower()}{ch.upper()}]")
        else:
            out.append(ch)
    return "".join(out)


# Hardcoded secret/cache exclusions for `rsync` to rented GPU boxes.
# Patterns containing ASCII letters are expanded to case-insensitive globs so
# Linux rsync never leaks e.g. `SECRET.txt`, `cert.PEM`, or `.ENV`.
RAW_RSYNC_EXCLUDES: tuple[str, ...] = (
    ".git/",
    "target/",
    "examples/outside/target/",
    ".scrim-out/",
    ".scrim-denylist",
    "ci-hashes/",
    ".env",
    ".env.*",
    "*.env",
    ".envrc",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_ed25519*",
    "id_rsa*",
    "id_ecdsa*",
    "id_dsa*",
    "authorized_keys",
    ".ssh/",
    ".aws/",
    ".kube/",
    ".docker/",
    ".config/gcloud/",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "*.tfstate*",
    "*.tfvars",
    "*secret*",
    "*token*",
    "*credential*",
    "*apikey*",
    "*api_key*",
    "*password*",
    "__pycache__/",
    "*.pyc",
    ".DS_Store",
)
RSYNC_EXCLUDES: tuple[str, ...] = tuple(_ci_glob(p) for p in RAW_RSYNC_EXCLUDES)

# Remote directories protected from `--delete` so warm Cargo caches persist.
RSYNC_PROTECT_FILTERS: tuple[str, ...] = (
    "P target/",
    "P examples/outside/target/",
    "P .scrim-out/",
)

# Flags owned by `vast_gpu.py render` so remote output paths stay predictable.
RESERVED_CLIP_FLAGS = frozenset({"--out", "--inspect-out", "--frames-dir"})


class VastError(Exception):
    """Structured error carrying a stable `E-*` error code."""

    def __init__(self, code: str, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


def log(msg: str) -> None:
    print(f"[vast-gpu] {msg}", file=sys.stderr, flush=True)


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def format_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(raw: Any) -> dt.datetime:
    if not isinstance(raw, str) or not raw.endswith("Z"):
        raise VastError("E-RECEIPT", f"invalid UTC timestamp in receipt: {raw!r}")
    try:
        return dt.datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=dt.timezone.utc
        )
    except ValueError as exc:
        raise VastError("E-RECEIPT", f"invalid UTC timestamp `{raw}`: {exc}") from exc


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant `{token}` is not allowed")


def loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant)


def dumps_strict_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def _is_finite_number(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _is_positive_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val > 0


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path(__file__).resolve().parent.parent).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "Cargo.toml").is_file() and (
            candidate / "rust-toolchain.toml"
        ).is_file():
            return candidate
    raise VastError(
        "E-REPO",
        f"could not locate Scrim workspace root from `{cur}` (missing Cargo.toml / rust-toolchain.toml)",
    )


def read_rust_toolchain_channel(repo_root: Path) -> str:
    tc_path = repo_root / "rust-toolchain.toml"
    if tc_path.is_symlink() or not tc_path.is_file():
        raise VastError("E-REPO", f"missing regular file `{tc_path}`")
    try:
        with tc_path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise VastError("E-REPO", f"failed to parse `{tc_path}`: {exc}") from exc
    channel = data.get("toolchain", {}).get("channel")
    if not isinstance(channel, str) or not SAFE_TOOLCHAIN_RE.match(channel):
        raise VastError(
            "E-REPO",
            f"invalid `[toolchain].channel` in `{tc_path}`: {channel!r}",
        )
    return channel


def validate_host(host: Any) -> str:
    if not isinstance(host, str) or not SAFE_HOST_RE.match(host):
        raise VastError("E-SSH", f"invalid or unsafe SSH host: {host!r}")
    return host


def validate_port(port: Any) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise VastError("E-SSH", f"invalid SSH port: {port!r}")
    return port


def validate_workdir(workdir: Any) -> str:
    if not isinstance(workdir, str) or "\n" in workdir or "\r" in workdir or "\x00" in workdir:
        raise VastError("E-USAGE", f"invalid remote workdir: {workdir!r}")
    if not workdir.startswith("/"):
        raise VastError(
            "E-USAGE",
            f"remote workdir `{workdir}` must be a clean subdirectory under `/root/`",
        )
    stripped = workdir.rstrip("/")
    # Reject empty interior segments (`//`), `/root` itself, `.`, and `..`.
    parts = stripped.split("/")[1:]
    if len(parts) < 2 or parts[0] != "root":
        raise VastError(
            "E-USAGE",
            f"remote workdir `{workdir}` must be a subdirectory under `/root/` (never `/root` itself)",
        )
    for seg in parts[1:]:
        if seg in ("", ".", "..") or not SAFE_WORKDIR_SEG_RE.match(seg):
            raise VastError(
                "E-USAGE",
                f"remote workdir `{workdir}` contains invalid path segment `{seg}`",
            )
    # Also reject trailing empty double-slashes like `/root/work//`.
    if workdir.endswith("//"):
        raise VastError(
            "E-USAGE",
            f"remote workdir `{workdir}` must not contain repeated slashes",
        )
    return "/" + "/".join(parts)


def validate_package(package: Any) -> str:
    if not isinstance(package, str) or not SAFE_PACKAGE_RE.match(package):
        raise VastError("E-USAGE", f"invalid Cargo package name `{package}`")
    return package


def validate_image(image: Any) -> str:
    if not isinstance(image, str) or not SAFE_IMAGE_RE.match(image) or ".." in image:
        raise VastError("E-USAGE", f"invalid container image name `{image}`")
    return image


def validate_ssh_key_path_str(raw: Any) -> str:
    if (
        not isinstance(raw, str)
        or not raw.strip()
        or raw.startswith("-")
        or any(ch in raw for ch in ("\n", "\r", "\x00"))
    ):
        raise VastError("E-RECEIPT", f"invalid `ssh_key_path`: {raw!r}")
    return raw


def validate_positive_timeout(val: Any, flag: str) -> float:
    if not _is_finite_number(val) or float(val) <= 0.0:
        raise VastError("E-USAGE", f"{flag}={val!r} must be a finite number > 0")
    return float(val)


def validate_offer_query_args(
    *,
    max_dph: Any,
    min_vram_gb: Any,
    disk_gb: Any,
    min_reliability: Any,
    limit: Any = 25,
    enforce_dph_cap: bool = False,
    allow_expensive: bool = False,
) -> None:
    if not _is_finite_number(max_dph) or float(max_dph) <= 0.0:
        raise VastError("E-USAGE", f"--max-dph={max_dph!r} must be a finite number > 0")
    if enforce_dph_cap and float(max_dph) > HARD_MAX_DPH_CAP and not allow_expensive:
        raise VastError(
            "E-USAGE",
            f"--max-dph={max_dph} exceeds safety cap ${HARD_MAX_DPH_CAP:.2f}/hr "
            "(pass --allow-expensive to override)",
        )
    if not _is_positive_int(min_vram_gb) or int(min_vram_gb) > 1024:
        raise VastError("E-USAGE", f"--min-vram-gb={min_vram_gb!r} must be in 1..=1024")
    if not _is_positive_int(disk_gb) or not (20 <= int(disk_gb) <= 1000):
        raise VastError("E-USAGE", f"--disk-gb={disk_gb!r} must be in 20..=1000")
    if not _is_finite_number(min_reliability) or not (0.0 <= float(min_reliability) <= 1.0):
        raise VastError(
            "E-USAGE",
            f"--min-reliability={min_reliability!r} must be finite in [0.0, 1.0]",
        )
    if not _is_positive_int(limit) or not (1 <= int(limit) <= 100):
        raise VastError("E-USAGE", f"--limit={limit!r} must be in 1..=100")


def validate_scenario_path(repo_root: Path, raw_scenario: str) -> str:
    if not raw_scenario or raw_scenario.startswith("-"):
        raise VastError("E-USAGE", f"invalid scenario path `{raw_scenario}`")
    p = Path(raw_scenario)
    if p.is_absolute():
        raise VastError(
            "E-USAGE",
            f"scenario path `{raw_scenario}` must be relative to workspace root `{repo_root}`",
        )
    if ".." in p.parts:
        raise VastError(
            "E-USAGE",
            f"scenario path `{raw_scenario}` must not contain `..` segments",
        )
    full = repo_root / p
    cur = repo_root
    for part in p.parts:
        cur = cur / part
        if cur.is_symlink():
            raise VastError(
                "E-USAGE", f"scenario path `{raw_scenario}` traverses a symlink"
            )
    if not full.is_file():
        raise VastError("E-IO", f"scenario file not found: `{raw_scenario}`")
    resolved = full.resolve()
    try:
        rel = resolved.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise VastError(
            "E-USAGE",
            f"scenario path `{raw_scenario}` escapes workspace root `{repo_root}`",
        ) from exc
    return rel.as_posix()


def validate_pull_dir(repo_root: Path, raw_pull_dir: str) -> Path:
    if not isinstance(raw_pull_dir, str) or not raw_pull_dir.strip():
        raise VastError("E-USAGE", "--pull-dir must not be empty")
    if any(ch in raw_pull_dir for ch in ("\n", "\r", "\x00")):
        raise VastError("E-USAGE", f"invalid --pull-dir `{raw_pull_dir!r}`")
    p = Path(raw_pull_dir)
    if p.is_absolute():
        if p.is_symlink():
            raise VastError("E-USAGE", f"refusing symlink --pull-dir `{p}`")
        target = p
    else:
        if ".." in p.parts:
            raise VastError(
                "E-USAGE", f"relative --pull-dir `{raw_pull_dir}` must not contain `..`"
            )
        cur = repo_root
        for part in p.parts:
            cur = cur / part
            if cur.is_symlink():
                raise VastError(
                    "E-USAGE", f"--pull-dir `{raw_pull_dir}` traverses a symlink"
                )
        target = repo_root / p
        if target.resolve() == repo_root.resolve():
            raise VastError(
                "E-USAGE",
                "--pull-dir must point to a dedicated output subdirectory, not the workspace root",
            )
    if target.exists() and not target.is_dir():
        raise VastError("E-USAGE", f"--pull-dir `{target}` exists and is not a directory")
    return target


def validate_receipt(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise VastError("E-RECEIPT", "receipt JSON must be an object")
    required = {
        "schema_version",
        "instance_id",
        "gpu_name",
        "dph_total",
        "started_at_utc",
        "deadline_utc",
        "ssh_key_path",
        "remote_workdir",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise VastError(
            "E-RECEIPT", f"receipt JSON missing required field(s): {', '.join(missing)}"
        )
    for key in data:
        low = str(key).lower()
        if any(tok in low for tok in ("api_key", "apikey", "token", "secret", "password")):
            raise VastError(
                "E-RECEIPT",
                f"receipt contains forbidden sensitive key `{key}`; refusing to load",
            )
    ver = data["schema_version"]
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise VastError(
            "E-RECEIPT",
            f"unsupported receipt `schema_version`: {ver!r} (expected {SCHEMA_VERSION})",
        )
    if not _is_positive_int(data["instance_id"]):
        raise VastError(
            "E-RECEIPT", f"invalid receipt `instance_id`: {data['instance_id']!r}"
        )
    if not isinstance(data["gpu_name"], str) or not data["gpu_name"].strip():
        raise VastError("E-RECEIPT", f"invalid receipt `gpu_name`: {data['gpu_name']!r}")
    if not _is_finite_number(data["dph_total"]) or float(data["dph_total"]) < 0.0:
        raise VastError("E-RECEIPT", f"invalid receipt `dph_total`: {data['dph_total']!r}")
    parse_utc(data["started_at_utc"])
    parse_utc(data["deadline_utc"])
    validate_ssh_key_path_str(data["ssh_key_path"])
    validate_workdir(data["remote_workdir"])
    if data.get("ssh_host") is not None:
        validate_host(data["ssh_host"])
    if data.get("ssh_port") is not None:
        validate_port(data["ssh_port"])
    return data


def _check_non_symlink_ancestors(parent: Path, *, err_code: str = "E-RECEIPT") -> None:
    if parent.is_symlink():
        raise VastError(err_code, f"refusing symlink directory `{parent}`")
    # Also check immediate missing/existing ancestors up to existing directory.
    cur = parent
    while not cur.exists() and cur != cur.parent:
        if cur.is_symlink():
            raise VastError(err_code, f"refusing symlink ancestor `{cur}`")
        cur = cur.parent
    if cur.is_symlink():
        raise VastError(err_code, f"refusing symlink directory `{cur}`")


def read_receipt(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise VastError("E-RECEIPT", f"refusing symlink receipt path `{path}`")
    if not path.is_file():
        raise VastError(
            "E-NO-RECEIPT",
            f"no active Vast.ai session receipt at `{path}` (run `up` first)",
        )
    try:
        raw = path.read_text(encoding="utf-8")
        data = loads_strict_json(raw)
    except (OSError, ValueError) as exc:
        raise VastError("E-RECEIPT", f"failed to read receipt `{path}`: {exc}") from exc
    return validate_receipt(data)


def write_file_atomic_0600(path: Path, text: str, *, err_code: str = "E-IO") -> None:
    if path.is_symlink():
        raise VastError(err_code, f"refusing to overwrite symlink `{path}`")
    parent = path.parent
    _check_non_symlink_ancestors(parent, err_code=err_code)
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise VastError(err_code, f"refusing symlink directory `{parent}`")
    payload = text.encode("utf-8")
    tmp = parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}.{secrets.token_hex(4)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_receipt_atomic(path: Path, receipt: dict[str, Any]) -> None:
    validate_receipt(receipt)
    if path.is_symlink():
        raise VastError("E-RECEIPT", f"refusing to overwrite symlink `{path}`")
    try:
        write_file_atomic_0600(path, dumps_strict_json(receipt) + "\n", err_code="E-RECEIPT")
    except VastError:
        raise
    except OSError as exc:
        raise VastError("E-RECEIPT", f"failed to write receipt `{path}`: {exc}") from exc


def acquire_up_lock(receipt_path: Path) -> Path:
    """Atomically creates an exclusive lockfile so concurrent `up` calls cannot double-rent."""
    parent = receipt_path.parent
    _check_non_symlink_ancestors(parent, err_code="E-RECEIPT")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.is_symlink():
        raise VastError("E-RECEIPT", f"refusing symlink receipt directory `{parent}`")
    lock_path = parent / f".{receipt_path.name}.lock"
    try:
        fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise VastError(
            "E-RECEIPT-EXISTS",
            f"another `up` operation holds lock `{lock_path}` (wait for it to finish, or verify `status`/`down`)",
        ) from exc
    except OSError as exc:
        raise VastError("E-RECEIPT", f"failed to create lock `{lock_path}`: {exc}") from exc
    try:
        os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return lock_path


def ensure_within_deadline(
    receipt: dict[str, Any], *, now: dt.datetime | None = None, ignore: bool = False
) -> float:
    """Returns minutes remaining until hard deadline; fails loudly if expired."""
    cur = now or utc_now()
    deadline = parse_utc(receipt["deadline_utc"])
    remaining_min = (deadline - cur).total_seconds() / 60.0
    if remaining_min <= 0.0:
        if not ignore:
            raise VastError(
                "E-DEADLINE",
                f"instance {receipt['instance_id']} passed hard teardown deadline "
                f"{receipt['deadline_utc']} ({-remaining_min:.1f} min overdue); "
                "run `scripts/vast_gpu.py down` immediately (or pass --ignore-deadline)",
            )
        log(
            f"WARNING: instance {receipt['instance_id']} is {-remaining_min:.1f} min "
            f"past teardown deadline {receipt['deadline_utc']} (--ignore-deadline set)"
        )
    elif remaining_min <= 15.0:
        log(
            f"WARNING: only {remaining_min:.1f} min left before teardown deadline "
            f"{receipt['deadline_utc']}"
        )
    return remaining_min


def validate_vast_https_url(url: str) -> urllib.parse.ParseResult:
    if not isinstance(url, str) or "\\" in url or any(c in url for c in ("\n", "\r", "\x00")):
        raise VastError("E-API", f"refusing malformed Vast.ai URL `{url!r}`")
    parsed = urllib.parse.urlparse(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise VastError("E-API", f"refusing Vast.ai URL with invalid port: {exc}") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWED_API_HOSTS
        or port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise VastError(
            "E-API",
            f"refusing unsafe Vast.ai API URL (scheme={parsed.scheme!r}, host={parsed.hostname!r}, port={port!r})",
        )
    return parsed


class _SafeVastRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strict HTTPS redirect handler for Vast.ai API requests.

    - Allows only HTTPS on standard port 443 within `ALLOWED_API_HOSTS`, with no userinfo/backslashes.
    - Strips `Host`, `Content-Length`, `Connection`, and strips `Authorization` if host changes.
    - Never re-sends mutating `PUT`/`DELETE` across redirects except same-host `307`/`308`.
    - Honors RFC 9110 `303 See Other` by switching to `GET` with `data=None`.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        orig = urllib.parse.urlparse(req.full_url)
        target_url = urllib.parse.urljoin(req.full_url, newurl)
        parsed = validate_vast_https_url(target_url)

        method = req.get_method().upper()
        same_host = parsed.hostname == orig.hostname

        if method in ("PUT", "DELETE") and not (same_host and code in (307, 308)):
            if code == 303:
                method = "GET"
                data = None
            else:
                raise VastError(
                    "E-API",
                    f"refusing HTTP {code} redirect for mutating {method} request to `{parsed.hostname}`",
                )
        elif code == 303 or (code in (301, 302) and method == "POST"):
            method = "GET"
            data = None
        else:
            data = req.data

        # Copy only explicit safe request headers (never unredirected Host/Content-Length).
        safe_headers: dict[str, str] = {}
        for k, v in req.headers.items():
            kl = k.lower()
            if kl in ("host", "content-length", "connection"):
                continue
            if kl == "authorization" and not same_host:
                continue
            if kl == "content-type" and data is None:
                continue
            safe_headers[k] = v

        return urllib.request.Request(
            target_url,
            data=data,
            headers=safe_headers,
            method=method,
        )


class VastClient:
    """Minimal stdlib HTTPS client for Vast.ai REST API v0."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = API_BASE,
        timeout_s: float = 30.0,
        transport: Callable[[str, str, dict[str, Any] | None], Any] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise VastError(
                "E-AUTH",
                "VAST_API_KEY environment variable is unset or empty",
            )
        parsed = validate_vast_https_url(base_url)
        if parsed.query or parsed.fragment or parsed.params:
            raise VastError("E-API", f"refusing base URL with query/fragment `{base_url}`")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._transport = transport
        self._opener = urllib.request.build_opener(_SafeVastRedirectHandler())

    def _redact(self, text: str, max_len: int = 400) -> str:
        safe = text.replace(self._api_key, "[REDACTED]")
        if len(safe) > max_len:
            return safe[:max_len] + "..."
        return safe

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        allow_empty: bool = False,
    ) -> Any:
        if not path.startswith("/"):
            raise VastError("E-API", f"API path must start with `/`: {path!r}")
        if self._transport is not None:
            return self._transport(method, path, body)
        url = f"{self._base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "scrim-vast-gpu/0.1",
        }
        data: bytes | None = None
        if body is not None:
            data = dumps_strict_json(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                if not raw:
                    if allow_empty:
                        return {}
                    raise VastError(
                        "E-API", f"Vast API {method} {path} returned empty response body"
                    )
                try:
                    return loads_strict_json(raw)
                except ValueError as exc:
                    raise VastError(
                        "E-API",
                        f"Vast API {method} {path} returned non-JSON payload: {self._redact(raw, 200)}",
                    ) from exc
        except VastError:
            raise
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except OSError:
                detail = str(exc.reason)
            raise VastError(
                "E-API",
                f"Vast API {method} {path} failed with HTTP {exc.code}: {self._redact(detail)}",
                http_status=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            raise VastError(
                "E-API",
                f"Vast API {method} {path} network error: {self._redact(str(exc.reason))}",
            ) from exc
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            raise VastError(
                "E-API",
                f"Vast API {method} {path} transport error: {self._redact(str(exc))}",
            ) from exc

    def search_offers(
        self,
        *,
        max_dph: float,
        min_vram_gb: int,
        min_disk_gb: int,
        min_reliability: float,
        gpu_filter: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        validate_offer_query_args(
            max_dph=max_dph,
            min_vram_gb=min_vram_gb,
            disk_gb=min_disk_gb,
            min_reliability=min_reliability,
            limit=limit,
        )
        min_vram_mb = min_vram_gb * 1024
        server_limit = max(limit, 100) if gpu_filter else limit
        payload: dict[str, Any] = {
            "verified": {"eq": True},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "cuda_max_good": {"gte": 12.0},
            "dph_total": {"lte": max_dph},
            "disk_space": {"gte": min_disk_gb},
            "reliability2": {"gte": min_reliability},
            "gpu_ram": {"gte": min_vram_mb},
            "num_gpus": {"eq": 1},
            "order": [["dph_total", "asc"]],
            "type": "on-demand",
            "limit": server_limit,
        }
        resp = self.request("POST", "/bundles/", payload)
        if not isinstance(resp, dict) or not isinstance(resp.get("offers"), list):
            raise VastError("E-API", "Vast /bundles/ returned malformed offers response")
        offers = resp["offers"]
        filtered: list[dict[str, Any]] = []
        needle = gpu_filter.lower().strip() if gpu_filter else None
        for offer in offers:
            if not isinstance(offer, dict):
                continue
            if not _is_positive_int(offer.get("id")):
                continue
            # Enforce client-side checks so misbehaving filters cannot select bad boxes.
            if offer.get("verified") is False:
                continue
            if offer.get("rentable") is False or offer.get("rented") is True:
                continue
            num_gpus = offer.get("num_gpus", 1)
            if isinstance(num_gpus, bool) or num_gpus != 1:
                continue
            gpu_ram = offer.get("gpu_ram")
            if gpu_ram is not None and (
                not _is_finite_number(gpu_ram) or float(gpu_ram) < min_vram_mb
            ):
                continue
            dph = offer.get("dph_total")
            if not _is_finite_number(dph) or float(dph) <= 0.0 or float(dph) > max_dph:
                continue
            disk = offer.get("disk_space")
            if not _is_finite_number(disk) or float(disk) < min_disk_gb:
                continue
            rel = offer.get("reliability2")
            if not _is_finite_number(rel) or float(rel) < min_reliability:
                continue
            gpu_name = str(offer.get("gpu_name", ""))
            if needle and needle not in gpu_name.lower():
                continue
            filtered.append(offer)
        filtered.sort(key=lambda o: (float(o["dph_total"]), int(o["id"])))
        return filtered[:limit]

    def ensure_ssh_key_registered(self, pub_key_text: str) -> bool:
        pub = pub_key_text.strip()
        if "\n" in pub or "\r" in pub or "PRIVATE KEY" in pub.upper():
            raise VastError(
                "E-SSH",
                "SSH public key must be a single-line OpenSSH public key (never a private key)",
            )
        parts = pub.split()
        if len(parts) < 2 or parts[0] not in ALLOWED_SSH_KEY_TYPES:
            raise VastError(
                "E-SSH",
                f"unsupported or malformed SSH public key type: {parts[0] if parts else ''!r}",
            )
        key_body = parts[1]
        if len(key_body) < 32:
            raise VastError("E-SSH", "SSH public key body is unexpectedly short")
        try:
            decoded = base64.b64decode(key_body.encode("ascii"), validate=True)
        except Exception as exc:
            raise VastError("E-SSH", "SSH public key body is not valid base64") from exc
        if len(decoded) < 24:
            raise VastError("E-SSH", "SSH public key decoded payload is too short")

        existing = self.request("GET", "/ssh/")
        if not isinstance(existing, list):
            raise VastError("E-API", "Vast GET /ssh/ returned non-list payload")
        for entry in existing:
            if not isinstance(entry, dict):
                continue
            existing_parts = str(entry.get("public_key", "")).strip().split()
            if len(existing_parts) >= 2 and existing_parts[0] == parts[0] and existing_parts[1] == key_body:
                return False
        self.request("POST", "/ssh/", {"ssh_key": pub})
        return True

    def create_instance(
        self, offer_id: int, *, image: str, disk_gb: int, label: str = "scrim-gpu-worker"
    ) -> int:
        if not _is_positive_int(offer_id):
            raise VastError("E-USAGE", f"invalid offer_id: {offer_id!r}")
        validate_image(image)
        resp = self.request(
            "PUT",
            f"/asks/{offer_id}/",
            {
                "client_id": "me",
                "image": image,
                "disk": disk_gb,
                "ssh_direct": True,
                "runtype": "ssh",
                "label": label,
            },
        )
        if not isinstance(resp, dict) or not resp.get("success"):
            raise VastError(
                "E-API", f"Vast create_instance failed: {self._redact(str(resp))}"
            )
        contract = resp.get("new_contract")
        if not _is_positive_int(contract):
            raise VastError(
                "E-API",
                f"Vast create_instance returned invalid contract id: {self._redact(str(resp))}",
            )
        return int(contract)

    def get_instance(self, instance_id: int) -> dict[str, Any] | None:
        """Looks up ONLY `instance_id` without ever acting on other instances."""
        if not _is_positive_int(instance_id):
            raise VastError("E-USAGE", f"invalid instance_id: {instance_id!r}")
        resp = self.request("GET", "/instances/?owner=me")
        if not isinstance(resp, dict) or not isinstance(resp.get("instances"), list):
            raise VastError(
                "E-API",
                f"Vast GET /instances/ returned malformed payload: {self._redact(str(resp), 200)}",
            )
        for item in resp["instances"]:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            if not isinstance(item_id, bool) and item_id == instance_id:
                return item
        return None

    def destroy_instance(self, instance_id: int) -> dict[str, Any]:
        if not _is_positive_int(instance_id):
            raise VastError("E-USAGE", f"invalid instance_id: {instance_id!r}")
        resp = self.request("DELETE", f"/instances/{instance_id}/", allow_empty=True)
        if isinstance(resp, dict) and resp.get("success") is False:
            raise VastError(
                "E-API",
                f"Vast DELETE /instances/{instance_id}/ rejected: {self._redact(str(resp))}",
            )
        return resp if isinstance(resp, dict) else {"result": resp}


def _common_ssh_args(receipt: dict[str, Any], *, keepalive: bool) -> list[str]:
    port = validate_port(receipt.get("ssh_port"))
    key_path = str(Path(validate_ssh_key_path_str(receipt["ssh_key_path"])).expanduser())
    args = [
        "ssh",
        "-F",
        "/dev/null",
        "-i",
        key_path,
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=15",
    ]
    if keepalive:
        args.extend(
            [
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
            ]
        )
    args.extend(["-p", str(port)])
    return args


def build_ssh_base_args(receipt: dict[str, Any]) -> list[str]:
    host = validate_host(receipt.get("ssh_host"))
    return [*_common_ssh_args(receipt, keepalive=True), "--", f"root@{host}"]


def build_rsync_rsh(receipt: dict[str, Any]) -> str:
    return shlex.join(_common_ssh_args(receipt, keepalive=False))


RSYNC_SYNC_BASE_FLAGS: tuple[str, ...] = (
    "-rtz",
    "--no-links",
    "--no-devices",
    "--no-specials",
)


def build_sync_command(repo_root: Path, receipt: dict[str, Any]) -> list[str]:
    host = validate_host(receipt.get("ssh_host"))
    workdir = validate_workdir(receipt["remote_workdir"])
    # Use `-rtz --no-links --no-devices --no-specials` (not `-a`) so source mtimes
    # are preserved for fast incremental Cargo builds while symlinks never leave the host.
    cmd = [
        "rsync",
        *RSYNC_SYNC_BASE_FLAGS,
        "--delete",
        "-e",
        build_rsync_rsh(receipt),
    ]
    for flt in RSYNC_PROTECT_FILTERS:
        cmd.extend(["--filter", flt])
    for pattern in RSYNC_EXCLUDES:
        cmd.extend(["--exclude", pattern])
    src = f"{repo_root.resolve().as_posix().rstrip('/')}/"
    dst = f"root@{host}:{workdir}/"
    cmd.extend([src, dst])
    return cmd


def build_pull_command(
    receipt: dict[str, Any], remote_out_dir: str, local_run_dir: Path
) -> list[str]:
    host = validate_host(receipt.get("ssh_host"))
    # Strict anti-symlink/device/special flags so a compromised GPU box can NEVER
    # plant symlinks to overwrite or exfiltrate arbitrary local files.
    return [
        "rsync",
        "-rz",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--no-perms",
        "--no-owner",
        "--no-group",
        "-e",
        build_rsync_rsh(receipt),
        f"root@{host}:{remote_out_dir}/",
        f"{local_run_dir.as_posix().rstrip('/')}/",
    ]


def _run_subprocess(
    cmd: list[str], *, timeout_s: float, err_code: str, label: str
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise VastError(
            err_code, f"{label} timed out after {timeout_s:.0f}s"
        ) from exc
    except OSError as exc:
        raise VastError(err_code, f"failed to invoke {label}: {exc}") from exc


def run_ssh(
    receipt: dict[str, Any],
    remote_cmd: str,
    *,
    timeout_s: float = 600.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [*build_ssh_base_args(receipt), remote_cmd]
    proc = _run_subprocess(cmd, timeout_s=timeout_s, err_code="E-SSH", label="ssh")
    if check and proc.returncode != 0:
        raise VastError(
            "E-SSH",
            f"remote SSH command failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:800]}",
        )
    return proc


def build_bootstrap_script(toolchain: str, workdir: str) -> str:
    tc_q = shlex.quote(toolchain)
    wd_q = shlex.quote(workdir)
    return (
        "set -euo pipefail; "
        "export DEBIAN_FRONTEND=noninteractive; "
        f"mkdir -p {wd_q}; "
        "apt-get update -qq; "
        "apt-get install -y -qq --no-install-recommends "
        "libvulkan1 mesa-vulkan-drivers vulkan-tools "
        "libgl1 libegl1 libglvnd0 libxext6 libx11-6 libxcb1 "
        "build-essential pkg-config rsync curl ca-certificates; "
        'if [ ! -x "$HOME/.cargo/bin/rustup" ]; then '
        'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | '
        f"sh -s -- -y --profile minimal --default-toolchain {tc_q} -c rustfmt -c clippy; "
        "else "
        f'"$HOME/.cargo/bin/rustup" toolchain install {tc_q} --profile minimal -c rustfmt -c clippy && '
        f'"$HOME/.cargo/bin/rustup" default {tc_q}; '
        "fi; "
        'export PATH="$HOME/.cargo/bin:$PATH"; '
        "rustc --version; "
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; "
        'vi="$(vulkaninfo --summary)"; '
        "printf '%s\\n' \"$vi\" | grep -E 'deviceName|deviceType|apiVersion' | sed -n '1,12p'"
    )


def summarize_offer(offer: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": offer.get("id"),
        "gpu_name": offer.get("gpu_name"),
        "gpu_ram_mb": offer.get("gpu_ram"),
        "dph_total": round(float(offer.get("dph_total", 0.0)), 4),
        "disk_space_gb": round(float(offer.get("disk_space", 0.0)), 1),
        "reliability": round(float(offer.get("reliability2", 0.0)), 4),
        "cuda_max_good": offer.get("cuda_max_good"),
        "geolocation": offer.get("geolocation"),
    }


def teardown_recorded_instance(
    client: VastClient,
    receipt_path: Path,
    receipt: dict[str, Any],
    *,
    timeout_s: float = DEFAULT_TEARDOWN_TIMEOUT_S,
    poll_interval_s: float = 3.0,
) -> dict[str, Any]:
    timeout_f = validate_positive_timeout(timeout_s, "--timeout")
    inst_id = int(receipt["instance_id"])
    log(f"destroying ONLY recorded instance_id={inst_id}...")
    already_gone = False
    try:
        client.destroy_instance(inst_id)
    except VastError as exc:
        # If the instance was already terminated externally, verify via GET before removing receipt.
        if exc.http_status in (404, 410):
            log(
                f"DELETE /instances/{inst_id}/ returned HTTP {exc.http_status}; "
                "verifying instance absence via Vast API..."
            )
            already_gone = True
        else:
            raise

    deadline = time.monotonic() + timeout_f
    confirmed_gone = False
    last_status: str | None = None
    while True:
        info = client.get_instance(inst_id)
        if info is None:
            confirmed_gone = True
            break
        last_status = str(
            info.get("actual_status", info.get("intended_status", "unknown"))
        )
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_interval_s)

    if not confirmed_gone:
        raise VastError(
            "E-TEARDOWN",
            f"instance {inst_id} still visible in Vast API after {timeout_f:.0f}s "
            f"(last_status={last_status}); receipt kept at `{receipt_path}` — retry `down`",
        )

    receipt_path.unlink(missing_ok=True)
    elapsed_h = max(
        0.0,
        (utc_now() - parse_utc(receipt["started_at_utc"])).total_seconds() / 3600.0,
    )
    est_cost = round(elapsed_h * float(receipt["dph_total"]), 4)
    return {
        "ok": True,
        "destroyed_instance_id": inst_id,
        "confirmed_gone": True,
        "already_gone": already_gone,
        "estimated_cost_usd": est_cost,
        "receipt_removed": True,
    }


def make_client_from_env() -> VastClient:
    return VastClient(os.environ.get("VAST_API_KEY", ""))


def resolve_ssh_key(raw_key: str) -> tuple[Path, Path]:
    validate_ssh_key_path_str(raw_key)
    priv = Path(raw_key).expanduser()
    if priv.is_symlink() or not priv.is_file():
        raise VastError(
            "E-SSH",
            f"SSH private key not found (or symlink) at `{priv}` "
            "(generate one with `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_vast -N ''`)",
        )
    priv_resolved = priv.resolve()
    pub = Path(f"{priv_resolved}.pub")
    if pub.is_symlink() or not pub.is_file():
        raise VastError("E-SSH", f"SSH public key not found (or symlink) at `{pub}`")
    mode = stat.S_IMODE(priv_resolved.stat().st_mode)
    if mode & 0o077:
        raise VastError(
            "E-SSH",
            f"SSH private key `{priv_resolved}` has overly permissive mode {oct(mode)}; "
            f"run `chmod 600 {priv_resolved}`",
        )
    return priv_resolved, pub


def cmd_offers(args: argparse.Namespace) -> dict[str, Any]:
    validate_offer_query_args(
        max_dph=args.max_dph,
        min_vram_gb=args.min_vram_gb,
        disk_gb=args.disk_gb,
        min_reliability=args.min_reliability,
        limit=args.limit,
    )
    client = make_client_from_env()
    offers = client.search_offers(
        max_dph=args.max_dph,
        min_vram_gb=args.min_vram_gb,
        min_disk_gb=args.disk_gb,
        min_reliability=args.min_reliability,
        gpu_filter=args.gpu,
        limit=args.limit,
    )
    return {
        "ok": True,
        "count": len(offers),
        "offers": [summarize_offer(o) for o in offers],
    }


def cmd_up(
    args: argparse.Namespace,
    repo_root: Path,
    receipt_path: Path,
    *,
    client: VastClient | None = None,
) -> dict[str, Any]:
    if receipt_path.exists() or receipt_path.is_symlink():
        raise VastError(
            "E-RECEIPT-EXISTS",
            f"active receipt already exists at `{receipt_path}`; "
            "run `scripts/vast_gpu.py status` or `scripts/vast_gpu.py down` before renting another box",
        )
    validate_offer_query_args(
        max_dph=args.max_dph,
        min_vram_gb=args.min_vram_gb,
        disk_gb=args.disk_gb,
        min_reliability=args.min_reliability,
        enforce_dph_cap=True,
        allow_expensive=args.allow_expensive,
    )
    if not _is_positive_int(args.ttl_minutes) or not (5 <= args.ttl_minutes <= MAX_TTL_MINUTES):
        raise VastError(
            "E-USAGE", f"--ttl-minutes={args.ttl_minutes} must be in 5..={MAX_TTL_MINUTES}"
        )
    boot_timeout = validate_positive_timeout(args.boot_timeout, "--boot-timeout")
    validate_image(args.image)
    workdir = validate_workdir(args.remote_workdir)
    priv_key, pub_key = resolve_ssh_key(args.ssh_key)
    toolchain = read_rust_toolchain_channel(repo_root)

    lock_path = acquire_up_lock(receipt_path)
    try:
        # Re-check receipt existence after holding exclusive lock.
        if receipt_path.exists() or receipt_path.is_symlink():
            raise VastError(
                "E-RECEIPT-EXISTS",
                f"active receipt already exists at `{receipt_path}`; run `status` or `down` first",
            )

        api = client or make_client_from_env()
        offers = api.search_offers(
            max_dph=args.max_dph,
            min_vram_gb=args.min_vram_gb,
            min_disk_gb=args.disk_gb,
            min_reliability=args.min_reliability,
            gpu_filter=args.gpu,
            limit=25,
        )
        if not offers:
            raise VastError(
                "E-NO-OFFERS",
                f"no Vast.ai GPU offers matched max_dph={args.max_dph}, "
                f"min_vram_gb={args.min_vram_gb}, disk_gb={args.disk_gb}, gpu={args.gpu!r}",
            )

        chosen = offers[0]
        offer_id = int(chosen["id"])
        gpu_name = str(chosen.get("gpu_name", "unknown"))
        dph_total = float(chosen["dph_total"])

        try:
            pub_text = pub_key.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise VastError(
                "E-SSH", f"failed to read SSH public key `{pub_key}`: {exc}"
            ) from exc
        registered = api.ensure_ssh_key_registered(pub_text)
        if registered:
            log(f"registered SSH public key `{pub_key}` on Vast.ai account")

        log(
            f"renting offer {offer_id} ({gpu_name}, ${dph_total:.4f}/hr, {args.disk_gb} GB disk)..."
        )
        inst_id = api.create_instance(offer_id, image=args.image, disk_gb=args.disk_gb)

        started = utc_now()
        deadline = started + dt.timedelta(minutes=args.ttl_minutes)
        receipt: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "instance_id": inst_id,
            "gpu_name": gpu_name,
            "dph_total": round(dph_total, 5),
            "ssh_host": None,
            "ssh_port": None,
            "ssh_key_path": str(priv_key),
            "remote_workdir": workdir,
            "started_at_utc": format_utc(started),
            "deadline_utc": format_utc(deadline),
            "bootstrapped": False,
        }

        # Persist receipt IMMEDIATELY; if writing fails or is interrupted, immediately destroy inst_id.
        try:
            write_receipt_atomic(receipt_path, receipt)
        except BaseException:
            log(
                f"CRITICAL: failed to persist receipt for instance_id={inst_id}; "
                "destroying immediately to prevent orphan billing..."
            )
            try:
                api.destroy_instance(inst_id)
            except Exception as td_exc:
                log(
                    f"CRITICAL: emergency destroy failed for instance_id={inst_id}: {td_exc}. "
                    "Destroy it manually in Vast console!"
                )
            raise
    finally:
        lock_path.unlink(missing_ok=True)

    log(f"recorded receipt for instance_id={inst_id} at `{receipt_path}`")

    try:
        boot_deadline = time.monotonic() + boot_timeout
        ssh_host: str | None = None
        ssh_port: int | None = None
        while time.monotonic() < boot_deadline:
            info = api.get_instance(inst_id)
            if info is not None:
                status = str(info.get("actual_status", ""))
                h = info.get("ssh_host")
                p = info.get("ssh_port")
                log(f"instance {inst_id}: status={status!r} ssh={h}:{p}")
                if status == "running" and h and p is not None and not isinstance(p, bool):
                    if isinstance(p, int):
                        p_int = p
                    elif isinstance(p, str):
                        try:
                            p_int = int(p)
                        except ValueError as exc:
                            raise VastError(
                                "E-SSH", f"invalid ssh_port from Vast API: {p!r}"
                            ) from exc
                    else:
                        raise VastError("E-SSH", f"invalid ssh_port type from Vast API: {p!r}")
                    ssh_host = validate_host(str(h))
                    ssh_port = validate_port(p_int)
                    break
            time.sleep(5)

        if not ssh_host or not ssh_port:
            raise VastError(
                "E-BOOT-TIMEOUT",
                f"instance {inst_id} did not expose running SSH within {boot_timeout:.0f}s",
            )

        receipt["ssh_host"] = ssh_host
        receipt["ssh_port"] = ssh_port
        write_receipt_atomic(receipt_path, receipt)

        ssh_ready = False
        probe_out = ""
        ssh_deadline = time.monotonic() + min(120.0, boot_timeout)
        while time.monotonic() < ssh_deadline:
            proc = run_ssh(
                receipt,
                "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; df -h /",
                timeout_s=25,
                check=False,
            )
            if proc.returncode == 0:
                ssh_ready = True
                probe_out = proc.stdout.strip()
                break
            time.sleep(4)

        if not ssh_ready:
            raise VastError(
                "E-SSH",
                f"SSH to root@{ssh_host}:{ssh_port} did not become ready in time",
            )

        bootstrap_summary = ""
        if not args.no_bootstrap:
            log(f"bootstrapping Vulkan + Rust {toolchain} on instance {inst_id}...")
            boot_proc = run_ssh(
                receipt,
                build_bootstrap_script(toolchain, workdir),
                timeout_s=420,
                check=True,
            )
            bootstrap_summary = boot_proc.stdout.strip()
            receipt["bootstrapped"] = True
            write_receipt_atomic(receipt_path, receipt)

        return {
            "ok": True,
            "receipt": receipt,
            "gpu_probe": probe_out,
            "bootstrap_summary": bootstrap_summary,
        }
    except BaseException as exc:
        if not args.keep_on_error:
            log(
                f"startup aborted ({type(exc).__name__}); auto-destroying instance_id={inst_id}..."
            )
            try:
                teardown_recorded_instance(api, receipt_path, receipt)
            except Exception as td_exc:
                log(
                    f"CRITICAL: auto-teardown failed for instance_id={inst_id}: {td_exc}. "
                    "Receipt retained — run `scripts/vast_gpu.py down` manually."
                )
        else:
            log(
                f"--keep-on-error set; instance_id={inst_id} remains running "
                "(remember to run `scripts/vast_gpu.py down`)"
            )
        raise


def cmd_status(_args: argparse.Namespace, receipt_path: Path) -> dict[str, Any]:
    receipt = read_receipt(receipt_path)
    client = make_client_from_env()
    inst_id = int(receipt["instance_id"])
    info = client.get_instance(inst_id)
    now = utc_now()
    elapsed_h = max(0.0, (now - parse_utc(receipt["started_at_utc"])).total_seconds() / 3600.0)
    remaining_min = (parse_utc(receipt["deadline_utc"]) - now).total_seconds() / 60.0
    return {
        "ok": True,
        "receipt": receipt,
        "live": info is not None,
        "actual_status": info.get("actual_status") if info else "not_found",
        "elapsed_minutes": round(elapsed_h * 60.0, 2),
        "remaining_minutes": round(remaining_min, 2),
        "past_deadline": remaining_min <= 0.0,
        "estimated_cost_usd": round(elapsed_h * float(receipt["dph_total"]), 4),
    }


def _sync_with_receipt(repo_root: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    if not receipt.get("ssh_host") or not receipt.get("ssh_port"):
        raise VastError("E-SSH", "receipt has no populated ssh_host/ssh_port")
    workdir = validate_workdir(receipt["remote_workdir"])
    run_ssh(receipt, f"mkdir -p {shlex.quote(workdir)}", timeout_s=30, check=True)
    cmd = build_sync_command(repo_root, receipt)
    log(f"syncing workspace (secret-free) -> root@{receipt['ssh_host']}:{workdir}/")
    proc = _run_subprocess(cmd, timeout_s=300.0, err_code="E-SYNC", label="rsync")
    if proc.returncode != 0:
        raise VastError(
            "E-SYNC",
            f"rsync failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:800]}",
        )
    return {
        "ok": True,
        "instance_id": receipt["instance_id"],
        "remote_workdir": workdir,
        "excluded_patterns": len(RSYNC_EXCLUDES),
    }


def cmd_sync(args: argparse.Namespace, repo_root: Path, receipt_path: Path) -> dict[str, Any]:
    receipt = read_receipt(receipt_path)
    ensure_within_deadline(receipt, ignore=args.ignore_deadline)
    return _sync_with_receipt(repo_root, receipt)


def validate_extra_clip_args(extra: list[str]) -> list[str]:
    tokens = list(extra)
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    cleaned: list[str] = []
    for tok in tokens:
        flag = tok.split("=", 1)[0]
        if flag in RESERVED_CLIP_FLAGS:
            raise VastError(
                "E-USAGE",
                f"do not pass `{flag}` directly to `render`; output paths are managed automatically via `--pull-dir`",
            )
        # `scrim-render` CLI accepts `--backend <val>` (two tokens), not `--backend=<val>`.
        if tok.startswith("--backend="):
            val = tok.split("=", 1)[1]
            if not val:
                raise VastError("E-USAGE", "`--backend=` requires a value (auto|hardware|software)")
            cleaned.extend(["--backend", val])
            continue
        cleaned.append(tok)
    return cleaned


def make_run_tag() -> str:
    return f"clip_{time.time_ns()}_{os.getpid()}_{secrets.token_hex(3)}"


def _regular_file_or_none(path: Path) -> str | None:
    if path.is_symlink():
        raise VastError("E-SECURITY", f"refusing symlinked pulled artifact `{path}`")
    return str(path) if path.is_file() else None


def cmd_render(args: argparse.Namespace, repo_root: Path, receipt_path: Path) -> dict[str, Any]:
    receipt = read_receipt(receipt_path)
    ensure_within_deadline(receipt, ignore=args.ignore_deadline)
    if not receipt.get("ssh_host") or not receipt.get("ssh_port"):
        raise VastError("E-SSH", "receipt has no populated ssh_host/ssh_port")
    package = validate_package(args.package)
    scenario_rel = validate_scenario_path(repo_root, args.scenario)
    pull_dir = validate_pull_dir(repo_root, args.pull_dir)
    extra_clip = validate_extra_clip_args(list(args.clip_args))
    if "--backend" not in extra_clip:
        extra_clip = ["--backend", "hardware", *extra_clip]

    if not args.no_sync:
        _sync_with_receipt(repo_root, receipt)

    workdir = validate_workdir(receipt["remote_workdir"])
    run_tag = make_run_tag()
    remote_out_dir = f"{workdir}/.scrim-out/vast/{run_tag}"
    remote_png = f"{remote_out_dir}/sheet.png"
    remote_inspect = f"{remote_out_dir}/inspect.json"

    cargo_cmd = [
        "cargo",
        "run",
        "--locked",
        "-p",
        package,
        "--",
        "clip",
        scenario_rel,
        "--out",
        remote_png,
        "--inspect-out",
        remote_inspect,
        *extra_clip,
    ]
    remote_shell = (
        'export PATH="$HOME/.cargo/bin:$PATH"; '
        f"cd {shlex.quote(workdir)} && "
        f"mkdir -p {shlex.quote(remote_out_dir)} && "
        f"{shlex.join(cargo_cmd)}"
    )
    log(f"running headless GPU clip on instance {receipt['instance_id']}: {scenario_rel}")
    proc = run_ssh(receipt, remote_shell, timeout_s=600, check=False)

    # Pull artifacts back safely (no symlinks/devices/specials) even on visual check failure.
    try:
        pull_dir.mkdir(parents=True, exist_ok=True)
        local_run_dir = pull_dir / run_tag
        local_run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise VastError(
            "E-IO", f"failed to create local artifact directory under `{pull_dir}`: {exc}"
        ) from exc

    pull_cmd = build_pull_command(receipt, remote_out_dir, local_run_dir)
    pull_proc = _run_subprocess(
        pull_cmd, timeout_s=120.0, err_code="E-SYNC", label="rsync-pull"
    )
    if pull_proc.returncode != 0:
        log(
            f"WARNING: artifact pull rsync exited {pull_proc.returncode}: "
            f"{(pull_proc.stderr or pull_proc.stdout).strip()[:400]}"
        )

    clip_report: Any = None
    if proc.stdout.strip():
        try:
            clip_report = loads_strict_json(proc.stdout)
        except ValueError:
            clip_report = {"raw_stdout": proc.stdout.strip()[:2000]}

    if clip_report is None and proc.returncode != 0:
        raise VastError(
            "E-RENDER-REMOTE",
            f"remote clip failed (exit {proc.returncode}): {proc.stderr.strip()[:1200]}",
        )
    if proc.returncode == 0 and pull_proc.returncode != 0:
        raise VastError(
            "E-SYNC",
            f"render succeeded but pulling artifacts failed (exit {pull_proc.returncode}): "
            f"{(pull_proc.stderr or pull_proc.stdout).strip()[:600]}",
        )

    local_png = local_run_dir / "sheet.png"
    local_inspect = local_run_dir / "inspect.json"
    report_path = local_run_dir / "clip-report.json"
    if isinstance(clip_report, dict):
        if report_path.is_symlink():
            raise VastError(
                "E-SECURITY", f"refusing to write through symlink `{report_path}`"
            )
        write_file_atomic_0600(report_path, dumps_strict_json(clip_report) + "\n")

    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "instance_id": receipt["instance_id"],
        "gpu_name": receipt["gpu_name"],
        "scenario": scenario_rel,
        "local_artifacts": {
            "dir": str(local_run_dir),
            "contact_sheet": _regular_file_or_none(local_png),
            "inspect_json": _regular_file_or_none(local_inspect),
            "clip_report": _regular_file_or_none(report_path),
        },
        "clip": clip_report,
    }


def cmd_exec(args: argparse.Namespace, receipt_path: Path) -> dict[str, Any]:
    timeout_f = validate_positive_timeout(args.timeout, "--timeout")
    receipt = read_receipt(receipt_path)
    ensure_within_deadline(receipt, ignore=args.ignore_deadline)
    if not receipt.get("ssh_host") or not receipt.get("ssh_port"):
        raise VastError("E-SSH", "receipt has no populated ssh_host/ssh_port")
    cmd_tokens = list(args.command)
    if cmd_tokens and cmd_tokens[0] == "--":
        cmd_tokens = cmd_tokens[1:]
    if not cmd_tokens:
        raise VastError("E-USAGE", "usage: vast_gpu.py exec -- <command...>")
    workdir = validate_workdir(receipt["remote_workdir"])
    remote_shell = (
        'export PATH="$HOME/.cargo/bin:$PATH"; '
        f"cd {shlex.quote(workdir)} && {shlex.join(cmd_tokens)}"
    )
    proc = run_ssh(receipt, remote_shell, timeout_s=timeout_f, check=False)
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "instance_id": receipt["instance_id"],
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def cmd_down(args: argparse.Namespace, receipt_path: Path) -> dict[str, Any]:
    timeout_f = validate_positive_timeout(args.timeout, "--timeout")
    receipt = read_receipt(receipt_path)
    client = make_client_from_env()
    return teardown_recorded_instance(
        client, receipt_path, receipt, timeout_s=timeout_f
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vast_gpu.py",
        description="Safe Vast.ai warm GPU helper for headless Scrim Vulkan rendering",
    )
    parser.add_argument(
        "--receipt",
        help="Override gitignored receipt path (default: <repo>/.scrim-out/vast-receipt.json)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_offers = sub.add_parser("offers", help="Search matching Vast.ai GPU offers (read-only)")
    p_offers.add_argument("--gpu", help="Filter by GPU name substring (e.g. 'RTX 3060')")
    p_offers.add_argument("--max-dph", type=float, default=DEFAULT_MAX_DPH)
    p_offers.add_argument("--min-vram-gb", type=int, default=DEFAULT_MIN_VRAM_GB)
    p_offers.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB)
    p_offers.add_argument("--min-reliability", type=float, default=DEFAULT_MIN_RELIABILITY)
    p_offers.add_argument("--limit", type=int, default=10)

    p_up = sub.add_parser("up", help="Rent, record receipt, and bootstrap 1 warm GPU box")
    p_up.add_argument("--gpu", help="Filter by GPU name substring (e.g. 'RTX 3060')")
    p_up.add_argument("--max-dph", type=float, default=DEFAULT_MAX_DPH)
    p_up.add_argument("--allow-expensive", action="store_true")
    p_up.add_argument("--min-vram-gb", type=int, default=DEFAULT_MIN_VRAM_GB)
    p_up.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB)
    p_up.add_argument("--min-reliability", type=float, default=DEFAULT_MIN_RELIABILITY)
    p_up.add_argument("--ttl-minutes", type=int, default=DEFAULT_TTL_MINUTES)
    p_up.add_argument("--image", default=DEFAULT_IMAGE)
    p_up.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p_up.add_argument("--remote-workdir", default=DEFAULT_REMOTE_WORKDIR)
    p_up.add_argument("--boot-timeout", type=int, default=DEFAULT_BOOT_TIMEOUT_S)
    p_up.add_argument("--no-bootstrap", action="store_true")
    p_up.add_argument("--keep-on-error", action="store_true")

    sub.add_parser("status", help="Inspect ONLY our recorded GPU instance status and cost")

    p_sync = sub.add_parser("sync", help="Rsync workspace cleanly (excluding secrets/target)")
    p_sync.add_argument("--ignore-deadline", action="store_true")

    p_render = sub.add_parser(
        "render",
        help="Sync workspace, run headless hardware Vulkan clip, and pull PNG + JSON locally",
    )
    p_render.add_argument("--package", default="scrim-sandbox")
    p_render.add_argument("--pull-dir", default=".scrim-out/vast")
    p_render.add_argument("--no-sync", action="store_true")
    p_render.add_argument("--ignore-deadline", action="store_true")
    p_render.add_argument("scenario", help="Repo-relative scenario TOML path")
    p_render.add_argument(
        "clip_args",
        nargs=argparse.REMAINDER,
        help="Extra flags forwarded to `clip` (place helper flags like --package/--no-sync BEFORE <scenario>)",
    )

    p_exec = sub.add_parser("exec", help="Run a command inside remote_workdir on our GPU box")
    p_exec.add_argument("--timeout", type=float, default=300.0)
    p_exec.add_argument("--ignore-deadline", action="store_true")
    p_exec.add_argument("command", nargs=argparse.REMAINDER)

    p_down = sub.add_parser(
        "down", help="Destroy ONLY our recorded instance_id and confirm billing stopped"
    )
    p_down.add_argument("--timeout", type=float, default=DEFAULT_TEARDOWN_TIMEOUT_S)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        repo_root = find_repo_root()
        receipt_path = (
            Path(args.receipt).expanduser()
            if args.receipt
            else repo_root / ".scrim-out" / "vast-receipt.json"
        )
        if args.subcommand == "offers":
            out = cmd_offers(args)
        elif args.subcommand == "up":
            out = cmd_up(args, repo_root, receipt_path)
        elif args.subcommand == "status":
            out = cmd_status(args, receipt_path)
        elif args.subcommand == "sync":
            out = cmd_sync(args, repo_root, receipt_path)
        elif args.subcommand == "render":
            out = cmd_render(args, repo_root, receipt_path)
        elif args.subcommand == "exec":
            out = cmd_exec(args, receipt_path)
        elif args.subcommand == "down":
            out = cmd_down(args, receipt_path)
        else:
            raise VastError("E-USAGE", f"unknown subcommand `{args.subcommand}`")

        print(dumps_strict_json(out))
        return 0 if out.get("ok", True) else 1
    except VastError as exc:
        print(
            dumps_strict_json({"ok": False, "code": exc.code, "error": exc.message}),
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print(
            dumps_strict_json(
                {
                    "ok": False,
                    "code": "E-INTERRUPTED",
                    "error": "interrupted by user; check `scripts/vast_gpu.py status` / `down`",
                }
            ),
            file=sys.stderr,
        )
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
