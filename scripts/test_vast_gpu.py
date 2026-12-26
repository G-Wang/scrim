#!/usr/bin/env python3
"""Offline unit tests for scripts/vast_gpu.py (zero live API/network calls)."""

from __future__ import annotations

import base64
import datetime as dt
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import vast_gpu  # noqa: E402


class VastGpuTests(unittest.TestCase):
    def _sample_receipt(self, *, inst_id: int = 99001122, ttl_min: int = 60) -> dict:
        started = dt.datetime(2026, 12, 26, 18, 0, 0, tzinfo=dt.timezone.utc)
        deadline = started + dt.timedelta(minutes=ttl_min)
        return {
            "schema_version": vast_gpu.SCHEMA_VERSION,
            "instance_id": inst_id,
            "gpu_name": "RTX 3060",
            "dph_total": 0.085,
            "ssh_host": "ssh5.vast.ai",
            "ssh_port": 24567,
            "ssh_key_path": "/tmp/id_ed25519_vast",
            "remote_workdir": "/root/scrim-work",
            "started_at_utc": vast_gpu.format_utc(started),
            "deadline_utc": vast_gpu.format_utc(deadline),
            "bootstrapped": True,
        }

    def _valid_ed25519_pub(self, label: str = "test@scrim") -> str:
        raw = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00 " + (b"\x42" * 32)
        return f"ssh-ed25519 {base64.b64encode(raw).decode('ascii')} {label}"

    def _make_keypair(self, directory: Path) -> Path:
        priv = directory / "id_ed25519_vast"
        pub = directory / "id_ed25519_vast.pub"
        priv.write_text("DUMMY_KEY_FILE_FOR_UNIT_TEST\n", encoding="utf-8")
        os.chmod(priv, 0o600)
        pub.write_text(self._valid_ed25519_pub() + "\n", encoding="utf-8")
        return priv

    def test_receipt_atomic_write_0600_validation_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt_path = root / "vast-receipt.json"
            rec = self._sample_receipt()
            vast_gpu.write_receipt_atomic(receipt_path, rec)

            mode = stat.S_IMODE(receipt_path.stat().st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(vast_gpu.read_receipt(receipt_path)["instance_id"], 99001122)

            # Reject sensitive keys, bad schema_version, NaN/Inf dph, bad gpu_name/ssh_key_path.
            for patch in (
                {"api_key": "nope"},
                {"schema_version": 999},
                {"schema_version": True},
                {"dph_total": float("nan")},
                {"dph_total": float("inf")},
                {"gpu_name": ""},
                {"ssh_key_path": ""},
                {"ssh_key_path": "-flag"},
                {"ssh_key_path": "/tmp/a\nb"},
                {"ssh_key_path": 123},
            ):
                bad = dict(rec)
                bad.update(patch)
                with self.assertRaises(vast_gpu.VastError) as ctx:
                    vast_gpu.validate_receipt(bad)
                self.assertEqual(ctx.exception.code, "E-RECEIPT", f"patch={patch}")

            # Symlink receipt and symlink parent directory must be rejected.
            link = root / "link.json"
            os.symlink(receipt_path, link)
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.read_receipt(link)
            self.assertEqual(ctx.exception.code, "E-RECEIPT")
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.write_receipt_atomic(link, rec)
            self.assertEqual(ctx.exception.code, "E-RECEIPT")

            real_dir = root / "real_dir"
            real_dir.mkdir()
            sym_dir = root / "sym_dir"
            os.symlink(real_dir, sym_dir)
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.write_receipt_atomic(sym_dir / "vast-receipt.json", rec)
            self.assertEqual(ctx.exception.code, "E-RECEIPT")

    def test_teardown_destroys_only_recorded_instance_handles_404_and_rejects_bad_json(self) -> None:
        other_id = 11111111
        our_id = 22222222
        state = {
            "instances": [
                {"id": other_id, "actual_status": "running"},
                {"id": our_id, "actual_status": "running"},
            ]
        }
        deleted_ids: list[int] = []

        def fake_transport(method: str, path: str, body):
            if method == "DELETE" and path.startswith("/instances/"):
                target = int(path.strip("/").split("/")[-1])
                deleted_ids.append(target)
                state["instances"] = [i for i in state["instances"] if i["id"] != target]
                return {"success": True}
            if method == "GET" and path.startswith("/instances/"):
                return {"instances": list(state["instances"])}
            raise AssertionError(f"unexpected API call: {method} {path}")

        client = vast_gpu.VastClient("dummy-test-key", transport=fake_transport)
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "vast-receipt.json"
            rec = self._sample_receipt(inst_id=our_id)
            vast_gpu.write_receipt_atomic(receipt_path, rec)

            res = vast_gpu.teardown_recorded_instance(
                client, receipt_path, rec, timeout_s=5.0, poll_interval_s=0.01
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["destroyed_instance_id"], our_id)
            self.assertTrue(res["confirmed_gone"])
            self.assertFalse(res["already_gone"])
            self.assertFalse(receipt_path.exists())
            self.assertEqual(deleted_ids, [our_id])
            self.assertEqual([i["id"] for i in state["instances"]], [other_id])

        # P0 #2: Malformed GET /instances/ responses must NEVER confirm teardown or delete receipt!
        for bad_resp in (
            {"raw": "<html>502 Bad Gateway</html>"},
            {"error": "rate limited"},
            {"instances": None},
            [],
        ):
            def bad_get_transport(method: str, path: str, body, payload=bad_resp):
                if method == "DELETE":
                    return {"success": True}
                return payload

            bad_client = vast_gpu.VastClient("dummy-test-key", transport=bad_get_transport)
            with tempfile.TemporaryDirectory() as tmp:
                receipt_path = Path(tmp) / "vast-receipt.json"
                rec = self._sample_receipt(inst_id=our_id)
                vast_gpu.write_receipt_atomic(receipt_path, rec)
                with self.assertRaises(vast_gpu.VastError) as ctx:
                    vast_gpu.teardown_recorded_instance(
                        bad_client, receipt_path, rec, timeout_s=1.0, poll_interval_s=0.01
                    )
                self.assertEqual(ctx.exception.code, "E-API")
                self.assertTrue(receipt_path.is_file(), f"receipt deleted for payload {bad_resp!r}")

        # P1 #3: HTTP 404 on DELETE confirms via GET: succeeds if absent, fails if still present.
        def del_404_gone(method: str, path: str, body):
            if method == "DELETE":
                raise vast_gpu.VastError("E-API", "not found", http_status=404)
            return {"instances": [{"id": other_id, "actual_status": "running"}]}

        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "vast-receipt.json"
            rec = self._sample_receipt(inst_id=our_id)
            vast_gpu.write_receipt_atomic(receipt_path, rec)
            res = vast_gpu.teardown_recorded_instance(
                vast_gpu.VastClient("dummy-test-key", transport=del_404_gone),
                receipt_path,
                rec,
                timeout_s=2.0,
                poll_interval_s=0.01,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["already_gone"])
            self.assertFalse(receipt_path.exists())

        def del_404_still_there(method: str, path: str, body):
            if method == "DELETE":
                raise vast_gpu.VastError("E-API", "not found", http_status=404)
            return {"instances": [{"id": our_id, "actual_status": "running"}]}

        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "vast-receipt.json"
            rec = self._sample_receipt(inst_id=our_id)
            vast_gpu.write_receipt_atomic(receipt_path, rec)
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.teardown_recorded_instance(
                    vast_gpu.VastClient("dummy-test-key", transport=del_404_still_there),
                    receipt_path,
                    rec,
                    timeout_s=0.05,
                    poll_interval_s=0.01,
                )
            self.assertEqual(ctx.exception.code, "E-TEARDOWN")
            self.assertTrue(receipt_path.is_file())

        # Invalid timeout_s rejected loudly.
        for bad_t in (0.0, -5.0, float("nan"), float("inf")):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.teardown_recorded_instance(
                    client, Path("/tmp/unused"), self._sample_receipt(), timeout_s=bad_t
                )
            self.assertEqual(ctx.exception.code, "E-USAGE")

    def test_offer_filtering_and_nan_inf_caps(self) -> None:
        fake_offers = [
            {"id": 1, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.30, "disk_space": 100, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 2, "gpu_name": "RTX 4060", "gpu_ram": 8192, "dph_total": 0.12, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 3, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.09, "disk_space": 20, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 4, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.10, "disk_space": 60, "reliability2": 0.91, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 5, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.11, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 6, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.08, "disk_space": 80, "reliability2": 0.995, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            # Malicious / out-of-spec API offers must be filtered out client-side:
            {"id": 7, "gpu_name": "RTX 3060", "gpu_ram": 4096, "dph_total": 0.05, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 8, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.05, "disk_space": 80, "reliability2": 0.99, "verified": False, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 9, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.05, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": True, "num_gpus": 1},
            {"id": 10, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.05, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 4},
            {"id": 11, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": float("nan"), "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": True, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": 0.05, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
            {"id": 12, "gpu_name": "RTX 3060", "gpu_ram": 12288, "dph_total": True, "disk_space": 80, "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "num_gpus": 1},
        ]

        seen_payloads: list[dict] = []

        def fake_bundles(m, p, b):
            seen_payloads.append(b)
            return {"offers": fake_offers}

        client = vast_gpu.VastClient("dummy-test-key", transport=fake_bundles)
        matched = client.search_offers(
            max_dph=0.20,
            min_vram_gb=8,
            min_disk_gb=40,
            min_reliability=0.98,
            gpu_filter="3060",
            limit=1,
        )
        self.assertEqual([o["id"] for o in matched], [6])
        self.assertGreaterEqual(seen_payloads[-1]["limit"], 100)

        matched_all = client.search_offers(
            max_dph=0.20,
            min_vram_gb=8,
            min_disk_gb=40,
            min_reliability=0.98,
            gpu_filter="3060",
            limit=10,
        )
        self.assertEqual([o["id"] for o in matched_all], [6, 5])

        # P0 #5: NaN / Inf / out-of-range query args rejected loudly.
        for kwargs in (
            {"max_dph": float("nan"), "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 0.98},
            {"max_dph": float("inf"), "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 0.98},
            {"max_dph": 0.0, "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 0.98},
            {"max_dph": 6.0, "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 0.98, "enforce_dph_cap": True},
            {"max_dph": 0.2, "min_vram_gb": 8, "disk_gb": 40, "min_reliability": float("nan")},
            {"max_dph": 0.2, "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 1.2},
            {"max_dph": 0.2, "min_vram_gb": 0, "disk_gb": 40, "min_reliability": 0.98},
            {"max_dph": 0.2, "min_vram_gb": 8, "disk_gb": 10, "min_reliability": 0.98},
            {"max_dph": 0.2, "min_vram_gb": 8, "disk_gb": 40, "min_reliability": 0.98, "limit": 0},
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.validate_offer_query_args(**kwargs)
            self.assertEqual(ctx.exception.code, "E-USAGE", f"kwargs={kwargs}")

    def test_sync_and_pull_commands_hardened_and_case_insensitive_excludes(self) -> None:
        rec = self._sample_receipt()
        sync_cmd = vast_gpu.build_sync_command(Path("/workspace/scrim"), rec)
        self.assertNotIn("-az", sync_cmd)
        self.assertIn("-rtz", sync_cmd)
        self.assertIn("--no-links", sync_cmd)
        self.assertIn("--no-devices", sync_cmd)
        self.assertIn("--no-specials", sync_cmd)
        for flt in ("P target/", "P examples/outside/target/", "P .scrim-out/"):
            self.assertIn(flt, sync_cmd)

        # Case-insensitive exclude patterns cover uppercase & mixed-case secret filenames.
        self.assertIn(vast_gpu._ci_glob("*secret*"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("*.pem"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("*.key"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob(".env"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob(".env.*"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("*.env"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob(".envrc"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("id_ecdsa*"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("*credential*"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("*apikey*"), sync_cmd)
        self.assertIn(vast_gpu._ci_glob("examples/outside/target/"), sync_cmd)

        # Pull command refuses symlinks/devices/specials/perms/owner/group.
        pull_cmd = vast_gpu.build_pull_command(
            rec, "/root/scrim-work/.scrim-out/vast/clip_1", Path("/tmp/out/clip_1")
        )
        self.assertNotIn("-az", pull_cmd)
        for flag in ("--no-links", "--no-devices", "--no-specials", "--no-perms", "--no-owner", "--no-group"):
            self.assertIn(flag, pull_cmd)

        # SSH hardening flags present in both ssh and rsync -e.
        ssh_args = vast_gpu.build_ssh_base_args(rec)
        rsh = vast_gpu.build_rsync_rsh(rec)
        for opt in ("ForwardAgent=no", "ForwardX11=no", "ClearAllForwardings=yes", "/dev/null"):
            self.assertIn(opt, ssh_args)
            self.assertIn(opt, rsh)

        # Real rsync test: secrets/symlinks/outside target never sync, and repeated sync preserves inode + mtime.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.mkdir()
            dst.mkdir()
            safe = src / "safe.rs"
            safe.write_text("fn main() {}\n", encoding="utf-8")
            # Stamp an older mtime so preserving timestamps differs noticeably from wall-clock time.
            os.utime(safe, (1_700_000_000, 1_700_000_000))
            (src / "SECRET.txt").write_text("topsecret\n", encoding="utf-8")
            (src / ".ENV").write_text("KEY=1\n", encoding="utf-8")
            (src / ".envrc").write_text("export X=1\n", encoding="utf-8")
            (src / "cert.PEM").write_text("PEM\n", encoding="utf-8")
            (src / "vast_api_key").write_text("k\n", encoding="utf-8")
            (src / "id_ecdsa").write_text("priv\n", encoding="utf-8")
            (src / "examples" / "outside" / "target").mkdir(parents=True)
            (src / "examples" / "outside" / "target" / "artifact.bin").write_bytes(b"123")
            ext_secret = Path(tmp) / "outside_secret.txt"
            ext_secret.write_text("leaked\n", encoding="utf-8")
            os.symlink(ext_secret, src / "sneaky_link.txt")

            real_cmd = ["rsync", *vast_gpu.RSYNC_SYNC_BASE_FLAGS]
            for pat in vast_gpu.RSYNC_EXCLUDES:
                real_cmd.extend(["--exclude", pat])
            real_cmd.extend([f"{src.as_posix()}/", f"{dst.as_posix()}/"])
            subprocess.run(real_cmd, text=True, capture_output=True, check=True)
            self.assertTrue((dst / "safe.rs").is_file())
            self.assertFalse((dst / "examples" / "outside" / "target").exists())
            for forbidden in ("SECRET.txt", ".ENV", ".envrc", "cert.PEM", "vast_api_key", "id_ecdsa", "sneaky_link.txt"):
                self.assertFalse((dst / forbidden).exists(), f"`{forbidden}` leaked into dst!")

            st1 = (dst / "safe.rs").stat()
            self.assertEqual(int(st1.st_mtime), 1_700_000_000)
            subprocess.run(real_cmd, text=True, capture_output=True, check=True)
            st2 = (dst / "safe.rs").stat()
            self.assertEqual(st1.st_ino, st2.st_ino)
            self.assertEqual(st1.st_mtime_ns, st2.st_mtime_ns)

    def test_ssh_key_registration_blocks_private_keys_and_uses_exact_match(self) -> None:
        posted: list[str] = []
        valid_pub = self._valid_ed25519_pub("me@host")
        valid_body = valid_pub.split()[1]

        def transport(method: str, path: str, body):
            if method == "GET" and path == "/ssh/":
                return [{"public_key": f"ssh-ed25519 {valid_body} existing@host"}]
            if method == "POST" and path == "/ssh/":
                posted.append(body["ssh_key"])
                return {"success": True}
            raise AssertionError(f"unexpected {method} {path}")

        client = vast_gpu.VastClient("dummy-test-key", transport=transport)
        # Exact match returns False without POSTing.
        self.assertFalse(client.ensure_ssh_key_registered(valid_pub))
        self.assertEqual(posted, [])

        # Private keys, multiline keys, unknown key types, bad base64, short body MUST fail with zero POSTs.
        for bad_key in (
            "-----BEGIN OPENSSH PRIVATE KEY-----\nabcdef\n-----END OPENSSH PRIVATE KEY-----",
            "ssh-ed25519 " + valid_body + "\nextra-line",
            "ssh-unknown " + valid_body,
            "ssh-ed25519 short",
            "ssh-ed25519 " + ("!" * 48),
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                client.ensure_ssh_key_registered(bad_key)
            self.assertEqual(ctx.exception.code, "E-SSH")
        self.assertEqual(posted, [])

    def test_safe_redirect_handler_blocks_downgrades_cross_host_auth_and_mutating_redirects(self) -> None:
        handler = vast_gpu._SafeVastRedirectHandler()
        base_req = urllib.request.Request(
            "https://console.vast.ai/api/v0/asks/123/",
            data=b'{"disk":40}',
            headers={
                "Authorization": "Bearer supersecret",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="PUT",
        )
        base_req.add_unredirected_header("Host", "console.vast.ai")
        base_req.add_unredirected_header("Content-Length", "11")

        # Unsafe targets must raise E-API.
        for bad_url in (
            "http://console.vast.ai/api/v0/asks/123/",
            "https://evil.example.com/api/v0/asks/123/",
            "https://console.vast.ai.evil.com/api/v0/asks/123/",
            "https://console.vast.ai:8443/api/v0/asks/123/",
            "https://user:pass@console.vast.ai/api/v0/asks/123/",
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                handler.redirect_request(base_req, None, 307, "Temp", {}, bad_url)
            self.assertEqual(ctx.exception.code, "E-API", f"bad_url={bad_url}")

        # 303 after PUT downgrades to GET with no body and strips Host/Content-Length/Content-Type.
        r303 = handler.redirect_request(
            base_req, None, 303, "See Other", {}, "https://console.vast.ai/api/v0/done/"
        )
        self.assertEqual(r303.get_method(), "GET")
        self.assertIsNone(r303.data)
        self.assertNotIn("Host", r303.headers)
        self.assertNotIn("Content-length", r303.headers)
        self.assertNotIn("Content-type", r303.headers)

        # Cross-host redirect on GET strips Authorization and stale Host.
        get_req = urllib.request.Request(
            "https://console.vast.ai/api/v0/instances/",
            headers={"Authorization": "Bearer supersecret", "Accept": "application/json"},
            method="GET",
        )
        get_req.add_unredirected_header("Host", "console.vast.ai")
        r_cross = handler.redirect_request(
            get_req, None, 302, "Found", {}, "https://cloud.vast.ai/api/v0/instances/"
        )
        self.assertNotIn("Authorization", r_cross.headers)
        self.assertNotIn("Host", r_cross.headers)

        # Cross-host 307 for mutating PUT is refused.
        with self.assertRaises(vast_gpu.VastError) as ctx:
            handler.redirect_request(
                base_req, None, 307, "Temp", {}, "https://cloud.vast.ai/api/v0/asks/123/"
            )
        self.assertEqual(ctx.exception.code, "E-API")

    def test_api_key_is_redacted_in_errors_and_non_json_200_fails(self) -> None:
        secret = "vast_live_secret_token_987654321"
        client = vast_gpu.VastClient(secret)

        # 1. HTTPError echoing secret must redact it.
        err_fp = io.BytesIO(f"invalid bearer {secret}".encode("utf-8"))
        http_err = urllib.error.HTTPError(
            "https://console.vast.ai/api/v0/ssh/", 401, "Unauthorized", {}, err_fp
        )
        with mock.patch.object(client._opener, "open", side_effect=http_err):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                client.request("GET", "/ssh/")
        self.assertEqual(ctx.exception.code, "E-API")
        self.assertNotIn(secret, ctx.exception.message)
        self.assertIn("[REDACTED]", ctx.exception.message)

        # 2. Non-JSON 200 HTML response must fail loudly (never return {"raw": ...}).
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"<html>502 Bad Gateway</html>"

        with mock.patch.object(client._opener, "open", return_value=FakeResp()):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                client.request("GET", "/instances/?owner=me")
        self.assertEqual(ctx.exception.code, "E-API")

        # 3. Socket TimeoutError during read is wrapped in VastError("E-API").
        with mock.patch.object(client._opener, "open", side_effect=TimeoutError("timed out")):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                client.request("GET", "/ssh/")
        self.assertEqual(ctx.exception.code, "E-API")

    def test_up_lock_race_receipt_failure_and_keyboard_interrupt_auto_teardown(self) -> None:
        repo_root = vast_gpu.find_repo_root()
        parser = vast_gpu.build_parser()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priv = self._make_keypair(root)
            receipt_path = root / "vast-receipt.json"

            # 1. Existing lockfile prevents double-rent without calling create_instance.
            lock = vast_gpu.acquire_up_lock(receipt_path)
            created: list[int] = []
            client = vast_gpu.VastClient(
                "dummy",
                transport=lambda m, p, b: created.append(1) or {},
            )
            args = parser.parse_args(
                ["--receipt", str(receipt_path), "up", "--ssh-key", str(priv)]
            )
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.cmd_up(args, repo_root, receipt_path, client=client)
            self.assertEqual(ctx.exception.code, "E-RECEIPT-EXISTS")
            self.assertEqual(created, [])
            lock.unlink()

            # 2. If write_receipt_atomic fails right after create_instance, destroy_instance is called immediately.
            destroyed: list[int] = []
            valid_offer = {
                "id": 42,
                "gpu_name": "RTX 3060",
                "gpu_ram": 12288,
                "dph_total": 0.08,
                "disk_space": 80,
                "reliability2": 0.99,
                "verified": True,
                "rentable": True,
                "rented": False,
                "num_gpus": 1,
            }

            def transport_up(method: str, path: str, body):
                if method == "POST" and path == "/bundles/":
                    return {"offers": [valid_offer]}
                if method == "GET" and path == "/ssh/":
                    return []
                if method == "POST" and path == "/ssh/":
                    return {"success": True}
                if method == "PUT" and path == "/asks/42/":
                    return {"success": True, "new_contract": 77777}
                if method == "DELETE" and path == "/instances/77777/":
                    destroyed.append(77777)
                    return {"success": True}
                if method == "GET" and path.startswith("/instances/"):
                    return {"instances": []}
                raise AssertionError(f"unexpected {method} {path}")

            api = vast_gpu.VastClient("dummy", transport=transport_up)
            with mock.patch.object(vast_gpu, "write_receipt_atomic", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    vast_gpu.cmd_up(args, repo_root, receipt_path, client=api)
            self.assertEqual(destroyed, [77777])

            # 3. KeyboardInterrupt during boot polling triggers auto-teardown and removes receipt.
            destroyed.clear()
            with mock.patch.object(vast_gpu.time, "sleep", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    vast_gpu.cmd_up(args, repo_root, receipt_path, client=api)
            self.assertEqual(destroyed, [77777])
            self.assertFalse(receipt_path.exists())

    def test_validators_reject_trailing_newlines_root_wipe_symlinks_and_reserved_flags(self) -> None:
        # Trailing newlines and colons rejected.
        for bad_host in ("", "-oProxyCommand=evil", "host;rm -rf /", "a b", "ssh5.vast.ai\n", "2001:db8::1"):
            with self.assertRaises(vast_gpu.VastError):
                vast_gpu.validate_host(bad_host)

        # P0 #4: `/root`, `/root/`, `/root///`, `/root/.`, `/root/./work`, trailing newline all rejected!
        for bad_wd in (
            "/tmp/work",
            "/root",
            "/root/",
            "/root///",
            "/root/.",
            "/root/./work",
            "/root/../etc",
            "/root/a//b",
            "/root/a;b",
            "/root/scrim-work\n",
            "relative",
        ):
            with self.assertRaises(vast_gpu.VastError, msg=f"should reject `{bad_wd!r}`"):
                vast_gpu.validate_workdir(bad_wd)
        self.assertEqual(vast_gpu.validate_workdir("/root/scrim-work/"), "/root/scrim-work")

        for bad_pkg in ("", "-p", "foo;bar", "../evil", "scrim-sandbox\n"):
            with self.assertRaises(vast_gpu.VastError):
                vast_gpu.validate_package(bad_pkg)

        for bad_img in ("", "nvidia/cuda bad", "nvidia/cuda\n", "../img"):
            with self.assertRaises(vast_gpu.VastError):
                vast_gpu.validate_image(bad_img)

        # Leading `--` stripped, `--backend=hardware` normalized to two tokens, reserved flags rejected.
        self.assertEqual(
            vast_gpu.validate_extra_clip_args(["--", "--frames", "4", "--backend=hardware"]),
            ["--frames", "4", "--backend", "hardware"],
        )
        with self.assertRaises(vast_gpu.VastError) as ctx:
            vast_gpu.validate_extra_clip_args(["--", "--frames", "4", "--out=foo.png"])
        self.assertEqual(ctx.exception.code, "E-USAGE")

        # Unique run tags even within the same second.
        self.assertNotEqual(vast_gpu.make_run_tag(), vast_gpu.make_run_tag())

        # Bootstrap script avoids `| head -n` under pipefail (no SIGPIPE 141).
        boot_sh = vast_gpu.build_bootstrap_script("1.100.0", "/root/scrim-work")
        self.assertNotIn("| head -n", boot_sh)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "scenarios").mkdir()
            valid = repo / "scenarios" / "ok.toml"
            valid.write_text("name = 'ok'\n", encoding="utf-8")
            self.assertEqual(
                vast_gpu.validate_scenario_path(repo, "scenarios/ok.toml"),
                "scenarios/ok.toml",
            )
            for bad_sc in ("/etc/passwd", "../outside.toml", "-flag.toml", "missing.toml"):
                with self.assertRaises(vast_gpu.VastError):
                    vast_gpu.validate_scenario_path(repo, bad_sc)
            link = repo / "scenarios" / "link.toml"
            os.symlink(valid, link)
            with self.assertRaises(vast_gpu.VastError):
                vast_gpu.validate_scenario_path(repo, "scenarios/link.toml")

            # Pull-dir guards: reject empty, repo root, `..`, and symlinks.
            for bad_pull in ("", "   ", ".", "../escape"):
                with self.assertRaises(vast_gpu.VastError):
                    vast_gpu.validate_pull_dir(repo, bad_pull)
            sym_pull = repo / "sym_pull"
            os.symlink(repo / "scenarios", sym_pull)
            with self.assertRaises(vast_gpu.VastError):
                vast_gpu.validate_pull_dir(repo, "sym_pull")

            # Pulled symlinked artifact detection (P0 #1).
            pulled_link = repo / "sheet.png"
            os.symlink(valid, pulled_link)
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu._regular_file_or_none(pulled_link)
            self.assertEqual(ctx.exception.code, "E-SECURITY")

    def test_deadline_and_subprocess_error_wrapping_and_doc_cli_parse(self) -> None:
        rec = self._sample_receipt(ttl_min=60)
        before = dt.datetime(2026, 12, 26, 18, 30, 0, tzinfo=dt.timezone.utc)
        self.assertAlmostEqual(vast_gpu.ensure_within_deadline(rec, now=before), 30.0)
        after = dt.datetime(2026, 12, 26, 19, 5, 0, tzinfo=dt.timezone.utc)
        with self.assertRaises(vast_gpu.VastError) as ctx:
            vast_gpu.ensure_within_deadline(rec, now=after)
        self.assertEqual(ctx.exception.code, "E-DEADLINE")
        self.assertLess(vast_gpu.ensure_within_deadline(rec, now=after, ignore=True), 0.0)

        # Subprocess TimeoutExpired / FileNotFoundError wrapped cleanly.
        with mock.patch.object(
            vast_gpu.subprocess, "run", side_effect=subprocess.TimeoutExpired(["ssh"], 1)
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.run_ssh(rec, "echo hi", timeout_s=1)
            self.assertEqual(ctx.exception.code, "E-SSH")
        with mock.patch.object(
            vast_gpu.subprocess, "run", side_effect=FileNotFoundError("no ssh")
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.run_ssh(rec, "echo hi", timeout_s=1)
            self.assertEqual(ctx.exception.code, "E-SSH")

        # Docs example invocation parses cleanly (helper flags before <scenario>).
        parser = vast_gpu.build_parser()
        parsed = parser.parse_args(
            [
                "render",
                "--package",
                "scrim-sandbox",
                "examples/sandbox/scenarios/courtyard.toml",
                "--frames",
                "4",
                "--width",
                "640",
                "--height",
                "360",
                "--cols",
                "2",
                "--check",
                "not_blank",
            ]
        )
        self.assertEqual(parsed.package, "scrim-sandbox")
        self.assertEqual(parsed.scenario, "examples/sandbox/scenarios/courtyard.toml")
        self.assertEqual(parsed.clip_args[:2], ["--frames", "4"])

    def test_reads_rust_toolchain_and_rejects_bad_api_base(self) -> None:
        repo_root = vast_gpu.find_repo_root()
        channel = vast_gpu.read_rust_toolchain_channel(repo_root)
        self.assertRegex(channel, r"^\d+\.\d+\.\d+$")

        for bad_base in (
            "http://console.vast.ai/api/v0",
            "https://evil.example.com/api/v0",
            "https://console.vast.ai:8443/api/v0",
            "https://console.vast.ai:abc/api/v0",
            "https://u:p@console.vast.ai/api/v0",
            "https://console.vast.ai/api/v0?foo=1",
        ):
            with self.assertRaises(vast_gpu.VastError) as ctx:
                vast_gpu.VastClient("dummy", base_url=bad_base)
            self.assertEqual(ctx.exception.code, "E-API", f"bad_base={bad_base}")


if __name__ == "__main__":
    unittest.main()
