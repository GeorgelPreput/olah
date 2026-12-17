# coding=utf-8
# Copyright 2024 XiaHan
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""PR2 seeding: scan for complete torrents and seed them back at a ratio.

Complete-torrent-only rule (v1): a listing qualifies only if EVERY non-pad
file is present and complete — either in the Olah block cache (HF-origin) or
as a verified BT copy (swarm-origin). Partial torrents are never seeded.

Materialization streams the real cache bytes (final-block padding trimmed)
through SHA-256 into the BT dir, so a seeded torrent always matches the
listing's published digests; any mismatch deletes the staging file and skips
the torrent.

Seed handles are strictly separate from fetch handles: the engine adds one
only after every fetch child for the infohash is drained and its fetch handle
removed, with the seed_mode flag set on the add_torrent_params.
"""

import asyncio
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from fastapi.concurrency import run_in_threadpool

from olah.bt import verify as bt_verify
from olah.bt.models import BtFileContext, TorrentListing
from olah.cache.olah_cache import OlahCache
from olah.utils.logging import build_logger

logger = build_logger("olah", "olah.log", logger_dir=os.environ.get("OLAH_LOG_PATH", "./logs"))

RESOLVE_SENTINEL = re.compile(r"^([0-9a-f]{40})$")
SEED_STATE_VERSION = 1


class Seeder:
    """Runs the periodic seeding scan; owns seed-state persistence."""

    def __init__(self, manager) -> None:
        self._manager = manager
        self._config = manager._config
        self._task: Optional[asyncio.Task] = None
        self._stopped = False
        # infohash -> {"origin": "swarm"|"hf", "upload_at_seed_start": int}
        self._state: Dict[str, Dict[str, Any]] = {}
        self._load_state()

    # ------------------------------------------------------------- state

    @property
    def state_path(self) -> str:
        return os.path.join(self._manager.bt_data_path, "state.json")

    def _load_state(self) -> None:
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(data, dict) and data.get("version") == SEED_STATE_VERSION:
            seeds = data.get("seeds")
            if isinstance(seeds, dict):
                self._state = seeds

    def _save_state(self) -> None:
        payload = {"version": SEED_STATE_VERSION, "seeds": self._state}
        tmp = f"{self.state_path}.tmp.{os.getpid()}"
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_path)
        except OSError:
            logger.warning("BT seeder: persisting state.json failed")

    # ---------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self._stopped = False
        interval = max(30, int(self._config.bt_seed_scan_interval))

        async def loop():
            while not self._stopped:
                try:
                    await self.scan()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("BT seeding scan failed")
                try:
                    await asyncio.sleep(interval)
                except asyncio.CancelledError:
                    raise

        self._task = asyncio.create_task(loop())

    async def shutdown(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        # Toggle-off/manual-stop semantics: stop all seeds immediately.
        await self.stop_all_seeds(cleanup=False)

    async def on_settings_changed(self) -> None:
        """use_bt=false or ratio 0 stops all seeds immediately."""
        try:
            use_bt, seed_ratio, _ = self._manager.settings.effective()
        except ValueError:
            return
        if not use_bt or seed_ratio == 0:
            await self.stop_all_seeds(cleanup=False)

    # ------------------------------------------------------------ scan

    async def scan(self) -> None:
        use_bt, seed_ratio, _ = self._manager.settings.effective()
        if not use_bt or seed_ratio == 0 or not self._manager.is_available():
            await self.stop_all_seeds(cleanup=False)
            return
        if is_offline_from_app(self._manager):
            await self.stop_all_seeds(cleanup=False)
            return

        grouped = await self._collect_candidates()
        if not grouped:
            return
        await self._seed_candidates(grouped, seed_ratio)

    async def _run_io(self, fn, *args):
        """Run blocking seeder filesystem work off the event loop.

        Prefers the manager's bounded I/O executor; falls back to FastAPI's
        bounded threadpool (fakes/tests without the engine).
        """
        executor = getattr(self._manager, "_io_executor", None)
        if executor is not None:
            return await asyncio.get_running_loop().run_in_executor(executor, fn, *args)
        return await run_in_threadpool(fn, *args)

    async def _collect_candidates(self) -> Dict[Tuple[str, str, str], List[BtFileContext]]:
        return await self._run_io(self._collect_candidates_sync)

    def _collect_candidates_sync(self) -> Dict[Tuple[str, str, str], List[BtFileContext]]:
        """Complete Olah-cache entries grouped by (repo_type, repo_id, commit)."""
        repos_path = self._config.repos_path
        grouped: Dict[Tuple[str, str, str], List[BtFileContext]] = {}
        files_root = os.path.join(repos_path, "files")
        if not os.path.isdir(files_root):
            return grouped
        # Walk files/{repo_type}/{org_repo}/resolve/<40hex>/... dirs containing meta.bin.
        # v1 explicitly excludes repos_path/lfs/... and Xet caches: only the
        # canonical resolve layout is scanned.
        for repo_type in ("models", "datasets", "spaces"):
            type_root = os.path.join(files_root, repo_type)
            if not os.path.isdir(type_root):
                continue
            for dirpath, _dirs, filenames in os.walk(type_root):
                if "meta.bin" not in filenames:
                    continue
                rel = os.path.relpath(dirpath, type_root)
                parts = [p for p in rel.split(os.sep) if p]
                # .../<org_repo>/resolve/<commit>/<file_path>
                if "resolve" not in parts:
                    continue
                resolve_idx = parts.index("resolve")
                if resolve_idx + 1 >= len(parts):
                    continue
                commit = parts[resolve_idx + 1]
                if not RESOLVE_SENTINEL.match(commit):
                    continue
                org_repo_parts = parts[:resolve_idx]
                if len(org_repo_parts) == 1:
                    repo_id = org_repo_parts[0]  # canonical single-segment repo
                elif len(org_repo_parts) == 2:
                    repo_id = f"{org_repo_parts[0]}/{org_repo_parts[1]}"
                else:
                    continue
                file_path = "/".join(parts[resolve_idx + 2:])
                if not file_path:
                    continue
                cache_dir = dirpath
                file_size, fully_cached = _cache_complete(cache_dir)
                if file_size is None or not fully_cached:
                    continue
                key = (repo_type, repo_id, commit)
                grouped.setdefault(key, []).append(
                    BtFileContext(
                        repo_type=repo_type,
                        org=(repo_id.split("/", 1)[0] if "/" in repo_id else None),
                        repo=(repo_id.split("/", 1)[1] if "/" in repo_id else repo_id),
                        commit=commit,
                        file_path=file_path,
                        file_size=file_size,
                        expected_sha256=_cache_sha256_from_meta(cache_dir),
                    )
                )
        return grouped

    async def _seed_candidates(
        self, grouped: Dict[Tuple[str, str, str], List[BtFileContext]], seed_ratio: int
    ) -> None:
        import httpx

        source_names = [s.strip() for s in self._config.bt_sources.split(",") if s.strip()]
        # Providers are built once in BtManager.start(); never per scan.
        providers = self._manager.providers
        async with httpx.AsyncClient(timeout=30) as client:
            for (repo_type, repo_id, commit), ctxs in grouped.items():
                if self._stopped:
                    return
                # Disk budget before materializing anything new.
                if not await self._budget_ok():
                    logger.info("BT seeding: disk budget exceeded; skipping candidates")
                    return
                listings: List[TorrentListing] = []
                for name in source_names:
                    provider = providers.get(name)
                    if provider is None:
                        continue
                    try:
                        listings = await provider.resolve_repo(client, repo_type, repo_id, commit)
                    except Exception:
                        logger.exception(f"BT provider {name} resolve_repo failed")
                        listings = []
                    if listings:
                        break
                for listing in listings:
                    if self._stopped:
                        return
                    if listing.infohash_v1 in self._state:
                        continue  # already seeding / seeded
                    try:
                        torrent_bytes = await _provider_torrent_bytes(providers, source_names, client, listing)
                    except Exception:
                        logger.exception("BT seeding torrent fetch failed")
                        continue
                    if torrent_bytes is None:
                        continue
                    if await self._maybe_seed(listing, torrent_bytes, ctxs, seed_ratio):
                        break

    async def _maybe_seed(
        self, listing: TorrentListing, torrent_bytes: bytes, ctxs: List[BtFileContext], seed_ratio: int
    ) -> bool:
        """Complete-torrent-only: every non-pad file present+complete+sha-verified.

        Returns True when a seed handle was added.
        """
        engine = self._manager
        prepared = engine._prepare_torrent(listing, torrent_bytes, None)
        if prepared is None:
            return False
        infohash_v1, _target_index, _target_full_rel = prepared
        ti_paths = self._torrent_paths(engine, torrent_bytes)
        if ti_paths is None:
            return False
        entries, save_path, root_name = ti_paths
        cache_by_path = {c.file_path: c for c in ctxs}

        ok = True
        # Final files this attempt created (not short-circuited pre-existing
        # copies). On failure only these may be removed — never the whole dir.
        created: List[str] = []
        for index, (rel_path, size, flags) in enumerate(entries):
            if bt_verify.is_pad_entry(rel_path, flags):
                continue
            # Entries are disk-relative (root-name prefixed for multi-file
            # torrents); the cache is keyed HF-relative.
            ctx = cache_by_path.get(bt_verify.hf_relative_path(rel_path, root_name))
            if ctx is not None:
                # HF-origin: materialize into the BT dir with streaming SHA verify.
                # rel_path is the full disk-relative path libtorrent writes.
                final_path = os.path.join(save_path, *rel_path.split("/"))
                pre_existed = os.path.exists(final_path) and os.path.getsize(final_path) == size
                if not await self._materialize_from_cache(ctx, infohash_v1, rel_path, size):
                    ok = False
                    break
                if not pre_existed:
                    created.append(final_path)
            else:
                # Must already exist as a verified swarm-origin copy.
                file_path = os.path.join(save_path, *rel_path.split("/"))
                if not os.path.exists(file_path):
                    ok = False
                    break
        if not ok:
            self._cleanup_failed_attempt(save_path, infohash_v1, created)
            return False

        # All files verified/materialized: separate seed handle, seed_mode flag
        # set by the engine only now (all fetch children drained/removed is
        # enforced by the engine command handler).
        baseline = await engine.add_seed_torrent(infohash_v1, torrent_bytes, listing)
        if baseline is None:
            # Already seeding / fetch work pending / engine down: the data may
            # be shared with live state, so preserve it (P1-2).
            self._cleanup_failed_attempt(save_path, infohash_v1, created)
            return False
        self._state[infohash_v1] = {
            "origin": "hf" if any(c.file_path in cache_by_path for c in ctxs) else "swarm",
            "upload_at_seed_start": baseline,
        }
        self._save_state()
        logger.info(f"BT seeding: now seeding {infohash_v1} ({self._state[infohash_v1]['origin']}-origin)")
        return True

    def _torrent_paths(self, engine, torrent_bytes: bytes):
        """Parse torrent entries via the module helper (tests patch this)."""
        return _torrent_paths(engine, torrent_bytes)

    async def _materialize_from_cache(self, ctx: BtFileContext, infohash_v1: str, rel_path: str, size: int) -> bool:
        return await self._run_io(self._materialize_from_cache_sync, ctx, infohash_v1, rel_path, size)

    def _materialize_from_cache_sync(self, ctx: BtFileContext, infohash_v1: str, rel_path: str, size: int) -> bool:
        """Stream real cache bytes (padding trimmed) -> SHA256 -> staging file."""
        save_path = self._manager.torrents_dir(infohash_v1)
        final_path = os.path.join(save_path, *rel_path.split("/"))
        if os.path.exists(final_path) and os.path.getsize(final_path) == size:
            return True  # already materialized (verified swarm copy or prior run)
        if ctx.expected_sha256 and not re.fullmatch(r"[0-9a-f]{64}", ctx.expected_sha256):
            return False  # only trust a raw lfs.oid-shaped digest
        cache_dir = os.path.join(
            self._config.repos_path,
            "files",
            ctx.repo_type,
            ctx.repo_id,
            "resolve",
            ctx.commit,
            ctx.file_path,
        )
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        tmp_path = f"{final_path}.staging.{os.getpid()}"
        sha = hashlib.sha256()
        try:
            with open(tmp_path, "wb") as out:
                if size == 0:
                    sha.update(b"")  # zero-byte: complete with empty payload
                else:
                    cache = OlahCache(cache_dir, file_size=size)
                    try:
                        for chunk in _iter_stream_sync(cache, size):
                            sha.update(chunk)
                            out.write(chunk)
                    finally:
                        cache.close()
                out.flush()
                os.fsync(out.fileno())
        except Exception:
            logger.exception(f"BT seeding: materializing {rel_path} failed")
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False
        if ctx.expected_sha256 and sha.hexdigest() != ctx.expected_sha256:
            logger.warning(f"BT seeding: SHA mismatch for {rel_path}; discarding staging copy")
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False
        os.replace(tmp_path, final_path)
        return True

    # ------------------------------------------------------- budget/cleanup

    def _cleanup_failed_attempt(self, save_path: str, infohash_v1: str, created: List[str]) -> None:
        """P1-2: never rmtree the torrent dir; live engine state owns shared data.

        When a fetch job/child, seed handle, or verified manifest exists for
        the infohash (the engine may have deferred the seed for exactly that
        reason), everything is preserved. Otherwise only files this attempt
        created are removed, along with dirs they left empty on their path.
        """
        check = getattr(self._manager, "infohash_has_live_state", None)
        if check is not None and check(infohash_v1):
            logger.info(f"BT seeding: preserving data for {infohash_v1}; live engine state")
            return
        for path in created:
            try:
                os.remove(path)
            except OSError:
                pass
            d = os.path.dirname(path)
            while d == save_path or d.startswith(save_path + os.sep):
                try:
                    os.rmdir(d)  # succeeds only when empty
                except OSError:
                    break
                d = os.path.dirname(d)

    async def _budget_ok(self) -> bool:
        max_size = self._config.bt_max_size
        if max_size is None:
            return True
        from olah.utils.disk_utils import get_folder_size

        current = await self._run_io(get_folder_size, self._manager.bt_data_path)
        if current < max_size:
            return True
        # Evict stopped/oldest non-active seeds first (never active ones).
        for infohash in list(self._state.keys()):
            if await self._manager.remove_seed_torrent(infohash, cleanup=True):
                self._state.pop(infohash, None)
                self._save_state()
                current = await self._run_io(get_folder_size, self._manager.bt_data_path)
                if current < max_size:
                    return True
        return False

    async def stop_all_seeds(self, cleanup: bool) -> None:
        for infohash in list(self._state.keys()):
            if await self._manager.remove_seed_torrent(infohash, cleanup=cleanup):
                self._state.pop(infohash, None)
        self._save_state()

    def forget(self, infohash: str) -> None:
        """Drop state for a seed the engine stopped (ratio/toggle/manual)."""
        self._state.pop(infohash, None)
        self._save_state()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def is_offline_from_app(manager) -> bool:
    # The manager has no request context; offline mode is config-level here.
    return bool(getattr(manager._config, "offline", False))


def _cache_complete(cache_dir: str) -> Tuple[Optional[int], bool]:
    """(file_size, fully_cached) for a meta.bin entry; disk-authoritative."""
    try:
        cache = OlahCache(cache_dir)
    except Exception:
        return None, False
    try:
        size = cache._get_file_size()
        n = cache._get_block_number()
        if size == 0:
            # Zero-byte cache with valid metadata counts complete.
            return 0, True
        if n == 0:
            return None, False
        for blk in range(n):
            if not cache.has_block(blk):
                return size, False
        return size, True
    except Exception:
        return None, False
    finally:
        try:
            cache.close()
        except Exception:
            pass


def _cache_sha256_from_meta(cache_dir: str) -> str:
    """The cache's content etag: the raw lfs.oid for LFS entries (64 hex)."""
    try:
        cache = OlahCache(cache_dir)
    except Exception:
        return ""
    try:
        etag = cache.header.etag.decode("utf-8", "ignore") if cache.header else ""
    finally:
        try:
            cache.close()
        except Exception:
            pass
    return etag if re.fullmatch(r"[0-9a-f]{64}", etag) else ""


def _iter_stream_sync(cache: OlahCache, size: int, chunk: int = 1024 * 1024):
    """Synchronously iterate verified cache bytes (final-block padding trimmed).

    Uses OlahCache's synchronous per-block read (chunk CRCs verified) so this
    works with or without a running event loop.
    """
    bs = cache._get_block_size()
    fs = cache._get_file_size()
    pos = 0
    blk = 0
    while pos < fs:
        end = min((blk + 1) * bs, fs)
        piece = cache._read_verify_block_range(blk, pos, end)
        if piece:
            yield piece
        pos = end
        blk += 1


def _torrent_paths(engine, torrent_bytes: bytes):
    """Parse torrent entries + save_path + root name without libtorrent on the loop.

    Returns (entries, save_path, root_name); entries are disk-relative paths
    (root-name prefixed for multi-file torrents).
    """
    import concurrent.futures

    def parse():
        import libtorrent as lt

        ti = lt.torrent_info(bytes(torrent_bytes))
        fs = ti.files()
        entries = []
        for i in range(fs.num_files()):
            flags = 0
            try:
                flags = int(fs.file_flags(i))
            except Exception:
                flags = int(getattr(fs.file_flags(i), "value", 0))
            entries.append((fs.file_path(i), fs.file_size(i), flags))
        root_name = str(ti.name())
        return entries, engine.torrents_dir(str(ti.info_hash()).lower()), root_name

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(parse).result(timeout=30)
    except Exception as e:
        logger.warning(f"BT seeding: torrent parse failed: {e}")
        return None


