# coding=utf-8
# Copyright 2024 XiaHan
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Engine state-machine tests with fakes (no libtorrent needed).

Covers: availability gating (missing extra, OLAH_BT_DISABLED), worker
registry, owner lock between two managers, per-infohash child serialization
(FIFO activate_next), interest refcounts, queued-child cancellation,
stale-generation discard, and status payload shapes.
"""

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import olah.bt.engine as bt_engine  # noqa: E402
from olah.bt.engine import BtManager, FetchChild, TorrentJob, TorrentJobState  # noqa: E402
from olah.bt.models import BtFileContext, TorrentFile, TorrentListing  # noqa: E402
from olah.configs import OlahConfig  # noqa: E402

COMMIT = "a" * 40
SHA = "f" * 64


def make_ctx(path="model.safetensors", sha=SHA):
    return BtFileContext(
        repo_type="models", org="org", repo="repo", commit=COMMIT,
        file_path=path, file_size=100, expected_sha256=sha,
    )


def make_listing(infohash="1" * 40):
    return TorrentListing(
        source="pirateface", repo_type="models", repo_id="org/repo", revision=COMMIT,
        infohash_v1=infohash,
        magnet="magnet:?xt=urn:btih:" + infohash,
        torrent_url="https://pirateface.co/api/torrents/" + infohash + ".torrent",
        files=[TorrentFile(path="model.safetensors", size=100, sha256=SHA)],
    )


def make_manager(tmp_path, grace=0):
    config = OlahConfig()
    config.repos_path = str(tmp_path / "repos")
    config.bt_data_path = str(tmp_path / "bt-data")
    config.bt_worker_grace = grace
    return BtManager(config)


# ---------------------------------------------------------------------------
# Availability gating
# ---------------------------------------------------------------------------

def test_start_without_libtorrent_reports_missing(tmp_path):
    manager = make_manager(tmp_path)

    async def run():
        await manager.start()
        try:
            assert manager.is_available() is False
            assert manager.unavailable_reason() == "libtorrent_missing"
            # No session thread, no owner lock taken.
            assert manager._thread is None
            assert manager._owner_fh is None
        finally:
            await manager.shutdown()

    asyncio.run(run())


def test_start_disabled_env_reports_multi_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("OLAH_BT_DISABLED", "1")
    import olah.bt.engine as eng

    orig = eng.libtorrent_available
    eng.libtorrent_available = lambda: True
    try:
        manager = make_manager(tmp_path)

        async def run():
            await manager.start()
            try:
                assert manager.unavailable_reason() == "multi_worker"
            finally:
                await manager.shutdown()

        asyncio.run(run())
    finally:
        eng.libtorrent_available = orig


# ---------------------------------------------------------------------------
# Provider wiring (P0-1 regression: per-call factory raised ImportError)
# ---------------------------------------------------------------------------

def test_start_builds_providers_once(tmp_path, monkeypatch):
    import olah.bt.engine as eng
    from olah.bt.catalogs import OpenFaceProvider, PirateFaceProvider

    monkeypatch.setattr(eng, "libtorrent_available", lambda: True)
    # No real libtorrent session in tests: the thread body is irrelevant here.
    monkeypatch.setattr(eng.BtManager, "_session_main", lambda self: None)
    manager = make_manager(tmp_path)

    async def run():
        await manager.start()
        try:
            assert manager.is_available() is True
            assert set(manager.providers) == {"pirateface", "openface"}
            assert isinstance(manager.providers["pirateface"], PirateFaceProvider)
            assert isinstance(manager.providers["openface"], OpenFaceProvider)
        finally:
            await manager.shutdown()

    asyncio.run(run())


def test_enqueue_fetch_uses_manager_providers(tmp_path):
    manager = make_manager(tmp_path)
    ctx = make_ctx()
    calls = []

    class FakeProvider:
        async def resolve(self, client, c):
            calls.append(c)
            return None

    manager._providers = {"pirateface": FakeProvider()}

    async def run():
        manager._loop = asyncio.get_running_loop()
        manager._http = object()  # only asserted non-None; fake provider ignores it
        # Previously raised ImportError (build_providers did not exist).
        await manager._enqueue_fetch(ctx, generation=1)

    asyncio.run(run())
    assert calls == [ctx]


# ---------------------------------------------------------------------------
# Worker registry + owner lock
# ---------------------------------------------------------------------------

def test_fresh_worker_counting(tmp_path):
    bt_dir = tmp_path / "bt-data"
    workers = bt_dir / "workers"
    workers.mkdir(parents=True)
    # No workers registered.
    assert BtManager._fresh_workers(str(bt_dir)) == 0
    # Fresh file.
    (workers / "w1.json").write_text("{}")
    assert BtManager._fresh_workers(str(bt_dir)) == 1
    # Stale file (aged > 300s) is removed, not counted.
    old = workers / "old.json"
    old.write_text("{}")
    stale_ts = __import__("time").time() - 400
    os.utime(old, (stale_ts, stale_ts))
    assert BtManager._fresh_workers(str(bt_dir)) == 1
    assert not old.exists()


def test_owner_lock_second_manager_refused(tmp_path, monkeypatch):
    import olah.bt.engine as eng

    orig = eng.libtorrent_available
    eng.libtorrent_available = lambda: True
    try:
        first = make_manager(tmp_path)

        async def run():
            await first.start()
            try:
                assert first.is_available() is True
                second = make_manager(tmp_path)
                # Isolate the owner lock: the registry check runs first and
                # this manager's own registration makes 2 fresh workers.
                second._only_fresh_worker = lambda: True
                await second.start()
                try:
                    assert second.unavailable_reason() == "owner_lock"
                    assert second._owner_fh is None
                finally:
                    await second.shutdown()
            finally:
                await first.shutdown()
            # Owner lock released: a fresh manager can take it now.
            third = make_manager(tmp_path)

            async def r2():
                await third.start()
                try:
                    assert third.is_available() is True
                finally:
                    await third.shutdown()

            await r2()

        asyncio.run(run())
    finally:
        eng.libtorrent_available = orig


# ---------------------------------------------------------------------------
# Child lifecycle (pure state, fakes for the libtorrent parts)
# ---------------------------------------------------------------------------

def _job_with_children(infohash="1" * 40):
    job = TorrentJob(infohash, make_listing(infohash), b"torrent-bytes")
    c1 = FetchChild(make_ctx("one.bin"), job.listing, b"", generation=0)
    c2 = FetchChild(make_ctx("two.bin"), job.listing, b"", generation=0)
    c1.file_index = 0
    c2.file_index = 1
    job.children.append(c1)
    job.children.append(c2)
    return job, c1, c2


def test_finish_child_refcounts_and_fifo_enqueue(tmp_path):
    manager = make_manager(tmp_path)
    job, c1, c2 = _job_with_children()
    manager._torrent_jobs[job.infohash_v1] = job
    manager._interest[c1.ctx.dedup_key()] = 1

    job.active = c1
    manager._finish_child(job, c1, ok=True)

    assert job.active is None
    assert c1.ctx.dedup_key() not in manager._interest
    assert job.state == TorrentJobState.ADDING
    # FIFO: an activate_next command was enqueued for the next child.
    kind, infohash = manager._cmd_queue.get_nowait()
    assert (kind, infohash) == ("activate_next", job.infohash_v1)


def test_finish_child_last_interest_removed(tmp_path):
    manager = make_manager(tmp_path)
    job = TorrentJob("2" * 40, make_listing("2" * 40), b"")
    child = FetchChild(make_ctx(), job.listing, b"", generation=0)
    job.active = child
    manager._interest[child.ctx.dedup_key()] = 2  # two clients interested
    manager._finish_child(job, child, ok=False)
    assert manager._interest[child.ctx.dedup_key()] == 1
    manager._finish_child(job, child, ok=False)  # idempotent per child
    assert child.ctx.dedup_key() not in manager._interest


def test_cancel_child_by_key_removes_queued_child(tmp_path):
    manager = make_manager(tmp_path)
    job, c1, c2 = _job_with_children()
    manager._torrent_jobs[job.infohash_v1] = job
    manager._interest[c1.ctx.dedup_key()] = 1
    manager._interest[c2.ctx.dedup_key()] = 1

    # Queued (not active) child cancelled: removed from queue + interest.
    manager._cancel_child_by_key(None, None, c2.ctx.dedup_key(), 0)
    assert len(job.children) == 1
    assert c2.ctx.dedup_key() not in manager._interest


def test_enqueue_command_generation_mismatch_discards(tmp_path):
    manager = make_manager(tmp_path)
    manager._loop = asyncio.new_event_loop()
    try:
        future = manager._loop.create_future()
        listing = make_listing()
        ctx = make_ctx()
        cmd = ("enqueue", 999, "1" * 40, listing, b"t", ctx, 0, future)
        # Stale generation: future resolves None, no child started.
        started = []
        manager._start_child = lambda *a, **k: started.append(a)
        assert manager._handle_command(None, None, cmd) is True
        # Resolve the future via the loop to inspect it.
        manager._loop.run_until_complete(asyncio.sleep(0))
        assert started == []
    finally:
        manager._loop.close()


def test_enqueue_command_active_child_starts(tmp_path):
    manager = make_manager(tmp_path)
    manager._loop = asyncio.new_event_loop()
    try:
        future = manager._loop.create_future()
        listing = make_listing()
        ctx = make_ctx()
        cmd = ("enqueue", 0, "1" * 40, listing, b"t", ctx, 0, future)
        started = []
        manager._start_child = lambda *a, **k: started.append(a)
        manager._handle_command(None, None, cmd)
        assert len(started) == 1
    finally:
        manager._loop.close()


def test_status_shape(tmp_path):
    manager = make_manager(tmp_path)
    job, c1, _ = _job_with_children()
    job.children.remove(c1)
    job.active = c1
    manager._torrent_jobs[job.infohash_v1] = job
    status = manager.status()
    assert status["torrents_active"] == 1
    assert status["jobs"][0]["infohash"] == "1" * 40
    assert status["jobs"][0]["files"] == ["one.bin", "two.bin"]
    api = manager.api_status()
    assert api["status"]["torrents_active"] == 1
    assert api["valid_seed_ratios"] == [0, 1, 2, 5, 10, -1]
    assert "writable" in api and "available" in api


def test_negative_cache_exact_key(tmp_path):
    manager = make_manager(tmp_path)
    listing = make_listing()
    ctx = make_ctx()

    async def run():
        await manager._negative_cache_exact(listing, ctx)
        from olah.bt.catalogs import NegativeCache

        key = NegativeCache.key(listing.source, listing.infohash_v1, ctx)
        assert await manager._exact_negative.get(key) is True

    asyncio.run(run())
