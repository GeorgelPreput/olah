# coding=utf-8
# Copyright 2024 XiaHan
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""P1-8a: bounded stall timeout for active fetch children (fakes only, no
libtorrent, no network).

Covers: a stalled active child times out (tiny bt_fetch_timeout), releases
interest and lets queued siblings proceed; download progress resets the
window; completing a child clears its timer; timeout never deletes data or
negative-caches; non-FETCHING states and teardown/disable never fire it.
"""

import os
import queue
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from olah.bt.engine import BtManager, FetchChild, TorrentJob, TorrentJobState  # noqa: E402
from olah.bt.models import BtFileContext, TorrentFile, TorrentListing  # noqa: E402
from olah.configs import OlahConfig  # noqa: E402

COMMIT = "a" * 40
SHA = "f" * 64
INFOHASH = "a" * 40


def make_ctx(path="model.safetensors", sha=SHA):
    return BtFileContext(
        repo_type="models", org="org", repo="repo", commit=COMMIT,
        file_path=path, file_size=100, expected_sha256=sha,
    )


def make_listing(infohash=INFOHASH):
    return TorrentListing(
        source="pirateface", repo_type="models", repo_id="org/repo", revision=COMMIT,
        infohash_v1=infohash,
        magnet="magnet:?xt=urn:btih:" + infohash,
        torrent_url="https://pirateface.co/api/torrents/" + infohash + ".torrent",
        files=[TorrentFile(path="model.safetensors", size=100, sha256=SHA)],
    )


def make_manager(tmp_path):
    config = OlahConfig()
    config.repos_path = str(tmp_path / "repos")
    config.bt_data_path = str(tmp_path / "bt-data")
    config.bt_worker_grace = 0
    config.bt_fetch_timeout = 1  # tiny stall window for deterministic tests
    return BtManager(config)


class _FakeInfoHash:
    def __init__(self, value):
        self._value = value

    def __str__(self):
        return self._value


class _ProgressHandle:
    """torrent_handle stand-in with controllable payload-download progress."""

    def __init__(self, infohash, downloaded=0):
        self._infohash = _FakeInfoHash(infohash)
        self.downloaded = downloaded

    def info_hash(self):
        return self._infohash

    def status(self):
        return SimpleNamespace(total_payload_download=self.downloaded)

    def torrent_file(self):
        raise RuntimeError("no metadata")

    def file_priority(self, index, priority):
        pass

    def resume(self):
        pass


class _FakeSession:
    def __init__(self, infohash=INFOHASH):
        self.added = []
        self.removed = []

    def add_torrent(self, atp):
        self.added.append(atp)
        return _ProgressHandle(INFOHASH)

    def remove_torrent(self, handle):
        self.removed.append(handle)


class _FakeLt:
    torrent_flags = SimpleNamespace(paused=1, auto_managed=2, seed_mode=4)

    @staticmethod
    def add_torrent_params():
        return SimpleNamespace(ti=None, save_path=None, flags=0)

    @staticmethod
    def torrent_info(data):
        return SimpleNamespace(files=lambda: SimpleNamespace(num_files=lambda: 2))


def make_job(manager, n_children=1):
    listing = make_listing()
    job = TorrentJob(INFOHASH, listing, b"torrent-bytes")
    children = []
    for i in range(n_children):
        child = FetchChild(make_ctx(f"f{i}.bin"), listing, b"torrent-bytes", generation=1)
        child.file_index = i
        children.append(child)
    manager._torrent_jobs[INFOHASH] = job
    return job, children


def _activate(manager, session, job, child):
    job.children.append(child)
    manager._interest[child.ctx.dedup_key()] = 1
    manager._activate_next_child(session, _FakeLt(), job)


# ---------------------------------------------------------------------------
# Stall timeout
# ---------------------------------------------------------------------------

def test_stalled_active_child_times_out_and_schedules_sibling(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1, c2) = make_job(manager, n_children=2)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    # Sibling c2 queued FIFO behind the active c1.
    job.children.append(c2)
    manager._interest[c2.ctx.dedup_key()] = 1
    assert job.active is c1 and job.state == TorrentJobState.FETCHING
    assert job.active_since is not None  # timer started on activation

    # First tick records the progress baseline (no stall yet).
    manager._fetch_timeout_tick(session, _FakeLt())
    assert job.active_progress == 0

    # Dead swarm: rewind the timer past the (tiny) window; no progress comes.
    job.active_since = time.monotonic() - 3600
    manager._fetch_timeout_tick(session, _FakeLt())

    assert job.active is None  # failed transiently, no zombie handle
    assert job.handle is None
    assert job.state == TorrentJobState.ADDING  # sibling pending
    assert len(session.removed) == 1  # handle removed, files kept
    assert c1.ctx.dedup_key() not in manager._interest  # refcount released
    assert manager._interest.get(c2.ctx.dedup_key()) == 1  # sibling still held
    assert manager._cmd_queue.get_nowait() == ("activate_next", INFOHASH)

    # Queue progress resumes: the sibling activates with a fresh timer.
    manager._handle_command(session, _FakeLt(), ("activate_next", INFOHASH))
    assert job.active is c2
    assert job.state == TorrentJobState.FETCHING
    assert job.active_since is not None


def test_progress_resets_stall_timer(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    handle = job.handle
    # Stale clock, but the first tick records a fresh progress baseline.
    job.active_since = time.monotonic() - 3600
    handle.downloaded = 100
    manager._fetch_timeout_tick(session, _FakeLt())
    assert job.active is c1  # progress rescued the child
    assert job.active_progress == 100
    assert job.active_since > time.monotonic() - 5  # window restarted

    # No new progress inside the fresh window: no failure.
    manager._fetch_timeout_tick(session, _FakeLt())
    assert job.active is c1
    with pytest.raises(queue.Empty):
        manager._cmd_queue.get_nowait()


def test_completed_child_clears_timer_before_deadline(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    manager._finish_child(job, c1, ok=True)
    assert job.active_since is None and job.active_progress is None  # cleared
    # Even a bogus stale timestamp cannot fire: no active child to time out.
    job.active_since = time.monotonic() - 3600
    manager._fetch_timeout_tick(session, _FakeLt())
    assert manager._cmd_queue.qsize() == 0


def test_timeout_ignores_non_fetching_states(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    # Alert-driven tail (flush/resume/remove/verify) is never a stall.
    job.state = TorrentJobState.FLUSHING
    job.active_since = time.monotonic() - 3600
    manager._fetch_timeout_tick(session, _FakeLt())
    assert job.active is c1  # untouched
    assert manager._cmd_queue.qsize() == 0


def test_timeout_keeps_data_and_never_negative_caches(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    data_file = os.path.join(manager.torrents_dir(INFOHASH), "partial.bin")
    os.makedirs(os.path.dirname(data_file), exist_ok=True)
    with open(data_file, "wb") as f:
        f.write(b"partial")
    manager._fetch_timeout_tick(session, _FakeLt())  # baseline recorded
    job.active_since = time.monotonic() - 3600
    manager._fetch_timeout_tick(session, _FakeLt())  # stall fires

    assert job.active is None  # sanity: the stall actually fired
    assert os.path.exists(data_file)  # verified/partial data preserved
    commands = []
    while True:
        try:
            commands.append(manager._cmd_queue.get_nowait())
        except queue.Empty:
            break
    # No sha_mismatch command: a stall is transient, never permanent-cached.
    assert commands == []


def test_timeout_disabled_when_zero(tmp_path):
    manager = make_manager(tmp_path)
    manager._config.bt_fetch_timeout = 0
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    job.active_since = time.monotonic() - 3600
    manager._fetch_timeout_tick(session, _FakeLt())
    assert job.active is c1  # 0 disables the stall timeout
    assert manager._cmd_queue.qsize() == 0


def test_teardown_cancels_overdue_timers(tmp_path):
    manager = make_manager(tmp_path)
    job, (c1,) = make_job(manager)
    session = _FakeSession()
    _activate(manager, session, job, c1)
    job.active_since = time.monotonic() - 3600  # overdue when disable/shutdown hits
    manager._teardown_session(session, None)

    assert manager._torrent_jobs == {}
    assert manager._interest == {}
    # The overdue timer can never fire afterwards: the tick finds no jobs.
    manager._fetch_timeout_tick(session, _FakeLt())
    assert manager._cmd_queue.qsize() == 0
