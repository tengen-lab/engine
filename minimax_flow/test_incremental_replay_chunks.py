"""Tests for incremental immutable replay chunks (`chunked_v1`) and bit-exact restore."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from minimax_flow.pb_bvw import (
    RootReplayBuffer,
    _REPLAY_ARRAY_NAMES,
    _sha256_file_bytes,
)


def _populate_batch(buf: RootReplayBuffer, rng: np.random.Generator, k: int, traj_offset: int) -> None:
    n_cells, n_acts = int(buf.tokens.shape[1]), int(buf.masks.shape[1])
    tokens = rng.integers(0, 15, size=(k, n_cells), dtype=np.uint8)
    masks = rng.random((k, n_acts)) > 0.4
    masks[:, 0] = True
    pi = np.zeros((k, n_acts), dtype=np.float32)
    for i in range(k):
        legal = np.flatnonzero(masks[i])
        chosen = legal[: min(4, len(legal))]
        w = rng.random(len(chosen)).astype(np.float32) + 0.1
        pi[i, chosen] = w / w.sum()
    v_tgt = rng.uniform(-1.0, 1.0, size=(k,)).astype(np.float32)
    field_tgt = rng.integers(0, 3, size=(k, n_cells), dtype=np.uint8)
    has_pi = rng.random(k) > 0.2
    log_work = rng.uniform(0.0, 4.0, size=(k,)).astype(np.float32)
    draw_prob = rng.uniform(0.0, 0.4, size=(k,)).astype(np.float32)
    score_tgt = rng.uniform(-10.0, 10.0, size=(k,)).astype(np.float32)
    st_v_tgt = rng.uniform(-1.0, 1.0, size=(k,)).astype(np.float32)
    surprise_w = rng.uniform(0.2, 3.0, size=(k,)).astype(np.float32)
    traj_ids = np.arange(traj_offset, traj_offset + k, dtype=np.int64)
    has_opp_pi = rng.random(k) > 0.5
    opp_pi = pi.copy()
    intra_tokens = rng.integers(0, 15, size=(k, n_cells), dtype=np.uint8)
    intra_masks = masks.copy()
    intra_pi = pi.copy()
    intra_w = rng.uniform(0.0, 1.0, size=(k,)).astype(np.float32)
    buf.add_batch(
        tokens=tokens,
        masks=masks,
        pis=pi,
        vs=v_tgt,
        fields=field_tgt,
        has_pi=has_pi,
        log_works=log_work,
        draw_probs=draw_prob,
        scores=score_tgt,
        st_vs=st_v_tgt,
        surprise_ws=surprise_w,
        traj_id=traj_ids,
        opp_pis=opp_pi,
        has_opp_pi=has_opp_pi,
        intra_tokens=intra_tokens,
        intra_masks=intra_masks,
        intra_pis=intra_pi,
        intra_ws=intra_w,
    )


def _assert_buffers_bit_exact(tc: unittest.TestCase, a: RootReplayBuffer, b: RootReplayBuffer) -> None:
    tc.assertEqual(a.size, b.size)
    tc.assertEqual(a.cursor, b.cursor)
    tc.assertEqual(a.maxlen, b.maxlen)
    tc.assertEqual(a.total_rows_added, b.total_rows_added)
    n = a.size
    for name in _REPLAY_ARRAY_NAMES:
        va = getattr(a, name, None)
        vb = getattr(b, name, None)
        if va is None:
            tc.assertIsNone(vb)
        else:
            tc.assertIsNotNone(vb)
            np.testing.assert_array_equal(va[:n], vb[:n], err_msg=f"mismatch in {name}")


class IncrementalReplayChunksTest(unittest.TestCase):
    def test_sparse_restore_without_action_space_expansion(self) -> None:
        from unittest.mock import patch
        from minimax_flow import pb_bvw

        rng = np.random.default_rng(122)
        with tempfile.TemporaryDirectory() as td:
            buf = RootReplayBuffer(79, 90, 2062, store_opp_pi=True, store_intra=True)
            _populate_batch(buf, rng, 79, 0)
            _populate_batch(buf, rng, 31, 79)
            for row in (0, 1, 30, 31, 78):
                pi = np.zeros(2062, np.float32)
                pi[::31] = 1 / len(pi[::31])
                pi[17] = -0.0
                buf.pi_tgt[row] = pi
            manifest = buf.export_incremental_chunks(Path(td), max_chunk_rows=19)
            paths = {p.stem: p for p in Path(td).glob("*.rc")}
            unpack = pb_bvw._unpack_replay_array

            def check_packed(val, shape, dtype):
                self.assertNotIn(val["__enc__"], ("csr_zlib_v1", "packbits_zlib_v1"))
                return unpack(val, shape, dtype)

            for size in (79, 53, 101):
                restored = RootReplayBuffer(size, 90, 2062, store_opp_pi=True, store_intra=True)
                _populate_batch(restored, rng, size, 500)
                restored.pi_tgt[2] = pi
                with patch.object(pb_bvw, "_unpack_replay_array", check_packed):
                    restored.load_state_dict(manifest, chunk_paths=paths, allow_resize=True)
                n = min(79, size)
                src = (buf.cursor + np.arange(-n, 0)) % buf.maxlen
                dst = (restored.cursor + np.arange(-n, 0)) % restored.maxlen
                for name in _REPLAY_ARRAY_NAMES:
                    self.assertEqual(getattr(buf, name)[src].tobytes(),
                                     getattr(restored, name)[dst].tobytes(), name)

    def test_incremental_export_reuses_old_chunks_and_restores_bit_exact_through_wraparound(self) -> None:
        rng = np.random.default_rng(12345)
        with tempfile.TemporaryDirectory() as td:
            chunks_dir = Path(td) / "chunks"
            buf = RootReplayBuffer(
                maxlen=100,
                n_cells=16,
                n_actions=17,
                store_opp_pi=True,
                store_intra=True,
                window_enabled=True,
                window_min=32,
            )

            # Save 1: 45 rows -> split into 2 chunks ([0,30), [30,45)) with max_chunk_rows=30.
            _populate_batch(buf, rng, 45, 0)
            m1 = buf.export_incremental_chunks(chunks_dir, max_chunk_rows=30)
            self.assertEqual(m1["format"], "chunked_v1")
            self.assertEqual([(c["start_row"], c["end_row"]) for c in m1["chunks"]], [(0, 30), (30, 45)])
            c0_path = chunks_dir / f"{m1['chunks'][0]['id']}.rc"
            c0_mtime = os.stat(c0_path).st_mtime_ns

            # Save 2: add 40 rows (total=85 < maxlen=100). Full chunk [0,30) is reused untouched;
            # unsealed tail [30,45) coalesces with new rows into full [30,60) + rolling tail [60,85).
            _populate_batch(buf, rng, 40, 45)
            m2 = buf.export_incremental_chunks(chunks_dir, max_chunk_rows=30)
            self.assertEqual(
                [(c["start_row"], c["end_row"]) for c in m2["chunks"]],
                [(0, 30), (30, 60), (60, 85)],
            )
            self.assertEqual(m2["chunks"][0]["id"], m1["chunks"][0]["id"])
            self.assertEqual(os.stat(c0_path).st_mtime_ns, c0_mtime, "existing immutable chunk must not be rewritten")

            # Save 3: add 55 rows (total=140 > maxlen=100, live window is [40, 140), cursor=40).
            # Chunk [0,30) is completely evicted; full chunk [30,60) partially overlaps [40,60) and is retained WITHOUT rewriting!
            _populate_batch(buf, rng, 55, 85)
            m3 = buf.export_incremental_chunks(chunks_dir, max_chunk_rows=30)
            self.assertEqual(m3["size"], 100)
            self.assertEqual(m3["cursor"], 40)
            self.assertEqual(m3["total_rows_added"], 140)
            self.assertEqual(
                [(c["start_row"], c["end_row"]) for c in m3["chunks"]],
                [(30, 60), (60, 90), (90, 120), (120, 140)],
            )
            self.assertEqual(m3["chunks"][0]["id"], m2["chunks"][1]["id"])

            # Restore from chunked manifest and verify 100% bit-exact parity with monolithic state_dict restore.
            chunk_paths = {c["id"]: chunks_dir / f"{c['id']}.rc" for c in m3["chunks"]}
            for cid, p in chunk_paths.items():
                self.assertEqual(_sha256_file_bytes(p), cid)

            restored_chunked = RootReplayBuffer(
                maxlen=100, n_cells=16, n_actions=17, store_opp_pi=True, store_intra=True,
                window_enabled=True, window_min=32,
            )
            restored_chunked.load_state_dict(m3, chunk_paths=chunk_paths)

            restored_mono = RootReplayBuffer(
                maxlen=100, n_cells=16, n_actions=17, store_opp_pi=True, store_intra=True,
                window_enabled=True, window_min=32,
            )
            restored_mono.load_state_dict(buf.state_dict())

            _assert_buffers_bit_exact(self, buf, restored_chunked)
            _assert_buffers_bit_exact(self, restored_mono, restored_chunked)

            # Sampling with the exact same RNG seed produces bit-identical batches.
            s1 = restored_mono.sample(24, np.random.default_rng(777), surprise_frac=0.3)
            s2 = restored_chunked.sample(24, np.random.default_rng(777), surprise_frac=0.3)
            for k in s1:
                if isinstance(s1[k], np.ndarray):
                    np.testing.assert_array_equal(s1[k], s2[k], err_msg=f"sampled batch mismatch in {k}")
                else:
                    self.assertEqual(s1[k], s2[k])

            # Next incremental save after cold-start restore must reuse full chunks [60,90) and [90,120),
            # coalesce tail [120,140)+[140,160) into full [120,150) + rolling tail [150,160).
            _populate_batch(restored_chunked, rng, 20, 140)
            m4 = restored_chunked.export_incremental_chunks(chunks_dir, max_chunk_rows=30)
            self.assertEqual(
                [(c["start_row"], c["end_row"]) for c in m4["chunks"]],
                [(60, 90), (90, 120), (120, 150), (150, 160)],
            )
            self.assertEqual([c["id"] for c in m4["chunks"][:2]], [c["id"] for c in m3["chunks"][1:3]])

    def test_chunked_restore_supports_allow_resize_grow_and_shrink(self) -> None:
        rng = np.random.default_rng(999)
        with tempfile.TemporaryDirectory() as td:
            chunks_dir = Path(td) / "chunks"
            buf = RootReplayBuffer(maxlen=80, n_cells=9, n_actions=10, store_opp_pi=False, store_intra=False)
            _populate_batch(buf, rng, 110, 0)  # live rows [30, 110), cursor=30
            mono_sd = buf.state_dict()
            chunk_sd = buf.export_incremental_chunks(chunks_dir, max_chunk_rows=25)
            chunk_paths = {c["id"]: chunks_dir / f"{c['id']}.rc" for c in chunk_sd["chunks"]}

            for target_maxlen in (50, 160):
                r_mono = RootReplayBuffer(maxlen=target_maxlen, n_cells=9, n_actions=10)
                r_mono.load_state_dict(mono_sd, allow_resize=True)

                r_chunk = RootReplayBuffer(maxlen=target_maxlen, n_cells=9, n_actions=10)
                r_chunk.load_state_dict(chunk_sd, allow_resize=True, chunk_paths=chunk_paths)

                _assert_buffers_bit_exact(self, r_mono, r_chunk)

    def test_legacy_monolithic_resume_transitions_cleanly_to_chunked(self) -> None:
        rng = np.random.default_rng(4242)
        with tempfile.TemporaryDirectory() as td:
            chunks_dir = Path(td) / "chunks"
            legacy = RootReplayBuffer(maxlen=60, n_cells=9, n_actions=10)
            _populate_batch(legacy, rng, 75, 0)
            mono_sd = legacy.state_dict()
            self.assertNotIn("format", mono_sd)

            migrated = RootReplayBuffer(maxlen=60, n_cells=9, n_actions=10)
            migrated.load_state_dict(mono_sd)
            manifest = migrated.export_incremental_chunks(chunks_dir, max_chunk_rows=20)
            self.assertEqual([(c["start_row"], c["end_row"]) for c in manifest["chunks"]], [(15, 35), (35, 55), (55, 75)])
            chunk_paths = {c["id"]: chunks_dir / f"{c['id']}.rc" for c in manifest["chunks"]}

            reloaded = RootReplayBuffer(maxlen=60, n_cells=9, n_actions=10)
            reloaded.load_state_dict(manifest, chunk_paths=chunk_paths)
            _assert_buffers_bit_exact(self, legacy, reloaded)

            # Verify lightweight manifest is dramatically smaller than monolithic state_dict.
            p_mono = Path(td) / "mono.pt"
            p_chunk = Path(td) / "state.pt"
            torch.save(mono_sd, p_mono)
            torch.save(manifest, p_chunk)
            self.assertLess(p_chunk.stat().st_size, p_mono.stat().st_size)

    def test_many_small_saves_coalesce_tail_and_never_exceed_chunk_cap(self) -> None:
        rng = np.random.default_rng(777)
        with tempfile.TemporaryDirectory() as td:
            chunks_dir = Path(td) / "chunks"
            buf = RootReplayBuffer(
                maxlen=200,
                n_cells=12,
                n_actions=13,
                store_opp_pi=False,
                store_intra=False,
                window_enabled=False,
            )
            manifest = None
            for step_idx in range(80):
                _populate_batch(buf, rng, 7, step_idx * 7)
                manifest = buf.export_incremental_chunks(chunks_dir, max_chunk_rows=50)
                # ceil(200 / 50) + 1 = 5 max chunks forever, regardless of how many small saves occur.
                self.assertLessEqual(len(manifest["chunks"]), 5)

            assert manifest is not None
            chunk_paths = {c["id"]: chunks_dir / f"{c['id']}.rc" for c in manifest["chunks"]}
            restored = RootReplayBuffer(
                maxlen=200, n_cells=12, n_actions=13, store_opp_pi=False, store_intra=False, window_enabled=False
            )
            restored.load_state_dict(manifest, chunk_paths=chunk_paths)
            _assert_buffers_bit_exact(self, buf, restored)


if __name__ == "__main__":
    unittest.main()
