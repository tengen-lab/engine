"""Unit tests for idea-0023 PB-BVW (Rust PBSearchForest, GumbelSearchForest, D4 symmetry, IID TD, SDPA, and training)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import torch.nn.functional as F

from minimax_flow.arena import generate_diverse_openings, play_paired_match
from minimax_flow.conservation import Trajectory, TransitionReplayBuffer, batch_iid_td1_loss
from minimax_flow.games import GAMES
from minimax_flow.go9 import Go9Game
from minimax_flow.katago_gtp import _parse_gtp_score_value, _strip_dead_stones
from minimax_flow.model import BoardTransformer, HybridBlock2D, hl_gauss_loss, wdl_value_loss
from minimax_flow.pb_bvw import (
    GumbelSearchAgent,
    PBBVWConfig,
    PBSearchAgent,
    RootReplayBuffer,
    _compute_field_cells_grad,
    _compute_lr_multiplier,
    _make_interface_grad_hook,
    _private_field_forward_and_grad,
    _unilateral_proj_upper_bound,
    gumbel_search_batch,
    pb_search_batch,
    train_gumbel_az,
    train_pbbvw,
)
from minimax_flow.rust_bridge import HAS_RUST
from minimax_flow.self_cond import (
    ContinuousLowRankExperts,
    ManualBucketResidualHead,
    SelfCondAdaMod,
    compute_manual_phase_bucket,
)
from minimax_flow.symmetry import D4Symmetry


class SymmetrySDPAIIDTests(unittest.TestCase):
    def test_d4_symmetry_equivariance_all_games(self) -> None:
        rng = np.random.default_rng(17)
        for g in (GAMES["gomoku15"], GAMES["othello8"], Go9Game(max_moves=40)):
            d4 = D4Symmetry(g.rows, g.cols, g.n_actions)
            s = g.initial_state()
            for _ in range(6):
                acts = g.legal_actions(s)
                if not acts:
                    break
                s = g.step(s, int(acts[rng.integers(0, len(acts))]))
            tok = g.encode_tokens(s)
            msk = g.legal_mask(s)
            acts = list(g.legal_actions(s))
            act = int(acts[0])
            pi = np.zeros(g.n_actions, dtype=np.float32)
            pi[acts] = 1.0 / len(acts)
            out = d4.transform_batch(
                rng,
                tokens=np.repeat(tok[None, :], 8, axis=0),
                masks=np.repeat(msk[None, :], 8, axis=0),
                pi=np.repeat(pi[None, :], 8, axis=0),
                actions=np.full(8, act, dtype=np.int64),
            )
            for b in range(8):
                self.assertTrue(bool(out["masks"][b, out["actions"][b]]))
                self.assertAlmostEqual(float(out["pi"][b].sum()), 1.0, places=5)
                if g.action_mode == "place_pass":
                    self.assertEqual(bool(out["masks"][b, g.n_cells]), bool(msk[g.n_cells]))

    def test_sdpa_numerical_parity_and_hybrid_arch(self) -> None:
        g = Go9Game(max_moves=40)
        m = BoardTransformer(g, d_model=32, n_heads=4, depth=2, enable_work_head=True, arch="transformer")
        m.eval()
        tok = torch.from_numpy(g.encode_tokens(g.initial_state())).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(g.initial_state())).unsqueeze(0)
        # Verify SDPA equals explicit (Q@K^T + bias) softmax @ V
        blk = m.blocks[0]
        x = torch.cat([m.cls_token, m.token_emb(tok) + m.cell_pos_emb], dim=1)
        xn = blk.norm1(x)
        qkv = blk.attn.qkv(xn).view(1, tok.shape[1] + 1, 3, blk.attn.n_heads, blk.attn.d_head)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        bias = blk.attn.rel_bias(m.rel_idx).permute(2, 0, 1).unsqueeze(0)
        manual = blk.attn.proj((F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(blk.attn.d_head) + bias, dim=-1) @ v).transpose(1, 2).reshape(1, -1, 32))
        sdpa = blk.attn(xn, m.rel_idx)
        self.assertLess(float((manual - sdpa).abs().max().item()), 1e-5)

        mh = BoardTransformer(g, d_model=32, n_heads=4, depth=2, enable_work_head=False, arch="hybrid")
        out = mh(tok, msk, tau=0.05)
        (out["v"].sum() + out["Q"].max()).backward()

    def test_transition_replay_and_iid_td1(self) -> None:
        g = GAMES["othello8"]
        s0 = g.initial_state()
        a0 = g.legal_actions(s0)[0]
        s1 = g.step(s0, a0)
        a1 = g.legal_actions(s1)[0]
        s2 = g.step(s1, a1)
        tr = Trajectory(
            tokens=np.stack([g.encode_tokens(s0), g.encode_tokens(s1)], axis=0),
            legal_masks=np.stack([g.legal_mask(s0), g.legal_mask(s1)], axis=0),
            actions=np.array([a0, a1], dtype=np.int64),
            terminal_val=1.0,
            terminal_tokens_even=g.terminal_field_tokens(s2),
            terminal_tokens_odd=g.flip_tokens(g.terminal_field_tokens(s2)),
        )
        buf = TransitionReplayBuffer(16, g.n_cells, g.n_actions)
        buf.add_trajectory(tr)
        self.assertEqual(buf.size, 2)
        m = BoardTransformer(g, d_model=32, n_heads=4, depth=2)
        tm = BoardTransformer(g, d_model=32, n_heads=4, depth=2)
        d4 = D4Symmetry(g.rows, g.cols, g.n_actions)
        batch = buf.sample(8, np.random.default_rng(7), d4=d4)
        res = batch_iid_td1_loss(m, tm, batch, tau=0.05, device=torch.device("cpu"), field_weight=0.05)
        self.assertTrue(torch.isfinite(res["loss"]))
        res["loss"].backward()

    def test_hl_gauss_head_and_loss(self) -> None:
        g = GAMES["othello8"]
        m = BoardTransformer(g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=31)
        tok = torch.from_numpy(g.encode_tokens(g.initial_state())).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(g.initial_state())).unsqueeze(0)
        out = m(tok, msk, tau=1.0)
        self.assertIn("v_logits", out)
        self.assertEqual(tuple(out["v_logits"].shape), (1, 31))
        self.assertLess(abs(float(out["v"].item())), 1e-5)  # zero-init symmetric bins give V=0
        probs = torch.softmax(out["v_logits"], dim=-1)
        self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=5)
        loss = hl_gauss_loss(out["v_logits"], torch.tensor([0.8], dtype=torch.float32))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_idea28_self_cond_d4_zero_init_and_grad(self) -> None:
        g = GAMES["othello8"]
        st = g.initial_state()
        for _ in range(4):
            la = list(g.legal_actions(st))
            st = g.step(st, int(la[0]))
        tok = torch.from_numpy(g.encode_tokens(st)).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(st)).unsqueeze(0)

        # 1. Compute manual phase bucket compatibility across Othello8 and Go9 CLS (+6)
        b_oth = compute_manual_phase_bucket(tok, n_buckets=8)
        self.assertEqual(b_oth.shape, (1,))
        self.assertGreaterEqual(int(b_oth.item()), 0)
        self.assertLess(int(b_oth.item()), 8)
        g9 = Go9Game(max_moves=40)
        st9 = g9.step(g9.step(g9.initial_state(), g9.gtp_to_action("E5")), g9.pass_action)
        tok9_cls = torch.from_numpy(g9.encode_tokens(st9)).unsqueeze(0)
        b_go = compute_manual_phase_bucket(tok9_cls, n_buckets=8)
        self.assertEqual(int(b_go.item()), 0)  # 1 stone * 8 // 81 == 0

        # 2. Backward compatibility (none matches baseline state_dict + real idea26 loader check)
        torch.manual_seed(17)
        m_none = BoardTransformer(g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, cond_mode="none")
        self.assertFalse(any(
            k in sd_k for sd_k in m_none.state_dict()
            for k in ("cond_mod", "expert_router", "ffn_experts", "head_router", "clora_v_head", "bucket_emb", "bucket_v_head")
        ))
        out_none = m_none(tok, msk, tau=1.0)

        # 3. Zero-init identity check when loading shared trunk/head weights from dense_base
        for mode in ("manual_8bucket", "sc_ada", "sc_clora"):
            m_cond = BoardTransformer(g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, cond_mode=mode)
            missing, unexpected = m_cond.load_state_dict(m_none.state_dict(), strict=False)
            self.assertEqual(len(unexpected), 0)
            self.assertGreater(len(missing), 0)
            out_c = m_cond(tok, msk, tau=1.0)
            self.assertLess(float((out_c["v"] - out_none["v"]).abs().max().item()), 1e-5)
            self.assertLess(float((out_c["log_pi"] - out_none["log_pi"]).abs().max().item()), 1e-5)

        # 4. Exact 8-fold D4 equivariance of SelfCondAdaMod + ContinuousLowRankExperts + D4-symmetrized HybridBlock2D
        d4 = D4Symmetry(g.rows, g.cols, g.n_actions)
        mod = SelfCondAdaMod(32)
        with torch.no_grad():
            mod.mlp[2].weight.normal_(0, 0.05)
            mod.mlp[2].bias.normal_(0, 0.02)
        clora = ContinuousLowRankExperts(32, 32, n_experts=4, rank=8)
        with torch.no_grad():
            clora.B.normal_(0, 0.05)
        w = torch.softmax(torch.tensor([[0.4, -0.2, 0.8, -0.5]]), dim=-1)
        x_cells = torch.randn(1, g.n_cells, 32)
        c_vec = torch.randn(1, 32)
        mod_out = mod(c_vec)
        y0 = clora(x_cells, w)
        for grp in range(8):
            idx = torch.from_numpy(d4.cell_gather[grp])
            x_perm = x_cells[:, idx, :]
            y_perm = clora(x_perm, w)
            self.assertLess(float((y_perm - y0[:, idx, :]).abs().max().item()), 1e-5)
            mod_g = mod(c_vec)
            for a_t, b_t in zip(mod_out, mod_g):
                self.assertLess(float((a_t - b_t).abs().max().item()), 1e-6)

        # Full D4 equivariance on HybridBlock2D (sc_clora) with symmetric rel_bias & isotropic 3x3 conv
        blk = HybridBlock2D(32, 4, g.n_cells * 4, g.rows, g.cols, cond_mode="sc_clora", n_experts=4, lora_rank=8)
        with torch.no_grad():
            blk.cond_mod.mlp[2].weight.normal_(0, 0.05)
            blk.ffn_experts.B.normal_(0, 0.05)
            blk.expert_router.weight.normal_(0, 0.1)
            blk.conv_gate.fill_(0.2)
            # Make 3x3 dw_conv radially D4-isotropic and attn rel_bias zero for strict mathematical D4 check
            k_iso = torch.randn(32, 1, 3, 3) * 0.05
            k_sym = sum(torch.rot90(k_iso, r, dims=(-2, -1)) + torch.rot90(k_iso.flip(-1), r, dims=(-2, -1)) for r in range(4)) / 8.0
            blk.dw_conv.weight.copy_(k_sym)
            blk.attn.rel_bias.weight.zero_()
        x_full = torch.cat([torch.randn(1, 1, 32), x_cells], dim=1)
        rel_dummy = torch.zeros((g.n_cells + 1, g.n_cells + 1), dtype=torch.long)
        routes_ref: list[torch.Tensor] = []
        blk_ref = blk(x_full, rel_dummy, route_out=routes_ref)
        for grp in range(8):
            idx = torch.from_numpy(d4.cell_gather[grp])
            x_perm = torch.cat([x_full[:, :1], x_full[:, 1:][:, idx, :]], dim=1)
            routes_g: list[torch.Tensor] = []
            blk_g = blk(x_perm, rel_dummy, route_out=routes_g)
            self.assertLess(float((blk_g[:, :1] - blk_ref[:, :1]).abs().max().item()), 1e-5)
            self.assertLess(float((blk_g[:, 1:] - blk_ref[:, 1:][:, idx, :]).abs().max().item()), 1e-5)
            self.assertLess(float((routes_g[0] - routes_ref[0]).abs().max().item()), 1e-6)

        # 5. Gradient flow over 3 AdamW steps for all conditioning/expert/bucket params (manual_8bucket, sc_ada, sc_clora)
        st_next = g.step(st, int(g.legal_actions(st)[0]))
        tok2 = torch.cat([tok, torch.from_numpy(g.encode_tokens(st_next)).unsqueeze(0)], dim=0)
        msk2 = torch.cat([msk, torch.from_numpy(g.legal_mask(st_next)).unsqueeze(0)], dim=0)
        v_tgt = torch.tensor([0.6, -0.4], dtype=torch.float32)
        pi_tgt = torch.zeros_like(msk2, dtype=torch.float32)
        for row_i in range(2):
            legal_idx = torch.nonzero(msk2[row_i], as_tuple=False).squeeze(-1)
            if len(legal_idx) > 1:
                pi_tgt[row_i, legal_idx[0]] = 0.7
                pi_tgt[row_i, legal_idx[1:]] = 0.3 / float(len(legal_idx) - 1)
            else:
                pi_tgt[row_i, legal_idx] = 1.0
        for mode in ("manual_8bucket", "sc_ada", "sc_clora"):
            m_tr = BoardTransformer(g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, cond_mode=mode)
            opt = torch.optim.AdamW(m_tr.parameters(), lr=1e-2)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                o = m_tr(tok2, msk2, tau=1.0)
                loss = wdl_value_loss(o["v_logits"], v_tgt) - (pi_tgt * o["log_pi"].masked_fill(~msk2, 0.0)).sum(dim=-1).mean()
                loss.backward()
                if mode == "sc_clora":
                    self.assertIn("route_weights", o)
                    self.assertEqual(tuple(o["route_weights"].shape), (2, 3, 4))
                opt.step()
            self.assertGreater(float(m_tr.blocks[0].cond_mod.mlp[2].weight.grad.abs().sum().item()), 0.0)
            if mode == "manual_8bucket":
                self.assertGreater(float(m_tr.bucket_emb.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.bucket_v_head.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.bucket_place_head.weight.grad.abs().sum().item()), 0.0)
            elif mode == "sc_clora":
                self.assertGreater(float(m_tr.blocks[0].expert_router.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.blocks[0].ffn_experts.A.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.blocks[0].ffn_experts.B.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.head_router.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.clora_v_head.B.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(m_tr.clora_place_head.B.grad.abs().sum().item()), 0.0)

        # 6. Verify real idea-0026 checkpoints (if present locally) load cleanly with strict backward compatibility
        from minimax_flow import run_pbbvw as _rp
        i26_dir = Path(__file__).resolve().parents[1] / "idea26_artifacts"
        if (i26_dir / "go9_pb_gumbel_wdl_uos_p1.pt").exists() and (i26_dir / "go9_pb_gumbel_wdl_uos_p12.pt").exists():
            m_u1, _ = _rp._load_arm_model(g9, i26_dir, "go9", "pb_gumbel_wdl_uos_p1", 128, 6, False, torch.device("cpu"))
            m_u12, _ = _rp._load_arm_model(g9, i26_dir, "go9", "pb_gumbel_wdl_uos_p12", 128, 6, False, torch.device("cpu"))
            self.assertEqual(m_u1.cond_mode, "none")
            self.assertEqual(m_u12.cond_mode, "none")

    def test_cond_start_layer_and_muon_optimizer(self) -> None:
        import json as _json
        from tempfile import TemporaryDirectory
        from minimax_flow.muon import build_hybrid_muon_adamw, split_muon_adamw_params
        from minimax_flow.run_pbbvw import _load_go9_pbbvw_agents

        g = GAMES["othello8"]
        st = g.initial_state()
        for _ in range(3):
            st = g.step(st, int(g.legal_actions(st)[0]))
        tok = torch.from_numpy(g.encode_tokens(st)).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(st)).unsqueeze(0)
        d4 = D4Symmetry(g.rows, g.cols, g.n_actions)

        # 1. cond_start_layer=1 removes Layer 0 cond_mod/experts while preserving zero-init & D4 equivariance
        m_none = BoardTransformer(g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, cond_mode="none")
        for mode in ("sc_ada", "sc_clora"):
            m_l1 = BoardTransformer(
                g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
                cond_mode=mode, cond_start_layer=1,
            )
            self.assertEqual(m_l1.blocks[0].cond_mode, "none")
            self.assertEqual(m_l1.blocks[1].cond_mode, mode)
            self.assertFalse(hasattr(m_l1.blocks[0], "cond_mod"))
            self.assertTrue(hasattr(m_l1.blocks[1], "cond_mod"))
            missing, unexpected = m_l1.load_state_dict(m_none.state_dict(), strict=False)
            self.assertEqual(len(unexpected), 0)
            self.assertGreater(len(missing), 0)
            out_n = m_none(tok, msk, tau=1.0)
            out_l1 = m_l1(tok, msk, tau=1.0)
            self.assertLess(float((out_l1["v"] - out_n["v"]).abs().max().item()), 1e-5)
            if mode == "sc_clora":
                self.assertEqual(tuple(out_l1["route_weights"].shape), (1, 2, 4))

            # Symmetrize D4 parameters in blk 1 to verify exact 8-fold equivariance
            with torch.no_grad():
                for b in m_l1.blocks:
                    k_iso = b.dw_conv.weight.detach().clone()
                    k_sym = sum(torch.rot90(k_iso, r, dims=(-2, -1)) + torch.rot90(k_iso.flip(-1), r, dims=(-2, -1)) for r in range(4)) / 8.0
                    b.dw_conv.weight.copy_(k_sym)
                    b.attn.rel_bias.weight.zero_()
                m_l1.cell_pos_emb.zero_()
                m_l1.blocks[1].cond_mod.mlp[2].weight.normal_(0, 0.05)
                if mode == "sc_clora":
                    m_l1.blocks[1].ffn_experts.B.normal_(0, 0.05)
                    m_l1.head_router.weight.normal_(0, 0.05)
            ref = m_l1(tok, msk, tau=1.0)
            for grp in range(8):
                c_idx = torch.from_numpy(d4.cell_gather[grp])
                a_idx = torch.from_numpy(d4.act_gather[grp])
                og = m_l1(tok[:, c_idx], msk[:, a_idx], tau=1.0)
                self.assertLess(float((og["v"] - ref["v"]).abs().max().item()), 1e-5)
                self.assertLess(float((og["pi"] - ref["pi"][:, a_idx]).abs().max().item()), 1e-5)

        # 2. Hybrid Muon+AdamW split completeness, disjointness, and 3-step gradient convergence
        m_muon = BoardTransformer(
            g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
            enable_aux_heads=True, cond_mode="sc_ada", cond_start_layer=1,
        )
        mp, ap, m_names, a_names = split_muon_adamw_params(m_muon)
        all_p = [p for p in m_muon.parameters() if p.requires_grad]
        self.assertEqual(len(mp) + len(ap), len(all_p))
        self.assertEqual(len({id(p) for p in mp} | {id(p) for p in ap}), len(all_p))
        self.assertTrue(all(p.ndim == 2 for p in mp))
        self.assertTrue(all(("cond_mod" not in n) and ("token_emb" not in n) and ("v_head" not in n) for n in m_names))
        self.assertTrue(any("blocks.1.cond_mod.mlp" in n for n in a_names))

        opt = build_hybrid_muon_adamw(m_muon, muon_lr=0.002, adamw_lr=1e-3, weight_decay=1e-4, muon_weight_decay=0.01)
        pi_tgt = torch.zeros_like(msk, dtype=torch.float32)
        legal_idx = torch.nonzero(msk[0], as_tuple=False).squeeze(-1)
        pi_tgt[0, legal_idx[0]] = 0.7
        pi_tgt[0, legal_idx[1:]] = 0.3 / float(max(1, len(legal_idx) - 1))
        v_tgt = torch.tensor([0.6], dtype=torch.float32)
        w0 = m_muon.blocks[0].ffn.w13.weight.detach().clone()
        cm0 = m_muon.blocks[1].cond_mod.mlp[2].weight.detach().clone()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            o = m_muon(tok, msk, tau=1.0)
            loss = 0.35 * wdl_value_loss(o["v_logits"], v_tgt) - (pi_tgt * o["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_muon.parameters(), 1.0)
            opt.step()
            self.assertTrue(bool(torch.isfinite(loss).item()))
        self.assertGreater(float((m_muon.blocks[0].ffn.w13.weight - w0).abs().max().item()), 1e-5)
        self.assertGreater(float((m_muon.blocks[1].cond_mod.mlp[2].weight - cm0).abs().max().item()), 1e-5)

        # Verify SelfCondAdaMod normalize_input=True is strictly scale-invariant (1000x c amplification -> identical modulations)
        mod_norm = SelfCondAdaMod(32, normalize_input=True)
        with torch.no_grad():
            mod_norm.mlp[2].weight.normal_(0, 0.05)
            mod_norm.mlp[2].bias.normal_(0, 0.02)
        c_test = torch.randn(2, 32)
        o_1x = mod_norm(c_test)
        o_1000x = mod_norm(c_test * 1000.0)
        for a_t, b_t in zip(o_1x, o_1000x):
            self.assertLess(float((a_t - b_t).abs().max().item()), 1e-5)
        m_cn = BoardTransformer(
            g, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
            cond_mode="sc_ada", cond_start_layer=1, cond_norm=True,
        )
        self.assertTrue(m_cn.blocks[1].cond_mod.normalize_input)

        # 3. _load_go9_pbbvw_agents supports S1b-Clean & S1b-Full cleanly
        g9 = Go9Game(max_moves=40)
        with TemporaryDirectory() as td:
            sd = Path(td)
            for arm, cm, csl in (
                ("pb_gumbel_wdl_s1b_clean", "none", 0),
                ("pb_gumbel_wdl_s1b_full", "sc_ada", 1),
            ):
                m = BoardTransformer(
                    g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
                    pass_token_mode="cls", enable_aux_heads=True, cond_mode=cm, cond_start_layer=csl,
                )
                torch.save(m.state_dict(), sd / f"go9_{arm}.pt")
                (sd / f"go9_{arm}_meta.json").write_text(_json.dumps({
                    "d_model": 32, "depth": 2, "arch": "hybrid", "value_bins": 3,
                    "pass_token_mode": "cls", "use_proof_bounds": False,
                    "enable_aux_heads": True, "score_bins": 21,
                    "cond_mode": cm, "cond_start_layer": csl,
                }), encoding="utf-8")
            agents = _load_go9_pbbvw_agents(sd, sd, g9, torch.device("cpu"))
            self.assertIn("S1b-Clean@4M(S1C_16)", agents)
            self.assertIn("S1b-Full@4M(S1F_16)", agents)
            self.assertFalse(agents["S1b-Clean@4M(S1C_16)"].use_proof_bounds)
            self.assertFalse(agents["S1b-Full@4M(S1F_16)"].use_proof_bounds)
            self.assertEqual(agents["S1b-Full@4M(S1F_16)"].model.cond_mode, "sc_ada")
            self.assertEqual(agents["S1b-Full@4M(S1F_16)"].model.cond_start_layer, 1)


@unittest.skipUnless(HAS_RUST, "pgrm_core extension not installed")
class PBBVWTests(unittest.TestCase):
    def test_pb_search_gomoku15_forced_win_and_m1_parity(self) -> None:
        g15 = GAMES["gomoku15"]
        s = g15.initial_state()
        for k in range(3):
            s = g15.step(s, 7 * 15 + 5 + k)
            s = g15.step(s, k)
        s = g15.step(s, 7 * 15 + 8)
        s = g15.step(s, 2 * 15)

        # Even if model gives modest prior, PBSearchForest must prove forced win + stop early
        m = BoardTransformer(g15, d_model=32, n_heads=4, depth=2, enable_work_head=True)
        m.eval()
        with torch.no_grad():
            m.place_head.bias.zero_()
        ag1 = PBSearchAgent(g15, m, torch.device("cpu"), budget_evals=1)
        tok = torch.from_numpy(g15.encode_tokens(s)).unsqueeze(0)
        msk = torch.from_numpy(g15.legal_mask(s)).unsqueeze(0)
        self.assertEqual(ag1.select_action(s), int(m(tok, msk, tau=0.025)["Q"].argmax().item()))

        best, _, fs, proven, hv, ev = pb_search_batch(
            g15, [s], m, torch.device("cpu"), n_evals_per_root=16, leaves_per_step=4, harvest=True,
        )
        self.assertIn(best[0], g15.legal_actions(s))
        self.assertIsNotNone(hv)
        self.assertGreaterEqual(hv[0], 1)

        # Codex P0-1 regression: through Python pb_search_batch, losing move 5 with huge prior Q=+2.0
        # vs instant winning move 114 with Q=+0.5 MUST prove +1.0, pick 114, and give pi[5]==0.0!
        class _DummyPBNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.d_model = 32
                self.depth = 2
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, tok, msk, *, tau: float = 0.05):
                b = tok.shape[0]
                qh = torch.full((b, 225), -0.5, dtype=torch.float32, device=tok.device)
                qh[:, 5] = 2.0
                qh[:, 114] = 0.5
                qh = qh.masked_fill(~msk, -1e9)
                v = torch.zeros(b, dtype=torch.float32, device=tok.device)
                sig = torch.full((b,), 0.5, dtype=torch.float32, device=tok.device)
                lw = torch.ones(b, dtype=torch.float32, device=tok.device)
                return {"Q_hard": qh, "Q": qh, "v": v, "sigma": sig, "log_work": lw}

        s2 = g15.initial_state()
        for mv in (110, 0, 111, 1, 112, 2, 113, 3):
            s2 = g15.step(s2, mv)
        b2, p2, fs2, prov2, hv2, ev2 = pb_search_batch(
            g15, [s2], _DummyPBNet(), torch.device("cpu"), n_evals_per_root=16, leaves_per_step=4, harvest=True,
        )
        self.assertEqual(prov2[0], 1)
        self.assertAlmostEqual(fs2[0], 1.0, places=5)
        self.assertEqual(b2[0], 114)
        self.assertEqual(ev2, 1)
        self.assertEqual(float(p2[0][5]), 0.0)
        self.assertGreater(float(p2[0][114]), 0.99)

        # Codex P1-4 regression: Q_hard yields identical V=0 at budget=1 and budget=2 on zero-init empty board
        m0 = BoardTransformer(g15, d_model=32, n_heads=4, depth=2, enable_work_head=True)
        m0.eval()
        _, _, f1, _, _, _ = pb_search_batch(g15, [g15.initial_state()], m0, torch.device("cpu"), n_evals_per_root=1, harvest=False)
        _, _, f2, _, _, _ = pb_search_batch(g15, [g15.initial_state()], m0, torch.device("cpu"), n_evals_per_root=2, leaves_per_step=1, harvest=False)
        self.assertLess(abs(f1[0]), 1e-4)
        self.assertLess(abs(f2[0]), 1e-4)

    def test_gumbel_search_and_train_smoke(self) -> None:
        g = GAMES["othello8"]
        m = BoardTransformer(g, d_model=32, n_heads=4, depth=2, enable_work_head=False)
        s = g.initial_state()
        best, pis, vmix, ev = gumbel_search_batch(g, [s], m, torch.device("cpu"), n_evals_per_root=16, add_gumbel=False)
        self.assertIn(best[0], g.legal_actions(s))
        self.assertAlmostEqual(float(pis[0].sum()), 1.0, places=5)
        self.assertLessEqual(ev, 16)
        ag = GumbelSearchAgent(g, m, torch.device("cpu"), budget_evals=16)
        self.assertIn(ag.select_action(s), g.legal_actions(s))

        cfg = PBBVWConfig(d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4)
        res = train_gumbel_az(g, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=3, device=torch.device("cpu"), eval_every=1)
        self.assertGreaterEqual(res["cum_nn_evals"], 3000)
        self.assertGreater(res["train_rows"], 0)
        self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

    def test_pb_gumbel_python_ffi_codex_p0_and_train_smoke(self) -> None:
        g15 = GAMES["gomoku15"]

        class _DummyGNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.d_model = 32
                self.depth = 2
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, tok, msk, *, tau: float = 1.0):
                b = tok.shape[0]
                lp = torch.full((b, 225), -2.0, dtype=torch.float32, device=tok.device)
                lp[:, 5] = 4.0
                lp[:, 114] = 3.5
                lp = lp.masked_fill(~msk, -1e9)
                v = torch.zeros(b, dtype=torch.float32, device=tok.device)
                return {"log_pi": lp, "v": v}

        s = g15.initial_state()
        for mv in (110, 0, 111, 1, 112, 2, 113, 3):
            s = g15.step(s, mv)
        best, pis, vmix, ev = gumbel_search_batch(
            g15, [s], _DummyGNet(), torch.device("cpu"),
            n_evals_per_root=16, max_considered_actions=16, add_gumbel=False, use_proof_bounds=True,
        )
        self.assertEqual(best[0], 114)
        self.assertLess(ev, 16)
        self.assertAlmostEqual(float(vmix[0]), 1.0, places=5)
        self.assertEqual(float(pis[0][5]), 0.0)
        self.assertAlmostEqual(float(pis[0][114]), 1.0, places=5)

        for g in (GAMES["othello8"], Go9Game(max_moves=12)):
            cfg = PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
                use_proof_bounds=True, value_bins=31, train_fast_value_field=True,
            )
            res = train_gumbel_az(g, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=3, device=torch.device("cpu"), eval_every=1)
            self.assertGreaterEqual(res["cum_nn_evals"], 3000)
            self.assertGreater(res["train_rows"], 0)
            self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

    def test_pb_gumbel_dag_ews_rgsc_smoke(self) -> None:
        g = GAMES["othello8"]
        tok = torch.from_numpy(g.encode_tokens(g.initial_state())).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(g.initial_state())).unsqueeze(0)

        m_det = BoardTransformer(g, d_model=32, n_heads=4, depth=2, enable_work_head=True, detach_work_head=True, arch="hybrid", value_bins=31)
        m_det(tok, msk)["log_work"].sum().backward()
        self.assertIsNone(m_det.token_emb.weight.grad)

        m_ews = BoardTransformer(g, d_model=32, n_heads=4, depth=2, enable_work_head=True, detach_work_head=False, arch="hybrid", value_bins=31)
        opt = torch.optim.AdamW(m_ews.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            (m_ews(tok, msk)["log_work"] - 3.0).pow(2).sum().backward()
            opt.step()
        self.assertIsNotNone(m_ews.token_emb.weight.grad)
        self.assertGreater(float(m_ews.token_emb.weight.grad.abs().sum().item()), 0.0)

        g15 = GAMES["gomoku15"]
        s15 = g15.initial_state()
        m15 = BoardTransformer(g15, d_model=32, n_heads=4, depth=2, enable_work_head=True, detach_work_head=False, arch="hybrid", value_bins=31)
        _, _, _, _, lws, ev15, dh15 = gumbel_search_batch(
            g15, [s15], m15, torch.device("cpu"),
            n_evals_per_root=16, max_considered_actions=8, add_gumbel=True,
            use_proof_bounds=True, use_dag=True, return_stats=True,
        )
        self.assertLessEqual(ev15, 16)
        self.assertGreaterEqual(dh15, 0)
        self.assertTrue(math.isfinite(lws[0]) and lws[0] >= 0.0)

        for gm in (g, Go9Game(max_moves=12)):
            cfg = PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
                use_proof_bounds=True, value_bins=31, train_fast_value_field=True,
                use_dag=(gm.name != "go9"), use_ews_flow=True, rgsc_prob=0.5,
            )
            res = train_gumbel_az(gm, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=3, device=torch.device("cpu"), eval_every=1)
            self.assertGreaterEqual(res["cum_nn_evals"], 3000)
            self.assertEqual(res["ews_nonzero_grad_frac"], 1.0)
            self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

    def test_train_pbbvw_smoke_all_level1_and_go9(self) -> None:
        device = torch.device("cpu")
        for g in (GAMES["gomoku15"], GAMES["othello8"], Go9Game(max_moves=12)):
            cfg = PBBVWConfig(d_model=32, depth=2, node_batch_size=16, td_batch_size=16, n_parallel_sp=8)
            res = train_pbbvw(
                g, cfg, seed=17, rounds=4, evals_per_round=400, train_steps_per_round=4, device=device, eval_every=1,
            )
            self.assertGreaterEqual(res["cum_nn_evals"], 1500)
            self.assertGreater(res["train_rows"], 0)
            self.assertTrue(math.isfinite(res["total_petaflops"]))
            self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))
            if g.name == "go9":
                # Codex P2-11 regression: ensure completed trajectories & IID TD actually executed
                self.assertGreater(res["history"][-1]["n_trajs"], 0)
                self.assertGreater(res["target_fwd_rows"], 0)

    def test_katago_dead_stone_strip_and_parse(self) -> None:
        self.assertEqual(_parse_gtp_score_value("B+3.0"), 3.0)
        self.assertEqual(_parse_gtp_score_value("W+2.5"), -2.5)
        self.assertEqual(_parse_gtp_score_value("0"), 0.0)
        self.assertEqual(_parse_gtp_score_value("DRAW"), 0.0)

        g = Go9Game(max_moves=100)
        st = g.initial_state()
        for mv in ("B9", "A8", "J1", "B8", "J2", "C9"):
            st = g.step(st, g.gtp_to_action(mv))
        raw_diff = g.tromp_taylor_score(st)
        clean_st = _strip_dead_stones(g, st, "B9")
        clean_diff = g.tromp_taylor_score(clean_st)
        # Stripping dead Black stone B9 (plus making empty A9/B9 White-only eyes) shifts diff by -3.0
        self.assertAlmostEqual(raw_diff - clean_diff, 3.0, places=6)

    def test_calibrated_c_visit_c_scale_and_root_buf_cap(self) -> None:
        g = Go9Game(max_moves=12)
        m = BoardTransformer(
            g, d_model=32, n_heads=4, depth=2,
            enable_work_head=True, detach_work_head=False, arch="hybrid", value_bins=31,
        )
        ag = GumbelSearchAgent(
            g, m, torch.device("cpu"), budget_evals=8, c_visit=10.0, c_scale=0.1, use_proof_bounds=True,
        )
        act = ag.select_action(g.initial_state())
        self.assertIn(act, g.legal_actions(g.initial_state()))

        cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
            use_proof_bounds=True, value_bins=31, train_fast_value_field=False,
            use_dag=False, use_ews_flow=True, rgsc_prob=0.25,
            c_visit=10.0, c_scale=0.25, root_buf_cap=1024,
        )
        res = train_gumbel_az(
            g, cfg, seed=17, rounds=2, evals_per_round=800, train_steps_per_round=2,
            device=torch.device("cpu"), eval_every=1,
        )
        self.assertGreaterEqual(res["cum_nn_evals"], 1500)
        self.assertLessEqual(res["history"][-1]["root_buf_size"], 1024)
        self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

    def test_wdl_value_head_and_cls_pass_mode(self) -> None:
        g = Go9Game(max_moves=20)
        m = BoardTransformer(
            g, d_model=32, n_heads=4, depth=2,
            arch="hybrid", value_bins=3, pass_token_mode="cls",
        )
        m.eval()
        self.assertEqual(m.token_emb.num_embeddings, 6)
        self.assertIsNotNone(m.pass_cls_emb)
        self.assertEqual(tuple(m.pass_cls_emb.shape), (1, 1, 32))

        st = g.initial_state()
        for mv in ("D5", "F5", "D4", "F6"):
            st = g.step(st, g.gtp_to_action(mv))
        tok = torch.from_numpy(g.encode_tokens(st)).unsqueeze(0)
        msk = torch.from_numpy(g.legal_mask(st)).unsqueeze(0)
        with torch.no_grad():
            o0 = m(tok, msk)
            o6 = m(tok + 6, msk)
        self.assertLess(float((o0["v"] - o6["v"]).abs().max().item()), 1e-6)
        self.assertLess(float((o0["log_pi"] - o6["log_pi"]).abs().max().item()), 1e-6)

        with torch.no_grad():
            m.pass_cls_emb.normal_(mean=0.0, std=0.2)
        st_p = g.step(st, g.pass_action)
        tok_p = g.encode_tokens(st_p)
        msk_p = g.legal_mask(st_p)
        d4 = D4Symmetry(g.rows, g.cols, g.n_actions)
        rng = np.random.default_rng(7)
        tok_b = np.repeat(tok_p[None, :], 8, axis=0)
        msk_b = np.repeat(msk_p[None, :], 8, axis=0)
        tr = d4.transform_batch(rng, tokens=tok_b, masks=msk_b)
        self.assertTrue(bool((tr["tokens"][:, 0] >= 6).all()))
        self.assertEqual(int(tr["tokens"].min()), 9)
        with torch.no_grad():
            o_tr = m(torch.from_numpy(tr["tokens"]), torch.from_numpy(tr["masks"]))
        self.assertTrue(bool(torch.isfinite(o_tr["v"]).all().item()))
        self.assertTrue(bool((o_tr["v"].abs() <= 1.0 + 1e-6).all().item()))
        self.assertTrue(bool((o_tr["log_pi"][~torch.from_numpy(tr["masks"])] <= -1e8).all().item()))

        m.zero_grad(set_to_none=True)
        m(tok, msk)["h_cls"].pow(2).sum().backward()
        self.assertIsNotNone(m.pass_cls_emb.grad)
        self.assertEqual(float(m.pass_cls_emb.grad.abs().sum().item()), 0.0)
        m.zero_grad(set_to_none=True)
        m(tok + 6, msk)["h_cls"].pow(2).sum().backward()
        self.assertGreater(float(m.pass_cls_emb.grad.abs().sum().item()), 0.0)

        v_logits = torch.nn.Parameter(torch.zeros((4, 3), dtype=torch.float32))
        opt = torch.optim.Adam([v_logits], lr=0.1)
        v_tgt = torch.tensor([-1.0, 0.0, 0.4, 1.0], dtype=torch.float32)
        dp = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        centers = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            loss = wdl_value_loss(v_logits, v_tgt, draw_prob=dp)
            loss.backward()
            opt.step()
        v_pred = torch.softmax(v_logits.detach(), dim=-1) @ centers
        self.assertLess(float((v_pred - v_tgt).abs().max().item()), 0.03)

        cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
            use_proof_bounds=True, value_bins=3, pass_token_mode="cls", use_dag=False,
            train_fast_value_field=False, c_visit=50.0, c_scale=1.0,
        )
        res = train_gumbel_az(
            Go9Game(max_moves=12), cfg, seed=17, rounds=2, evals_per_round=800, train_steps_per_round=2,
            device=torch.device("cpu"), eval_every=1,
        )
        self.assertGreaterEqual(res["cum_nn_evals"], 1500)
        self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

    def test_value_loss_weight_and_go9_factorial_loader(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from minimax_flow.run_pbbvw import _load_go9_pbbvw_agents

        self.assertEqual(PBBVWConfig().value_loss_weight, 1.0)
        g = Go9Game(max_moves=12)
        cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
            use_proof_bounds=True, value_bins=3, pass_token_mode="cls",
            train_fast_value_field=False, value_loss_weight=0.35,
        )
        res = train_gumbel_az(
            g, cfg, seed=17, rounds=1, evals_per_round=400, train_steps_per_round=2,
            device=torch.device("cpu"), eval_every=1,
        )
        self.assertGreaterEqual(res["cum_nn_evals"], 400)
        self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

        with TemporaryDirectory() as td:
            sd = Path(td)
            for arm, vb in (
                ("pb_gumbel_l1_hyb_cls_huber", 0),
                ("gumbel_az_l1_hyb_cls", 0),
                ("pb_gumbel_wdl_vw035", 3),
            ):
                m = BoardTransformer(g, d_model=128, n_heads=4, depth=6, arch="hybrid", value_bins=vb, pass_token_mode="cls")
                torch.save(m.state_dict(), sd / f"go9_{arm}.pt")
            agents = _load_go9_pbbvw_agents(sd, sd, g, torch.device("cpu"))
            self.assertIn("PB-Gumbel-Huber@4M(PGH16)", agents)
            self.assertIn("Gumbel-L1-Hyb@4M(GH16)", agents)
            self.assertIn("PB-Gumbel-WDL-Cal@4M(PGWC16)", agents)
            self.assertTrue(agents["PB-Gumbel-Huber@4M(PGH16)"].use_proof_bounds)
            self.assertFalse(agents["Gumbel-L1-Hyb@4M(GH16)"].use_proof_bounds)
            self.assertEqual(agents["PB-Gumbel-WDL-Cal@4M(PGWC16)"].model.value_bins, 3)

    def test_idea26_uos_ownership_aux_heads_and_pcr_surprise(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from minimax_flow.run_pbbvw import _load_go9_pbbvw_agents

        # 1. Exact Go9 area ownership + algebraic score identity + normalized margin sign flip
        g9 = Go9Game(komi=7.0, max_moves=100)
        st9 = g9.initial_state()
        for mv in ("B9", "J9", "B8", "J8", "A8", "H9"):
            st9 = g9.step(st9, g9.gtp_to_action(mv))
        own_st9 = g9.terminal_ownership_tokens(st9)
        self.assertEqual(own_st9.shape, (81,))
        self.assertEqual(int(own_st9[g9.gtp_to_action("A9")]), 1)  # Black surrounds A9
        self.assertEqual(int(own_st9[g9.gtp_to_action("A1")]), 0)  # Open dame
        my_a, opp_a = g9._area_masks(st9)
        self.assertEqual(int((own_st9 == 1).sum()), my_a.bit_count())
        self.assertEqual(int((own_st9 == 2).sum()), opp_a.bit_count())
        st9_p = g9.step(st9, g9.pass_action)
        self.assertEqual(g9.flip_tokens(own_st9).tolist(), g9.terminal_ownership_tokens(st9_p).tolist())
        m9 = g9.terminal_score_margin(st9)
        m9_p = g9.terminal_score_margin(st9_p)
        self.assertAlmostEqual(m9, -m9_p, places=6)
        self.assertLessEqual(abs(m9), 1.0)

        # 2. Othello8 ownership & continuous margin
        go8 = GAMES["othello8"]
        so8 = go8.initial_state()
        self.assertAlmostEqual(go8.terminal_score_margin(so8), 0.0, places=6)
        so8_1 = go8.step(so8, go8.legal_actions(so8)[0])
        self.assertLess(go8.terminal_score_margin(so8_1), 0.0)
        self.assertEqual(go8.terminal_ownership_tokens(so8).shape, (64,))

        # 3. D4 symmetry on opp_pi
        d4 = D4Symmetry(g9.rows, g9.cols, g9.n_actions)
        rng = np.random.default_rng(11)
        tok9 = g9.encode_tokens(st9)[None, :]
        msk9 = g9.legal_mask(st9)[None, :]
        opp_pi = np.zeros((1, g9.n_actions), dtype=np.float32)
        opp_pi[0, g9.gtp_to_action("A9")] = 0.75
        opp_pi[0, g9.pass_action] = 0.25
        tr9 = d4.transform_batch(rng, tokens=tok9, masks=msk9, opp_pi=opp_pi)
        self.assertAlmostEqual(float(tr9["opp_pi"][0, g9.pass_action]), 0.25, places=6)
        self.assertAlmostEqual(float(tr9["opp_pi"][0].sum()), 1.0, places=6)

        # 4. Aux heads forward + trunk gradient + default state_dict backward compatibility
        m_base = BoardTransformer(g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, pass_token_mode="cls")
        self.assertFalse(any("score_head" in k or "st_v_head" in k or "opp_place_head" in k for k in m_base.state_dict()))
        m_aux = BoardTransformer(
            g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, pass_token_mode="cls",
            enable_aux_heads=True, score_bins=21,
        )
        opt_aux = torch.optim.AdamW(m_aux.parameters(), lr=1e-2)
        sc_tgt = torch.tensor([0.5], dtype=torch.float32)
        st_tgt = torch.tensor([0.5], dtype=torch.float32)
        opp_tgt = torch.from_numpy(opp_pi)
        for _ in range(2):
            opt_aux.zero_grad(set_to_none=True)
            out_aux = m_aux(torch.from_numpy(tok9), torch.from_numpy(msk9))
            for key in ("score_logits", "score_mean", "st_v_logits", "st_v", "opp_pi_logits"):
                self.assertIn(key, out_aux)
            aux_loss = (
                hl_gauss_loss(out_aux["score_logits"], sc_tgt)
                + wdl_value_loss(out_aux["st_v_logits"], st_tgt)
                + (-(opp_tgt * F.log_softmax(out_aux["opp_pi_logits"], dim=-1)).sum(dim=-1)).mean()
            )
            aux_loss.backward()
            opt_aux.step()
        self.assertGreater(float(m_aux.score_head.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_aux.st_v_head.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_aux.opp_place_head.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(m_aux.token_emb.weight.grad)
        self.assertGreater(float(m_aux.token_emb.weight.grad.abs().sum().item()), 0.0)

        # 5. gumbel_search_batch KL recording without breaking return tuple
        kls: list[float] = []
        best, pis, vmix, ev = gumbel_search_batch(
            g9, [st9], m_aux, torch.device("cpu"),
            n_evals_per_root=16, max_considered_actions=8, add_gumbel=True,
            use_proof_bounds=True, out_kl_surprise=kls,
        )
        self.assertEqual(len(best), 1)
        self.assertLessEqual(ev, 16)
        self.assertEqual(len(kls), 1)
        self.assertTrue(math.isfinite(kls[0]) and 0.0 <= kls[0] <= 5.0)

        # 6. End-to-end training smoke on Go9 and Othello8 + loader check for idea-0026 arms
        for gm in (Go9Game(max_moves=14), GAMES["othello8"]):
            cfg = PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
                p_full_search=0.20, field_weight=0.50, ownership_mode="area",
                use_proof_bounds=True, value_bins=3, pass_token_mode="cls",
                train_fast_value_field=False, value_loss_weight=0.35,
                enable_aux_heads=True, score_loss_weight=0.08, st_value_weight=0.15,
                opp_policy_weight=0.15, policy_surprise_weight=0.50,
            )
            res = train_gumbel_az(
                gm, cfg, seed=17, rounds=2, evals_per_round=400, train_steps_per_round=2,
                device=torch.device("cpu"), eval_every=1,
            )
            self.assertGreaterEqual(res["cum_nn_evals"], 800)
            self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))

        with TemporaryDirectory() as td:
            sd = Path(td)
            for arm, aux, pb in (
                ("pb_gumbel_wdl_nopb_vw035", False, False),
                ("pb_gumbel_wdl_uos_p1", False, True),
                ("pb_gumbel_wdl_uos_p12", True, True),
                ("pb_gumbel_wdl_uos_p123", True, True),
            ):
                m = BoardTransformer(
                    g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
                    pass_token_mode="cls", enable_aux_heads=aux,
                )
                torch.save(m.state_dict(), sd / f"go9_{arm}.pt")
                import json as _json
                (sd / f"go9_{arm}_meta.json").write_text(_json.dumps({
                    "d_model": 32, "depth": 2, "arch": "hybrid", "value_bins": 3,
                    "pass_token_mode": "cls", "use_proof_bounds": pb,
                    "enable_aux_heads": aux, "score_bins": 21,
                }), encoding="utf-8")
            agents = _load_go9_pbbvw_agents(sd, sd, g9, torch.device("cpu"))
            self.assertIn("Gumbel-WDL-Cal@4M(GWC16)", agents)
            self.assertFalse(agents["Gumbel-WDL-Cal@4M(GWC16)"].use_proof_bounds)
            self.assertIn("UOS-P1@4M(U1_16)", agents)
            self.assertIn("UOS-P12@4M(U12_16)", agents)
            self.assertIn("UOS-P123@4M(U123_16)", agents)
            self.assertTrue(agents["UOS-P123@4M(U123_16)"].model.enable_aux_heads)


class Idea29IntraTreeAndFieldSumTests(unittest.TestCase):
    def test_intra_tree_unbiased_expectation_and_min_visits_filter(self) -> None:
        if not HAS_RUST:
            self.skipTest("pgrm_core Rust extension required")
        import pgrm_core
        from minimax_flow.pb_bvw import _serialize_roots

        for game_key in ("othello8", "go9"):
            gm = Go9Game(max_moves=160) if game_key == "go9" else GAMES[game_key]
            rng = np.random.default_rng(101)
            roots = []
            for _ in range(4):
                st = gm.initial_state()
                for _ in range(8):
                    acts = gm.legal_actions(st)
                    if not acts:
                        break
                    st = gm.step(st, int(acts[int(rng.integers(0, len(acts)))]))
                roots.append(st)

            m = BoardTransformer(gm, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
                                 pass_token_mode=("cls" if game_key == "go9" else "legacy"))
            m.eval()
            tok_r = torch.from_numpy(np.stack([gm.encode_tokens(s) for s in roots]))
            msk_r = torch.from_numpy(np.stack([gm.legal_mask(s) for s in roots]))
            with torch.no_grad():
                out_r = m(tok_r, msk_r, tau=1.0)
            go9_r, g15_b, o8_p = _serialize_roots(gm, roots)
            forest = pgrm_core.GumbelSearchForest(
                gm.name, go9_r, g15_b, o8_p,
                np.ascontiguousarray(out_r["log_pi"].numpy(), dtype=np.float32).tobytes(),
                np.ascontiguousarray(out_r["v"].numpy(), dtype=np.float32).tobytes(),
                max_moves=int(getattr(gm, "max_moves", gm.n_cells)), komi=float(getattr(gm, "komi", 7.0)),
                n_evals_per_root=16, max_considered_actions=16, c_visit=50.0, c_scale=1.0,
                add_gumbel=True, use_proof_bounds=(game_key == "othello8"), seed=77, use_dag=False,
            )
            while True:
                nxt = forest.next_pending_batch()
                if nxt is None:
                    break
                n_p, pt_b, pm_b = nxt
                pt = torch.from_numpy(np.frombuffer(pt_b, dtype=np.uint8).reshape(n_p, gm.n_cells).astype(np.int64))
                pm = torch.from_numpy(np.frombuffer(pm_b, dtype=np.uint8).reshape(n_p, gm.n_actions).astype(bool))
                with torch.no_grad():
                    po = m(pt, pm, tau=1.0)
                forest.apply_evals(
                    np.ascontiguousarray(po["log_pi"].numpy(), dtype=np.float32).tobytes(),
                    np.ascontiguousarray(po["v"].numpy(), dtype=np.float32).tobytes(),
                )

            # Compare Monte Carlo mean over 2000 seeds against deterministic enumeration for min_visits=1 and 2
            for min_v in (1, 2):
                t_idxs, atok_b, amsk_b, api_b, aw_b = forest.extract_all_intra_tree_nodes(min_visits=min_v)
                n_nodes = len(t_idxs)
                self.assertGreater(n_nodes, 0)
                atok = torch.from_numpy(np.frombuffer(atok_b, dtype=np.uint8).reshape(n_nodes, gm.n_cells).astype(np.int64))
                amsk = torch.from_numpy(np.frombuffer(amsk_b, dtype=np.uint8).reshape(n_nodes, gm.n_actions).astype(bool))
                api = torch.from_numpy(np.frombuffer(api_b, dtype=np.float32).reshape(n_nodes, gm.n_actions).copy())
                aw = torch.from_numpy(np.frombuffer(aw_b, dtype=np.float32).copy())
                with torch.no_grad():
                    ao = m(atok, amsk, tau=1.0)
                ace = -(api * ao["log_pi"].masked_fill(~amsk, 0.0)).sum(dim=-1)
                exact_total = float((aw * ace).sum().item())
                # Also verify no illegal mass and valid probabilities on all extracted internal nodes
                self.assertTrue(torch.allclose(api.sum(dim=-1), torch.ones(n_nodes), atol=1e-4))
                self.assertEqual(float(api.masked_fill(amsk, 0.0).abs().max().item()), 0.0)
                ce_lookup: dict[tuple[int, bytes, bytes], float] = {}
                for k_idx, tid in enumerate(t_idxs):
                    ce_lookup[(int(tid), bytes(atok[k_idx].numpy().astype(np.uint8).tobytes()), bytes(api[k_idx].numpy().astype(np.float32).tobytes()))] = float(ace[k_idx].item())

                n_draws = 2000
                mc_sum = 0.0
                for s_draw in range(1, n_draws + 1):
                    it_b, im_b, ip_b, iw_b, vis, _elig, _ = forest.extract_intra_tree_samples(min_visits=min_v, seed=s_draw)
                    iw = np.frombuffer(iw_b, dtype=np.float32).copy()
                    it_arr = np.frombuffer(it_b, dtype=np.uint8).reshape(4, gm.n_cells)
                    im_arr = np.frombuffer(im_b, dtype=np.uint8).reshape(4, gm.n_actions).astype(bool)
                    ip_arr = np.frombuffer(ip_b, dtype=np.float32).reshape(4, gm.n_actions)
                    for ti, v_ti in enumerate(vis):
                        if float(iw[ti]) > 0.0:
                            self.assertGreaterEqual(int(v_ti), min_v)
                            if s_draw <= 10:
                                self.assertAlmostEqual(float(ip_arr[ti].sum()), 1.0, places=4)
                                self.assertEqual(float(ip_arr[ti][~im_arr[ti]].max() if (~im_arr[ti]).any() else 0.0), 0.0)
                            ce_val = ce_lookup[(ti, bytes(it_arr[ti].tobytes()), bytes(ip_arr[ti].tobytes()))]
                            mc_sum += float(iw[ti]) * ce_val
                        else:
                            self.assertEqual(int(v_ti), 0)
                mc_mean = mc_sum / float(n_draws)
                rel_err = abs(mc_mean - exact_total) / max(1e-6, exact_total)
                self.assertLess(rel_err, 0.02, f"{game_key} min_v={min_v}: mc={mc_mean} vs exact={exact_total}")

            # Impossible min_visits must safely produce all-zero weights
            _, _, _, iw_zero_b, vis_zero, elig_zero, _ = forest.extract_intra_tree_samples(min_visits=999, seed=1)
            self.assertEqual(float(np.frombuffer(iw_zero_b, dtype=np.float32).max()), 0.0)
            self.assertEqual(sum(vis_zero), 0)
            self.assertEqual(sum(elig_zero), 0)

    def test_root_zero_dilution_and_field_sum_and_eval_aux_gating(self) -> None:
        g9 = Go9Game(max_moves=40)
        st = g9.initial_state()
        tok = torch.from_numpy(g9.encode_tokens(st)).unsqueeze(0).expand(4, -1).clone()
        msk = torch.from_numpy(g9.legal_mask(st)).unsqueeze(0).expand(4, -1).clone()
        fld_tgt = torch.zeros((4, g9.n_cells), dtype=torch.long)

        # 1. eval() omits aux outputs unless return_aux=True
        m_aux = BoardTransformer(g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3,
                                 pass_token_mode="cls", enable_aux_heads=True)
        m_aux.eval()
        with torch.no_grad():
            o_inf = m_aux(tok, msk, tau=1.0)
            o_aud = m_aux(tok, msk, tau=1.0, return_aux=True)
        for k in ("score_logits", "score_mean", "st_v_logits", "st_v", "opp_pi_logits"):
            self.assertNotIn(k, o_inf)
            self.assertIn(k, o_aud)

        # 2. field_reduction="sum" equals n_cells * mean loss exactly
        m_aux.train()
        out_f = m_aux(tok, msk, tau=1.0)
        ce_f = F.cross_entropy(out_f["field_logits"].reshape(-1, 3), fld_tgt.reshape(-1), reduction="none").reshape(4, -1)
        self.assertAlmostEqual(float(ce_f.sum(dim=-1).mean().item()), float(g9.n_cells) * float(ce_f.mean().item()), places=4)

        # 3. Root loss & gradient invariance when intra_w == 0, linear scaling when intra_w > 0
        pi_tgt = torch.softmax(torch.randn(4, g9.n_actions).masked_fill(~msk, -1e9), dim=-1)
        v_tgt = torch.tensor([0.2, -0.3, 0.5, -0.1])
        m_aux.zero_grad(set_to_none=True)
        o_base = m_aux(tok, msk, tau=1.0)
        base_loss = 0.35 * wdl_value_loss(o_base["v_logits"], v_tgt) + (-(pi_tgt * o_base["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1)).mean()
        base_loss.backward()
        grads_base = [p.grad.detach().clone() for p in m_aux.parameters() if p.grad is not None]

        m_aux.zero_grad(set_to_none=True)
        o_zero = m_aux(tok, msk, tau=1.0)
        zero_loss = 0.35 * wdl_value_loss(o_zero["v_logits"], v_tgt) + (-(pi_tgt * o_zero["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1)).mean()
        iw0 = torch.zeros(4)
        valid0 = iw0 > 0.0
        self.assertFalse(bool(valid0.any().item()))
        zero_loss.backward()
        grads_zero = [p.grad.detach().clone() for p in m_aux.parameters() if p.grad is not None]
        for g1, g2 in zip(grads_base, grads_zero):
            self.assertTrue(torch.allclose(g1, g2, atol=1e-7))

        # With one active internal sample, root value head gradient is completely unaffected while policy head receives additive intra grad
        v_bias_base = grads_base[[n for n, p in m_aux.named_parameters() if p.grad is not None].index("v_head.bias")]
        m_aux.zero_grad(set_to_none=True)
        o_root = m_aux(tok, msk, tau=1.0)
        root_l = 0.35 * wdl_value_loss(o_root["v_logits"], v_tgt) + (-(pi_tgt * o_root["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1)).mean()
        o_intra = m_aux(tok[:1], msk[:1], tau=1.0)
        ce_i = -(pi_tgt[:1] * o_intra["log_pi"].masked_fill(~msk[:1], 0.0)).sum(dim=-1)
        (root_l + (0.4 * ce_i).sum() / 4.0).backward()
        self.assertTrue(torch.allclose(m_aux.v_head.bias.grad, v_bias_base, atol=1e-6))

    def test_end_to_end_smoke_intra_tree_and_field_sum(self) -> None:
        if not HAS_RUST:
            self.skipTest("pgrm_core Rust extension required")
        gm = Go9Game(max_moves=14)
        for label, cfg in (
            ("intra", PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
                p_full_search=0.50, field_weight=0.0, use_proof_bounds=False, value_bins=3,
                pass_token_mode="cls", train_fast_value_field=False, value_loss_weight=0.35,
                intra_tree_policy=True, intra_tree_min_visits=1,
            )),
            ("st_sum", PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
                p_full_search=0.50, field_weight=0.006, field_reduction="sum", ownership_mode="stones",
                use_proof_bounds=False, value_bins=3, pass_token_mode="cls",
                train_fast_value_field=False, value_loss_weight=0.35,
            )),
        ):
            res = train_gumbel_az(gm, cfg, seed=17, rounds=2, evals_per_round=800, train_steps_per_round=2,
                                  device=torch.device("cpu"), eval_every=1)
            self.assertGreaterEqual(res["cum_nn_evals"], 1600)
            self.assertTrue(all(math.isfinite(h["train_loss"]) for h in res["history"]))
            self.assertGreater(res["train_rows"], 0)
            if label == "intra":
                self.assertGreater(res["train_rows"], 2 * 2 * 16)
                self.assertGreater(res["intra_valid_frac"], 0.0)
                self.assertGreater(res["intra_w_mean"], 0.0)
                self.assertGreater(res["grad_ratio_intra_to_root"], 0.0)
            else:
                self.assertGreater(res["grad_ratio_field_to_v"], 0.0)

    def test_resume_gumbel_az_checkpoint(self) -> None:
        if not HAS_RUST:
            self.skipTest("pgrm_core Rust extension required")
        gm = GAMES["othello8"]
        cfg = PBBVWConfig(
            arch="hybrid", d_model=24, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
            p_full_search=0.25, field_weight=0.0, use_proof_bounds=False, value_bins=3,
            pass_token_mode="legacy", train_fast_value_field=False, value_loss_weight=0.35,
        )
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            res1 = train_gumbel_az(
                gm, cfg, seed=17, rounds=1, evals_per_round=1600, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=tmp, arm_name="resume_test",
                eval_every=1, checkpoint_every=1,
            )
            resume_fp = tmp / "othello8_resume_test_resume.pt"
            self.assertTrue(resume_fp.exists())
            self.assertGreaterEqual(res1["cum_nn_evals"], 1600)
            self.assertGreater(res1["train_rows"], 0)

            res2 = train_gumbel_az(
                gm, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=tmp, arm_name="resume_test",
                eval_every=1, checkpoint_every=1, resume=True,
            )
            self.assertGreater(res2["cum_nn_evals"], res1["cum_nn_evals"])
            self.assertGreater(res2["train_rows"], res1["train_rows"])
            self.assertGreaterEqual(len(res2["history"]), 2)
            self.assertEqual(res2["history"][-1]["round"], 2)

    def test_interface_projection_zero_init_antiparallel_and_scale_invariance(self) -> None:
        torch.manual_seed(2029)
        g9 = Go9Game(max_moves=40)
        st = g9.initial_state()
        tok = torch.from_numpy(g9.encode_tokens(st)).unsqueeze(0).expand(4, -1).clone()
        msk = torch.from_numpy(g9.legal_mask(st)).unsqueeze(0).expand(4, -1).clone()
        fld_tgt = torch.randint(0, 3, (4, g9.n_cells), dtype=torch.long)
        pi_tgt = torch.softmax(torch.randn(4, g9.n_actions).masked_fill(~msk, -1e9), dim=-1)
        v_tgt = torch.tensor([0.2, -0.3, 0.5, -0.1])

        m = BoardTransformer(g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, pass_token_mode="cls")
        m.train()
        out = m(tok, msk, tau=1.0, return_interface=True)
        self.assertIn("h", out)
        self.assertIn("h_z", out)
        h_cells = out["h"][:, 1:, :]
        fh_w = m.field_head.weight.float()
        fh_b = m.field_head.bias.float()
        fld_logits = F.linear(h_cells.float(), fh_w, fh_b)
        ce_mean = F.cross_entropy(fld_logits.reshape(-1, 3), fld_tgt.reshape(-1), reduction="mean")
        ag_f = torch.autograd.grad(ce_mean, h_cells, retain_graph=True)[0]
        an_f = _compute_field_cells_grad(fld_logits, fld_tgt, fh_w)
        self.assertTrue(torch.allclose(ag_f.float(), an_f, atol=1e-6))

        # BF16 counterexample through actual production helper under autocast(bfloat16)
        lin_bf16 = torch.nn.Linear(1, 3, bias=False)
        with torch.no_grad():
            lin_bf16.weight.copy_(torch.tensor([[1.0], [1.001], [1.002]], dtype=torch.float32))
        h_bf16 = torch.ones((1, 1, 1), dtype=torch.bfloat16)
        y_bf16 = torch.zeros((1, 1), dtype=torch.long)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            fld_loss_bf16, an_bf16 = _private_field_forward_and_grad(h_bf16, y_bf16, lin_bf16)
        h_det_f32 = h_bf16.detach().float().requires_grad_(True)
        lg_ref = F.linear(h_det_f32, lin_bf16.weight.detach().float())
        loss_ref = F.cross_entropy(lg_ref.reshape(-1, 3), y_bf16.reshape(-1), reduction="mean")
        ag_bf16 = torch.autograd.grad(loss_ref, h_det_f32)[0]
        self.assertGreater(float(an_bf16.abs().item()), 1e-4)
        self.assertTrue(torch.allclose(fld_loss_bf16.detach().float(), loss_ref.detach(), atol=1e-6))
        self.assertTrue(torch.allclose(ag_bf16, an_bf16, atol=1e-6))

        # Unilateral upper-bound projection properties: antiparallel=0, zero r=0, scale invariance
        r_zero = torch.zeros_like(out["h"])
        e_z, _, ratio_z = _unilateral_proj_upper_bound(r_zero[:, 1:, :], an_f, r_zero, 0.25)
        self.assertEqual(float(e_z.abs().max().item()), 0.0)
        self.assertEqual(float(ratio_z.item()), 0.0)

        p_rand = torch.randn(4, g9.n_cells, 32)
        r_rand = torch.cat([torch.randn(4, 1, 32), p_rand], dim=1)
        e_anti, cos_anti, _ = _unilateral_proj_upper_bound(p_rand, -p_rand, r_rand, 0.25)
        self.assertAlmostEqual(float(cos_anti.item()), -1.0, places=5)
        self.assertTrue(torch.allclose(e_anti, torch.zeros_like(e_anti), atol=1e-6))

        f_rand = torch.randn(4, g9.n_cells, 32)
        e_1, _, ratio_1 = _unilateral_proj_upper_bound(p_rand, f_rand, r_rand, 0.25)
        denom_pe = float(p_rand.norm().item() * e_1.norm().item())
        self.assertGreaterEqual(float((p_rand * e_1).sum().item()) / max(1e-12, denom_pe), -1e-6)
        self.assertLessEqual(float(ratio_1.item()), 0.25 + 1e-6)
        e_scaled, _, _ = _unilateral_proj_upper_bound(100.0 * p_rand, 0.01 * f_rand, 100.0 * r_rand, 0.25)
        self.assertTrue(torch.allclose(e_scaled, 100.0 * e_1, atol=1e-4, rtol=1e-5))

        # Production hook check: exact autograd gamma-gradient parity, known cross-fold cosines, CLS passthrough, and non-finite guard
        d_hk = 8
        n_c = 4
        h_z_tst = torch.randn(4, 1 + n_c, d_hk)
        gamma_tst = torch.ones(d_hk, requires_grad=True)
        r_hk = torch.zeros(4, 1 + n_c, d_hk)
        r_hk[:, 0, 0] = 2.0
        r_hk[:2, 0, 1] = 2.0
        r_hk[2:, 0, 1] = -2.0
        h_z_tst[:, 0, :] = 0.0
        h_z_tst[:, 0, 0] = 1.0
        h_z_tst[:2, 0, 1] = 1.0
        h_z_tst[2:, 0, 1] = -1.0
        # Zero out cell contribution in G1/G2 so G1,G2 come cleanly from CLS, while A1,A2 come solely from cells
        h_z_tst[:, 1:, :] = 0.0
        h_z_tst[0, 1, 0] = 1.0
        h_z_tst[2, 1, 0] = 1.0
        h_z_tst[2, 1, 1] = 0.5
        f_hk = torch.zeros(4, n_c, d_hk)
        f_hk[0, 0, 0] = 1.0
        f_hk[2, 0, 0] = 1.0
        f_hk[2, 0, 1] = -1.0
        r_hk[0, 1, 2] = 0.5
        h_full = h_z_tst * gamma_tst
        g1_ag = torch.autograd.grad((h_full[:2] * r_hk[:2]).sum(), gamma_tst, retain_graph=True)[0]
        g2_ag = torch.autograd.grad((h_full[2:] * r_hk[2:]).sum(), gamma_tst, retain_graph=True)[0]
        a1_ag = torch.autograd.grad((h_full[:2, 1:] * f_hk[:2]).sum(), gamma_tst, retain_graph=True)[0]
        a2_ag = torch.autograd.grad((h_full[2:, 1:] * f_hk[2:]).sum(), gamma_tst, retain_graph=True)[0]
        self.assertTrue(torch.allclose(g1_ag, (h_z_tst[:2] * r_hk[:2]).sum(dim=(0, 1)), atol=1e-6))
        self.assertTrue(torch.allclose(g2_ag, (h_z_tst[2:] * r_hk[2:]).sum(dim=(0, 1)), atol=1e-6))
        self.assertTrue(torch.allclose(a1_ag, (h_z_tst[:2, 1:] * f_hk[:2]).sum(dim=(0, 1)), atol=1e-6))
        self.assertTrue(torch.allclose(a2_ag, (h_z_tst[2:, 1:] * f_hk[2:]).sum(dim=(0, 1)), atol=1e-6))

        metrics_pos: dict[str, float] = {}
        hk_pos = _make_interface_grad_hook(
            f_cells=f_hk, h_z_det=h_z_tst, fold_split=2, folds_disjoint=True,
            balance_mode="rmsnorm_cos", fixed_rho=0.25, metrics_out=metrics_pos,
        )
        out_pos = hk_pos(r_hk)
        c12_ag = float(((g1_ag / g1_ag.norm()) * (a2_ag / a2_ag.norm())).sum().item())
        c21_ag = float(((g2_ag / g2_ag.norm()) * (a1_ag / a1_ag.norm())).sum().item())
        self.assertEqual(metrics_pos["finite"], 1.0)
        self.assertAlmostEqual(metrics_pos["cross_cos"], 0.5 * (c12_ag + c21_ag), places=5)
        self.assertAlmostEqual(metrics_pos["cross_cos"], 0.5 * (2.0 / math.sqrt(40.0) + 4.0 / math.sqrt(32.0)), places=5)
        self.assertGreater(metrics_pos["rho"], 0.1)
        self.assertAlmostEqual(metrics_pos["ratio"], metrics_pos["rho"], places=5)
        self.assertTrue(torch.equal(out_pos[:, 0], r_hk[:, 0]))
        e_expected, _, _ = _unilateral_proj_upper_bound(r_hk[:, 1:, :], f_hk, r_hk, metrics_pos["rho"])
        inj_cells = out_pos[:, 1:, :] - r_hk[:, 1:, :]
        self.assertGreater(float(inj_cells.abs().max().item()), 0.1)
        self.assertTrue(torch.allclose(inj_cells, e_expected, atol=1e-6))

        # Negative cross-fold cosine -> rmsnorm_cos zeros rho while interface_fixed preserves 0.25
        metrics_neg_cos: dict[str, float] = {}
        metrics_neg_fix: dict[str, float] = {}
        out_neg_cos = _make_interface_grad_hook(
            f_cells=-f_hk, h_z_det=h_z_tst, fold_split=2, folds_disjoint=True,
            balance_mode="rmsnorm_cos", fixed_rho=0.25, metrics_out=metrics_neg_cos,
        )(r_hk)
        out_neg_fix = _make_interface_grad_hook(
            f_cells=-f_hk, h_z_det=h_z_tst, fold_split=2, folds_disjoint=True,
            balance_mode="interface_fixed", fixed_rho=0.25, metrics_out=metrics_neg_fix,
        )(r_hk)
        self.assertLess(metrics_neg_cos["cross_cos"], 0.0)
        self.assertEqual(metrics_neg_cos["rho"], 0.0)
        self.assertTrue(torch.equal(out_neg_cos, r_hk))
        self.assertEqual(metrics_neg_fix["rho"], 0.25)
        self.assertGreater(float((out_neg_fix - r_hk).abs().max().item()), 0.1)

        # Single-trajectory (folds_disjoint=False) sets cross_cos_valid=0 and rho=0 for rmsnorm_cos
        metrics_single: dict[str, float] = {}
        out_single = _make_interface_grad_hook(
            f_cells=f_hk, h_z_det=h_z_tst, fold_split=0, folds_disjoint=False,
            balance_mode="rmsnorm_cos", fixed_rho=0.25, metrics_out=metrics_single,
        )(r_hk)
        self.assertEqual(metrics_single["cross_cos_valid"], 0.0)
        self.assertEqual(metrics_single["rho"], 0.0)
        self.assertTrue(torch.equal(out_single, r_hk))

        # Non-finite CLS gradient leaves r_grad untouched without NaN contamination
        r_inf = r_hk.clone()
        r_inf[0, 0, 0] = float("inf")
        metrics_inf: dict[str, float] = {}
        out_inf = _make_interface_grad_hook(
            f_cells=f_hk, h_z_det=h_z_tst, fold_split=2, folds_disjoint=True,
            balance_mode="rmsnorm_cos", fixed_rho=0.25, metrics_out=metrics_inf,
        )(r_inf)
        self.assertEqual(metrics_inf["finite"], 0.0)
        self.assertTrue(torch.equal(out_inf, r_inf))

        # Cold-start exact zero-init parity: non-field_head params match field=off bit-for-bit, trunk grads == 0
        nn_zero_heads = [m.v_head, m.place_head, m.pass_head]
        for h_mod in nn_zero_heads:
            h_mod.weight.data.zero_()
            h_mod.bias.data.zero_()
        m.zero_grad(set_to_none=True)
        out_off = m(tok, msk, tau=1.0, return_interface=False)
        main_off = 0.35 * wdl_value_loss(out_off["v_logits"], v_tgt) + (-(pi_tgt * out_off["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1)).mean()
        main_off.backward()
        off_grads = {id(p): (None if p.grad is None else p.grad.detach().clone()) for p in m.parameters()}

        m.zero_grad(set_to_none=True)
        out0 = m(tok, msk, tau=1.0, return_interface=True)
        main0 = 0.35 * wdl_value_loss(out0["v_logits"], v_tgt) + (-(pi_tgt * out0["log_pi"].masked_fill(~msk, 0.0)).sum(dim=-1)).mean()
        h_c0 = out0["h"][:, 1:, :].detach().float()
        fw0 = m.field_head.weight.float()
        fb0 = m.field_head.bias.float()
        fl_priv = F.linear(h_c0, fw0, fb0)
        fld_priv = F.cross_entropy(fl_priv.reshape(-1, 3), fld_tgt.reshape(-1), reduction="mean")
        f_an0 = _compute_field_cells_grad(fl_priv, fld_tgt, fw0)
        m_zero: dict[str, float] = {}
        hk0 = out0["h"].register_hook(
            _make_interface_grad_hook(
                f_cells=f_an0, h_z_det=out0["h_z"].detach().float(), fold_split=2, folds_disjoint=True,
                balance_mode="interface_fixed", fixed_rho=0.25, metrics_out=m_zero,
            )
        )
        try:
            (main0 + fld_priv).backward()
        finally:
            hk0.remove()
        fh_ids = {id(p) for p in m.field_head.parameters()}
        main_head_ids = {id(p) for h_mod in nn_zero_heads for p in h_mod.parameters()}
        for p in m.parameters():
            if id(p) in fh_ids:
                self.assertIsNotNone(p.grad)
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0)
            else:
                g_off = off_grads[id(p)]
                if g_off is None:
                    self.assertIsNone(p.grad)
                else:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.equal(p.grad, g_off))
                if id(p) not in main_head_ids:
                    g_abs = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
                    self.assertEqual(g_abs, 0.0)

        # Config validation rejects unsupported rmsnorm_cos without RMSNorm or interface modes + root EWS
        with self.assertRaises(ValueError):
            train_gumbel_az(
                g9, PBBVWConfig(arch="transformer", d_model=16, depth=1, field_balance_mode="rmsnorm_cos", pass_token_mode="cls"),
                seed=1, rounds=1, evals_per_round=16, train_steps_per_round=1, device=torch.device("cpu"),
            )
        with self.assertRaises(ValueError):
            train_gumbel_az(
                g9, PBBVWConfig(arch="hybrid", d_model=16, depth=1, field_balance_mode="interface_fixed", use_ews_flow=True, ews_weight=0.05, pass_token_mode="cls"),
                seed=1, rounds=1, evals_per_round=16, train_steps_per_round=1, device=torch.device("cpu"),
            )

    @unittest.skipUnless(HAS_RUST, "requires compiled pgrm_core Rust extension")
    def test_formula_b_prop_intra_unbiased_and_search_invariant(self) -> None:
        import pgrm_core  # type: ignore
        from minimax_flow.rust_bridge import _serialize_roots

        # Analytical 4-eval Formula B check (linear N_i/N_root vs root and vs quadratic)
        o8 = GAMES["othello8"]
        s0 = o8.initial_state()
        o8_mask = o8.legal_mask(s0)
        o8_legal = np.flatnonzero(o8_mask)
        lp_o8 = np.full((1, o8.n_actions), -1e9, dtype=np.float32)
        lp_o8[0, o8_legal] = 0.0
        lp_o8[0, o8_legal[0]] = 0.2
        lp_o8[0, o8_legal[1]] = 0.1
        lp_o8[0, o8_legal] = lp_o8[0, o8_legal] - float(np.log(np.exp(lp_o8[0, o8_legal]).sum()))
        go9_c, g15_c, o8_c = _serialize_roots(o8, [s0])
        f_ctrl = pgrm_core.GumbelSearchForest(
            o8.name, go9_c, g15_c, o8_c,
            np.ascontiguousarray(lp_o8, dtype=np.float32).tobytes(),
            np.zeros((1,), dtype=np.float32).tobytes(),
            max_moves=o8.n_cells, komi=0.0,
            n_evals_per_root=4, max_considered_actions=2,
            c_visit=6.0, c_scale=1.0, add_gumbel=False,
            use_proof_bounds=False, seed=7, use_dag=False,
        )
        batch_no = 0
        while True:
            nxt = f_ctrl.next_pending_batch()
            if nxt is None:
                break
            batch_no += 1
            n_p, _, p_mb = nxt
            pm = np.frombuffer(p_mb, dtype=np.uint8).reshape(n_p, o8.n_actions).astype(bool)
            pl = np.full((n_p, o8.n_actions), -1e9, dtype=np.float32)
            for row in range(n_p):
                row_l = np.flatnonzero(pm[row])
                pl[row, row_l] = -math.log(len(row_l))
            pv = np.zeros((n_p,), dtype=np.float32) if batch_no == 1 else np.full((n_p,), -0.5, dtype=np.float32)
            f_ctrl.apply_evals(np.ascontiguousarray(pl).tobytes(), np.ascontiguousarray(pv).tobytes())

        _, _, cm_r, cp_r, cw_r = f_ctrl.extract_all_intra_tree_nodes(min_visits=1, scale_mode="root")
        _, _, cm_p, cp_p, cw_p = f_ctrl.extract_all_intra_tree_nodes(min_visits=1, scale_mode="prop")
        ws_ctrl = np.frombuffer(cw_p, dtype=np.float32)
        self.assertEqual(len(ws_ctrl), 1)
        self.assertAlmostEqual(float(ws_ctrl[0]), 1.0 / 3.0, places=5)
        m1 = np.frombuffer(cm_p, dtype=np.uint8).reshape(o8.n_actions).astype(bool)
        p1_r = np.frombuffer(cp_r, dtype=np.float32)[m1]
        p1_p = np.frombuffer(cp_p, dtype=np.float32)[m1]
        self.assertAlmostEqual(float(p1_r.min() / p1_r.max()), math.exp(-0.875), places=5)
        self.assertAlmostEqual(float(p1_p.min() / p1_p.max()), math.exp(-0.375), places=5)
        self.assertNotAlmostEqual(float(p1_p.min() / p1_p.max()), math.exp(-5.0 / 24.0), places=3)

        torch.manual_seed(2030)
        g9 = Go9Game(max_moves=40)
        rng = np.random.default_rng(77)
        s = g9.initial_state()
        for _ in range(8):
            acts = g9.legal_actions(s)
            s = g9.step(s, int(acts[rng.integers(0, len(acts))]))
        m = BoardTransformer(g9, d_model=32, n_heads=4, depth=2, arch="hybrid", value_bins=3, pass_token_mode="cls")
        torch.nn.init.normal_(m.v_head.weight, std=0.5)
        torch.nn.init.normal_(m.place_head.weight, std=0.2)
        m.eval()
        tok = torch.from_numpy(g9.encode_tokens(s)).unsqueeze(0)
        msk = torch.from_numpy(g9.legal_mask(s)).unsqueeze(0)
        with torch.no_grad():
            out_r = m(tok, msk, tau=1.0)
        lp_np = out_r["log_pi"].float().numpy()
        v_np = out_r["v"].float().numpy()
        lp_b = np.ascontiguousarray(lp_np, dtype=np.float32).tobytes()
        v_b = np.ascontiguousarray(v_np, dtype=np.float32).tobytes()
        go9_r, g15_r, o8_r = _serialize_roots(g9, [s])
        forest = pgrm_core.GumbelSearchForest(
            g9.name, go9_r, g15_r, o8_r, lp_b, v_b,
            max_moves=g9.max_moves, komi=g9.komi,
            n_evals_per_root=16, max_considered_actions=16,
            c_visit=50.0, c_scale=1.0, add_gumbel=True,
            use_proof_bounds=False, seed=1234, use_dag=False,
        )
        while True:
            nxt = forest.next_pending_batch()
            if nxt is None:
                break
            n_p, p_tb, p_mb = nxt
            pt = torch.from_numpy(np.frombuffer(p_tb, dtype=np.uint8).reshape(n_p, g9.n_cells).astype(np.int64))
            pm = torch.from_numpy(np.frombuffer(p_mb, dtype=np.uint8).reshape(n_p, g9.n_actions).astype(bool))
            with torch.no_grad():
                pout = m(pt, pm, tau=1.0)
            forest.apply_evals(
                np.ascontiguousarray(pout["log_pi"].float().numpy(), dtype=np.float32).tobytes(),
                np.ascontiguousarray(pout["v"].float().numpy(), dtype=np.float32).tobytes(),
            )

        with self.assertRaises(ValueError):
            forest.extract_all_intra_tree_nodes(min_visits=1, scale_mode="bad")

        # Root outputs remain identical regardless of internal node extraction mode
        it_r, im_r, ip_r, iw_r, iv_r, ie_r, _ = forest.extract_intra_tree_samples(min_visits=1, seed=99, scale_mode="root")
        it_p, im_p, ip_p, iw_p, iv_p, ie_p, _ = forest.extract_intra_tree_samples(min_visits=1, seed=99, scale_mode="prop")
        self.assertEqual(it_r, it_p)
        self.assertEqual(im_r, im_p)
        self.assertEqual(list(iv_r), list(iv_p))
        self.assertEqual(list(ie_r), list(ie_p))
        w_sum_r = float(np.frombuffer(iw_r, dtype=np.float32)[0])
        w_sum_p = float(np.frombuffer(iw_p, dtype=np.float32)[0])
        self.assertAlmostEqual(w_sum_r, w_sum_p, places=6)

        # Deterministic enumeration verifies non-empty internal nodes, sum=S/N_root, prop != root, MC unbiasedness
        tidx_r, _, _, all_pis_r, all_ws_r = forest.extract_all_intra_tree_nodes(min_visits=1, scale_mode="root")
        tidx_p, _, _, all_pis_p, all_ws_p = forest.extract_all_intra_tree_nodes(min_visits=1, scale_mode="prop")
        ws_p = np.frombuffer(all_ws_p, dtype=np.float32)
        self.assertEqual(list(tidx_r), list(tidx_p))
        self.assertGreater(len(ws_p), 0)
        self.assertAlmostEqual(float(ws_p.sum()), w_sum_p, places=5)
        pis_p_mat = np.frombuffer(all_pis_p, dtype=np.float32).reshape(len(ws_p), g9.n_actions)
        pis_r_mat = np.frombuffer(all_pis_r, dtype=np.float32).reshape(len(ws_p), g9.n_actions)
        self.assertFalse(np.allclose(pis_p_mat, pis_r_mat, atol=1e-5))
        target_weighted = (ws_p[:, None] * pis_p_mat).sum(axis=0)
        est = np.zeros((g9.n_actions,), dtype=np.float64)
        n_mc = 800
        for sd in range(1, n_mc + 1):
            _, _, sip, siw, _, _, _ = forest.extract_intra_tree_samples(min_visits=1, seed=sd, scale_mode="prop")
            est += float(np.frombuffer(siw, dtype=np.float32)[0]) * np.frombuffer(sip, dtype=np.float32)
        est /= float(n_mc)
        self.assertLess(float(np.abs(est - target_weighted).max()), 0.03)

        # Search outputs invariance vs identical forest without prop extraction
        acts_a, pi_a, vm_a, lw_a, ev_a, dh_a = forest.finish_with_stats()
        forest2 = pgrm_core.GumbelSearchForest(
            g9.name, go9_r, g15_r, o8_r, lp_b, v_b,
            max_moves=g9.max_moves, komi=g9.komi,
            n_evals_per_root=16, max_considered_actions=16,
            c_visit=50.0, c_scale=1.0, add_gumbel=True,
            use_proof_bounds=False, seed=1234, use_dag=False,
        )
        while True:
            nxt = forest2.next_pending_batch()
            if nxt is None:
                break
            n_p, p_tb, p_mb = nxt
            pt = torch.from_numpy(np.frombuffer(p_tb, dtype=np.uint8).reshape(n_p, g9.n_cells).astype(np.int64))
            pm = torch.from_numpy(np.frombuffer(p_mb, dtype=np.uint8).reshape(n_p, g9.n_actions).astype(bool))
            with torch.no_grad():
                pout = m(pt, pm, tau=1.0)
            forest2.apply_evals(
                np.ascontiguousarray(pout["log_pi"].float().numpy(), dtype=np.float32).tobytes(),
                np.ascontiguousarray(pout["v"].float().numpy(), dtype=np.float32).tobytes(),
            )
        acts_b, pi_b, vm_b, lw_b, ev_b, dh_b = forest2.finish_with_stats()
        self.assertEqual(list(acts_a), list(acts_b))
        self.assertEqual(pi_a, pi_b)
        self.assertEqual(vm_a, vm_b)
        self.assertEqual(lw_a, lw_b)
        self.assertEqual(ev_a, ev_b)

    @unittest.skipUnless(HAS_RUST, "requires compiled pgrm_core Rust extension")
    def test_strict_bitwise_resume_combo_rmsnorm_cos_and_formula_b(self) -> None:
        g9 = Go9Game(max_moves=14)
        # 1. Single trajectory must report folds_disjoint=False
        rb_single = RootReplayBuffer(32, g9.n_cells, g9.n_actions)
        rb_single.add_batch(
            np.full((16, g9.n_cells), 7, dtype=np.uint8),
            np.ones((16, g9.n_actions), dtype=bool),
            np.full((16, g9.n_actions), 1.0 / g9.n_actions, dtype=np.float32),
            np.zeros((16,), dtype=np.float32),
            np.zeros((16, g9.n_cells), dtype=np.uint8),
            traj_id=7,
        )
        smp_s = rb_single.sample(16, np.random.default_rng(11), two_fold_disjoint=True)
        self.assertFalse(bool(smp_s["folds_disjoint"]))

        # 2. Unequal trajectories (99 rows vs 1 row): marginal weight stays ~1% (not 50%) and valid folds stay disjoint
        rb_unbal = RootReplayBuffer(128, g9.n_cells, g9.n_actions)
        rb_unbal.add_batch(
            np.ones((99, g9.n_cells), dtype=np.uint8),
            np.ones((99, g9.n_actions), dtype=bool),
            np.full((99, g9.n_actions), 1.0 / g9.n_actions, dtype=np.float32),
            np.zeros((99,), dtype=np.float32),
            np.zeros((99, g9.n_cells), dtype=np.uint8),
            traj_id=1,
        )
        rb_unbal.add_batch(
            np.full((1, g9.n_cells), 2, dtype=np.uint8),
            np.ones((1, g9.n_actions), dtype=bool),
            np.full((1, g9.n_actions), 1.0 / g9.n_actions, dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1, g9.n_cells), dtype=np.uint8),
            traj_id=2,
        )
        rng_unbal = np.random.default_rng(19)
        short_rows = 0
        total_unbal_rows = 0
        for _ in range(200):
            smp_u = rb_unbal.sample(32, rng_unbal, two_fold_disjoint=True)
            tids_u = np.asarray(smp_u["traj_ids"])
            short_rows += int((tids_u == 2).sum())
            total_unbal_rows += len(tids_u)
            if bool(smp_u["folds_disjoint"]):
                sp_u = int(smp_u["fold_split"])
                self.assertTrue(0 < sp_u < len(tids_u))
                self.assertTrue(set(tids_u[:sp_u].tolist()).isdisjoint(set(tids_u[sp_u:].tolist())))
        self.assertLess(short_rows / max(1, total_unbal_rows), 0.05)

        # 3. Priority mixture (64 trajectories, 0.05 vs 5.0 weights, surprise_frac=0.25): no prefix skew
        rb_prio = RootReplayBuffer(256, g9.n_cells, g9.n_actions)
        for tid in range(1, 65):
            rb_prio.add_batch(
                np.zeros((2, g9.n_cells), dtype=np.uint8),
                np.ones((2, g9.n_actions), dtype=bool),
                np.full((2, g9.n_actions), 1.0 / g9.n_actions, dtype=np.float32),
                np.zeros((2,), dtype=np.float32),
                np.zeros((2, g9.n_cells), dtype=np.uint8),
                surprise_ws=np.array([0.05, 5.0], dtype=np.float32),
                draw_probs=np.array([0.0, 1.0], dtype=np.float32),
                traj_id=tid,
            )
        rng_prio = np.random.default_rng(17)
        hi_rows = 0
        tot_prio_rows = 0
        for _ in range(64):
            smp_p = rb_prio.sample(32, rng_prio, surprise_frac=0.25, two_fold_disjoint=True)
            dp_p = np.asarray(smp_p["draw_prob"])
            tids_p = np.asarray(smp_p["traj_ids"])
            hi_rows += int((dp_p > 0.5).sum())
            tot_prio_rows += len(dp_p)
            self.assertTrue(bool(smp_p["folds_disjoint"]))
            sp_p = int(smp_p["fold_split"])
            self.assertTrue(set(tids_p[:sp_p].tolist()).isdisjoint(set(tids_p[sp_p:].tolist())))
        hi_frac = hi_rows / max(1, tot_prio_rows)
        self.assertGreater(hi_frac, 0.57)
        self.assertLess(hi_frac, 0.68)

        # 4. Exact 0-ULP CPU bitwise resume verification (identical eval_every=1, checkpoint_every=1, rgsc_prob=0.1)
        def _assert_nested_equal(a, b, path: str = "root") -> None:
            if isinstance(a, torch.Tensor):
                self.assertIsInstance(b, torch.Tensor, msg=path)
                self.assertTrue(torch.equal(a, b), msg=f"tensor mismatch at {path}")
            elif isinstance(a, np.ndarray):
                self.assertIsInstance(b, np.ndarray, msg=path)
                self.assertTrue(np.array_equal(a, b), msg=f"ndarray mismatch at {path}")
            elif isinstance(a, dict):
                self.assertEqual(set(a.keys()), set(b.keys()), msg=path)
                for k in a:
                    _assert_nested_equal(a[k], b[k], f"{path}.{k}")
            elif isinstance(a, (list, tuple)):
                self.assertEqual(type(a), type(b), msg=path)
                self.assertEqual(len(a), len(b), msg=path)
                for idx, (xa, xb) in enumerate(zip(a, b)):
                    _assert_nested_equal(xa, xb, f"{path}[{idx}]")
            else:
                self.assertEqual(a, b, msg=path)

        cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, node_batch_size=8, td_batch_size=8, n_parallel_sp=4,
            p_full_search=0.50, rgsc_prob=0.1, field_weight=0.0, field_balance_mode="rmsnorm_cos", field_grad_target=0.25,
            two_fold_replay=True, tau_schedule_evals=3200,
            use_proof_bounds=False, value_bins=3, pass_token_mode="cls",
            train_fast_value_field=False, value_loss_weight=0.35, ownership_mode="stones",
            intra_tree_policy=True, intra_tree_min_visits=1, intra_scale_mode="prop",
        )
        with tempfile.TemporaryDirectory() as tmp_c, tempfile.TemporaryDirectory() as tmp_r:
            res_cont = train_gumbel_az(
                g9, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=Path(tmp_c), arm_name="combo_ab",
                eval_every=2, checkpoint_every=1, resume=False,
            )
            res_p1 = train_gumbel_az(
                g9, cfg, seed=17, rounds=1, evals_per_round=1600, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=Path(tmp_r), arm_name="combo_ab",
                eval_every=2, checkpoint_every=1, resume=False,
            )
            res_p2 = train_gumbel_az(
                g9, cfg, seed=17, rounds=2, evals_per_round=1600, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=Path(tmp_r), arm_name="combo_ab",
                eval_every=2, checkpoint_every=1, resume=True,
            )
            self.assertEqual(res_p1["history"], [])
            self.assertEqual([h["round"] for h in res_cont["history"]], [2])
            self.assertEqual([h["round"] for h in res_p2["history"]], [2])
            self.assertEqual(res_p2["completed_rounds"], 2)
            self.assertGreater(res_p2["cum_nn_evals"], res_p1["cum_nn_evals"])
            self.assertEqual(res_cont["cum_nn_evals"], res_p2["cum_nn_evals"])
            self.assertEqual(res_cont["train_rows"], res_p2["train_rows"])
            self.assertEqual(res_p2["history"][-1]["round"], 2)
            self.assertEqual(res_cont["history"][-1]["train_loss"], res_p2["history"][-1]["train_loss"])
            self.assertEqual(res_cont["iface_rho_mean"], res_p2["iface_rho_mean"])
            self.assertEqual(res_cont["iface_cross_cos_mean"], res_p2["iface_cross_cos_mean"])
            self.assertEqual(res_cont["iface_ratio_mean"], res_p2["iface_ratio_mean"])
            self.assertEqual(res_cont["field_priv_ce_mean"], res_p2["field_priv_ce_mean"])
            self.assertGreater(res_cont["iface_steps"], 0)
            self.assertGreater(res_cont["iface_cross_cos_steps"], 0)
            self.assertEqual(res_cont["iface_skipped_steps"], 0)
            self.assertGreaterEqual(res_cont["iface_rho_mean"], 0.0)
            self.assertLessEqual(res_cont["iface_rho_mean"], 1.0)
            self.assertGreater(res_cont["intra_valid_frac"], 0.0)
            self.assertGreater(res_cont["field_priv_ce_mean"], 0.0)
            self.assertIsNone(res_cont["grad_ratio_field_to_main"])
            self.assertIsNone(res_cont["grad_ratio_field_to_v"])

            ck_c = torch.load(Path(tmp_c) / "go9_combo_ab_resume.pt", map_location="cpu", weights_only=False)
            ck_r = torch.load(Path(tmp_r) / "go9_combo_ab_resume.pt", map_location="cpu", weights_only=False)
            for k in (
                "round", "model", "optimizer", "scaler", "buf", "sp_slots",
                "cum_evals", "train_rows", "n_trajs", "traj_counter",
                "total_dag_hits", "rgsc_restarts", "saved_milestones", "latest_loss",
                "intra_trees_seen", "intra_valid_trees", "intra_n1_trees", "intra_w_sum", "intra_elig_sum",
                "field_eff_weight", "field_balance_step", "grad_ratio_intra_to_root",
                "iface_steps", "iface_cross_cos_steps", "iface_skipped_steps",
                "iface_rho_sum", "iface_cross_cos_sum", "iface_cos_pf_sum", "iface_ratio_sum", "field_priv_ce_sum",
                "torch_rng_state", "np_global_rng_state", "gen_rng_state", "diag_rng_state", "rgsc_pool",
            ):
                _assert_nested_equal(ck_c[k], ck_r[k], path=k)
            hist_c = [{hk: hv for hk, hv in entry.items() if hk != "wall_seconds"} for entry in ck_c["history"]]
            hist_r = [{hk: hv for hk, hv in entry.items() if hk != "wall_seconds"} for entry in ck_r["history"]]
            _assert_nested_equal(hist_c, hist_r, path="history")


@unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
class BatchedPairedArenaTests(unittest.TestCase):
    @staticmethod
    def _tiny_model(g, seed: int) -> BoardTransformer:
        torch.manual_seed(seed)
        m = BoardTransformer(
            g,
            d_model=32,
            n_heads=4,
            depth=1,
            enable_work_head=False,
        )
        with torch.no_grad():
            for head_name in ("v_head", "place_head", "pass_head"):
                head = getattr(m, head_name, None)
                if head is not None:
                    torch.nn.init.normal_(head.weight, std=0.5)
                    if head_name == "pass_head":
                        head.bias.fill_(-2.0)
                    else:
                        torch.nn.init.normal_(head.bias, std=0.25)
        m.eval()
        return m

    def test_select_actions_batch_duplicates_forced_and_chunking(self) -> None:
        o8 = GAMES["othello8"]
        m = self._tiny_model(o8, seed=17)
        rng = np.random.default_rng(7)
        forced = None
        for _ in range(200):
            s = o8.initial_state()
            while True:
                acts = o8.legal_actions(s)
                if not acts:
                    break
                if len(acts) == 1:
                    forced = s
                    break
                s = o8.step(s, int(acts[int(rng.integers(0, len(acts)))]))
            if forced is not None:
                break
        self.assertIsNotNone(forced)
        openings = generate_diverse_openings(o8, 4, plies=4, seed=2029)
        states = [openings[0], openings[1], openings[0], forced, openings[2], openings[1], openings[3]]

        for budget in (1, 8):
            ag_batch = GumbelSearchAgent(o8, m, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
            ag_seq = GumbelSearchAgent(o8, m, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
            self.assertEqual(ag_batch.select_actions_batch([]), [])
            got_1 = ag_batch.select_actions_batch(states, max_batch=1)
            exp = [ag_seq.select_action(s) for s in states]
            self.assertEqual(got_1, exp)
            m.train(True)
            ag_chunk = GumbelSearchAgent(o8, m, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
            got_chunk = ag_chunk.select_actions_batch(states, max_batch=2)
            self.assertTrue(m.training)
            self.assertEqual(got_chunk, exp)
            m.eval()

    def test_batched_play_paired_match_matches_sequential_and_edge_cases(self) -> None:
        class _SeqProxy:
            def __init__(self, inner) -> None:
                self._inner = inner

            def select_action(self, state):
                return self._inner.select_action(state)

        for game, n_op in ((GAMES["othello8"], 6), (Go9Game(max_moves=12), 6)):
            m_a = self._tiny_model(game, seed=17)
            m_b = self._tiny_model(game, seed=29)
            openings = generate_diverse_openings(game, n_op, plies=4, seed=2029)
            for budget in (1, 16):
                ag_a_b1 = GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
                ag_b_b1 = GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
                self.assertNotEqual(
                    [ag_a_b1.select_action(s) for s in openings],
                    [ag_b_b1.select_action(s) for s in openings],
                )
                ag_a_s = GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
                ag_b_s = GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)
                res_b1 = play_paired_match(game, ag_a_b1, ag_b_b1, openings, batched=True, max_batch=1)
                res_def = play_paired_match(game, ag_a_s, ag_b_s, openings)
                res_proxy = play_paired_match(
                    game,
                    _SeqProxy(GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)),
                    _SeqProxy(GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True)),
                    openings,
                    batched=True,
                    max_batch=128,
                )
                self.assertEqual(res_b1, res_def)
                self.assertEqual(res_proxy, res_def)

                # Multi-root batched determinism and color-swap symmetry.
                r_fwd_1 = play_paired_match(
                    game,
                    GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    openings,
                    batched=True,
                    max_batch=2,
                )
                r_fwd_2 = play_paired_match(
                    game,
                    GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    openings,
                    batched=True,
                    max_batch=2,
                )
                self.assertEqual(r_fwd_1, r_fwd_2)
                r_ab = play_paired_match(
                    game,
                    GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    openings,
                    batched=True,
                    max_batch=128,
                )
                r_ba = play_paired_match(
                    game,
                    GumbelSearchAgent(game, m_b, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    GumbelSearchAgent(game, m_a, torch.device("cpu"), budget_evals=budget, use_proof_bounds=True),
                    openings,
                    batched=True,
                    max_batch=128,
                )
                self.assertEqual(r_ab["wins_a"], r_ba["losses_a"])
                self.assertEqual(r_ab["losses_a"], r_ba["wins_a"])
                self.assertEqual(r_ab["draws"], r_ba["draws"])
                for sa, sb in zip(r_ab["opening_scores_a"], r_ba["opening_scores_a"]):
                    self.assertAlmostEqual(sa + sb, 1.0, places=12)

        g9 = Go9Game(max_moves=12)
        m_a = self._tiny_model(g9, seed=17)
        m_b = self._tiny_model(g9, seed=29)
        ag_a = GumbelSearchAgent(g9, m_a, torch.device("cpu"), budget_evals=16)
        ag_b = GumbelSearchAgent(g9, m_b, torch.device("cpu"), budget_evals=16)
        res_empty = play_paired_match(g9, ag_a, ag_b, [], batched=True)
        self.assertEqual(res_empty["games"], 0)
        self.assertEqual(res_empty["opening_scores_a"], [])

        term_win = (1, 0, 1, 2, 10, frozenset())
        term_lose = (0, 1, 1, 2, 10, frozenset())
        res_term_b = play_paired_match(g9, ag_a, ag_b, [term_win, term_lose], batched=True)
        res_term_s = play_paired_match(g9, ag_a, ag_b, [term_win, term_lose], batched=False)
        self.assertEqual(res_term_b, res_term_s)


class LongHorizonLrSwaTests(unittest.TestCase):
    def test_compute_lr_multiplier_schedules_and_validation(self) -> None:
        self.assertEqual(_compute_lr_multiplier(0, 10, schedule="constant", min_ratio=0.1, warmup_rounds=3), 1.0)
        self.assertEqual(_compute_lr_multiplier(9, 10, schedule="constant", min_ratio=0.1, warmup_rounds=3), 1.0)
        self.assertEqual(_compute_lr_multiplier(0, 1, schedule="cosine", min_ratio=0.1, warmup_rounds=2), 1.0)

        # Cosine with zero warmup: exact formula verification at every interior point (rejects linear decay)
        vals_no_wu = [_compute_lr_multiplier(r, 6, schedule="cosine", min_ratio=0.1, warmup_rounds=0) for r in range(6)]
        for r, got in enumerate(vals_no_wu):
            expected = 0.1 + 0.5 * (1.0 - 0.1) * (1.0 + math.cos(math.pi * r / 5.0))
            self.assertAlmostEqual(got, expected, places=12)

        # Cosine with warmup > 0
        vals_wu = [_compute_lr_multiplier(r, 6, schedule="cosine", min_ratio=0.2, warmup_rounds=2) for r in range(6)]
        self.assertAlmostEqual(vals_wu[0], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(vals_wu[1], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(vals_wu[2], 1.0, places=12)
        self.assertAlmostEqual(vals_wu[3], 0.2 + 0.4 * (1.0 + math.cos(math.pi / 3.0)), places=12)
        self.assertAlmostEqual(vals_wu[4], 0.2 + 0.4 * (1.0 + math.cos(2.0 * math.pi / 3.0)), places=12)
        self.assertAlmostEqual(vals_wu[5], 0.2, places=12)

        # warmup >= total_rounds saturates to linear warmup up to last round
        vals_full_wu = [_compute_lr_multiplier(r, 4, schedule="cosine", min_ratio=0.1, warmup_rounds=10) for r in range(4)]
        self.assertAlmostEqual(vals_full_wu[0], 0.25, places=12)
        self.assertAlmostEqual(vals_full_wu[1], 0.50, places=12)
        self.assertAlmostEqual(vals_full_wu[2], 0.75, places=12)
        self.assertAlmostEqual(vals_full_wu[3], 1.0, places=12)

        with self.assertRaises(ValueError):
            _compute_lr_multiplier(0, 6, schedule="linear")
        with self.assertRaises(ValueError):
            _compute_lr_multiplier(0, 6, schedule="cosine", min_ratio=-0.01)
        with self.assertRaises(ValueError):
            _compute_lr_multiplier(0, 6, schedule="cosine", min_ratio=1.1)
        with self.assertRaises(ValueError):
            _compute_lr_multiplier(0, 6, schedule="cosine", warmup_rounds=-1)

    def test_interleaved_artifact_replacement(self) -> None:
        import json
        import os
        from unittest import mock
        from minimax_flow import pb_bvw, run_idea29

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for save, name in ((pb_bvw._save_state_dict, "raw.pt"),
                               (pb_bvw._save_resume_ckpt, "resume.pt"),
                               (run_idea29._save_json, "meta.json")):
                path = root / name
                replace = os.replace
                writes = []

                def overlapping_replace(staged, dest):
                    writes.append(Path(staged))
                    if len(writes) == 1:
                        save(path, {"writer": 2})
                    replace(staged, dest)

                with mock.patch.object(os, "replace", side_effect=overlapping_replace):
                    save(path, {"writer": 1})
                self.assertEqual(len(set(writes)), 2)
                self.assertTrue(all(x.parent == root and not x.exists() for x in writes))
                result = json.loads(path.read_text()) if name.endswith(".json") else torch.load(path, weights_only=True)
                self.assertEqual(result, {"writer": 1})

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_training_publication_and_rejected_resume(self) -> None:
        import json
        import sys
        from unittest import mock
        from filelock import Timeout
        from minimax_flow import run_idea29

        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp)
            argv = ["run_idea29", "--game", "othello8", "--arms", "n0", "--save-dir", tmp,
                    "--device", "cpu", "--rounds", "1", "--evals-per-round", "128",
                    "--train-steps", "0", "--root-buf-cap", "32", "--checkpoint-every", "1",
                    "--d-model", "32", "--depth", "2", "--train-only"]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(run_idea29.main(), 0)
            meta = next(sd.glob("*_meta.json"))
            weights = sd / meta.name.replace("_meta.json", ".pt")
            original = (meta.read_bytes(), weights.read_bytes())
            for flags, error in [
                (["--resume", "--lr", "0.004"], "base_lrs"),
                (["--resume", "--train-steps", "1"], "train_steps"),
                (["--resume", "--evals-per-round", "64"], "evals_per_round"),
                (["--skip-existing", "--evals-per-round", "64"], "evals_per_round"),
            ]:
                with mock.patch.object(sys, "argv", argv + flags), self.assertRaisesRegex(ValueError, error):
                    run_idea29.main()
                self.assertEqual((meta.read_bytes(), weights.read_bytes()), original)

            save_json = run_idea29._save_json
            def publish(path, obj):
                with mock.patch.object(sys, "argv", argv + ["--lr", "0.004"]), self.assertRaises(Timeout):
                    run_idea29.main()
                save_json(path, obj)

            with mock.patch.object(run_idea29, "_save_json", side_effect=publish), mock.patch.object(sys, "argv", argv):
                self.assertEqual(run_idea29.main(), 0)
            self.assertEqual(json.loads(meta.read_text())["lr"], 0.001)

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_swa_milestone_membership_and_new_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "new"
            cfg = PBBVWConfig(arch="hybrid", d_model=32, depth=2, value_bins=3,
                              n_parallel_sp=2, node_batch_size=8, td_batch_size=8,
                              root_buf_cap=64, swa_scale=2, swa_start_round=2)
            args = dict(seed=17, rounds=3, evals_per_round=1200, train_steps_per_round=1,
                        device=torch.device("cpu"), save_dir=sd, arm_name="milestones",
                        milestone_evals=(1200, 2400), checkpoint_every=1, eval_every=1)
            train_gumbel_az(GAMES["othello8"], cfg, **args)
            raw = sd / "othello8_milestones_e1200.pt"
            stale = sd / "othello8_milestones_e1200_swa.pt"
            good = sd / "othello8_milestones_e2400_swa.pt"
            self.assertTrue(raw.exists())
            self.assertTrue(good.exists())
            good_weights = good.read_bytes()
            self.assertFalse(stale.exists())
            stale.write_bytes(b"obsolete")
            resumed = train_gumbel_az(GAMES["othello8"], cfg, resume=True, **args)
            from minimax_flow.idea30_kit import select_eval_checkpoint
            self.assertEqual(stale.read_bytes(), b"obsolete")
            self.assertEqual(select_eval_checkpoint(sd, "othello8", "milestones", resumed, "auto", milestone=1200), (raw, "raw"))
            with self.assertRaisesRegex(FileNotFoundError, "swa requested but unavailable"):
                select_eval_checkpoint(sd, "othello8", "milestones", resumed, "swa", milestone=1200)
            self.assertEqual(select_eval_checkpoint(sd, "othello8", "milestones", resumed, "swa", milestone=2400), (good, "swa"))
            self.assertEqual(good.read_bytes(), good_weights)

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_pbbvw_tagged_artifacts_and_failed_publication(self) -> None:
        import sys
        from unittest import mock
        from minimax_flow import run_pbbvw

        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp)
            argv = ["run_pbbvw", "--mode", "train", "--game", "othello8", "--save-dir", tmp,
                    "--device", "cpu", "--rounds", "1", "--evals-per-round", "64",
                    "--train-steps", "0", "--d-model", "32", "--depth", "2", "--milestones", "64"]
            for flags in ([], ["--arm-tag", "_extra", "--seed", "23"]):
                with mock.patch.object(sys, "argv", argv + ["--arm", "pb_bvw"] + flags):
                    run_pbbvw.main()
                if not flags:
                    first = (sd / "othello8_pb_bvw.pt").read_bytes()
            self.assertEqual(first, (sd / "othello8_pb_bvw.pt").read_bytes())
            for tag in ("", "_extra"):
                for suffix in (".pt", "_meta.json", "_e64.pt"):
                    self.assertTrue((sd / f"othello8_pb_bvw{tag}{suffix}").exists())

            gumbel = argv + ["--arm", "gumbel_az"]
            with mock.patch.object(sys, "argv", gumbel + ["--arm-tag", "_e1200"]):
                run_pbbvw.main()
            sibling = sd / "othello8_gumbel_az_e1200.pt"
            weights = sibling.read_bytes()
            with mock.patch.object(sys, "argv", gumbel), self.assertRaisesRegex(ValueError, "name conflict"):
                run_pbbvw.main()
            self.assertEqual(sibling.read_bytes(), weights)
            with (mock.patch.object(sys, "argv", gumbel + ["--arm-tag", "_e1200", "--seed", "23"]),
                  mock.patch.object(run_pbbvw, "_save_json", side_effect=RuntimeError("interrupted")),
                  self.assertRaisesRegex(RuntimeError, "interrupted")):
                run_pbbvw.main()
            unpublished = sibling.read_bytes()
            self.assertFalse((sd / "othello8_gumbel_az_e1200_meta.json").exists())
            with mock.patch.object(sys, "argv", gumbel), self.assertRaisesRegex(ValueError, "name conflict"):
                run_pbbvw.main()
            self.assertEqual(sibling.read_bytes(), unpublished)

            args = gumbel + ["--arm-tag", "_publish"]
            with mock.patch.object(sys, "argv", args):
                run_pbbvw.main()
            with (mock.patch.object(sys, "argv", args + ["--seed", "23"]),
                  mock.patch.object(run_pbbvw, "_save_json", side_effect=RuntimeError("interrupted")),
                  self.assertRaisesRegex(RuntimeError, "interrupted")):
                run_pbbvw.main()
            self.assertTrue((sd / "othello8_gumbel_az_publish.pt").exists())
            self.assertFalse((sd / "othello8_gumbel_az_publish_meta.json").exists())

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_train_gumbel_az_cosine_lr_and_fp32_swa_resume_equivalence(self) -> None:
        from unittest import mock
        import minimax_flow.pb_bvw as pb_mod

        class _SimulatedPreempt(RuntimeError):
            pass

        o8 = GAMES["othello8"]
        cfg = PBBVWConfig(
            arch="hybrid",
            d_model=32,
            depth=2,
            lr=1.0e-3,
            node_batch_size=8,
            td_batch_size=8,
            n_parallel_sp=2,
            p_full_search=0.50,
            field_weight=0.0,
            field_balance_mode="rmsnorm_cos",
            field_grad_target=0.25,
            two_fold_replay=True,
            tau_schedule_evals=7200,
            use_proof_bounds=False,
            value_bins=3,
            pass_token_mode="legacy",
            train_fast_value_field=False,
            value_loss_weight=0.35,
            ownership_mode="stones",
            intra_tree_policy=True,
            intra_tree_min_visits=1,
            intra_scale_mode="prop",
            lr_schedule="cosine",
            lr_min_ratio=0.1,
            lr_warmup_rounds=0,
            swa_scale=3,
            swa_every=1,
            swa_start_round=2,
        )
        with tempfile.TemporaryDirectory() as tmp_c, tempfile.TemporaryDirectory() as tmp_r:
            p_c = Path(tmp_c)
            p_r = Path(tmp_r)
            orig_save_resume = pb_mod._save_resume_ckpt
            round_snapshots: dict[int, dict[str, torch.Tensor]] = {}

            def _capture_round_snapshot(path: Path, payload: dict) -> None:
                round_snapshots[int(payload["round"])] = {
                    k: v.detach().float().clone() for k, v in payload["model"].items()
                }
                orig_save_resume(path, payload)

            with mock.patch.object(pb_mod, "_save_resume_ckpt", side_effect=_capture_round_snapshot):
                res_cont = train_gumbel_az(
                    o8, cfg, seed=17, rounds=6, evals_per_round=1200, train_steps_per_round=2,
                    device=torch.device("cpu"), save_dir=p_c, arm_name="cos_swa",
                    milestone_evals=(2400, 6000), eval_every=1, checkpoint_every=1, resume=False,
                )

            def _save_then_preempt(path: Path, payload: dict) -> None:
                orig_save_resume(path, payload)
                raise _SimulatedPreempt("simulated preemption after checkpoint 3")

            with mock.patch.object(pb_mod, "_save_resume_ckpt", side_effect=_save_then_preempt):
                with self.assertRaises(_SimulatedPreempt):
                    train_gumbel_az(
                        o8, cfg, seed=17, rounds=6, evals_per_round=1200, train_steps_per_round=2,
                        device=torch.device("cpu"), save_dir=p_r, arm_name="cos_swa",
                        milestone_evals=(2400, 6000), eval_every=1, checkpoint_every=3, resume=False,
                    )

            ck_mid = torch.load(p_r / "othello8_cos_swa_resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck_mid["round"], 3)
            self.assertEqual(ck_mid["swa_count"], 2)

            res_p2 = train_gumbel_az(
                o8, cfg, seed=17, rounds=6, evals_per_round=1200, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=p_r, arm_name="cos_swa",
                milestone_evals=(2400, 6000), eval_every=1, checkpoint_every=3, resume=True,
            )
            self.assertEqual(res_cont["swa_count"], 5)
            self.assertGreater(res_cont["train_rows"], 0)
            self.assertEqual(res_p2["swa_count"], res_cont["swa_count"])
            self.assertEqual(res_p2["cum_nn_evals"], res_cont["cum_nn_evals"])
            self.assertEqual(res_p2["train_rows"], res_cont["train_rows"])
            self.assertAlmostEqual(res_cont["final_lr"], cfg.lr * cfg.lr_min_ratio, places=12)
            self.assertAlmostEqual(res_p2["final_lr"], res_cont["final_lr"], places=12)

            lrs = [float(h["lr"]) for h in res_cont["history"]]
            self.assertEqual(len(lrs), 6)
            for r, lr_val in enumerate(lrs):
                exp_lr = cfg.lr * (0.1 + 0.5 * (1.0 - 0.1) * (1.0 + math.cos(math.pi * r / 5.0)))
                self.assertAlmostEqual(lr_val, exp_lr, places=12)

            raw_c = torch.load(p_c / "othello8_cos_swa.pt", map_location="cpu", weights_only=True)
            raw_r = torch.load(p_r / "othello8_cos_swa.pt", map_location="cpu", weights_only=True)
            swa_c = torch.load(p_c / "othello8_cos_swa_swa.pt", map_location="cpu", weights_only=True)
            swa_r = torch.load(p_r / "othello8_cos_swa_swa.pt", map_location="cpu", weights_only=True)
            ms2_swa_c = torch.load(p_c / "othello8_cos_swa_e2400_swa.pt", map_location="cpu", weights_only=True)
            ms2_swa_r = torch.load(p_r / "othello8_cos_swa_e2400_swa.pt", map_location="cpu", weights_only=True)
            ms6_swa_c = torch.load(p_c / "othello8_cos_swa_e6000_swa.pt", map_location="cpu", weights_only=True)
            ms6_swa_r = torch.load(p_r / "othello8_cos_swa_e6000_swa.pt", map_location="cpu", weights_only=True)

            def _assert_sd_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], tag: str) -> None:
                self.assertEqual(set(a.keys()), set(b.keys()), msg=tag)
                for k in a:
                    self.assertTrue(torch.equal(a[k], b[k]), msg=f"{tag}.{k} tensor mismatch")

            _assert_sd_equal(raw_c, raw_r, "raw_final")
            _assert_sd_equal(swa_c, swa_r, "swa_final")
            _assert_sd_equal(ms2_swa_c, ms2_swa_r, "swa_ms2400")
            _assert_sd_equal(ms6_swa_c, ms6_swa_r, "swa_ms6000")
            self.assertTrue(any(not torch.equal(raw_c[k], swa_c[k]) for k in raw_c))

            # Independent exact mathematical verification of windowed-EMA SWA (swa_scale=3 across 5 samples: rounds 2..6)
            self.assertEqual(sorted(round_snapshots.keys()), [1, 2, 3, 4, 5, 6])
            ref_swa = {k: v.clone() for k, v in round_snapshots[2].items()}
            for step_idx, r_num in enumerate((3, 4, 5, 6), start=2):
                alpha = 1.0 / float(min(step_idx, 3))
                for k in ref_swa:
                    ref_swa[k] = ref_swa[k] * (1.0 - alpha) + round_snapshots[r_num][k] * alpha
            unif_swa = {
                k: sum(round_snapshots[rn][k] for rn in (2, 3, 4, 5, 6)) / 5.0
                for k in ref_swa
            }
            for k in swa_c:
                self.assertTrue(torch.allclose(swa_c[k].float(), ref_swa[k], atol=1e-6, rtol=1e-6), msg=f"swa ref mismatch on {k}")
            self.assertTrue(any(not torch.allclose(swa_c[k].float(), unif_swa[k], atol=1e-5, rtol=1e-5) for k in swa_c))
            self.assertTrue(any(not torch.allclose(swa_c[k].float(), round_snapshots[2][k], atol=1e-5, rtol=1e-5) for k in swa_c))

            fresh = BoardTransformer(
                o8, d_model=32, n_heads=4, depth=2,
                enable_work_head=False, detach_work_head=True, arch="hybrid", value_bins=3, pass_token_mode="legacy",
            )
            fresh.load_state_dict(swa_c)
            fresh.eval()
            s0 = o8.initial_state()
            tok = torch.from_numpy(o8.encode_tokens(s0)).unsqueeze(0)
            msk = torch.from_numpy(o8.legal_mask(s0)).unsqueeze(0)
            with torch.no_grad():
                out = fresh(tok, msk, tau=1.0)
            self.assertTrue(bool(torch.isfinite(out["v"]).all().item()))
            self.assertTrue(bool(torch.isfinite(out["pi"]).all().item()))

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_constant_lr_and_disabled_swa_backward_compat_and_stale_cleanup(self) -> None:
        o8 = GAMES["othello8"]
        cfg = PBBVWConfig(
            arch="hybrid",
            d_model=32,
            depth=2,
            lr=1.0e-3,
            node_batch_size=8,
            td_batch_size=8,
            n_parallel_sp=2,
            p_full_search=0.50,
            field_weight=0.0,
            field_balance_mode="fixed",
            use_proof_bounds=False,
            value_bins=3,
            pass_token_mode="legacy",
            train_fast_value_field=False,
            value_loss_weight=0.35,
            lr_schedule="constant",
            swa_scale=0,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            sd = Path(tmpdir)
            stale_final = sd / "othello8_compat_swa.pt"
            stale_ms = sd / "othello8_compat_e2400_swa.pt"
            stale_resume = sd / "othello8_compat_resume.pt"
            stale_other = sd / "othello8_other_swa.pt"
            sibling_swa = sd / "othello8_compat_extra_swa.pt"
            sibling_ms_swa = sd / "othello8_compat_extra_e2400_swa.pt"
            stale_final.write_bytes(b"stale")
            stale_ms.write_bytes(b"stale_ms")
            torch.save({"round": 1, "train_rows": 0}, stale_resume)
            stale_other.write_bytes(b"keep_other")
            sibling_swa.write_bytes(b"keep_sibling_swa")
            sibling_ms_swa.write_bytes(b"keep_sibling_ms_swa")

            res = train_gumbel_az(
                o8, cfg, seed=17, rounds=2, evals_per_round=1200, train_steps_per_round=2,
                device=torch.device("cpu"), save_dir=sd, arm_name="compat",
                milestone_evals=(2400,), eval_every=1, checkpoint_every=0, resume=False,
            )
            self.assertGreater(res["train_rows"], 0)
            self.assertAlmostEqual(res["final_lr"], cfg.lr, places=12)
            self.assertEqual(res["swa_count"], 0)
            self.assertTrue((sd / "othello8_compat.pt").exists())
            self.assertTrue((sd / "othello8_compat_e2400.pt").exists())
            self.assertFalse(stale_final.exists())
            self.assertFalse(stale_ms.exists())
            self.assertFalse(stale_resume.exists())
            self.assertTrue(stale_other.exists())
            self.assertTrue(sibling_swa.exists())
            self.assertTrue(sibling_ms_swa.exists())

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_resume_validation_buf_cap_and_zero_scale_scaler_guards(self) -> None:
        import copy
        from unittest import mock
        import minimax_flow.pb_bvw as pb_mod
        from minimax_flow.pb_bvw import RootReplayBuffer

        o8 = GAMES["othello8"]
        bad_buf_cfg = PBBVWConfig(arch="hybrid", d_model=32, depth=2, value_bins=3, root_buf_cap=8)
        with self.assertRaises(ValueError):
            train_gumbel_az(
                o8, bad_buf_cfg, seed=17, rounds=1, evals_per_round=128, train_steps_per_round=1,
                device=torch.device("cpu"),
            )

        # Direct same-capacity RootReplayBuffer bounds guard (size=-1 and size=maxlen+1)
        rb = RootReplayBuffer(maxlen=16, n_cells=o8.n_cells, n_actions=o8.n_actions)
        for bad_sz in (-1, 17):
            with self.assertRaises(ValueError):
                rb.load_state_dict({"maxlen": 16, "size": bad_sz, "cursor": 0})

        base_cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, lr=1.0e-3, node_batch_size=8, td_batch_size=8,
            n_parallel_sp=2, p_full_search=0.5, field_weight=0.0, field_balance_mode="fixed",
            use_proof_bounds=False, value_bins=3, train_fast_value_field=False, value_loss_weight=0.35,
            root_buf_cap=32, lr_schedule="cosine", lr_min_ratio=0.1, swa_scale=2, swa_start_round=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            sd = Path(tmpdir)
            train_gumbel_az(
                o8, base_cfg, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                device=torch.device("cpu"), save_dir=sd, arm_name="guard", eval_every=2, checkpoint_every=1, resume=False,
            )
            bad_lr = copy.deepcopy(base_cfg)
            bad_lr.lr = 4.0e-3
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, bad_lr, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard", eval_every=2, checkpoint_every=1, resume=True,
                )
            bad_cap = copy.deepcopy(base_cfg)
            bad_cap.root_buf_cap = 64
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, bad_cap, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard", eval_every=2, checkpoint_every=1, resume=True,
                )
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, base_cfg, seed=17, rounds=4, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard", eval_every=2, checkpoint_every=1, resume=True,
                )
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, base_cfg, seed=17, rounds=1, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard", eval_every=1, checkpoint_every=1, resume=True,
                )

            # Constant LR: ck_round > rounds guard tested independently of cosine planned_rounds, plus legacy checkpoint LR guard
            const_cfg = PBBVWConfig(
                arch="hybrid", d_model=32, depth=2, lr=1.0e-3, node_batch_size=8, td_batch_size=8,
                n_parallel_sp=2, p_full_search=0.5, field_weight=0.0, field_balance_mode="fixed",
                use_proof_bounds=False, value_bins=3, train_fast_value_field=False, value_loss_weight=0.35,
                root_buf_cap=32, lr_schedule="constant", swa_scale=0,
            )
            train_gumbel_az(
                o8, const_cfg, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=2, checkpoint_every=2, resume=False,
            )
            with self.assertRaisesRegex(ValueError, r"round=2 > requested rounds=1"):
                train_gumbel_az(
                    o8, const_cfg, seed=17, rounds=1, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=1, checkpoint_every=2, resume=True,
                )

            const_resume_fp = sd / "othello8_guard_const_resume.pt"
            legacy_ck = torch.load(const_resume_fp, map_location="cpu", weights_only=False)
            for k in (
                "base_lrs", "lr_schedule", "planned_rounds", "lr_min_ratio", "lr_warmup_rounds",
                "swa_scale", "swa_every", "swa_start_round",
            ):
                legacy_ck.pop(k, None)
            torch.save(legacy_ck, const_resume_fp)

            bad_legacy_lr = copy.deepcopy(const_cfg)
            bad_legacy_lr.lr = 4.0e-3
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, bad_legacy_lr, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=2, checkpoint_every=2, resume=True,
                )
            bad_legacy_cos = copy.deepcopy(const_cfg)
            bad_legacy_cos.lr_schedule = "cosine"
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, bad_legacy_cos, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=2, checkpoint_every=2, resume=True,
                )
            bad_legacy_swa = copy.deepcopy(const_cfg)
            bad_legacy_swa.swa_scale = 2
            with self.assertRaises(ValueError):
                train_gumbel_az(
                    o8, bad_legacy_swa, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                    device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=2, checkpoint_every=2, resume=True,
                )
            res_leg_ok = train_gumbel_az(
                o8, const_cfg, seed=17, rounds=2, evals_per_round=64, train_steps_per_round=0,
                device=torch.device("cpu"), save_dir=sd, arm_name="guard_const", eval_every=2, checkpoint_every=2, resume=True,
            )
            self.assertAlmostEqual(res_leg_ok["final_lr"], 1.0e-3, places=12)

            # Milestone membership comes from the checkpoint, even with leftover files.
            ms_cfg = copy.deepcopy(base_cfg)
            ms_cfg.swa_start_round = 3
            train_gumbel_az(
                o8, ms_cfg, seed=17, rounds=2, evals_per_round=1200, train_steps_per_round=1,
                device=torch.device("cpu"), save_dir=sd, arm_name="guard_ms",
                milestone_evals=(2400, 3600), eval_every=2, checkpoint_every=2, resume=False,
            )
            stale_ms_raw = sd / "othello8_guard_ms_e3600.pt"
            stale_ms_swa = sd / "othello8_guard_ms_e3600_swa.pt"
            stale_ms_final_swa = sd / "othello8_guard_ms_swa.pt"
            sibling_ms_swa = sd / "othello8_guard_ms_extra_e3600_swa.pt"
            stale_ms_raw.write_bytes(b"post_ckpt_raw")
            stale_ms_swa.write_bytes(b"post_ckpt_swa")
            stale_ms_final_swa.write_bytes(b"invalid_final_swa")
            sibling_ms_swa.write_bytes(b"sibling_keep")
            res_ms = train_gumbel_az(
                o8, ms_cfg, seed=17, rounds=2, evals_per_round=1200, train_steps_per_round=1,
                device=torch.device("cpu"), save_dir=sd, arm_name="guard_ms",
                milestone_evals=(2400, 3600), eval_every=2, checkpoint_every=2, resume=True,
            )
            self.assertEqual(res_ms["swa_count"], 0)
            self.assertTrue((sd / "othello8_guard_ms_e2400.pt").exists())
            self.assertEqual(stale_ms_raw.read_bytes(), b"post_ckpt_raw")
            self.assertEqual(stale_ms_swa.read_bytes(), b"post_ckpt_swa")
            from minimax_flow.idea30_kit import select_eval_checkpoint
            for weights in ("raw", "swa"):
                with self.assertRaisesRegex(FileNotFoundError, "3600 is not recorded"):
                    select_eval_checkpoint(sd, "othello8", "guard_ms", res_ms, weights, milestone=3600)
            self.assertFalse(stale_ms_final_swa.exists())
            self.assertTrue(sibling_ms_swa.exists())

        # Real train_gumbel_az with CPU GradScaler under repeated overflow (1.0 -> 0.0 -> 0.0) must skip SWA
        scaler_cpu = torch.amp.GradScaler("cpu", init_scale=1.0, backoff_factor=0.0, enabled=True)
        opt_steps = 0
        orig_adamw = torch.optim.AdamW

        def _counting_adamw(*args, **kwargs):
            opt = orig_adamw(*args, **kwargs)
            orig_opt_step = opt.step

            def _wrapped_step(*sargs, **skwargs):
                nonlocal opt_steps
                opt_steps += 1
                return orig_opt_step(*sargs, **skwargs)

            opt.step = _wrapped_step
            return opt

        orig_unscale_hook = scaler_cpu.unscale_

        def _inject_inf_and_unscale(optimizer):
            for pg in optimizer.param_groups:
                for p in pg["params"]:
                    if p.grad is not None:
                        p.grad.fill_(float("inf"))
                        break
                break
            return orig_unscale_hook(optimizer)

        scaler_cpu.unscale_ = _inject_inf_and_unscale
        scaler_cfg = PBBVWConfig(
            arch="hybrid", d_model=32, depth=2, lr=1.0e-3, node_batch_size=8, td_batch_size=8,
            n_parallel_sp=2, p_full_search=0.5, field_weight=0.0, field_balance_mode="fixed",
            use_proof_bounds=False, value_bins=3, train_fast_value_field=False, value_loss_weight=0.35,
            swa_scale=2, swa_every=1, swa_start_round=1,
        )
        with tempfile.TemporaryDirectory() as tmpdir_sc:
            sd_sc = Path(tmpdir_sc)
            with (
                mock.patch.object(pb_mod, "select_amp_dtype", return_value=(None, True)),
                mock.patch.object(torch.amp, "GradScaler", return_value=scaler_cpu),
                mock.patch.object(torch.optim, "AdamW", side_effect=_counting_adamw),
            ):
                res_sc = train_gumbel_az(
                    o8, scaler_cfg, seed=17, rounds=2, evals_per_round=1200, train_steps_per_round=2,
                    device=torch.device("cpu"), save_dir=sd_sc, arm_name="zero_scale",
                    eval_every=1, checkpoint_every=2, resume=False,
                )
            self.assertGreater(res_sc["train_rows"], 0)
            self.assertEqual(opt_steps, 0)
            self.assertEqual(res_sc["swa_count"], 0)
            self.assertEqual(scaler_cpu.get_scale(), 0.0)
            self.assertFalse((sd_sc / "othello8_zero_scale_swa.pt").exists())

    @unittest.skipUnless(HAS_RUST, "Requires compiled pgrm_core Rust extension")
    def test_cli_skip_existing_and_unsupported_arm_guards(self) -> None:
        import json
        import sys
        from unittest import mock
        from minimax_flow import run_idea29, run_pbbvw

        o8 = GAMES["othello8"]
        with tempfile.TemporaryDirectory() as tmpdir:
            sd = Path(tmpdir)
            m = BoardTransformer(o8, d_model=32, n_heads=4, depth=2, enable_work_head=False, detach_work_head=True, arch="hybrid", value_bins=3, pass_token_mode="legacy")
            ckpt_fp = sd / "othello8_idea29_intra_b_st_rcos_s17.pt"
            meta_fp = sd / "othello8_idea29_intra_b_st_rcos_s17_meta.json"
            torch.save(m.state_dict(), ckpt_fp)

            # 1) Legacy Gate 2-style metadata without Option B fields reuses cleanly even with inert flags changed
            legacy_meta = {
                "d_model": 32,
                "depth": 2,
                "field_balance_mode": "rmsnorm_cos",
                "intra_scale_mode": "prop",
                "two_fold_replay": True,
                "tau_schedule_evals": 0,
                "eval_every": 2,
                "root_buf_cap": 200000,
                "completed_rounds": 4,
                "cum_nn_evals": 512,
                "train_rows": 256,
                "wall_seconds": 1.0,
                "history": [{"round": 4}],
            }
            meta_fp.write_text(json.dumps(legacy_meta), encoding="utf-8")
            argv_ok = [
                "run_idea29.py", "--game", "othello8", "--save-dir", str(sd), "--arms", "intra_b_st_rcos",
                "--d-model", "32", "--depth", "2", "--rounds", "4", "--evals-per-round", "128",
                "--lr-schedule", "constant", "--lr-min-ratio", "0.02",
                "--swa-scale", "0", "--swa-start-round", "2", "--swa-every", "3",
                "--skip-existing", "--train-only", "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_ok):
                self.assertEqual(run_idea29.main(), 0)

            # Legacy metadata with train_rows=0 must be rejected when train_steps > 0
            legacy_zero = dict(legacy_meta, train_rows=0)
            meta_fp.write_text(json.dumps(legacy_zero), encoding="utf-8")
            with mock.patch.object(sys, "argv", argv_ok):
                with self.assertRaises(ValueError):
                    run_idea29.main()
            meta_fp.write_text(json.dumps(legacy_meta), encoding="utf-8")

            # 2) Requested rounds < completed_rounds must be rejected
            argv_short = [*argv_ok]
            argv_short[argv_short.index("--rounds") + 1] = "2"
            with mock.patch.object(sys, "argv", argv_short):
                with self.assertRaises(ValueError):
                    run_idea29.main()

            # 3) Completed SWA run with missing *_swa.pt must not skip cleanly
            swa_meta = dict(legacy_meta, lr_schedule="cosine", swa_scale=4, swa_every=1, swa_start_round=2, swa_count=3)
            meta_fp.write_text(json.dumps(swa_meta), encoding="utf-8")
            argv_swa = [
                "run_idea29.py", "--game", "othello8", "--save-dir", str(sd), "--arms", "intra_b_st_rcos",
                "--d-model", "32", "--depth", "2", "--rounds", "4", "--evals-per-round", "128",
                "--lr-schedule", "cosine", "--swa-scale", "4", "--swa-every", "1", "--swa-start-round", "2",
                "--skip-existing", "--train-only", "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_swa):
                with self.assertRaises(ValueError):
                    run_idea29.main()
            torch.save(m.state_dict(), sd / "othello8_idea29_intra_b_st_rcos_s17_swa.pt")
            with mock.patch.object(sys, "argv", argv_swa):
                self.assertEqual(run_idea29.main(), 0)

            # 4) --root-buf-cap < 16 and --train-steps < 0 rejected in run_idea29 CLI
            with mock.patch.object(sys, "argv", [*argv_ok, "--root-buf-cap", "8"]):
                with self.assertRaises(ValueError):
                    run_idea29.main()
            with mock.patch.object(sys, "argv", [*argv_ok, "--train-steps", "-1"]):
                with self.assertRaises(ValueError):
                    run_idea29.main()

            # 5) Zero-step run must not be skipped when train_steps > 0 is requested
            argv_zsteps = [
                "run_idea29.py", "--game", "othello8", "--save-dir", str(sd), "--arms", "intra_b_st_rcos",
                "--seed", "23", "--d-model", "32", "--depth", "2", "--rounds", "2", "--evals-per-round", "64",
                "--train-steps", "0", "--lr-schedule", "cosine", "--swa-scale", "2", "--swa-start-round", "1",
                "--train-only", "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_zsteps):
                self.assertEqual(run_idea29.main(), 0)
            argv_zsteps_bad = [*argv_zsteps]
            argv_zsteps_bad[argv_zsteps_bad.index("0")] = "1"
            argv_zsteps_bad.append("--skip-existing")
            with mock.patch.object(sys, "argv", argv_zsteps_bad):
                with self.assertRaises(ValueError):
                    run_idea29.main()

            # 6) Interrupted overwrite must invalidate stale meta before new weights land so --skip-existing cannot lie
            argv_ow_2 = [
                "run_idea29.py", "--game", "othello8", "--save-dir", str(sd), "--arms", "intra_b_st_rcos",
                "--seed", "29", "--d-model", "32", "--depth", "2", "--rounds", "2", "--evals-per-round", "64",
                "--train-steps", "0", "--lr-schedule", "cosine", "--eval-every", "2",
                "--train-only", "--device", "cpu",
            ]
            with mock.patch.object(sys, "argv", argv_ow_2):
                self.assertEqual(run_idea29.main(), 0)
            ow_ckpt_fp = sd / "othello8_idea29_intra_b_st_rcos_s29.pt"
            ow_meta_fp = sd / "othello8_idea29_intra_b_st_rcos_s29_meta.json"
            self.assertEqual(json.loads(ow_meta_fp.read_text(encoding="utf-8"))["completed_rounds"], 2)

            argv_ow_4 = [*argv_ow_2]
            argv_ow_4[argv_ow_4.index("--rounds") + 1] = "4"
            with mock.patch.object(run_idea29, "_save_json", side_effect=RuntimeError("sim_meta_write_crash")):
                with mock.patch.object(sys, "argv", argv_ow_4):
                    with self.assertRaises(RuntimeError):
                        run_idea29.main()
            self.assertTrue(ow_ckpt_fp.exists())
            self.assertFalse(ow_meta_fp.exists())
            with mock.patch.object(sys, "argv", [*argv_ow_2, "--skip-existing"]):
                self.assertEqual(run_idea29.main(), 0)
            self.assertEqual(json.loads(ow_meta_fp.read_text(encoding="utf-8"))["completed_rounds"], 2)

            # 7) run_pbbvw rejects Option B flags on unsupported pb_bvw / az_fixed / pgrm_l1
            for unsupported_arm, flag, val in (
                ("pb_bvw", "--lr-schedule", "cosine"),
                ("pb_bvw", "--swa-scale", "4"),
                ("az_fixed", "--lr-schedule", "cosine"),
                ("pgrm_l1", "--swa-scale", "4"),
            ):
                argv_pb = [
                    "run_pbbvw.py", "--mode", "train", "--game", "othello8", "--arm", unsupported_arm,
                    "--save-dir", str(sd), flag, val, "--device", "cpu",
                ]
                with mock.patch.object(sys, "argv", argv_pb):
                    with self.assertRaises(ValueError):
                        run_pbbvw.main()


if __name__ == "__main__":
    unittest.main()
