"""Route 3 (2-State RayScan) mathematical, Triton parity, gradient, and GPU latency tests."""
from __future__ import annotations

import unittest
import torch

from minimax_flow.backbone_v2 import PackedRayScan2D, PackedTwoStateRayScan2D
from minimax_flow.games import GAMES, LineGame
from minimax_flow.go9 import Go9Game
from minimax_flow.model import BoardTransformer
from minimax_flow.ray_scan2_triton import build_ray_meta, ray_scan2_ref, ray_scan2_triton
from minimax_flow.ray_scan_triton import ray_scan_triton


class TestRoute3RayScan2(unittest.TestCase):
    def test_cpu_autocast_fallbacks_accept_low_precision_inputs(self):
        from minimax_flow.backbone_v2 import PackedRayScan2D, PackedTwoStateRayScan2D, AxialLoSAttention2D
        for module in (PackedRayScan2D(32, 4, 4, use_triton=False),
                       PackedTwoStateRayScan2D(32, 4, 4, use_triton=False),
                       AxialLoSAttention2D(32, 4, 4, 4, use_triton=False)):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(module=type(module).__name__,dtype=dtype):
                    x = torch.randn(2,16,32).to(dtype)
                    expected = module(x.float()).detach()
                    with torch.autocast("cpu",dtype=dtype):
                        actual = module(x)
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual.float(),expected,atol=0.025,rtol=0.025)

    def test_fp64_gradcheck_exact(self) -> None:
        torch.manual_seed(7)
        rows, cols, g, c_g = 4, 5, 2, 3
        n_cells = rows * cols
        d_half = 8 * g * c_g
        ray_meta, _ = build_ray_meta(rows, cols)
        v0 = torch.randn(2, n_cells, d_half, dtype=torch.float64, requires_grad=True)
        v1 = torch.randn(2, n_cells, d_half, dtype=torch.float64, requires_grad=True)
        a0 = torch.sigmoid(torch.randn(2, n_cells, 8 * g, dtype=torch.float64)).requires_grad_(True)
        a1 = torch.sigmoid(torch.randn(2, n_cells, 8 * g, dtype=torch.float64)).requires_grad_(True)
        gam = torch.sigmoid(torch.randn(2, n_cells, 8 * g, dtype=torch.float64)).requires_grad_(True)

        def fn(v0_, v1_, a0_, a1_, gam_):
            y0, y1 = ray_scan2_ref(v0_, v1_, a0_, a1_, gam_, ray_meta, rows=rows, cols=cols, n_gate_groups=g, c_per_group=c_g)
            return y0 + 0.7 * y1

        self.assertTrue(torch.autograd.gradcheck(fn, (v0, v1, a0, a1, gam), eps=1e-6, atol=1e-4, rtol=1e-4))

    def test_algebraic_cannon_screen_jump(self) -> None:
        # 1x6 board embedded in 1x6: dir 0 is +col along row 0: t=0..5
        # Setup: token v0=[1, 0, 0, 0, 0, 0], screen piece at t=2 (a0=0, gam=1),
        # unobstructed behind screen t=3 (a1=1), second piece at t=4 (a1=0).
        rows, cols, g, c_g = 2, 6, 1, 1
        n_cells = rows * cols
        d_half = 8 * g * c_g
        ray_meta, _ = build_ray_meta(rows, cols)
        v0 = torch.zeros(1, n_cells, d_half, dtype=torch.float64)
        v1 = torch.zeros(1, n_cells, d_half, dtype=torch.float64)
        a0 = torch.ones(1, n_cells, 8 * g, dtype=torch.float64)
        a1 = torch.ones(1, n_cells, 8 * g, dtype=torch.float64)
        gam = torch.zeros(1, n_cells, 8 * g, dtype=torch.float64)

        # dir_id = 0 has channels 0..g*c_g-1
        v0[0, 0, 0] = 3.5  # Rook/Cannon source at (0, 0)
        a0[0, 2, 0] = 0.0  # 1st obstacle (screen) at (0, 2)
        gam[0, 2, 0] = 1.0 # inject unobstructed h0 into slot 1 at screen!
        a1[0, 4, 0] = 0.0  # 2nd piece stops slot 1 at (0, 4) -> target at (0, 4) receives h1, (0, 5) gets 0!

        y0, y1 = ray_scan2_ref(v0, v1, a0, a1, gam, ray_meta, rows=rows, cols=cols, n_gate_groups=g, c_per_group=c_g)
        # Strictly causal slot 0: arrives at (0,1)=3.5, (0,2)=3.5, cut off at (0,3)=0, (0,4)=0, (0,5)=0
        self.assertAlmostEqual(float(y0[0, 1, 0]), 3.5, places=10)
        self.assertAlmostEqual(float(y0[0, 2, 0]), 3.5, places=10)
        self.assertAlmostEqual(float(y0[0, 3, 0]), 0.0, places=10)
        # Slot 1 cannon ray: (0,0..2)=0 before screen, (0,3)=3.5 behind screen, (0,4)=3.5 target, (0,5)=0 blocked!
        self.assertAlmostEqual(float(y1[0, 2, 0]), 0.0, places=10)
        self.assertAlmostEqual(float(y1[0, 3, 0]), 3.5, places=10)
        self.assertAlmostEqual(float(y1[0, 4, 0]), 3.5, places=10)
        self.assertAlmostEqual(float(y1[0, 5, 0]), 0.0, places=10)

    def test_cuda_triton_fwd_bwd_parity_and_models(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        dev = torch.device("cuda")
        torch.manual_seed(17)
        for rows, cols, g, c_g in ((8, 8, 2, 3), (9, 9, 2, 5), (15, 15, 1, 3)):
            n_cells = rows * cols
            d_half = 8 * g * c_g
            ray_meta, _ = build_ray_meta(rows, cols)
            ray_meta_cuda = ray_meta.to(dev)
            v0 = torch.randn(4, n_cells, d_half, device=dev, dtype=torch.float32, requires_grad=True)
            v1 = torch.randn(4, n_cells, d_half, device=dev, dtype=torch.float32, requires_grad=True)
            a0 = torch.sigmoid(torch.randn(4, n_cells, 8 * g, device=dev, dtype=torch.float32)).detach().requires_grad_(True)
            a1 = torch.sigmoid(torch.randn(4, n_cells, 8 * g, device=dev, dtype=torch.float32)).detach().requires_grad_(True)
            gm = torch.sigmoid(torch.randn(4, n_cells, 8 * g, device=dev, dtype=torch.float32)).detach().requires_grad_(True)

            y0_t, y1_t = ray_scan2_triton(v0, v1, a0, a1, gm, ray_meta_cuda, rows=rows, cols=cols, n_gate_groups=g, c_per_group=c_g)
            w = torch.randn_like(y0_t)
            loss_t = (y0_t * w + 0.6 * y1_t * w.flip(-1)).sum()
            grads_t = torch.autograd.grad(loss_t, (v0, v1, a0, a1, gm))

            y0_r, y1_r = ray_scan2_ref(v0, v1, a0, a1, gm, ray_meta_cuda, rows=rows, cols=cols, n_gate_groups=g, c_per_group=c_g)
            loss_r = (y0_r * w + 0.6 * y1_r * w.flip(-1)).sum()
            grads_r = torch.autograd.grad(loss_r, (v0, v1, a0, a1, gm))

            self.assertLess(float((y0_t - y0_r).detach().abs().max()), 1e-4)
            self.assertLess(float((y1_t - y1_r).detach().abs().max()), 1e-4)
            for gt, gr in zip(grads_t, grads_r):
                self.assertLess(float((gt - gr).abs().max()), 5e-3)

        # End-to-end BoardTransformer architectures on Go9 wide_sc (d_inner=160) & Gomoku15 (d_inner=96)
        for game, d_out, d_in, heads in (
            (Go9Game(), 320, 160, 5),
            (GAMES["gomoku15"], 192, 96, 3),
        ):
            st = game.initial_state()
            tok = torch.from_numpy(game.encode_tokens(st)).unsqueeze(0).expand(4, -1).to(dev)
            msk = torch.from_numpy(game.legal_mask(st)).unsqueeze(0).expand(4, -1).to(dev)
            for arch in ("u_ray2", "u_split_ray2"):
                m = BoardTransformer(
                    game,
                    d_model=d_out,
                    n_heads=heads,
                    depth=9,
                    arch=arch,
                    value_bins=3,
                    pass_token_mode="cls",
                    pos_mode="edge_dist",
                    d_outer_override=d_out,
                    d_inner_override=d_in,
                    n_heads_override=heads,
                    ffn_hidden_override=d_out if d_out == 320 else None,
                    cond_mode="sc_ada",
                ).to(dev)
                out = m(tok, msk, tau=1.0)
                loss = out["v"].sum() + out["log_pi"].masked_fill(~msk, 0.0).sum()
                loss.backward()
                m.zero_grad(set_to_none=True)

    def test_bf16_high_logit_preserves_cross_slot_and_grad(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        op_fp32 = PackedTwoStateRayScan2D(32, 1, 3, n_gate_groups=2, use_triton=False).to(dev)
        with torch.no_grad():
            op_fp32.v_proj.weight.zero_()
            op_fp32.v_proj.weight[0, 0] = 1.0  # pulse into slot 0, dir 0, group 0
            op_fp32.out_gate.weight.zero_()
            op_fp32.out_gate.weight[:, 1].fill_(2.0)  # nonzero out_gate across all cells via channel 1
            op_fp32.o_proj.weight.copy_(torch.eye(32, device=dev))
            op_fp32.w_gates.weight.zero_()
            op_fp32.w_gates.bias.zero_()
            b = op_fp32.w_gates.bias.view(3, 8, 2)
            b[0].fill_(8.0)  # a0: sigmoid(8.0) rounds to 1.0 in BF16 without FP32 promotion
            b[1].fill_(8.0)  # a1: high transmittance in slot 1
            b[2].fill_(0.0)  # gamma = 0.5
        import copy
        op_bf16 = copy.deepcopy(op_fp32).to(dev)
        x = torch.zeros(1, 3, 32, device=dev)
        x[0, 0, 0] = 1.0
        x[0, :, 1] = 1.0
        y_fp32 = op_fp32(x)
        y_fp32.pow(2).sum().backward()
        g_fp32 = float(op_fp32.w_gates.bias.grad.detach().view(3, 8, 2)[0, 0, 0])
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            y_bf16 = op_bf16(x)
        y_bf16.float().pow(2).sum().backward()
        g_bf16 = float(op_bf16.w_gates.bias.grad.detach().view(3, 8, 2)[0, 0, 0])
        # Cross-slot output at cell 2 in slot 1 must stay strictly non-zero and match FP32!
        val_fp32 = float(y_fp32[0, 2, 16].detach())
        val_bf16 = float(y_bf16[0, 2, 16].detach())
        self.assertGreater(abs(val_fp32), 1e-4)
        self.assertAlmostEqual(val_bf16, val_fp32, places=3)
        self.assertGreater(abs(g_fp32), 1e-6)
        self.assertGreater(abs(g_bf16), 1e-6)
        self.assertAlmostEqual(g_bf16, g_fp32, places=3)

    def test_requires_divisible_gate_groups_no_silent_drop(self) -> None:
        with self.assertRaises(ValueError):
            PackedTwoStateRayScan2D(144, 9, 9, n_gate_groups=2)
        mod = PackedTwoStateRayScan2D(160, 9, 9, n_gate_groups=2)
        self.assertEqual(mod.n_gate_groups, 2)

    def test_u_dw_ray2_fwd_bwd_multi_board(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rect_10x9 = LineGame("rect10x9", "10x9", 10, 9, 5, gravity=False)
        for game, d_out, d_in, heads in (
            (Go9Game(), 320, 160, 5),
            (GAMES["gomoku15"], 192, 96, 3),
            (rect_10x9, 192, 96, 3),
        ):
            st = game.initial_state()
            tok = torch.from_numpy(game.encode_tokens(st)).unsqueeze(0).expand(2, -1).to(dev)
            msk = torch.from_numpy(game.legal_mask(st)).unsqueeze(0).expand(2, -1).to(dev)
            m = BoardTransformer(
                game,
                d_model=d_out,
                n_heads=heads,
                depth=9,
                arch="u_dw_ray2",
                value_bins=3,
                pass_token_mode="cls" if game.action_mode == "place_pass" else "legacy",
                pos_mode="edge_dist",
                d_outer_override=d_out,
                d_inner_override=d_in,
                n_heads_override=heads,
                ffn_hidden_override=d_out if d_out == 320 else None,
                cond_mode="sc_ada",
            ).to(dev)
            out = m(tok, msk, tau=1.0)
            loss = out["v"].sum() + out["log_pi"].masked_fill(~msk, 0.0).sum()
            loss.backward()
            m.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
