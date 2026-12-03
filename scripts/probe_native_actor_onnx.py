"""Export an actor graph per Xiangqi architecture and compare it with the training model."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import torch

from minimax_flow.device_check import check_device, tolerance
from minimax_flow.pb_bvw import _build_gumbel_model_and_eval
from minimax_flow.xiangqi import XiangqiGame
from minimax_flow.xiangqi_recipe import XQ_SPECS, build_xq_cfg


class ActorOutputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, tokens, mask, tau):
        out = self.net(tokens, mask, tau=tau)
        return out["log_pi"], out["v"], torch.softmax(out["v_logits"].float(), -1)[:, 1]


def positions(game, count):
    rng = np.random.default_rng(17)
    state = game.initial_state()
    tokens, masks = [], []
    for _ in range(count):
        tokens.append(game.encode_tokens(state))
        masks.append(game.legal_mask(state))
        state = game.step(state, int(rng.choice(game.legal_actions(state))))
        if game.terminal_value(state) is not None:
            state = game.initial_state()
    return torch.from_numpy(np.stack(tokens)).long(), torch.from_numpy(np.stack(masks))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["XQ_b4c384", "XQ_b6c512"], required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(17)
    game = XiangqiGame()
    cfg = build_xq_cfg(XQ_SPECS[args.arm], lr_total_rounds=512, continual=True)
    raw, _, _ = _build_gumbel_model_and_eval(game, cfg, torch.device("cpu"))
    if args.weights:
        from minimax_flow.actor_weights import load_actor_weights
        raw.load_state_dict(load_actor_weights(args.weights))
    model = ActorOutputs(raw).eval()
    tokens, masks = positions(game, 4)
    tau = torch.tensor(1.0)
    if args.export:
        start = perf_counter()
        names = ["tokens", "mask", "tau"]
        outputs = ["log_pi", "value", "draw"]
        torch.onnx.export(
            model, (tokens[:2], masks[:2], tau), args.graph, opset_version=18,
            dynamo=False, export_params=False, do_constant_folding=False, keep_initializers_as_inputs=True,
            input_names=names, output_names=outputs,
            dynamic_axes={k: {0: "batch"} for k in ["tokens", "mask", *outputs]},
        )
        onnx.checker.check_model(str(args.graph))
        print(f"graph_bytes={args.graph.stat().st_size} export_seconds={perf_counter()-start:.3f}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(args.graph), options, providers=["CPUExecutionProvider"])
    names = {v.name for v in session.get_inputs()} - {"tokens", "mask", "tau"}
    first = compare(session, model, cfg, tokens, masks, names)
    # Distinct updates must work even for layers whose initial weights were identical.
    for parameter in model.parameters():
        parameter.add_(torch.randn_like(parameter) * 0.01)
    second = compare(session, model, cfg, tokens, masks, names)
    if np.array_equal(first, second):
        raise ValueError("policy did not change after replacing the weights")


def compare(session, model, cfg, tokens, masks, names):
    params = model.state_dict()
    weights = {name: params[name].numpy() for name in names}
    print(f"parameters={len(weights)} weight_bytes={sum(w.nbytes for w in weights.values())}")
    for tau_value in (1.0, 0.5):
        for batch in (1, 4):
            t, m = tokens[:batch], masks[:batch]
            tau = torch.tensor(tau_value)
            lp, value, draw = session.run(None, dict(weights, tokens=t.numpy(), mask=m.numpy(), tau=tau.numpy()))
            high_lp, high_v, high_d = model(t, m, tau)
            delta = tuple(float(x.abs().max()) for x in (
                high_lp[m] - torch.from_numpy(lp)[m], high_v - torch.from_numpy(value), high_d - torch.from_numpy(draw),
            ))
            rows = [(a.numpy(), b.numpy(), tau_value, torch.float32, c[b.numpy()], v)
                    for a, b, c, v in zip(t, m, lp, value)]
            check_device(rows, model.net, cfg)
            if not np.isfinite(delta).all() or max(delta) > tolerance(0, cfg, torch.float32):
                raise ValueError(f"actor output outside float32 tolerance: {delta}")
            print(f"batch={batch} tau={tau_value} max_abs_log_pi_value_draw={delta}")
    return lp


if __name__ == "__main__":
    main()
