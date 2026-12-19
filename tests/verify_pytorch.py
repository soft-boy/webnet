"""Checks WebNet's export against real PyTorch. See tests/interop.test.ts for the full sequence.

Needs: pip install torch safetensors
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

OUT = Path(__file__).parent / ".out"
TOLERANCE = 1e-4


def load_net():
    spec = importlib.util.spec_from_file_location("webnet_model", OUT / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Net()


def main() -> int:
    ref = json.loads((OUT / "reference.json").read_text())
    x = torch.tensor(ref["input"], dtype=torch.float32).reshape(ref["inputShape"])
    want = torch.tensor(ref["output"], dtype=torch.float32).reshape(ref["outputShape"])

    # 1. WebNet -> PyTorch: strict load, then compare outputs in eval mode.
    model = load_net()
    state = load_file(OUT / "model.safetensors")
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        got = model(x)
    diff = (got - want).abs().max().item()
    print(f"WebNet -> PyTorch: {len(state)} tensors loaded strictly, max abs output difference {diff:.2e}")
    if diff > TOLERANCE:
        print("FAIL: outputs differ")
        return 1

    if torch.backends.mps.is_available():
        with torch.no_grad():
            got_mps = model.to("mps")(x.to("mps")).cpu()
        mps_diff = (got_mps - want).abs().max().item()
        print(f"Same model on MPS (Metal): max abs output difference {mps_diff:.2e}")
        if mps_diff > 1e-3:
            print("FAIL: MPS outputs differ")
            return 1
        model.to("cpu")

    # 2. PyTorch -> WebNet: fresh weights and non-trivial BatchNorm statistics, saved by torch.
    torch.manual_seed(0)
    fresh = load_net()
    fresh.train()
    with torch.no_grad():
        for _ in range(3):
            fresh(torch.randn(16, *ref["inputShape"][1:]))
    fresh.eval()
    with torch.no_grad():
        out = fresh(x)
    save_file(fresh.state_dict(), OUT / "torch_made.safetensors")
    (OUT / "torch_made.json").write_text(json.dumps({"output": out.flatten().tolist()}))
    print("PyTorch -> WebNet: wrote torch_made.safetensors for the import check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
