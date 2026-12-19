"""Generate a tiny deterministic Nanbeige MKW1 fixture and reference logits.

Uses the official modeling_nanbeige.py from the candidate model directory to
build a 2-layer, 2-loop, hidden=32, vocab=64 model with torch seed 0, exports
it through export_nanbeige_snapshot.py, and prints reference values for the
MoonBit unit test.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "models", "candidates", "Nanbeige4.3-3B")
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "nanbeige_tiny.bin")


def load_official():
    pkg = types.ModuleType("nb")
    pkg.__path__ = [NB_DIR]
    sys.modules["nb"] = pkg

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfgmod = load("nb.configuration_nanbeige", os.path.join(NB_DIR, "configuration_nanbeige.py"))
    modmod = load("nb.modeling_nanbeige", os.path.join(NB_DIR, "modeling_nanbeige.py"))
    return cfgmod.NanbeigeConfig, modmod.NanbeigeForCausalLM


def main():
    NanbeigeConfig, NanbeigeForCausalLM = load_official()
    torch.manual_seed(0)
    cfg = NanbeigeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_loops=2,
        skip_loop_final_norm=False,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_theta=120000000.0,
        tie_word_embeddings=False,
        attention_bias=False,
    )
    cfg._attn_implementation = "eager"
    model = NanbeigeForCausalLM(cfg).eval()
    # Cast weights to bfloat16 first (as the released checkpoint is BF16),
    # then the converter stores them as float32.
    model = model.to(torch.bfloat16)

    tmp = tempfile.mkdtemp(prefix="_nb_tiny_", dir=os.path.join(ROOT, "tests", "fixtures"))
    try:
        sd = {k: v.contiguous().to(torch.bfloat16) for k, v in model.state_dict().items()}
        save_file(sd, os.path.join(tmp, "model.safetensors"))
        import json
        with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f)
        subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "tools", "export_nanbeige_snapshot.py"),
                tmp,
                FIXTURE,
                "--key",
                "nanbeige-tiny",
            ],
            check=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Reference forward runs in float32 with the BF16-rounded weights, matching
    # the MKW1 snapshot exactly (MoonBit computes in float32).
    model = model.to(torch.float32)
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    with torch.no_grad():
        out = model(ids, use_cache=False, return_dict=True, output_hidden_states=True)
    logits = out.logits[0, -1].float()
    hidden = out.hidden_states[-1][0, -1].float()
    topv, topi = torch.topk(logits, 8)
    hrms = float(hidden.pow(2).mean().sqrt())
    lrms = float(logits.pow(2).mean().sqrt())

    print("EXPECT hidden_rms", hrms)
    print("EXPECT logits_rms", lrms)
    print("EXPECT top_ids", topi.tolist())
    print("EXPECT top_vals", [round(float(x), 7) for x in topv])


if __name__ == "__main__":
    main()
