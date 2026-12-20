#!/usr/bin/env python3
"""External Ground-Truth Parity Check: Silex Muse-Glimmer-1.5-30B-NVFP4 vs Official HF `transformers`.

Dequantizes the exact ModelOpt NVFP4 weights layer-by-layer in FP32 on GPU/CPU and runs
Hugging Face `transformers.models.muse_glimmer.modeling_muse_glimmer.MuseGlimmerDecoderLayer`
to verify full 202,048-vocab logits parity (argmax, top-10, max_abs, rel_l2, KL divergence).
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


class SafetensorsDir:
    def __init__(self, model_dir: str):
        p = Path(model_dir)
        idx = json.loads((p / "model.safetensors.index.json").read_text())
        self.wmap = idx["weight_map"]
        self.files = {}
        for fname in set(self.wmap.values()):
            self.files[fname] = safe_open(str(p / fname), framework="pt", device="cpu")

    def get(self, name: str) -> torch.Tensor:
        return self.files[self.wmap[name]].get_tensor(name)

    def dequant_nvfp4(self, prefix: str, device: torch.device) -> torch.Tensor:
        w_u8 = self.get(f"{prefix}.weight").to(device)
        sc = self.get(f"{prefix}.weight_scale").to(device).to(torch.float32)
        s2 = self.get(f"{prefix}.weight_scale_2").to(device).to(torch.float32)
        lut = E2M1_LUT.to(device)
        rows, half_cols = w_u8.shape
        lo = lut[(w_u8 & 0x0F).to(torch.int64)]
        hi = lut[((w_u8 >> 4) & 0x0F).to(torch.int64)]
        w = torch.stack([lo, hi], dim=-1).reshape(rows, half_cols * 2)
        # Per-16 FP8 scale * per-tensor s2
        w = w.view(rows, -1, 16) * sc.unsqueeze(-1) * s2
        return w.view(rows, half_cols * 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("SILEX_GLIMMER_MODEL", ""))
    ap.add_argument("--silex-logits", default="build/silex_logits.bin")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not args.model:
        ap.error("--model (or SILEX_GLIMMER_MODEL env var) is required")

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg_raw = json.loads((Path(args.model) / "config.json").read_text())
    tcfg = MuseGlimmerTextConfig(**cfg_raw["text_config"])
    tcfg._attn_implementation = "eager"

    st = SafetensorsDir(args.model)
    prompt = [200000, 954, 7963, 323, 11698, 373]  # "<|begin_of_text|>The capital of France is"
    input_ids = torch.tensor([prompt], dtype=torch.long, device=dev)
    seq_len = len(prompt)

    # 1. Dequantize only the 6 prompt rows of embed_tokens + weightless RMSNorm (eps=1e-5)
    w_emb_u8 = st.get("model.language_model.embed_tokens.weight")[prompt].to(dev)
    sc_emb = st.get("model.language_model.embed_tokens.weight_scale")[prompt].to(dev).to(torch.float32)
    s2_emb = st.get("model.language_model.embed_tokens.weight_scale_2").to(dev).to(torch.float32)
    lut = E2M1_LUT.to(dev)
    lo = lut[(w_emb_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_emb_u8 >> 4) & 0x0F).to(torch.int64)]
    h = (torch.stack([lo, hi], dim=-1).reshape(seq_len, -1, 16) * sc_emb.unsqueeze(-1) * s2_emb).reshape(1, seq_len, -1)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + tcfg.rms_norm_eps)

    # Causal mask [1, 1, S, S]
    neg_inf = torch.finfo(torch.float32).min
    causal = torch.triu(torch.full((seq_len, seq_len), neg_inf, dtype=torch.float32, device=dev), diagonal=1)[None, None]
    position_ids = torch.arange(seq_len, device=dev).unsqueeze(0)
    rotary = MuseGlimmerTextRotaryEmbedding(config=tcfg).to(dev)
    pos_emb = rotary(h, position_ids)

    # 2. Stream all 52 official HF MuseGlimmerTextDecoderLayer modules in pure FP32 (meta init = instant!)
    for il in range(tcfg.num_hidden_layers):
        with torch.device("meta"):
            layer = MuseGlimmerTextDecoderLayer(tcfg, layer_idx=il)
        p = f"model.language_model.layers.{il}"
        sd = {
            "input_layernorm.weight": st.get(f"{p}.input_layernorm.weight").to(dev).to(torch.float32),
            "post_attention_layernorm.weight": st.get(f"{p}.post_attention_layernorm.weight").to(dev).to(torch.float32),
            "pre_feedforward_layernorm.weight": st.get(f"{p}.pre_feedforward_layernorm.weight").to(dev).to(torch.float32),
            "post_feedforward_layernorm.weight": st.get(f"{p}.post_feedforward_layernorm.weight").to(dev).to(torch.float32),
            "self_attn.q_proj.weight": st.dequant_nvfp4(f"{p}.self_attn.q_proj", dev),
            "self_attn.k_proj.weight": st.dequant_nvfp4(f"{p}.self_attn.k_proj", dev),
            "self_attn.v_proj.weight": st.dequant_nvfp4(f"{p}.self_attn.v_proj", dev),
            "self_attn.o_proj.weight": st.dequant_nvfp4(f"{p}.self_attn.o_proj", dev),
            "self_attn.gate_proj.weight": st.dequant_nvfp4(f"{p}.self_attn.gate_proj", dev),
            "mlp.gate_proj.weight": st.dequant_nvfp4(f"{p}.mlp.gate_proj", dev),
            "mlp.up_proj.weight": st.dequant_nvfp4(f"{p}.mlp.up_proj", dev),
            "mlp.down_proj.weight": st.dequant_nvfp4(f"{p}.mlp.down_proj", dev),
        }
        layer.load_state_dict(sd, strict=True, assign=True)
        out = layer(
            h,
            attention_mask=causal,
            position_ids=position_ids,
            position_embeddings=pos_emb if layer.self_attn.is_local_attention else None,
        )
        h = out[0] if isinstance(out, tuple) else out
        del layer, sd

    # 3. Final standard RMSNorm + LM Head + output_multiplier + softcap(20.0)
    final_norm = MuseGlimmerRMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps).to(dev).to(torch.float32)
    final_norm.weight.copy_(st.get("model.language_model.norm.weight").to(dev).to(torch.float32))
    h_last = final_norm(h[:, -1, :])  # [1, 6656]

    # Chunked lm_head dequant (4 slices of 50512 rows -> < 2 GiB peak VRAM!)
    w_lm_u8 = st.get("lm_head.weight")
    sc_lm = st.get("lm_head.weight_scale")
    s2_lm = st.get("lm_head.weight_scale_2").to(dev).to(torch.float32)
    V = w_lm_u8.shape[0]
    ref_chunks = []
    for r0 in range(0, V, 32768):
        r1 = min(V, r0 + 32768)
        wu = w_lm_u8[r0:r1].to(dev)
        sc = sc_lm[r0:r1].to(dev).to(torch.float32)
        lo = lut[(wu & 0x0F).to(torch.int64)]
        hi = lut[((wu >> 4) & 0x0F).to(torch.int64)]
        wc = (torch.stack([lo, hi], dim=-1).reshape(r1 - r0, -1, 16) * sc.unsqueeze(-1) * s2_lm).reshape(r1 - r0, -1)
        ref_chunks.append((h_last @ wc.T).squeeze(0))
        del wu, sc, lo, hi, wc
    ref_logits = torch.cat(ref_chunks, dim=0) * tcfg.output_multiplier
    ref_logits = tcfg.final_logit_softcapping * torch.tanh(ref_logits / tcfg.final_logit_softcapping)
    ref_np = ref_logits.cpu().numpy().astype(np.float64)

    silex_np = np.fromfile(args.silex_logits, dtype=np.float32).astype(np.float64)
    assert silex_np.shape == ref_np.shape, f"shape mismatch: {silex_np.shape} vs {ref_np.shape}"
    assert np.all(np.isfinite(silex_np)), "Silex logits contain NaN or Inf"
    assert np.all(np.isfinite(ref_np)), "HF reference logits contain NaN or Inf"

    diff = np.abs(silex_np - ref_np)
    max_abs = float(diff.max())
    rel_l2 = float(np.linalg.norm(silex_np - ref_np) / max(np.linalg.norm(ref_np), 1e-30))

    # Softmax & KL(ref || silex)
    def softmax(x):
        m = x.max()
        e = np.exp(x - m)
        return e / e.sum()

    p_ref = softmax(ref_np)
    p_slx = softmax(silex_np)
    kl_ref_slx = float(np.sum(p_ref * (np.log(np.maximum(p_ref, 1e-30)) - np.log(np.maximum(p_slx, 1e-30)))))
    kl_slx_ref = float(np.sum(p_slx * (np.log(np.maximum(p_slx, 1e-30)) - np.log(np.maximum(p_ref, 1e-30)))))

    top_ref = np.argsort(-ref_np)[:10]
    top_slx = np.argsort(-silex_np)[:10]
    top10_overlap = len(set(top_ref.tolist()) & set(top_slx.tolist()))

    print("=== Silex vs Official HF `transformers.MuseGlimmerDecoderLayer` (FP32) ===")
    print(f"  HF ref top-5 : {[(int(i), round(float(ref_np[i]), 4)) for i in top_ref[:5]]}")
    print(f"  Silex  top-5 : {[(int(i), round(float(silex_np[i]), 4)) for i in top_slx[:5]]}")
    print(f"  Argmax match : {int(top_ref[0]) == int(top_slx[0])} (HF={int(top_ref[0])}, Silex={int(top_slx[0])})")
    print(f"  Top-10 overlap: {top10_overlap}/10")
    print(f"  max_abs={max_abs:.5f} | rel_l2={rel_l2:.6f} | KL(HF||Silex)={kl_ref_slx:.6e} | KL(Silex||HF)={kl_slx_ref:.6e}")
    assert int(top_ref[0]) == int(top_slx[0]), f"Argmax mismatch: HF={int(top_ref[0])} vs Silex={int(top_slx[0])}"
    assert kl_ref_slx < 0.1, f"KL(HF||Silex) too large: {kl_ref_slx:.6e}"


if __name__ == "__main__":
    main()
