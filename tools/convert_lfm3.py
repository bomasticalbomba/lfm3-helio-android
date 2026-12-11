#!/usr/bin/env python3
"""
convert_lfm3.py — Pack Hugging Face LFM3-1.7B (standard or Heretic checkpoint)
into a single mmap-ready Q4_0 .lfm3 binary for lfm3_helio_g81.c.

Dependencies: numpy only (no PyTorch, no transformers required).
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path
import numpy as np

LFM3_MAGIC = 0x334D464C
LFM3_VERSION = 1
QK4_0 = 32

LAYER_SCHEDULE = [
    "conv", "conv", "full_attention",
    "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention",
    "conv", "full_attention", "conv",
    "sliding_attention", "conv", "full_attention",
    "conv", "sliding_attention", "conv",
    "full_attention", "conv", "sliding_attention",
    "conv", "full_attention", "conv",
]


def gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DECODER = gpt2_bytes_to_unicode()


def decode_bpe_piece(piece: str) -> bytes:
    if piece.startswith("<|") and piece.endswith("|>"):
        return piece.encode("utf-8")
    out = bytearray()
    for ch in piece:
        if ch in BYTE_DECODER:
            out.append(BYTE_DECODER[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def bf16_to_fp32(raw: bytes, shape: tuple) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_safetensors_index(model_dir: Path):
    index = {}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    for fp in files:
        with open(fp, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                index[name] = (fp, data_base + meta["data_offsets"][0],
                               meta["data_offsets"][1] - meta["data_offsets"][0],
                               meta["dtype"], tuple(meta["shape"]))
    return index


def read_tensor(index, *candidate_names) -> np.ndarray:
    for name in candidate_names:
        if name in index:
            fp, offset, nbytes, dtype, shape = index[name]
            with open(fp, "rb") as f:
                f.seek(offset)
                raw = f.read(nbytes)
            if dtype == "BF16":
                return bf16_to_fp32(raw, shape)
            if dtype == "F16":
                return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            if dtype == "F32":
                return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            raise ValueError(f"Unsupported dtype {dtype} for {name}")
    raise KeyError(f"Missing tensor; tried: {candidate_names}")


def quantize_q4_0_bytes(arr: np.ndarray) -> bytes:
    """Pack float32 [out_dim, in_dim] into Q4_0 blocks (2-byte fp16 scale + 16 packed bytes)."""
    assert arr.ndim == 2 and arr.shape[1] % QK4_0 == 0
    rows, cols = arr.shape
    blocks = arr.reshape(rows * (cols // QK4_0), QK4_0)

    abs_max_idx = np.argmax(np.abs(blocks), axis=1)
    max_val = blocks[np.arange(blocks.shape[0]), abs_max_idx]
    scales = (max_val / -8.0).astype(np.float32)
    inv_scales = np.where(scales != 0.0, 1.0 / scales, 0.0)

    q = np.rint(blocks * inv_scales[:, None] + 8.5).astype(np.int32)
    q = np.clip(q, 0, 15).astype(np.uint8)

    packed_nibbles = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    scales_f16 = scales.astype(np.float16).view(np.uint8).reshape(-1, 2)

    out = np.concatenate([scales_f16, packed_nibbles], axis=1)
    return out.tobytes()


def write_aligned(f, data: bytes, align: int = 64):
    f.write(data)
    rem = len(data) % align
    if rem:
        f.write(b"\x00" * (align - rem))


def build_tokenizer_blob(model_dir: Path, vocab_size: int) -> bytes:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing {tok_path}")
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = tok_json["model"]["vocab"]
    id_to_piece = [""] * vocab_size
    for piece, tid in vocab.items():
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = piece
    for added in tok_json.get("added_tokens", []):
        tid = added.get("id", -1)
        if 0 <= tid < vocab_size:
            id_to_piece[tid] = added["content"]

    merges = tok_json["model"].get("merges", [])
    merge_rank = {}
    for rank, m in enumerate(merges):
        pair = "".join(m) if isinstance(m, list) else m.replace(" ", "")
        if pair not in merge_rank:
            merge_rank[pair] = -float(rank)

    buf = bytearray()
    for tid in range(vocab_size):
        piece = id_to_piece[tid]
        raw = decode_bpe_piece(piece)
        score = merge_rank.get(piece, -1e6 - float(tid))
        buf.extend(struct.pack("<fH", score, len(raw)))
        buf.extend(raw)
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser(description="Convert HF LFM3-1.7B / Heretic to .lfm3 Q4_0")
    ap.add_argument("model_dir", type=Path, help="Directory with config.json, tokenizer.json, *.safetensors")
    ap.add_argument("output", type=Path, help="Output .lfm3 binary path (e.g. lfm3-1.7b-q4.bin)")
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    vocab_size = int(cfg.get("vocab_size", 128000))
    hidden_size = int(cfg.get("hidden_size", 2048))
    inter_size = int(cfg.get("intermediate_size", 7680))
    num_layers = int(cfg.get("num_hidden_layers", 24))

    assert num_layers == 24 and hidden_size == 2048 and inter_size == 7680, (
        f"Unexpected config geometry: layers={num_layers} H={hidden_size} I={inter_size}"
    )

    print(f"Indexing safetensors in {args.model_dir}...")
    idx = load_safetensors_index(args.model_dir)
    tok_blob = build_tokenizer_blob(args.model_dir, vocab_size)

    tok_offset = 128
    tok_padded = (len(tok_blob) + 63) & ~63
    weights_offset = tok_offset + tok_padded

    header = struct.pack(
        "<12I4f7I9I",
        LFM3_MAGIC, LFM3_VERSION,
        vocab_size, hidden_size, inter_size, num_layers,
        int(cfg.get("num_attention_heads", 16)),
        int(cfg.get("num_key_value_heads", 4)),
        int(cfg.get("head_dim", 128)),
        int(cfg.get("conv_L_cache", 7)),
        int(cfg.get("sliding_window", 256)),
        1,
        float(cfg.get("norm_eps", 1e-5)),
        10000.0, 1000000.0, 0.5,
        int(cfg.get("bos_token_id", 1)),
        int(cfg.get("eos_token_id", 2)),
        tok_offset & 0xFFFFFFFF, tok_offset >> 32, len(tok_blob),
        weights_offset & 0xFFFFFFFF, weights_offset >> 32,
        *([0] * 9),
    )
    assert len(header) == 128

    with open(args.output, "wb") as f:
        f.write(header)
        write_aligned(f, tok_blob)

        print("Packing embed_tokens & embedding_norm...")
        embed = read_tensor(idx, "model.embed_tokens.weight", "embed_tokens.weight")
        write_aligned(f, quantize_q4_0_bytes(embed))
        emb_norm = read_tensor(idx, "model.embedding_norm.weight", "model.norm.weight")
        write_aligned(f, emb_norm.astype(np.float32).tobytes())

        layer_types = cfg.get("layer_types", LAYER_SCHEDULE)
        for l in range(num_layers):
            lt = layer_types[l]
            p = f"model.layers.{l}"
            print(f"  Layer {l:02d}/23 [{lt}]...")

            op_norm = read_tensor(idx, f"{p}.operator_norm.weight", f"{p}.input_layernorm.weight")
            write_aligned(f, op_norm.astype(np.float32).tobytes())

            if lt == "conv":
                in_proj = read_tensor(idx, f"{p}.conv.in_proj.weight")
                conv_w = read_tensor(idx, f"{p}.conv.conv.weight")
                if conv_w.ndim == 3:
                    conv_w = conv_w.squeeze(1)
                # Store as [L=7, H=2048] contiguous across H for NEON vfmaq_f32
                if conv_w.shape == (hidden_size, 7):
                    conv_w = conv_w.T.copy()
                out_proj = read_tensor(idx, f"{p}.conv.out_proj.weight")
                write_aligned(f, quantize_q4_0_bytes(in_proj))
                write_aligned(f, conv_w.astype(np.float32).tobytes())
                write_aligned(f, quantize_q4_0_bytes(out_proj))
            else:
                q_p = read_tensor(idx, f"{p}.self_attn.q_proj.weight")
                k_p = read_tensor(idx, f"{p}.self_attn.k_proj.weight")
                v_p = read_tensor(idx, f"{p}.self_attn.v_proj.weight")
                g_p = read_tensor(idx, f"{p}.self_attn.gate_proj.weight")
                o_p = read_tensor(idx, f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.o_proj.weight")
                qn = read_tensor(idx, f"{p}.self_attn.q_layernorm.weight", f"{p}.self_attn.q_norm.weight")
                kn = read_tensor(idx, f"{p}.self_attn.k_layernorm.weight", f"{p}.self_attn.k_norm.weight")
                write_aligned(f, quantize_q4_0_bytes(q_p))
                write_aligned(f, quantize_q4_0_bytes(k_p))
                write_aligned(f, quantize_q4_0_bytes(v_p))
                write_aligned(f, quantize_q4_0_bytes(g_p))
                write_aligned(f, quantize_q4_0_bytes(o_p))
                write_aligned(f, qn.astype(np.float32).tobytes())
                write_aligned(f, kn.astype(np.float32).tobytes())

            ffn_norm = read_tensor(idx, f"{p}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight")
            w1 = read_tensor(idx, f"{p}.feed_forward.w1.weight", f"{p}.mlp.gate_proj.weight")
            w3 = read_tensor(idx, f"{p}.feed_forward.w3.weight", f"{p}.mlp.up_proj.weight")
            w2 = read_tensor(idx, f"{p}.feed_forward.w2.weight", f"{p}.mlp.down_proj.weight")
            write_aligned(f, ffn_norm.astype(np.float32).tobytes())
            write_aligned(f, quantize_q4_0_bytes(w1))
            write_aligned(f, quantize_q4_0_bytes(w3))
            write_aligned(f, quantize_q4_0_bytes(w2))

    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Done: wrote {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
