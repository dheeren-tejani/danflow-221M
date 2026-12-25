"""
build_tag_init.py
=================
Initialize each tag embedding in (V, 768) using:
  - 'siglip2' : google/siglip2-base-patch16-224 (SOTA 768d visual-text alignment)
  - 'qwen3'   : Qwen/Qwen3-Embedding-0.6B (Matryoshka 768d anime/tag lore alignment)
  - 'hybrid'  : Whitened SVD-768 fusion of SigLIP2 (768d) + Qwen3 (1024d) [Recommended]
"""
import gc, json, argparse, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, Siglip2TextModel


def clean(tag: str) -> str:
    return tag.replace("_", " ").replace("\\(", "(").replace("\\)", ")").strip()


@torch.no_grad()
def embed_siglip2(texts, device, model_id="google/siglip2-base-patch16-224", batch=256):
    print(f"Loading SigLIP 2 ({model_id})...")
    tok = AutoTokenizer.from_pretrained(model_id)
    enc = Siglip2TextModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    outs = []
    # SigLIP 2 was trained with lowercase text, max_length=64 padding, and NO attention_mask
    prompted = [t.lower() if t else "" for t in texts]
    for i in range(0, len(prompted), batch):
        inp = tok(
            prompted[i:i + batch],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        out = enc(input_ids=inp.input_ids).pooler_output.float().cpu()
        outs.append(F.normalize(out, dim=-1))
        if (i // batch) % 20 == 0:
            print(f"  [SigLIP2] {min(i + batch, len(texts)):,}/{len(texts):,}")

    del enc, tok
    torch.cuda.empty_cache(); gc.collect()
    return torch.cat(outs, dim=0)  # (N, 768)


@torch.no_grad()
def embed_qwen3(texts, device, model_id="Qwen/Qwen3-Embedding-0.6B", batch=128):
    print(f"Loading Qwen3 Embedding ({model_id})...")
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    enc = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    outs = []
    # Short visual instruction anchors single-word Danbooru tags in visual/anime space
    prompted = [
        f"Instruct: Represent this anime visual tag for image generation\nQuery: {t}"
        if t else ""
        for t in texts
    ]
    for i in range(0, len(prompted), batch):
        inp = tok(
            prompted[i:i + batch],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(device)
        last_hidden = enc(**inp).last_hidden_state
        # Left-padding means the EOS/last token is always index -1
        pooled = last_hidden[:, -1].float().cpu()
        outs.append(F.normalize(pooled, dim=-1))
        if (i // batch) % 20 == 0:
            print(f"  [Qwen3]   {min(i + batch, len(texts)):,}/{len(texts):,}")

    del enc, tok
    torch.cuda.empty_cache(); gc.collect()
    return torch.cat(outs, dim=0)  # (N, 1024)


def standardize(E: torch.Tensor) -> torch.Tensor:
    mu = E.mean(dim=0, keepdim=True)
    centered = E - mu
    return centered / centered.std().clamp(min=1e-6)


@torch.no_grad()
def main(vocab_path, out_path, mode="hybrid", out_dim=768):
    vocab = json.load(open(vocab_path))
    assert vocab["__pad__"] == 0 and vocab["__null__"] == 1
    id_to_tag = {v: k for k, v in vocab.items()}
    V = len(vocab)
    print(f"Vocab size: {V:,} tags | Mode: {mode}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Index 0 in all_texts is the empty string "" for __null__ (id 1); indices 1..V-1 are real tags (ids 2..V-1)
    all_texts = [""] + [clean(id_to_tag[i]) for i in range(2, V)]

    if mode == "siglip2":
        E_all = embed_siglip2(all_texts, device)
        E_real, E_null = E_all[1:], E_all[:1]
        mu = E_real.mean(0, keepdim=True)
        std = (E_real - mu).std()
        table = torch.zeros(V, out_dim, dtype=torch.float32)
        table[2:] = (E_real - mu) / std
        table[1]  = ((E_null - mu) / std)[0]

    elif mode == "qwen3":
        E_all = embed_qwen3(all_texts, device)[:, :out_dim]  # Matryoshka slice to 768d
        E_real, E_null = E_all[1:], E_all[:1]
        mu = E_real.mean(0, keepdim=True)
        std = (E_real - mu).std()
        table = torch.zeros(V, out_dim, dtype=torch.float32)
        table[2:] = (E_real - mu) / std
        table[1]  = ((E_null - mu) / std)[0]

    elif mode == "hybrid":
        E_sig = standardize(embed_siglip2(all_texts, device))   # (V-1, 768)
        E_qwn = standardize(embed_qwen3(all_texts, device))     # (V-1, 1024)

        # Equal-energy concatenation: normalize each block by sqrt(D) so neither dominates
        E_cat = torch.cat([
            E_sig / (E_sig.shape[1] ** 0.5),
            E_qwn / (E_qwn.shape[1] ** 0.5),
        ], dim=1)  # (V-1, 1792)

        # Fit PCA/SVD on real tags (indices 1:) and project both real + null into top 768 dims
        mu_cat = E_cat[1:].mean(dim=0, keepdim=True)
        E_centered = E_cat - mu_cat
        print(f"Computing SVD projection {tuple(E_centered.shape)} -> ({V}, {out_dim})...")
        _, _, Vh = torch.linalg.svd(E_centered[1:], full_matrices=False)
        proj = E_centered @ Vh[:out_dim].T  # (V-1, 768)

        # Rescale so overall per-element std across real tags is ~1.0
        scale = proj[1:].std()
        table = torch.zeros(V, out_dim, dtype=torch.float32)
        table[2:] = proj[1:] / scale
        table[1]  = proj[0]  / scale

    # Diagnostics
    perm = torch.randperm(V - 2)[:1000]
    ctr = F.normalize(table[2:][perm], dim=-1)
    off = ~torch.eye(len(perm), dtype=torch.bool)
    print(f"\n📊 Diagnostics ({mode}):")
    print(f"  mean pairwise cos (centered): {(ctr @ ctr.T)[off].mean():.4f}  (want ~0.000)")
    print(f"  per-dim std across vocab    : {table[2:].std(0).mean():.4f}  (want ~1.000)")
    for a, b in [("blue_eyes", "red_eyes"), ("pleated_skirt", "skirt"), ("blue_eyes", "1girl")]:
        if a in vocab and b in vocab:
            c = F.cosine_similarity(table[vocab[a]], table[vocab[b]], dim=0).item()
            print(f"  cos({a:<14}, {b:<10}) = {c:+.4f}")

    torch.save({"emb": table, "dim": out_dim, "mode": mode}, out_path)
    print(f"✓ saved {out_path}  shape={tuple(table.shape)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out",   required=True)
    ap.add_argument("--mode",  default="hybrid", choices=["hybrid", "siglip2", "qwen3"])
    a = ap.parse_args()
    main(a.vocab, a.out, a.mode)