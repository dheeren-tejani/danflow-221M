"""Build a fixed tag vocabulary from tags.jsonl. Run once."""
import json, argparse, pathlib
from collections import Counter

def norm(t: str) -> str:
    return t.strip().lower().replace(" ", "_")

def main(tags_file, out_path, min_count=1):
    counter = Counter()
    with open(tags_file) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cap = r.get("caption", "").strip()
            if not cap:
                continue
            for t in cap.split(","):
                n = norm(t)
                if n:
                    counter[n] += 1

    raw_unique = len(counter)
    kept = [(t, c) for t, c in counter.items() if c >= min_count]
    kept.sort(key=lambda x: (-x[1], x[0]))       # freq desc, alpha tiebreak

    vocab = {"__pad__": 0, "__null__": 1}
    for t, _ in kept:
        vocab[t] = len(vocab)

    pathlib.Path(out_path).write_text(json.dumps(vocab, indent=2))
    print(f"raw unique tags    : {raw_unique:,}")
    print(f"kept (>= {min_count})  : {len(kept):,}")
    print(f"vocab size (w/ pad+null): {len(vocab):,}")
    print(f"top 5   : {[t for t,_ in kept[:5]]}")
    print(f"bottom 5: {[t for t,_ in kept[-5:]]}")
    print(f"✓ wrote {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags_file", required=True)
    ap.add_argument("--out",       required=True)
    ap.add_argument("--min_count", type=int, default=1)
    a = ap.parse_args()
    main(a.tags_file, a.out, a.min_count)