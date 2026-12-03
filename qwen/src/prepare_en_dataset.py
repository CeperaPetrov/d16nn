import argparse, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_multilingual_dataset import collect_from_source, load_qwen_tokenizer, write_docs

EN_SOURCES = [
    ("en_fineweb", "HuggingFaceFW/fineweb-edu", "sample-10BT", 0.65),
    ("en_wiki",    "wikimedia/wikipedia",       "20231101.en", 0.35),
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data")
    p.add_argument("--train-name", default="train_en_6m.txt")
    p.add_argument("--manifest-name", default="manifest_en_6m.json")
    p.add_argument("--train-tokens", type=int, default=6_000_000)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--skip-from-manifest", type=str, default=None)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    skip_map = {}
    if args.skip_from_manifest:
        prev = json.loads(Path(args.skip_from_manifest).read_text(encoding="utf-8"))
        skip_map = {k: int(v["next_skip_docs"]) for k, v in prev["sources"].items() if k in {"en_fineweb", "en_wiki"}}

    tok = load_qwen_tokenizer()
    rng = random.Random(args.seed)
    all_docs = []
    manifest = {"seed": args.seed, "target_train_tokens": args.train_tokens, "sources": {}, "files": {}}

    t0 = time.time()
    for key, repo, cfg, share in EN_SOURCES:
        res = collect_from_source(
            key=key, repo=repo, config=cfg, tokenizer=tok,
            train_target=int(round(args.train_tokens * share)),
            val_target=0,
            skip_docs=skip_map.get(key, 0),
        )
        all_docs.extend([txt for txt, _ in res["train_docs"]])
        manifest["sources"][key] = {
            "lang": "en", "repo": repo, "config": cfg,
            "train_tokens": res["train_tokens"],
            "train_docs": len(res["train_docs"]),
            "next_skip_docs": res["next_skip_docs"],
        }

    rng.shuffle(all_docs)
    train_path = out_dir / args.train_name
    n_bytes = write_docs(train_path, all_docs)
    manifest["files"][args.train_name] = {
        "docs": len(all_docs),
        "bytes": n_bytes,
        "approx_tokens": sum(s["train_tokens"] for s in manifest["sources"].values()),
    }
    manifest["elapsed_seconds"] = round(time.time() - t0, 1)
    (out_dir / args.manifest_name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nТ за {manifest['elapsed_seconds']} с: {train_path} | {n_bytes/1024/1024:.2f}  | ~{manifest['files'][args.train_name]['approx_tokens']:,} токенов")

if __name__ == "__main__":
    main()
