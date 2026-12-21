"""One-command local Genesis training.

This is the local-first entry point: point it at a folder of text, choose a
model that fits the machine, and it tokenizes, trains, checkpoints and prints
the exact commands to chat with the result. No API keys, no rented GPU.

The G2 path requires explicit corpus/shard provenance, a declared training
split, explicit --no-sft or --sft-path + --sft-manifest, and an immutable
experiment manifest; execution remains blocked by the trusted-authorization
gate. Legacy demonstrations use the separately marked fixture path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from genesis_model.checkpoint import corpus_digest  # noqa: E402
from genesis_model.config import PRESETS, ModelConfig  # noqa: E402
from genesis_model.corpus import (  # noqa: E402
    corpus_manifest,
    document_sample,
    expand_paths,
    iter_documents,
)
from genesis_model.data import tokenize_to_shard  # noqa: E402
from genesis_model.g2_entrypoint import (  # noqa: E402
    G2AuthorizationError, dry_run_report, require_g2_training_authorization,
)
from genesis_model.tokenizer import Tokenizer  # noqa: E402
from genesis_model.sft_selection import (  # noqa: E402
    DEFAULT_EXPLICIT_SFT_WEIGHT, SFTValidationError, resolve_training_sft_selection,
)
from genesis_model.train import TrainConfig, train  # noqa: E402


def _corpus_digest(sources: list[dict]) -> str:
    """Identity of a document set: each file name plus its content digest.

    The directory is deliberately not part of it, because the same corpus
    reached through a different working directory is the same corpus. A folder
    that has gained or lost a document is not the same corpus, and that is the
    question a reused shard has to answer.
    """
    digest = hashlib.sha256()
    for source in sorted(sources, key=lambda item: Path(item["path"]).name):
        digest.update(Path(source["path"]).name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source["sha256"].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()

# Token budgets are ~20x parameters, capped where a local run would become a
# multi-week project. They are targets, not claims about quality.
TOKEN_BUDGETS = {
    "local_1m": 20_000_000,
    "local_3m": 60_000_000,
    "local_6m": 120_000_000,
    "local_15m": 300_000_000,
    "local_30m": 300_000_000,
}

def _write_training_data_manifest(path: Path, *, split_id: str, tokenizer_path: Path,
                                  shard_path: Path, token_count: int,
                                  sources: list[dict], excluded: list[Path]) -> None:
    """Write genesis-training-data-manifest/v1 for a verified shard."""
    shard_std_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    payload = {
        "schema": "genesis-training-data-manifest/v1",
        "split_id": split_id,
        "split_role": "train",
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "source_mode": "shard",
        "sources": sources,
        "shard": {
            "sha256": shard_std_sha,
            "corpus_digest": corpus_digest([shard_path]),
            "token_count": token_count,
        },
        "synthetic_components": [],
        "evaluation_hashes": [],
        "excluded_files": [str(x) for x in excluded],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

DEFAULT_BATCH = {
    "local_1m": 32,
    "local_3m": 32,
    "local_6m": 16,
    "local_15m": 8,
    "local_30m": 4,
}


def _learning_rate(preset: str) -> float:
    if preset == "local_30m":
        return 6e-4
    if preset == "local_15m":
        return 1e-3
    return 3e-3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", action="append", required=True,
                        help="file or folder; repeat for multiple roots")
    parser.add_argument("--exclude", action="append", default=[],
                        help="file name, glob or path fragment to keep out of the "
                             "corpus; repeatable. Use this to reserve a held-out "
                             "split that the model never sees.")
    parser.add_argument("--preset", choices=sorted(TOKEN_BUDGETS), default="local_6m")
    parser.add_argument("--tokens", type=int, default=0,
                        help="target training tokens; 0 uses the preset budget")
    parser.add_argument("--steps", type=int, default=0,
                        help="override the computed number of optimizer steps")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--vocab-size", type=int, default=0,
                        help="0 uses the preset vocabulary size")
    parser.add_argument("--tokenizer-chars", type=int, default=250_000)
    parser.add_argument("--out", default="runs/local")
    parser.add_argument("--dry-run", action="store_true",
                        help="read-only validation report; no tokenizer, shard, plan, checkpoint or output files")
    parser.add_argument("--training-split-id", default="train",
                        help="declared training split identity recorded in the data manifest")
    parser.add_argument("--experiment-manifest", default=None,
                        help="immutable genesis-experiment-manifest/v1 path for G2 consistency gate")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--no-sft", action="store_true",
                        help="explicit no-SFT training mode; cannot be combined with SFT options")
    parser.add_argument("--sft-path", action="append", default=[],
                        help="explicit training SFT JSONL (requires --sft-manifest); repeatable")
    parser.add_argument("--sft-manifest", default=None,
                        help="SHA-256 manifest for the explicitly selected SFT dataset")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse tokenizer.json and corpus.bin if present")
    parser.add_argument("--trust-shard", action="store_true",
                        help="allow reusing a corpus.bin that has no provenance "
                             "manifest; the plan records the shard as unverified")
    args = parser.parse_args()

    # Refuse normal G2 invocation before any output directory, tokenizer,
    # shard, manifest, checkpoint or optimizer work. Dry-run is read-only and
    # explicitly non-authorizing.
    if not args.dry_run:
        try:
            require_g2_training_authorization(
                "scripts/local_train.py",
                operation="local_train G2 data preparation/training",
                caller_approval=args.experiment_manifest,
            )
        except G2AuthorizationError as exc:
            raise SystemExit(f"G2 training refused before file preparation: {exc}") from exc

    started = time.time()
    try:
        sft_selection = resolve_training_sft_selection(
            no_sft=args.no_sft,
            sft_paths=args.sft_path,
            sft_manifest=args.sft_manifest,
            effective_weight=DEFAULT_EXPLICIT_SFT_WEIGHT,
            root=ROOT,
        )
    except SFTValidationError as exc:
        raise SystemExit(f"SFT selection error: {exc}") from exc
    sft_paths = [entry["path"] for entry in sft_selection["paths"]] or None
    effective_sft_weight = float(sft_selection["effective_weight"])
    corpus = expand_paths(args.corpus)

    def _excluded(path: Path) -> bool:
        """A path is excluded when it matches a name, glob or path fragment."""
        import fnmatch

        text = str(path).replace("\\", "/")
        for pattern in args.exclude:
            normalised = pattern.replace("\\", "/")
            if fnmatch.fnmatch(path.name, normalised):
                return True
            if fnmatch.fnmatch(text, normalised) or normalised in text:
                return True
        return False

    excluded = [p for p in corpus if _excluded(p)]
    corpus = [p for p in corpus if not _excluded(p)]
    if not corpus:
        raise SystemExit("every corpus file was excluded")
    if excluded:
        print(f"corpus: excluding {len(excluded)} held-out file(s):", flush=True)
        for path in excluded:
            print(f"  - {path}", flush=True)

    if args.dry_run:
        report = dry_run_report(
            "scripts/local_train.py",
            corpus_files=[str(path) for path in corpus],
            corpus_bytes=sum(path.stat().st_size for path in corpus),
            training_split_id=args.training_split_id,
            sft_selection=sft_selection,
            output_path=str(Path(args.out)),
            experiment_manifest_path=args.experiment_manifest,
        )
        print(json.dumps(report, indent=2), flush=True)
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out / "tokenizer.json"
    shard_path = out / "corpus.bin"
    shard_manifest_path = out / "shard_manifest.json"
    preset = PRESETS[args.preset]
    vocab_size = args.vocab_size or preset.vocab_size

    if tokenizer_path.exists() and (args.reuse or args.resume):
        tokenizer = Tokenizer.load(tokenizer_path)
    elif args.resume:
        # The checkpoint is the authority on the tokenizer. Recover it rather
        # than training a different vocabulary against an existing shard.
        from genesis_model.checkpoint import load_checkpoint

        _, tokenizer, _ = load_checkpoint(args.resume, map_location="cpu")
        tokenizer.save(tokenizer_path)
    else:
        sample = document_sample(corpus, max_chars=args.tokenizer_chars)
        if not sample:
            raise SystemExit("no documents found")
        chars = sum(len(document) for document in sample)
        print(f"tokenizer: training on {chars:,} characters...", flush=True)
        tokenizer = Tokenizer.train(sample, vocab_size=vocab_size, verbose=True)
        tokenizer.save(tokenizer_path)
    print(f"tokenizer: vocab={tokenizer.vocab_size} -> {tokenizer_path}", flush=True)

    if shard_path.exists() and (args.reuse or args.resume):
        token_count = shard_path.stat().st_size // 4
        current_sources = corpus_manifest(corpus)
        current_digest = _corpus_digest(current_sources)
        recorded: dict | None = None
        if shard_manifest_path.exists():
            recorded = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
        if recorded is None:
            if not args.trust_shard:
                raise SystemExit(
                    f"{shard_path} exists but has no provenance manifest, so it "
                    "cannot be shown to contain this corpus. Re-run without "
                    "--reuse/--resume to rebuild it, or pass --trust-shard to "
                    "reuse it and have the plan record it as unverified."
                )
            shard_provenance = "unverified"
            print(
                f"shard: reusing {shard_path} ({token_count:,} tokens) with NO "
                "provenance manifest; the plan will say so",
                flush=True,
            )
        elif recorded.get("corpus_digest") != current_digest:
            recorded_names = {
                Path(source["path"]).name for source in recorded.get("sources", [])
            }
            current_names = {path.name for path in corpus}
            added = sorted(current_names - recorded_names)
            removed = sorted(recorded_names - current_names)
            raise SystemExit(
                f"{shard_path} was built from a different corpus.\n"
                f"  added since:   {added or 'none'}\n"
                f"  gone since:    {removed or 'none'}\n"
                "Re-run without --reuse/--resume to tokenize the current corpus. "
                "Refusing to train on a shard that does not match the corpus "
                "the plan would describe."
            )
        else:
            current_tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
            if recorded.get("tokenizer_sha256") != current_tokenizer_sha:
                raise SystemExit(
                    f"{shard_path} was tokenized with a different tokenizer.json.\n"
                    f"  shard:     {recorded.get('tokenizer_sha256')}\n"
                    f"  on disk:   {current_tokenizer_sha}\n"
                    "The two do not have to agree to be useful, but this run cannot "
                    "prove they do. Re-run without --reuse/--resume."
                )
            shard_provenance = "verified"
            # Keep the verified shard's new-format data manifest current.
            # The old corpus_digest/tokenizer checks above remain required.
            _write_training_data_manifest(
                shard_manifest_path, split_id=args.training_split_id,
                tokenizer_path=tokenizer_path, shard_path=shard_path,
                token_count=token_count, sources=current_sources, excluded=excluded,
            )
            print(f"shard: reusing {shard_path} ({token_count:,} tokens), corpus verified", flush=True)
    else:
        print(f"shard: tokenizing {len(corpus)} files...", flush=True)
        token_count = tokenize_to_shard(
            iter_documents(corpus), tokenizer, shard_path, dtype="uint32"
        )
        print(f"shard: {token_count:,} tokens -> {shard_path}", flush=True)
        current_sources = corpus_manifest(corpus)
        _write_training_data_manifest(
            shard_manifest_path, split_id=args.training_split_id,
            tokenizer_path=tokenizer_path, shard_path=shard_path,
            token_count=token_count, sources=current_sources, excluded=excluded,
        )
        shard_provenance = "written"

    seq_len = args.seq_len or preset.max_seq_len
    if token_count < seq_len + 1:
        raise SystemExit(
            f"corpus has {token_count} tokens but seq_len={seq_len}; "
            "add more text or use a smaller --seq-len"
        )
    batch_size = args.batch_size or DEFAULT_BATCH[args.preset]
    max_batch = max(1, token_count // seq_len)
    if batch_size > max_batch:
        print(f"batch: reducing {batch_size} -> {max_batch} for this corpus size", flush=True)
        batch_size = max_batch
    target_tokens = args.tokens or TOKEN_BUDGETS[args.preset]
    tokens_per_step = batch_size * seq_len * args.grad_accum
    steps = args.steps or max(1, target_tokens // tokens_per_step)
    model = ModelConfig.from_dict({**preset.to_dict(), "max_seq_len": max(seq_len, preset.max_seq_len)})

    config = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        lr=args.lr or _learning_rate(args.preset),
        warmup_steps=max(1, min(200, steps // 100)),
        grad_accum=args.grad_accum,
        log_every=max(1, min(20, steps // 20 or 1)),
        save_every=max(50, steps // 20),
        max_seconds=args.max_minutes * 60.0,
        out_dir=str(out),
        device=args.device,
        sft_weight=effective_sft_weight,
        vision_weight=0.0,
        shard_path=str(shard_path),
        tokenizer_path=str(tokenizer_path),
        model=model,
        sft_manifest_path=sft_selection.get("manifest"),
        training_mode="g2",
        data_manifest_path=str(shard_manifest_path),
        training_split_id=args.training_split_id,
        allow_synthetic_vision_captions=False,
        experiment_manifest_path=args.experiment_manifest,
        notes=f"local-first run: {args.preset}",
    )

    shard_file_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    plan = {
        "schema": "genesis-training-plan/v2",
        "preset": args.preset,
        "d_model": preset.d_model,
        # Provenance binding fields consumed by eval_integrity:
        # checkpoint_corpus_sha256 mirrors CheckpointMeta.corpus_sha256
        # (corpus_digest of the token shard); the exact plan file hash is
        # recorded in CheckpointMeta.training_plan_sha256 after writing.
        "corpus_digest": _corpus_digest(current_sources),
        "checkpoint_corpus_sha256": corpus_digest([shard_path]),
        "shard_sha256": shard_file_sha,
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "shard_manifest_sha256": (
            hashlib.sha256(shard_manifest_path.read_bytes()).hexdigest()
            if shard_manifest_path.exists() else None
        ),
        # These describe the SHARD, because corpus_tokens describes the shard.
        # The old version re-enumerated the corpus folder here, so a run that
        # reused an older shard wrote a plan claiming a corpus it had never
        # tokenized (2026-10-25: a plan claiming 59 files and 43 MB, against a
        # shard holding 13 files and 12.5 MB).
        "corpus_files": len(current_sources),
        "corpus_bytes": sum(source["bytes"] for source in current_sources),
        "corpus_tokens": token_count,
        "shard_provenance": shard_provenance,
        "target_tokens": target_tokens,
        "tokens_per_step": tokens_per_step,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum": args.grad_accum,
        "device": args.device,
        "vocab_size": tokenizer.vocab_size,
        "sft": sft_selection["mode"] == "explicit",
        "sft_selection": sft_selection,
        "effective_sft_weight": effective_sft_weight,
        "training_mode": "g2",
        "training_split_id": args.training_split_id,
        "data_manifest": str(shard_manifest_path),
        "data_manifest_sha256": (
            hashlib.sha256(shard_manifest_path.read_bytes()).hexdigest()
            if shard_manifest_path.exists() else None
        ),
        "excluded_files": [str(path) for path in excluded],
        "sources": current_sources,
    }
    plan_path = out / "local_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    config.training_plan_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    print(json.dumps({k: plan[k] for k in (
        "preset", "corpus_bytes", "corpus_tokens", "target_tokens",
        "tokens_per_step", "steps", "batch_size", "seq_len", "device", "vocab_size",
    )}, indent=2), flush=True)

    manifest = train(
        config, sft_paths=sft_paths, sft_manifest=sft_selection.get("manifest"),
        resume_from=args.resume,
    )
    summary = {
        "checkpoint": manifest["checkpoint"],
        "parameters": manifest["parameters"],
        "steps": manifest["steps"],
        "tokens_seen": manifest["tokens_seen"],
        "device": manifest["device"],
        "device_name": manifest["device_name"],
        "peak_vram_mb": manifest["peak_vram_mb"],
        "duration_s": manifest["duration_s"],
        "timed_out": manifest["timed_out"],
        "last_loss": (manifest["history"][-1]["text_ce"] if manifest["history"] else None),
        "tok_s": (manifest["history"][-1].get("tok_s") if manifest["history"] else None),
        "checkpoint_command": (
            f"python -m genesis_model.cli chat --checkpoint \"{manifest['checkpoint']}\" --device {args.device}"
        ),
        "eval_command": (
            f"python -m genesis_model.cli eval --checkpoint \"{manifest['checkpoint']}\""
        ),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if manifest["timed_out"]:
        print("time limit reached; re-run the same command with --resume "
              f"\"{manifest['checkpoint']}\"", flush=True)
    print(f"wall time: {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
