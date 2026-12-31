"""Offline retrieval benchmark. Never reads the application's session directory."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from _bootstrap import ensure_package_importable
from .history_cases import CASES, MESSAGES

ensure_package_importable()

from luna_industrial.engine.rag import SimpleRetriever, VectorIndex, _rrf_merge
from luna_industrial.industrial.session_search import SessionIndex, is_identifier
from luna_industrial.industrial.util import file_sha256, stable_hash


class MeanEncoder:
    """Local Chinese sentence encoder with attention-masked mean pooling on CPU."""

    def __init__(self, directory):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True, weights_only=True).eval()

    def encode(self, texts):
        import torch

        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=1).tolist()

    def encode_query(self, query):
        return self.encode([query])[0]


def prepare(folder):
    # Keep timestamps, tie breaks and snapshot identifiers stable across runs.
    items = list(MESSAGES.items())
    for i in range(0, len(items), 2):
        sid = f"ses_{i:010d}"
        data = dict(id=sid, name=f"记录 {i}", project_id="demo", owner="bench",
                    updated_at=f"2026-01-{i+1:02d}", messages=[
                        dict(role="assistant", content=text) for _, text in items[i:i+2]])
        (folder / f"{sid}.json").write_text(json.dumps(data), encoding="utf-8")
    index = SessionIndex(("demo", "bench"))
    index.sync(folder)
    return index


class Recall:
    def __init__(self, index, encoder=None):
        self.index = index
        self.keys = list(MESSAGES)
        self.texts = list(MESSAGES.values())
        self.bm25 = SimpleRetriever()
        self.bm25.add_documents(self.texts)
        self.vector = None
        if encoder is not None:
            self.vector = VectorIndex(encoder)
            self.vector.add(self.texts)

    def retrieve(self, query, mode, cutoff):
        hits = self.index.search(query, 50)
        literal = [int(h["session_id"][4:]) + h["number"] - 1 for h in hits if h["number"]]
        if mode == "literal" or literal or is_identifier(query):
            return [self.keys[i] for i in literal[:5]]
        lexical = [(i, s) for i, s in self.bm25.retrieve(query, 10) if s > 0]
        if mode == "bm25":
            return [self.keys[i] for i, _ in lexical[:5]]
        dense = [(i, s) for i, s in self.vector.search(query, 10) if s >= cutoff]
        if mode == "dense":
            return [self.keys[i] for i, _ in dense[:5]]
        allowed = {i for i, _ in dense}
        ranked = _rrf_merge([(i, s) for i, s in lexical if i in allowed], dense)
        return [self.keys[i] for i in ranked[:5]]


def metrics(rows):
    positive = [r for r in rows if r["expected"]]
    negative = [r for r in rows if not r["expected"]]
    returned = [r for r in rows if r["hits"]]
    wrong = sum(r["hits"][0] not in r["expected"] for r in returned)
    return {
        "queries": len(rows),
        "recall_at_5": round(mean(len(set(r["hits"]) & set(r["expected"])) / len(r["expected"])
                                  for r in positive), 4) if positive else None,
        "correct_first": sum(bool(r["hits"]) and r["hits"][0] in r["expected"] for r in positive),
        "wrong_first": wrong,
        "wrong_first_rate": round(wrong / len(returned), 4) if returned else None,
        "irrelevant_hits": sum(len(set(r["hits"]) - set(r["expected"])) for r in returned),
        "returned": len(returned),
        "false_recall": sum(bool(r["hits"]) for r in negative),
        "absent": len(negative),
        "mean_body_chars": round(mean(sum(len(MESSAGES[k]) for k in r["hits"]) for r in rows), 1),
    }


def measure(recall, mode, repeats, cutoff=0.0):
    rows, times = [], []
    for category, query, expected in CASES:
        hits = recall.retrieve(query, mode, cutoff)
        rows.append(dict(category=category, query=query, expected=expected, hits=hits))
    for _ in range(repeats):
        for _, query, _ in CASES:
            start = perf_counter()
            recall.retrieve(query, mode, cutoff)
            times.append((perf_counter() - start) * 1000)
    return dict(**metrics(rows), p95_ms=round(sorted(times)[math.ceil(.95 * len(times))-1], 3),
                groups={c: metrics([r for r in rows if r["category"] == c])
                        for c in sorted({r["category"] for r in rows})}, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local mean-pooling text2vec directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (args.model and not args.model.is_dir()):
        parser.error("Require positive repeats and an existing local model directory when specified")
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    report = dict(messages=len(MESSAGES), repeats=args.repeats, modes={},
                  dataset_hash=stable_hash([list(MESSAGES.items()), CASES]))
    if args.model:
        report["encoder"] = dict(pooling="mean", device="cpu", threads=4, files={
            p.name: file_sha256(p) for p in sorted(args.model.iterdir())
            if p.name in {"config.json", "pytorch_model.bin", "model.safetensors", "vocab.txt",
                          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"} and p.is_file()
        })
    with TemporaryDirectory() as tmp:
        index = prepare(Path(tmp))
        try:
            report["fts"] = index.fts
            start = perf_counter()
            encoder = MeanEncoder(args.model) if args.model else None
            recall = Recall(index, encoder)
            report["setup_ms"] = round((perf_counter() - start) * 1000, 2)
            modes = [("literal", 0), ("bm25", 0)]
            if encoder:
                modes += [("dense", .65), ("hybrid", .65), ("hybrid", .80)]
            for mode, cutoff in modes:
                label = mode if not cutoff else f"{mode}_{cutoff:.2f}"
                result = measure(recall, mode, args.repeats, cutoff)
                report["modes"][label] = result
                print(label, {k: v for k, v in result.items() if k not in ("groups", "cases")}, flush=True)
        finally:
            index.db.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
