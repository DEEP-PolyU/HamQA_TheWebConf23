"""Offline checks with synthetic inputs and a locally initialized tiny RoBERTa."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer

from HamQA import main
from modeling.modeling_hamqa import HamLayer
from preprocess import prepare
from utils.data import dataset, graph_data


def tiny_encoder(path):
    vocab = {s: i for i, s in enumerate(["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
                                         + sorted(ByteLevel.alphabet()))}
    RobertaTokenizer(vocab=vocab, merges=[]).save_pretrained(path)
    config = RobertaConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=24, max_position_embeddings=64)
    RobertaModel(config).save_pretrained(path)


def synthetic(directory):
    raw = []
    for split, count in (("train", 5), ("dev", 2), ("test", 2), ("blind", 1)):
        path = directory / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i in range(count):
                animal = ("bird", "fish")[i % 2]
                row = dict(id=f"{split}-{i}", question=dict(stem=f"Where is a {animal}?",
                           choices=[dict(label=k, text=t) for k, t in zip("ABCD", ["air", "sea", "soil", "space"])]))
                if split != "blind":
                    row["answerKey"] = "AB"[i % 2]
                if split == "blind":
                    row["question"]["stem"] += " This text exceeds the tiny encoder’s position limit." * 5
                print(json.dumps(row), file=f)
        raw.append(path)
    graph = directory / "kg.tsv"
    graph.write_text("AtLocation\tbird\tair\nAtLocation\tfish\tsea\nIsA\tsoil\tmatter\n"
                     "/a/id\t/r/IsA\t/c/en/space\t/c/en/region\t{}\n", encoding="utf-8")
    for path in raw:
        prepare(path, path.with_suffix(".ready"), conceptnet=graph)
    return raw


def check_graphs(tmp, example):
    legacy = tmp / "trusted.pk"
    # Duplicate coordinates and explicit zeros must not create extra graph edges.
    adjacency = coo_matrix(([True, True, False], ([2, 2, 1], [1, 1, 0])), shape=(34, 2))
    row = dict(adj=adjacency, concepts=np.array([11, 12]),
               qmask=np.array([True, False]), amask=np.array([False, True]), cid2score=None)
    with legacy.open("wb") as stream:
        pickle.dump([row] * 4, stream)
    prepare(example, tmp / "from-adj.jsonl", trusted_adj=legacy)
    loaded = dataset(tmp / "from-adj.jsonl", 32, require_labels=False)
    nodes, arcs = loaded[0]["graphs"][0]
    assert nodes == [3, 0, 1]
    assert len(arcs) == 6
    assert set(arcs) == {(1, 3, 2), (0, 0, 1), (0, 1, 2), (2, 22, 1), (1, 19, 0), (2, 20, 0)}
    assert loaded[0]["graphs"][0] == dataset(example.with_suffix(".ready"), 32, False)[0]["graphs"][0]
    assert graph_data(dict(node_types=[], edges=[]), 32) == ([3], [])
    g = dict(node_types=[0, 1, 2], edges=[[0, 2, 2], [2, 3, 1]])
    assert len(graph_data(g, 32)[1]) == 4 and len(graph_data(g, 33)[1]) == 8
    try:
        graph_data(dict(node_types=[0], edges=[[0, -1, 0]]), 32)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid relation accepted")
    x = torch.tensor([[2.], [1.], [3.]], requires_grad=True)
    links = torch.tensor([[1, 2, 2], [0, 0, 1]])
    weights = torch.tensor([[0.5], [0.25], [0.75]], requires_grad=True)
    out = HamLayer()(x, links, weights)
    torch.testing.assert_close(out, torch.tensor([[4.75], [3.75], [0.0]]))
    out.sum().backward()
    torch.testing.assert_close(weights.grad, torch.ones_like(weights))


def check():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    with TemporaryDirectory() as work:
        tmp = Path(work)
        raw = synthetic(tmp)
        check_graphs(tmp, raw[-1])
        tiny_encoder(tmp / "tiny")
        run = str(tmp / "run")
        result = main(["train", "--train", str(tmp / "train.ready"), "--dev", str(tmp / "dev.ready"),
                       "--test", str(tmp / "test.ready"), "--encoder", str(tmp / "tiny"),
                       "--epochs", "2", "--unfreeze-epoch", "1", "--batch-size", "3",
                       "--mini-batch", "2", "--run", run, "--local-only"])
        assert json.loads((tmp / "run/run.json").read_text())["args"]["max_length"] == 62
        assert result["total"] == result["labeled"] == 2
        again = main(["evaluate", "--input", str(tmp / "test.ready"), "--run", run,
                      "--predictions", str(tmp / "repeat.jsonl")])
        assert again == result
        assert (tmp / "repeat.jsonl").read_bytes() == (tmp / "run/test.jsonl").read_bytes()
        blind = main(["evaluate", "--input", str(tmp / "blind.ready"), "--run", run,
                      "--predictions", str(tmp / "blind-predictions.jsonl")])
        assert blind["accuracy"] is None and blind["labeled"] == 0
        assert len((tmp / "run/history.jsonl").read_text().splitlines()) == 2
    print("HamQA smoke test passed (synthetic CPU check only).")


if __name__ == "__main__":
    check()
