"""Validated, choice-aligned inputs and compact sparse graph collation."""
import json
from pathlib import Path
import torch

RELATIONS = (
    "antonym", "atlocation", "capableof", "causes", "createdby", "isa",
    "desires", "hassubevent", "partof", "hascontext", "hasproperty",
    "madeof", "notcapableof", "notdesires", "receivesaction", "relatedto", "usedfor",
)


def rows(path):
    seen = set()
    with Path(path).open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                qid = str(row["id"])
                choices = row["question"]["choices"]
                keys = [str(c["label"]) for c in choices]
                if not qid or qid in seen:
                    raise ValueError(f"duplicate or empty ID {qid}")
                if len(keys) < 2 or len(set(keys)) != len(keys):
                    raise ValueError("expected at least two unique choice labels")
                if not row["question"]["stem"].strip() or any(not c["text"].strip() for c in choices):
                    raise ValueError("missing question or answer text")
                if row.get("answerKey") is not None and str(row["answerKey"]) not in keys:
                    raise ValueError("answerKey is not a choice label")
                seen.add(qid)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"{path}:{i}: {error}") from error
            yield row
    if not seen:
        raise ValueError(f"{path} contains no questions")


def graph_data(graph, max_nodes):
    """Return a single upstream graph, reserving node 0 for context."""
    kinds, edges = graph["node_types"], graph["edges"]
    if any(type(t) is not int or t not in (0, 1, 2) for t in kinds):
        raise ValueError("node_types must contain 0 (question), 1 (answer) or 2 (other)")
    keep = [i for i, t in enumerate(kinds) if max_nodes > 32 or t != 2][:max_nodes-1]
    mapping = {old: i + 1 for i, old in enumerate(keep)}
    nodes = [3] + [kinds[i] for i in keep]
    arcs = []
    for h, rel, t in edges:
        if (not all(type(n) is int for n in (h, rel, t)) or not 0 <= rel < len(RELATIONS)
                or not 0 <= h < len(kinds) or not 0 <= t < len(kinds)):
            raise ValueError("bad edge, expected [source, relation in 0..16, target]")
        if h in mapping and t in mapping:
            arcs.append((mapping[h], rel + 2, mapping[t]))
    arcs.extend((0, kind, i) for i, kind in enumerate(nodes) if kind < 2)
    return nodes, arcs + [(t, r + 19, h) for h, r, t in arcs]


def dataset(path, max_nodes, require_labels=True):
    examples = []
    for row in rows(path):
        qid = str(row["id"])
        choices = row["question"]["choices"]
        if len(choices) != len(row.get("graphs", [])):
            raise ValueError(f"{qid}: expected one graph per answer in choice order")
        if examples and len(choices) != len(examples[0]["keys"]):
            raise ValueError(f"{qid}: unequal choice counts within a split")
        if require_labels and row.get("answerKey") is None:
            raise ValueError(f"{qid}: training and validation require labels")
        keys = [str(c["label"]) for c in choices]
        label = keys.index(str(row["answerKey"])) if row.get("answerKey") is not None else -1
        context = " ".join(x for x in (row.get("fact1"), row.get("para"), row["question"]["stem"]) if x)
        try:
            graphs = [graph_data(g, max_nodes) for g in row["graphs"]]
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{qid}: invalid graph: {error}") from error
        examples.append(dict(qid=qid, keys=keys, label=label, context=context,
                             answers=[" " + c["text"] for c in choices], graphs=graphs))
    return examples


def collate(batch, tokenizer, max_len, device):
    n = len(batch[0]["keys"])
    texts, answers, kinds, arcs, roots = [], [], [], [], []
    for item in batch:
        texts.extend([item["context"]] * n)
        answers.extend(item["answers"])
        for nodes, edges in item["graphs"]:
            start = len(kinds)
            roots.append(start)
            arcs.extend((h + start, r, t + start) for h, r, t in edges)
            kinds.extend(nodes)
    tokens = tokenizer(texts, text_pair=answers, truncation=True, max_length=max_len,
                       padding=True, return_tensors="pt")
    tokens = {k: v.to(device) for k, v in tokens.items()
              if k in {"input_ids", "attention_mask", "token_type_ids"}}
    def indices(items):
        return torch.tensor(items, dtype=torch.long, device=device)
    h, r, t = indices(arcs).reshape(-1, 3).T
    graph = (torch.stack([h, t]), r, indices(kinds), indices(roots))
    return (tokens, graph, n), indices([ex["label"] for ex in batch])
