"""Build choice-aligned JSONL from raw ConceptNet or trusted upstream adjacencies."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import pickle
import re
from urllib.parse import unquote
from utils.data import rows, RELATIONS

# Original HamQA utils/conceptnet.py grouping and direction.
GROUPS = (
    "atlocation/locatednear", "capableof", "causes/causesdesire/*motivatedbygoal",
    "createdby", "desires", "antonym/distinctfrom", "hascontext", "hasproperty",
    "hassubevent/hasfirstsubevent/haslastsubevent/hasprerequisite/entails/mannerof",
    "isa/instanceof/definedas", "madeof", "notcapableof", "notdesires",
    "partof/*hasa", "relatedto/similarto/synonym", "usedfor", "receivesaction",
)
MAPPING = {r.lstrip("*"): (RELATIONS.index(group.split("/")[0]), r.startswith("*"))
           for group in GROUPS for r in group.split("/")}
STOP = set("a an and are as at be by for from he her his how in is it its of on or she the "
           "that this to was were what when where which who with would".split())


def phrases(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {"_".join(words[start:start+n]) for n in (1, 2, 3)
            for start in range(len(words) - n + 1)
            if words[start] not in STOP and words[start+n-1] not in STOP}


def triples(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            parts = line.rstrip("\n").split("\t", 4)
            if not line.strip() or line.startswith("#"):
                continue
            if len(parts) >= 4 and parts[1].startswith("/r/"):
                rel, h, t = parts[1:4]
                if not (h.startswith("/c/en/") and t.startswith("/c/en/")):
                    continue
                h, t = unquote(h.split("/")[3]), unquote(t.split("/")[3])
                rel = rel[3:]
            elif len(parts) in (3, 4):
                rel, h, t = parts[:3]
            else:
                raise ValueError(f"{path}:{i}: expected ConceptNet or relation<TAB>head<TAB>tail")
            h, t = (s.strip().lower().replace(" ", "_") for s in (h, t))
            if rel.lower() in MAPPING and h and t and h != t:
                rid, reverse = MAPPING[rel.lower()]
                yield (t, rid, h) if reverse else (h, rid, t)


def build_graphs(records, path, bridges):
    # Bound memory to the neighbourhood of terms occurring in the questions.
    vocab = set()
    for row in records:
        vocab.update(phrases(row["question"]["stem"]))
        for c in row["question"]["choices"]:
            vocab.update(phrases(c["text"]))
    neighbors = defaultdict(set)
    links = defaultdict(set)
    for h, rel, t in triples(path):
        if h not in vocab and t not in vocab:
            continue
        if h in vocab:
            neighbors[h].add(t)
            if bridges or t in vocab:
                links[h].add((h, rel, t))
        if t in vocab:
            neighbors[t].add(h)
            if bridges or h in vocab:
                links[t].add((h, rel, t))
    if not neighbors:
        raise ValueError("No matching concepts. Check English terms and relation names.")
    for row in records:
        q = phrases(row["question"]["stem"]) & neighbors.keys()
        for choice in row["question"]["choices"]:
            a = phrases(choice["text"]) & neighbors.keys()
            extra = []
            if bridges and q and a:
                q_neigh = set().union(*(neighbors[h] for h in q))
                a_neigh = set().union(*(neighbors[h] for h in a))
                extra = sorted((q_neigh & a_neigh) - (q | a))[:bridges]
            concepts = sorted(q - a) + sorted(a) + extra
            idx = {c: i for i, c in enumerate(concepts)}
            arcs = {(idx[h], rel, idx[t]) for c in q | a for h, rel, t in links[c]
                    if h in idx and t in idx}
            yield {"node_types": [0] * len(q - a) + [1] * len(a) + [2] * len(extra),
                   "edges": sorted(arcs)}


def legacy(path):
    # Called only by the explicit --trusted-adj option. Never auto-open pickle.
    with path.open("rb") as f:
        while f.peek(1):
            part = pickle.load(f)
            for g in ([part] if isinstance(part, dict) else part):
                # A sparse matrix can store explicit zeros and repeated coordinates.
                # Each nonzero coordinate represents one relation in this graph.
                matrix = g["adj"].tocoo(copy=True)
                matrix.sum_duplicates()
                matrix.eliminate_zeros()
                n = len(g["concepts"])
                if (matrix.shape != (17 * n, n)
                        or len(g["qmask"]) != n or len(g["amask"]) != n):
                    raise ValueError("Expected 17 relations and one pair of masks per concept")
                yield {"node_types": [1 if a else 0 if q else 2
                                      for q, a in zip(g["qmask"], g["amask"])],
                       "edges": [[int(i) % n, int(i) // n, int(j)]
                                 for i, j in zip(matrix.row, matrix.col)]}


def prepare(statements, output, *, conceptnet=None, trusted_adj=None, bridges=0):
    if (conceptnet is None) == (trusted_adj is None) or bridges < 0:
        raise ValueError("Choose one graph source and use a non-negative bridge count")
    if trusted_adj is not None and bridges:
        raise ValueError("--bridges applies only to raw ConceptNet")
    records = list(rows(statements))
    graphs = legacy(trusted_adj) if trusted_adj else build_graphs(records, conceptnet, bridges)
    n_choices = n_grounded = n_edges = 0
    for row in records:
        row["graphs"] = []
        for choice in row["question"]["choices"]:
            g = next(graphs, None)
            if g is None:
                raise ValueError(f"Too few graphs at question {row['id']}, choice {choice['label']}")
            row["graphs"].append(g)
            n_choices += 1
            n_grounded += (0 in g["node_types"] and 1 in g["node_types"])
            n_edges += bool(g["edges"])
    if next(graphs, None) is not None:
        raise ValueError("Too many graphs. Check split and choice order.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as f:
        for row in records:
            print(json.dumps(row, separators=(",", ":"), ensure_ascii=False), file=f)
    print(json.dumps(dict(output=str(output), questions=len(records), choices=n_choices,
                          choices_with_question_and_answer_nodes=n_grounded,
                          choices_with_KG_edge=n_edges)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statements", type=Path, required=True, help="OpenBookQA or CommonsenseQA JSONL")
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl path")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--conceptnet", type=Path, help="ConceptNet assertions or English relation/head/tail TSV, optionally gzipped")
    group.add_argument("--trusted-adj", type=Path, help="Only trusted upstream graph .pk files. Pickle can execute code.")
    parser.add_argument("--bridges", type=int, default=0, help="Include up to N common neighbours (use --max-nodes >32 at training)")
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == "__main__":
    main()
