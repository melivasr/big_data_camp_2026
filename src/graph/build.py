"""Build, inspect and clean a small knowledge graph from (subject, relation, object) facts.

Used by the warm-up notebook (rounds 3 and 4). Every function returns plain
Python data so it can be printed and checked by hand.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from itertools import combinations

import networkx as nx

Triple = tuple[str, str, str]

STOPWORDS = {"the", "a", "an"}

# Small offline fallback for when WordNet (nltk) is not available on the node.
FALLBACK_SYNONYMS: dict[str, set[str]] = {
    "volcano": {"volcan", "volcán"},
    "mountain": {"peak", "mount"},
    "car": {"automobile", "auto"},
}


# --------------------------------------------------------------------------- #
# Round 3: build and check the graph
# --------------------------------------------------------------------------- #
def build_graph(facts: Iterable[Triple]) -> nx.DiGraph:
    """Build a directed graph with one node per name and the relation on each edge.

    If two facts join the same two nodes in the same direction they share one
    edge, and the edge keeps both relations in ``relations``.
    """
    graph = nx.DiGraph()
    for subject, relation, obj in facts:
        if graph.has_edge(subject, obj):
            graph[subject][obj]["relations"].append(relation)
        else:
            graph.add_edge(subject, obj, relations=[relation])
    for _, _, data in graph.edges(data=True):
        data["label"] = "; ".join(data["relations"])
    return graph


def graph_summary(graph: nx.DiGraph, n_facts: int | None = None) -> dict[str, int]:
    """Return node, edge and self-loop counts, plus the number of facts if given."""
    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "self_loops": nx.number_of_selfloops(graph),
    }
    if n_facts is not None:
        summary["facts"] = n_facts
        summary["facts_sharing_an_edge"] = n_facts - summary["edges"]
    return summary


def shared_edges(graph: nx.DiGraph) -> list[tuple[str, str, list[str]]]:
    """Edges that carry more than one fact (the reason facts != edges)."""
    return [
        (u, v, d["relations"])
        for u, v, d in graph.edges(data=True)
        if len(d["relations"]) > 1
    ]


def facts_not_in_text(facts: Iterable[Triple], text: str) -> list[tuple[Triple, str]]:
    """Facts whose subject or object does not appear in the text (case-insensitive)."""
    lowered = text.lower()
    missing = []
    for fact in facts:
        for part in (fact[0], fact[2]):
            if part.lower() not in lowered:
                missing.append((fact, part))
    return missing


def draw_graph(graph: nx.DiGraph, ax=None, title: str | None = None, seed: int = 42):
    """Draw the graph with the relation as the label on each arrow."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(graph, seed=seed, k=1.2)
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color="#dff0f7", edgecolors="#0b7fab", node_size=1800
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8)
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        arrows=True,
        arrowsize=15,
        node_size=1800,
        edge_color="#14283f",
    )
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        ax=ax,
        font_size=7,
        font_color="#c25a00",
        edge_labels=nx.get_edge_attributes(graph, "label"),
    )
    if title:
        ax.set_title(title)
    ax.axis("off")
    return ax


# --------------------------------------------------------------------------- #
# Round 4a: find names that mean the same (report only, never merge here)
# --------------------------------------------------------------------------- #
def _lemmatizer():
    """Return a WordNet lemmatizer, or None if nltk or its data is missing."""
    try:
        from nltk.corpus import wordnet
        from nltk.stem import WordNetLemmatizer

        wordnet.synsets("volcano")  # raises LookupError if the data is missing
        return WordNetLemmatizer()
    except (ImportError, LookupError):
        return None


def _singular(word: str, lemmatizer) -> str:
    if lemmatizer is not None:
        return lemmatizer.lemmatize(word)
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalize(name: str, lemmatizer=None) -> str:
    """Lowercase, remove articles and punctuation, and use the singular form."""
    words = re.findall(r"[\wáéíóúñü]+", name.lower())
    return " ".join(_singular(w, lemmatizer) for w in words if w not in STOPWORDS)


def wordnet_synonyms(word: str) -> set[str]:
    """Synonyms of a word from WordNet, or from the small offline list."""
    try:
        from nltk.corpus import wordnet

        return {
            lemma.name().replace("_", " ").lower()
            for synset in wordnet.synsets(word)
            for lemma in synset.lemmas()
        } - {word}
    except (ImportError, LookupError):
        synonyms = set(FALLBACK_SYNONYMS.get(word, set()))
        synonyms |= {key for key, values in FALLBACK_SYNONYMS.items() if word in values}
        return synonyms


def find_same_name_candidates(graph: nx.DiGraph) -> list[tuple[str, str, str]]:
    """Return (node A, node B, reason) for pairs that may name the same thing.

    Rules, from strongest to weakest:
    1. same name after lowercase, removing "the" and using the singular form;
    2. one name is the other one with words added (``Arenal`` / ``Arenal Volcano``);
    3. single-word names that are synonyms.
    """
    lemmatizer = _lemmatizer()
    norm = {node: normalize(node, lemmatizer) for node in graph.nodes}
    candidates = []
    for a, b in combinations(sorted(graph.nodes, key=str.lower), 2):
        na, nb = norm[a], norm[b]
        if not na or not nb:
            continue
        if na == nb:
            candidates.append((a, b, f'same after cleaning: "{na}"'))
            continue
        wa, wb = na.split(), nb.split()
        short, long_ = (wa, wb) if len(wa) < len(wb) else (wb, wa)
        if long_[: len(short)] == short or long_[-len(short) :] == short:
            candidates.append(
                (a, b, f'"{" ".join(short)}" is part of "{" ".join(long_)}"')
            )
            continue
        if len(wa) == 1 and len(wb) == 1 and nb in wordnet_synonyms(na):
            candidates.append((a, b, f'synonyms: "{na}" / "{nb}"'))
    return candidates


def format_table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> str:
    """Plain-text table, so the notebook needs no pandas."""
    widths = [
        max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=False)
    ]
    line = " | ".join(f"{{:<{w}}}" for w in widths)
    out = [line.format(*headers), "-+-".join("-" * w for w in widths)]
    out += [line.format(*map(str, row)) for row in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Round 4b: merge only the pairs a person approved
# --------------------------------------------------------------------------- #
def merge_nodes(
    graph: nx.DiGraph, approved: Iterable[tuple[str, str]]
) -> tuple[nx.DiGraph, dict]:
    """Merge each approved ``(keep, drop)`` pair into ``keep`` and return a new graph.

    The report says how many nodes and edges there were before and after, which
    edges were combined, and which self-loops the merge created.
    """
    mapping: dict[str, str] = {}
    for keep, drop in approved:
        if keep not in graph or drop not in graph:
            raise KeyError(f"Not a node in the graph: {keep!r} or {drop!r}")
        mapping[drop] = keep

    def root(name: str) -> str:
        seen = set()
        while name in mapping and name not in seen:
            seen.add(name)
            name = mapping[name]
        return name

    facts = [
        (root(u), rel, root(v))
        for u, v, d in graph.edges(data=True)
        for rel in d["relations"]
    ]
    merged = build_graph(facts)
    merged.add_nodes_from(root(n) for n in graph.nodes)
    report = {
        "nodes_before": graph.number_of_nodes(),
        "nodes_after": merged.number_of_nodes(),
        "edges_before": graph.number_of_edges(),
        "edges_after": merged.number_of_edges(),
        "self_loops": [
            (u, d["label"]) for u, v, d in merged.edges(data=True) if u == v
        ],
        "combined_edges": shared_edges(merged),
    }
    return merged, report
