"""Dense + RRF hybride et MMR; calculs indépendants des modèles."""
from math import sqrt

POOL_SIZE = 20


def fuse(dense_ids, keyword_ids, limit=POOL_SIZE):
    """Reciprocal Rank Fusion, rangs à partir de 1."""
    scores = {}
    order = {}
    for ranked in (dense_ids, keyword_ids):
        for rank, pid in enumerate(ranked, 1):
            if pid not in order:
                order[pid] = len(order)
            scores[pid] = scores.get(pid, 0.0) + 1 / (60 + rank)
    pool = sorted(scores, key=lambda p: (-scores[p], order[p]))[:limit]
    return pool, scores


def unit_vector(vector):
    norm = sqrt(sum(float(x) ** 2 for x in vector))
    if not norm:
        return [0.0 for _ in vector]
    return [float(x) / norm for x in vector]


def diversify(pool, scores, vectors, k, weight=0.7):
    """MMR glouton; pertinence = score RRF normalisé; cosinus >= 0."""
    if not 0 <= weight <= 1:
        raise ValueError("weight doit être compris entre 0 et 1.")
    if not pool or k <= 0:
        return []
    if weight == 1:
        return list(pool[:k])
    normalized = {i: unit_vector(vectors[i]) for i in pool}
    remaining = list(pool)
    selected = []
    penalty = dict.fromkeys(pool, 0.0)
    max_score = scores[pool[0]]
    while remaining and len(selected) < k:
        # La première sélection conserve la meilleure pertinence, même à w = 0.
        best = max(remaining, key=lambda i:
                   weight * scores[i] / max_score - (1 - weight) * penalty[i])
        selected.append(best)
        remaining.remove(best)
        if len(selected) < k:
            for i in remaining:
                cosine = sum(a * b for a, b in zip(normalized[i], normalized[best], strict=True))
                penalty[i] = max(penalty[i], min(1.0, cosine))
    return selected


def retrieve(store, collection, question, mode="dense", k=4, mmr=False, weight=0.7):
    from storage import keyword_search

    limit = POOL_SIZE if mode == "hybrid" else k
    dense_docs = store.similarity_search(question, k=limit)
    passages = {}
    dense_ids = []
    for doc in dense_docs:
        m = doc.metadata
        pid = int(m["passage_id"])
        dense_ids.append(pid)
        passages[pid] = {"id": pid, "filename": m["filename"],
                         "page": int(m["page"]), "excerpt": doc.page_content}

    if mode == "dense":
        pool = dense_ids
        selected = pool[:k]
    else:
        lexical = keyword_search(collection, question, POOL_SIZE)
        keyword_ids = [p["id"] for p in lexical]
        for p in lexical:
            passages.setdefault(p["id"], p)
        pool, scores = fuse(dense_ids, keyword_ids)
        selected = pool[:k]
        if mmr and pool and weight != 1:
            raw = store.get(ids=[str(p) for p in pool], include=["embeddings"])
            if raw["embeddings"] is None:
                raise RuntimeError("Vecteurs Chroma indisponibles.")
            vectors = {int(pid): vec for pid, vec in zip(raw["ids"], raw["embeddings"], strict=True)}
            selected = diversify(pool, scores, vectors, k, weight)
    ranks = {pid: i for i, pid in enumerate(pool, 1)}
    return {
        "passages": [{**passages[pid], "base_rank": ranks[pid]} for pid in selected],
        "metadata": {"mode": mode, "mmr": mmr, "weight": weight if mmr else None,
                     "k": k, "candidate_ids": pool, "selected_ids": selected},
    }
