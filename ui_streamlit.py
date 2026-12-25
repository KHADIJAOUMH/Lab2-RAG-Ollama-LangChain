"""Interface Streamlit locale pour expérimenter le RAG."""
import json
import os

import requests
import streamlit as st

API = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(page_title="Lab 2 | Local RAG", page_icon="📄", layout="wide")
st.title("Local PDF Assistant")
st.caption("Lab 2 · Ollama · LangChain · ChromaDB")


def request(method, path, timeout=600, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        st.error(f"Erreur API {exc.response.status_code} : {detail}")
    except requests.exceptions.Timeout:
        st.error("Délai dépassé. Essayez une question plus courte ou moins de passages.")
    except requests.exceptions.RequestException:
        st.error("FastAPI est inaccessible. Démarrez le backend sur http://127.0.0.1:8000.")
    return None


if "result" not in st.session_state:
    st.session_state.result = None

with st.sidebar:
    st.header("Document")
    upload = st.file_uploader("Choose a local PDF", type=["pdf"], accept_multiple_files=False)
    if st.button("Index PDF", type="primary", disabled=upload is None, use_container_width=True):
        with st.spinner("Extraction du texte et génération des embeddings..."):
            indexed = request("POST", "/index",
                              files={"file": (upload.name, upload.getvalue(), "application/pdf")})
        if indexed:
            st.session_state.result = None
            st.success(f"{indexed['passage_count']} passages indexés.")

    state = request("GET", "/status", timeout=10)
    active = state.get("active") if state else None
    if active:
        st.success("PDF actif : " + active["filename"])
        st.metric("Passages", active["passage_count"])
        if state["embedding_model"] != active["embedding_model"]:
            st.warning("Le modèle a changé : réindexez le PDF.")
    else:
        st.info("Aucun document actif.")
    if state:
        st.caption("Embedding : " + state["embedding_model"])
        st.caption("Chat : " + state["chat_model"])
    st.divider()
    st.header("Retrieval settings")
    k = st.slider("Passages (k)", 1, 20, 4)
    bonus = st.checkbox("Enable advanced RAG (bonus)")
    mode = "dense"
    mmr = False
    weight = 0.7
    if bonus:
        choice = st.radio("Retrieval method", ["Dense", "Hybrid", "Hybrid + MMR"])
        mode = "dense" if choice == "Dense" else "hybrid"
        mmr = choice == "Hybrid + MMR"
        if mmr:
            weight = st.slider("MMR weight", 0.0, 1.0, 0.7, 0.05)

st.header("Ask a question")
question = st.text_area("Question", placeholder="Why does the Transformer decoder mask future positions?", max_chars=2000)
action = st.radio("Output", ["Answer with sources", "Passages only"], horizontal=True)
if st.button("Run", type="primary", disabled=not active or not question.strip()):
    st.session_state.result = None
    data = {"question": question, "mode": mode, "k": k, "mmr": mmr, "weight": weight}
    path = "/ask" if action == "Answer with sources" else "/retrieve"
    with st.spinner("Recherche et génération en cours..." if path == "/ask" else "Recherche des passages..."):
        response = request("POST", path, json=data)
    if response:
        st.session_state.result = {
            "question": question, "path": path, "collection": active["collection"], "response": response,
        }

saved = st.session_state.result
if saved and active and saved["collection"] == active["collection"]:
    result = saved["response"]
    st.divider()
    st.caption(f"Question exécutée : {saved['question']}")
    if "answer" in result:
        st.subheader("Answer")
        status = result.get("status")
        if status == "answered":
            st.info("Réponse citée : vérifiez chaque affirmation dans les extraits.")
        elif status in ("abstained", "no_evidence"):
            st.warning("Abstention : preuves insuffisantes.")
        elif status == "rejected":
            st.error("Sortie rejetée : citations manquantes ou invalides.")
        st.write(result["answer"])
        with st.expander("Raw model output"):
            st.text(result.get("raw_answer", "") or "(Aucun texte généré)")
    passages = result.get("passages", [])
    st.subheader(f"Retrieved evidence ({len(passages)} passages)")
    if not passages:
        st.info("Aucun passage retourné.")
    for p in passages:
        with st.expander(f"[{p['id']}] {p['filename']} — page {p['page']} | base rank {p['base_rank']}", expanded=True):
            st.text(p["excerpt"])
    with st.expander("Run metadata"):
        st.json(result.get("metadata", {}))
        st.caption(f"Pages distinctes : {len({(p['filename'], p['page']) for p in passages})}")
    st.download_button(
        "Download result JSON",
        data=json.dumps({"question": saved["question"], **result}, ensure_ascii=False, indent=2),
        file_name="rag_result.json", mime="application/json",
    )
