"""Démo Streamlit : charger un contrat, voir les clauses à risque, valider les suggestions.

Lancement : streamlit run app/streamlit_app.py
"""
import html
import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from langgraph.types import Command  # noqa: E402

from projet44 import config  # noqa: E402
from projet44.graph import build_graph  # noqa: E402
from projet44.ingestion.pdf_parser import load_contract  # noqa: E402

COLORS = {"eleve": "#f8c4c4", "moyen": "#fde3b5", "faible": "#d4edda"}
st.set_page_config(page_title="Revue contractuelle — Projet 44", layout="wide")
st.title("Revue contractuelle multi-agents")
st.caption(f"LLM : {config.LLM_BACKEND} ({config.OLLAMA_MODEL}) — aide à la décision, pas un avis juridique.")

up = st.file_uploader("Contrat (PDF ou TXT)", type=["pdf", "txt"])
if up and st.button("Analyser"):
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
        f.write(up.read())
    text = load_contract(f.name)
    app = build_graph()
    cfg = {"configurable": {"thread_id": up.name}}
    with st.spinner("Les agents analysent le contrat…"):
        res = app.invoke({"contract_id": Path(up.name).stem, "raw_text": text}, cfg)
    st.session_state.update(app=app, cfg=cfg, res=res, text=text)

if "res" in st.session_state:
    res = st.session_state.res
    if "__interrupt__" in res:
        st.subheader("Validation des suggestions")
        payload = res["__interrupt__"][0].value
        decisions = {}
        for s in payload["suggestions"]:
            with st.expander(f"{s['clause_id']} — vérificateur : {s['critic']}", expanded=True):
                c1, c2 = st.columns(2)
                c1.markdown("**Original**"); c1.write(s["original"])
                c2.markdown("**Proposé**"); c2.write(s["proposed"])
                st.caption(s["rationale"])
                decisions[s["clause_id"]] = st.radio("Décision", ["acceptee", "rejetee"], key=s["clause_id"], horizontal=True)
        if st.button("Valider et générer le rapport"):
            st.session_state.res = st.session_state.app.invoke(Command(resume=decisions), st.session_state.cfg)
            st.rerun()
    else:
        r = res["report"]
        a, b, c = st.columns(3)
        a.metric("Score de risque", f"{r['global_risk_score']}/100", r["global_risk_level"])
        b.metric("Clauses à risque", f"{r['n_risky']} / {r['n_clauses']}")
        c.metric("Catégories absentes", len(r["missing_categories"]))
        if r["missing_categories"]:
            st.warning("Clauses attendues absentes : " + ", ".join(r["missing_categories"]))

        left, right = st.columns([3, 2])
        text, pos, parts = st.session_state.text, 0, []
        for item in sorted(r["clauses"], key=lambda x: x["clause"]["start"]):
            cl, lvl = item["clause"], (item["risk"] or {}).get("level", "faible")
            if cl["start"] < pos:
                continue
            parts.append(html.escape(text[pos:cl["start"]]))
            parts.append(f"<mark style='background:{COLORS[lvl]}' title='{cl['category']}'>"
                         f"<b>[{cl['id']}]</b> {html.escape(text[cl['start']:cl['end']])}</mark>")
            pos = cl["end"]
        parts.append(html.escape(text[pos:]))
        left.markdown(f"<div style='height:650px;overflow:auto;white-space:pre-wrap;font-size:13px'>{''.join(parts)}</div>",
                      unsafe_allow_html=True)
        for item in r["clauses"]:
            risk = item["risk"] or {}
            with right.expander(f"[{item['clause']['id']}] {item['clause']['category']} — {risk.get('level', '?')}"):
                st.write(risk.get("justification", ""))
                if item["suggestion"]:
                    st.markdown("**Suggestion :** " + item["suggestion"]["proposed"])
                    st.caption(f"Décision : {item['user_decision']}")
        st.download_button("Télécharger le rapport (JSON)", json.dumps(r, ensure_ascii=False, indent=2),
                           file_name=f"{r['contract_id']}_rapport.json")
