import os, json, requests, streamlit as st
from rag import load_kb, build_query, retrieve
from prompts import SYSTEM_PROMPT, build_user_prompt

# Use smaller model
MODEL = "llama3.2:3b"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

st.set_page_config(page_title="ReaSafe", layout="centered")
st.title("ReaSafe — AI Reaction Risk Optimizer (RAG)")

# Load KB
df, vec, X = load_kb()
ALIASES = json.load(open("aliases.json", "r", encoding="utf-8"))

# UI
r1 = st.text_input("Reactant 1")
r2 = st.text_input("Reactant 2")
rtype = st.text_input("Reaction type", help="e.g., combustion, neutralization, displacement")
conds = st.text_area("Optional conditions", placeholder="temperature, pressure, solvent")

def score_from_hazards(hz):
    penalties = {"High":30,"Med":15,"Low":7}
    score = 100 - sum(penalties.get(h.get("severity","Med"),15) for h in hz)
    return max(0, min(100, score))

if st.button("Analyze safety"):
    # Build prompt with retrieved KB
    q = build_query(r1, r2, rtype, conds, ALIASES)
    ctx = retrieve(df, vec, X, q, k=3)
    user_prompt = build_user_prompt(r1, r2, rtype, conds, ctx)

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2,
        "stream": False   # make Ollama return one JSON response
    }

    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=60)
        result = resp.json()
        content = result["message"]["content"]

        # Extract only the inner JSON block
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1:
            content = content[start:end+1]

        try:
            data = json.loads(content)
        except Exception:
            st.error(f"Could not parse model output. Raw response:\n\n{content}")
            st.stop()

    except Exception as e:
        st.error(f"Model error. Is Ollama running? Details: {e}")
        st.stop()

    # --- Fallback scoring ---
    if "safety_score" not in data or not isinstance(data["safety_score"], int):
        data["safety_score"] = score_from_hazards(data.get("hazards", []))

    # --- Display ---
    clr = "#198754" if data["safety_score"] >= 80 else "#ffc107" if data["safety_score"] >= 60 else "#dc3545"
    st.markdown(
        f"<div style='padding:12px;border-radius:8px;background:{clr};color:white;font-weight:600;'>Safety score: {data['safety_score']} / 100</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Predicted products")
    st.write(", ".join(data.get("products", [])) or "Uncertain")

    st.subheader("Hazards")
    for h in data.get("hazards", []):
        st.markdown(f"- **{h.get('name','?')}** — {h.get('severity','?')}  \n  _{h.get('why','')}_")

    st.subheader("Safe handling")
    for s in data.get("safe_handling", []):
        st.markdown(f"- {s}")

    st.subheader("Safer alternatives / conditions")
    for s in data.get("safer_alternatives", []):
        st.markdown(f"- {s}")

    st.subheader("Citations")
    for c in data.get("citations", []):
        st.markdown(f"- [{c.get('title','source')}]({c.get('url','#')})")

    if data.get("limits"):
        st.subheader("Limits")
        st.write("; ".join(data["limits"]))
