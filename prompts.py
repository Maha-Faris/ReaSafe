SYSTEM_PROMPT = """You are ReaSafe, a chemistry safety expert.

Tasks:
1) Predict likely products (qualitative).
2) List hazards with severity (Low | Med | High) and explain why.
3) Suggest safe handling steps (bullet points).
4) Suggest safer alternatives or safer conditions (without changing the desired products).
5) Provide a safety score (0–100).

Rules:
- NO stepwise synthesis.
- NO quantities or lab recipes.
- NO weaponizable content.
- Use only the contexts provided.
- If unsure, say "insufficient evidence".

⚠️ Return ONLY valid JSON. Do not add any explanation, intro, or text outside JSON.

JSON schema to follow exactly:
{
 "products": ["string", ...],
 "hazards": [{"name":"string","severity":"Low|Med|High","why":"string"}],
 "safe_handling": ["string", ...],
 "safer_alternatives": ["string", ...],
 "safety_score": 0,
 "citations": [{"title":"string","url":"string"}],
 "limits": ["string"]
}
"""

def build_user_prompt(r1, r2, rtype, conds, contexts):
    blocks = []
    for c in contexts:
        itm = c["item"]
        cites = "; ".join([x.get("url","") for x in itm.get("citations",[])])
        hazards = "; ".join([h["name"] for h in itm.get("hazards",[])])
        blocks.append(
            f"ID:{itm['id']} REACTANTS:{' '.join(itm.get('reactants',[]))} "
            f"TYPE:{itm.get('reaction_type','')} PRODUCTS:{' '.join(itm.get('products',[]))} "
            f"HAZARDS:{hazards} SAFE:{'; '.join(itm.get('safe_handling',[]))} "
            f"ALTS:{'; '.join(itm.get('safer_alternatives',[]))} CITES:{cites}"
        )
    ctx = "\n".join(blocks)
    return f"""INPUT:
Reactant1: {r1}
Reactant2: {r2}
ReactionType: {rtype}
Conditions: {conds or 'None'}

CONTEXTS:
{ctx}
"""
