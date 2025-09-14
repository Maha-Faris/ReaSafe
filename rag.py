import json, re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def load_kb(path="kb.jsonl"):
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            item=json.loads(line)
            text=" ".join([
                " ".join(item.get("reactants",[])),
                item.get("reaction_type",""),
                " ".join(item.get("products",[])),
                " ".join([h["name"]+" "+h["why"] for h in item.get("hazards",[])]),
                " ".join(item.get("safe_handling",[])),
                " ".join(item.get("safer_alternatives",[])),
            ])
            rows.append({"id":item["id"],"text":text,"raw":item})
    df=pd.DataFrame(rows)
    vec=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
    X=vec.fit_transform(df["text"])
    return df,vec,X

def normalize(s): return re.sub(r"\s+"," ",s.strip()).lower()

def build_query(r1,r2,rtype,conds,aliases):
    def ex(x): return f"{x} {' '.join(aliases.get(x, []))}"
    q=" ".join([ex(r1), ex(r2), rtype or "", conds or ""])
    return normalize(q)

def retrieve(df,vec,X,query,k=3):
    qv=vec.transform([query])
    sims=linear_kernel(qv,X).ravel()
    top=sims.argsort()[::-1][:k]
    return [{"id":df.iloc[i]["id"],"snippet":df.iloc[i]["text"][:600],"item":df.iloc[i]["raw"]} for i in top]
