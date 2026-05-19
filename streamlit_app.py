
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import faiss
from sentence_transformers import SentenceTransformer
import os

st.title('DHSM Course Recommender Demo')
ART = 'artifacts'
svd = joblib.load(os.path.join(ART,'svd_truncated.pkl'))
index = faiss.read_index(os.path.join(ART,'faiss_index.idx'))
df = pd.read_csv(os.path.join(ART,'courses_metadata.csv'))
embedder = SentenceTransformer('all-MiniLM-L6-v2')
w_title, w_skills, w_desc = 0.5, 0.2, 0.3

def embed_input(text):
    t = embedder.encode([text], convert_to_numpy=True)
    s = embedder.encode([text], convert_to_numpy=True)
    d = embedder.encode([text], convert_to_numpy=True)
    q = np.concatenate([w_title*t, w_skills*s, w_desc*d], axis=1)
    q_proj = svd.transform(q).astype('float32')
    faiss.normalize_L2(q_proj)
    return q_proj

query = st.text_input('Enter a course title or partial:')
k = st.slider('Top K', 1, 20, 6)
provider = st.selectbox('Filter provider (optional)', [''] + sorted(df['provider'].dropna().unique().tolist()))

if st.button('Recommend') and query.strip():
    q = embed_input(query)
    D,I = index.search(q, k+10)
    results = []
    for sim, idx in zip(D[0], I[0]):
        r = df.iloc[idx].to_dict()
        r['sim'] = float(sim)
        if provider and r['provider'] != provider:
            continue
        results.append(r)
    for r in results[:k]:
        st.write('**' + r['course_title'] + '**')
        st.write('_' + str(r['provider']) + ' - ' + str(r.get('difficulty','')) + '_')
        st.write(r.get('short_desc',''))
        st.write('similarity: {:.3f}'.format(r['sim']))
        st.write('---')
