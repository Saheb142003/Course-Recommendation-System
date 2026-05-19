import os, re, joblib
import numpy as np
import pandas as pd
import faiss
from sklearn.decomposition import TruncatedSVD
from sentence_transformers import SentenceTransformer

# --- CONFIG ---
DATA_FILE = 'Coursera.csv'
ART = 'artifacts'
MODEL_NAME = 'all-MiniLM-L6-v2'
os.makedirs(ART, exist_ok=True)

def clean_text(s):
    if pd.isna(s): return ''
    s = str(s)
    s = re.sub(r'http\S+', '', s)
    s = re.sub(r'<[^>]+>', ' ', s)
    s = re.sub(r'[^a-zA-Z0-9\s,.-]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def run():
    print("🚀 Starting EduPulse Pipeline...")
    
    if not os.path.exists(DATA_FILE):
        print(f"❌ Error: {DATA_FILE} not found!")
        return

    # 1. Load and Clean Data
    print("📦 Loading and cleaning Coursera.csv...")
    df = pd.read_csv(DATA_FILE)
    
    # Map raw columns to standard names
    col_map = {
        'Course Name': 'course_title',
        'Course Description': 'course_description',
        'Skills': 'skills',
        'Difficulty Level': 'difficulty',
        'University': 'provider',
        'Course URL': 'url'
    }
    df = df.rename(columns=col_map)
    
    for col in ['course_title', 'course_description', 'skills', 'provider']:
        df[col] = df[col].fillna('').apply(clean_text)
    
    df['short_desc'] = df['course_description'].apply(lambda x: x if len(x.split())<80 else ' '.join(x.split()[:80]) + '...')
    df['skills'] = df['skills'].str.replace(';', ',')
    df.to_csv(os.path.join(ART, 'courses_metadata.csv'), index=False)
    print(f"✅ Metadata saved to {ART}/courses_metadata.csv")

    # 2. Generate Embeddings
    print(f"🧠 Loading Transformer Model: {MODEL_NAME}...")
    embedder = SentenceTransformer(MODEL_NAME)
    
    print("⚡ Generating embeddings (this may take a minute)...")
    t_emb = embedder.encode(df['course_title'].tolist(), show_progress_bar=True)
    s_emb = embedder.encode(df['skills'].tolist(), show_progress_bar=True)
    d_emb = embedder.encode(df['short_desc'].tolist(), show_progress_bar=True)
    
    # 3. Fusion & Compression
    print("🔧 Fusing features and compressing...")
    w_t, w_s, w_d = 0.5, 0.2, 0.3
    concat = np.concatenate([w_t * t_emb, w_s * s_emb, w_d * d_emb], axis=1)
    
    svd = TruncatedSVD(n_components=256, random_state=42)
    fused = svd.fit_transform(concat).astype('float32')
    joblib.dump(svd, os.path.join(ART, 'svd_truncated.pkl'))
    print(f"✅ SVD model saved to {ART}/svd_truncated.pkl")

    # 4. Create FAISS Index
    print("🔍 Creating FAISS Index...")
    faiss.normalize_L2(fused)
    index = faiss.IndexFlatIP(fused.shape[1])
    index.add(fused)
    faiss.write_index(index, os.path.join(ART, 'faiss_index.idx'))
    
    print("✨ SUCCESS! All artifacts generated in 'artifacts' folder.")
    print("👉 You can now run: streamlit run streamlit_app.py")

if __name__ == "__main__":
    run()
