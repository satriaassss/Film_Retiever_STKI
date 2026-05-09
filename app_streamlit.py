"""
=============================================================================
ANTARMUKA WEB - SISTEM TEMU KEMBALI INFORMASI FILM
Menggunakan Streamlit sebagai UI Framework
=============================================================================
Cara menjalankan:
    pip install streamlit
    streamlit run app_streamlit.py
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import ast, re, warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ─────────────────────────────────────────────
# Konfigurasi Halaman Streamlit
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Film Search Engine",
    page_icon="🎬",
    layout="wide"
)

# ─────────────────────────────────────────────
# Fungsi Helper (sama seperti film_retrieval.py)
# ─────────────────────────────────────────────
def extract_names(json_str):
    try:
        items = ast.literal_eval(str(json_str))
        return ' '.join([i['name'].lower().replace(' ', '') for i in items])
    except:
        return ''

def preprocess(text):
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)

@st.cache_resource
def load_and_build():
    """Memuat dataset dan membangun indeks TF-IDF (di-cache agar tidak diulang)."""
    try:
        df = pd.read_csv('tmdb_5000_movies.csv')
    except:
        # Sample dataset jika file tidak ada
        from film_retrieval import create_sample_dataset
        df = create_sample_dataset()

    needed = [c for c in ['title', 'overview', 'genres', 'keywords', 'vote_average'] if c in df.columns]
    df = df[needed].dropna(subset=['overview']).copy()

    df['genres_text'] = df['genres'].apply(extract_names) if 'genres' in df.columns else ''
    df['keywords_text'] = df['keywords'].apply(extract_names) if 'keywords' in df.columns else ''
    df['combined'] = (df['overview'].fillna('') + ' ' +
                      df['genres_text'] + ' ' + df['genres_text'] + ' ' +
                      df['keywords_text'] + ' ' + df['keywords_text'])

    corpus = df['combined'].apply(preprocess).tolist()
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True, max_df=0.85)
    matrix = vec.fit_transform(corpus)
    return df.reset_index(drop=True), vec, matrix

# ─────────────────────────────────────────────
# UI Utama
# ─────────────────────────────────────────────
st.title("🎬 Sistem Temu Kembali Informasi Film")
st.markdown("**Metode: TF-IDF + Cosine Similarity | Dataset: TMDB 5000**")
st.markdown("---")

with st.spinner("Memuat dataset dan membangun indeks TF-IDF..."):
    df, vectorizer, tfidf_matrix = load_and_build()

st.success(f"✅ Indeks berhasil dibangun. {len(df)} film tersedia.")

# ─────────────────────────────────────────────
# Form Pencarian
# ─────────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_input(
        "🔍 Masukkan kata kunci pencarian film:",
        placeholder="Contoh: film luar angkasa survival, zombie war, romance school..."
    )

with col2:
    top_n = st.selectbox("Jumlah hasil:", [3, 5, 10, 15], index=1)

# Contoh query
st.markdown("**Contoh query:**")
example_cols = st.columns(4)
examples = [
    "space survival astronaut",
    "zombie war apocalypse",
    "romance love school",
    "superhero funny comedy"
]
for i, (col, ex) in enumerate(zip(example_cols, examples)):
    with col:
        if st.button(f"'{ex}'", key=f"ex_{i}"):
            query = ex

# ─────────────────────────────────────────────
# Proses Pencarian
# ─────────────────────────────────────────────
if query:
    processed_q = preprocess(query)
    q_vec = vectorizer.transform([processed_q])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_idx = scores.argsort()[::-1][:top_n]

    results = df.iloc[top_idx].copy()
    results['Relevansi (%)'] = (scores[top_idx] * 100).round(2)
    results = results[results['Relevansi (%)'] > 0]

    st.markdown("---")
    st.markdown(f"### 🎯 Hasil Pencarian untuk: *\"{query}\"*")
    st.markdown(f"**Query setelah preprocessing:** `{processed_q}`")

    if results.empty:
        st.warning("Tidak ditemukan film yang relevan. Coba kata kunci berbeda.")
    else:
        for i, (_, row) in enumerate(results.iterrows(), 1):
            with st.expander(f"#{i} — {row['title']}  (Relevansi: {row['Relevansi (%)']:.1f}%)"):
                st.progress(row['Relevansi (%)'] / 100)
                col_a, col_b = st.columns([2, 1])
                with col_a:
                    st.markdown(f"**📝 Sinopsis:**")
                    st.write(str(row['overview'])[:500])
                with col_b:
                    if 'vote_average' in row:
                        st.metric("⭐ Rating", f"{row['vote_average']:.1f}/10")

# ─────────────────────────────────────────────
# Sidebar - Informasi Sistem
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ Tentang Sistem")
    st.markdown("""
    **Sistem Temu Kembali Informasi Film**
    
    Sistem ini menggunakan:
    - **TF-IDF** untuk representasi teks
    - **Cosine Similarity** untuk mengukur kemiripan
    - **NLTK** untuk preprocessing teks
    
    ---
    **Tahapan Pencarian:**
    1. Input query dari pengguna
    2. Preprocessing query
    3. Vektorisasi TF-IDF
    4. Hitung Cosine Similarity
    5. Ranking & tampilkan hasil
    
    ---
    *Tugas Besar STKI*
    """)
    
    st.header("📊 Statistik Dataset")
    st.metric("Total Film", len(df))
    st.metric("Fitur TF-IDF", tfidf_matrix.shape[1])
