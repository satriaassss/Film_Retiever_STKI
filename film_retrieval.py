"""
=============================================================================
SISTEM TEMU KEMBALI INFORMASI FILM
Implementasi TF-IDF dan Cosine Similarity pada Dataset TMDB 5000
=============================================================================
Mata Kuliah : Sistem Temu Kembali Informasi (STKI)
Deskripsi   : Sistem pencarian film berbasis text retrieval menggunakan
              TF-IDF Vectorization dan Cosine Similarity
Dataset     : TMDB 5000 Movie Dataset (Kaggle)
=============================================================================
"""

# =============================================================================
# BAGIAN 1: IMPORT LIBRARY
# =============================================================================
import pandas as pd                          # Manipulasi data tabular (DataFrame)
import numpy as np                           # Komputasi numerik dan array
import ast                                   # Parsing string ke objek Python (list/dict)
import re                                    # Regular Expression untuk pembersihan teks
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn: Library Machine Learning (TF-IDF & Cosine Similarity)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NLTK: Natural Language Toolkit (Tokenisasi & Stopword)
import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Sastrawi: Stemmer Bahasa Indonesia (opsional, fallback ke PorterStemmer)
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    USE_SASTRAWI = True
except ImportError:
    from nltk.stem import PorterStemmer
    USE_SASTRAWI = False

print("=" * 60)
print("  SISTEM TEMU KEMBALI INFORMASI FILM")
print("  TF-IDF + Cosine Similarity | TMDB Dataset")
print("=" * 60)
print()


# =============================================================================
# BAGIAN 2: LOAD DAN EKSPLORASI DATASET
# =============================================================================
def load_dataset(movies_path='tmdb_5000_movies.csv', credits_path=None):
    """
    Memuat dataset TMDB dari file CSV.
    
    Parameters:
        movies_path (str): Path ke file tmdb_5000_movies.csv
        credits_path (str): Path ke file tmdb_5000_credits.csv (opsional)
    
    Returns:
        pd.DataFrame: DataFrame berisi data film
    """
    print("[INFO] Memuat dataset...")
    
    try:
        df = pd.read_csv(movies_path)
        print(f"[OK]   Dataset berhasil dimuat: {len(df)} film ditemukan.")
        print(f"[INFO] Kolom tersedia: {list(df.columns)}")
    except FileNotFoundError:
        # Jika file tidak ditemukan, buat sample dataset untuk demonstrasi
        print("[WARN] File dataset tidak ditemukan. Menggunakan sample dataset.")
        df = create_sample_dataset()
    
    return df


def create_sample_dataset():
    """
    Membuat sample dataset untuk keperluan demonstrasi jika file TMDB tidak tersedia.
    Dataset ini mencerminkan struktur TMDB 5000 Movie Dataset.
    """
    data = {
        'id': range(1, 26),
        'title': [
            'Interstellar', 'Gravity', 'The Martian', 'Apollo 13', 'Life',
            'World War Z', 'Train to Busan', 'Dawn of the Dead', '28 Days Later', 'I Am Legend',
            'The Avengers', 'Iron Man', 'Spider-Man', 'Thor', 'Captain America',
            'The Notebook', 'A Walk to Remember', 'Me Before You', 'Pride and Prejudice', 'La La Land',
            'Deadpool', 'Guardians of the Galaxy', 'Thor Ragnarok', 'Ant-Man', 'Shazam'
        ],
        'overview': [
            'A team of explorers travel through a wormhole in space in an attempt to ensure humanitys survival on a new habitable planet.',
            'Two astronauts work together to survive after an accident leaves them stranded in space.',
            'An astronaut becomes stranded on Mars after his team assumes him dead, and must rely on his ingenuity to find a way to signal to Earth that he is alive.',
            'NASA must devise a strategy to return Apollo 13 to Earth safely after the spacecraft undergoes massive internal damage putting the crew in danger.',
            'A crew aboard the ISS discovers a rapidly evolving life form that caused extinction on Mars threatens the crew and all life on Earth.',
            'United Nations employee Gerry Lane traverses the world in a race against time to stop the Zombie pandemic that is toppling armies and governments.',
            'A father and his estranged college student son, who is a zombie virus carrier, struggle to survive on the train to Busan amid a zombie apocalypse.',
            'Following an ever-worsening zombie apocalypse, survivors of the plague take refuge in a shopping mall.',
            'Twenty-eight days after a mysterious, incurable virus spreads throughout the UK, a handful of survivors try to find sanctuary.',
            'Years after a plague kills most of humanity and transforms the rest into monsters, the sole survivor in New York City struggles valiantly to find a cure.',
            'Earths mightiest heroes must come together and learn to fight as a team if they are going to stop the mischievous Loki and his alien army from enslaving humanity.',
            'After being held captive in an Afghan cave, billionaire engineer Tony Stark creates a unique weaponized suit of armor to fight evil.',
            'When bitten by a genetically altered spider, nerdy high school student Peter Parker is endowed with amazing powers to become the Amazing Spider-Man.',
            'The powerful but arrogant god Thor is cast out of Asgard to live amongst humans in Midgard, where he soon becomes one of their finest defenders.',
            'Steve Rogers, a rejected military soldier, transforms into Captain America after taking a dose of a Super-Soldier serum.',
            'A poor but passionate young man falls in love with a rich girl, who is then separated from him by her snobbish family.',
            'A seventeen year old girl tries to deal with cancer and falls in love with a boy at her church who once fought the same disease.',
            'A girl in a factory town falls for a recently-paralyzed man she is taking care of, and they struggle with the difficulties of his condition.',
            'Sparks fly when spirited Elizabeth Bennet meets single, rich, and proud Mr. Darcy. But they soon discover they have much in common.',
            'A jazz pianist falls for an aspiring actress in Los Angeles. They struggle with their aspirations versus their relationship.',
            'A wisecracking mercenary gets experimented on and becomes immortal but ugly, and sets out to track down the man who ruined his looks.',
            'A group of intergalactic criminals must pull together to stop a fanatical warrior with plans to purge the universe.',
            'Thor must face off against the Hulk and navigate a dangerous new world to save Asgard from destruction and the powerful Hela.',
            'Armed with a super-suit with the astonishing ability to shrink in scale but increase in strength, cat burglar Scott Lang must help mentor Hank Pym.',
            'A 14-year-old boy foster kid discovers he can transform into an adult superhero just by saying the magic word Shazam.'
        ],
        'genres': [
            '[{"id": 878, "name": "Science Fiction"}, {"id": 18, "name": "Drama"}]',
            '[{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 878, "name": "Science Fiction"}, {"id": 18, "name": "Drama"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 878, "name": "Science Fiction"}, {"id": 53, "name": "Thriller"}]',
            '[{"id": 28, "name": "Action"}, {"id": 27, "name": "Horror"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 28, "name": "Action"}, {"id": 27, "name": "Horror"}, {"id": 18, "name": "Drama"}]',
            '[{"id": 28, "name": "Action"}, {"id": 27, "name": "Horror"}]',
            '[{"id": 27, "name": "Horror"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 27, "name": "Horror"}, {"id": 878, "name": "Science Fiction"}, {"id": 28, "name": "Action"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}]',
            '[{"id": 18, "name": "Drama"}, {"id": 10749, "name": "Romance"}, {"id": 35, "name": "Comedy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 35, "name": "Comedy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 35, "name": "Comedy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 35, "name": "Comedy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 35, "name": "Comedy"}]',
            '[{"id": 28, "name": "Action"}, {"id": 35, "name": "Comedy"}, {"id": 14, "name": "Fantasy"}]',
        ],
        'keywords': [
            '[{"id": 1525, "name": "space"}, {"id": 803, "name": "survival"}, {"id": 2831, "name": "wormhole"}]',
            '[{"id": 1525, "name": "space"}, {"id": 803, "name": "survival"}, {"id": 14889, "name": "astronaut"}]',
            '[{"id": 1525, "name": "space"}, {"id": 803, "name": "survival"}, {"id": 14889, "name": "astronaut"}, {"id": 11617, "name": "mars"}]',
            '[{"id": 1525, "name": "space"}, {"id": 14889, "name": "astronaut"}, {"id": 803, "name": "survival"}]',
            '[{"id": 1525, "name": "space"}, {"id": 14889, "name": "astronaut"}, {"id": 2267, "name": "extraterrestrial"}]',
            '[{"id": 12377, "name": "zombie"}, {"id": 3052, "name": "war"}, {"id": 803, "name": "survival"}, {"id": 4565, "name": "pandemic"}]',
            '[{"id": 12377, "name": "zombie"}, {"id": 803, "name": "survival"}, {"id": 4565, "name": "pandemic"}, {"id": 4392, "name": "train"}]',
            '[{"id": 12377, "name": "zombie"}, {"id": 803, "name": "survival"}, {"id": 4565, "name": "pandemic"}]',
            '[{"id": 12377, "name": "zombie"}, {"id": 4565, "name": "pandemic"}, {"id": 803, "name": "survival"}]',
            '[{"id": 12377, "name": "zombie"}, {"id": 4565, "name": "pandemic"}, {"id": 803, "name": "survival"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1568, "name": "avengers"}, {"id": 3052, "name": "war"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1308, "name": "iron man"}, {"id": 2963, "name": "technology"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 833, "name": "spider"}, {"id": 1321, "name": "school"}, {"id": 1318, "name": "high school"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1318, "name": "thunder"}, {"id": 14, "name": "fantasy"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 3052, "name": "war"}, {"id": 1318, "name": "military"}]',
            '[{"id": 1302, "name": "romance"}, {"id": 1440, "name": "love"}, {"id": 9882, "name": "class difference"}]',
            '[{"id": 1302, "name": "romance"}, {"id": 1440, "name": "love"}, {"id": 5413, "name": "cancer"}, {"id": 1321, "name": "school"}]',
            '[{"id": 1302, "name": "romance"}, {"id": 1440, "name": "love"}, {"id": 1882, "name": "disability"}]',
            '[{"id": 1302, "name": "romance"}, {"id": 1440, "name": "love"}, {"id": 9882, "name": "class difference"}]',
            '[{"id": 1302, "name": "romance"}, {"id": 1440, "name": "love"}, {"id": 2127, "name": "jazz"}, {"id": 2189, "name": "dream"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1881, "name": "humor"}, {"id": 2963, "name": "mercenary"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1881, "name": "humor"}, {"id": 1525, "name": "space"}, {"id": 2267, "name": "extraterrestrial"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1881, "name": "humor"}, {"id": 1525, "name": "space"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1881, "name": "humor"}, {"id": 2963, "name": "technology"}]',
            '[{"id": 9748, "name": "superhero"}, {"id": 1881, "name": "humor"}, {"id": 1321, "name": "school"}]'
        ],
        'vote_average': [8.6, 7.7, 8.0, 7.6, 6.6, 7.0, 7.6, 7.3, 7.5, 7.2,
                         8.1, 7.9, 7.3, 7.0, 6.9, 7.9, 7.4, 7.4, 7.8, 8.0,
                         8.0, 7.9, 7.9, 7.3, 7.1],
        'release_date': ['2014-11-05', '2013-10-04', '2015-10-02', '1995-06-30', '2017-03-24',
                         '2013-06-21', '2016-07-20', '2004-03-19', '2002-11-01', '2007-12-14',
                         '2012-05-04', '2008-05-02', '2002-05-03', '2011-05-06', '2011-07-22',
                         '2004-06-25', '2002-01-25', '2016-06-03', '2005-09-16', '2016-12-09',
                         '2016-02-12', '2014-08-01', '2017-10-25', '2015-07-17', '2019-04-05']
    }
    
    return pd.DataFrame(data)


# =============================================================================
# BAGIAN 3: PARSING KOLOM JSON (genres, keywords)
# =============================================================================
def extract_names_from_json(json_string):
    """
    Mengekstrak nama-nama dari string JSON format TMDB.
    
    Contoh input : '[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
    Contoh output: 'action adventure'
    
    Parameters:
        json_string (str): String JSON berisi list objek dengan field 'name'
    
    Returns:
        str: Nama-nama yang digabung dengan spasi, atau string kosong jika gagal
    """
    try:
        items = ast.literal_eval(str(json_string))   # Parsing string ke list Python
        names = [item['name'].lower().replace(' ', '') for item in items]  # Ambil nama
        return ' '.join(names)                        # Gabung dengan spasi
    except (ValueError, KeyError, TypeError):
        return ''                                      # Kembalikan kosong jika error


# =============================================================================
# BAGIAN 4: TEXT PREPROCESSING
# =============================================================================
class TextPreprocessor:
    """
    Kelas untuk melakukan preprocessing teks sebelum vektorisasi TF-IDF.
    
    Tahapan preprocessing:
    1. Case Folding   : Mengubah semua huruf menjadi lowercase
    2. Cleaning       : Menghapus karakter non-alfabet dan angka
    3. Tokenisasi     : Memecah teks menjadi token/kata
    4. Stopword Removal: Menghapus kata-kata umum yang tidak bermakna
    5. Stemming       : Mengubah kata ke bentuk dasar/akar
    """
    
    def __init__(self, language='english'):
        """
        Inisialisasi preprocessor dengan stopword dan stemmer.
        
        Parameters:
            language (str): Bahasa untuk stopword ('english' atau 'indonesian')
        """
        # Setup Stopwords
        self.stop_words = set(stopwords.words('english'))
        # Tambahkan stopword custom untuk domain film
        custom_stops = {'film', 'movie', 'story', 'plot', 'character', 'scene',
                        'also', 'one', 'two', 'three', 'get', 'find', 'make',
                        'must', 'take', 'come', 'go', 'set', 'tell', 'become'}
        self.stop_words.update(custom_stops)
        
        # Setup Stemmer
        if USE_SASTRAWI:
            factory = StemmerFactory()
            self.stemmer = factory.create_stemmer()
            print("[INFO] Menggunakan Sastrawi Stemmer (Bahasa Indonesia)")
        else:
            self.stemmer = PorterStemmer()
            print("[INFO] Menggunakan NLTK PorterStemmer (Bahasa Inggris)")
    
    def case_folding(self, text):
        """Mengubah semua karakter ke huruf kecil (lowercase)."""
        return str(text).lower()
    
    def clean_text(self, text):
        """
        Membersihkan teks dari karakter yang tidak diperlukan.
        - Menghapus karakter selain huruf dan spasi
        - Menghapus angka
        - Menghapus spasi berlebih
        """
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)   # Hapus non-huruf
        text = re.sub(r'\s+', ' ', text)              # Normalisasi spasi
        return text.strip()
    
    def tokenize(self, text):
        """
        Memecah teks menjadi daftar token (kata-kata individual).
        Menggunakan NLTK word_tokenize untuk hasil yang lebih akurat.
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Menghapus stopword dari daftar token.
        Stopword adalah kata-kata umum seperti 'the', 'is', 'a', dsb.
        yang tidak memberikan konteks makna signifikan.
        """
        return [token for token in tokens 
                if token not in self.stop_words and len(token) > 2]
    
    def stem(self, tokens):
        """
        Melakukan stemming pada setiap token.
        Stemming mengubah kata ke bentuk dasarnya:
        - 'running' -> 'run'
        - 'discovers' -> 'discov'
        - 'stranded' -> 'strand'
        """
        if USE_SASTRAWI:
            # Sastrawi bekerja pada string, bukan token
            return [self.stemmer.stem(token) for token in tokens]
        else:
            return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess(self, text, show_steps=False):
        """
        Pipeline preprocessing lengkap: dari teks mentah ke teks bersih.
        
        Parameters:
            text (str)        : Teks input mentah
            show_steps (bool) : Jika True, tampilkan setiap tahapan
        
        Returns:
            str: Teks hasil preprocessing yang siap divektorisasi
        """
        original = text
        
        # Step 1: Case Folding
        text = self.case_folding(text)
        if show_steps:
            print(f"  [1] Case Folding   : {text[:80]}...")
        
        # Step 2: Cleaning
        text = self.clean_text(text)
        if show_steps:
            print(f"  [2] Cleaning       : {text[:80]}...")
        
        # Step 3: Tokenisasi
        tokens = self.tokenize(text)
        if show_steps:
            print(f"  [3] Tokenisasi     : {tokens[:10]}...")
        
        # Step 4: Stopword Removal
        tokens = self.remove_stopwords(tokens)
        if show_steps:
            print(f"  [4] Stopword Removed: {tokens[:10]}...")
        
        # Step 5: Stemming
        tokens = self.stem(tokens)
        if show_steps:
            print(f"  [5] Setelah Stem   : {tokens[:10]}...")
        
        # Gabung kembali menjadi string
        result = ' '.join(tokens)
        
        if show_steps:
            print(f"\n  SEBELUM: {original[:100]}...")
            print(f"  SESUDAH: {result[:100]}...")
        
        return result


# =============================================================================
# BAGIAN 5: PERSIAPAN DAN PEMBERSIHAN DATA
# =============================================================================
def prepare_dataset(df):
    """
    Mempersiapkan dataset untuk sistem temu kembali.
    
    Tahapan:
    1. Pilih kolom yang diperlukan
    2. Hapus baris dengan nilai kosong pada kolom penting
    3. Parse kolom genres dan keywords dari format JSON
    4. Gabungkan kolom menjadi satu representasi teks
    
    Parameters:
        df (pd.DataFrame): DataFrame mentah dari dataset TMDB
    
    Returns:
        pd.DataFrame: DataFrame yang telah bersih dan siap diproses
    """
    print("\n[INFO] Mempersiapkan dataset...")
    
    # Pilih kolom yang dibutuhkan
    needed_cols = ['title', 'overview', 'genres', 'keywords']
    available_cols = [col for col in needed_cols if col in df.columns]
    
    # Tambahkan kolom opsional jika ada
    for opt_col in ['vote_average', 'release_date', 'id']:
        if opt_col in df.columns:
            available_cols.append(opt_col)
    
    df = df[available_cols].copy()
    
    # Hapus baris dengan overview kosong (kolom terpenting)
    original_count = len(df)
    df = df.dropna(subset=['overview'])
    df = df[df['overview'].str.strip() != '']
    removed = original_count - len(df)
    
    if removed > 0:
        print(f"[INFO] {removed} baris dihapus karena overview kosong.")
    
    # Parse dan ekstrak nama genre dan keyword dari format JSON TMDB
    if 'genres' in df.columns:
        df['genres_text'] = df['genres'].apply(extract_names_from_json)
    else:
        df['genres_text'] = ''
    
    if 'keywords' in df.columns:
        df['keywords_text'] = df['keywords'].apply(extract_names_from_json)
    else:
        df['keywords_text'] = ''
    
    # Gabungkan semua kolom teks menjadi satu dokumen representasi film
    # Bobot: overview (1x) + genres (2x, diulang) + keywords (2x, diulang)
    # Pengulangan genres dan keywords menambah bobot TF mereka
    df['combined_features'] = (
        df['overview'].fillna('') + ' ' +
        df['genres_text'] + ' ' + df['genres_text'] + ' ' +    # bobot 2x
        df['keywords_text'] + ' ' + df['keywords_text']          # bobot 2x
    )
    
    df = df.reset_index(drop=True)
    
    print(f"[OK]   Dataset siap: {len(df)} film.")
    return df


# =============================================================================
# BAGIAN 6: TF-IDF VECTORIZATION
# =============================================================================
def build_tfidf_matrix(corpus):
    """
    Membangun matriks TF-IDF dari korpus dokumen.
    
    TF-IDF = Term Frequency × Inverse Document Frequency
    - TF(t,d)  = Frekuensi term t dalam dokumen d / Total term dalam d
    - IDF(t)   = log(N / df(t)) + 1
    - N        = Total dokumen
    - df(t)    = Jumlah dokumen yang mengandung term t
    
    Parameters:
        corpus (list): List string, setiap string adalah dokumen film
    
    Returns:
        tuple: (vectorizer, tfidf_matrix)
            - vectorizer   : Objek TfidfVectorizer yang sudah dilatih
            - tfidf_matrix : Matriks sparse TF-IDF (n_docs x n_terms)
    """
    print("\n[INFO] Membangun matriks TF-IDF...")
    
    vectorizer = TfidfVectorizer(
        max_features=10000,      # Maksimal 10.000 fitur (kata unik)
        ngram_range=(1, 2),      # Unigram dan bigram (satu dan dua kata)
        min_df=1,                # Minimum 1 dokumen mengandung term ini
        max_df=0.85,             # Abaikan term yang ada di >85% dokumen (terlalu umum)
        sublinear_tf=True,       # Gunakan log(tf) + 1 untuk mengurangi dominasi frekuensi tinggi
        analyzer='word',         # Analisis berdasarkan kata
        strip_accents='unicode', # Normalisasi aksen/karakter unicode
    )
    
    # Fit dan transform: melatih vektorizer dan mengubah korpus ke matriks
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    print(f"[OK]   Matriks TF-IDF berhasil dibuat.")
    print(f"       Dimensi matriks: {tfidf_matrix.shape[0]} dokumen × {tfidf_matrix.shape[1]} fitur")
    
    return vectorizer, tfidf_matrix


# =============================================================================
# BAGIAN 7: FUNGSI PENCARIAN (SEARCH)
# =============================================================================
class FilmSearchEngine:
    """
    Mesin pencari film berbasis TF-IDF dan Cosine Similarity.
    
    Cara kerja:
    1. Query pengguna dipreprocess (sama seperti dokumen)
    2. Query diubah ke vektor TF-IDF menggunakan vektorizer yang sama
    3. Cosine similarity dihitung antara vektor query dan semua dokumen
    4. Film diurutkan berdasarkan skor similarity tertinggi
    """
    
    def __init__(self, df, vectorizer, tfidf_matrix, preprocessor):
        """
        Inisialisasi search engine dengan komponen yang sudah dibangun.
        
        Parameters:
            df          : DataFrame berisi data film
            vectorizer  : TF-IDF vectorizer yang sudah dilatih
            tfidf_matrix: Matriks TF-IDF dokumen
            preprocessor: Objek TextPreprocessor
        """
        self.df = df
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.preprocessor = preprocessor
        print("[OK]   Search Engine berhasil diinisialisasi.")
    
    def search(self, query, top_n=5, verbose=True):
        """
        Mencari film berdasarkan query teks menggunakan Cosine Similarity.
        
        Rumus Cosine Similarity:
        cos(θ) = (A · B) / (||A|| × ||B||)
        
        Parameters:
            query (str)  : Query pencarian dari pengguna
            top_n (int)  : Jumlah film yang ditampilkan (default: 5)
            verbose (bool): Tampilkan proses pencarian
        
        Returns:
            pd.DataFrame: DataFrame berisi top-N film paling relevan beserta skor
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"  QUERY: \"{query}\"")
            print(f"{'='*60}")
        
        # Step 1: Preprocess query (sama seperti preprocessing dokumen)
        processed_query = self.preprocessor.preprocess(query)
        
        if verbose:
            print(f"[INFO] Query setelah preprocessing: '{processed_query}'")
        
        # Step 2: Transformasi query ke vektor TF-IDF
        # Gunakan transform (bukan fit_transform) agar vektor query
        # berada dalam ruang vektor yang sama dengan dokumen
        query_vector = self.vectorizer.transform([processed_query])
        
        # Step 3: Hitung Cosine Similarity antara query dan semua dokumen
        # Hasilnya adalah array 1D dengan nilai antara 0.0 dan 1.0
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Step 4: Urutkan berdasarkan skor similarity dari yang tertinggi
        top_indices = similarity_scores.argsort()[::-1][:top_n]
        
        # Step 5: Ambil data film dan tambahkan skor similarity
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = similarity_scores[top_indices]
        
        # Filter: hanya tampilkan yang memiliki skor > 0 (ada relevansi)
        results = results[results['similarity_score'] > 0.0]
        
        if len(results) == 0:
            if verbose:
                print("[WARN] Tidak ada film yang relevan ditemukan.")
            return pd.DataFrame()
        
        return results[['title', 'overview', 'similarity_score']].reset_index(drop=True)
    
    def display_results(self, results, query):
        """
        Menampilkan hasil pencarian dengan format yang rapi dan mudah dibaca.
        
        Parameters:
            results (pd.DataFrame): Hasil pencarian dari method search()
            query (str)           : Query asli untuk ditampilkan
        """
        if results.empty:
            print(f"\nMaaf, tidak ditemukan film untuk query: '{query}'")
            return
        
        print(f"\n{'='*60}")
        print(f"  HASIL PENCARIAN: \"{query}\"")
        print(f"  Ditemukan {len(results)} film relevan")
        print(f"{'='*60}")
        
        for i, (_, row) in enumerate(results.iterrows(), 1):
            # Format skor sebagai persentase
            score_pct = row['similarity_score'] * 100
            score_bar = '█' * int(score_pct / 5) + '░' * (20 - int(score_pct / 5))
            
            print(f"\n  [{i}] {row['title'].upper()}")
            print(f"       Relevansi : {score_bar} {score_pct:.1f}%")
            
            # Potong overview agar tidak terlalu panjang
            overview = str(row['overview'])
            if len(overview) > 200:
                overview = overview[:200] + '...'
            print(f"       Sinopsis  : {overview}")
        
        print(f"\n{'='*60}\n")


# =============================================================================
# BAGIAN 8: FUNGSI UTAMA (MAIN)
# =============================================================================
def main():
    """
    Fungsi utama yang menjalankan seluruh pipeline sistem temu kembali informasi film.
    """
    
    # ---------------------------------------------------------------------
    # LANGKAH 1: LOAD DATASET
    # ---------------------------------------------------------------------
    df = load_dataset('tmdb_5000_movies.csv')
    
    # ---------------------------------------------------------------------
    # LANGKAH 2: PERSIAPAN DATA
    # ---------------------------------------------------------------------
    df = prepare_dataset(df)
    
    # ---------------------------------------------------------------------
    # LANGKAH 3: INISIALISASI PREPROCESSOR
    # ---------------------------------------------------------------------
    preprocessor = TextPreprocessor()
    
    # Demonstrasi preprocessing
    print("\n" + "="*60)
    print("  CONTOH TAHAPAN PREPROCESSING")
    print("="*60)
    sample_text = "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival."
    print(f"\nTeks asli: {sample_text}\n")
    _ = preprocessor.preprocess(sample_text, show_steps=True)
    
    # ---------------------------------------------------------------------
    # LANGKAH 4: PREPROCESSING SELURUH CORPUS
    # ---------------------------------------------------------------------
    print("\n[INFO] Memproses semua dokumen film...")
    corpus = df['combined_features'].apply(preprocessor.preprocess).tolist()
    print(f"[OK]   Selesai memproses {len(corpus)} dokumen.")
    
    # ---------------------------------------------------------------------
    # LANGKAH 5: BANGUN MATRIKS TF-IDF
    # ---------------------------------------------------------------------
    vectorizer, tfidf_matrix = build_tfidf_matrix(corpus)
    
    # ---------------------------------------------------------------------
    # LANGKAH 6: INISIALISASI SEARCH ENGINE
    # ---------------------------------------------------------------------
    engine = FilmSearchEngine(df, vectorizer, tfidf_matrix, preprocessor)
    
    # ---------------------------------------------------------------------
    # LANGKAH 7: CONTOH PENCARIAN
    # ---------------------------------------------------------------------
    test_queries = [
        "film tentang luar angkasa dan survival",
        "zombie war survival",
        "romance love school",
        "superhero funny comedy",
        "space astronaut mars"
    ]
    
    print("\n" + "="*60)
    print("  DEMO PENCARIAN FILM")
    print("="*60)
    
    for query in test_queries:
        results = engine.search(query, top_n=5)
        engine.display_results(results, query)
        input("  Tekan ENTER untuk query berikutnya...")
    
    # ---------------------------------------------------------------------
    # LANGKAH 8: MODE INTERAKTIF
    # ---------------------------------------------------------------------
    print("\n" + "="*60)
    print("  MODE PENCARIAN INTERAKTIF")
    print("  Ketik 'keluar' untuk mengakhiri program")
    print("="*60)
    
    while True:
        print()
        query = input("  Masukkan kata kunci pencarian film: ").strip()
        
        if query.lower() in ['keluar', 'exit', 'quit', 'q']:
            print("\n  Terima kasih telah menggunakan sistem pencarian film!")
            break
        
        if not query:
            print("  Query tidak boleh kosong. Coba lagi.")
            continue
        
        n_input = input("  Tampilkan berapa film? (default: 5): ").strip()
        n = int(n_input) if n_input.isdigit() else 5
        
        results = engine.search(query, top_n=n)
        engine.display_results(results, query)


# =============================================================================
# JALANKAN PROGRAM
# =============================================================================
if __name__ == "__main__":
    main()
