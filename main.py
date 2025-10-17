import pandas as pd
import re
import os
import swifter
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from wordcloud import WordCloud
from umap import UMAP
import itertools
import random
import pickle
import seaborn as sns
import numpy as np
from pythainlp import word_tokenize
from pythainlp.util import normalize
from pythainlp.corpus.common import thai_stopwords
from pythainlp.corpus import (
    thai_words, thai_syllables, thai_family_names,
    thai_female_names, thai_male_names
)
from pythainlp.corpus.ttc import word_freqs
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora import Dictionary

# ================== Preprocessing Setup (with Caching) ==================

pd.options.mode.chained_assignment = None
STOPWORDS_CACHE = 'cache_stopwords.pkl'
FREQS_CACHE = 'cache_freqs.pkl'
VALID_WORDS_CACHE = 'cache_valid_words.pkl'
if os.path.exists(STOPWORDS_CACHE) and os.path.exists(FREQS_CACHE) and os.path.exists(VALID_WORDS_CACHE):
    print("⚡️ Loading cached word sets for preprocessing...")
    with open(STOPWORDS_CACHE, 'rb') as f:
        STOPWORDS = pickle.load(f)
    with open(FREQS_CACHE, 'rb') as f:
        FREQS = pickle.load(f)
    with open(VALID_WORDS_CACHE, 'rb') as f:
        VALID_WORDS = pickle.load(f)
else:
    print("INFO: Word set cache not found. Initializing for the first time...")
    STOPWORDS = set(thai_stopwords())
    FREQS = {line[0] for line in word_freqs() if line[1] >= 200}
    VALID_WORDS = thai_words() | thai_syllables() | thai_family_names() | \
                  thai_female_names() | thai_male_names()
    print("INFO: Saving word sets to cache for future runs...")
    with open(STOPWORDS_CACHE, 'wb') as f:
        pickle.dump(STOPWORDS, f)
    with open(FREQS_CACHE, 'wb') as f:
        pickle.dump(FREQS, f)
    with open(VALID_WORDS_CACHE, 'wb') as f:
        pickle.dump(VALID_WORDS, f)
print("✅ Word sets initialized and ready.")

def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(&nbsp;|\s+|à¸‚à¹ˆà¸²à¸§\s.*Nbt)", " ", text)
    text = normalize(' '.join(text.split()))
    tokens = word_tokenize(text, engine="newmm", keep_whitespace=False)
    tokens = [w for w in tokens if w not in STOPWORDS and w not in FREQS and w in VALID_WORDS]
    return " ".join(tokens)

# ================== Word Cloud Generation ==================
def generate_and_save_wordclouds(model, model_type, best_params, docs, font_path='THSarabunNew.ttf'):
    print(f"\n☁️ Generating Word Clouds for best {model_type} model...")
    output_dir = f"wordclouds/{model_type}_wordclouds"
    os.makedirs(output_dir, exist_ok=True)
    if model_type in ["LDA", "LSA"]:
        vectorizer_class = CountVectorizer if model_type == "LDA" else TfidfVectorizer
        min_df_val = 2 if model_type == "LDA" else best_params.get('min_df', 2)
        vectorizer = vectorizer_class(tokenizer=lambda x: x.split(), max_df=0.95, min_df=int(min_df_val), ngram_range=(1, 2))
        X = vectorizer.fit_transform(docs)
        terms = vectorizer.get_feature_names_out()
        for topic_idx, topic in enumerate(model.components_):
            topic_words = {terms[i]: topic[i] for i in topic.argsort()[:-20 - 1:-1]}
            wc = WordCloud(font_path=font_path, background_color="white", width=800, height=400, regexp=r"[\u0E00-\u0E7Fa-zA-Z']+").generate_from_frequencies(topic_words)
            plt.figure(figsize=(10, 5)); plt.imshow(wc, interpolation='bilinear'); plt.axis("off"); plt.title(f"{model_type} - Topic {topic_idx + 1}")
            plt.savefig(f"{output_dir}/topic_{topic_idx + 1}.png", dpi=300, bbox_inches='tight'); plt.close()
    elif model_type == "BERTopic":
        for topic_id in sorted(model.get_topics().keys()):
            if topic_id == -1: continue
            topic_words = dict(model.get_topic(topic_id))
            wc = WordCloud(font_path=font_path, background_color="white", width=800, height=400, regexp=r"[\u0E00-\u0E7Fa-zA-Z']+").generate_from_frequencies(topic_words)
            plt.figure(figsize=(10, 5)); plt.imshow(wc, interpolation='bilinear'); plt.axis("off"); plt.title(f"BERTopic - Topic {topic_id + 1}")
            plt.savefig(f"{output_dir}/topic_{topic_id + 1}.png", dpi=300, bbox_inches='tight'); plt.close()
    print(f"✅ Word Clouds saved in '{output_dir}'")

# ================== Model Training Functions ==================
def run_lda(docs, tokenized_docs, dictionary, param_grid, n_iter=12):
    print("\n" + "="*60 + "\n🔵 Running LDA Hyperparameter Tuning\n" + "="*60)
    vectorizer = CountVectorizer(tokenizer=lambda x: x.split(), max_df=0.95, min_df=2, ngram_range=(1, 2))
    X = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()
    results = []
    all_combinations = list(itertools.product(param_grid['n_topics'], param_grid['alpha'], param_grid['beta']))
    param_combinations = random.sample(all_combinations, min(n_iter, len(all_combinations)))
    print(f"Testing {len(param_combinations)} random combinations of {len(all_combinations)} total on {len(docs)} documents.")
    for n_topics, alpha, beta in tqdm(param_combinations, desc="LDA Progress"):
        lda = LatentDirichletAllocation(n_components=n_topics, doc_topic_prior=alpha, topic_word_prior=beta, random_state=42, learning_method='batch', n_jobs=-1)
        lda.fit(X)
        topics = [[terms[i] for i in topic.argsort()[:-15 - 1:-1]] for topic in lda.components_]
        cm_cv = CoherenceModel(topics=topics, texts=tokenized_docs, dictionary=dictionary, coherence='c_v')
        coherence = cm_cv.get_coherence()
        top_words_all = sum(topics, []); diversity = len(set(top_words_all)) / len(top_words_all) if top_words_all else 0; quality = coherence * diversity
        results.append({"n_topics": n_topics, "alpha": alpha, "beta": beta, "coherence": coherence, "diversity": diversity, "quality": quality})
    return pd.DataFrame(results)

def run_lsa(docs, tokenized_docs, dictionary, param_grid, n_iter=12):
    print("\n" + "="*60 + "\n🟢 Running LSA Hyperparameter Tuning\n" + "="*60)
    results = []
    all_combinations = list(itertools.product(param_grid['n_topics'], param_grid['min_df'], param_grid['n_iter']))
    param_combinations = random.sample(all_combinations, min(n_iter, len(all_combinations)))
    print(f"Testing {len(param_combinations)} random combinations of {len(all_combinations)} total on {len(docs)} documents.")
    for n_topics, min_df, n_iter_svd in tqdm(param_combinations, desc="LSA Progress"):
        tfidf_vectorizer = TfidfVectorizer(tokenizer=lambda x: x.split(), max_df=0.95, min_df=min_df, ngram_range=(1, 2))
        tfidf_matrix = tfidf_vectorizer.fit_transform(docs)
        terms = tfidf_vectorizer.get_feature_names_out()
        lsa_model = TruncatedSVD(n_components=n_topics, n_iter=n_iter_svd, random_state=42)
        lsa_model.fit_transform(tfidf_matrix)
        topics = [[terms[i] for i in topic.argsort()[:-15 - 1:-1]] for topic in lsa_model.components_]
        cm_cv = CoherenceModel(topics=topics, texts=tokenized_docs, dictionary=dictionary, coherence='c_v')
        coherence = cm_cv.get_coherence()
        top_words_all = sum(topics, []); diversity = len(set(top_words_all)) / len(top_words_all) if top_words_all else 0; quality = coherence * diversity
        results.append({"n_topics": n_topics, "min_df": min_df, "n_iter": n_iter_svd, "coherence": coherence, "diversity": diversity, "quality": quality})
    return pd.DataFrame(results)

def run_bertopic(docs, embeddings, tokenized_docs, dictionary, param_grid, n_iter=12):
    print("\n" + "="*60 + "\n🟡 Running BERTopic Hyperparameter Tuning\n" + "="*60)
    vectorizer_model = CountVectorizer(tokenizer=lambda x: x.split(), ngram_range=(1, 2), stop_words=None)
    results = []
    all_combinations = list(itertools.product(param_grid['n_topics'], param_grid['min_topic_size'], param_grid['n_neighbors']))
    param_combinations = random.sample(all_combinations, min(n_iter, len(all_combinations)))
    print(f"Testing {len(param_combinations)} random combinations of {len(all_combinations)} total on {len(docs)} documents.")
    for n_topics, min_topic_size, n_neighbors in tqdm(param_combinations, desc="BERTopic Progress"):
        umap_model = UMAP(n_neighbors=n_neighbors, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
        topic_model = BERTopic(vectorizer_model=vectorizer_model, umap_model=umap_model, language="multilingual", nr_topics=n_topics, min_topic_size=min_topic_size, calculate_probabilities=False)
        topics, _ = topic_model.fit_transform(docs, embeddings)
        bertopic_topics_words = [[word for word, _ in topic_model.get_topic(topic_id)] for topic_id in sorted(topic_model.get_topics().keys()) if topic_id != -1]
        if not bertopic_topics_words: coherence, diversity, quality = 0, 0, 0
        else:
            coherence_model = CoherenceModel(topics=bertopic_topics_words, texts=tokenized_docs, dictionary=dictionary, coherence='c_v')
            coherence = coherence_model.get_coherence()
            unique_words = set(word for topic in bertopic_topics_words for word in topic); total_words = len(bertopic_topics_words) * 10
            diversity = len(unique_words) / total_words if total_words > 0 else 0; quality = (coherence + diversity) / 2
        results.append({"n_topics": n_topics, "min_topic_size": min_topic_size, "n_neighbors": n_neighbors, "coherence": coherence, "diversity": diversity, "quality": quality})
    return pd.DataFrame(results)

# ================== Detailed Plotting Function ==================
def plot_hyperparameter_tuning_results(results_df, model_name, hue_param, style_param):
    print(f"\n📊 Generating detailed hyperparameter tuning plot for {model_name}...")
    fig, axes = plt.subplots(3, 1, figsize=(15, 20), sharex=True); fig.suptitle(f'{model_name} Hyperparameter Tuning Results', fontsize=16, y=0.99)
    metrics = ['quality', 'coherence', 'diversity']
    for i, metric in enumerate(metrics):
        ax = axes[i]
        sns.scatterplot(data=results_df, x='n_topics', y=metric, hue=hue_param, style=style_param, ax=ax, palette='viridis', s=100)
        ax.set_title(f'{model_name} - {metric.capitalize()} vs. Number of Topics'); ax.set_ylabel(f'{metric.capitalize()} Score'); ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax.legend(title=f'{hue_param} / {style_param}'); ax.set_xticks(results_df['n_topics'].unique())
    axes[-1].set_xlabel('Number of Topics'); plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_filename = f"{model_name}_hyperparameter_tuning.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight'); plt.close()
    print(f"✅ Detailed plot saved as '{output_filename}'")

# ================== Main Execution ==================
if __name__ == "__main__":
    print("\n" + "="*60 + "\n📊 TOPIC MODELING COMPARISON\n" + "="*60)
    
    # --- Load and preprocess data with Caching ---
    CACHE_PATH = "cleaned_data.parquet"
    if os.path.exists(CACHE_PATH):
        print(f"⚡️ Loading cached preprocessed data from '{CACHE_PATH}'...")
        df = pd.read_parquet(CACHE_PATH)
    else:
        print("📂 Loading and preprocessing data for the first time...")
        df = pd.read_csv("dataset.csv")
        df["cleaned"] = df["news_detail"].swifter.apply(preprocess)
        df = df[df["cleaned"].str.strip() != ""]
        df.to_parquet(CACHE_PATH)
        print(f"✅ Preprocessed data saved to '{CACHE_PATH}' for future runs.")

    # ================== [OPTIMIZATION] Create a Sample for Faster Tuning ==================
    # SAMPLE_SIZE = min(8000, int(len(df) * 0.2)) 
    # df_sample = df.sample(n=SAMPLE_SIZE, random_state=42)
    # print(f"\n🚀 SPEEDUP: Created a sample of {SAMPLE_SIZE} documents for faster hyperparameter tuning.")
    
    # ================== [FULL DATA MODE] Use all documents for tuning ==================
    df_sample = df.copy()
    SAMPLE_SIZE = len(df_sample)
    print(f"\n🧩 Using the FULL dataset ({SAMPLE_SIZE} documents) for hyperparameter tuning.")
    
    # --- Prepare Data for Models ---
    docs_full = df["cleaned"].tolist()
    docs_sample = df_sample["cleaned"].tolist()
    tokenized_docs_sample = [d.split() for d in docs_sample]
    dictionary_sample = Dictionary(tokenized_docs_sample)
    
    # --- Define Hyperparameter Grids ---
    lda_params = {'n_topics': [5, 10, 15], 'alpha': [0.1, 0.5, 0.9], 'beta': [0.01, 0.1, 0.5]}
    lsa_params = {'n_topics': [5, 10, 15], 'min_df': [2, 5, 10], 'n_iter': [5, 10, 15]}
    bertopic_params = {'n_topics': [5, 10, 15], 'min_topic_size': [10, 20, 30], 'n_neighbors': [15, 25, 35]}

    # --- Pre-calculate embeddings (once for the sample data) ---
    print("\n🧠 Preparing sentence embeddings for the sample data (with caching)...")
    sbert_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda" if torch.cuda.is_available() else "cpu")
    
    if os.path.exists("embeddings_sample.npy"):
        print("⚡️ Loading cached sample embeddings from 'embeddings_sample.npy'...")
        embeddings_sample = np.load("embeddings_sample.npy")
    else:
        print("🧠 Generating new embeddings for the sample data...")
        embeddings_sample = sbert_model.encode(docs_sample, show_progress_bar=True)
        np.save("embeddings_sample.npy", embeddings_sample)
        print("✅ Saved embeddings to 'embeddings_sample.npy' for future runs.")
    
    # --- Run tuning on the SAMPLE data ---
    lda_results = run_lda(docs_sample, tokenized_docs_sample, dictionary_sample, lda_params, n_iter=12)
    lsa_results = run_lsa(docs_sample, tokenized_docs_sample, dictionary_sample, lsa_params, n_iter=12)
    bertopic_results = run_bertopic(docs_sample, embeddings_sample, tokenized_docs_sample, dictionary_sample, bertopic_params, n_iter=12)
    
    # --- Generate Detailed Tuning Plots ---
    plot_hyperparameter_tuning_results(lda_results, "LDA", hue_param='alpha', style_param='beta')
    plot_hyperparameter_tuning_results(lsa_results, "LSA", hue_param='min_df', style_param='n_iter')
    plot_hyperparameter_tuning_results(bertopic_results, "BERTopic", hue_param='min_topic_size', style_param='n_neighbors')

    # ================== [MODIFIED] Display Detailed Tuning Results ==================
    print("\n" + "="*60)
    print("📈 DETAILED TUNING RESULTS (from sample data)")
    print("="*60)

    # Display all LDA results, sorted by best quality
    print("\n🔵 LDA - All Hyperparameter Results:")
    print(lda_results.sort_values(by='quality', ascending=False).to_string())

    # Display all LSA results, sorted by best quality
    print("\n🟢 LSA - All Hyperparameter Results:")
    print(lsa_results.sort_values(by='quality', ascending=False).to_string())

    # Display all BERTopic results, sorted by best quality
    print("\n🟡 BERTopic - All Hyperparameter Results:")
    print(bertopic_results.sort_values(by='quality', ascending=False).to_string())

    # Get the best parameters for use in the next steps
    best_lda_params = lda_results.loc[lda_results["quality"].idxmax()]
    best_lsa_params = lsa_results.loc[lsa_results["quality"].idxmax()]
    best_bertopic_params = bertopic_results.loc[bertopic_results["quality"].idxmax()]

    print("\n" + "="*60)
    print("✨ Best Parameters Selected for Final Models")
    print("="*60)
    print(f"\nSelected for LDA:\n{best_lda_params}\n")
    print(f"\nSelected for LSA:\n{best_lsa_params}\n")
    print(f"\nSelected for BERTopic:\n{best_bertopic_params}\n")
    # ==============================================================================

    # --- Create Final Models on FULL data and Generate Word Clouds ---
    print("\n" + "="*60 + "\n🚂 TRAINING FINAL MODELS ON FULL DATASET\n" + "="*60)
    FONT_PATH = 'THSarabunNew.ttf'
    if not os.path.exists(FONT_PATH):
        print(f"⚠️ Font file not found at '{FONT_PATH}'. Word clouds will not be generated.")
    else:
        # Final LDA model on FULL data
        print("\nCreating final LDA model on full data...")
        best_lda_model = LatentDirichletAllocation(n_components=int(best_lda_params['n_topics']), doc_topic_prior=best_lda_params['alpha'], topic_word_prior=best_lda_params['beta'], random_state=42, learning_method='batch', n_jobs=-1)
        vectorizer_lda = CountVectorizer(tokenizer=lambda x: x.split(), max_df=0.95, min_df=2, ngram_range=(1, 2))
        X_lda = vectorizer_lda.fit_transform(docs_full)
        best_lda_model.fit(X_lda)
        generate_and_save_wordclouds(best_lda_model, "LDA", best_lda_params.to_dict(), docs_full, font_path=FONT_PATH)

        # Final LSA model on FULL data
        print("\nCreating final LSA model on full data...")
        best_lsa_model = TruncatedSVD(n_components=int(best_lsa_params['n_topics']), n_iter=int(best_lsa_params['n_iter']), random_state=42)
        vectorizer_lsa = TfidfVectorizer(tokenizer=lambda x: x.split(), max_df=0.95, min_df=int(best_lsa_params['min_df']), ngram_range=(1, 2))
        X_lsa = vectorizer_lsa.fit_transform(docs_full)
        best_lsa_model.fit_transform(X_lsa)
        generate_and_save_wordclouds(best_lsa_model, "LSA", best_lsa_params.to_dict(), docs_full, font_path=FONT_PATH)

        # Final BERTopic model on FULL data
        print("\nCreating final BERTopic model on full data...")
        print("🧠 Calculating embeddings for the FULL dataset for the final BERTopic model...")
        embeddings_full = sbert_model.encode(docs_full, show_progress_bar=True)
        best_bertopic_model = BERTopic(vectorizer_model=CountVectorizer(tokenizer=lambda x: x.split(), ngram_range=(1, 2)), umap_model=UMAP(n_neighbors=int(best_bertopic_params['n_neighbors']), n_components=5, min_dist=0.0, metric='cosine', random_state=42), language="multilingual", nr_topics=int(best_bertopic_params['n_topics']), min_topic_size=int(best_bertopic_params['min_topic_size']))
        best_bertopic_model.fit_transform(docs_full, embeddings_full)
        generate_and_save_wordclouds(best_bertopic_model, "BERTopic", best_bertopic_params.to_dict(), docs_full, font_path=FONT_PATH)

    # ================== Comparison Plot ==================
    print("\n📊 Generating comparison plot...")
    best_lda_by_topic = lda_results.loc[lda_results.groupby('n_topics')['quality'].idxmax()]
    best_lsa_by_topic = lsa_results.loc[lsa_results.groupby('n_topics')['quality'].idxmax()]
    best_bertopic_by_topic = bertopic_results.loc[bertopic_results.groupby('n_topics')['quality'].idxmax()]
    fig, axes = plt.subplots(2, 2, figsize=(18, 14)); fig.suptitle('Topic Modeling Performance Comparison (Tuned on Sample Data)', fontsize=16)
    def plot_performance(ax, data, title, color):
        ax.plot(data["n_topics"], data["quality"], 's-', label="Best Quality Score", color=color, linewidth=2)
        ax.set_xlabel("Number of Topics"); ax.set_ylabel("Quality Score"); ax.set_title(title, fontsize=12); ax.legend(); ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        ax.set_xticks(data["n_topics"].unique())
        for i, txt in enumerate(data["quality"]):
            ax.annotate(f'{txt:.3f}', (data["n_topics"].iloc[i], data["quality"].iloc[i]), textcoords="offset points", xytext=(0,5), ha='center')
    plot_performance(axes[0, 0], best_lda_by_topic, "LDA Optimal Performance", 'C0')
    plot_performance(axes[0, 1], best_lsa_by_topic, "LSA Optimal Performance", 'C2')
    plot_performance(axes[1, 0], best_bertopic_by_topic, "BERTopic Optimal Performance", 'C1')
    ax_bar = axes[1, 1]
    overall_best_scores = {'LDA': best_lda_params['quality'], 'LSA': best_lsa_params['quality'], 'BERTopic': best_bertopic_params['quality']}
    models, scores = list(overall_best_scores.keys()), list(overall_best_scores.values())
    bars = ax_bar.bar(models, scores, color=['C0', 'C2', 'C1'])
    ax_bar.set_ylabel('Best Quality Score'); ax_bar.set_title('Overall Best Model Comparison', fontsize=12); ax_bar.set_ylim(0, max(scores) * 1.2)
    for bar in bars:
        yval = bar.get_height(); ax_bar.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.4f}', va='bottom', ha='center', fontsize=10)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("topic_modeling_comparison_sample_data.png", dpi=300, bbox_inches='tight')
    print("✅ Plot saved as 'topic_modeling_comparison_sample_data.png'")
    
    # ================== Overall Best Model ==================
    print("\n" + "="*60 + "\n🏆 OVERALL BEST MODEL (from sample data tuning)\n" + "="*60)
    winner = max(overall_best_scores, key=overall_best_scores.get); winner_score = overall_best_scores[winner]
    winner_params = eval(f"best_{winner.lower()}_params")
    print(f"\n🥇 Winner: {winner} with {int(winner_params['n_topics'])} topics")
    print(f"   Best Quality Score: {winner_score:.4f}")
    print("\nFull parameters for the winning model:\n" + str(winner_params))
    print("\n" + "="*60)

    print("\n" + "="*60)
    print("🚀 STARTING NEWS RECOMMENDATION SYSTEM")
    print("="*60)
    try:
        # Import ระบบแนะนำข่าว
        from news_recommender import build_recommendation_system, NewsRecommender
        
        # สร้างระบบแนะนำข่าว
        recommender = build_recommendation_system(
            df=df,
            embeddings_full=embeddings_full,
            best_bertopic_model=best_bertopic_model,
            sbert_model=sbert_model,
            save_files=True,    
        )
        
        print("\n✅ News Recommendation System initialized successfully!")
        print("\nคุณสามารถใช้งาน recommender ได้ดังนี้:")
        print("  - recommender.recommend_by_index(news_index)")
        print("  - recommender.recommend_by_text(text, sbert_model)")
        print("  - recommender.get_topic_based_recommendations(topic_id, best_bertopic_model)")
        print("  - recommender.get_diverse_recommendations(news_index, best_bertopic_model)")
        
    except ImportError:
        print("⚠️ ไม่พบไฟล์ news_recommender.py")
        print("กรุณาวางไฟล์ news_recommender.py ในโฟลเดอร์เดียวกับ main.py")
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {e}")
    
    print("\n" + "="*60)
    print("✅ PROGRAM COMPLETED")
    print("="*60)