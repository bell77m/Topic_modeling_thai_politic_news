import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from news_recommender import NewsRecommender
from bertopic import BERTopic

def load_saved_models():
    
    print("\n" + "="*60)
    print("📂 Loading saved models and data...")
    print("="*60)
    

    print("📊 Loading preprocessed data...")
    df = pd.read_parquet("cleaned_data.parquet")
    print(f"✅ Loaded {len(df)} news articles")
    

    print("\n🔧 Loading recommender...")
    recommender = NewsRecommender.load("news_recommender.pkl")
    print(f"✅ Recommender ready with {len(recommender.df)} articles")
    

    print("\n🧠 Loading SBERT model...")
    sbert_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")
    print("✅ SBERT model loaded")

    bertopic_model = None
    try:
        print("\n🔍 Loading BERTopic model...")
        bertopic_model = BERTopic.load("best_bertopic_model")
        print("✅ BERTopic model loaded")
    except:
        print("⚠️ BERTopic model not found (skip topic-based recommendations)")
    
    return recommender, df, sbert_model, bertopic_model





def recommend_by_text(recommender, sbert_model, text):

    print("\n" + "="*60)
    print("📋 Example 2: Recommend by Custom Text")
    print("="*60)
    
    custom_text = text
    
    print(f"\n🔍 Finding news similar to: '{custom_text}'")
    recommendations = recommender.recommend_by_text(custom_text, sbert_model)
    
    recommender.display_recommendations(recommendations)
    
    return recommendations



if __name__ == "__main__":

    recommender, df, sbert_model, bertopic_model = load_saved_models()
    recommend_by_text(recommender, sbert_model, "เขมร รัฐบาล นายก กัมพูชา ชายแดน")

