# news_recommender.py
# ระบบแนะนำข่าวอัตโนมัติโดยใช้ embeddings จาก BERTopic

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

class NewsRecommender:

    def __init__(self, embeddings, df, top_n=5):

        self.embeddings = embeddings
        self.df = df.reset_index(drop=True)
        self.top_n = top_n
        self.similarity_matrix = None
        
    def calculate_similarity_matrix(self):
  
        print("\n" + "="*60)
        print("🔍 Calculating similarity matrix for all news articles...")
        print("="*60)
        
        self.similarity_matrix = cosine_similarity(self.embeddings)
        print(f"✅ Similarity matrix calculated: {self.similarity_matrix.shape}")
        
        return self.similarity_matrix
    
    def recommend_by_index(self, news_index, exclude_self=True):

        if self.similarity_matrix is None:
            self.calculate_similarity_matrix()
        
        if news_index >= len(self.df):
            print(f"⚠️ Error: Index {news_index} out of range (max: {len(self.df)-1})")
            return pd.DataFrame()
        
        # หาค่า similarity ของข่าวที่เลือก
        similarities = self.similarity_matrix[news_index]
        
        # เรียงลำดับจากมากไปน้อย
        similar_indices = similarities.argsort()[::-1]
        
        # ตัดตัวเองออก (ถ้าต้องการ)
        if exclude_self:
            similar_indices = similar_indices[1:self.top_n+1]
        else:
            similar_indices = similar_indices[:self.top_n]
        
        # สร้าง DataFrame สำหรับผลลัพธ์
        recommendations = self.df.iloc[similar_indices].copy()
        recommendations['similarity_score'] = similarities[similar_indices]
        recommendations['recommended_index'] = similar_indices
        
        return recommendations
    
    def recommend_by_text(self, text, sbert_model):
        # สร้าง embedding สำหรับข้อความใหม่
        new_embedding = sbert_model.encode([text])
        
        # คำนวณ similarity กับข่าวทั้งหมด
        similarities = cosine_similarity(new_embedding, self.embeddings)[0]
        
        # เรียงลำดับจากมากไปน้อย
        similar_indices = similarities.argsort()[::-1][:self.top_n]
        
        # สร้าง DataFrame สำหรับผลลัพธ์
        recommendations = self.df.iloc[similar_indices].copy()
        recommendations['similarity_score'] = similarities[similar_indices]
        recommendations['recommended_index'] = similar_indices
        
        return recommendations
    

    
    def display_recommendations(self, recommendations, original_index=None, show_full_text=False):

        print("\n" + "="*60)
        print("📰 ข่าวที่แนะนำ (Recommended News)")
        print("="*60)
        
        if original_index is not None and original_index < len(self.df):
            print("\n🔖 ข่าวต้นฉบับ:")
            print(f"   Index: {original_index}")
            if 'news_detail' in self.df.columns:
                detail = self.df.iloc[original_index]['news_detail']
                if show_full_text:
                    print(f"   เนื้อหา: {detail}")
                else:
                    print(f"   เนื้อหา: {detail[:200]}...")
            if 'cleaned' in self.df.columns:
                cleaned = self.df.iloc[original_index]['cleaned']
                if show_full_text:
                    print(f"   คำที่ประมวลผล: {cleaned}")
                else:
                    print(f"   คำที่ประมวลผล: {cleaned[:150]}...")
            print()
        
        if len(recommendations) == 0:
            print("⚠️ ไม่พบข่าวที่แนะนำ")
            return
        
        for idx, (_, row) in enumerate(recommendations.iterrows(), 1):
            print(f"\n🔸 อันดับ {idx}")
            
            if 'recommended_index' in row:
                print(f"   Index: {row['recommended_index']}")
            
            if 'similarity_score' in row:
                print(f"   ความคล้าย: {row['similarity_score']:.4f}")
            
            if 'diversity_score' in row:
                print(f"   ความหลากหลาย: {row['diversity_score']:.4f}")
            
            if 'adjusted_score' in row:
                print(f"   คะแนนรวม: {row['adjusted_score']:.4f}")
            
            if 'news_detail' in row:
                detail = row['news_detail']
                if show_full_text:
                    print(f"   เนื้อหา: {detail}")
                else:
                    print(f"   เนื้อหา: {detail[:200]}...")
            
            if 'cleaned' in row:
                cleaned = row['cleaned']
                if show_full_text:
                    print(f"   คำที่ประมวลผล: {cleaned}")
                else:
                    print(f"   คำที่ประมวลผล: {cleaned[:150]}...")
            
            print("-" * 60)
    
    def save(self, filepath="news_recommender.pkl"):
        """บันทึก recommender object"""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"✅ Recommender saved to '{filepath}'")
    
    @staticmethod
    def load(filepath="news_recommender.pkl"):
        """โหลด recommender object"""
        with open(filepath, 'rb') as f:
            recommender = pickle.load(f)
        print(f"✅ Recommender loaded from '{filepath}'")
        return recommender


def build_recommendation_system(df, embeddings_full, best_bertopic_model, sbert_model, 
                               save_files=True):
    print("\n" + "="*60)
    print("🎯 BUILDING NEWS RECOMMENDATION SYSTEM")
    print("="*60)
    
    # สร้าง recommender
    recommender = NewsRecommender(embeddings_full, df, top_n=5)
    
    # คำนวณ similarity matrix
    recommender.calculate_similarity_matrix()
    
    # บันทึกไฟล์
    if save_files:
        print("\n💾 Saving files...")
        np.save("news_similarity_matrix.npy", recommender.similarity_matrix)
        print("✅ Similarity matrix saved as 'news_similarity_matrix.npy'")
        
        recommender.save("news_recommender.pkl")
        
    return recommender
