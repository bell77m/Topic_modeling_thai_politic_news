# Thai News Topic Modeling & Recommendation System

A comprehensive Python system for topic modeling and news recommendation using advanced NLP techniques on Thai language news articles.

## Overview

This project implements three topic modeling approaches (LDA, LSA, and BERTopic) to analyze Thai news articles, with automatic hyperparameter tuning and a built-in news recommendation engine based on semantic similarity.

## Features

- **Multiple Topic Modeling Algorithms**
  - Latent Dirichletallocation (LDA)
  - Latent Semantic Analysis (LSA)
  - BERTopic (neural topic modeling)

- **Automatic Hyperparameter Tuning**
  - Grid search with random sampling
  - Quality metrics: coherence, diversity, and composite quality score
  - Detailed performance visualizations

- **Thai Language Processing**
  - Thai text tokenization and normalization
  - Stopwords and frequency-based filtering
  - Support for Thai syllables, family names, and proper nouns

- **News Recommendation System**
  - Similarity-based recommendations using sentence embeddings
  - Content-based filtering for personalized suggestions
  - Multiple recommendation strategies

- **Caching & Optimization**
  - Pre-computed embeddings cache
  - Processed data caching with Parquet
  - Configurable sample size for faster tuning

## Installation

### Requirements
- Python 3.8+
- CUDA-capable GPU (recommended for faster processing)

### Setup

1. Clone the repository and navigate to the directory:
```bash
cd thai-news-topic-modeling
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download Thai font and dataset files:

   **Option A: Download from Google Drive**
   - Download all required files from: https://drive.google.com/drive/folders/18ZEPQYPVNbtPa8vNuCjgpFjCtOLKRP9B?usp=sharing
   - Extract and place files in the project root directory

   **Option B: Manual setup**
   - Download Thai font: `THSarabunNew.ttf`
   - Prepare your `dataset.csv` with news articles
   - Place both in the project root directory

## Project Structure

```
├── main.py                    # Main topic modeling pipeline
├── news_recommender.py        # Recommendation system implementation
├── usage.py                   # Example usage of the recommender
├── requirements.txt           # Python dependencies
└── README.md                  # This file

# Generated files (created during execution)
├── cleaned_data.parquet       # Cached preprocessed data
├── embeddings_sample.npy      # Cached sample embeddings
├── news_similarity_matrix.npy # Pre-computed similarity matrix
├── news_recommender.pkl       # Serialized recommender object
├── wordclouds/                # Generated word clouds for each topic
│   ├── LDA_wordclouds/
│   ├── LSA_wordclouds/
│   └── BERTopic_wordclouds/
└── *.png                      # Generated plots and visualizations
```

## Usage

### Quick Start: Run Full Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess Thai news articles from `dataset.csv`
2. Perform hyperparameter tuning on LDA, LSA, and BERTopic
3. Train final models on the full dataset
4. Generate word clouds for all topics
5. Create comparison visualizations
6. Initialize the recommendation system

### Configuration

Edit hyperparameter grids in `main.py`:

```python
lda_params = {'n_topics': [5, 10, 15], 'alpha': [0.1, 0.5, 0.9], 'beta': [0.01, 0.1, 0.5]}
lsa_params = {'n_topics': [5, 10, 15], 'min_df': [2, 5, 10], 'n_iter': [5, 10, 15]}
bertopic_params = {'n_topics': [5, 10, 15], 'min_topic_size': [10, 20, 30], 'n_neighbors': [15, 25, 35]}
```

Adjust sample size for faster/slower tuning:

```python
SAMPLE_SIZE = min(8000, int(len(df) * 0.2))  # For faster tuning on a sample
# or
df_sample = df.copy()  # Use all data (default in current code)
```

### Using the Recommendation System

```python
from news_recommender import NewsRecommender
import pandas as pd
from sentence_transformers import SentenceTransformer

# Load saved recommender
recommender = NewsRecommender.load("news_recommender.pkl")
df = pd.read_parquet("cleaned_data.parquet")
sbert_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Recommend similar news by article index
recommendations = recommender.recommend_by_index(news_index=42)
recommender.display_recommendations(recommendations, original_index=42)

# Recommend based on custom text
custom_text = "ข่าวเกี่ยวกับการเมืองไทย"
recommendations = recommender.recommend_by_text(custom_text, sbert_model)
recommender.display_recommendations(recommendations)
```

See `usage.py` for a complete example.

## Data Format

The input dataset should be a CSV file named `dataset.csv` with the following structure:

```csv
news_detail
"ข่าวข้อที่ 1 เกี่ยวกับ..."
"ข่าวข้อที่ 2 เกี่ยวกับ..."
...
```

The system will automatically:
- Preprocess the text (tokenization, normalization, stopword removal)
- Create a cleaned version in the `cleaned` column
- Cache the preprocessed data for future runs

## Output Files

### Visualizations
- `LDA_hyperparameter_tuning.png` - Detailed LDA hyperparameter performance
- `LSA_hyperparameter_tuning.png` - Detailed LSA hyperparameter performance
- `BERTopic_hyperparameter_tuning.png` - Detailed BERTopic hyperparameter performance
- `topic_modeling_comparison_sample_data.png` - Overall model comparison

### Word Clouds
- `wordclouds/LDA_wordclouds/topic_*.png` - Topic visualization for LDA
- `wordclouds/LSA_wordclouds/topic_*.png` - Topic visualization for LSA
- `wordclouds/BERTopic_wordclouds/topic_*.png` - Topic visualization for BERTopic

### Data & Models
- `cleaned_data.parquet` - Preprocessed news articles
- `embeddings_sample.npy` - Sentence embeddings for sample data
- `news_similarity_matrix.npy` - Pre-computed cosine similarity matrix
- `news_recommender.pkl` - Serialized recommender object

## Key Components

### Preprocessing (`main.py`)
- Thai text normalization and tokenization via PyThaiNLP
- Removes stopwords and low-frequency terms
- Filters for valid Thai words and syllables
- Cached for efficiency

### Topic Modeling Algorithms

**LDA (Latent Dirichlet Allocation)**
- Traditional probabilistic topic model
- Parameters: `n_topics`, `alpha` (document-topic prior), `beta` (topic-word prior)
- Good for interpretability and understanding document-topic relationships

**LSA (Latent Semantic Analysis)**
- Matrix factorization-based approach
- Parameters: `n_topics`, `min_df` (minimum document frequency), `n_iter` (SVD iterations)
- Fast and efficient for large datasets

**BERTopic**
- Neural topic modeling using transformer embeddings
- Parameters: `n_topics`, `min_topic_size`, `n_neighbors` (UMAP parameter)
- Best for capturing semantic meaning and context

### Evaluation Metrics

- **Coherence Score (C_V)** - Measures semantic consistency of topics (0-1, higher is better)
- **Diversity Score** - Measures uniqueness of top words across topics (0-1, higher is better)
- **Quality Score** - Composite metric combining coherence and diversity

## Performance Tips

1. **Use GPU** - Sentence transformer embedding generation is significantly faster with CUDA
2. **Sample for Tuning** - Tune on a sample first, then retrain on full data for best results
3. **Caching** - The system automatically caches embeddings and preprocessed data
4. **Parallel Processing** - LDA uses all available CPU cores (`n_jobs=-1`)

## Troubleshooting

### Missing Font File
If word clouds fail to generate:
- Download Thai font: `THSarabunNew.ttf`
- Place in project root directory
- Or install system font and update `FONT_PATH` in `main.py`

### Out of Memory
- Reduce `SAMPLE_SIZE` in `main.py`
- Reduce embeddings batch size in `sbert_model.encode()`
- Use CPU instead of GPU

### CUDA Issues
- Ensure PyTorch is installed with CUDA support
- Check NVIDIA GPU drivers are updated
- Fall back to CPU by removing CUDA device specification

## Dependencies

Key packages:
- `bertopic` - Neural topic modeling
- `sentence-transformers` - Pre-trained embeddings
- `pythainlp` - Thai language processing
- `scikit-learn` - Machine learning utilities
- `torch` - Deep learning framework
- `gensim` - Topic modeling tools
- `umap-learn` - Dimensionality reduction
- `matplotlib`, `seaborn` - Visualization

See `requirements.txt` for complete list.

---

**Last Updated:** October 2025
