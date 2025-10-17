# 📰 Thai News Topic Modeling Comparison

A comprehensive comparison of three topic modeling approaches (LDA, LSA, and BERTopic) for Thai news articles with automated hyperparameter tuning and visualization.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Pipeline](#project-pipeline)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Output Files](#output-files)
- [Requirements](#requirements)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements and compares three popular topic modeling techniques on Thai news articles:

- **LDA** (Latent Dirichlet Allocation) - Probabilistic generative model
- **LSA** (Latent Semantic Analysis) - Matrix factorization approach
- **BERTopic** - Transformer-based neural topic modeling

The system automatically performs hyperparameter tuning, generates word clouds for each topic, and provides comprehensive performance comparisons.

## ✨ Features

- 🔍 **Automated Hyperparameter Tuning**: Random search across multiple parameter combinations
- 🇹🇭 **Thai Language Support**: Specialized preprocessing using PyThaiNLP
- 📊 **Comprehensive Evaluation**: Multiple metrics including coherence, diversity, and quality scores
- 🎨 **Visual Outputs**: Word clouds and performance comparison plots
- ⚡ **Optimized Performance**: Caching mechanisms for preprocessing and embeddings
- 🔄 **Reproducible Results**: Fixed random seeds for consistent experiments

## 📦 Dataset

The project uses a Thai news article dataset containing news details in Thai language.

**Download Dataset**: [Google Drive Link](https://drive.google.com/drive/folders/18ZEPQYPVNbtPa8vNuCjgpFjCtOLKRP9B?usp=sharing)

### Dataset Structure
```
dataset.csv
├── news_detail (column) - Thai news article text
└── [other columns]
```

**Instructions**:
1. Download `dataset.csv` from the Google Drive link above
2. Place the file in the project root directory
3. The script will automatically preprocess and cache the data

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/thai-topic-modeling.git
cd thai-topic-modeling
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Thai Font (Required for Word Clouds)
Download `THSarabunNew.ttf` and place it in the project root directory.

**Font Download**: [THSarabunNew.ttf](https://www.f0nt.com/release/th-sarabun-new/)

### 5. Download PyThaiNLP Corpus Data
```bash
python -m pythainlp.corpus install
```

## 💻 Usage

### Basic Run
```bash
python main.py
```

### Expected Runtime
- First run (with preprocessing): ~30-60 minutes
- Subsequent runs (with cache): ~15-30 minutes
- Time varies based on dataset size and hardware

### Output
The script will generate:
- Preprocessed data cache (`cleaned_data.parquet`)
- Word cloud images for each model (`wordclouds/*/topic_*.png`)
- Hyperparameter tuning plots (`*_hyperparameter_tuning.png`)
- Performance comparison plot (`topic_modeling_comparison_sample_data.png`)
- Console output with detailed results

## 🔄 Project Pipeline

```
┌─────────────────────┐
│   Load Dataset      │
│   (dataset.csv)     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Text Preprocessing  │
│ • Normalization     │
│ • Tokenization      │
│ • Stopword Removal  │
│ • Filter Valid Words│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Feature Extraction  │
│ • CountVectorizer   │
│ • TF-IDF Vectorizer │
│ • SBERT Embeddings  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│   Hyperparameter Tuning             │
│ ┌──────┐ ┌──────┐ ┌──────────┐     │
│ │ LDA  │ │ LSA  │ │ BERTopic │     │
│ └──────┘ └──────┘ └──────────┘     │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────┐
│ Model Evaluation    │
│ • Coherence Score   │
│ • Diversity Score   │
│ • Quality Score     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│Train Final Models   │
│(Best Parameters)    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Generate Outputs   │
│ • Word Clouds       │
│ • Comparison Plots  │
│ • Performance Tables│
└─────────────────────┘
```

## 📊 Evaluation Metrics

### 1. Topic Coherence (C_v)
Measures semantic similarity between high-scoring words in topics using word co-occurrence patterns.

**Higher is better** - Indicates human-interpretable topics

### 2. Topic Diversity
```
Diversity = Unique words across all topics / Total words in all topics
```

**Higher is better** - Indicates distinct, non-overlapping topics

### 3. Quality Score
```
Quality Score = Coherence × Diversity
```

**Combined metric** balancing both coherence and diversity

## 🏆 Results

Based on experimental results:

| Model    | Topics | Coherence | Diversity | Quality Score |
|----------|--------|-----------|-----------|---------------|
| LDA      | 10     | 0.545     | 0.867     | 0.473         |
| LSA      | 15     | 0.498     | 0.878     | 0.437         |
| **BERTopic** | **15** | **0.598** | **0.945** | **0.772** 🥇 |

### Key Findings:
- ✅ **BERTopic** achieves the highest quality score (0.772)
- ✅ Best balance between coherence and topic diversity
- ✅ Leverages transformer-based embeddings for better semantic understanding

## 📁 Output Files

### Directory Structure
```
project/
├── wordclouds/
│   ├── LDA_wordclouds/
│   │   ├── topic_1.png
│   │   ├── topic_2.png
│   │   └── ...
│   ├── LSA_wordclouds/
│   │   └── ...
│   └── BERTopic_wordclouds/
│       └── ...
├── cache_*.pkl                          # Cached word sets
├── cleaned_data.parquet                 # Preprocessed data cache
├── embeddings_sample.npy                # Cached embeddings
├── LDA_hyperparameter_tuning.png        # LDA tuning plot
├── LSA_hyperparameter_tuning.png        # LSA tuning plot
├── BERTopic_hyperparameter_tuning.png   # BERTopic tuning plot
└── topic_modeling_comparison_sample_data.png  # Final comparison
```

## 📋 Requirements

### Python Packages
```
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
torch>=1.9.0
sentence-transformers>=2.0.0
bertopic>=0.9.0
pythainlp>=2.3.0
gensim>=4.0.0
wordcloud>=1.8.0
umap-learn>=0.5.0
swifter>=1.0.0
tqdm>=4.62.0
```

See `requirements.txt` for complete list with versions.

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: Optional but recommended for faster embedding computation
- **Storage**: ~2GB for caches and outputs

## 🔧 Configuration

### Adjusting Hyperparameter Search Space

Edit the parameter grids in `main.py`:

```python
lda_params = {
    'n_topics': [5, 10, 15, 20],      # Add more topic numbers
    'alpha': [0.1, 0.5, 0.9],
    'beta': [0.01, 0.1, 0.5]
}

lsa_params = {
    'n_topics': [5, 10, 15, 20],
    'min_df': [2, 5, 10],
    'n_iter': [5, 10, 15]
}

bertopic_params = {
    'n_topics': [5, 10, 15, 20],
    'min_topic_size': [10, 20, 30],
    'n_neighbors': [15, 25, 35]
}
```

### Adjusting Sample Size

To speed up experimentation with smaller datasets:

```python
# Uncomment lines 179-181 in run_c3.py
SAMPLE_SIZE = min(8000, int(len(df) * 0.2)) 
df_sample = df.sample(n=SAMPLE_SIZE, random_state=42)
```

### Number of Random Iterations

Adjust `n_iter` parameter in model training functions:

```python
lda_results = run_lda(..., n_iter=24)  # Default: 12
lsa_results = run_lsa(..., n_iter=24)
bertopic_results = run_bertopic(..., n_iter=24)
```

## 🐛 Troubleshooting

### Common Issues

**1. Font Not Found Error**
```
Solution: Download THSarabunNew.ttf and place in project root
```

**2. Out of Memory Error**
```
Solution: Reduce sample size or use GPU for embeddings
```

**3. PyThaiNLP Corpus Missing**
```bash
python -m pythainlp.corpus install
```

**4. CUDA Out of Memory (GPU)**
```python
# Force CPU usage in run_c3.py
sbert_model = SentenceTransformer("...", device="cpu")
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Steps to Contribute:
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📚 References

### Libraries & Tools
- [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) - Thai NLP library
- [Scikit-learn](https://scikit-learn.org/) - Machine learning library
- [BERTopic](https://github.com/MaartenGr/BERTopic) - Neural topic modeling
- [Sentence Transformers](https://www.sbert.net/) - Multilingual embeddings

### Research Papers
- Blei, D. M., et al. (2003). [Latent Dirichlet Allocation](https://jmlr.org/papers/v3/blei03a.html). JMLR.
- Deerwester, S., et al. (1990). Indexing by Latent Semantic Analysis. JASIS.
- Grootendorst, M. (2022). [BERTopic: Neural Topic Modeling](https://arxiv.org/abs/2203.05794). arXiv.
- Albarrak, M., Pergola, G., & Jhumka, A. (n.d.). U-BERTopic: An urgency-aware bert-topic modeling approach for detecting cybersecurity issues via social -- media. ACL Anthology.
- Qin, S., Zhang, M., Hu, H., & Li, G. (2025). A joint-training topic model for social media texts. Humanities and Social Sciences Communications, 12(1). 

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- bell77m - [GitHub Profile](https://github.com/bell77m)
- PanzerTurtle - [GitHub Profile](https://github.com/PanzerTurtle)

## 🙏 Acknowledgments

- PyThaiNLP team for excellent Thai language processing tools
- BERTopic developers for the innovative topic modeling framework
- Thai news dataset contributors

---

**⭐ If you find this project useful, please consider giving it a star!**

For questions or issues, please open an issue on GitHub.
