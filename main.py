
# AI-Powered News Archive Search System

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Step 1: Load dataset
# -------------------------------
def load_data(file_path):
    df = pd.read_csv(file_path)
    
    # Keep essential columns
    if 'content' in df.columns:
        df = df[['content']]
    elif 'text' in df.columns:
        df = df[['text']]
        df.rename(columns={'text': 'content'}, inplace=True)

    df = df.dropna().reset_index(drop=True)
    return df


# -------------------------------
# Step 2: Generate embeddings
# -------------------------------
def create_embeddings(df):
    print("Loading NLP model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Generating embeddings (this may take a minute)...")
    embeddings = model.encode(df['content'].tolist(), show_progress_bar=True)
    
    return model, embeddings


# -------------------------------
# Step 3: Search function
# -------------------------------
def search_articles(query, model, embeddings, df, top_k=5):
    
    query_embedding = model.encode([query])
    
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    results = df.iloc[top_indices]
    
    return results


