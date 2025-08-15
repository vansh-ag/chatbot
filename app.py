import streamlit as st
import json
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from dotenv import load_dotenv

st.set_page_config(page_title="🛒 Personalized Recommender", layout="centered")
# Load environment variables (for API key)
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# demo change
# Load the model once
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# Load products
with open("products.json", "r", encoding="utf-8") as f:
    products = json.load(f)

# Recommendation function
def recommend_products(query, top_k=5):
    query_embedding = model.encode([query])[0]
    results = []

    for product in products:
        desc = f"{product.get('name', '')} {product.get('features', '')}"
        product_embedding = model.encode([desc])[0]
        similarity = cosine_similarity([query_embedding], [product_embedding])[0][0]
        results.append((product, similarity))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]

# Explanation via Groq LLaMA-3
def explain_with_llama(product, query):
    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    messages = [
        {"role": "system", "content": "You are a helpful shopping assistant for an Indian D2C brand."},
        {"role": "user", "content": f"Explain why '{product['name']}' is a good match for the query: '{query}'. Consider its features: {product['features']}, price ₹{product['price']}, and tags: {', '.join(product['tags'])}."}
    ]

    payload = {
        "model": "llama3-8b-8192",
        "messages": messages,
        "temperature": 0.7
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"LLM Error: {response.status_code} - {response.text}"
    except Exception as e:
        return f"LLM Exception: {str(e)}"

# Streamlit UI


st.title("🛍️ Personalized E-Commerce Recommender Bot")
st.markdown("#### What are you looking for today?")

query = st.text_input("Type your needs (e.g., 'vegan snacks under ₹300')")

if query:
    with st.spinner("Finding the best matches..."):
        top_matches = recommend_products(query)

        st.markdown("---")
        st.subheader("🔎 Assistant Recommendation")

        for product, score in top_matches:
            st.markdown(f"**🛒 {product['name']}** — ₹{product['price']}")
            st.markdown(f"**Tags:** `{', '.join(product['tags'])}`")
            st.markdown(f"**Features:** {product['features']}")
            st.markdown(f"**Match Score:** {round(score * 100)}%")
            with st.expander("💡 Why it's perfect?"):
                explanation = explain_with_llama(product, query)
                st.markdown(explanation)
            st.markdown("---")
