import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# LOAD DATA
# -------------------------------
products_df = pd.read_csv("products_df.csv")
ratings_df = pd.read_csv("ratings_df.csv")

products_df['product_id'] = products_df['product_id'].astype(str)
ratings_df['product_id'] = ratings_df['product_id'].astype(str)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

product_index = pd.Series(
    products_df.index,
    index=products_df['product_id']
)

# -------------------------------
# RECOMMENDATION FUNCTIONS
# -------------------------------
def content_based_recommend(product_id, top_k=5):
    if product_id not in product_index:
        return pd.DataFrame()

    idx = product_index[product_id]
    sim_scores = cosine_similarity(
        tfidf_matrix[idx], tfidf_matrix
    ).flatten()

    top_indices = sim_scores.argsort()[-top_k-1:-1][::-1]
    return products_df.iloc[top_indices][['product_id', 'title']]

def popular_recommend(top_k=5):
    popularity = ratings_df.groupby('product_id').agg(
        avg_rating=('rating', 'mean'),
        count=('rating', 'count')
    ).reset_index()

    popularity['score'] = popularity['avg_rating'] * popularity['count']

    top = popularity.sort_values(
        'score', ascending=False
    ).head(top_k)

    return products_df[
        products_df['product_id'].isin(top['product_id'])
    ][['product_id', 'title']]

def category_recommend(category, top_k=5):
    return products_df[
        products_df['categories'].str.contains(
            category, case=False, na=False
        )
    ][['product_id', 'title']].head(top_k)

def hybrid_recommend(product_id=None, category=None, top_k=5):
    if product_id:
        return content_based_recommend(product_id, top_k), \
               "Similar to the product you viewed"

    elif category:
        return category_recommend(category, top_k), \
               "Popular in this category"

    else:
        return popular_recommend(top_k), \
               "Trending among users"

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="Elista Recommender", layout="centered")

st.title("🛒 Elista: E-commerce Recommendation System")
st.write("Hybrid Recommendation with Cold-Start Handling")

option = st.radio(
    "Choose recommendation type:",
    ("Product-based", "Category-based", "Cold-start (Popular)")
)

if option == "Product-based":
    product_map = dict(
        zip(products_df['title'], products_df['product_id'])
    )
    selected_title = st.selectbox(
        "Select a product",
        products_df['title']
    )
    pid = product_map[selected_title]
    recs, reason = hybrid_recommend(product_id=pid)

elif option == "Category-based":
    category = st.text_input(
        "Enter category (e.g. Electronics)"
    )
    if category:
        recs, reason = hybrid_recommend(category=category)
    else:
        recs = None

else:
    recs, reason = hybrid_recommend()

if recs is not None and len(recs) > 0:
    st.subheader("Recommended Products")
    st.write(f"**Reason:** {reason}")
    st.table(recs)
