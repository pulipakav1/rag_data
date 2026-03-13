import sys
sys.path.insert(0, "/app")

import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://api:8000")

#  Page config 
st.set_page_config(
    page_title="Olist Review Intelligence",
    page_icon="🛍️",
    layout="wide"
)

#  Header
st.title("🛍️ Olist Review Intelligence")
st.caption("RAG-powered Q&A over 100,000+ real Brazilian e-commerce customer reviews")

# Sidebar
with st.sidebar:
    st.header("⚙️ Search Settings")

    top_k = st.slider("Reviews to retrieve", min_value=3, max_value=10, value=5)

    filter_category = st.selectbox(
        "Filter by category",
        ["All", "health_beauty", "sports_leisure", "computers_accessories",
         "furniture_decor", "housewares", "watches_gifts", "telephony",
         "bed_bath_table", "auto", "electronics"]
    )

    filter_score = st.selectbox(
        "Minimum review score",
        ["All", "1", "2", "3", "4", "5"]
    )

    st.divider()

    # Index stats
    st.header("📊 Index Stats")
    try:
        r = requests.get(f"{API_URL}/stats", timeout=5)
        if r.status_code == 200:
            s = r.json()
            st.metric("Total Vectors", f"{s['total_vectors']:,}")
            st.metric("Index", s["index_name"])
            st.metric("Dimensions", s["dimension"])
    except:
        st.warning("API not reachable")

    st.divider()

    # Suggested questions
    st.header("💡 Try asking")
    questions = [
        "What are customers saying about late deliveries?",
        "Which product categories have the most complaints?",
        "What do customers love about electronics?",
        "Why are customers giving 1-star reviews?",
        "What are common issues with furniture orders?",
    ]
    for q in questions:
        if st.button(q, use_container_width=True):
            st.session_state.suggested_question = q

#  Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander(f"📄 View {len(msg['sources'])} source reviews"):
                for i, src in enumerate(msg["sources"], 1):
                    score_color = "🟢" if src["review_score"] >= 4 else "🟡" if src["review_score"] == 3 else "🔴"
                    st.markdown(
                        f"**Review {i}** — {score_color} {src['review_score']}/5 stars | "
                        f"📦 {src['category']} | "
                        f"🔍 Similarity: {src['similarity_score']:.3f}"
                    )
                    st.markdown(f"> {src['review_text']}")
                    st.divider()

#  Input 
default_input = ""
if "suggested_question" in st.session_state:
    default_input = st.session_state.pop("suggested_question")

question = st.chat_input("Ask anything about Olist customer reviews...")

if question or default_input:
    question = question or default_input

    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Build request
    payload = {"question": question, "top_k": top_k}
    if filter_category != "All":
        payload["filter_category"] = filter_category
    if filter_score != "All":
        payload["filter_min_score"] = int(filter_score)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Searching reviews and generating answer..."):
            try:
                r = requests.post(
                    f"{API_URL}/query",
                    json=payload,
                    timeout=30
                )
                if r.status_code == 200:
                    data = r.json()
                    answer  = data["answer"]
                    sources = data["sources"]

                    st.markdown(answer)

                    with st.expander(f"📄 View {len(sources)} source reviews"):
                        for i, src in enumerate(sources, 1):
                            score_color = "🟢" if src["review_score"] >= 4 else "🟡" if src["review_score"] == 3 else "🔴"
                            st.markdown(
                                f"**Review {i}** — {score_color} {src['review_score']}/5 stars | "
                                f"📦 {src['category']} | "
                                f"🔍 Similarity: {src['similarity_score']:.3f}"
                            )
                            st.markdown(f"> {src['review_text']}")
                            st.divider()

                    st.session_state.messages.append({
                        "role":    "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                else:
                    st.error(f"API error: {r.status_code} — {r.text}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure all containers are running.")
            except Exception as e:
                st.error(f"Error: {e}")
