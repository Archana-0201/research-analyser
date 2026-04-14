import streamlit as st

st.title("🧠 Research Novelty Analyzer")
st.write("App started successfully ✅")

@st.cache_resource
def load_models():
    from sentence_transformers import SentenceTransformer
    from transformers import pipeline

    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    generator = pipeline(
        "text-generation",
        model="google/flan-t5-small",
        return_full_text=False,
    )

    return embed_model, generator

model, generator = load_models()

user_input = st.text_area("Enter your research idea:")

if st.button("Analyze"):
    if not user_input or not user_input.strip():
        st.warning("Please enter your research idea before analyzing.")
    else:
        with st.spinner("Analyzing... please wait"):
            import arxiv
            import faiss
            import numpy as np

            # -------- Fetch Papers --------
            def fetch_papers(query, max_results=5):
                search = arxiv.Search(
                    query=f"ti:{query} OR abs:{query} AND cat:cs.AI",
                    max_results=max_results,
                    sort_by=arxiv.SortCriterion.Relevance
                )

                papers = []
                for result in search.results():
                    papers.append({
                        "title": result.title,
                        "summary": result.summary
                    })

                return papers

            papers = fetch_papers(user_input)
            st.write("📄 Papers fetched:", len(papers))

            if not papers:
                st.warning("No papers were found for that idea.")
                result = "No analysis could be generated because no papers were found."
            else:
                # -------- Embeddings --------
                docs = [p["title"] + " " + p["summary"] for p in papers]
                embeddings = model.encode(docs, convert_to_numpy=True)
                embeddings = np.array(embeddings, dtype=np.float32)

                index = faiss.IndexFlatL2(embeddings.shape[1])
                index.add(embeddings)

                query_embedding = model.encode([user_input], convert_to_numpy=True).astype(np.float32)
                _, top_ids = index.search(query_embedding, min(2, len(papers)))
                papers = [papers[i] for i in top_ids[0] if i != -1]

                # -------- Generator --------
                def analyze(user_idea):
                    context = ""
                    for p in papers:
                        summary = p['summary'].replace('\n', ' ').strip()
                        if len(summary) > 180:
                            summary = summary[:177].rstrip() + '...'
                        context += f"\nTitle: {p['title']}\nSummary: {summary}\n"

                    prompt = (
                        "You are an expert research novelty analyst.\n"
                        "Compare the idea to the papers below and answer only in the exact format:\n"
                        "Novelty Score: <number>\n"
                        "Overlap: <short>\n"
                        "Unique Aspects: <short>\n"
                        "Explanation: <short>\n\n"
                        f"Idea: {user_idea}\n\n"
                        "Papers:\n"
                        f"{context}\n"
                    )

                    output = generator(
                        prompt,
                        max_new_tokens=120,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                    )

                    if isinstance(output, list) and output:
                        text = output[0].get('generated_text') or output[0].get('text') or ''
                    elif isinstance(output, dict):
                        text = output.get('generated_text') or output.get('text') or ''
                    else:
                        text = str(output)

                    text = text.strip() if isinstance(text, str) else ""
                    if not text:
                        return "No analysis could be generated. Try a shorter idea or install a larger instruction model."

                    return text

                result = analyze(user_input)

            st.subheader("📊 Analysis Result")
            st.write(result)