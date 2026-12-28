import os, time, psutil, streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gpt4all import GPT4All

st.set_page_config(page_title="LocalAI | Private Document Assistant", page_icon="🔒")
st.title("🔒 LocalAI — Private Document Assistant")
st.caption("Local document Q&A | Local language model | Page-level sources")

MODEL_NAME = "Phi-3-mini-4k-instruct.Q4_0.gguf"  # 3.8B parameters; runs locally through GPT4All
MODEL_PATH = "models"
os.makedirs(MODEL_PATH, exist_ok=True)

@st.cache_resource
def load_model():
    # GPT4All downloads the model to MODEL_PATH on first run if it is not already present.
    return GPT4All(MODEL_NAME, model_path=MODEL_PATH, allow_download=True, device="cpu")

def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append({"page": i, "text": txt})
    return pages

def build_index(pages):
    # One page per retrieval unit keeps source attribution transparent.
    texts = [p["text"] for p in pages]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    matrix = vec.fit_transform(texts)
    return vec, matrix

def retrieve(question, pages, vec, matrix, top_k=3):
    qv = vec.transform([question])
    scores = cosine_similarity(qv, matrix).ravel()
    ids = scores.argsort()[::-1][:top_k]
    return [(pages[i], float(scores[i])) for i in ids if scores[i] > 0]

uploaded = st.file_uploader("Upload a public PDF (recommended: 40+ pages)", type=["pdf"])
if uploaded:
    pages = read_pdf(uploaded)
    if not pages:
        st.error("No selectable text found. Use a text-based PDF rather than a scanned image PDF.")
        st.stop()
    st.success(f"Loaded {len(pages)} text pages.")
    vec, matrix = build_index(pages)
    question = st.text_input("Ask a question about the document")
    top_k = st.slider("Retrieved pages (chunk setting)", 1, 5, 3)
    if st.button("Get answer", disabled=not question.strip()):
        hits = retrieve(question, pages, vec, matrix, top_k=top_k)
        if not hits or hits[0][1] < 0.08:
            st.warning("I could not find supporting information in this document. I will not guess.")
        else:
            context = "\n\n".join([f"[PDF page {p['page']}]\n{p['text'][:3500]}" for p, _ in hits])
            prompt = (
                "You are a careful document question-answering assistant. "
                "Answer ONLY using the supplied context. If the context does not contain the answer, "
                "say: 'The answer is not available in the uploaded document.' "
                "Do not use outside knowledge. Keep the answer concise and cite page numbers.\n\n"
                f"CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"
            )
            proc = psutil.Process(os.getpid())
            mem_before = proc.memory_info().rss / (1024**2)
            t0 = time.perf_counter()
            try:
                model = load_model()
                answer = model.generate(prompt, max_tokens=220, temp=0.1)
            except Exception as e:
                st.error(f"Model could not be loaded: {e}")
                st.stop()
            elapsed = time.perf_counter() - t0
            mem_after = proc.memory_info().rss / (1024**2)
            st.subheader("Answer")
            st.write(answer)
            st.caption(f"Measured response time: {elapsed:.2f} seconds | Process RAM after answer: {mem_after:.0f} MB (before: {mem_before:.0f} MB)")
            st.subheader("Retrieved evidence")
            for p, score in hits:
                st.markdown(f"**PDF page {p['page']}** · retrieval score {score:.3f}")
                st.write(p["text"][:1000] + ("…" if len(p["text"]) > 1000 else ""))
                st.divider()
            st.info("For evaluation, independently mark correctness and whether any unsupported claim appeared. Do not treat retrieval score as answer accuracy.")
else:
    st.info("Upload your chosen public curriculum PDF to begin.")
st.caption("Local execution: the PDF and prompts are processed on this laptop. First model download requires internet; later inference is local.")
