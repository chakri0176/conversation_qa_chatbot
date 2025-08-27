# Conversation Q&A Chatbot (PDF upload + chat history)

A beginner-friendly, one-file Streamlit app that lets you upload a PDF and **chat with its contents**. It uses a Retrieval-Augmented Generation (RAG) pipeline under the hood: your PDF is split into chunks, embedded with a sentence-transformer, stored in a lightweight vector store (Chroma), and queried using a Groq‑hosted LLM. The app keeps **per-session chat history**, so follow‑up questions can reference prior context.


---

## ✨ Features

- **Upload a PDF** and ask natural‑language questions about it.
- **Contextual chat history** keyed by a `Session_ID` so follow‑ups make sense.
- **RAG pipeline** with Hugging Face embeddings + Chroma vector DB.
- **Groq LLM** (`gemma2-9b-it`) for fast, low‑latency answers.
- **Streamlit UI** with simple inputs for keys, session, file, and question.

---

## 🧠 How it works (high level)

1. **Upload PDF** → the file is parsed into text documents.
2. **Chunking** → documents are split via `RecursiveCharacterTextSplitter` with `chunk_size=5000` and `chunk_overlap=200` for better retrieval.
3. **Embeddings** → each chunk is embedded using Hugging Face `all-MiniLM-L6-v2`.
4. **Indexing** → embeddings are stored in a local **Chroma** index (in‑memory for this run).
5. **Ask a question** → the app:
   - Reformulates your question using chat **history** (history‑aware retrieval),
   - Retrieves the most relevant chunks,
   - Feeds those chunks + your question to the LLM,
   - Returns a **concise answer** (prompt asks for ~**three lines** and to say “don’t know” if unsure).
6. **Chat history** → kept in `st.session_state` so follow‑ups have context.

---

## 🧱 Tech Stack

- **UI**: Streamlit  
- **LLM**: Groq (`gemma2-9b-it`) via `langchain_groq`  
- **RAG**: LangChain (`create_retrieval_chain`, `create_stuff_documents_chain`)  
- **Embeddings**: Hugging Face `all-MiniLM-L6-v2` via `langchain_huggingface`  
- **Vector Store**: Chroma via `langchain_chroma`  
- **PDF Loader**: `PyPDFLoader` from `langchain_community`  
- **Env**: `.env` (via `python-dotenv`) for your Hugging Face token

---

## ✅ Prerequisites

- **Python** 3.9+
- **Accounts / Keys**
  - **Groq API Key** (entered in the app at runtime)
  - **Hugging Face Access Token** (saved in `.env` as `HF_TOKEN`)

---

## 📦 Installation

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2) Install dependencies

create a `requirements.txt` and run pip install -r requirements.txt.

---

## 🔐 Configure your keys

Create a `.env` file in the project root:

```env
# Hugging Face token is required for the embeddings model
HF_TOKEN=hf_********************************
```

You **don’t** need to put your Groq key in `.env`; the app asks for it in the UI.

---

## 🚀 Run the app

```bash
streamlit run app.py
```

Open the local URL and fill the fields in this order:

1. **Enter your Groq api key:** paste your key.  
2. **Session_ID:** optional (defaults to a basic value); use the same value to continue a chat later in the same session.  
3. **Choose a PDF file:** upload your document.  
4. **enter your question?:** type your question about the PDF.

You’ll see the model’s answer, plus debug info for **Chat history** and the **session store** printed below (handy while developing).

---

## 🗂️ Project structure

```
.
├── app.py        # Streamlit app (UI + RAG + chat history)
└── .env          # (you create) holds HF_TOKEN
└── requirements.txt #Holds every library
```

> The app streams PDF content to a temporary path while processing (overwritten per run).

---

## ⚙️ Customization tips

- **Change the LLM**
  ```python
  llm = ChatGroq(model="gemma2-9b-it", groq_api_key=api_key)
  ```
  Check Groq docs for other models.

- **Switch embedding model**
  ```python
  embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
  ```

- **Tune chunking**
  ```python
  RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=200)
  ```
  Smaller chunks → finer retrieval; larger chunks → fewer calls but risk extra noise.

- **Persist the vector DB**
  By default Chroma is in‑memory. To persist across runs, add `persist_directory`:
  ```python
  vector_store = Chroma.from_documents(
      documents=splits,
      embedding=embeddings,
      persist_directory="./chroma_index"
  )
  ```

- **Prompts**
  The system prompts keep answers short (~3 lines) and instruct the model to say “don’t know” when it lacks context. Adjust if you want longer explanations.

---

## 🔍 Troubleshooting

- **Groq auth errors** → Re‑check the key you pasted (case‑sensitive).  
- **Hugging Face/model download issues** → Confirm `HF_TOKEN` and internet access for model downloads.  
- **Empty/weak answers** → Ensure your question is answerable from the uploaded PDF; try rephrasing.  
- **Large PDFs feel slow** → Consider smaller chunks or a faster embedding model.  
- **Index not persisting** → Add `persist_directory` (see above).

---

## 🔒 Privacy notes

Your PDFs are parsed locally and embedded into a local Chroma index for this run. The **prompt + retrieved text** are sent to Groq’s API for generation. Avoid uploading sensitive documents unless you understand and accept this.

---

## 🗺️ Roadmap (ideas)

- Display retrieved context snippets + page numbers with each answer.  
- Support DOCX/HTML/Markdown loaders.  
- Persist multi‑file vector stores per session.  
- Add a sidebar history view and a “clear chat” button.

---

## 🧾 License

Choose and add a license (e.g., MIT) for your project’s needs.

---

## 🙌 Acknowledgements

- Streamlit • LangChain • Chroma • Hugging Face • Groq
