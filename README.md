# ContentCraft AI 🎯

A Personalised Social Media Caption Generator powered by LangChain, ChromaDB, Google Gemini API, and Streamlit.

## Setup Instructions
1. Clone or download this project
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Mac/Linux) or `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Get a free Gemini API key from: [aistudio.google.com](https://aistudio.google.com)
6. Create `.env` file and add: `GOOGLE_API_KEY=your_key_here`
7. Run the app: `streamlit run app.py`
8. Open browser at: [http://localhost:8501](http://localhost:8501)

## How to Use
Step 1: Load a profile (upload .txt or use sample)
Step 2: Enter your video idea
Step 3: Click **Generate Content**
Step 4: Copy and use your personalised captions

## Architecture
- **Profile text** → **LangChain text splitter** → **ChromaDB embeddings** (sentence-transformers) → **User query** → **Semantic retrieval** → **Gemini API** → **Output**

## Free Resources
- Get Gemini API key: [aistudio.google.com](https://aistudio.google.com) (completely free)
- ChromaDB docs: [docs.trychroma.com](https://docs.trychroma.com)
- LangChain docs: [python.langchain.com](https://python.langchain.com)
- Streamlit docs: [docs.streamlit.io](https://docs.streamlit.io)
