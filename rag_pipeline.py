import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from prompts import Prompts

class RAGPipeline:
    def __init__(self):
        # Load GOOGLE_API_KEY from .env
        load_dotenv()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        
        # Initialise HuggingFaceEmbeddings with all-MiniLM-L6-v2
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Initialise ChromaDB with persistent storage at ./chroma_db
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection_name = "company_profiles"
        
        # Initialise ChatGoogleGenerativeAI with model="gemini-1.5-flash"
        if self.api_key:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-flash-latest",
                temperature=0.7,
                top_p=0.9,
                google_api_key=self.api_key
            )
        else:
            self.llm = None
            
        self.prompts = Prompts()
        self._init_vectorstore()
        
    def _init_vectorstore(self):
        self.vectorstore = Chroma(
            client=self.chroma_client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings
        )

    def load_profile(self, text: str, source_name: str) -> dict:
        try:
            # Split text into chunks using RecursiveCharacterTextSplitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            chunks = text_splitter.split_text(text)
            
            # Add metadata
            metadatas = [{"source": source_name, "type": "company_profile"} for _ in chunks]
            
            # Clear existing collection first
            try:
                self.chroma_client.delete_collection(name=self.collection_name)
            except Exception:
                pass
                
            self._init_vectorstore()
            
            # Add all chunks to ChromaDB
            self.vectorstore.add_texts(texts=chunks, metadatas=metadatas)
            
            return {
                "status": "success",
                "chunks_stored": len(chunks),
                "source": source_name
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def is_profile_loaded(self) -> bool:
        try:
            collection = self.chroma_client.get_collection(self.collection_name)
            return collection.count() > 0
        except Exception:
            return False

    def get_profile_summary(self) -> str:
        try:
            if not self.is_profile_loaded():
                return "No profile loaded"
            collection = self.chroma_client.get_collection(self.collection_name)
            res = collection.peek(limit=1)
            if res and 'documents' in res and res['documents']:
                doc = res['documents'][0]
                return doc[:200] + "..." if len(doc) > 200 else doc
            return "No profile loaded"
        except Exception:
            return "No profile loaded"

    def retrieve_context(self, query: str, k: int = 4) -> str:
        results = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in results])

    def generate_content(self, video_idea: str, platform: str) -> str:
        if not self.llm:
            return "Error: API key not found. Please check your .env file."
        
        try:
            context = self.retrieve_context(video_idea)
            
            if platform == "youtube_titles":
                prompt_template = self.prompts.YOUTUBE_TITLES
            elif platform == "youtube_description":
                prompt_template = self.prompts.YOUTUBE_DESCRIPTION
            elif platform == "instagram":
                prompt_template = self.prompts.INSTAGRAM_CAPTION
            elif platform == "facebook":
                prompt_template = self.prompts.FACEBOOK_CAPTION
            else:
                return "Error: Unknown platform"

            chain = prompt_template | self.llm | StrOutputParser()
            return chain.invoke({"context": context, "video_idea": video_idea})
            
        except Exception as e:
            return f"Error generating content: {str(e)}"

    def generate_all_content(self, video_idea: str) -> dict:
        if not self.llm:
            return {"error": "API key not found. Please check your .env file."}
            
        try:
            context = self.retrieve_context(video_idea)
            
            results = {}
            platforms = {
                "youtube_titles": self.prompts.YOUTUBE_TITLES,
                "youtube_description": self.prompts.YOUTUBE_DESCRIPTION,
                "instagram": self.prompts.INSTAGRAM_CAPTION,
                "facebook": self.prompts.FACEBOOK_CAPTION
            }
            
            for key, prompt_tpl in platforms.items():
                chain = prompt_tpl | self.llm | StrOutputParser()
                results[key] = chain.invoke({"context": context, "video_idea": video_idea})
                
            return results
        except Exception as e:
            return {"error": str(e)}
