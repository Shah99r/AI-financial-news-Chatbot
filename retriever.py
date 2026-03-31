import os
from dotenv import load_dotenv
from typing import List, Dict
from newsdataapi import NewsDataApiClient
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
VECTOR_DB_PATH = "./vector_store"
NEWS_API = NewsDataApiClient(apikey=os.environ["NEWS_DATA"])
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

def extract_documents():
    """
    Extract relevant fields from the News API JSON
    and convert them into LangChain Documents.
    """
    res = NEWS_API.news_api(q='crypto OR finance OR stocks', language='en', size=10)
    articles = res.get("results", [])
    
    documents = []

    for article in articles:
        title = article.get("title", "")
        description = article.get("description", "")
        # Handle the "ONLY AVAILABLE IN PAID PLANS" issue
        content = article.get("content", "")
        if content == "ONLY AVAILABLE IN PAID PLANS":
            content = ""

        # Use description if content is missing/locked
        main_text = content if len(content) > 50 else description
        
        # If we have no text at all, skip this article
        if not main_text:
            continue

        # Format the text clearly for the LLM
        text = f"Title: {title}\n\nDate: {article.get('pubDate', '')}\n\nSummary: {main_text}"

        # Clean metadata (Chroma requires simple types: str, int, float, or bool)
        # Note: category is a list, so we join it into a string
        category_list = article.get("category", [])
        category_str = ", ".join(category_list) if isinstance(category_list, list) else str(category_list)

        metadata = {
            "source": article.get("source_name", "Unknown"),
            "url": article.get("link", ""),
            "date": article.get("pubDate", ""),
            "category": category_str 
        }

        documents.append(
            Document(
                page_content=text.strip(),
                metadata=metadata
            )
        )

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for better embeddings.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     
        chunk_overlap=100,   
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_docs = text_splitter.split_documents(documents)

    return split_docs


def create_vector_store(documents: List[Document]):
    """
    Embed documents and store them in Chroma vector DB.
    """

    vector_db = Chroma.from_documents(
        documents,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    return vector_db


def load_vector_store():
    """
    Load existing Chroma vector DB.
    """

    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings
    )

    return vector_db


def get_retriever(k: int = 5):
    """
    Return LangChain retriever.
    """

    vector_db = load_vector_store()

    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    return retriever

