from dotenv import load_dotenv

from retriever import extract_documents, split_documents, create_vector_store, get_retriever
import os
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables  import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langfuse.langchain import CallbackHandler


load_dotenv()
# Step 1: Build vector DB

if not os.path.exists("./vector_store"):
    documents = extract_documents()
    split_docs = split_documents(documents)
    create_vector_store(split_docs)


# Step 2: Load retriever
retriever = get_retriever(k=5)


# Step 3: Gemini LLM
llm = OllamaLLM(
    model="llama3.2"
)


# Step 4: Prompt Template
template = """
You are a crypto news assistant.

Use the provided news articles to answer the user's question.

Context:
{context}

Question:
{question}

Instructions:
- Answer based only on the news articles
- Summarize the key points
- Mention the coin if relevant
- if no coin is mentioned in the question, provide any crypto news randomly

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)


# Step 5: RAG Chain
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

langfuse_handler = CallbackHandler()
# Step 6: Ask question
while(True):
    print("--------------------------------------------------")
    question = input("Ask something (q to quit): ")
    if question == 'q':
        break

    response = rag_chain.invoke(question, config={"callbacks": [langfuse_handler]})

    print("\nAI Response:\n")
    print(response)
    