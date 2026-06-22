from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0
)

docs = [
    Document(
        page_content="Python variables and loops",
        metadata={
            "year": 2023,
            "topic": "python"
        }
    ),

    Document(
        page_content="Advanced Python decorators",
        metadata={
            "year": 2024,
            "topic": "python"
        }
    ),

    Document(
        page_content="Machine Learning basics",
        metadata={
            "year": 2023,
            "topic": "ai"
        }
    )
]
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="self_query_demo"
)
# print(vector_store._collection.count())
results = vector_store.similarity_search(
    query="Python",
    k=5,
    # filter={
    #     "topic": "python"
    # }
)
# for doc in results:
#     print(doc.page_content)
#     print(doc.metadata)
#     print("-" * 30) 

query = input("Ask: ")

prompt = f"""
Extract metadata filters from the query.

Possible topics:
- python
- ai

Possible years:
- 2023
- 2024

Return only JSON.

Query:
{query}
"""

response = llm.invoke(prompt)

print(response.content)