from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
import json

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

filters = json.loads(response.content)

if "year" in filters:
    filters["year"] = int(filters["year"])

conditions = []

if "topic" in filters:
    conditions.append({"topic": filters["topic"]})

if "year" in filters:
    conditions.append({"year": filters["year"]})

if len(conditions) == 1:
    chroma_filter = conditions[0]
else:
    chroma_filter = {"$and": conditions}    

results = vector_store.similarity_search(
    query=query,
    k=5,
    filter=chroma_filter
)
context = "\n\n".join(
    [doc.page_content for doc in results]
)
answer_prompt = f"""
You are answering questions about retrieved documents.

Use the provided context to answer the user's question.

If a document was retrieved, describe its contents.

Context:
{context}

Question:
{query}
"""

answer = llm.invoke(answer_prompt)

print("\nAnswer:")
print(type(answer))
print(answer.content)

print("\nRetrieved Documents:\n")

for doc in results:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 30)