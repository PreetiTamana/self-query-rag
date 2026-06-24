# Self Query RAG

A metadata-aware Retrieval-Augmented Generation (RAG) system built using LangChain, ChromaDB, HuggingFace Embeddings, and Ollama.

## Overview

Traditional RAG systems rely only on semantic similarity search.

This project extends retrieval by automatically extracting metadata filters from user queries and applying them before vector search.

Example:

User Query:

```
Find Python documents from 2023
```

Generated Metadata Filters:

```json
{
  "topic": "python",
  "year": 2023
}
```

The system then retrieves only documents matching the metadata constraints and generates an answer from the retrieved context.

---

## Features

* Metadata-aware retrieval
* Automatic filter generation using a local LLM
* ChromaDB vector storage
* HuggingFace sentence embeddings
* Context-based answer generation
* Semantic search + structured filtering

---

## Tech Stack

* Python
* LangChain
* ChromaDB
* Ollama
* Qwen3:4B
* HuggingFace Embeddings
* all-MiniLM-L6-v2

---

## Project Workflow

```
User Query
      ↓
LLM extracts metadata filters
      ↓
JSON filters generated
      ↓
Chroma metadata filtering
      ↓
Vector retrieval
      ↓
Context creation
      ↓
LLM answer generation
```

---

## Example

Query:

```
Find Python files from 2023
```

Generated Filters:

```json
{
  "topic": "python",
  "year": 2023
}
```

Retrieved Document:

```
Python variables and loops
```

Answer:

```
The retrieved Python document from 2023 discusses Python variables and loops.
```

---

## Installation

```bash
pip install langchain
pip install langchain-core
pip install langchain-chroma
pip install langchain-huggingface
pip install langchain-ollama
pip install chromadb
pip install sentence-transformers
```

---

## Run

```bash
python main.py
```

---

## Concepts Learned

* Embeddings
* Vector Databases
* Metadata
* Metadata Filtering
* Similarity Search
* Self Query Retrieval
* Context Construction
* Retrieval-Augmented Generation (RAG)

---

## Future Improvements

* Larger document datasets
* Dynamic metadata schemas
* Hybrid Search (BM25 + Vector Search)
* Reranking
* Parent Document Retrieval
* LangGraph integration
