"""
Add Paychex Products (with links) to ChromaDB
===============================================
Reads Paychex_Products_With_Links.csv (187 products with URLs)
and adds them to the existing ChromaDB vector store.

This ensures the RAG agent can cite product links in recommendations.

Usage:
    Set OPENAI_API_KEY in env or a local .env file
    python add_products_to_chroma.py
"""

import csv
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Load local .env if present
load_dotenv()

CSV_PATH = "Paychex_Products_With_Links.csv"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "paychex_products"
EMBEDDING_MODEL = "text-embedding-3-small"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_csv_products(filepath: str) -> list[dict]:
    """Load products from CSV"""
    products = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Name"].strip() and row["Description"].strip():
                products.append({
                    "id": row["ID"],
                    "name": row["Name"].strip(),
                    "category": row["Category"].strip(),
                    "subcategory": row.get("Subcategory", "").strip(),
                    "description": row["Description"].strip(),
                    "link": row["Relevant Link"].strip(),
                })
    print(f"📂 Loaded {len(products)} products from CSV")
    return products


def main():
    products = load_csv_products(CSV_PATH)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_texts = []
    all_metadatas = []

    for p in products:
        enriched = (
            f"Product: {p['name']}\n"
            f"Category: {p['category']}\n"
        )
        if p["subcategory"]:
            enriched += f"Subcategory: {p['subcategory']}\n"
        enriched += f"Link: {p['link']}\n"
        enriched += f"\n{p['description']}"

        chunks = splitter.split_text(enriched)

        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            all_metadatas.append({
                "source_url": p["link"],
                "title": p["name"],
                "category": p["category"],
                "subcategory": p.get("subcategory", ""),
                "chunk_index": i,
                "total_chunks": len(chunks),
                "meta_description": p["description"][:200],
            })

    print(f"✂️  Split into {len(all_texts)} chunks")

    # Add to existing ChromaDB
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    existing_count = vectorstore._collection.count()
    print(f"📊 Existing chunks in ChromaDB: {existing_count}")

    vectorstore.add_texts(texts=all_texts, metadatas=all_metadatas)

    new_count = vectorstore._collection.count()
    print(f"✅ Done! ChromaDB now has {new_count} chunks (+{new_count - existing_count} new)")


if __name__ == "__main__":
    main()
