import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# --- Configuration for multiple knowledge bases ---
KNOWLEDGE_BASES = [
    {
        "name": "Health",
        "path": "knowledge_base",
        "db_dir": "chroma_db_health"
    },
    {
        "name": "Nutrition",
        "path": "nutrition_knowledge_base",
        "db_dir": "chroma_db_nutrition"
    }
]
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def load_documents(directory):
    """Loads documents from the specified directory."""
    print(f"📚 Loading documents from '{directory}'...")
    loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
    return loader.load()

def process_and_store(kb_config, embeddings):
    """Processes one knowledge base and stores it in its own ChromaDB."""
    path = kb_config["path"]
    db_dir = kb_config["db_dir"]
    name = kb_config["name"]

    print(f"\n--- Processing Knowledge Base: {name} ---")

    if not os.path.isdir(path):
        print(f"⚠️  Warning: Directory '{path}' not found. Skipping.")
        return

    documents = load_documents(path)
    if not documents:
        print(f"🤷 No documents found in '{path}'. Skipping.")
        return

    print(f"✅ Loaded {len(documents)} document(s).")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(splits)} chunks.")

    print(f"💾 Creating and persisting vector store in '{db_dir}'...")
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=db_dir
    )
    print(f"✅ Vector store for '{name}' created successfully.")

def main():
    """Main function to process all configured knowledge bases."""
    print("🚀 Starting data ingestion process for all knowledge bases...")

    print(f"🧠 Loading embedding model: {EMBEDDING_MODEL}...")
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    except Exception as e:
        print(f"❌ Failed to load the embedding model. Error: {e}")
        return
    print("✅ Embedding model loaded.")

    for kb in KNOWLEDGE_BASES:
        process_and_store(kb, embeddings)
    
    print("\n🎉 All ingestion processes complete!")

if __name__ == "__main__":
    main()