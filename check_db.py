
import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="knowledge_base"
)

print("Total stored documents:", collection.count())

print("\nStored data:")

data = collection.get(
    include=["documents", "metadatas"]
)

for document, metadata in zip(
    data["documents"],
    data["metadatas"]
):
    print("\nDocument:", document)
    print("Metadata:", metadata)
