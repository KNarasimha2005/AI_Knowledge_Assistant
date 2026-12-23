import json
import uuid
import os
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTIONS_FILE = DATA_DIR / "collections.json"


def load_collections():

    if not COLLECTIONS_FILE.exists():
        return {}

    try:
        with open(COLLECTIONS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def save_collections(collections):

    with open(COLLECTIONS_FILE, "w", encoding="utf-8") as file:
        json.dump(collections, file, indent=4)


def create_collection(name, user_id):

    collections = load_collections()

    collection_id = str(uuid.uuid4())

    collections[collection_id] = {
        "collection_id": collection_id,
        "name": name.strip(),
        "user_id": str(user_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    save_collections(collections)

    return collections[collection_id]


def get_user_collections(user_id):

    collections = load_collections()

    user_collections = [
        collection
        for collection in collections.values()
        if collection.get("user_id") == str(user_id)
    ]

    return user_collections


def rename_collection(collection_id, user_id, new_name):

    collections = load_collections()

    collection = collections.get(collection_id)

    if not collection:
        return False

    if collection.get("user_id") != str(user_id):
        return False

    if not new_name or not new_name.strip():
        return False

    collection["name"] = new_name.strip()

    save_collections(collections)

    return True


def delete_collection(collection_id, user_id):

    collections = load_collections()

    collection = collections.get(collection_id)

    if not collection:
        return False

    if collection.get("user_id") != str(user_id):
        return False

    from backend.document_management.document_registry import (
        load_registry,
        save_registry,
    )

    registry = load_registry()

    updated = False

    for document in registry.values():

        if (
            document.get("user_id") == str(user_id)
            and document.get("collection_id") == collection_id
        ):

            document["collection_id"] = None
            updated = True

    if updated:
        save_registry(registry)

    del collections[collection_id]

    save_collections(collections)

    return True


def assign_document_to_collection(
    filename,
    collection_id,
    user_id,
):

    from backend.document_management.document_registry import (
        load_registry,
        save_registry,
    )

    registry = load_registry()

    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    if collection_id is not None:

        collections = load_collections()

        collection = collections.get(collection_id)

        if not collection:
            return False

        if collection.get("user_id") != str(user_id):
            return False

    document["collection_id"] = collection_id

    save_registry(registry)

    return True


def get_collection_documents(collection_id, user_id):

    from backend.document_management.document_registry import load_registry

    registry = load_registry()

    collection_documents = [
        document
        for document in registry.values()
        if (
            document.get("user_id") == str(user_id)
            and document.get("collection_id") == collection_id
        )
    ]

    return collection_documents


def remove_document_from_collection(filename, user_id):

    from backend.document_management.document_registry import (
        load_registry,
        save_registry,
    )

    registry = load_registry()

    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    document["collection_id"] = None

    save_registry(registry)

    return True
