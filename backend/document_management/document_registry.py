import json
import os
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("DATA_DIR") or PROJECT_ROOT)
DATA_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_FILE = DATA_DIR / "document_registry.json"


# ------------------------------------------
# LOAD REGISTRY
# ------------------------------------------


def load_registry():
    if not REGISTRY_FILE.exists():
        return {}

    try:
        with REGISTRY_FILE.open("r", encoding="utf-8") as file:
            registry = json.load(file)

        # Add default metadata for existing documents
        for document in registry.values():
            document.setdefault("category", "Uncategorized")
            document.setdefault("tags", [])
            document.setdefault("shared_with", [])
            document.setdefault("collection_id", None)

            # Add processing status to older records
            if "processing_status" not in document:
                document["processing_status"] = (
                    "processed"
                    if document.get("chunk_count", 0) > 0
                    else "not_processed"
                )

        return registry

    except (json.JSONDecodeError, OSError):
        raise RuntimeError("Document registry could not be read.")


# ------------------------------------------
# SAVE REGISTRY
# ------------------------------------------


def save_registry(registry):
    temporary_file = REGISTRY_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)

    temporary_file.replace(REGISTRY_FILE)


# ------------------------------------------
# ADD DOCUMENT
# ------------------------------------------


def add_document(filename, file_path, content_hash, chunk_count, user_id):
    registry = load_registry()

    registry[filename] = {
        "filename": filename,
        "file_path": str(file_path),
        "content_hash": content_hash,
        "chunk_count": chunk_count,
        "user_id": str(user_id),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "category": "Uncategorized",
        "tags": [],
        "processing_status": "processed",
        "shared_with": [],
        "version": 1,
        "version_history": [],
        "collection_id": None,
    }

    save_registry(registry)


def add_document_version(
    filename,
    user_id,
    new_file_path,
    content_hash,
    chunk_count,
):

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    current_version = document.get("version", 1)

    version_history = document.setdefault("version_history", [])

    # Preserve the previous version
    version_history.append(
        {
            "version": current_version,
            "file_path": document.get("file_path"),
            "content_hash": document.get("content_hash"),
            "chunk_count": document.get("chunk_count", 0),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    # Update current document
    document["version"] = current_version + 1
    document["file_path"] = str(new_file_path)
    document["content_hash"] = content_hash
    document["chunk_count"] = chunk_count
    document["updated_at"] = datetime.now(timezone.utc).isoformat()
    document["processing_status"] = "processed"

    registry[filename] = document

    save_registry(registry)

    return True


def get_document_version(filename, user_id, version_number):

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return None

    if document.get("user_id") != str(user_id):
        return None

    # Check archived versions
    for version in document.get("version_history", []):

        if version.get("version") == version_number:
            return version

    return None


# ------------------------------------------
# FIND DOCUMENT BY HASH
# ------------------------------------------


def find_document_by_hash(content_hash, user_id):
    registry = load_registry()
    user_id = str(user_id)

    for document in registry.values():
        if (
            document.get("content_hash") == content_hash
            and document.get("user_id") == user_id
        ):
            return document

    return None


# ------------------------------------------
# GET ALL DOCUMENTS
# ------------------------------------------


def get_all_documents(user_id):
    registry = load_registry()
    user_id = str(user_id)

    return [
        document for document in registry.values() if document.get("user_id") == user_id
    ]


# ------------------------------------------
# GET SINGLE DOCUMENT
# ------------------------------------------


def get_document(filename, user_id):
    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return None

    if document.get("user_id") != str(user_id):
        return None

    return document


# ------------------------------------------
# UPDATE DOCUMENT METADATA
# ------------------------------------------


def update_document_metadata(filename, user_id, category=None, tags=None):
    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    if category is not None:
        document["category"] = category

    if tags is not None:
        document["tags"] = tags

    registry[filename] = document
    save_registry(registry)

    return True


# ------------------------------------------
# UPDATE PROCESSING STATUS
# ------------------------------------------


def update_document_processing_status(filename, user_id, status):
    allowed_statuses = [
        "processed",
        "not_processed",
        "failed",
    ]

    if status not in allowed_statuses:
        return False

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    document["processing_status"] = status

    registry[filename] = document
    save_registry(registry)

    return True


# ------------------------------------------
# REMOVE DOCUMENT
# ------------------------------------------


def remove_document(filename, user_id):
    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    del registry[filename]
    save_registry(registry)

    return True


# ------------------------------------------
# UPDATE DOCUMENT CHUNK COUNT
# ------------------------------------------


def update_document_chunk_count(filename, user_id, chunk_count):
    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(user_id):
        return False

    document["chunk_count"] = chunk_count
    document["processing_status"] = "processed" if chunk_count > 0 else "not_processed"

    registry[filename] = document
    save_registry(registry)

    return True


# ------------------------------------------
# SHARE DOCUMENT
# ------------------------------------------


def share_document(filename, owner_user_id, recipient_user_id, permission="view"):

    allowed_permissions = ["view", "download"]

    if permission not in allowed_permissions:
        return False

    owner_user_id = str(owner_user_id)
    recipient_user_id = str(recipient_user_id)

    if owner_user_id == recipient_user_id:
        return False

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != owner_user_id:
        return False

    shared_with = document.setdefault("shared_with", [])

    # Update permission if already shared
    for entry in shared_with:

        if entry.get("user_id") == recipient_user_id:
            entry["permission"] = permission
            registry[filename] = document
            save_registry(registry)
            return True

    # Add new sharing permission
    shared_with.append(
        {
            "user_id": recipient_user_id,
            "permission": permission,
            "shared_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    registry[filename] = document
    save_registry(registry)

    return True


def get_document_shared_users(filename, owner_user_id):

    registry = load_registry()
    owner_user_id = str(owner_user_id)

    document = registry.get(filename)

    if not document:
        return []

    if document.get("user_id") != owner_user_id:
        return []

    shared_users = []

    for entry in document.get("shared_with", []):

        shared_users.append(
            {
                "user_id": entry.get("user_id"),
                "permission": entry.get("permission", "view"),
                "shared_at": entry.get("shared_at"),
            }
        )

    return shared_users


# ------------------------------------------
# GET DOCUMENTS SHARED WITH USER
# ------------------------------------------


def get_shared_documents(user_id):

    from backend.auth.authentication import get_user_by_id

    registry = load_registry()
    user_id = str(user_id)

    shared_documents = []

    for document in registry.values():

        for entry in document.get("shared_with", []):

            if entry.get("user_id") == user_id:

                owner = get_user_by_id(document.get("user_id"))

                shared_documents.append(
                    {
                        **document,
                        "permission": entry.get("permission", "view"),
                        "owner_username": (
                            owner.get("username") if owner else "Unknown"
                        ),
                    }
                )

    return shared_documents


# ------------------------------------------
# GET SHARED DOCUMENT
# ------------------------------------------


def get_shared_document(filename, user_id):

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return None

    user_id = str(user_id)

    for entry in document.get("shared_with", []):

        if entry.get("user_id") == user_id:

            return {
                **document,
                "permission": entry.get("permission", "view"),
            }

    return None


# ------------------------------------------
# REVOKE DOCUMENT ACCESS
# ------------------------------------------


def revoke_document_access(filename, owner_user_id, recipient_user_id):

    registry = load_registry()
    document = registry.get(filename)

    if not document:
        return False

    if document.get("user_id") != str(owner_user_id):
        return False

    shared_with = document.get("shared_with", [])

    updated_shared_with = [
        entry for entry in shared_with if entry.get("user_id") != str(recipient_user_id)
    ]

    if len(updated_shared_with) == len(shared_with):
        return False

    document["shared_with"] = updated_shared_with

    registry[filename] = document
    save_registry(registry)

    return True
