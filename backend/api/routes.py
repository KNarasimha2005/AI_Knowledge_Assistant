import os
import uuid
import json
import hashlib
import io
import zipfile
from pathlib import Path
from typing import Literal
import logging

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends

logger = logging.getLogger(__name__)
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field, EmailStr

from backend.loaders.pdf_loader import load_pdf
from backend.loaders.docx_loader import load_docx
from backend.loaders.txt_loader import load_txt

from backend.processing.chunking import split_documents
from backend.retrieval.dense_search import get_vectorstore

from backend.rag.chain import ask_question, stream_answer, summarize_conversation


from backend.document_management.document_registry import (
    add_document,
    add_document_version,
    get_document_version,
    find_document_by_hash,
    get_document,
    get_all_documents,
    remove_document,
    update_document_metadata,
    update_document_chunk_count,
    update_document_processing_status,
    share_document,
    get_shared_documents,
    get_shared_document,
    revoke_document_access,
)


from backend.services.chat_history import (
    create_session,
    save_message,
    get_chat_history,
    get_all_sessions,
    session_exists,
    delete_session,
    get_conversation_summary,
    update_conversation_summary,
    get_summary_checkpoint,
    get_messages_to_summarize,
)


from backend.auth.authentication import (
    register_user,
    authenticate_user,
    create_access_token,
    get_current_user,
    get_user_by_email,
)
from backend.document_management.activity_log import (
    log_document_activity,
    get_document_activity,
)
from backend.document_management.collections import (
    create_collection,
    get_user_collections,
    rename_collection,
    delete_collection,
    assign_document_to_collection,
    get_collection_documents,
)

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR") or PROJECT_ROOT / "documents")

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

MAX_FILE_SIZE = 20 * 1024 * 1024


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------


def calculate_file_hash(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


def load_document(file_path):

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(str(file_path))

    elif extension == ".docx":
        return load_docx(str(file_path))

    elif extension == ".txt":
        return load_txt(str(file_path))

    raise ValueError("Unsupported document format.")


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QuestionRequest(BaseModel):
    question: str
    session_id: str | None = None
    history: list[ChatMessage] = Field(default_factory=list)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8)


class LoginRequest(BaseModel):
    username: str
    password: str


class DocumentMetadataRequest(BaseModel):
    category: str = Field(default="Uncategorized", min_length=1, max_length=100)

    tags: list[str] = Field(default_factory=list, max_length=20)


class ShareDocumentRequest(BaseModel):

    email: EmailStr

    permission: Literal["view", "download"] = "view"


class CollectionRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class DocumentCollectionRequest(BaseModel):
    collection_id: str | None = None


# --------------------------------------------------
# UPLOAD DOCUMENT
# --------------------------------------------------


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail="Only PDF, DOCX and TXT files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File size must not exceed 20 MB.")

    content_hash = calculate_file_hash(file_bytes)

    existing_document = find_document_by_hash(content_hash, user_id)

    if existing_document:
        raise HTTPException(
            status_code=409, detail="You have already uploaded this document."
        )

    filename = f"{uuid.uuid4().hex}_{original_name}"
    file_path = DOCUMENTS_DIR / filename

    try:

        # Save uploaded file
        file_path.write_bytes(file_bytes)

        # Load document
        documents = load_document(file_path)

        # Split into chunks
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No readable text was found in this document.")

        # Add metadata
        for chunk in chunks:
            chunk.metadata["source"] = str(file_path)
            chunk.metadata["document_id"] = filename
            chunk.metadata["content_hash"] = content_hash
            chunk.metadata["user_id"] = user_id

        # Store in ChromaDB
        vectorstore = get_vectorstore()

        chunk_ids = [str(uuid.uuid4()) for _ in chunks]

        vectorstore.add_documents(documents=chunks, ids=chunk_ids)

        # Save document registry
        add_document(
            filename=filename,
            file_path=file_path,
            content_hash=content_hash,
            chunk_count=len(chunks),
            user_id=user_id,
        )

        # Mark as processed
        update_document_processing_status(
            filename=filename, user_id=user_id, status="processed"
        )
        # Record document upload activity
        log_document_activity(
            filename=filename,
            user_id=user_id,
            action="uploaded",
            details={
                "original_filename": original_name,
                "file_type": extension.replace(".", "").upper(),
                "chunks": len(chunks),
                "content_hash": content_hash,
            },
        )

        logger.info("Document upload activity recorded.")

        return {
            "message": "Document uploaded successfully.",
            "filename": filename,
            "chunks": len(chunks),
            "processing_status": "processed",
        }

    except Exception as error:

        # Mark failed if registry entry already exists
        try:
            update_document_processing_status(
                filename=filename, user_id=user_id, status="failed"
            )
        except Exception:
            pass

        # Remove partially indexed chunks
        try:
            get_vectorstore().delete(
                where={"$and": [{"source": str(file_path)}, {"user_id": user_id}]}
            )
        except Exception:
            pass

        # Remove partially uploaded file
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500, detail=f"Document processing failed: {str(error)}"
        )


# --------------------------------------------------
# ASK QUESTION - AUTHENTICATED
# --------------------------------------------------


@router.post("/ask")
def ask(request: QuestionRequest, current_user: dict = Depends(get_current_user)):

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:

        if request.session_id:

            if not session_exists(request.session_id, current_user["id"]):
                raise HTTPException(status_code=404, detail="Chat session not found.")

            history = get_chat_history(request.session_id, current_user["id"])

            save_message(request.session_id, "user", request.question)

        else:

            history = [message.model_dump() for message in request.history]

        result = ask_question(
            request.question, chat_history=history, user_id=str(current_user["id"])
        )

        if request.session_id:
            save_message(request.session_id, "assistant", result["answer"])

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Question processing failed: {str(error)}"
        )


# --------------------------------------------------
# STREAMING QUESTION - AUTHENTICATED
# --------------------------------------------------


@router.post("/ask/stream")
def ask_stream(
    request: QuestionRequest, current_user: dict = Depends(get_current_user)
):

    logger.debug("Streaming question endpoint reached.")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    conversation_summary = ""

    if request.session_id:

        if not session_exists(request.session_id, current_user["id"]):
            raise HTTPException(status_code=404, detail="Chat session not found.")

        history = get_chat_history(request.session_id, current_user["id"])

        conversation_summary = get_conversation_summary(
            request.session_id, current_user["id"]
        )

        logger.debug(
            "Loaded conversation context with %d history messages.", len(history)
        )

        save_message(request.session_id, "user", request.question)

    else:

        history = [message.model_dump() for message in request.history]

    # --------------------------------------------------
    # STREAM GENERATOR
    # --------------------------------------------------

    def generate():

        full_answer = ""

        try:

            for event in stream_answer(
                request.question,
                chat_history=history,
                user_id=str(current_user["id"]),
                conversation_summary=conversation_summary,
            ):

                if event["type"] == "token":
                    full_answer += event["content"]

                yield json.dumps(event) + "\n"

            # Save assistant answer
            if request.session_id and full_answer:

                save_message(request.session_id, "assistant", full_answer)

                # --------------------------------------
                # INCREMENTAL CONVERSATION SUMMARIZATION
                # --------------------------------------

                last_message_id = get_summary_checkpoint(
                    request.session_id, current_user["id"]
                )

                new_messages = get_messages_to_summarize(
                    request.session_id,
                    current_user["id"],
                    last_message_id,
                    keep_recent=10,
                )

                if new_messages:

                    existing_summary = get_conversation_summary(
                        request.session_id, current_user["id"]
                    )

                    new_summary = summarize_conversation(new_messages, existing_summary)

                    if new_summary:

                        latest_summarized_id = new_messages[-1]["id"]

                        update_conversation_summary(
                            request.session_id,
                            current_user["id"],
                            new_summary,
                            latest_summarized_id,
                        )

                        logger.debug("Incremental conversation summary updated.")
                        logger.debug("Conversation summary checkpoint updated.")

            yield json.dumps({"type": "done"}) + "\n"

        except Exception as error:

            logger.exception("An error occurred while streaming the response.")

            yield json.dumps({"type": "error", "content": str(error)}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


# --------------------------------------------------
# CREATE AND LIST DOCUMENT COLLECTIONS
# --------------------------------------------------


@router.get("/collections")
def list_collections(
    current_user: dict = Depends(get_current_user),
):

    collections = get_user_collections(current_user["id"])

    return {
        "collections": collections,
        "total": len(collections),
    }


@router.post("/collections")
def create_new_collection(
    request: CollectionRequest,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])
    collection_name = request.name.strip()

    if not collection_name:
        raise HTTPException(
            status_code=400,
            detail="Collection name cannot be empty.",
        )

    existing_collections = get_user_collections(user_id)

    for collection in existing_collections:

        if collection["name"].lower() == collection_name.lower():

            raise HTTPException(
                status_code=400,
                detail="A collection with this name already exists.",
            )

    collection = create_collection(
        name=collection_name,
        user_id=user_id,
    )

    return {
        "message": "Collection created successfully.",
        "collection": collection,
    }


# --------------------------------------------------
# RENAME DOCUMENT COLLECTION
# --------------------------------------------------


@router.put("/collections/{collection_id}")
def rename_existing_collection(
    collection_id: str,
    request: CollectionRequest,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])
    new_name = request.name.strip()

    if not new_name:
        raise HTTPException(
            status_code=400,
            detail="Collection name cannot be empty.",
        )

    existing_collections = get_user_collections(user_id)

    for collection in existing_collections:

        if (
            collection["collection_id"] != collection_id
            and collection["name"].lower() == new_name.lower()
        ):

            raise HTTPException(
                status_code=400,
                detail="A collection with this name already exists.",
            )

    renamed = rename_collection(
        collection_id=collection_id,
        user_id=user_id,
        new_name=new_name,
    )

    if not renamed:
        raise HTTPException(
            status_code=404,
            detail="Collection not found or access denied.",
        )

    return {
        "message": "Collection renamed successfully.",
        "collection_id": collection_id,
        "new_name": new_name,
    }


# --------------------------------------------------
# DELETE DOCUMENT COLLECTION
# --------------------------------------------------


@router.delete("/collections/{collection_id}")
def delete_existing_collection(
    collection_id: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    deleted = delete_collection(
        collection_id=collection_id,
        user_id=user_id,
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Collection not found or access denied.",
        )

    return {
        "message": "Collection deleted successfully.",
        "collection_id": collection_id,
    }


# --------------------------------------------------
# ASSIGN OR MOVE DOCUMENT TO COLLECTION
# --------------------------------------------------


@router.post("/documents/{filename}/collection")
def assign_document_collection(
    filename: str,
    request: DocumentCollectionRequest,
    current_user: dict = Depends(get_current_user),
):

    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    user_id = str(current_user["id"])

    assigned = assign_document_to_collection(
        filename=filename,
        collection_id=request.collection_id,
        user_id=user_id,
    )

    if not assigned:
        raise HTTPException(
            status_code=404,
            detail="Document or collection not found, or access denied.",
        )

    return {
        "message": "Document collection updated successfully.",
        "filename": filename,
        "collection_id": request.collection_id,
    }


# --------------------------------------------------
# GET DOCUMENTS INSIDE A COLLECTION
# --------------------------------------------------


@router.get("/collections/{collection_id}/documents")
def list_collection_documents(
    collection_id: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    user_collections = get_user_collections(user_id)

    collection_exists = any(
        collection["collection_id"] == collection_id for collection in user_collections
    )

    if not collection_exists:
        raise HTTPException(
            status_code=404,
            detail="Collection not found or access denied.",
        )

    documents = get_collection_documents(
        collection_id=collection_id,
        user_id=user_id,
    )

    return {
        "collection_id": collection_id,
        "documents": documents,
        "total": len(documents),
    }


# --------------------------------------------------
# GET ALL USER DOCUMENTS
# --------------------------------------------------


@router.get("/documents")
def list_documents(current_user: dict = Depends(get_current_user)):
    documents = get_all_documents(current_user["id"])

    detailed_documents = []

    for document in documents:
        file_path = Path(document["file_path"])

        file_size = file_path.stat().st_size if file_path.is_file() else 0

        file_type = file_path.suffix.replace(".", "").upper()

        detailed_documents.append(
            {**document, "file_size": file_size, "file_type": file_type}
        )

    return {"documents": detailed_documents}


# --------------------------------------------------
# SHARE DOCUMENT WITH ANOTHER USER
# --------------------------------------------------


@router.post("/documents/{filename}/share")
def share_document_with_user(
    filename: str,
    request: ShareDocumentRequest,
    current_user: dict = Depends(get_current_user),
):

    owner_user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    # Check document ownership
    document = get_document(filename, owner_user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Find recipient using email
    recipient = get_user_by_email(str(request.email))

    if not recipient:
        raise HTTPException(
            status_code=404, detail="User with this email was not found."
        )

    # Prevent sharing with yourself
    if str(recipient["id"]) == owner_user_id:
        raise HTTPException(
            status_code=400, detail="You cannot share a document with yourself."
        )

    # Save sharing permission
    shared = share_document(
        filename=filename,
        owner_user_id=owner_user_id,
        recipient_user_id=recipient["id"],
        permission=request.permission,
    )

    if not shared:
        raise HTTPException(status_code=400, detail="Could not share document.")
        # Record document sharing activity
    log_document_activity(
        filename=filename,
        user_id=owner_user_id,
        action="shared",
        details={
            "shared_with_user_id": str(recipient["id"]),
            "shared_with_username": recipient["username"],
            "shared_with_email": recipient["email"],
            "permission": request.permission,
        },
    )

    logger.debug("Conversation summary checkpoint updated.")

    return {
        "message": "Document shared successfully.",
        "filename": filename,
        "shared_with": {
            "username": recipient["username"],
            "email": recipient["email"],
        },
        "permission": request.permission,
    }


# --------------------------------------------------
# GET DOCUMENTS SHARED WITH CURRENT USER
# --------------------------------------------------


@router.get("/documents/shared")
def list_shared_documents(
    current_user: dict = Depends(get_current_user),
):

    shared_documents = get_shared_documents(current_user["id"])

    detailed_documents = []

    for document in shared_documents:

        # Return only safe document information.
        detailed_documents.append(
            {
                "filename": document.get("filename"),
                "owner_username": document.get("owner_username", "Unknown"),
                "permission": document.get("permission", "view"),
                "category": document.get("category", "Uncategorized"),
                "tags": document.get("tags", []),
                "chunk_count": document.get("chunk_count", 0),
                "processing_status": document.get("processing_status"),
                "uploaded_at": document.get("uploaded_at"),
                "file_type": Path(document.get("filename", ""))
                .suffix.replace(".", "")
                .upper(),
            }
        )

    return {
        "shared_documents": detailed_documents,
        "total": len(detailed_documents),
    }


@router.get("/documents/{filename}/shared-users")
def list_document_shared_users(
    filename: str,
    current_user: dict = Depends(get_current_user),
):

    from backend.document_management.document_registry import (
        get_document_shared_users,
    )
    from backend.auth.authentication import get_user_by_id

    shared_users = get_document_shared_users(
        filename,
        current_user["id"],
    )

    detailed_users = []

    for entry in shared_users:

        user = get_user_by_id(entry["user_id"])

        if user:

            detailed_users.append(
                {
                    "user_id": entry["user_id"],
                    "username": user.get("username"),
                    "email": user.get("email"),
                    "permission": entry.get("permission", "view"),
                    "shared_at": entry.get("shared_at"),
                }
            )

    return {
        "filename": filename,
        "shared_users": detailed_users,
        "total": len(detailed_users),
    }


@router.put("/documents/{filename}/share/{recipient_user_id}")
def update_document_permission(
    filename: str,
    recipient_user_id: str,
    permission: str,
    current_user: dict = Depends(get_current_user),
):

    from backend.document_management.document_registry import share_document

    success = share_document(
        filename,
        current_user["id"],
        recipient_user_id,
        permission,
    )

    if not success:
        raise HTTPException(
            status_code=400,
            detail="Unable to update document permission.",
        )

    return {
        "message": "Document permission updated successfully.",
        "filename": filename,
        "recipient_user_id": recipient_user_id,
        "permission": permission,
    }


# --------------------------------------------------
# REVOKE DOCUMENT SHARING ACCESS
# --------------------------------------------------


@router.delete("/documents/{filename}/share/{recipient_user_id}")
def revoke_shared_document_access(
    filename: str,
    recipient_user_id: str,
    current_user: dict = Depends(get_current_user),
):

    owner_user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    revoked = revoke_document_access(
        filename=filename,
        owner_user_id=owner_user_id,
        recipient_user_id=recipient_user_id,
    )

    if not revoked:
        raise HTTPException(
            status_code=404,
            detail="Sharing permission not found.",
        )

    # Record document sharing revocation activity
    log_document_activity(
        filename=filename,
        user_id=owner_user_id,
        action="sharing_revoked",
        details={
            "recipient_user_id": recipient_user_id,
        },
    )

    logger.info("Document sharing revocation recorded.")

    return {
        "message": "Document sharing access revoked successfully.",
        "filename": filename,
        "recipient_user_id": recipient_user_id,
    }


@router.post("/documents/download-zip")
def download_selected_documents(
    filenames: list[str],
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    if not filenames:
        raise HTTPException(
            status_code=400, detail="Please select at least one document."
        )

    if len(filenames) != len(set(filenames)):
        raise HTTPException(
            status_code=400, detail="Duplicate filenames are not allowed."
        )

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zip_file:

        for filename in filenames:

            document = get_document(filename, user_id)

            if not document:
                raise HTTPException(
                    status_code=404, detail=f"Document not found: {filename}"
                )

            file_path = Path(document["file_path"])

            if not file_path.is_file():
                raise HTTPException(
                    status_code=404, detail=f"Original file not found: {filename}"
                )

            zip_file.write(
                file_path,
                arcname=Path(filename).name,
            )

    zip_buffer.seek(0)

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="selected_documents.zip"'
        },
    )


@router.get("/documents/{filename}/preview")
def preview_document(
    filename: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])
    logger.debug("Document preview requested.")

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    # ------------------------------------------
    # CHECK DOCUMENT OWNERSHIP FIRST
    # ------------------------------------------

    documents = get_all_documents(user_id)

    document = next((doc for doc in documents if doc["filename"] == filename), None)

    # ------------------------------------------
    # IF NOT OWNER, CHECK SHARED ACCESS
    # ------------------------------------------

    if not document:

        shared_document = get_shared_document(filename, user_id)

        if not shared_document:
            raise HTTPException(
                status_code=404, detail="Document not found or access denied."
            )

        permission = shared_document.get("permission", "view")

        if permission not in ["view", "download"]:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to preview this document.",
            )

        document = shared_document

    # ------------------------------------------
    # CHECK ORIGINAL FILE
    # ------------------------------------------

    file_path = Path(document["file_path"])
    logger.debug("Document access permission verified.")
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Document file not found.")

    # ------------------------------------------
    # RETURN DOCUMENT PREVIEW
    # ------------------------------------------

    return FileResponse(
        path=file_path,
        media_type="application/pdf",
        filename=filename,
        content_disposition_type="inline",
    )


# --------------------------------------------------
# DOWNLOAD DOCUMENT WITH PERMISSION CHECK
# --------------------------------------------------


@router.get("/documents/{filename}/download")
def download_document(
    filename: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    # Validate filename
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    # Check whether the current user owns the document
    document = get_document(filename, user_id)

    # If not the owner, check shared access
    if not document:

        shared_document = get_shared_document(filename, user_id)

        if not shared_document:
            raise HTTPException(
                status_code=404, detail="Document not found or access denied."
            )

        permission = shared_document.get("permission", "view")

        # Only download permission is allowed
        if permission != "download":
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to download this document.",
            )

        document = shared_document

    # Check whether the file exists
    file_path = Path(document["file_path"])

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Document file not found.")

    # Return document as a downloadable attachment
    return FileResponse(
        path=file_path,
        media_type="application/octet-stream",
        filename=filename,
        content_disposition_type="attachment",
    )


# --------------------------------------------------
# DELETE DOCUMENT
# --------------------------------------------------


@router.delete("/documents/{filename}")
def delete_document(filename: str, current_user: dict = Depends(get_current_user)):

    user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    file_path = Path(document["file_path"])

    try:

        get_vectorstore().delete(
            where={"$and": [{"source": str(file_path)}, {"user_id": user_id}]}
        )

        if file_path.exists():
            file_path.unlink()

        remove_document(filename, user_id)
        # Record document deletion activity
        log_document_activity(
            filename=filename,
            user_id=user_id,
            action="deleted",
            details={
                "original_filename": document.get("original_filename", filename),
                "file_type": Path(filename).suffix.replace(".", "").upper(),
                "content_hash": document.get("content_hash"),
            },
        )

        logger.info("Document deletion activity recorded.")

        return {"message": "Document deleted successfully.", "filename": filename}

    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Document deletion failed: {str(error)}"
        )


@router.put("/documents/{filename}/metadata")
def update_document_details(
    filename: str,
    metadata: DocumentMetadataRequest,
    current_user: dict = Depends(get_current_user),
):
    category = metadata.category.strip()

    if not category:
        raise HTTPException(status_code=400, detail="Category cannot be empty.")

    tags = list(dict.fromkeys(tag.strip() for tag in metadata.tags if tag.strip()))

    if len(tags) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 tags are allowed.")

    updated = update_document_metadata(
        filename=filename, user_id=current_user["id"], category=category, tags=tags
    )

    if not updated:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "message": "Document metadata updated successfully.",
        "filename": filename,
        "category": category,
        "tags": tags,
    }


# --------------------------------------------------
# REPROCESS DOCUMENT
# --------------------------------------------------


@router.post("/documents/{filename}/reprocess")
def reprocess_document(
    filename: str,
    current_user: dict = Depends(get_current_user),
):
    user_id = str(current_user["id"])

    # Check document ownership
    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    file_path = Path(document["file_path"])

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Original document file not found.")

    try:
        # Extract document text
        documents = load_document(file_path)

        # Split into chunks
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No readable text was found in this document.")

        # Add metadata to chunks
        for chunk in chunks:
            chunk.metadata["source"] = str(file_path)
            chunk.metadata["document_id"] = filename
            chunk.metadata["content_hash"] = document["content_hash"]
            chunk.metadata["user_id"] = user_id

        vectorstore = get_vectorstore()

        # Find existing chunks
        document_filter = {"$and": [{"source": str(file_path)}, {"user_id": user_id}]}

        existing_data = vectorstore.get(where=document_filter)

        old_chunk_ids = existing_data.get("ids", [])

        # Add newly processed chunks
        new_chunk_ids = [str(uuid.uuid4()) for _ in chunks]

        vectorstore.add_documents(documents=chunks, ids=new_chunk_ids)

        # Delete old chunks
        if old_chunk_ids:
            vectorstore.delete(ids=old_chunk_ids)

        # Update chunk count
        update_document_chunk_count(
            filename=filename, user_id=user_id, chunk_count=len(chunks)
        )

        # Update processing status
        update_document_processing_status(
            filename=filename, user_id=user_id, status="processed"
        )

        # Record document reprocessing activity
        log_document_activity(
            filename=filename,
            user_id=user_id,
            action="reprocessed",
            details={
                "chunks": len(chunks),
                "content_hash": document["content_hash"],
            },
        )

        logger.info("Document reprocessing activity recorded.")

        return {
            "message": "Document reprocessed successfully.",
            "filename": filename,
            "chunks": len(chunks),
            "processing_status": "processed",
        }

    except Exception as error:

        # Mark document as failed
        try:
            update_document_processing_status(
                filename=filename, user_id=user_id, status="failed"
            )
        except Exception:
            pass

        raise HTTPException(
            status_code=500, detail=f"Document reprocessing failed: {str(error)}"
        )


@router.post("/documents/{filename}/versions")
async def upload_document_version(
    filename: str,
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    original_path = Path(document["file_path"])

    if not original_path.is_file():
        raise HTTPException(status_code=404, detail="Original document file not found.")

    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, detail="Only PDF, DOCX and TXT files are supported."
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File size must not exceed 20 MB.")

    content_hash = calculate_file_hash(file_bytes)

    current_version = document.get("version", 1)
    version_filename = f"{uuid.uuid4().hex}_v{current_version + 1}_{original_name}"
    new_file_path = DOCUMENTS_DIR / version_filename

    vectorstore = get_vectorstore()
    new_chunk_ids = []
    old_chunk_ids = []

    try:
        new_file_path.write_bytes(file_bytes)

        documents = load_document(new_file_path)
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No readable text was found in this document.")

        for chunk in chunks:
            chunk.metadata["source"] = str(new_file_path)
            chunk.metadata["document_id"] = filename
            chunk.metadata["content_hash"] = content_hash
            chunk.metadata["user_id"] = user_id

        old_data = vectorstore.get(
            where={
                "$and": [
                    {"source": str(original_path)},
                    {"user_id": user_id},
                ]
            }
        )

        old_chunk_ids = old_data.get("ids", [])

        new_chunk_ids = [str(uuid.uuid4()) for _ in chunks]

        vectorstore.add_documents(
            documents=chunks,
            ids=new_chunk_ids,
        )

        success = add_document_version(
            filename=filename,
            user_id=user_id,
            new_file_path=new_file_path,
            content_hash=content_hash,
            chunk_count=len(chunks),
        )

        if not success:
            raise ValueError("Could not update document version registry.")

        if old_chunk_ids:
            vectorstore.delete(ids=old_chunk_ids)

        return {
            "message": "New document version uploaded successfully.",
            "filename": filename,
            "version": current_version + 1,
            "chunks": len(chunks),
            "processing_status": "processed",
        }

    except Exception as error:

        if new_chunk_ids:
            try:
                vectorstore.delete(ids=new_chunk_ids)
            except Exception:
                pass

        # Do not delete the new file if the registry already points to it.
        latest_document = get_document(filename, user_id)

        if (
            new_file_path.exists()
            and latest_document
            and latest_document.get("file_path") != str(new_file_path)
        ):
            new_file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Document version upload failed: {str(error)}",
        )


@router.get("/documents/{filename}/versions")
def get_document_versions(
    filename: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    current_version = document.get("version", 1)

    version_history = document.get("version_history", [])

    versions = []

    for old_version in version_history:

        versions.append(
            {
                "version": old_version.get("version"),
                "content_hash": old_version.get("content_hash"),
                "chunk_count": old_version.get("chunk_count", 0),
                "saved_at": old_version.get("saved_at"),
            }
        )

    versions.append(
        {
            "version": current_version,
            "content_hash": document.get("content_hash"),
            "chunk_count": document.get("chunk_count", 0),
            "saved_at": document.get("updated_at", document.get("uploaded_at")),
            "current": True,
        }
    )

    return {
        "filename": filename,
        "current_version": current_version,
        "total_versions": len(versions),
        "versions": versions,
    }


@router.post("/documents/{filename}/versions/{version_number}/restore")
def restore_document_version(
    filename: str,
    version_number: int,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    current_version = document.get("version", 1)

    if version_number == current_version:
        raise HTTPException(status_code=400, detail="This version is already active.")

    previous_version = get_document_version(
        filename,
        user_id,
        version_number,
    )

    if not previous_version:
        raise HTTPException(
            status_code=404, detail="Requested document version not found."
        )

    archived_path = Path(previous_version["file_path"])

    if not archived_path.is_file():
        raise HTTPException(status_code=404, detail="Archived version file not found.")

    current_path = Path(document["file_path"])

    restored_filename = (
        f"{uuid.uuid4().hex}_v{current_version + 1}_restored_{filename[33:]}"
    )

    restored_path = DOCUMENTS_DIR / restored_filename

    vectorstore = get_vectorstore()
    new_chunk_ids = []

    try:

        # Copy archived file into a new active-version file.
        restored_path.write_bytes(archived_path.read_bytes())

        documents = load_document(restored_path)
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No readable text was found in this version.")

        restored_hash = previous_version["content_hash"]

        for chunk in chunks:
            chunk.metadata["source"] = str(restored_path)
            chunk.metadata["document_id"] = filename
            chunk.metadata["content_hash"] = restored_hash
            chunk.metadata["user_id"] = user_id

        old_data = vectorstore.get(
            where={
                "$and": [
                    {"source": str(current_path)},
                    {"user_id": user_id},
                ]
            }
        )

        old_chunk_ids = old_data.get("ids", [])

        new_chunk_ids = [str(uuid.uuid4()) for _ in chunks]

        vectorstore.add_documents(
            documents=chunks,
            ids=new_chunk_ids,
        )

        success = add_document_version(
            filename=filename,
            user_id=user_id,
            new_file_path=restored_path,
            content_hash=restored_hash,
            chunk_count=len(chunks),
        )

        if not success:
            raise ValueError("Could not update the document registry.")

        if old_chunk_ids:
            vectorstore.delete(ids=old_chunk_ids)

        return {
            "message": "Document version restored successfully.",
            "filename": filename,
            "restored_from_version": version_number,
            "new_version": current_version + 1,
            "chunks": len(chunks),
            "processing_status": "processed",
        }

    except Exception as error:

        if new_chunk_ids:
            try:
                vectorstore.delete(ids=new_chunk_ids)
            except Exception:
                pass

        latest_document = get_document(filename, user_id)

        if (
            restored_path.exists()
            and latest_document
            and latest_document.get("file_path") != str(restored_path)
        ):
            restored_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Document restoration failed: {str(error)}",
        )


# --------------------------------------------------
# CREATE CHAT
# --------------------------------------------------


@router.post("/chats")
def create_new_chat(current_user: dict = Depends(get_current_user)):

    session_id = create_session(current_user["id"])

    return {"session_id": session_id, "message": "Chat created successfully"}


# --------------------------------------------------
# LIST USER CHATS
# --------------------------------------------------


@router.get("/chats")
def list_chats(current_user: dict = Depends(get_current_user)):

    return {"chats": get_all_sessions(current_user["id"])}


# --------------------------------------------------
# GET CHAT HISTORY
# --------------------------------------------------


@router.get("/chats/{session_id}")
def load_chat(session_id: str, current_user: dict = Depends(get_current_user)):

    if not session_exists(session_id, current_user["id"]):
        raise HTTPException(status_code=404, detail="Chat session not found.")

    return {"messages": get_chat_history(session_id, current_user["id"])}


# --------------------------------------------------
# DELETE USER CHAT
# --------------------------------------------------


@router.delete("/chats/{session_id}")
def remove_chat(session_id: str, current_user: dict = Depends(get_current_user)):

    deleted = delete_session(session_id, current_user["id"])

    if not deleted:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    return {"message": "Conversation deleted successfully."}


# --------------------------------------------------
# USER REGISTRATION
# --------------------------------------------------


@router.post("/auth/register")
def register(request: RegisterRequest):

    try:
        register_user(request.username, request.email, request.password)

        return {"message": "Registration successful"}

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------


@router.post("/auth/login")
def login(request: LoginRequest):

    user = authenticate_user(request.username, request.password)

    if not user:
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    token = create_access_token(user["id"])

    return {"access_token": token, "token_type": "bearer", "username": user["username"]}


# --------------------------------------------------
# GET CURRENT USER PROFILE
# --------------------------------------------------


@router.get("/auth/me")
def get_profile(current_user: dict = Depends(get_current_user)):

    return current_user


@router.get("/debug/document-access/{filename}")
def debug_document_access(
    filename: str,
    current_user: dict = Depends(get_current_user),
):
    user_id = str(current_user["id"])

    owned_documents = get_all_documents(user_id)

    owned_document = next(
        (doc for doc in owned_documents if doc["filename"] == filename), None
    )

    shared_document = get_shared_document(filename, user_id)

    return {
        "current_user_id": user_id,
        "username": current_user["username"],
        "is_owner": owned_document is not None,
        "has_shared_access": shared_document is not None,
        "shared_permission": (
            shared_document.get("permission") if shared_document else None
        ),
    }


@router.get("/documents/{filename}/activity")
def get_document_activity_history(
    filename: str,
    current_user: dict = Depends(get_current_user),
):

    user_id = str(current_user["id"])

    # Validate filename
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    # Check document ownership
    document = get_document(filename, user_id)

    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Retrieve activity history
    activities = get_document_activity(
        filename=filename,
        user_id=user_id,
    )

    return {
        "filename": filename,
        "total_activities": len(activities),
        "activities": activities,
    }
