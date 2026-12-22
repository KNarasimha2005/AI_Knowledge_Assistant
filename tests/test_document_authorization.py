import uuid

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.document_management import document_registry
from backend.api import routes


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def isolated_registry(monkeypatch, tmp_path):
    registry_file = tmp_path / "test_document_registry.json"

    monkeypatch.setattr(
        document_registry,
        "REGISTRY_FILE",
        registry_file,
    )

    return tmp_path


def create_user(client):
    unique_id = uuid.uuid4().hex[:10]

    username = f"user_{unique_id}"
    email = f"{username}@example.com"
    password = "TestPassword123!"

    register_response = client.post(
        "/auth/register",
        json={
            "username": username,
            "email": email,
            "password": password,
        },
    )

    assert register_response.status_code == 200

    login_response = client.post(
        "/auth/login",
        json={
            "username": username,
            "password": password,
        },
    )

    assert login_response.status_code == 200

    token = login_response.json()["access_token"]

    profile_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert profile_response.status_code == 200

    return {
        "username": username,
        "token": token,
        "id": str(profile_response.json()["id"]),
    }


def auth_headers(user):
    return {"Authorization": f"Bearer {user['token']}"}


def create_test_document(directory, filename, user_id):
    from backend.document_management.document_registry import add_document

    file_path = directory / filename
    file_path.write_text(
        "This is a test document.",
        encoding="utf-8",
    )

    add_document(
        filename=filename,
        file_path=file_path,
        content_hash=uuid.uuid4().hex,
        chunk_count=1,
        user_id=user_id,
    )

    return file_path


def test_users_only_see_their_own_documents(
    client,
    isolated_registry,
):
    user_a = create_user(client)
    user_b = create_user(client)

    create_test_document(
        isolated_registry,
        "private_user_a.txt",
        user_a["id"],
    )

    create_test_document(
        isolated_registry,
        "private_user_b.txt",
        user_b["id"],
    )
    response_a = client.get(
        "/documents",
        headers=auth_headers(user_a),
    )

    response_b = client.get(
        "/documents",
        headers=auth_headers(user_b),
    )

    assert response_a.status_code == 200
    assert response_b.status_code == 200

    filenames_a = {doc["filename"] for doc in response_a.json()["documents"]}

    filenames_b = {doc["filename"] for doc in response_b.json()["documents"]}

    assert "private_user_a.txt" in filenames_a
    assert "private_user_b.txt" not in filenames_a

    assert "private_user_b.txt" in filenames_b
    assert "private_user_a.txt" not in filenames_b


def test_user_cannot_preview_another_users_document(
    client,
    isolated_registry,
):
    user_a = create_user(client)
    user_b = create_user(client)

    create_test_document(
        isolated_registry,
        "private_preview.txt",
        "1",
    )

    response = client.get(
        "/documents/private_preview.txt/preview",
        headers=auth_headers(user_b),
    )

    assert response.status_code == 404


def test_user_cannot_download_another_users_document(
    client,
    isolated_registry,
):
    user_a = create_user(client)
    user_b = create_user(client)

    create_test_document(
        isolated_registry,
        "private_download.txt",
        "1",
    )

    response = client.get(
        "/documents/private_download.txt/download",
        headers=auth_headers(user_b),
    )

    assert response.status_code == 404


def test_user_cannot_preview_document_without_token(
    client,
    isolated_registry,
):
    response = client.get("/documents/private_preview.txt/preview")

    assert response.status_code == 401


def test_user_cannot_download_document_without_token(
    client,
    isolated_registry,
):
    response = client.get("/documents/private_download.txt/download")

    assert response.status_code == 401


def test_view_permission_allows_preview_but_denies_download(
    client,
    isolated_registry,
):
    from backend.document_management.document_registry import share_document

    owner = create_user(client)
    recipient = create_user(client)

    filename = "shared_view.txt"

    create_test_document(
        isolated_registry,
        filename,
        owner["id"],
    )

    assert share_document(
        filename,
        owner["id"],
        recipient["id"],
        permission="view",
    )

    preview = client.get(
        f"/documents/{filename}/preview",
        headers=auth_headers(recipient),
    )

    download = client.get(
        f"/documents/{filename}/download",
        headers=auth_headers(recipient),
    )

    assert preview.status_code == 200
    assert download.status_code == 403


def test_download_permission_allows_preview_and_download(
    client,
    isolated_registry,
):
    from backend.document_management.document_registry import share_document

    owner = create_user(client)
    recipient = create_user(client)

    filename = "shared_download.txt"

    create_test_document(
        isolated_registry,
        filename,
        owner["id"],
    )

    assert share_document(
        filename,
        owner["id"],
        recipient["id"],
        permission="download",
    )

    preview = client.get(
        f"/documents/{filename}/preview",
        headers=auth_headers(recipient),
    )

    download = client.get(
        f"/documents/{filename}/download",
        headers=auth_headers(recipient),
    )

    assert preview.status_code == 200
    assert download.status_code == 200


def test_unshared_document_cannot_be_previewed(
    client,
    isolated_registry,
):
    owner = create_user(client)
    recipient = create_user(client)

    filename = "unshared_preview.txt"

    create_test_document(
        isolated_registry,
        filename,
        owner["id"],
    )

    response = client.get(
        f"/documents/{filename}/preview",
        headers=auth_headers(recipient),
    )

    assert response.status_code == 404


def test_unshared_document_cannot_be_downloaded(
    client,
    isolated_registry,
):
    owner = create_user(client)
    recipient = create_user(client)

    filename = "unshared_download.txt"

    create_test_document(
        isolated_registry,
        filename,
        owner["id"],
    )

    response = client.get(
        f"/documents/{filename}/download",
        headers=auth_headers(recipient),
    )

    assert response.status_code == 404


def test_upload_rejects_unsupported_file_type(client):
    user = create_user(client)

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "malware.exe",
                b"test content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert "Only PDF, DOCX and TXT" in response.json()["detail"]


def test_upload_rejects_empty_file(client):
    user = create_user(client)

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_rejects_oversized_file(client, monkeypatch):
    user = create_user(client)

    monkeypatch.setattr(routes, "MAX_FILE_SIZE", 10)

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "large.txt",
                b"A" * 11,
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert "20 MB" in response.json()["detail"]


def test_upload_rejects_duplicate_document(client, monkeypatch):
    user = create_user(client)

    monkeypatch.setattr(
        routes,
        "find_document_by_hash",
        lambda content_hash, user_id: {"filename": "existing_document.txt"},
    )

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "duplicate.txt",
                b"Already uploaded content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 409
    assert "already uploaded" in response.json()["detail"]


def test_upload_requires_authentication(client):
    response = client.post(
        "/upload",
        files={
            "file": (
                "test.txt",
                b"Some content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 401


from types import SimpleNamespace


def test_successful_document_upload(client, monkeypatch, tmp_path):
    user = create_user(client)

    # Use an isolated upload directory.
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setattr(routes, "DOCUMENTS_DIR", upload_dir)

    # Mock document processing.
    monkeypatch.setattr(
        routes,
        "load_document",
        lambda file_path: ["mock document"],
    )

    chunks = [
        SimpleNamespace(metadata={}),
        SimpleNamespace(metadata={}),
    ]

    monkeypatch.setattr(
        routes,
        "split_documents",
        lambda documents: chunks,
    )

    # Mock duplicate detection.
    monkeypatch.setattr(
        routes,
        "find_document_by_hash",
        lambda content_hash, user_id: None,
    )

    # Mock vector database.
    class FakeVectorStore:
        def add_documents(self, documents, ids):
            assert len(documents) == 2
            assert len(ids) == 2

    monkeypatch.setattr(
        routes,
        "get_vectorstore",
        lambda: FakeVectorStore(),
    )

    # Mock registry and activity operations.
    monkeypatch.setattr(routes, "add_document", lambda **kwargs: None)
    monkeypatch.setattr(
        routes,
        "update_document_processing_status",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        routes,
        "log_document_activity",
        lambda **kwargs: None,
    )

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "sample.txt",
                b"Sample document content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["message"] == "Document uploaded successfully."
    assert result["chunks"] == 2
    assert result["processing_status"] == "processed"

    uploaded_file = upload_dir / result["filename"]

    assert uploaded_file.exists()
    assert uploaded_file.read_bytes() == b"Sample document content"


def test_failed_upload_removes_partial_file_and_chunks(
    client,
    monkeypatch,
    tmp_path,
):
    user = create_user(client)

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setattr(routes, "DOCUMENTS_DIR", upload_dir)

    monkeypatch.setattr(
        routes,
        "load_document",
        lambda file_path: ["mock document"],
    )

    chunks = [
        SimpleNamespace(metadata={}),
    ]

    monkeypatch.setattr(
        routes,
        "split_documents",
        lambda documents: chunks,
    )

    monkeypatch.setattr(
        routes,
        "find_document_by_hash",
        lambda content_hash, user_id: None,
    )

    class FakeVectorStore:
        def __init__(self):
            self.delete_called = False

        def add_documents(self, documents, ids):
            raise RuntimeError("Simulated ChromaDB failure")

        def delete(self, where):
            self.delete_called = True

    fake_vectorstore = FakeVectorStore()

    monkeypatch.setattr(
        routes,
        "get_vectorstore",
        lambda: fake_vectorstore,
    )

    processing_statuses = []

    def fake_update_status(filename, user_id, status):
        processing_statuses.append(status)

    monkeypatch.setattr(
        routes,
        "update_document_processing_status",
        fake_update_status,
    )

    response = client.post(
        "/upload",
        headers=auth_headers(user),
        files={
            "file": (
                "failed.txt",
                b"Content that will fail processing",
                "text/plain",
            )
        },
    )

    assert response.status_code == 500
    assert "Simulated ChromaDB failure" in response.json()["detail"]

    # The partially uploaded file must be deleted.
    assert list(upload_dir.iterdir()) == []

    # The cleanup must attempt to remove indexed chunks.
    assert fake_vectorstore.delete_called is True

    # The failed status must be recorded.
    assert "failed" in processing_statuses
