import uuid

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_test_user(client):
    unique_id = uuid.uuid4().hex[:10]

    username = f"test_{unique_id}"
    email = f"{username}@example.com"
    password = "TestPassword123!"

    response = client.post(
        "/auth/register",
        json={
            "username": username,
            "email": email,
            "password": password,
        },
    )

    assert response.status_code == 200

    return username, password


def test_user_registration(client):
    unique_id = uuid.uuid4().hex[:10]

    response = client.post(
        "/auth/register",
        json={
            "username": f"register_{unique_id}",
            "email": f"register_{unique_id}@example.com",
            "password": "TestPassword123!",
        },
    )

    assert response.status_code == 200
    assert response.json()["message"] == "Registration successful"


def test_user_login_success(client):
    username, password = create_test_user(client)

    response = client.post(
        "/auth/login",
        json={
            "username": username,
            "password": password,
        },
    )

    assert response.status_code == 200
    assert "access_token" in response.json()
    assert response.json()["token_type"] == "bearer"


def test_user_login_invalid_password(client):
    username, _ = create_test_user(client)

    response = client.post(
        "/auth/login",
        json={
            "username": username,
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401


def test_user_login_nonexistent_user(client):
    response = client.post(
        "/auth/login",
        json={
            "username": "nonexistent_user",
            "password": "TestPassword123!",
        },
    )

    assert response.status_code == 401


def test_profile_without_token(client):
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_profile_with_invalid_token(client):
    response = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer invalid_token"},
    )

    assert response.status_code == 401


def test_profile_with_valid_token(client):
    username, password = create_test_user(client)

    login_response = client.post(
        "/auth/login",
        json={
            "username": username,
            "password": password,
        },
    )

    token = login_response.json()["access_token"]

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["username"] == username
