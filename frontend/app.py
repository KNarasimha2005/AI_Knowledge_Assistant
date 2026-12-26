import json
from datetime import datetime
from urllib.parse import quote
import os

import requests
import streamlit as st
import csv
import io
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8000"),
)


st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
)


# ==========================================
# SESSION STATE
# ==========================================

DEFAULTS = {
    "access_token": None,
    "user": None,
    "session_id": None,
    "messages": [],
    "last_stream_sources": [],
    "preview_filename": None,
    "search_query": "",
    "file_type_filter": "All",
    "category_filter": "All",
    "tags_filter": [],
    "select_all_documents": False,
    "confirm_bulk_delete": False,
    "bulk_delete_result": None,
    "_visible_document_filenames": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# AUTHENTICATION HELPERS
# ==========================================


def auth_headers():
    token = st.session_state.get("access_token")

    if not token:
        return {}

    return {"Authorization": f"Bearer {token}"}


def register_user(username, email, password):

    try:
        response = requests.post(
            f"{API_URL}/auth/register",
            json={
                "username": username,
                "email": email,
                "password": password,
            },
            timeout=20,
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Registration failed: {error.response.text}")
        else:
            st.error(f"Registration failed: {error}")

        return None


def login_user(username, password):

    try:
        response = requests.post(
            f"{API_URL}/auth/login",
            json={
                "username": username,
                "password": password,
            },
            timeout=20,
        )

        response.raise_for_status()

        token = response.json().get("access_token")

        if not token:
            st.error("Login response does not contain an access token.")
            return False

        st.session_state.access_token = token

        profile_response = requests.get(
            f"{API_URL}/auth/me",
            headers=auth_headers(),
            timeout=20,
        )

        profile_response.raise_for_status()

        st.session_state.user = profile_response.json()
        st.session_state.session_id = None
        st.session_state.messages = []
        st.session_state.preview_filename = None

        return True

    except requests.RequestException as error:

        st.session_state.access_token = None

        if error.response is not None:
            st.error(f"Login failed: {error.response.text}")
        else:
            st.error(f"Login failed: {error}")

        return False


def logout_user():

    st.session_state.access_token = None
    st.session_state.user = None
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.last_stream_sources = []
    st.session_state.preview_filename = None


# ==========================================
# DOCUMENT API HELPERS
# ==========================================


def get_documents():

    try:

        response = requests.get(
            f"{API_URL}/documents",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json().get("documents", [])

    except requests.RequestException as error:

        st.error(f"Could not retrieve documents: {error}")
        return []


# --------------------------------------------------
# DOCUMENT COLLECTION API HELPERS
# --------------------------------------------------


def get_collections():

    try:

        response = requests.get(
            f"{API_URL}/collections",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json().get("collections", [])

    except requests.RequestException as error:

        st.error(f"Could not retrieve collections: {error}")
        return []


def create_collection_api(name):

    try:
        response = requests.post(
            f"{API_URL}/collections",
            json={"name": name},
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Could not create collection: {error}")
        return None


def rename_collection_api(collection_id, new_name):

    try:
        response = requests.put(
            f"{API_URL}/collections/{collection_id}",
            json={"name": new_name},
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Could not rename collection: {error}")
        return None


def delete_collection_api(collection_id):

    try:
        response = requests.delete(
            f"{API_URL}/collections/{collection_id}",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Could not delete collection: {error}")
        return None


# --------------------------------------------------
# DOCUMENT COLLECTION ASSIGNMENT HELPERS
# --------------------------------------------------


def assign_document_to_collection_api(filename, collection_id):

    try:
        response = requests.post(
            f"{API_URL}/documents/{quote(filename, safe='')}/collection",
            json={"collection_id": collection_id},
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Could not update document collection: {error}")
        return None


def get_collection_documents_api(collection_id):

    try:
        response = requests.get(
            f"{API_URL}/collections/{collection_id}/documents",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json().get("documents", [])

    except requests.RequestException as error:

        st.error(f"Could not retrieve collection documents: {error}")
        return []


def export_documents_to_csv(documents):

    output = io.StringIO()

    writer = csv.writer(output)

    # CSV column headings
    writer.writerow(
        [
            "Filename",
            "File Type",
            "Category",
            "Tags",
            "Chunk Count",
            "Processing Status",
            "Uploaded At",
        ]
    )

    # Add document information
    for document in documents:

        filename = document.get("filename", "")

        file_type = document.get("file_type", "Unknown")

        category = document.get("category", "Uncategorized")

        tags = ", ".join(document.get("tags", []))

        chunk_count = document.get("chunk_count", 0)

        processing_status = document.get(
            "processing_status",
            "not_processed",
        )

        uploaded_at = document.get("uploaded_at", "")

        writer.writerow(
            [
                filename,
                file_type,
                category,
                tags,
                chunk_count,
                processing_status,
                uploaded_at,
            ]
        )

    return output.getvalue().encode("utf-8-sig")


def upload_document(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    response = requests.post(
        f"{API_URL}/upload",
        files=files,
        headers=auth_headers(),
        timeout=300,
    )

    response.raise_for_status()

    return response.json()


def delete_document(filename):

    try:
        safe_filename = quote(filename, safe="")

        response = requests.delete(
            f"{API_URL}/documents/{safe_filename}",
            headers=auth_headers(),
            timeout=60,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Document deletion failed: {error.response.text}")
        else:
            st.error(f"Document deletion failed: {error}")

        return None


def reprocess_document(filename):

    try:
        safe_filename = quote(filename, safe="")

        response = requests.post(
            f"{API_URL}/documents/{safe_filename}/reprocess",
            headers=auth_headers(),
            timeout=300,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Document reprocessing failed: {error.response.text}")
        else:
            st.error(f"Document reprocessing failed: {error}")

        return None


def share_document(filename, email, permission):

    try:
        safe_filename = quote(filename, safe="")

        response = requests.post(
            f"{API_URL}/documents/{safe_filename}/share",
            json={
                "email": email,
                "permission": permission,
            },
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Document sharing failed: {error.response.text}")
        else:
            st.error(f"Document sharing failed: {error}")

        return None


def revoke_document_access(filename, recipient_user_id):

    try:

        safe_filename = quote(filename, safe="")

        response = requests.delete(
            f"{API_URL}/documents/{safe_filename}/share/{recipient_user_id}",
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Unable to revoke access: {error.response.text}")
        else:
            st.error(f"Unable to revoke access: {error}")

        return None


def get_document_shared_users(filename):

    try:

        safe_filename = quote(filename, safe="")

        response = requests.get(
            f"{API_URL}/documents/{safe_filename}/shared-users",
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Unable to load shared users: {error.response.text}")
        else:
            st.error(f"Unable to load shared users: {error}")

        return {
            "shared_users": [],
            "total": 0,
        }


def get_shared_documents():

    try:

        response = requests.get(
            f"{API_URL}/documents/shared",
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Unable to load shared documents: {error.response.text}")
        else:
            st.error(f"Unable to load shared documents: {error}")

        return {"shared_documents": [], "total": 0}


def get_document_versions(filename):

    try:

        safe_filename = quote(filename, safe="")

        response = requests.get(
            f"{API_URL}/documents/{safe_filename}/versions",
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Unable to load document versions: {error.response.text}")
        else:
            st.error(f"Unable to load document versions: {error}")

        return None


def restore_document_version(filename, version_number):

    try:

        safe_filename = quote(filename, safe="")

        response = requests.post(
            f"{API_URL}/documents/{safe_filename}/versions/{version_number}/restore",
            headers=auth_headers(),
            timeout=60,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Unable to restore document version: {error.response.text}")
        else:
            st.error(f"Unable to restore document version: {error}")

        return None


def download_selected_documents(filenames):

    try:
        response = requests.post(
            f"{API_URL}/documents/download-zip",
            json=filenames,
            headers=auth_headers(),
            timeout=300,
        )

        response.raise_for_status()

        return response.content

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Document download failed: {error.response.text}")
        else:
            st.error(f"Document download failed: {error}")

        return None


def get_document_preview(filename):

    try:
        safe_filename = quote(filename, safe="")

        response = requests.get(
            f"{API_URL}/documents/{safe_filename}/preview",
            headers=auth_headers(),
            timeout=60,
        )

        response.raise_for_status()

        return response.content

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Could not preview document: {error.response.text}")
        else:
            st.error(f"Could not preview document: {error}")

        return None


def get_document_activity(filename):

    try:

        safe_filename = quote(filename, safe="")

        response = requests.get(
            f"{API_URL}/documents/{safe_filename}/activity",
            headers=auth_headers(),
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(f"Could not retrieve document activity: {error.response.text}")
        else:
            st.error(f"Could not retrieve document activity: {str(error)}")

        return None


def update_document_metadata(filename, category, tags):

    try:
        safe_filename = quote(filename, safe="")

        tag_list = [tag.strip() for tag in tags.split(",") if tag.strip()]

        response = requests.put(
            f"{API_URL}/documents/{safe_filename}/metadata",
            headers=auth_headers(),
            json={
                "category": category,
                "tags": tag_list,
            },
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        if error.response is not None:
            st.error(
                "Could not update document metadata: "
                f"{error.response.status_code} - {error.response.text}"
            )
        else:
            st.error(f"Could not update document metadata: {error}")

        return None


# ==========================================
# CHAT HELPERS
# ==========================================


def create_chat():

    try:
        response = requests.post(
            f"{API_URL}/chats",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json()["session_id"]

    except requests.RequestException as error:

        st.error(f"Could not create chat: {error}")
        return None


def get_chats():

    try:

        response = requests.get(
            f"{API_URL}/chats",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json().get("chats", [])

    except requests.RequestException as error:

        st.error(f"Could not retrieve chats: {error}")
        return []


def get_chat_messages(session_id):

    try:
        response = requests.get(
            f"{API_URL}/chats/{session_id}",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return response.json().get("messages", [])

    except requests.RequestException as error:

        st.error(f"Could not load conversation: {error}")
        return []


def delete_chat(session_id):

    try:
        response = requests.delete(
            f"{API_URL}/chats/{session_id}",
            headers=auth_headers(),
            timeout=20,
        )

        response.raise_for_status()

        return True

    except requests.RequestException as error:

        st.error(f"Could not delete chat: {error}")
        return False


# ==========================================
# AI HELPERS
# ==========================================


def ask_ai(question, session_id):

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={
                "question": question,
                "session_id": session_id,
            },
            headers=auth_headers(),
            timeout=120,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"AI request failed: {error}")
        return None


def ask_ai_stream(question, session_id):

    st.session_state.last_stream_sources = []

    response = requests.post(
        f"{API_URL}/ask/stream",
        json={
            "question": question,
            "session_id": session_id,
            "history": [],
        },
        headers=auth_headers(),
        stream=True,
        timeout=(10, 300),
    )

    response.raise_for_status()

    for line in response.iter_lines(decode_unicode=True):

        if not line:
            continue

        event = json.loads(line)

        if event["type"] == "sources":

            st.session_state.last_stream_sources = event.get(
                "sources",
                event.get("content", []),
            )

        elif event["type"] == "token":

            yield event["content"]

        elif event["type"] == "error":

            raise RuntimeError(event["content"])

        elif event["type"] == "done":

            break


# ==========================================
# AUTHENTICATION SCREEN
# ==========================================


def authentication_screen():

    st.title("🤖 AI Knowledge Assistant")

    st.caption("Sign in to access your personal document-based AI assistant.")

    login_tab, register_tab = st.tabs(["Login", "Register"])

    # LOGIN

    with login_tab:

        st.subheader("Login")

        with st.form("login_form"):

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password",
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True,
            )

            if login_button:

                if not username or not password:

                    st.warning("Enter your username and password.")

                elif login_user(username, password):

                    st.success("Login successful!")

                    st.rerun()

    # REGISTER

    with register_tab:

        st.subheader("Create Account")

        with st.form("register_form"):

            new_username = st.text_input(
                "Username",
                key="register_username",
            )

            new_email = st.text_input(
                "Email",
                key="register_email",
            )

            new_password = st.text_input(
                "Password",
                type="password",
                key="register_password",
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
            )

            register_button = st.form_submit_button(
                "Register",
                use_container_width=True,
            )

            if register_button:

                if not all(
                    [
                        new_username,
                        new_email,
                        new_password,
                        confirm_password,
                    ]
                ):

                    st.warning("Please complete all fields.")

                elif new_password != confirm_password:

                    st.error("Passwords do not match.")

                else:

                    result = register_user(
                        new_username,
                        new_email,
                        new_password,
                    )

                    if result:

                        st.success("Registration successful! Please log in.")


# ==========================================
# DOCUMENT DETAILS
# ==========================================


def display_document_details(document, display_name):

    st.write(f"**Filename:** {display_name}")

    st.write(f"**File Type:** {document.get('file_type', 'Unknown')}")

    file_size = document.get("file_size", 0) or 0

    if file_size >= 1024 * 1024:

        formatted_size = f"{file_size / (1024 * 1024):.2f} MB"

    elif file_size >= 1024:

        formatted_size = f"{file_size / 1024:.2f} KB"

    else:

        formatted_size = f"{file_size} bytes"

    st.write(f"**File Size:** {formatted_size}")

    st.write(f"**Total Chunks:** {document.get('chunk_count', 0)}")

    uploaded_at = document.get("uploaded_at", "")

    if uploaded_at:

        try:
            upload_date = datetime.fromisoformat(uploaded_at.replace("Z", "+00:00"))

            st.write("**Uploaded:** " + upload_date.strftime("%d-%m-%Y %I:%M %p"))

        except ValueError:

            st.write(f"**Uploaded:** {uploaded_at}")


# ==========================================
# RAG EVALUATION DASHBOARD
# ==========================================


def display_rag_evaluation_dashboard():

    st.title("📊 RAG Evaluation Dashboard")

    st.caption(
        "Monitor answer relevance, faithfulness, "
        "and correctness using saved evaluation reports."
    )

    project_root = Path(__file__).resolve().parents[1]

    report_directory = project_root / "evaluation_reports"

    if not report_directory.exists():

        st.warning("No evaluation reports directory found.")

        return

    report_files = sorted(
        report_directory.glob("answer_evaluation_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not report_files:

        st.info("No evaluation reports available. Run answer evaluation first.")

        return

    selected_report = st.selectbox(
        "Select Evaluation Report",
        options=report_files,
        format_func=lambda path: path.name,
        key="selected_evaluation_report",
    )

    try:

        with selected_report.open(
            "r",
            encoding="utf-8",
        ) as file:

            report = json.load(file)

    except (OSError, json.JSONDecodeError) as error:

        st.error(f"Could not load evaluation report: {error}")

        return

    st.divider()

    # ======================================
    # OVERALL METRICS
    # ======================================

    st.subheader("Overall Evaluation Results")

    overall_score = report.get(
        "overall_answer_quality",
        0,
    )

    average_scores = report.get(
        "average_scores",
        {},
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Overall Quality",
        f"{overall_score:.2f}/5",
    )

    col2.metric(
        "Answer Relevance",
        f"{average_scores.get('answer_relevance', 0):.2f}/5",
    )

    col3.metric(
        "Faithfulness",
        f"{average_scores.get('faithfulness', 0):.2f}/5",
    )

    col4.metric(
        "Correctness",
        f"{average_scores.get('answer_correctness', 0):.2f}/5",
    )

    st.divider()

    # ======================================
    # EVALUATION INFORMATION
    # ======================================

    st.subheader("Evaluation Information")

    info_col1, info_col2 = st.columns(2)

    with info_col1:

        st.metric(
            "Total Questions",
            report.get("total_questions", 0),
        )

    with info_col2:

        st.write("**Evaluated At**")

        st.write(report.get("evaluated_at", "Unknown"))

    st.divider()

    # ======================================
    # METRIC COMPARISON
    # ======================================

    st.subheader("Evaluation Metric Comparison")

    if average_scores:

        metric_data = pd.DataFrame(
            {
                "Metric": list(average_scores.keys()),
                "Score": list(average_scores.values()),
            }
        )

        st.bar_chart(
            metric_data,
            x="Metric",
            y="Score",
        )
    st.divider()

    # ======================================
    # QUESTION-LEVEL RESULTS
    # ======================================

    st.subheader("Individual Question Results")

    evaluation_results = report.get(
        "evaluation_results",
        [],
    )

    if not evaluation_results:

        st.info("No individual evaluation results found.")

        return

    for index, result in enumerate(
        evaluation_results,
        start=1,
    ):

        with st.expander(
            f"Question {index} - "
            f"Score: {result.get('overall_question_score', 0):.2f}/5"
        ):

            st.write("**Question:**")

            st.write(result.get("question", ""))

            st.write("**Expected Answer:**")

            st.write(result.get("expected_answer", ""))

            st.write("**Generated Answer:**")

            st.write(result.get("generated_answer", ""))

            st.write("#### Automatic Evaluation Scores")

            scores = result.get(
                "evaluation_scores",
                {},
            )

            for metric_name, metric_result in scores.items():

                score = metric_result.get("score", 0)

                reason = metric_result.get("reason", "")

                st.write(f"**{metric_name.replace('_', ' ').title()}: " f"{score}/5**")

                st.caption(f"Reason: {reason}")

    st.divider()

    # ======================================
    # DOWNLOAD REPORT
    # ======================================

    st.subheader("Download Evaluation Report")

    with selected_report.open(
        "r",
        encoding="utf-8",
    ) as file:

        report_json = file.read()

    st.download_button(
        label="📥 Download JSON Report",
        data=report_json,
        file_name=selected_report.name,
        mime="application/json",
        use_container_width=True,
    )


# ==========================================
# RETRIEVAL EVALUATION DASHBOARD
# ==========================================


def display_retrieval_evaluation_dashboard():

    st.title("🔎 Retrieval Evaluation Dashboard")

    st.caption(
        "Monitor retrieval accuracy, ranking quality, "
        "and execution time using saved evaluation reports."
    )

    # ======================================
    # LOAD EVALUATION REPORTS
    # ======================================

    project_root = Path(__file__).resolve().parents[1]

    report_directory = project_root / "evaluation_reports"

    if not report_directory.exists():

        st.warning("No evaluation reports directory found.")

        return

    report_files = sorted(
        report_directory.glob("retrieval_evaluation_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not report_files:

        st.info(
            "No retrieval evaluation reports found. " "Run retrieval evaluation first."
        )

        return

    selected_report = st.selectbox(
        "Select Retrieval Evaluation Report",
        options=report_files,
        format_func=lambda path: path.name,
        key="selected_retrieval_evaluation_report",
    )

    # ======================================
    # READ SELECTED REPORT
    # ======================================

    try:

        with selected_report.open(
            "r",
            encoding="utf-8",
        ) as file:

            report = json.load(file)

    except (OSError, json.JSONDecodeError) as error:

        st.error(f"Could not load evaluation report: {error}")

        return

    average_metrics = report.get("average_metrics", {})

    # ======================================
    # OVERALL RETRIEVAL METRICS
    # ======================================

    st.divider()

    st.subheader("Overall Retrieval Performance")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Precision@K",
        f"{average_metrics.get('precision_at_k', 0):.2f}",
    )

    col2.metric(
        "Recall@K",
        f"{average_metrics.get('recall_at_k', 0):.2f}",
    )

    col3.metric(
        "Hit Rate@K",
        f"{average_metrics.get('hit_rate_at_k', 0):.2f}",
    )

    col4.metric(
        "MRR",
        f"{average_metrics.get('mrr', 0):.2f}",
    )

    col5.metric(
        "Avg Retrieval Time",
        f"{report.get('average_retrieval_time', 0):.2f}s",
    )

    # ======================================
    # EVALUATION INFORMATION
    # ======================================

    st.divider()

    st.subheader("Evaluation Information")

    info_col1, info_col2, info_col3 = st.columns(3)

    info_col1.metric(
        "Total Questions",
        report.get("total_questions", 0),
    )

    info_col2.metric(
        "Top K",
        report.get("k", 0),
    )

    info_col3.write("**Evaluated At**\n\n" + report.get("evaluated_at", "Unknown"))

    # ======================================
    # METRIC COMPARISON CHART
    # ======================================

    st.divider()

    st.subheader("Retrieval Metric Comparison")

    if average_metrics:

        metric_data = pd.DataFrame(
            {
                "Metric": list(average_metrics.keys()),
                "Score": list(average_metrics.values()),
            }
        )

        st.bar_chart(
            metric_data,
            x="Metric",
            y="Score",
        )

    # ======================================
    # INDIVIDUAL QUESTION RESULTS
    # ======================================

    st.divider()

    st.subheader("Individual Question Results")

    evaluation_results = report.get(
        "evaluation_results",
        [],
    )

    if not evaluation_results:

        st.info("No individual evaluation results found.")

        return

    for index, result in enumerate(
        evaluation_results,
        start=1,
    ):

        metrics = result.get("metrics", {})

        with st.expander(
            f"Question {index}: " f"{result.get('question', 'Unknown question')}"
        ):

            st.write("**Question:**")

            st.write(result.get("question", ""))

            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:

                st.metric(
                    "Precision@K",
                    f"{metrics.get('precision_at_k', 0):.2f}",
                )

                st.metric(
                    "Recall@K",
                    f"{metrics.get('recall_at_k', 0):.2f}",
                )

            with metric_col2:

                st.metric(
                    "Hit Rate@K",
                    f"{metrics.get('hit_rate_at_k', 0):.2f}",
                )

                st.metric(
                    "MRR",
                    f"{metrics.get('mrr', 0):.2f}",
                )

            st.metric(
                "Retrieval Time",
                f"{result.get('retrieval_time', 0):.4f} seconds",
            )

    # ======================================
    # DOWNLOAD EVALUATION REPORTS
    # ======================================

    st.divider()

    st.subheader("Download Retrieval Evaluation Report")

    with selected_report.open(
        "r",
        encoding="utf-8",
    ) as file:

        report_json = file.read()

    st.download_button(
        label="📥 Download JSON Report",
        data=report_json,
        file_name=selected_report.name,
        mime="application/json",
        use_container_width=True,
    )

    csv_path = selected_report.with_suffix(".csv")

    if csv_path.exists():

        with csv_path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            report_csv = file.read()

        st.download_button(
            label="📥 Download CSV Report",
            data=report_csv,
            file_name=csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )


# ==========================================
# PERFORMANCE BENCHMARK DASHBOARD
# ==========================================


def display_performance_benchmark_dashboard():

    st.title("⚡ RAG Performance Benchmark Dashboard")

    st.markdown(
        "Analyze the execution time of Dense Retrieval, BM25, "
        "Hybrid Retrieval, and CrossEncoder Reranking."
    )

    report_directory = Path(__file__).resolve().parents[1] / "evaluation_reports"

    report_files = sorted(
        report_directory.glob("performance_benchmark_*.json"),
        key=lambda file: file.stat().st_mtime,
        reverse=True,
    )

    if not report_files:
        st.warning(
            "No performance benchmark reports found. "
            "Run the performance benchmark first."
        )
        return

    selected_report = st.selectbox(
        "Select Performance Benchmark Report",
        options=report_files,
        format_func=lambda file: file.stem,
    )

    try:
        with selected_report.open("r", encoding="utf-8") as file:
            report = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Unable to load report: {error}")
        return

    average_times = report.get("average_times", {})
    evaluation_results = report.get("evaluation_results", [])

    st.divider()

    st.subheader("📊 Average Performance Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dense Retrieval",
        f"{average_times.get('dense_retrieval', 0):.4f} sec",
    )

    col2.metric(
        "BM25 Retrieval",
        f"{average_times.get('bm25_retrieval', 0):.4f} sec",
    )

    col3.metric(
        "Hybrid Retrieval",
        f"{average_times.get('hybrid_retrieval', 0):.4f} sec",
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "CrossEncoder Reranking",
        f"{average_times.get('crossencoder_reranking', 0):.4f} sec",
    )

    col5.metric(
        "Total Pipeline Time",
        f"{average_times.get('total_pipeline', 0):.4f} sec",
    )

    st.divider()

    st.subheader("📈 Component Performance Comparison")

    performance_chart_data = {
        "Component": [
            "Dense Retrieval",
            "BM25 Retrieval",
            "Hybrid Retrieval",
            "CrossEncoder Reranking",
            "Total Pipeline",
        ],
        "Time (seconds)": [
            average_times.get("dense_retrieval", 0),
            average_times.get("bm25_retrieval", 0),
            average_times.get("hybrid_retrieval", 0),
            average_times.get("crossencoder_reranking", 0),
            average_times.get("total_pipeline", 0),
        ],
    }

    performance_chart_df = pd.DataFrame(performance_chart_data)

    st.bar_chart(performance_chart_df.set_index("Component"))

    st.divider()

    st.subheader("📝 Benchmark Information")

    info_col1, info_col2 = st.columns(2)

    info_col1.metric(
        "Total Questions",
        report.get("total_questions", len(evaluation_results)),
    )

    info_col2.write(f"**Evaluated At:** {report.get('evaluated_at', 'Unknown')}")

    st.divider()

    st.subheader("🔍 Individual Question Performance")

    for index, result in enumerate(evaluation_results, start=1):

        with st.expander(f"Question {index}: {result.get('question', 'Unknown')}"):

            st.write("**Execution Time**")

            col1, col2 = st.columns(2)

            col1.metric(
                "Dense Retrieval",
                f"{result.get('dense_time', 0):.4f} sec",
            )

            col2.metric(
                "BM25 Retrieval",
                f"{result.get('bm25_time', 0):.4f} sec",
            )

            col3, col4 = st.columns(2)

            col3.metric(
                "Hybrid Retrieval",
                f"{result.get('hybrid_time', 0):.4f} sec",
            )

            col4.metric(
                "CrossEncoder Reranking",
                f"{result.get('reranking_time', 0):.4f} sec",
            )

            st.metric(
                "Total Pipeline Time",
                f"{result.get('total_pipeline_time', 0):.4f} sec",
            )

            st.write("**Retrieved Documents**")

            st.write(f"- Dense: {result.get('dense_documents', 0)}")
            st.write(f"- BM25: {result.get('bm25_documents', 0)}")
            st.write(f"- Hybrid: {result.get('hybrid_documents', 0)}")
            st.write(f"- Reranked: {result.get('reranked_documents', 0)}")

    st.divider()

    st.subheader("📥 Download Benchmark Reports")

    csv_path = selected_report.with_suffix(".csv")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(report, indent=4),
            file_name=selected_report.name,
            mime="application/json",
        )

    with col2:
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig") as file:
                csv_data = file.read()

            st.download_button(
                label="Download CSV Report",
                data=csv_data,
                file_name=csv_path.name,
                mime="text/csv",
            )
        else:
            st.warning("CSV report not found.")


# ==========================================
# MAIN APPLICATION
# ==========================================


def main_application():

    st.title("🤖 AI Knowledge Assistant")

    st.caption("Ask questions about your uploaded documents using Hybrid RAG.")
    # ======================================
    # MAIN PAGE NAVIGATION
    # ======================================

    selected_page = st.radio(
        "Navigation",
        options=[
            "💬 Chat Assistant",
            "📊 RAG Evaluation Dashboard",
            "🔎 Retrieval Evaluation Dashboard",
            "⚡ Performance Benchmark Dashboard",
        ],
        horizontal=True,
        key="main_page_navigation",
    )

    st.divider()

    if selected_page == "📊 RAG Evaluation Dashboard":

        display_rag_evaluation_dashboard()

        return

    elif selected_page == "🔎 Retrieval Evaluation Dashboard":

        display_retrieval_evaluation_dashboard()

        return

    elif selected_page == "⚡ Performance Benchmark Dashboard":

        display_performance_benchmark_dashboard()

        return

    # ======================================
    # CALLBACKS
    # ======================================

    def clear_document_filters():

        st.session_state.search_query = ""
        st.session_state.file_type_filter = "All"
        st.session_state.category_filter = "All"
        st.session_state.tags_filter = []
        st.session_state.processing_status_filter = "All"

    def update_all_document_selections():

        is_selected = st.session_state.select_all_documents

        for filename in st.session_state["_visible_document_filenames"]:

            st.session_state[f"select_document_{filename}"] = is_selected

    def bulk_delete_selected_documents():

        selected_filenames = [
            filename
            for filename in st.session_state["_visible_document_filenames"]
            if st.session_state.get(
                f"select_document_{filename}",
                False,
            )
        ]

        deleted_count = 0
        failed_count = 0

        for filename in selected_filenames:

            result = delete_document(filename)

            if result:

                deleted_count += 1

                st.session_state[f"select_document_{filename}"] = False

                if st.session_state.preview_filename == filename:

                    st.session_state.preview_filename = None

            else:

                failed_count += 1

        st.session_state.bulk_delete_result = {
            "deleted": deleted_count,
            "failed": failed_count,
        }

        st.session_state.confirm_bulk_delete = False
        st.session_state.select_all_documents = False

    def bulk_reprocess_selected_documents():

        selected_filenames = [
            filename
            for filename in st.session_state["_visible_document_filenames"]
            if st.session_state.get(
                f"select_document_{filename}",
                False,
            )
        ]

        success_count = 0
        failed_count = 0

        for filename in selected_filenames:

            result = reprocess_document(filename)

            if result:

                success_count += 1

                st.session_state[f"select_document_{filename}"] = False

            else:

                failed_count += 1

        st.session_state.bulk_reprocess_result = {
            "success": success_count,
            "failed": failed_count,
        }

        st.session_state.select_all_documents = False
        st.session_state.confirm_bulk_reprocess = False

    # ======================================
    # SIDEBAR
    # ======================================

    with st.sidebar:

        st.header("👤 Account")

        user = st.session_state.user or {}

        st.write(f"Logged in as: **{user.get('username', 'User')}**")

        if st.button(
            "Logout",
            use_container_width=True,
        ):

            logout_user()

            st.rerun()

        st.divider()

        # ==================================
        # DOCUMENT UPLOAD
        # ==================================

        st.header("📁 Document Management")
        if st.session_state.pop("collection_update_success", False):
            st.success("Document collection updated successfully!")

        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )

        if st.button(
            "Upload Documents",
            use_container_width=True,
        ):

            if not uploaded_files:

                st.warning("Please select at least one document.")

            else:

                for uploaded_file in uploaded_files:

                    try:

                        with st.spinner(f"Uploading {uploaded_file.name}..."):

                            result = upload_document(uploaded_file)

                        st.success(
                            f"{uploaded_file.name} uploaded! "
                            f"Chunks: {result.get('chunks', 'N/A')}"
                        )

                    except requests.RequestException as error:

                        if error.response is not None:

                            st.error(error.response.text)

                        else:

                            st.error(str(error))

                st.rerun()

        st.divider()

        # ==================================
        # GET DOCUMENTS
        # ==================================

        st.subheader("Uploaded Documents")

        if st.button("ðŸ”„ Refresh Documents"):
            st.rerun()

        headers = auth_headers()

        with ThreadPoolExecutor(max_workers=4) as executor:
            documents_future = executor.submit(
                requests.get, f"{API_URL}/documents", headers=headers, timeout=20
            )
            collections_future = executor.submit(
                requests.get, f"{API_URL}/collections", headers=headers, timeout=20
            )
            shared_future = executor.submit(
                requests.get, f"{API_URL}/documents/shared", headers=headers, timeout=30
            )
            chats_future = executor.submit(
                requests.get, f"{API_URL}/chats", headers=headers, timeout=20
            )

            documents_response = documents_future.result()
            collections_response = collections_future.result()
            shared_response = shared_future.result()
            chats_response = chats_future.result()

        for response in (
            documents_response,
            collections_response,
            shared_response,
            chats_response,
        ):
            response.raise_for_status()

        all_documents = documents_response.json().get("documents", [])
        collections = collections_response.json().get("collections", [])
        shared_result = shared_response.json()
        chats = chats_response.json().get("chats", [])

        documents = list(all_documents)
        # ==================================
        # FILTER DOCUMENTS BY COLLECTION
        # ==================================

        collection_filter_options = {"All Collections": None}

        for collection in collections:

            collection_filter_options[collection["name"]] = collection["collection_id"]

        selected_collection_name = st.selectbox(
            "📁 Filter by Collection",
            options=list(collection_filter_options.keys()),
            key="document_collection_filter",
        )

        selected_collection_id = collection_filter_options[selected_collection_name]

        if selected_collection_id is not None:

            documents = [
                document
                for document in documents
                if document.get("collection_id") == selected_collection_id
            ]

        st.caption(f"Showing {len(documents)} document(s)")

        # ==================================
        # DOCUMENT COLLECTIONS
        # ==================================

        st.subheader("📚 Document Collections")

        # CREATE COLLECTION

        with st.expander("➕ Create New Collection"):

            new_collection_name = st.text_input(
                "Collection Name",
                key="new_collection_name",
            )

            if st.button(
                "Create Collection",
                key="create_collection_button",
            ):

                if not new_collection_name.strip():

                    st.warning("Please enter a collection name.")

                else:

                    result = create_collection_api(new_collection_name.strip())

                    if result:

                        st.success("Collection created successfully.")

                        st.rerun()

        # DISPLAY COLLECTIONS

        if collections:

            st.write("#### Your Collections")

            for collection in collections:

                collection_id = collection["collection_id"]
                collection_name = collection["name"]

                with st.expander(f"📁 {collection_name}"):

                    st.write(f"Created: {collection.get('created_at', 'N/A')}")

                    # RENAME COLLECTION

                    renamed_name = st.text_input(
                        "Rename Collection",
                        value=collection_name,
                        key=f"rename_collection_{collection_id}",
                    )

                    if st.button(
                        "Rename",
                        key=f"rename_button_{collection_id}",
                    ):

                        if not renamed_name.strip():

                            st.warning("Collection name cannot be empty.")

                        else:

                            result = rename_collection_api(
                                collection_id,
                                renamed_name.strip(),
                            )

                            if result:

                                st.success("Collection renamed successfully.")

                                st.rerun()

                    st.divider()

                    # DELETE COLLECTION

                    confirm_delete = st.checkbox(
                        "I confirm that I want to delete this collection.",
                        key=f"confirm_delete_collection_{collection_id}",
                    )

                    if st.button(
                        "🗑️ Delete Collection",
                        key=f"delete_collection_{collection_id}",
                        disabled=not confirm_delete,
                    ):

                        result = delete_collection_api(collection_id)

                        if result:

                            st.success("Collection deleted successfully.")

                            st.rerun()

        else:

            st.info("No collections created yet. Create your first collection above.")

        st.divider()

        # ==================================
        # DOCUMENT STATISTICS
        # ==================================

        total_document_count = len(all_documents)

        total_chunk_count = sum(
            document.get("chunk_count", 0) or 0 for document in all_documents
        )

        processed_count = sum(
            1
            for document in all_documents
            if document.get("processing_status", "not_processed") == "processed"
        )

        not_processed_count = sum(
            1
            for document in all_documents
            if document.get("processing_status", "not_processed") == "not_processed"
        )

        failed_count = sum(
            1
            for document in all_documents
            if document.get("processing_status", "not_processed") == "failed"
        )

        # First row

        stat_col1, stat_col2 = st.columns(2)

        with stat_col1:

            st.metric(
                "Total Documents",
                total_document_count,
            )

        with stat_col2:

            st.metric(
                "Total Chunks",
                total_chunk_count,
            )

        # Second row

        stat_col3, stat_col4, stat_col5 = st.columns(3)

        with stat_col3:

            st.metric(
                "Processed",
                processed_count,
            )

        with stat_col4:

            st.metric(
                "Not Processed",
                not_processed_count,
            )

        with stat_col5:

            st.metric(
                "Failed",
                failed_count,
            )

        # ==================================
        # FILTER OPTIONS
        # ==================================

        all_file_types = sorted(
            {document.get("file_type", "Unknown").upper() for document in all_documents}
        )

        all_categories = sorted(
            {document.get("category", "Uncategorized") for document in all_documents}
        )

        all_tags = sorted(
            {tag for document in all_documents for tag in document.get("tags", [])}
        )

        # ==================================
        # SEARCH
        # ==================================

        search_query = st.text_input(
            "🔍 Search documents",
            placeholder="Enter document name...",
            key="search_query",
        )

        # ==================================
        # FILE TYPE FILTER
        # ==================================

        file_type_options = ["All"] + all_file_types

        if st.session_state.file_type_filter not in file_type_options:
            st.session_state.file_type_filter = "All"

        selected_file_type = st.selectbox(
            "Filter by file type",
            file_type_options,
            key="file_type_filter",
        )

        # ==================================
        # CATEGORY FILTER
        # ==================================

        category_options = ["All"] + all_categories

        if st.session_state.category_filter not in category_options:
            st.session_state.category_filter = "All"

        selected_category = st.selectbox(
            "Filter by category",
            category_options,
            key="category_filter",
        )

        # ==================================
        # TAG FILTER
        # ==================================

        valid_selected_tags = [
            tag for tag in st.session_state.tags_filter if tag in all_tags
        ]

        st.session_state.tags_filter = valid_selected_tags

        selected_tags = st.multiselect(
            "Filter by tags",
            options=all_tags,
            placeholder="Select one or more tags...",
            key="tags_filter",
        )

        # ==================================
        # PROCESSING STATUS FILTER
        # ==================================

        processing_status_options = [
            "All",
            "Processed",
            "Not Processed",
            "Failed",
        ]

        selected_processing_status = st.selectbox(
            "Filter by processing status",
            processing_status_options,
            key="processing_status_filter",
        )

        active_filters = []

        if search_query.strip():
            active_filters.append(f"Search: {search_query}")

        if selected_file_type != "All":
            active_filters.append(f"File Type: {selected_file_type}")

        if selected_category != "All":
            active_filters.append(f"Category: {selected_category}")

        if selected_tags:
            active_filters.append(f"Tags: {', '.join(selected_tags)}")

        if selected_processing_status != "All":
            active_filters.append(f"Processing Status: {selected_processing_status}")

            st.info("🔎 Active Filters: " + " | ".join(active_filters))
        else:
            st.caption("No filters applied.")
        # ==================================
        # CLEAR FILTERS
        # ==================================

        st.button(
            "🔄 Clear All Filters",
            use_container_width=True,
            on_click=clear_document_filters,
        )

        # ==================================
        # APPLY FILTERS
        # ==================================

        if search_query:

            documents = [
                document
                for document in documents
                if search_query.lower() in document.get("filename", "").lower()
            ]

        if selected_file_type != "All":

            documents = [
                document
                for document in documents
                if document.get("file_type", "Unknown").upper() == selected_file_type
            ]

        if selected_category != "All":

            documents = [
                document
                for document in documents
                if document.get("category", "Uncategorized") == selected_category
            ]

        if selected_tags:

            documents = [
                document
                for document in documents
                if any(tag in document.get("tags", []) for tag in selected_tags)
            ]

        if selected_processing_status != "All":

            status_mapping = {
                "Processed": "processed",
                "Not Processed": "not_processed",
                "Failed": "failed",
            }

            required_status = status_mapping[selected_processing_status]

            documents = [
                document
                for document in documents
                if document.get(
                    "processing_status",
                    "not_processed",
                )
                == required_status
            ]

        # ==================================
        # SORT DOCUMENTS
        # ==================================

        sort_option = st.selectbox(
            "Sort documents by",
            [
                "Newest First",
                "Oldest First",
                "Filename (A-Z)",
                "Filename (Z-A)",
                "Largest First",
                "Smallest First",
            ],
        )

        if sort_option == "Newest First":

            documents.sort(
                key=lambda doc: doc.get("uploaded_at", ""),
                reverse=True,
            )

        elif sort_option == "Oldest First":

            documents.sort(
                key=lambda doc: doc.get("uploaded_at", ""),
            )

        elif sort_option == "Filename (A-Z)":

            documents.sort(
                key=lambda doc: doc.get("filename", "").lower(),
            )

        elif sort_option == "Filename (Z-A)":

            documents.sort(
                key=lambda doc: doc.get("filename", "").lower(),
                reverse=True,
            )

        elif sort_option == "Largest First":

            documents.sort(
                key=lambda doc: doc.get("file_size", 0) or 0,
                reverse=True,
            )

        elif sort_option == "Smallest First":

            documents.sort(
                key=lambda doc: doc.get("file_size", 0) or 0,
            )

        # ==================================
        # DOCUMENT SELECTION
        # ==================================

        if not documents:

            st.info("No documents match your search or filter.")

            st.session_state["_visible_document_filenames"] = []

            st.session_state.select_all_documents = False

        else:

            visible_document_filenames = [
                document["filename"] for document in documents
            ]

            st.session_state["_visible_document_filenames"] = visible_document_filenames

            st.caption(f"Showing {len(documents)} document(s)")

            # ----------------------------------
            # SYNCHRONIZE SELECT ALL
            # ----------------------------------

            all_selected = all(
                st.session_state.get(
                    f"select_document_{filename}",
                    False,
                )
                for filename in visible_document_filenames
            )

            if st.session_state.select_all_documents != all_selected:

                st.session_state.select_all_documents = all_selected

            # ----------------------------------
            # SELECT ALL
            # ----------------------------------

            st.checkbox(
                "Select All Documents",
                key="select_all_documents",
                on_change=update_all_document_selections,
            )

            # ----------------------------------
            # SELECTED COUNTER
            # ----------------------------------

            selected_document_count = sum(
                1
                for filename in visible_document_filenames
                if st.session_state.get(
                    f"select_document_{filename}",
                    False,
                )
            )

            st.caption(
                f"Selected Documents: " f"{selected_document_count} / {len(documents)}"
            )

            def clear_document_selections():
                for filename in visible_document_filenames:
                    st.session_state[f"select_document_{filename}"] = False

                st.session_state["select_all_documents"] = False

            st.button("Clear Selection", on_click=clear_document_selections)

            # ----------------------------------
            # BULK DELETE CONFIRMATION
            # ----------------------------------

            st.checkbox(
                "I confirm that I want to delete the selected documents",
                key="confirm_bulk_delete",
            )

            # ----------------------------------
            # BULK DELETE BUTTON
            # ----------------------------------

            st.button(
                "🗑️ Delete Selected Documents",
                disabled=(
                    selected_document_count == 0
                    or not st.session_state.confirm_bulk_delete
                ),
                use_container_width=True,
                on_click=bulk_delete_selected_documents,
            )
            # ----------------------------------
            # BULK REPROCESS CONFIRMATION
            # ----------------------------------

            st.checkbox(
                "I confirm that I want to reprocess the selected documents",
                key="confirm_bulk_reprocess",
            )

            # ----------------------------------
            # BULK REPROCESS BUTTON
            # ----------------------------------

            st.button(
                "🔄 Reprocess Selected Documents",
                disabled=(
                    selected_document_count == 0
                    or not st.session_state.confirm_bulk_reprocess
                ),
                use_container_width=True,
                on_click=bulk_reprocess_selected_documents,
            )

            # ----------------------------------
            # BULK REPROCESS RESULT
            # ----------------------------------

            reprocess_result = st.session_state.get("bulk_reprocess_result")

            if reprocess_result is not None:

                success_count = reprocess_result["success"]
                failed_count = reprocess_result["failed"]

                if success_count > 0:
                    st.success(f"Successfully reprocessed {success_count} document(s).")

                if failed_count > 0:
                    st.warning(f"Failed to reprocess {failed_count} document(s).")

                if success_count == 0 and failed_count == 0:
                    st.info("No documents were selected.")

                st.session_state.bulk_reprocess_result = None

            # ----------------------------------
            # BULK DOWNLOAD SELECTED DOCUMENTS
            # ----------------------------------

            if st.button(
                "📦 Prepare ZIP Download",
                disabled=(selected_document_count == 0),
                use_container_width=True,
            ):

                selected_filenames = [
                    filename
                    for filename in visible_document_filenames
                    if st.session_state.get(
                        f"select_document_{filename}",
                        False,
                    )
                ]

                zip_data = download_selected_documents(selected_filenames)

                if zip_data:
                    st.session_state["bulk_download_zip_data"] = zip_data

            # ----------------------------------
            # ZIP DOWNLOAD BUTTON
            # ----------------------------------

            zip_data = st.session_state.get("bulk_download_zip_data")

            if zip_data:
                st.download_button(
                    label="⬇️ Download Selected Documents",
                    data=zip_data,
                    file_name="selected_documents.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

            # ----------------------------------
            # BULK DELETE RESULT
            # ----------------------------------

            bulk_result = st.session_state.bulk_delete_result

            if bulk_result is not None:

                deleted_count = bulk_result["deleted"]
                failed_count = bulk_result["failed"]

                if deleted_count > 0:

                    st.success(f"Successfully deleted {deleted_count} document(s).")

                if failed_count > 0:

                    st.warning(
                        f"Could not delete {failed_count} document(s). "
                        "Check the error messages above."
                    )

                if deleted_count == 0 and failed_count == 0:

                    st.info("No documents were selected.")

                st.session_state.bulk_delete_result = None

            st.divider()

            # ==================================
            # DISPLAY ACTIVE FILTERS
            # ==================================

            active_filters = []

            if search_query.strip():
                active_filters.append(f"Search: {search_query}")

            if selected_file_type != "All":
                active_filters.append(f"File Type: {selected_file_type}")

            if selected_category != "All":
                active_filters.append(f"Category: {selected_category}")

            if selected_tags:
                active_filters.append(f"Tags: {', '.join(selected_tags)}")

            if selected_processing_status != "All":
                active_filters.append(
                    f"Processing Status: {selected_processing_status}"
                )

            if active_filters:
                st.info("🔎 Active Filters: " + " | ".join(active_filters))
            else:
                st.caption("No filters applied.")

            # ==================================
            # FILTERED DOCUMENT COUNT
            # ==================================

            filtered_document_count = len(documents)
            total_document_count = len(all_documents)

            st.write(
                f"📄 **Documents Found: "
                f"{filtered_document_count} / {total_document_count}**"
            )

            if filtered_document_count == 0:
                st.info("No documents match the selected filters.")

            # ==================================
            # EXPORT SELECTED DOCUMENTS TO CSV
            # ==================================

            selected_export_documents = [
                document
                for document in documents
                if st.session_state.get(
                    f"select_document_{document['filename']}",
                    False,
                )
            ]

            # If nothing is selected, export all filtered documents

            if selected_export_documents:

                documents_to_export = selected_export_documents

            else:

                documents_to_export = documents

            # Display export count

            st.write(f"📄 Documents to Export: {len(documents_to_export)}")

            # Download button

            if documents_to_export:

                csv_data = export_documents_to_csv(documents_to_export)

                st.download_button(
                    label="📥 Export Documents to CSV",
                    data=csv_data,
                    file_name="documents_export.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            # ==================================
            # INDIVIDUAL DOCUMENT DISPLAY
            # ==================================

            for document in documents:

                filename = document["filename"]

                display_name = filename[33:] if len(filename) > 33 else filename

                with st.expander(f"📄 {display_name}"):

                    # ----------------------------------
                    # DOCUMENT PROCESSING STATUS
                    # ----------------------------------

                    processing_status = document.get(
                        "processing_status",
                        "not_processed",
                    )

                    st.write("#### Processing Status")

                    if processing_status == "processed":

                        st.success("✅ Processed - Ready for AI search")

                    elif processing_status == "failed":

                        st.error("❌ Failed - Processing unsuccessful")

                    else:

                        st.warning("⚠️ Not Processed - Reprocessing required")

                    # DOCUMENT DETAILS

                    display_document_details(
                        document,
                        display_name,
                    )

                    st.divider()

                    # ----------------------------------
                    # REPROCESS DOCUMENT
                    # ----------------------------------

                    if st.button(
                        "🔄 Reprocess Document",
                        key=f"reprocess_document_{filename}",
                        use_container_width=True,
                    ):

                        with st.spinner(f"Reprocessing {display_name}..."):

                            reprocess_result = reprocess_document(filename)

                        if reprocess_result:

                            st.success(
                                f"Document reprocessed successfully! "
                                f"Chunks: {reprocess_result.get('chunks', 0)}"
                            )

                            st.rerun()

                    st.divider()

                    # ----------------------------------
                    # CATEGORY AND TAGS
                    # ----------------------------------

                    st.write("#### Document Category and Tags")

                    current_category = document.get(
                        "category",
                        "Uncategorized",
                    )

                    current_tags = document.get(
                        "tags",
                        [],
                    )

                    category_edit_options = [
                        "Uncategorized",
                        "Programming",
                        "Education",
                        "Projects",
                        "Research",
                        "Personal",
                    ]

                    if current_category not in category_edit_options:
                        category_edit_options.append(current_category)

                    selected_doc_category = st.selectbox(
                        "Category",
                        category_edit_options,
                        index=category_edit_options.index(current_category),
                        key=f"category_{filename}",
                    )

                    tags_text = st.text_input(
                        "Tags (comma-separated)",
                        value=", ".join(current_tags),
                        placeholder="Python, Django, Notes",
                        key=f"tags_{filename}",
                    )

                    if st.button(
                        "Save Category and Tags",
                        key=f"save_metadata_{filename}",
                        use_container_width=True,
                    ):

                        metadata_result = update_document_metadata(
                            filename,
                            selected_doc_category,
                            tags_text,
                        )

                        if metadata_result:

                            st.success("Category and tags updated successfully!")

                            st.rerun()

                    st.divider()

                    # ----------------------------------
                    # DOCUMENT COLLECTION
                    # ----------------------------------

                    st.write("#### 📚 Document Collection")

                    current_collection_id = document.get("collection_id")

                    collection_options = {"No Collection": None}

                    for collection in collections:

                        collection_options[collection["name"]] = collection[
                            "collection_id"
                        ]

                    collection_names = list(collection_options.keys())

                    selected_collection_name = next(
                        (
                            name
                            for name, collection_id in collection_options.items()
                            if collection_id == current_collection_id
                        ),
                        "No Collection",
                    )

                    selected_collection = st.selectbox(
                        "Assign to Collection",
                        options=collection_names,
                        index=collection_names.index(selected_collection_name),
                        key=f"document_collection_{filename}",
                    )

                    if st.button(
                        "Save Collection",
                        key=f"save_collection_{filename}",
                        use_container_width=True,
                    ):

                        new_collection_id = collection_options[selected_collection]

                        collection_result = assign_document_to_collection_api(
                            filename,
                            new_collection_id,
                        )

                        if collection_result:

                            st.session_state["collection_update_success"] = True

                            st.rerun()

                    # ----------------------------------
                    # DOCUMENT VERSION HISTORY
                    # ----------------------------------

                    st.divider()

                    st.write("#### 📚 Version History")

                    if st.button(
                        "View Version History",
                        key=f"view_versions_{filename}",
                        use_container_width=True,
                    ):

                        version_result = get_document_versions(filename)

                        if version_result:

                            st.session_state[f"version_history_{filename}"] = (
                                version_result
                            )

                    version_result = st.session_state.get(f"version_history_{filename}")

                    if version_result:

                        st.write(
                            f"**Current Version:** "
                            f"{version_result.get('current_version', 1)}"
                        )

                        st.write(
                            f"**Total Versions:** "
                            f"{version_result.get('total_versions', 1)}"
                        )

                        for version in version_result.get("versions", []):

                            version_number = version.get("version", 1)

                            st.write(f"**Version {version_number}**")

                            st.write(
                                "Chunks:",
                                version.get("chunk_count", 0),
                            )

                            st.write(
                                "Saved At:",
                                version.get("saved_at", "Unknown"),
                            )

                            if version.get("current"):

                                st.success("Current Version")

                            else:

                                if st.button(
                                    f"Restore Version {version_number}",
                                    key=f"restore_version_{filename}_{version_number}",
                                    use_container_width=True,
                                ):

                                    st.session_state[
                                        f"confirm_restore_{filename}_{version_number}"
                                    ] = True

                                if st.session_state.get(
                                    f"confirm_restore_{filename}_{version_number}",
                                    False,
                                ):

                                    st.warning(
                                        f"Are you sure you want to restore Version {version_number}? "
                                        "This will create a new version."
                                    )

                                    if st.button(
                                        "Confirm Restore",
                                        key=f"confirm_restore_button_{filename}_{version_number}",
                                    ):

                                        restore_result = restore_document_version(
                                            filename,
                                            version_number,
                                        )

                                        if restore_result:

                                            st.success(
                                                restore_result.get(
                                                    "message",
                                                    "Document version restored successfully.",
                                                )
                                            )

                                            st.session_state.pop(
                                                f"version_history_{filename}",
                                                None,
                                            )

                                            st.session_state.pop(
                                                f"confirm_restore_{filename}_{version_number}",
                                                None,
                                            )

                                            st.rerun()

                                    if st.button(
                                        "Cancel",
                                        key=f"cancel_restore_{filename}_{version_number}",
                                    ):

                                        st.session_state.pop(
                                            f"confirm_restore_{filename}_{version_number}",
                                            None,
                                        )

                                        st.rerun()

                            st.divider()

                    st.divider()

                    st.write("#### 🕒 Document Activity History")

                    if st.button(
                        "View Activity History",
                        key=f"view_activity_{filename}",
                        use_container_width=True,
                    ):

                        activity_result = get_document_activity(filename)

                        if activity_result:

                            st.session_state[f"activity_history_{filename}"] = (
                                activity_result
                            )

                    activity_result = st.session_state.get(
                        f"activity_history_{filename}"
                    )

                    if activity_result:

                        activities = activity_result.get("activities", [])

                        st.write(
                            f"**Total Activities:** "
                            f"{activity_result.get('total_activities', 0)}"
                        )

                        if activities:
                            if activities:

                                # Activity Summary Dashboard
                                st.write("#### 📊 Activity Summary")

                                total_activities = len(activities)

                                upload_count = sum(
                                    1
                                    for activity in activities
                                    if activity.get("action") == "uploaded"
                                )

                                delete_count = sum(
                                    1
                                    for activity in activities
                                    if activity.get("action") == "deleted"
                                )

                                share_count = sum(
                                    1
                                    for activity in activities
                                    if activity.get("action") == "shared"
                                )

                                reprocess_count = sum(
                                    1
                                    for activity in activities
                                    if activity.get("action") == "reprocessed"
                                )

                                col1, col2, col3, col4, col5 = st.columns(5)

                                col1.metric(
                                    "Total Activities",
                                    total_activities,
                                )

                                col2.metric(
                                    "Uploads",
                                    upload_count,
                                )

                                col3.metric(
                                    "Deletes",
                                    delete_count,
                                )

                                col4.metric(
                                    "Shares",
                                    share_count,
                                )

                                col5.metric(
                                    "Reprocessed",
                                    reprocess_count,
                                )

                                st.divider()
                                # Activity Type Distribution
                                st.write("#### 📊 Activity Type Distribution")

                                activity_type_counts = {}

                                for activity in activities:

                                    action = (
                                        activity.get("action", "unknown")
                                        .replace("_", " ")
                                        .title()
                                    )

                                    activity_type_counts[action] = (
                                        activity_type_counts.get(action, 0) + 1
                                    )

                                if activity_type_counts:

                                    activity_chart_data = pd.DataFrame(
                                        list(activity_type_counts.items()),
                                        columns=["Activity Type", "Count"],
                                    )

                                    st.bar_chart(
                                        activity_chart_data,
                                        x="Activity Type",
                                        y="Count",
                                        horizontal=True,
                                    )

                                else:
                                    st.info("No activity distribution data available.")

                                st.divider()

                                # Get available activity actions
                                available_actions = sorted(
                                    {
                                        activity.get("action", "unknown")
                                        for activity in activities
                                    }
                                )

                                # Get available activity actions
                                available_actions = sorted(
                                    {
                                        activity.get("action", "unknown")
                                        for activity in activities
                                    }
                                )

                                # Activity action filter
                                action_options = ["All"] + available_actions

                                selected_action = st.selectbox(
                                    "Filter by activity",
                                    options=action_options,
                                    key=f"activity_action_filter_{filename}",
                                )

                                # Apply selected action filter
                                filtered_activities = activities

                                if selected_action != "All":

                                    filtered_activities = [
                                        activity
                                        for activity in activities
                                        if activity.get("action") == selected_action
                                    ]

                                st.write(
                                    f"**Showing {len(filtered_activities)} "
                                    f"of {len(activities)} activities**"
                                )

                                # Activity search
                                activity_search = (
                                    st.text_input(
                                        "Search activity details",
                                        placeholder="Search action, user ID, email, username...",
                                        key=f"activity_search_{filename}",
                                    )
                                    .strip()
                                    .lower()
                                )
                                # Activity date filter
                                activity_date = st.date_input(
                                    "Filter activities by date",
                                    value=None,
                                    key=f"activity_date_{filename}",
                                )

                                # Apply date filter
                                if activity_date:
                                    filtered_activities = [
                                        activity
                                        for activity in filtered_activities
                                        if activity.get("created_at", "").startswith(
                                            activity_date.isoformat()
                                        )
                                    ]

                                # Apply search filter
                                if activity_search:

                                    filtered_activities = [
                                        activity
                                        for activity in filtered_activities
                                        if activity_search in str(activity).lower()
                                    ]
                                    # Export activity history to CSV
                                if filtered_activities:

                                    csv_buffer = io.StringIO()

                                    csv_writer = csv.DictWriter(
                                        csv_buffer,
                                        fieldnames=[
                                            "id",
                                            "action",
                                            "user_id",
                                            "created_at",
                                            "details",
                                        ],
                                    )

                                    csv_writer.writeheader()

                                    for activity in filtered_activities:

                                        csv_writer.writerow(
                                            {
                                                "id": activity.get("id", ""),
                                                "action": activity.get("action", ""),
                                                "user_id": activity.get("user_id", ""),
                                                "created_at": activity.get(
                                                    "created_at", ""
                                                ),
                                                "details": str(
                                                    activity.get("details", {})
                                                ),
                                            }
                                        )

                                    st.download_button(
                                        label="📥 Download Activity History CSV",
                                        data=csv_buffer.getvalue(),
                                        file_name=f"activity_history_{filename}.csv",
                                        mime="text/csv",
                                        key=f"download_activity_{filename}",
                                        use_container_width=True,
                                    )

                                # Display filtered activities
                                for activity in filtered_activities:

                                    with st.expander(
                                        f"Activity #{activity['id']} - "
                                        f"{activity['action'].replace('_', ' ').title()}"
                                    ):

                                        st.write(
                                            "**Action:**",
                                            activity.get("action", "Unknown"),
                                        )

                                        st.write(
                                            "**User ID:**",
                                            activity.get("user_id", "Unknown"),
                                        )

                                        st.write(
                                            "**Date and Time:**",
                                            activity.get("created_at", "Unknown"),
                                        )

                                        st.write("**Details:**")

                                        st.json(activity.get("details", {}))

                        else:

                            st.info("No activity history found.")

                    else:

                        st.info(
                            "Click 'View Activity History' to see document activities."
                        )

                    # ----------------------------------
                    # DOCUMENT PREVIEW
                    # ----------------------------------

                    if st.button(
                        "👁️ Preview Document",
                        key=f"preview_document_{filename}",
                        use_container_width=True,
                    ):

                        st.session_state.preview_filename = filename

                        st.rerun()

                    st.divider()

                    # ----------------------------------
                    # SHARE DOCUMENT
                    # ----------------------------------

                    st.write("#### 🔗 Share Document")

                    share_email = st.text_input(
                        "Recipient Email",
                        placeholder="Enter registered user's email",
                        key=f"share_email_{filename}",
                    )

                    share_permission = st.selectbox(
                        "Access Permission",
                        ["view", "download"],
                        key=f"share_permission_{filename}",
                    )

                    if st.button(
                        "Share Document",
                        key=f"share_document_{filename}",
                        use_container_width=True,
                    ):

                        if not share_email.strip():

                            st.warning("Please enter the recipient email.")

                        else:

                            with st.spinner("Sharing document..."):

                                share_result = share_document(
                                    filename,
                                    share_email.strip(),
                                    share_permission,
                                )

                            if share_result:

                                st.success("Document shared successfully!")

                                st.rerun()

                    st.divider()
                    # ----------------------------------
                    # MANAGE SHARED ACCESS
                    # ----------------------------------

                    st.write("#### 👥 Manage Shared Access")

                    if st.button(
                        "View Shared Users",
                        key=f"view_shared_users_{filename}",
                        use_container_width=True,
                    ):

                        st.session_state[f"show_shared_users_{filename}"] = True

                    if st.session_state.get(
                        f"show_shared_users_{filename}",
                        False,
                    ):

                        shared_users_result = get_document_shared_users(filename)

                        shared_users = shared_users_result.get(
                            "shared_users",
                            [],
                        )

                        if not shared_users:

                            st.info("This document is not shared with anyone.")

                        else:

                            for shared_user in shared_users:

                                st.write(f"**Username:** {shared_user.get('username')}")

                                st.write(f"**Email:** {shared_user.get('email')}")

                                st.write(
                                    f"**Permission:** {shared_user.get('permission', 'view').upper()}"
                                )

                                st.write(
                                    f"**Shared At:** {shared_user.get('shared_at', 'Unknown')}"
                                )

                                if st.button(
                                    "🗑️ Revoke Access",
                                    key=f"revoke_access_{filename}_{shared_user['user_id']}",
                                    use_container_width=True,
                                ):

                                    revoke_result = revoke_document_access(
                                        filename,
                                        shared_user["user_id"],
                                    )

                                    if revoke_result:

                                        st.success("Access revoked successfully!")

                                        st.rerun()

                                st.divider()

                    # ----------------------------------
                    # INDIVIDUAL DELETE
                    # ----------------------------------

                    confirm_delete = st.checkbox(
                        "I confirm that I want to delete this document",
                        key=f"confirm_delete_{filename}",
                    )

                    if st.button(
                        "🗑️ Delete Document",
                        key=f"delete_document_{filename}",
                        disabled=not confirm_delete,
                        use_container_width=True,
                    ):

                        with st.spinner("Deleting document..."):

                            delete_result = delete_document(filename)

                        if delete_result:

                            if st.session_state.preview_filename == filename:
                                st.session_state.preview_filename = None

                            st.success("Document deleted successfully.")

                            st.rerun()

                st.divider()

        # ----------------------------------
        # SHARED WITH ME
        # ----------------------------------

        st.divider()

        st.subheader("📂 Documents Shared With Me")

        shared_documents = shared_result.get("shared_documents", [])

        st.write(f"Total shared documents: {shared_result.get('total', 0)}")

        if not shared_documents:

            st.info("No documents have been shared with you yet.")

        else:

            for shared_doc in shared_documents:

                shared_filename = shared_doc.get("filename", "")

                shared_display_name = (
                    shared_filename[33:]
                    if len(shared_filename) > 33
                    else shared_filename
                )

                with st.expander(f"📄 {shared_display_name}"):
                    st.write(
                        "**Shared By:**",
                        shared_doc.get("owner_username", "Unknown"),
                    )

                    st.write(
                        "**Permission:**",
                        shared_doc.get("permission", "view").upper(),
                    )

                    st.write(
                        "**Category:**",
                        shared_doc.get("category", "Uncategorized"),
                    )

                    st.write(
                        "**File Type:**",
                        shared_doc.get("file_type", "Unknown"),
                    )

                    st.write(
                        "**Chunks:**",
                        shared_doc.get("chunk_count", 0),
                    )

                    st.write(
                        "**Processing Status:**",
                        shared_doc.get("processing_status", "Unknown"),
                    )

                    st.write(
                        "**Tags:**",
                        ", ".join(shared_doc.get("tags", [])),
                    )

                    st.write(
                        "**Uploaded At:**",
                        shared_doc.get("uploaded_at", "Unknown"),
                    )
                    if st.button(
                        "👁️ Preview Document",
                        key=f"preview_shared_document_{shared_filename}",
                        use_container_width=True,
                    ):

                        st.session_state.preview_filename = shared_filename

                        st.session_state.preview_permission = shared_doc.get(
                            "permission", "view"
                        )

                        st.rerun()
        # ==================================
        # CHAT HISTORY
        # ==================================

        st.subheader("💬 Chat History")

        if st.button(
            "➕ New Chat",
            use_container_width=True,
        ):

            new_session_id = create_chat()

            if new_session_id:

                st.session_state.session_id = new_session_id
                st.session_state.messages = []

                st.rerun()

        for chat in chats:

            col1, col2 = st.columns([4, 1])

            with col1:

                if st.button(
                    chat["title"],
                    key=f"chat_{chat['session_id']}",
                    use_container_width=True,
                ):

                    st.session_state.session_id = chat["session_id"]

                    saved_messages = get_chat_messages(chat["session_id"])

                    st.session_state.messages = [
                        {
                            "role": message["role"],
                            "content": message["content"],
                        }
                        for message in saved_messages
                    ]

                    st.rerun()

            with col2:

                if st.button(
                    "🗑️",
                    key=f"delete_chat_{chat['session_id']}",
                ):

                    if delete_chat(chat["session_id"]):

                        if st.session_state.session_id == chat["session_id"]:

                            st.session_state.session_id = None
                            st.session_state.messages = []

                        st.rerun()

    # ======================================
    # DOCUMENT PREVIEW - MAIN PAGE
    # ======================================

    preview_filename = st.session_state.preview_filename

    if preview_filename:

        display_preview_name = (
            preview_filename[33:] if len(preview_filename) > 33 else preview_filename
        )

        st.subheader(f"📄 Document Preview: {display_preview_name}")

        if st.button("❌ Close Preview"):

            st.session_state.preview_filename = None
            st.session_state.preview_permission = None

            st.rerun()

        pdf_bytes = get_document_preview(preview_filename)

        if pdf_bytes:

            st.markdown("### 📄 PDF Viewer")

            st.pdf(
                pdf_bytes,
                height=750,
            )

            preview_permission = st.session_state.get("preview_permission")

            if preview_permission != "view":

                st.download_button(
                    "⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=display_preview_name,
                    mime="application/pdf",
                    key=f"download_preview_{preview_filename}",
                )
        # ======================================
        # INITIALIZE CHAT
        # ======================================

        if st.session_state.session_id is None:

            st.warning("Create a new chat to start.")

            return

    # ======================================
    # DISPLAY PREVIOUS MESSAGES
    # ======================================

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                for source in message.get("sources", []):

                    with st.expander(
                        f"Source: {source.get('file', 'Unknown')} | "
                        f"Page: {source.get('page', 'N/A')}"
                    ):

                        st.write(f"**File:** {source.get('file', 'Unknown')}")

                        st.write(f"**Page:** {source.get('page', 'N/A')}")

                        st.write(
                            "**Rerank Score:** " f"{source.get('rerank_score', 'N/A')}"
                        )

    # ======================================
    # CHAT INPUT AND STREAMING
    # ======================================

    prompt = st.chat_input("Ask a question about your documents...")

    if prompt and prompt.strip():

        prompt = prompt.strip()

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with st.chat_message("user"):

            st.write(prompt)

        with st.chat_message("assistant"):

            try:

                answer = st.write_stream(
                    ask_ai_stream(
                        prompt,
                        st.session_state.session_id,
                    )
                )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": st.session_state.last_stream_sources,
                    }
                )

            except Exception as error:

                st.error(f"Streaming error: {error}")

        st.rerun()


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if st.session_state.access_token:

    main_application()

else:

    authentication_screen()
