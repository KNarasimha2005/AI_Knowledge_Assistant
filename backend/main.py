from fastapi import FastAPI
import logging
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
# Configure application-wide logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "app.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
# Reduce verbose third-party library logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpcore2").setLevel(logging.WARNING)
logging.getLogger("groq").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
from backend.api.routes import router
from backend.document_management.activity_log import initialize_activity_log

app = FastAPI(
    title="AI Knowledge Assistant",
    description="Hybrid RAG-based document question answering system",
    version="1.0.0",
)


# Initialize document activity log database
@app.on_event("startup")
def startup_event():

    initialize_activity_log()


app.include_router(router)


@app.get("/")
def home():

    logging.info("Home endpoint accessed.")

    return {"message": "Welcome to AI Knowledge Assistant API", "status": "Running"}
