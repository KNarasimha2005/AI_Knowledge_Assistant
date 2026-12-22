# ==========================================
# RAG RETRIEVAL EVALUATION RUNNER
# ==========================================

import time
import csv
import json

from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

from backend.retrieval.hybrid_search import hybrid_search
from backend.reranking.reranker import rerank_documents

from backend.evaluation.evaluation_dataset import EVALUATION_DATASET
from backend.evaluation.rag_evaluator import (
    evaluate_retrieval,
    precision_at_k,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"

# ==========================================
# EXPORT RETRIEVAL EVALUATION REPORTS
# ==========================================


def export_retrieval_reports(
    evaluation_results,
    average_metrics,
    average_retrieval_time,
    k,
):

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(evaluation_results),
        "k": k,
        "average_metrics": average_metrics,
        "average_retrieval_time": round(
            average_retrieval_time,
            4,
        ),
        "evaluation_results": evaluation_results,
    }

    # Export JSON
    json_path = REPORT_DIRECTORY / (f"retrieval_evaluation_{timestamp}.json")

    with json_path.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Export CSV
    csv_path = REPORT_DIRECTORY / (f"retrieval_evaluation_{timestamp}.csv")

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        fieldnames = [
            "question",
            "precision_at_k",
            "precision_at_1",
            "recall_at_k",
            "hit_rate_at_k",
            "mrr",
            "retrieval_time",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in evaluation_results:

            writer.writerow(
                {
                    "question": result["question"],
                    "precision_at_k": result["metrics"]["precision_at_k"],
                    "precision_at_1": result["metrics"]["precision_at_1"],
                    "recall_at_k": result["metrics"]["recall_at_k"],
                    "hit_rate_at_k": result["metrics"]["hit_rate_at_k"],
                    "mrr": result["metrics"]["mrr"],
                    "retrieval_time": result["retrieval_time"],
                }
            )

    print("\nEvaluation reports exported:")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


# ==========================================
# RUN RETRIEVAL EVALUATION
# ==========================================


def run_retrieval_evaluation(user_id, k=5):

    total_metrics = {
        "precision_at_k": 0.0,
        "precision_at_1": 0.0,
        "recall_at_k": 0.0,
        "hit_rate_at_k": 0.0,
        "mrr": 0.0,
    }
    evaluation_results = []
    total_retrieval_time = 0.0

    print("\n==========================================")
    print("RAG RETRIEVAL EVALUATION")
    print("==========================================")

    total_questions = len(EVALUATION_DATASET)

    if total_questions == 0:
        print("No evaluation questions found.")
        return

    for index, case in enumerate(EVALUATION_DATASET, start=1):

        question = case["question"]
        relevant_ids = case["relevant_ids"]

        print(f"\nQuestion {index}: {question}")

        start_time = time.perf_counter()

        # Step 1: Hybrid retrieval
        hybrid_results = hybrid_search(
            query=question,
            user_id=user_id,
            k=10,
            fetch_k=20,
        )

        # Step 2: CrossEncoder reranking
        reranked_results = rerank_documents(
            question=question,
            documents=hybrid_results,
            top_k=k,
        )

        retrieval_time = time.perf_counter() - start_time

        # Step 3: Calculate metrics
        metrics = evaluate_retrieval(
            retrieved_documents=reranked_results,
            relevant_ids=relevant_ids,
            k=k,
        )
        # Calculate Precision@1
        metrics["precision_at_1"] = precision_at_k(
            retrieved_documents=reranked_results,
            relevant_ids=relevant_ids,
            k=1,
        )

        # Step 4: Display retrieved documents
        print("\nRetrieved Documents:")

        for rank, (document, score) in enumerate(
            reranked_results,
            start=1,
        ):
            print(
                f"{rank}. "
                f"File: {document.metadata.get('source', '')} | "
                f"Page: {document.metadata.get('page', '')} | "
                f"Score: {score:.4f}"
            )

        print("\nEvaluation Metrics:")

        for metric_name, metric_value in metrics.items():

            print(f"{metric_name}: {metric_value:.4f}")

            total_metrics[metric_name] += metric_value

        print(f"Retrieval Time: {retrieval_time:.4f} seconds")

        total_retrieval_time += retrieval_time

        # Step 5: Save individual question results
        evaluation_results.append(
            {
                "question": question,
                "metrics": metrics,
                "retrieval_time": round(retrieval_time, 4),
            }
        )

    # Step 6: Calculate averages
    average_metrics = {}

    print("\n==========================================")
    print("FINAL AVERAGE RESULTS")
    print("==========================================")

    for metric_name, total in total_metrics.items():

        average = total / total_questions

        average_metrics[metric_name] = round(
            average,
            4,
        )

        print(f"Average {metric_name}: {average:.4f}")

    average_retrieval_time = total_retrieval_time / total_questions

    print(f"Average Retrieval Time: " f"{average_retrieval_time:.4f} seconds")

    # Step 7: Export reports
    export_retrieval_reports(
        evaluation_results=evaluation_results,
        average_metrics=average_metrics,
        average_retrieval_time=average_retrieval_time,
        k=k,
    )

    print("\nEvaluation completed successfully.")


# ==========================================
# RUN EVALUATION
# ==========================================

if __name__ == "__main__":

    run_retrieval_evaluation(
        user_id="2",
        k=5,
    )
