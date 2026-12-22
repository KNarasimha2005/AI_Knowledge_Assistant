# ==========================================
# RAG PERFORMANCE BENCHMARK
# ==========================================

import time
import csv
import json

from pathlib import Path
from datetime import datetime, timezone
from backend.retrieval.dense_search import dense_search
from backend.retrieval.bm25_search import bm25_search
from backend.retrieval.hybrid_search import hybrid_search
from backend.reranking.reranker import rerank_documents

from backend.evaluation.evaluation_dataset import EVALUATION_DATASET

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"
# ==========================================
# RUN PERFORMANCE BENCHMARK
# ==========================================


def run_performance_benchmark(user_id, k=5):

    performance_results = []

    total_dense_time = 0.0
    total_bm25_time = 0.0
    total_hybrid_time = 0.0
    total_reranking_time = 0.0
    total_pipeline_time = 0.0

    total_questions = len(EVALUATION_DATASET)

    print("\n==========================================")
    print("RAG PERFORMANCE BENCHMARK")
    print("==========================================")

    if total_questions == 0:

        print("No benchmark questions found.")

        return

    # ======================================
    # TEST EACH QUESTION
    # ======================================

    for index, case in enumerate(
        EVALUATION_DATASET,
        start=1,
    ):

        question = case["question"]

        print(f"\nQuestion {index}: {question}")

        # ==================================
        # 1. DENSE RETRIEVAL
        # ==================================

        start_time = time.perf_counter()

        dense_results = dense_search(
            query=question,
            user_id=user_id,
            k=10,
        )

        dense_time = time.perf_counter() - start_time

        # ==================================
        # 2. BM25 RETRIEVAL
        # ==================================

        start_time = time.perf_counter()

        bm25_results = bm25_search(
            query=question,
            user_id=user_id,
            k=10,
        )

        bm25_time = time.perf_counter() - start_time

        # ==================================
        # 3. HYBRID RETRIEVAL
        # ==================================

        start_time = time.perf_counter()

        hybrid_results = hybrid_search(
            query=question,
            user_id=user_id,
            k=10,
            fetch_k=20,
        )

        hybrid_time = time.perf_counter() - start_time

        # ==================================
        # 4. CROSS-ENCODER RERANKING
        # ==================================

        start_time = time.perf_counter()

        reranked_results = rerank_documents(
            question=question,
            documents=hybrid_results,
            top_k=k,
        )

        reranking_time = time.perf_counter() - start_time

        # ==================================
        # 5. TOTAL PIPELINE TIME
        # ==================================

        pipeline_time = hybrid_time + reranking_time

        # ==================================
        # SAVE TIMINGS
        # ==================================

        result = {
            "question": question,
            "dense_time": round(dense_time, 4),
            "bm25_time": round(bm25_time, 4),
            "hybrid_time": round(hybrid_time, 4),
            "reranking_time": round(reranking_time, 4),
            "total_pipeline_time": round(pipeline_time, 4),
            "dense_documents": len(dense_results),
            "bm25_documents": len(bm25_results),
            "hybrid_documents": len(hybrid_results),
            "reranked_documents": len(reranked_results),
        }

        performance_results.append(result)

        # ==================================
        # UPDATE TOTALS
        # ==================================

        total_dense_time += dense_time
        total_bm25_time += bm25_time
        total_hybrid_time += hybrid_time
        total_reranking_time += reranking_time
        total_pipeline_time += pipeline_time

        # ==================================
        # DISPLAY RESULTS
        # ==================================

        print("\nPerformance Results:")

        print(f"Dense Retrieval: {dense_time:.4f} seconds")

        print(f"BM25 Retrieval: {bm25_time:.4f} seconds")

        print(f"Hybrid Retrieval: {hybrid_time:.4f} seconds")

        print(f"CrossEncoder Reranking: {reranking_time:.4f} seconds")

        print(f"Total Pipeline: {pipeline_time:.4f} seconds")

    # ======================================
    # CALCULATE AVERAGES
    # ======================================

    average_times = {
        "dense_retrieval": total_dense_time / total_questions,
        "bm25_retrieval": total_bm25_time / total_questions,
        "hybrid_retrieval": total_hybrid_time / total_questions,
        "crossencoder_reranking": total_reranking_time / total_questions,
        "total_pipeline": total_pipeline_time / total_questions,
    }

    # ======================================
    # DISPLAY FINAL RESULTS
    # ======================================

    print("\n==========================================")
    print("AVERAGE PERFORMANCE RESULTS")
    print("==========================================")

    for metric_name, average_time in average_times.items():

        print(f"{metric_name}: " f"{average_time:.4f} seconds")

        # ======================================
    # EXPORT PERFORMANCE REPORTS
    # ======================================

    export_performance_reports(
        evaluation_results=performance_results,
        average_times=average_times,
    )

    print("\nBenchmark completed successfully.")

    return {
        "average_times": average_times,
        "evaluation_results": performance_results,
    }


# ==========================================
# EXPORT PERFORMANCE BENCHMARK REPORTS
# ==========================================


def export_performance_reports(
    evaluation_results,
    average_times,
):

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(evaluation_results),
        "average_times": average_times,
        "evaluation_results": evaluation_results,
    }

    # ======================================
    # EXPORT JSON
    # ======================================

    json_path = REPORT_DIRECTORY / (f"performance_benchmark_{timestamp}.json")

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ======================================
    # EXPORT CSV
    # ======================================

    csv_path = REPORT_DIRECTORY / (f"performance_benchmark_{timestamp}.csv")

    fieldnames = [
        "question",
        "dense_time",
        "bm25_time",
        "hybrid_time",
        "reranking_time",
        "total_pipeline_time",
        "dense_documents",
        "bm25_documents",
        "hybrid_documents",
        "reranked_documents",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(evaluation_results)

    print("\nPerformance reports exported:")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    run_performance_benchmark(
        user_id="2",
        k=5,
    )
