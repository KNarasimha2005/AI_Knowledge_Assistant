# ==========================================
# RAG ANSWER EVALUATION RUNNER
# ==========================================

import csv
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from backend.evaluation.answer_evaluator import (
    generate_evaluation_answer,
    evaluate_answers_batch,
)

from backend.evaluation.answer_evaluation_dataset import (
    ANSWER_EVALUATION_DATASET,
)

# ==========================================
# EVALUATION REPORT DIRECTORY
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"


# ==========================================
# EXPORT EVALUATION REPORTS
# ==========================================


def export_evaluation_reports(
    evaluation_results,
    average_scores,
    overall_average,
):

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # ======================================
    # JSON REPORT
    # ======================================

    json_report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(evaluation_results),
        "average_scores": average_scores,
        "overall_answer_quality": round(
            overall_average,
            2,
        ),
        "evaluation_results": evaluation_results,
    }

    json_path = REPORT_DIRECTORY / (f"answer_evaluation_{timestamp}.json")

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ======================================
    # CSV REPORT
    # ======================================

    csv_path = REPORT_DIRECTORY / (f"answer_evaluation_{timestamp}.csv")

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "question",
            "expected_answer",
            "generated_answer",
            "answer_relevance_score",
            "answer_relevance_reason",
            "faithfulness_score",
            "faithfulness_reason",
            "answer_correctness_score",
            "answer_correctness_reason",
            "overall_question_score",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in evaluation_results:

            scores = result["evaluation_scores"]

            writer.writerow(
                {
                    "question": result["question"],
                    "expected_answer": result["expected_answer"],
                    "generated_answer": result["generated_answer"],
                    "answer_relevance_score": scores["answer_relevance"]["score"],
                    "answer_relevance_reason": scores["answer_relevance"]["reason"],
                    "faithfulness_score": scores["faithfulness"]["score"],
                    "faithfulness_reason": scores["faithfulness"]["reason"],
                    "answer_correctness_score": scores["answer_correctness"]["score"],
                    "answer_correctness_reason": scores["answer_correctness"]["reason"],
                    "overall_question_score": result["overall_question_score"],
                }
            )

    print("\n==========================================")
    print("EVALUATION REPORTS EXPORTED")
    print("==========================================")

    print(f"\nJSON Report: {json_path}")
    print(f"CSV Report:  {csv_path}")


# ==========================================
# GENERATE ANSWER FOR A SINGLE QUESTION
# ==========================================


def generate_single_answer(index, case):

    print(f"\nStarting Question {index}: {case['question']}")

    generated_answer = generate_evaluation_answer(
        question=case["question"],
        context=case["context"],
    )

    return {
        "question_number": index,
        "question": case["question"],
        "context": case["context"],
        "expected_answer": case["expected_answer"],
        "generated_answer": generated_answer,
    }


# ==========================================
# RUN ANSWER EVALUATION
# ==========================================


def run_answer_evaluation():
    start_time = time.perf_counter()

    total_scores = {
        "answer_relevance": 0,
        "faithfulness": 0,
        "answer_correctness": 0,
    }

    evaluation_results = []

    print("\n==========================================")
    print("RAG ANSWER QUALITY EVALUATION")
    print("==========================================")

    total_questions = len(ANSWER_EVALUATION_DATASET)

    if total_questions == 0:
        print("\nNo evaluation questions found.")
        return

        # ======================================
    # PARALLEL QUESTION EVALUATION
    # ======================================

    # ======================================
    # PARALLEL ANSWER GENERATION
    # ======================================

    max_workers = 1

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(
                generate_single_answer,
                index,
                case,
            ): index
            for index, case in enumerate(
                ANSWER_EVALUATION_DATASET,
                start=1,
            )
        }

        for future in as_completed(futures):

            index = futures[future]

            try:
                result = future.result()

            except Exception as error:
                print(f"\nQuestion {index} failed: {error}")
                raise

            evaluation_results.append(result)

            print(f"\nGenerated answer for Question {index}")

    # Preserve original dataset order
    evaluation_results.sort(key=lambda result: result["question_number"])

    # ======================================
    # BATCH ANSWER JUDGING
    # ======================================

    print("\nStarting batch evaluation of generated answers...")

    batch_scores = evaluate_answers_batch(evaluation_results)

    for result in evaluation_results:

        question_number = result["question_number"]

        result["evaluation_scores"] = batch_scores[question_number]

        print(f"\nCompleted evaluation for Question {question_number}")
        # ======================================
    # CALCULATE QUESTION SCORES
    # ======================================

    for result in evaluation_results:

        scores = result["evaluation_scores"]

        question_total = 0

        for metric_name, metric_result in scores.items():

            score = metric_result["score"]

            total_scores[metric_name] += score
            question_total += score

        average_score = question_total / len(scores)

        result["overall_question_score"] = round(
            average_score,
            2,
        )

        print(f"\nQuestion {result['question_number']} Score: {average_score:.2f}/5")
    # ======================================
    # FINAL EVALUATION RESULTS
    # ======================================

    print("\n==========================================")
    print("FINAL ANSWER EVALUATION RESULTS")
    print("==========================================")

    average_scores = {}

    for metric_name, total_score in total_scores.items():

        average = total_score / total_questions

        average_scores[metric_name] = round(
            average,
            2,
        )

        print(f"Average {metric_name}: " f"{average:.2f}/5")

    overall_average = sum(total_scores.values()) / (total_questions * len(total_scores))

    print(f"\nOverall Answer Quality: " f"{overall_average:.2f}/5")

    # ======================================
    # EXPORT REPORTS
    # ======================================

    export_evaluation_reports(
        evaluation_results=evaluation_results,
        average_scores=average_scores,
        overall_average=overall_average,
    )

    elapsed_time = time.perf_counter() - start_time

    print("\nAnswer evaluation completed.")
    print(f"Total evaluation time: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    run_answer_evaluation()
