import csv
import json
import time
from pathlib import Path
from datetime import datetime, timezone

from groq import RateLimitError
from transformers import AutoTokenizer

from backend.evaluation.answer_evaluation_dataset import (
    ANSWER_EVALUATION_DATASET,
)
from backend.rag.chain import prepare_streaming_answer
from backend.services.llm_service import get_ollama_llm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIRECTORY = PROJECT_ROOT / "evaluation_reports"


# Load Groq tokenizer once
groq_tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")


def count_tokens(answer, provider):
    """Count tokens using the provider's matching tokenizer."""

    try:
        if provider == "Groq":
            return len(groq_tokenizer.encode(answer))

        # Ollama token counting will be added separately.
        return None

    except Exception as error:
        print(f"Token counting failed: {error}")
        return None


def benchmark_question(question, user_id):

    start_time = time.perf_counter()

    # Prepare RAG pipeline
    llm, sources, messages = prepare_streaming_answer(
        question=question,
        chat_history=[],
        user_id=user_id,
    )

    retrieval_and_preparation_time = time.perf_counter() - start_time

    # Handle refusal when no relevant documents are found
    if llm is None:
        total_time = time.perf_counter() - start_time

        return {
            "answer": messages,
            "sources": sources,
            "provider": "No LLM - Refusal",
            "time_to_first_token": None,
            "generation_time": 0.0,
            "total_response_time": round(total_time, 4),
            "generated_tokens": 0,
            "tokens_per_second": None,
        }

    answer_parts = []
    first_token_time = None
    last_token_time = None

    # Store actual Ollama token usage
    ollama_usage = None

    provider = "Groq"

    try:
        for chunk in llm.stream(messages):

            content = chunk.content

            if isinstance(content, str) and content:

                current_time = time.perf_counter()

                if first_token_time is None:
                    first_token_time = current_time

                last_token_time = current_time
                answer_parts.append(content)

            # Capture token usage if provided
            if chunk.usage_metadata:
                ollama_usage = chunk.usage_metadata

    except RateLimitError:

        print("Groq rate limit exceeded. " "Switching to Ollama...")

        fallback_llm = get_ollama_llm()
        provider = "Ollama"

        for chunk in fallback_llm.stream(messages):

            content = chunk.content

            if isinstance(content, str) and content:

                current_time = time.perf_counter()

                if first_token_time is None:
                    first_token_time = current_time

                last_token_time = current_time
                answer_parts.append(content)

            # Capture actual Ollama token usage
            if chunk.usage_metadata:
                ollama_usage = chunk.usage_metadata
    answer = "".join(answer_parts)

    end_time = time.perf_counter()

    total_time = end_time - start_time

    time_to_first_token = (
        first_token_time - start_time if first_token_time is not None else None
    )

    generation_time = (
        last_token_time - first_token_time
        if first_token_time is not None and last_token_time is not None
        else 0.0
    )

    # Use actual token usage returned by Ollama
    if provider == "Ollama" and ollama_usage:
        generated_tokens = ollama_usage.get("output_tokens")
    else:
        generated_tokens = count_tokens(answer, provider)

    tokens_per_second = (
        generated_tokens / generation_time
        if generated_tokens is not None and generation_time > 0
        else None
    )

    return {
        "answer": answer,
        "sources": sources,
        "provider": provider,
        "time_to_first_token": (
            round(time_to_first_token, 4) if time_to_first_token is not None else None
        ),
        "generation_time": round(generation_time, 4),
        "total_response_time": round(total_time, 4),
        "generated_tokens": generated_tokens,
        "tokens_per_second": (
            round(tokens_per_second, 2) if tokens_per_second is not None else None
        ),
    }


def run_end_to_end_benchmark(user_id="2"):

    results = []

    print("\n==========================================")
    print("END-TO-END RAG PERFORMANCE BENCHMARK")
    print("==========================================")

    for index, case in enumerate(
        ANSWER_EVALUATION_DATASET,
        start=1,
    ):

        question = case["question"]

        print(f"\nQuestion {index}: {question}")

        try:
            result = benchmark_question(question, user_id)

            result["question"] = question
            results.append(result)

            print(f"Provider: {result['provider']}")
            print(f"Time to First Token: " f"{result['time_to_first_token']}")
            print(f"Generation Time: " f"{result['generation_time']} seconds")
            print(f"Total Response Time: " f"{result['total_response_time']} seconds")
            print(f"Generated Tokens: {result['generated_tokens']}")
            print(f"Tokens per Second: {result['tokens_per_second']}")

        except Exception as error:

            print(f"Question failed: {error}")

            results.append(
                {
                    "question": question,
                    "error": str(error),
                }
            )

    successful_results = [result for result in results if "error" not in result]

    if not successful_results:
        print("\nNo successful benchmark results.")
        return

    # Calculate separate metrics for each provider
    provider_metrics = {}

    for provider in ["Groq", "Ollama"]:

        provider_results = [
            result for result in successful_results if result["provider"] == provider
        ]

        if not provider_results:
            continue

        valid_ttft = [
            r["time_to_first_token"]
            for r in provider_results
            if r["time_to_first_token"] is not None
        ]

        token_rates = [
            r["tokens_per_second"]
            for r in provider_results
            if r["tokens_per_second"] is not None
        ]

        provider_metrics[provider] = {
            "total_questions": len(provider_results),
            "average_time_to_first_token": (
                round(sum(valid_ttft) / len(valid_ttft), 4) if valid_ttft else None
            ),
            "average_generation_time": round(
                sum(r["generation_time"] for r in provider_results)
                / len(provider_results),
                4,
            ),
            "average_total_response_time": round(
                sum(r["total_response_time"] for r in provider_results)
                / len(provider_results),
                4,
            ),
            "average_tokens_per_second": (
                round(sum(token_rates) / len(token_rates), 2) if token_rates else None
            ),
        }

    # Display provider-wise metrics
    print("\n==========================================")
    print("PROVIDER-WISE END-TO-END PERFORMANCE")
    print("==========================================")

    for provider, metrics in provider_metrics.items():

        print(f"\nProvider: {provider}")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

    # Export reports
    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    json_path = REPORT_DIRECTORY / f"end_to_end_benchmark_{timestamp}.json"

    csv_path = REPORT_DIRECTORY / f"end_to_end_benchmark_{timestamp}.csv"

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(ANSWER_EVALUATION_DATASET),
        "successful_questions": len(successful_results),
        "provider_metrics": provider_metrics,
        "results": results,
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    csv_fields = [
        "question",
        "provider",
        "time_to_first_token",
        "generation_time",
        "total_response_time",
        "generated_tokens",
        "tokens_per_second",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
        )

        writer.writeheader()

        for result in successful_results:
            writer.writerow({field: result.get(field) for field in csv_fields})

    print("\nReports exported:")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")

    print("\nBenchmark completed.")


if __name__ == "__main__":
    run_end_to_end_benchmark(user_id="2")
