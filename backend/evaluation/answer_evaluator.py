# ==========================================
# RAG ANSWER QUALITY EVALUATOR
# ==========================================

import json
import re
import time
from groq import RateLimitError
from backend.services.llm_service import get_llm, get_ollama_llm
from backend.rag.prompt import rag_prompt

from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# LLM REQUEST WITH AUTOMATIC FALLBACK
# ==========================================


def invoke_with_retry(llm, prompt):

    try:
        # Try the primary LLM (Groq) first
        response = llm.invoke(prompt)

        return response

    except RateLimitError:

        print("\nGroq rate limit exceeded!" "\nSwitching automatically to Ollama...")

        # Use Ollama as fallback
        fallback_llm = get_ollama_llm()

        response = fallback_llm.invoke(prompt)

        print("Ollama fallback successful.")

        return response


# ==========================================
# GENERATE ANSWER
# ==========================================


def generate_evaluation_answer(question, context, llm=None):

    if llm is None:
        llm = get_llm()

    prompt = rag_prompt.format(
        chat_history="No previous conversation.",
        context=context,
        question=question,
    )

    response = invoke_with_retry(llm, prompt)

    return response.content


# ==========================================
# LLM JUDGE PROMPT
# ==========================================

evaluation_prompt = ChatPromptTemplate.from_template("""
You are an expert evaluator of Retrieval-Augmented Generation systems.

Evaluate the generated answer using the question, document context,
and expected answer.

QUESTION:
{question}

DOCUMENT CONTEXT:
{context}

EXPECTED ANSWER:
{expected_answer}

GENERATED ANSWER:
{generated_answer}

Evaluate these three dimensions:

1. answer_relevance:
   Does the generated answer directly answer the question?

2. faithfulness:
   Are the claims in the generated answer supported by the document context?
   Penalize invented or unsupported information.

3. answer_correctness:
   Is the generated answer factually consistent with the expected answer?
   Accept different wording when the meaning is equivalent.

SCORING:
- 1 = Very poor
- 2 = Poor
- 3 = Partially correct
- 4 = Good
- 5 = Excellent

IMPORTANT:
- Evaluate only using the supplied information.
- Do not reward unsupported claims.
- For questions whose answer is unavailable in the context,
  a correct refusal should receive a high score.
- Return valid JSON only.
- Do not include Markdown or code fences.


Use exactly this JSON structure:

{{
    "answer_relevance": {{
        "score": 1,
        "reason": "Explanation"
    }},
    "faithfulness": {{
        "score": 1,
        "reason": "Explanation"
    }},
    "answer_correctness": {{
        "score": 1,
        "reason": "Explanation"
    }}
}}
""")


# ==========================================
# BATCH LLM JUDGE PROMPT
# ==========================================

batch_evaluation_prompt = ChatPromptTemplate.from_template("""
You are an expert evaluator of Retrieval-Augmented Generation systems.

Evaluate every question independently using its supplied context,
expected answer, and generated answer.

BATCH DATA:
{batch_data}

For EACH question, evaluate these three dimensions:

1. answer_relevance:
   Does the generated answer directly answer the question?

2. faithfulness:
   Are all claims supported by the document context?
   Penalize invented or unsupported information.

3. answer_correctness:
   Is the generated answer consistent with the expected answer?
   Accept equivalent wording.

SCORING:
- 1 = Very poor
- 2 = Poor
- 3 = Partially correct
- 4 = Good
- 5 = Excellent

IMPORTANT:
- Evaluate each question independently.
- Do not mix information between questions.
- Compare the generated answer carefully with the expected answer.
- A refusal is CORRECT when the expected answer indicates
  that the requested information is unavailable and the
  generated answer correctly communicates that it cannot
  be found in the uploaded documents.
- When the refusal is correct:
    - answer_relevance score = 5
    - faithfulness score = 5
    - answer_correctness score = 5
- Example:
    Expected answer:
    "I could not find this information in your uploaded documents."

    Generated answer:
    "I could not find this information in your uploaded documents."

    All three scores must be 5.
- Do not penalize a correct refusal as unrelated.
- If information is available in the context, evaluate
  whether the generated answer correctly uses that information.
- Do not reward unsupported claims.
- Return valid JSON only.
- Do not use Markdown or code fences.
Return exactly this structure:

{{
    "evaluations": [
        {{
            "question_number": 1,
            "answer_relevance": {{
                "score": 5,
                "reason": "Explanation"
            }},
            "faithfulness": {{
                "score": 5,
                "reason": "Explanation"
            }},
            "answer_correctness": {{
                "score": 5,
                "reason": "Explanation"
            }}
        }}
    ]
}}
""")


# ==========================================
# PARSE JUDGE RESPONSE
# ==========================================


def parse_evaluation_result(response_text):

    response_text = response_text.strip()

    # Remove Markdown code fences
    response_text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text,
        flags=re.IGNORECASE,
    ).strip()

    # Extract JSON object
    json_start = response_text.find("{")

    if json_start == -1:
        raise ValueError("No JSON object found in evaluation response.")

    decoder = json.JSONDecoder()

    try:
        result, _ = decoder.raw_decode(response_text[json_start:])

    except json.JSONDecodeError as exc:
        raise ValueError("The evaluation model did not return valid JSON.") from exc

    required_metrics = [
        "answer_relevance",
        "faithfulness",
        "answer_correctness",
    ]

    for metric in required_metrics:

        if metric not in result:
            raise ValueError(f"Missing evaluation metric: {metric}")

        score = result[metric].get("score")

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 1 <= score <= 5
        ):
            raise ValueError(f"Invalid score for {metric}: {score}")

    return result


# ==========================================
# PARSE BATCH EVALUATION RESULTS
# ==========================================


def parse_batch_evaluation_result(
    response_text,
    expected_question_numbers,
):

    response_text = response_text.strip()

    # Remove Markdown code fences
    response_text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text,
        flags=re.IGNORECASE,
    ).strip()

    # Extract JSON object
    json_start = response_text.find("{")

    if json_start == -1:
        raise ValueError("No JSON object found in batch response.")

    decoder = json.JSONDecoder()

    try:
        result, _ = decoder.raw_decode(response_text[json_start:])

    except json.JSONDecodeError as exc:
        raise ValueError(
            "The batch evaluation model did not return valid JSON."
        ) from exc

    if "evaluations" not in result:
        raise ValueError("Missing evaluations in batch response.")

    evaluations = result["evaluations"]

    if not isinstance(evaluations, list):
        raise ValueError("Batch evaluations must be a list.")

    required_metrics = [
        "answer_relevance",
        "faithfulness",
        "answer_correctness",
    ]

    parsed_results = {}

    for item in evaluations:

        question_number = item.get("question_number")

        if question_number in parsed_results:
            raise ValueError(f"Duplicate evaluation for Question {question_number}.")

        for metric in required_metrics:

            if metric not in item:
                raise ValueError(
                    f"Missing metric {metric} for Question {question_number}."
                )

            score = item[metric].get("score")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 1 <= score <= 5
            ):
                raise ValueError(
                    f"Invalid {metric} score for Question {question_number}."
                )

        parsed_results[question_number] = {
            metric: item[metric] for metric in required_metrics
        }

    if set(parsed_results.keys()) != set(expected_question_numbers):
        raise ValueError(
            "Batch evaluation is missing questions or contains unexpected question numbers."
        )

    return parsed_results


# ==========================================
# BATCH EVALUATE GENERATED ANSWERS
# ==========================================


def evaluate_answers_batch(batch_items):

    if not batch_items:
        raise ValueError("No answers provided for batch evaluation.")

    llm = get_llm()

    batch_data = json.dumps(
        batch_items,
        ensure_ascii=False,
        indent=2,
    )

    expected_question_numbers = [item["question_number"] for item in batch_items]

    judge_messages = batch_evaluation_prompt.format_messages(
        batch_data=batch_data,
    )

    judge_response = invoke_with_retry(
        llm,
        judge_messages,
    )
    print("\n========== RAW BATCH JUDGE RESPONSE ==========")
    print(judge_response.content)
    print("==============================================")

    return parse_batch_evaluation_result(
        judge_response.content,
        expected_question_numbers,
    )


# ==========================================
# EVALUATE GENERATED ANSWER
# ==========================================


def evaluate_answer(
    question,
    context,
    expected_answer,
):

    # Use the configured LLM provider for evaluation
    llm = get_llm()

    # Generate answer using the same LLM instance
    generated_answer = generate_evaluation_answer(
        question=question,
        context=context,
        llm=llm,
    )

    # Prepare judge prompt
    judge_messages = evaluation_prompt.format_messages(
        question=question,
        context=context,
        expected_answer=expected_answer,
        generated_answer=generated_answer,
    )

    # Ask LLM to evaluate the answer
    judge_response = invoke_with_retry(
        llm,
        judge_messages,
    )

    # Parse evaluation scores
    evaluation_scores = parse_evaluation_result(judge_response.content)

    return {
        "question": question,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer,
        "evaluation_scores": evaluation_scores,
    }
