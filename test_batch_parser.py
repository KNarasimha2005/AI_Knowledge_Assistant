from backend.evaluation.answer_evaluator import parse_batch_evaluation_result

response = """
Here are the evaluations:
{
    "evaluations": [
        {
            "question_number": 1,
            "answer_relevance": {"score": 5, "reason": "Good"},
            "faithfulness": {"score": 5, "reason": "Good"},
            "answer_correctness": {"score": 5, "reason": "Good"}
        }
    ]
}
"""

result = parse_batch_evaluation_result(response, [1])

print(result)
