from backend.rag.chain import ask_question

question = "What is Python used for?"
user_id = "2"

print("\nProcessing your question...")

result = ask_question(question, user_id=user_id)

print("\n========== AI ANSWER ==========")
print(result["answer"])

print("\n========== SOURCE DOCUMENTS ==========")

for source in result["sources"]:
    print("File:", source["file"])
    print("Page:", source["page"])
    print("RRF Score:", source.get("rrf_score", "Not available"))
    print("--------------------------")
