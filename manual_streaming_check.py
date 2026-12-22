
import time
from backend.services.llm_service import get_llm

llm = get_llm()

print("Starting streaming...\n", flush=True)

for chunk in llm.stream("Explain Python in 100 words."):

    content = chunk.content

    if isinstance(content, str) and content:
        print(content, end="", flush=True)
        time.sleep(0.1)

print("\n\nStreaming completed!", flush=True)
