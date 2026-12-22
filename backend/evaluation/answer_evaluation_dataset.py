# ==========================================
# RAG ANSWER EVALUATION DATASET
# ==========================================

ANSWER_EVALUATION_DATASET = [
    {
        "question": "What topics are included in discrete mathematics?",
        "context": """
        Discrete mathematics includes:
        - Logic
        - Sets
        - Relations and functions
        - Partial orders and lattices
        - Groups
        - Graphs
        """,
        "expected_answer": """
        Discrete mathematics covers logic, sets, relations,
        functions, partial orders, lattices, groups, and graphs.
        """,
    },
    {
        "question": "What operating system topics are covered?",
        "context": """
        Operating system topics include:
        - System calls
        - Processes and threads
        - Inter-process communication
        - Concurrency
        - Deadlocks
        - CPU scheduling
        - Memory management
        - File systems
        """,
        "expected_answer": """
        The operating system topics include system calls,
        processes, threads, inter-process communication,
        concurrency, deadlocks, CPU scheduling,
        memory management, and file systems.
        """,
    },
    {
        "question": "What topics are covered in quantum computing?",
        "context": """
        The document discusses discrete mathematics,
        computer organization, operating systems,
        databases, and computer networks.
        It does not provide information about quantum computing.
        """,
        "expected_answer": """
        I could not find this information in your uploaded documents.
        """,
    },
    {
        "question": "What are Python data types?",
        "context": """
        The data type of an object determines the values it can hold
        and the operations that can be performed on it.

        Numeric data includes:
        - Integers: whole numbers such as 2, 5, and -7.
        - Floating point numbers: non-integers such as 0.2 and 5.125.

        Non-numeric data types include:
        - Strings
        - Lists
        - Dictionaries
        """,
        "expected_answer": """
        Python data types include numeric and non-numeric types.
        Numeric types include integers and floating point numbers.
        Non-numeric types include strings, lists, and dictionaries.
        """,
    },
    {
        "question": "What are variables in Python?",
        "context": """
        Variables are names that you can assign values to,
        allowing you to reuse them later on.
        Examples include x = 1 and msg = "Hi, I'm a message!".
        """,
        "expected_answer": """
        Variables are names used to store or reference assigned
        values so they can be reused later. Examples include
        x = 1 and msg = "Hi, I'm a message!".
        """,
    },
    {
        "question": "What is a function in Python?",
        "context": """
        A function is a chunk of code that performs an action.
        Functions have names and are reusable.
        There are built-in and user-defined functions.
        """,
        "expected_answer": """
        A function is a named, reusable chunk of code that
        performs an action. Python has built-in and
        user-defined functions.
        """,
    },
    {
        "question": "What is zero-shot prompting?",
        "context": """
        Zero-shot prompting means asking the model directly
        without providing examples.
        It is best for simple tasks.
        It can be used for definitions, quick explanations,
        summaries, and simple writing tasks.
        """,
        "expected_answer": """
        Zero-shot prompting is a technique where a model is
        asked to perform a task without being given examples.
        It is useful for simple tasks such as definitions,
        explanations, summaries, and writing.
        """,
    },
    {
        "question": "What is constraint-based prompting?",
        "context": """
        Constraint-based prompting adds limits to a prompt.
        These limits can include length, tone, level, language,
        time, audience, and tools.
        It can be used for social captions, slides,
        documentation, summaries, and interview answers.
        """,
        "expected_answer": """
        Constraint-based prompting adds specific limits to a
        prompt, such as length, tone, language, audience,
        and level. It helps control the model's output.
        """,
    },
    {
        "question": "What is negative prompting?",
        "context": """
        Negative prompting or avoidance instructions tell
        the model what not to do.
        It can help avoid jargon and keep outputs focused.
        """,
        "expected_answer": """
        Negative prompting tells a model what to avoid
        doing in its response. It helps keep answers focused
        and avoid unwanted content or jargon.
        """,
    },
    {
        "question": "What is template prompting?",
        "context": """
        Template prompting creates reusable prompt templates
        with placeholders.
        Example:
        You are a {role}. Explain {topic} to {audience}.
        Use {language_style}. Give {number_of_examples} examples.
        Keep it under {word_limit} words.
        It can be used for course content, repeated workflows,
        applications, and prompt libraries.
        """,
        "expected_answer": """
        Template prompting uses reusable prompt structures
        containing placeholders. These placeholders can be
        replaced with values such as role, topic, audience,
        language style, and word limit.
        """,
    },
]
