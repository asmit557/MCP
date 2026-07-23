"""Bootstrap exemplar bank for the semantic router.

Ships ~20 exemplars per canonical task type — enough for the embedding
classifier to pick up the right cluster on first install without any user
intervention.  Users add domain-specific exemplars at runtime via the
``train_router`` MCP tool (M2) or by editing the ``router_exemplars`` table
directly.

Design notes
------------

* We keep this in a Python dict rather than a JSON asset because:
  1. Import at package build is trivial — no ``importlib.resources`` dance.
  2. The exemplars are English-heavy and change rarely; version control on a
     .py file is cleaner than a JSON blob for reviewers.
  3. Users tuning for a domain add new exemplars via SQL / tool, not by
     editing this file — the seed stays stable.
* Each cluster is written to *sound like* prompts a human would actually
  send.  Adversarial or edge-case prompts belong in the eval suite, not
  here.  Bootstrap = "middle of the distribution", tests = "edges".
* Every task type here must appear in
  :attr:`nexus.config.RouterConfig.task_types` (the default config includes
  all five).  If a user removes a task type from config, its exemplars
  become dead weight but don't break anything.
"""

from __future__ import annotations

BOOTSTRAP_EXEMPLARS: dict[str, list[str]] = {
    # ------------------------------------------------------------------
    # code — programming tasks (write / debug / explain / refactor)
    # ------------------------------------------------------------------
    "code": [
        "Write a Python function that reverses a string.",
        "Convert this JavaScript arrow function to async/await.",
        "Debug this: `for i in range(len(x)): x.pop(0)`. It skips items.",
        "Explain what this SQL query does: `SELECT COUNT(*) FROM orders GROUP BY user_id`.",
        "Refactor this class to use dependency injection.",
        "Write a regex to match ISO 8601 timestamps.",
        "Add type hints to this function.",
        "Convert this Bash script to Python.",
        "Why does my Docker container exit immediately?",
        "How do I set up a GitHub Actions workflow that runs pytest?",
        "Explain the difference between `async` and `await` in Python.",
        "Write a Rust function that returns the fibonacci sequence.",
        "How do I handle errors in Go idiomatically?",
        "What does this stack trace mean? `AttributeError: 'NoneType' object has no attribute 'strip'`",
        "Rewrite this using a list comprehension.",
        "Add pagination to this FastAPI endpoint.",
        "Why is my React component rendering twice?",
        "Write a Terraform module for an S3 bucket with versioning.",
        "What's the time complexity of this sorting algorithm?",
        "Convert this REST call to a GraphQL query.",
    ],
    # ------------------------------------------------------------------
    # reasoning — proofs, derivations, step-by-step problem solving
    # ------------------------------------------------------------------
    "reasoning": [
        "Prove that the sum of two even numbers is even.",
        "Show step by step that √2 is irrational.",
        "If all A are B and some B are C, what can we conclude about A and C?",
        "Solve for x: `2x + 5 = 3(x - 1) + 8`.",
        "Derive the quadratic formula from `ax² + bx + c = 0`.",
        "Walk me through solving this logic puzzle: three switches, one bulb.",
        "Explain why compound interest grows faster than simple interest.",
        "Show that the sum of interior angles of a triangle is 180 degrees.",
        "If a train leaves station A at 60 km/h and another leaves B at 90 km/h, when do they meet?",
        "Reason about whether we should ship this feature given the tradeoffs.",
        "Why does adding indexes make some queries slower?",
        "Explain the intuition behind Bayes' theorem from first principles.",
        "Prove that there are infinitely many prime numbers.",
        "Analyze this argument for logical fallacies: [premise, premise, conclusion].",
        "Break down this decision into pros and cons systematically.",
        "Derive why the derivative of x^n is n*x^(n-1).",
        "Show that P(A|B) * P(B) = P(A ∩ B).",
        "Reason through what happens if we lower the interest rate here.",
        "Prove by induction that 1 + 2 + ... + n = n(n+1)/2.",
        "Given these constraints, is there a feasible solution?",
    ],
    # ------------------------------------------------------------------
    # creative — generative writing, brainstorming, ideation
    # ------------------------------------------------------------------
    "creative": [
        "Write a short story about a lonely astronaut receiving a signal from Earth.",
        "Compose a haiku about autumn rain.",
        "Brainstorm ten names for a productivity app targeted at students.",
        "Write a poem about the smell of old books.",
        "Give me a fictional first-person account of watching a supernova.",
        "Imagine a world where gravity works only on Sundays. Describe it.",
        "Write a limerick about a stubborn cat.",
        "Craft a scene where two strangers meet on a delayed train.",
        "Brainstorm marketing taglines for a sustainable clothing brand.",
        "Write a monologue from the perspective of a raindrop.",
        "Invent a mythology for a fictional island.",
        "Write a screenplay opening scene set in a bakery at 4 a.m.",
        "Come up with a plot twist for a detective novel where the killer is already dead.",
        "Compose a lullaby for a spaceship AI.",
        "Write a diary entry from a Roman soldier the day before a battle.",
        "Draft an obituary for the color yellow.",
        "Design a magical creature and describe its habits.",
        "Write a Shakespearean-style sonnet about wi-fi.",
        "Give me an interior monologue of a chess piece.",
        "Brainstorm 15 startup ideas at the intersection of AI and food.",
    ],
    # ------------------------------------------------------------------
    # fast — greetings, confirmations, one-word queries
    # ------------------------------------------------------------------
    "fast": [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "sure",
        "yes",
        "no",
        "ok",
        "okay",
        "sounds good",
        "got it",
        "cool",
        "great",
        "morning",
        "gm",
        "wyd",
        "cheers",
        "bye",
        "later",
    ],
    # ------------------------------------------------------------------
    # general — factual questions, explanations, everyday info
    # ------------------------------------------------------------------
    "general": [
        "Explain quantum computing in one paragraph.",
        "What is the tallest mountain on Earth?",
        "Summarise the plot of Moby Dick.",
        "Who invented the printing press?",
        "How does photosynthesis work?",
        "What are the health benefits of drinking green tea?",
        "Tell me about the history of the Silk Road.",
        "What is the difference between weather and climate?",
        "Explain how a car engine works.",
        "Why is the sky blue?",
        "What causes rainbows?",
        "Give me a brief overview of the French Revolution.",
        "How do vaccines work?",
        "What is machine learning?",
        "Describe how the internet moves data between two computers.",
        "What is the significance of the number Pi?",
        "How does a battery store energy?",
        "Explain the theory of relativity in plain English.",
        "What is a black hole?",
        "How do bees make honey?",
    ],
}


def all_task_types() -> list[str]:
    """The task types the bootstrap covers."""
    return list(BOOTSTRAP_EXEMPLARS.keys())


def total_exemplar_count() -> int:
    """Sum of exemplars across all task types.  ~100 for the shipped bank."""
    return sum(len(v) for v in BOOTSTRAP_EXEMPLARS.values())
