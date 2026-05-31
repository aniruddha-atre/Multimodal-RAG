"""
STEP 4 of RAG: ask the LLM (hosted on Groq) to write an answer using the chunks we found.

"RAG" (Retrieval-Augmented Generation): we paste the retrieved chunks into the
prompt and tell the model to answer ONLY from them. That keeps the answer
grounded in *our* papers, instead of the model's general memory (which can be
outdated or simply made up).

We use Groq, which runs open models (like Llama 3.3 70B) very fast and for free.
The Groq SDK uses the common "chat messages" format: a list of messages, each
with a role ("system" sets the rules, "user" is our actual request).
"""

import os

from groq import Groq

from .config import CONFIG
from .index import Retrieved

# This message sets the model's rules before it ever sees a question.
SYSTEM_INSTRUCTION = (
    "You are a precise research assistant answering questions about ArXiv robotics "
    "papers. Answer ONLY using the provided context passages. If the answer is not "
    "in the context, say you don't have enough information - do not guess and do "
    "not use outside knowledge. Cite every claim with its source in the form "
    "[arxiv_id p.PAGE]. Be concise and technical."
)

# Like the embedding model, we build the Groq client once and reuse it.
_client = None


def get_client() -> Groq:
    """Create the Groq client the first time, then reuse the same one."""
    global _client
    if _client is None:
        # The API key is read from the environment (config.py loads it from .env).
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "No Groq API key found. Put GROQ_API_KEY=your_key in a .env file. "
                "Get a free key at https://console.groq.com/keys"
            )
        _client = Groq(api_key=api_key)
    return _client


def _ask_llm(messages: list[dict]) -> str:
    """Send a list of chat messages to Groq and return the model's text reply."""
    response = get_client().chat.completions.create(
        model=CONFIG.llm_model,
        messages=messages,
        temperature=0.2,   # low temperature = focused, consistent answers
    )
    # The reply lives at choices[0].message.content in the OpenAI-style response.
    return response.choices[0].message.content or "(the model returned an empty answer)"


def format_context(chunks: list[Retrieved]) -> str:
    """Join the retrieved chunks into one labelled block of text for the prompt."""
    blocks = []
    for chunk in chunks:
        # Label each passage so the model can cite it, e.g. "[2604.21017 p.6]".
        blocks.append(f"[{chunk.arxiv_id} p.{chunk.page}]\n{chunk.text}")
    # Separate the passages with a divider line so they stay clearly distinct.
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, chunks: list[Retrieved]) -> str:
    """Ask the LLM to answer the question using only the retrieved chunks."""
    if not chunks:
        return "No relevant context was found, so I can't answer from the papers."

    user_message = (
        f"Context passages:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, with citations:"
    )
    return _ask_llm(
        [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_message},
        ]
    )


def generate_direct(question: str) -> str:
    """Ask the LLM WITHOUT any chunks - the plain-LLM baseline for the comparison demo."""
    return _ask_llm([{"role": "user", "content": question}])
