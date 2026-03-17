"""
chatbot.py
----------
A conversational chatbot using NLTK for NLP processing.
Features:
  - Tokenization & lemmatization
  - Stopword removal
  - TF-IDF based response matching
  - Intent detection (greet, farewell, thanks, help, etc.)
  - Fallback responses

Install dependencies first:
    pip install nltk

Usage:
    python chatbot.py
"""

import re
import random
import string
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ─── Download required NLTK data (runs once) ────────────────────────────────
for pkg in ["punkt", "punkt_tab", "wordnet", "stopwords", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

# ─── Knowledge Base ──────────────────────────────────────────────────────────
KNOWLEDGE_BASE = """
Python is a high-level, interpreted programming language known for its simplicity and readability.
Python was created by Guido van Rossum and first released in 1991.
Python supports multiple programming paradigms including procedural, object-oriented, and functional programming.
Python is widely used in web development, data science, machine learning, automation, and scripting.

Machine learning is a subset of artificial intelligence that enables systems to learn from data.
Deep learning is a subset of machine learning that uses neural networks with many layers.
Artificial intelligence refers to the simulation of human intelligence in machines.
Natural language processing is a field of AI that focuses on the interaction between computers and human language.
NLTK stands for Natural Language Toolkit and is a leading Python platform for working with human language data.
spaCy is an open-source NLP library designed for efficiency and production use.

A chatbot is a software application designed to simulate conversation with human users.
Rule-based chatbots follow predefined rules to respond to user inputs.
AI-powered chatbots use machine learning and NLP to understand and respond to queries.

Data science is an interdisciplinary field that uses scientific methods to extract knowledge from data.
A neural network is a series of algorithms that attempt to recognize underlying relationships in data.
TF-IDF stands for Term Frequency-Inverse Document Frequency and is used to evaluate word importance.
Tokenization is the process of breaking text into individual words or sentences.
Lemmatization reduces words to their base or root form.
Stopwords are common words like 'the', 'is', 'at' that are often filtered out in NLP tasks.

Web development involves building and maintaining websites and web applications.
Django and Flask are popular Python web frameworks.
APIs allow different software applications to communicate with each other.

A database is an organized collection of structured data stored electronically.
SQL stands for Structured Query Language and is used to manage relational databases.
NoSQL databases store data in formats other than relational tables.
"""

# ─── Intent Patterns ─────────────────────────────────────────────────────────
INTENTS = {
    "greeting": {
        "patterns": [
            r"\b(hi|hello|hey|howdy|greetings|good morning|good afternoon|good evening|sup|what'?s up)\b"
        ],
        "responses": [
            "Hello! 👋 How can I help you today?",
            "Hey there! What can I do for you?",
            "Hi! I'm your NLP chatbot. Ask me anything!",
            "Greetings! What would you like to know?",
        ],
    },
    "farewell": {
        "patterns": [
            r"\b(bye|goodbye|see you|take care|exit|quit|cya|later|farewell)\b"
        ],
        "responses": [
            "Goodbye! Have a great day! 👋",
            "See you later! Take care!",
            "Bye! Feel free to chat anytime.",
            "Farewell! It was nice talking to you.",
        ],
    },
    "thanks": {
        "patterns": [
            r"\b(thanks|thank you|thank you so much|thx|ty|appreciate it|cheers)\b"
        ],
        "responses": [
            "You're welcome! 😊",
            "Happy to help!",
            "Anytime! Let me know if you need more help.",
            "Glad I could assist!",
        ],
    },
    "how_are_you": {
        "patterns": [
            r"\b(how are you|how do you do|how are you doing|are you okay|how'?s it going)\b"
        ],
        "responses": [
            "I'm doing great, thanks for asking! How can I help you?",
            "I'm just a bot, but I'm functioning perfectly! 😄 What do you need?",
            "All systems go! What can I help you with today?",
        ],
    },
    "name": {
        "patterns": [
            r"\b(what is your name|who are you|what are you called|what should i call you)\b"
        ],
        "responses": [
            "I'm PyBot 🤖 — your NLP-powered assistant!",
            "You can call me PyBot! I'm here to answer your questions.",
            "I'm PyBot, built with Python and NLTK. Nice to meet you!",
        ],
    },
    "help": {
        "patterns": [
            r"\b(help|what can you do|what do you know|capabilities|topics|tell me about yourself)\b"
        ],
        "responses": [
            "I can answer questions about:\n"
            "  • Python programming\n"
            "  • Machine learning & AI\n"
            "  • NLP & chatbots\n"
            "  • Data science\n"
            "  • Web development & databases\n\n"
            "Just ask me anything on these topics!",
        ],
    },
    "joke": {
        "patterns": [r"\b(joke|funny|make me laugh|tell me a joke|humor)\b"],
        "responses": [
            "Why do Python programmers prefer dark mode? Because light attracts bugs! 🐛",
            "Why was the chatbot so calm? Because it had good byte control! 😄",
            "A SQL query walks into a bar, walks up to two tables and asks... 'Can I JOIN you?' 😂",
            "Why don't scientists trust atoms? Because they make up everything — just like my training data! 🤖",
        ],
    },
}

# ─── NLP Core ────────────────────────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()

try:
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = set()


def preprocess(text: str) -> list[str]:
    """Lowercase, tokenize, remove punctuation & stopwords, lemmatize."""
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(t)
        for t in tokens
        if t not in string.punctuation and t not in STOPWORDS
    ]
    return tokens


def tfidf_similarity(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Simple token overlap score (Jaccard-style) as a similarity proxy."""
    if not query_tokens or not doc_tokens:
        return 0.0
    query_set = set(query_tokens)
    doc_set   = set(doc_tokens)
    intersection = query_set & doc_set
    union        = query_set | doc_set
    return len(intersection) / len(union)


def build_knowledge_index(raw: str) -> list[dict]:
    """Split KB into sentences and pre-tokenize each."""
    sentences = [s.strip() for s in raw.strip().split("\n") if s.strip()]
    index = []
    for sent in sentences:
        index.append({
            "text":   sent,
            "tokens": preprocess(sent),
        })
    return index


KB_INDEX = build_knowledge_index(KNOWLEDGE_BASE)


def retrieve_answer(user_input: str, top_n: int = 2) -> str | None:
    """Find the most relevant KB sentences for the user query."""
    query_tokens = preprocess(user_input)
    if not query_tokens:
        return None

    scored = [
        (entry["text"], tfidf_similarity(query_tokens, entry["tokens"]))
        for entry in KB_INDEX
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    best_score = scored[0][1]
    if best_score < 0.08:          # threshold — too low means no match
        return None

    # Return top matching sentences (deduplicated)
    seen, results = set(), []
    for text, score in scored[:top_n * 2]:
        if score > 0.05 and text not in seen:
            seen.add(text)
            results.append(text)
        if len(results) == top_n:
            break

    return " ".join(results) if results else None


def match_intent(user_input: str) -> str | None:
    """Check if user input matches any defined intent."""
    lowered = user_input.lower()
    for intent, data in INTENTS.items():
        for pattern in data["patterns"]:
            if re.search(pattern, lowered):
                return random.choice(data["responses"])
    return None


FALLBACKS = [
    "Hmm, I'm not sure about that. Try asking about Python, ML, NLP, or data science!",
    "I don't have information on that yet. Could you rephrase or ask something else?",
    "That's outside my knowledge base. Try asking me about programming or AI topics!",
    "I'm still learning! Ask me about Python, machine learning, or chatbots.",
]


def get_response(user_input: str) -> str:
    """Main response pipeline: intent → KB retrieval → fallback."""
    user_input = user_input.strip()
    if not user_input:
        return "Please type something so I can help you! 😊"

    # 1. Check intents first
    intent_response = match_intent(user_input)
    if intent_response:
        return intent_response

    # 2. Try KB retrieval
    kb_response = retrieve_answer(user_input)
    if kb_response:
        return kb_response

    # 3. Fallback
    return random.choice(FALLBACKS)


# ─── CLI Chat Loop ────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════╗
║           🤖  PyBot — NLP Chatbot  🤖                ║
║  Built with Python + NLTK                            ║
║  Type 'help' to see topics  |  'bye' to exit         ║
╚══════════════════════════════════════════════════════╝
"""

def chat():
    print(BANNER)
    print("PyBot: Hello! I'm PyBot. How can I help you today?\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nPyBot: Goodbye! 👋")
            break

        if not user_input:
            continue

        response = get_response(user_input)
        print(f"\nPyBot: {response}\n")

        # Exit triggers
        if any(word in user_input.lower() for word in ["bye", "goodbye", "exit", "quit"]):
            break


if __name__ == "__main__":
    chat()
