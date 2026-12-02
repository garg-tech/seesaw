#!/usr/bin/env python3
"""Send a few questions to a running server at once and print the answers.

  python3 scripts/ask.py        # 10 questions together: PP prefill, re-shard, TP decode
  python3 scripts/ask.py 1      # 1 question: below 4 requests the engine stays in TP

The server is $BASE_URL, else BASE_URL from the repository's .env, else localhost:8000.
Each batch shows up as one `round` line in the engine log. Standard library only.
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

QUESTIONS = [
    "Which planet is known as the Red Planet?",
    "What is the capital of Japan?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water in Celsius?",
    "How many continents are there?",
    "What gas do plants absorb from the air?",
    "What is the largest ocean on Earth?",
    "Who painted the Mona Lisa?",
    "What is the chemical symbol for gold?",
    "How many legs does a spider have?",
]


def base_url():
    if os.environ.get("BASE_URL"):
        return os.environ["BASE_URL"]
    env = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
    if os.path.exists(env):
        for line in open(env):
            if line.startswith("BASE_URL=") and line.split("=", 1)[1].strip():
                return line.split("=", 1)[1].strip().strip('"')
    return "http://localhost:8000"


def ask(base, question):
    # Gemma 4 is instruction-tuned: without its chat format greedy output is junk.
    prompt = (f"<bos><|turn>user\n{question} Answer in one short sentence.<turn|>\n"
              "<|turn>model\n<|channel>thought\n<channel|>")
    body = {"model": "gemma4-12b", "prompt": prompt, "max_tokens": 24, "temperature": 0}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["text"]
    return text.split("<turn|>")[0].strip()      # the engine does not stop at end of turn


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    base = base_url().rstrip("/")
    t0 = time.time()
    with ThreadPoolExecutor(n) as pool:
        answers = list(pool.map(lambda q: ask(base, q), QUESTIONS[:n]))
    for q, a in zip(QUESTIONS, answers):
        print(f"Q: {q}\nA: {a}\n")
    print(f"{n} request(s) answered in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
