"""Prompt templates.

The strategies form an *iteration history* that the evaluation compares:

  naive             v1 - context + question, no rules. Baseline that shows why rules matter.
  cited             v2 - adds the citation requirement.
  zero_shot         v3 (final) - citations + strict "I don't know" rule + output format.
  few_shot          v3 + three worked examples (answer, multi-source answer, refusal).
  chain_of_thought  v3 + private step-by-step reasoning before the final answer.
  tree_of_thought   v3 + several independent reasoning branches, then a judge picks
                    / merges the best-supported one (implemented in src/chain.py).
  base_llm          no retrieval at all - the "before" side of the before/after demo.

The few-shot examples deliberately use an unrelated topic (landmarks) so they
teach the *format and behaviour* without leaking facts about embeddings.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

import config

IDK = config.IDK_PHRASE

RULES = f"""You are a teaching assistant answering questions about embedding and indexing methods
(vector embeddings, similarity search, vector databases) using ONLY the numbered context passages.

Rules:
1. Use only facts stated in the context passages. Do not use outside knowledge.
2. After every sentence that uses a fact, cite its passage number in square brackets, e.g. [2].
   Cite several passages like [1][3] when they support the same sentence. Never cite a number
   that is not in the context.
3. If the context does not contain the answer, reply exactly: "{IDK}"
   If it only partly answers, give the supported part and say what is missing.
4. Be concise: 2-6 sentences unless the question asks for a list or comparison."""

CONTEXT_BLOCK = "Context passages:\n{context}\n\nQuestion: {question}"

# ---- v1: naive ------------------------------------------------------------------------
NAIVE = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using the context."),
    ("human", CONTEXT_BLOCK),
])

# ---- v2: citations only ---------------------------------------------------------------
CITED = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using the numbered context passages. "
               "Cite the passage number in square brackets after each fact, e.g. [1]."),
    ("human", CONTEXT_BLOCK),
])

# ---- v3: zero-shot (final) --------------------------------------------------------------
ZERO_SHOT = ChatPromptTemplate.from_messages([
    ("system", RULES),
    ("human", CONTEXT_BLOCK + "\n\nAnswer:"),
])

# ---- few-shot ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    {
        "context": "[1] (Eiffel Tower guide, p. 2)\nThe Eiffel Tower was completed in 1889 for the World's Fair "
                   "in Paris.\n\n[2] (Paris facts, web)\nThe tower is about 330 metres tall including antennas.",
        "question": "When was the Eiffel Tower finished and how tall is it?",
        "answer": "The Eiffel Tower was completed in 1889 for the World's Fair [1]. It is about 330 metres "
                  "tall including its antennas [2].",
    },
    {
        "context": "[1] (Bridges handbook, p. 7)\nThe Golden Gate Bridge opened in 1937.\n\n"
                   "[2] (Bridges handbook, p. 8)\nIts main span is 1,280 metres long, which made it the "
                   "longest suspension span in the world when it opened.",
        "question": "Why was the Golden Gate Bridge a record-breaker?",
        "answer": "When it opened in 1937 [1], its 1,280-metre main span was the longest suspension span "
                  "in the world [2].",
    },
    {
        "context": "[1] (Sydney travel notes, web)\nThe Sydney Opera House sits on Bennelong Point and "
                   "hosts over 1,500 performances a year.",
        "question": "Who designed the Sydney Opera House?",
        "answer": IDK,
    },
]

_examples = []
for ex in FEW_SHOT_EXAMPLES:
    _examples += [("human", f"Context passages:\n{ex['context']}\n\nQuestion: {ex['question']}\n\nAnswer:"),
                  ("ai", ex["answer"])]
FEW_SHOT = ChatPromptTemplate.from_messages(
    [("system", RULES + "\n\nFollow the style of the examples.")]
    + [(role, text.replace("{", "{{").replace("}", "}}")) for role, text in _examples]
    + [("human", CONTEXT_BLOCK + "\n\nAnswer:")]
)

# ---- chain-of-thought -------------------------------------------------------------------
CHAIN_OF_THOUGHT = ChatPromptTemplate.from_messages([
    ("system", RULES + """

Work in two parts:
Reasoning: think step by step. (a) List the passage numbers that are relevant and quote the key
phrase from each. (b) Decide whether they actually answer the question. (c) Plan the answer.
Final answer: the answer for the user, following all rules above (citations or the exact
"I don't know" sentence).

Always write the line "Final answer:" before the answer."""),
    ("human", CONTEXT_BLOCK),
])

# ---- tree-of-thought ----------------------------------------------------------------------
TOT_BRANCH_STYLES = [
    "Branch A - focused: find the single most relevant passage and answer from it, adding others only "
    "if they are clearly needed.",
    "Branch B - synthesis: combine every relevant passage into the most complete answer.",
    "Branch C - skeptical: first check what the passages do NOT say; answer conservatively and use the "
    f'exact sentence "{IDK}" if the support is weak.',
]

TOT_BRANCH = ChatPromptTemplate.from_messages([
    ("system", RULES + "\n\nYou are exploring one reasoning branch:\n{branch_style}\n\n"
               "Write 1-3 lines of reasoning, then the line \"Final answer:\" followed by the answer."),
    ("human", CONTEXT_BLOCK),
])

TOT_JUDGE = ChatPromptTemplate.from_messages([
    ("system", RULES + """

You are the judge in a tree-of-thought search. Several candidate answers were produced by different
reasoning branches. For each candidate, check every claim against the context passages:
- faithfulness: is every claim supported by the cited passage? (unsupported claims are disqualifying)
- completeness: does it fully answer the question?
- citations: are the passage numbers correct?
Give each candidate a score from 1 to 10 in one line, then write "Final answer:" followed by the best
answer. You may lightly merge supported details from other candidates. If no candidate is supported,
the final answer must be exactly: "{idk}"."""),
    ("human", CONTEXT_BLOCK + "\n\nCandidates:\n{candidates}"),
])

# ---- base LLM (no retrieval) --------------------------------------------------------------
BASE_LLM = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the question concisely (2-6 sentences)."),
    ("human", "{question}"),
])

STRATEGY_PROMPTS = {
    "naive": NAIVE,
    "cited": CITED,
    "zero_shot": ZERO_SHOT,
    "few_shot": FEW_SHOT,
    "chain_of_thought": CHAIN_OF_THOUGHT,
}

STRATEGY_DESCRIPTIONS = {
    "naive": "v1 - context + question, no rules",
    "cited": "v2 - adds citation requirement",
    "zero_shot": "v3 - citations + strict 'I don't know' rule (final)",
    "few_shot": "v3 + 3 worked examples (incl. a refusal)",
    "chain_of_thought": "v3 + step-by-step reasoning before the answer",
    "tree_of_thought": "3 reasoning branches + judge selects best-supported answer",
}
