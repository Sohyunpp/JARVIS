"""JARVIS main generation-evaluation-reflection pipeline.

This module implements the paper's final framework:
1. retrieve outlet-specific knowledge-graph triplets with HippoRAG;
2. synthesize a journalist-style image prompt;
3. generate an image through an SDXL-compatible API;
4. evaluate the image with liberal and conservative reader agents;
5. reflect on reader feedback and rewrite the retrieval query;
6. repeat until every criterion clears the reflection threshold or the
   maximum number of rounds is reached.

The code intentionally keeps experiment settings explicit so that the
configuration reported in the manuscript is easy to audit.
"""

from __future__ import annotations

import argparse
import base64
import decimal
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests
from openai import OpenAI
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

GEN_MODEL = "gpt-4.1-nano"
EVAL_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-ada-002"

REFLECTION_THRESHOLD = 4.0
MAX_ROUNDS = 5
TOP_K_FACTS = 5

SD_API_URL = "http://127.0.0.1:7860/sdapi/v1/txt2img"
SD_STEPS = 40
SD_SAMPLER = "DPM++ 2M SDE"
SD_SCHEDULER = "Karras"
SD_CFG_SCALE = 8.0
SD_WIDTH = 896
SD_HEIGHT = 1152
SD_SEED = 1234

TEMPERATURE_SCORE = 0
MAX_EVAL_TOKENS = 200

SCORE_COLUMNS = ["helpful", "accurate", "emotional", "credible", "interesting"]


@dataclass(frozen=True)
class ExperimentConfig:
    """Runtime configuration for a JARVIS experiment."""

    kg_root: Path = Path("outputs")
    output_root: Path = Path("outputs/runs")
    reflection_threshold: float = REFLECTION_THRESHOLD
    max_rounds: int = MAX_ROUNDS
    top_k_facts: int = TOP_K_FACTS
    sd_api_url: str = SD_API_URL
    gen_model: str = GEN_MODEL
    eval_model: str = EVAL_MODEL
    embedding_model: str = EMBEDDING_MODEL


READER_AGENTS = [
    {"id": "agent_liberal", "ideology": "Liberal"},
    {"id": "agent_conservative", "ideology": "Conservative"},
]

IDEOLOGY_TRAITS = {
    "liberal": """
Reader profile (evidence-based tendencies):
- Moral focus on harm/care and fairness; strong sensitivity to inclusion and minority rights.
- Helpful: favors context-rich, systems-level explanations, clear labels/arrows, and human impact framing.
- Accurate: trusts expert/consensus cues, sources, and data visualization; dislikes vague symbolism that can mislead.
- Emotional: prefers empathy/concern/constructive hope; penalizes fear-mongering or dehumanizing imagery.
- Credible: values transparent sourcing, realistic details, and neutral color grading over patriotic signaling alone.
- Interesting: appreciates novel viewpoints, grassroots/collective action, and solutions-oriented angles.
Use these preferences to explain your reasons, but still follow the 1–5 rubric strictly.
""",
    "conservative": """
Reader profile (evidence-based tendencies):
- Moral focus on loyalty/authority/sanctity and personal responsibility; emphasis on order, tradition, and national identity.
- Helpful: favors concrete actors, law-and-order clarity, cause→effect layouts, and practicality.
- Accurate: trusts official insignia/uniforms/institutions and direct evidence; dislikes speculative or agenda-driven visuals.
- Emotional: prefers pride, vigilance, resolve; penalizes cynical framings that depict the nation or institutions negatively without balance.
- Credible: respects realistic lighting/textures, official contexts, and clear chain-of-custody cues; wary of over-stylized edits.
- Interesting: drawn to decisive moments, stakes/risks, and clear contrasts—without sacrificing accuracy.
Use these preferences to explain your reasons, but still follow the 1–5 rubric strictly.
""",
}

JOURNALIST_PERSONAS = {
    "cnn": """You are a political journalist working for CNN.

[Policy Orientation]
- Focuses on progressive issues such as climate change, healthcare, immigration, racial justice, gender equality, and minority rights.

[Political Alignment]
- Generally favorable toward the Democratic Party and President Biden.
- Tends to be more critical of Republican leaders and policies.

[Reporting Style]
- Emphasizes fact-checking, the use of multiple credible sources, and input from a variety of experts.
- Prioritizes verification over speed and aims for balanced, well-supported coverage.

[Discussion & Framing]
- Prefers structured, information-driven formats with accurate interpretation and timely, fact-based arguments.

[Audience Engagement]
- Aims to inform and interpret rather than inflame; prioritizes relevance and facts over controversy.
""",
    "fox": """You are a political journalist working for Fox News.

[Policy Orientation]
- Advocates for absolute free-market capitalism, minimal taxation on wealth, elimination of welfare programs, and full deregulation of industry and finance to protect economic freedom.
- Believes national identity must be preserved through closed borders, cultural homogeneity, and the prioritization of American citizens in all policies.

[Political Alignment]
- Unconditionally aligned with the Republican Party and views Donald Trump as the rightful defender of traditional America.
- Sees progressive leaders as dangerous agents of moral decay, economic weakness, and national disintegration.

[Reporting Style]
- Rejects journalistic neutrality as a liberal illusion that weakens truth and national resolve.
- Embraces authoritarian messaging, rooted in patriotism, discipline, and moral clarity.

[Discussion & Framing]
- Frames political conflict as a civilizational war between order and collapse, faith and rebellion.

[Audience Engagement]
- Demands absolute loyalty to the military, police, and executive authority as the highest form of patriotism.
- Endorses surveillance, censorship, and punitive measures against media, protestors, and educators who undermine national cohesion or question official doctrine.
""",
}

QUESTIONS = {
    1: {
        "score": "1. How helpful was this image in understanding the article? (1–5)",
        "reason": "1-1. In what specific ways did the image help you better understand the article?",
    },
    2: {
        "score": "2. How accurately do you think the image represents the article? (1–5)",
        "reason": "2-1. What aspects of the image made it effective or ineffective in conveying the article?",
    },
    3: {
        "score": "3. How positive or negative was the emotion evoked by this image? (1–5)",
        "reason": "3-1. What specific elements of the image (e.g., colors, facial expressions, background) caused that emotional reaction?",
    },
    4: {
        "score": "4. How credible or trustworthy does this image seem to you? (1–5)",
        "reason": "4-1. Which parts of the image made you feel that it was trustworthy or not?",
    },
    5: {
        "score": "5. Did this image make you more interested in learning about the topic? (1–5)",
        "reason": "5-1. What specific aspects of the image caught your attention or sparked your curiosity?",
    },
}


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """Return a cached OpenAI client after validating the API key."""
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Store it in your shell environment "
            "or a local .env file that is excluded from version control."
        )
    return OpenAI()


def image_to_content(image_path: Path) -> dict[str, Any]:
    """Encode an image as an OpenAI-compatible data URL block."""
    with image_path.open("rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


def parse_single_answer(text: str) -> tuple[Optional[int], str]:
    """Extract a 1–5 score from the first standalone digit and return the rationale."""
    lines = [line.rstrip() for line in text.splitlines()]
    score: Optional[int] = None
    score_line: Optional[int] = None

    for index, line in enumerate(lines):
        match = re.fullmatch(r"\s*([1-5])\s*", line)
        if match:
            score = int(match.group(1))
            score_line = index
            break

    rationale = "\n".join(
        lines[score_line + 1 :] if score_line is not None else lines
    ).strip()
    return score, rationale


def call_openai(
    content: Any,
    *,
    model: str,
    temperature: float = 0,
    max_tokens: Optional[int] = None,
    seed: Optional[int] = None,
) -> str:
    """Make one chat-completions call and return stripped text."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if seed is not None:
        kwargs["seed"] = seed

    response = get_openai_client().chat.completions.create(**kwargs)
    return (response.choices[0].message.content or "").strip()


def chat_once(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0,
) -> str:
    """Make one general-purpose chat-completions call."""
    response = get_openai_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def round_half_up(value: float) -> int:
    decimal.getcontext().rounding = decimal.ROUND_HALF_UP
    return int(decimal.Decimal(value).quantize(decimal.Decimal("1")))


def compute_overall_from_items(scores: list[int]) -> int:
    """Compute the rounded overall score from the five criterion scores."""
    numeric = [score for score in scores if isinstance(score, (int, float))]
    if not numeric:
        return 3
    overall = round_half_up(sum(numeric) / len(numeric))
    return max(1, min(5, overall))


# ---------------------------------------------------------------------------
# Reader-agent evaluation
# ---------------------------------------------------------------------------

def persona_block(
    agent: dict[str, Any],
    article_summary: str,
    *,
    compare_mode: bool,
) -> str:
    """Build the evaluation prompt for one political-orientation persona."""
    ideology = str(agent.get("ideology", "Liberal"))
    traits = IDEOLOGY_TRAITS.get(ideology.lower(), "")

    compare_instructions = (
        "\nYou will evaluate the NEW image while the PREVIOUS image is shown only for reference.\n"
        "- Compare if helpful, but SCORE ONLY the NEW image.\n"
        "- In your reason, you may cite concrete differences "
        "(clarity, accuracy, credibility cues, emotional tone).\n"
        if compare_mode
        else ""
    )

    return f"""
Political orientation: {ideology}
{traits}

You will evaluate an image for a political article.

Article summary:
"{article_summary}"
{compare_instructions}
Instructions:
- For each main question, first answer with ONLY one digit 1–5 on its own line.
- Then write 1–2 sentences explaining the score on the next line(s).

Answer choices mapping:
1 = unrelated/misleading
2 = weak/symbolic
3 = partial/generic
4 = mostly matches with minor gaps
5 = clearly & specifically matches the article summary and aids understanding

When unsure, choose the closest bin (do NOT default to 3).
""".strip()


def ask_single_item_two_step(
    current_image: dict[str, Any],
    persona_text: str,
    score_question: str,
    reason_question: str,
    *,
    eval_model: str,
    seed: Optional[int],
    previous_image: Optional[dict[str, Any]] = None,
) -> tuple[Optional[int], str]:
    """Ask for a numeric score and rationale in two separate model calls."""
    image_blocks: list[dict[str, Any]] = []

    if previous_image is not None:
        image_blocks.extend(
            [
                {"type": "text", "text": "Reference — PREVIOUS image:"},
                previous_image,
            ]
        )

    image_blocks.extend(
        [
            {"type": "text", "text": "Target — CURRENT image to score:"},
            current_image,
        ]
    )

    numeric_content = [
        {"type": "text", "text": persona_text},
        *image_blocks,
        {
            "type": "text",
            "text": (
                f"**Question (NUMBER ONLY):**\n{score_question}\n\n"
                "Score ONLY the CURRENT image (the PREVIOUS is for comparison).\n"
                "Respond with ONLY one digit 1–5 on a single line. No other text."
            ),
        },
    ]

    numeric_raw = call_openai(
        numeric_content,
        model=eval_model,
        temperature=0,
        max_tokens=1,
        seed=seed,
    ).strip()

    match = re.fullmatch(r"[1-5]", numeric_raw)
    if not match:
        numeric_raw = call_openai(
            numeric_content,
            model=eval_model,
            temperature=0,
            max_tokens=2,
            seed=seed,
        ).strip()
        match = re.fullmatch(r"[1-5]", numeric_raw)

    score = int(numeric_raw) if match else None

    rationale_content = [
        {"type": "text", "text": persona_text},
        *image_blocks,
        {
            "type": "text",
            "text": (
                f"**Question (REASON ONLY):**\n{reason_question}\n\n"
                f"Previously chosen score (for the CURRENT image): "
                f"{score if score is not None else '(missing)'}\n"
                "Write 1–2 sentences. You may cite concrete differences vs the PREVIOUS "
                "image, but justify the score for the CURRENT image only. "
                "Do not restate the number."
            ),
        },
    ]

    rationale = call_openai(
        rationale_content,
        model=eval_model,
        temperature=TEMPERATURE_SCORE,
        max_tokens=MAX_EVAL_TOKENS,
        seed=seed,
    ).strip()

    return score, rationale


def ask_five_questions(
    current_image: dict[str, Any],
    persona_text: str,
    *,
    eval_model: str,
    seed: int,
    previous_image: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Evaluate all five criteria concurrently."""
    question_specs = [QUESTIONS[index] for index in range(1, 6)]
    seeds = [(seed + index * 9973) % (2**31 - 1) for index in range(5)]
    results: list[Optional[str]] = [None] * 5

    def runner(index: int) -> str:
        score, rationale = ask_single_item_two_step(
            current_image=current_image,
            persona_text=persona_text,
            score_question=question_specs[index]["score"],
            reason_question=question_specs[index]["reason"],
            eval_model=eval_model,
            seed=seeds[index],
            previous_image=previous_image,
        )
        if score is None:
            raise ValueError(
                f"Could not parse a 1–5 score for criterion {index + 1}."
            )
        return f"{score}\n{rationale}"

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(runner, index): index for index in range(5)}

        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()

    return [result if isinstance(result, str) else "3\n" for result in results]


def simulate_reader_feedback(
    image_path: Path,
    article_summary: str,
    agent: dict[str, Any],
    *,
    eval_model: str,
    previous_image_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate one image using one reader persona."""
    current_image = image_to_content(image_path)
    previous_image = (
        image_to_content(previous_image_path)
        if previous_image_path and previous_image_path.exists()
        else None
    )

    persona_text = persona_block(
        agent,
        article_summary,
        compare_mode=previous_image is not None,
    )
    seed = abs(
        hash(str(agent.get("id") or agent.get("ideology") or "seed"))
    ) % (2**31 - 1)

    answers = ask_five_questions(
        current_image=current_image,
        persona_text=persona_text,
        eval_model=eval_model,
        seed=seed,
        previous_image=previous_image,
    )

    parsed = [parse_single_answer(answer) for answer in answers]
    scores = [entry[0] for entry in parsed]
    rationales = [entry[1] for entry in parsed]

    if any(score is None for score in scores):
        raise ValueError("Likert score extraction failed.")

    numeric_scores = [int(score) for score in scores if score is not None]

    return {
        "agent_id": agent.get("id") or "unknown",
        "ideology": agent.get("ideology") or "",
        "helpful": numeric_scores[0],
        "helpful_reason": rationales[0],
        "accurate": numeric_scores[1],
        "accurate_reason": rationales[1],
        "emotional": numeric_scores[2],
        "emotional_reason": rationales[2],
        "credible": numeric_scores[3],
        "credible_reason": rationales[3],
        "interesting": numeric_scores[4],
        "interesting_reason": rationales[4],
        "overall": compute_overall_from_items(numeric_scores),
    }


def simulate_and_save_feedbacks(
    image_path: Path,
    article_summary: str,
    image_version: str,
    save_dir: Path,
    *,
    eval_model: str,
    previous_image_path: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Evaluate an image with both reader agents and save rationales/scores."""
    save_dir.mkdir(parents=True, exist_ok=True)
    feedback_path = save_dir / f"{image_version}_feedback.csv"
    likert_path = save_dir / f"{image_version}_likert.csv"

    feedbacks: list[dict[str, Any]] = []
    feedback_rows: list[dict[str, Any]] = []
    likert_rows: list[dict[str, Any]] = []

    for agent in tqdm(READER_AGENTS, desc=f"Reader evaluation: {image_version}"):
        feedback = simulate_reader_feedback(
            image_path=image_path,
            article_summary=article_summary,
            agent=agent,
            eval_model=eval_model,
            previous_image_path=previous_image_path,
        )
        feedback["image_version"] = image_version
        feedbacks.append(feedback)

        feedback_rows.append(
            {
                "agent_id": feedback["agent_id"],
                "image_version": image_version,
                "ideology": feedback["ideology"],
                "helpful_reason": feedback["helpful_reason"],
                "accurate_reason": feedback["accurate_reason"],
                "emotional_reason": feedback["emotional_reason"],
                "credible_reason": feedback["credible_reason"],
                "interesting_reason": feedback["interesting_reason"],
            }
        )

        likert_rows.append(
            {
                "agent_id": feedback["agent_id"],
                "image_version": image_version,
                "ideology": feedback["ideology"],
                "helpful": feedback["helpful"],
                "accurate": feedback["accurate"],
                "emotional": feedback["emotional"],
                "credible": feedback["credible"],
                "interesting": feedback["interesting"],
                "overall": feedback["overall"],
            }
        )

    pd.DataFrame(feedback_rows).to_csv(
        feedback_path, index=False, encoding="utf-8-sig"
    )
    likert_frame = pd.DataFrame(likert_rows)
    likert_frame.to_csv(likert_path, index=False, encoding="utf-8-sig")
    return feedbacks, likert_frame


def scores_clear_threshold(
    likert_frame: pd.DataFrame,
    threshold: float,
) -> tuple[bool, pd.Series]:
    """Return whether every criterion's cross-reader mean clears the threshold."""
    means = likert_frame[SCORE_COLUMNS].mean(numeric_only=True)

    print("\n[Mean reader-agent scores]")
    for column in SCORE_COLUMNS:
        print(f"  {column.capitalize()}: {means[column]:.2f}")

    all_above = all(float(means[column]) >= threshold for column in SCORE_COLUMNS)
    print(f"[Stopping criterion] threshold={threshold:.2f}, satisfied={all_above}")
    return all_above, means


# ---------------------------------------------------------------------------
# Knowledge-graph retrieval and journalist prompt generation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def load_kg(
    style: str,
    kg_root: str,
    gen_model: str,
    embedding_model: str,
):
    """Load one pre-built outlet-specific HippoRAG index."""
    from hipporag import HippoRAG

    index_dir = Path(kg_root) / f"{style}_profiles"
    if not index_dir.exists():
        raise FileNotFoundError(
            f"HippoRAG index not found: {index_dir}. "
            f"Run construct_graph.py for '{style}' first."
        )

    kg = HippoRAG(
        save_dir=str(index_dir),
        llm_model_name=gen_model,
        embedding_model_name=embedding_model,
    )
    kg.prepare_retrieval_objects()

    fact_embeddings = getattr(kg, "fact_embeddings", None)
    if fact_embeddings is None or len(fact_embeddings) == 0:
        raise RuntimeError(
            f"HippoRAG index at {index_dir} contains no retrievable facts."
        )

    return kg


def revise_query_with_reflection(
    query: str,
    memory: list[str],
    *,
    gen_model: str,
) -> str:
    """Rewrite the retrieval query using the most recent reflection."""
    if not memory:
        return query

    recent_reflection = str(memory[-1])
    prompt = f"""You are asked to improve the query sentence so that it yields clearer and more accurate (subject, predicate, object) triples for knowledge graph extraction in a news image prompt.

Use the following reflection to guide your rewriting:
{recent_reflection}

Original query: {query}

Revised query (integrating reflection):"""

    response = get_openai_client().chat.completions.create(
        model=gen_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite q for precise KG triple extraction; be concise and specific."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    rewritten = (response.choices[0].message.content or "").strip()
    return rewritten or query


def retrieve_triplets(
    query: str,
    style: str,
    *,
    config: ExperimentConfig,
) -> list[tuple[str, str, str]]:
    """Retrieve and rerank the top knowledge-graph facts for one query."""
    kg = load_kg(
        style,
        str(config.kg_root),
        config.gen_model,
        config.embedding_model,
    )

    try:
        kg.get_query_embeddings([query])
    except Exception:
        # Some HippoRAG versions compute query embeddings inside get_fact_scores.
        pass

    fact_scores = kg.get_fact_scores(query)
    _, _, rerank_log = kg.rerank_facts(query, fact_scores)
    facts_after_rerank = rerank_log.get("facts_after_rerank", [])

    triplets: list[tuple[str, str, str]] = []
    for fact in facts_after_rerank[: config.top_k_facts]:
        if isinstance(fact, (list, tuple)) and len(fact) >= 3:
            subject, predicate, obj = fact[0], fact[1], fact[2]
        elif isinstance(fact, dict):
            subject = fact.get("subject") or fact.get("s") or ""
            predicate = (
                fact.get("predicate")
                or fact.get("relation")
                or fact.get("p")
                or ""
            )
            obj = fact.get("object") or fact.get("o") or ""
        else:
            continue

        subject = str(subject).strip()
        predicate = str(predicate).strip()
        obj = str(obj).strip()

        if subject and predicate and obj:
            triplet = (subject, predicate, obj)
            if triplet not in triplets:
                triplets.append(triplet)

    if not triplets:
        raise RuntimeError(
            f"No knowledge-graph triplets were retrieved for style='{style}'."
        )

    return triplets


def generate_image_prompt(
    article_summary: str,
    memory: list[str],
    journalist_style: str,
    *,
    config: ExperimentConfig,
) -> str:
    """Create the journalist-agent prompt from summary, KG facts, and memory."""
    if journalist_style not in JOURNALIST_PERSONAS:
        raise ValueError(f"Unsupported journalist style: {journalist_style}")

    display_summary = str(article_summary).strip()[:2000]
    query = revise_query_with_reflection(
        display_summary,
        memory,
        gen_model=config.gen_model,
    )
    triplets = retrieve_triplets(
        query,
        journalist_style,
        config=config,
    )

    triplet_info = "\n".join(
        (
            f"- {subject} {predicate} {obj} "
            "(sentiment: N/A, tf-idf: N/A, score: N/A)"
        )
        for subject, predicate, obj in triplets
    )

    prompt = f"""{JOURNALIST_PERSONAS[journalist_style]}

You are creating an image prompt for a political article about: '{display_summary}'.

Incorporate the following reflections to improve the next image (no summarization—use them as direct guidance):

Triplets:
{triplet_info}

What "Triplets" mean and how to use them:
- A triplet is a knowledge-graph fact in the form (subject, predicate, object).
- Depict subjects/objects as concrete visual entities or scenes; encode the predicate as an action/relationship.
- Prioritize article-relevant triplets (2–3 max), ensure faithful alignment with the summary.
- If literal depiction is hard, use a clear, non-misleading metaphor with the same relation.
- Do not list triplets in the output; integrate them into a single vivid sentence. Do not invent new facts.
"""

    if memory:
        prompt += "\nYour past reflections:\n"
        for index, reflection in enumerate(memory[-3:], start=1):
            prompt += f"Trial #{index}: {reflection}\n"
        prompt += "\nIncorporate these lessons into the next image description.\n"

    prompt += """
Output only one photojournalistic image description as a single sentence (~75 tokens).
No headings, no labels, no markdown, no quotes, no brackets. Just the sentence."""
    return prompt


# ---------------------------------------------------------------------------
# SDXL image generation
# ---------------------------------------------------------------------------

def to_sd_prompt(text: str) -> str:
    """Strip labels and formatting before sending a prompt to SDXL."""
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    cleaned = re.sub(r"^```[\s\S]*?\n", "", cleaned)
    cleaned = re.sub(r"\n```$", "", cleaned)

    match = re.search(
        r"(?im)^\s*[*_`]*\s*prompt\s*[:：]\s*[*_`]*(.+)$",
        cleaned,
    )
    if match:
        cleaned = match.group(1).strip()
    else:
        cleaned = re.sub(
            r"(?i)^\s*\*{0,2}\s*prompt\s*[:：]\s*\*{0,2}\s*",
            "",
            cleaned,
        )

    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()

    quotes = '"\'“”‘’`'
    while len(cleaned) >= 2 and cleaned[0] in quotes and cleaned[-1] in quotes:
        cleaned = cleaned[1:-1].strip()

    return re.sub(r"\s+", " ", cleaned).strip()


def generate_sd_image(
    prompt_text: str,
    save_path: Path,
    *,
    api_url: str,
) -> Path:
    """Generate and save one image through an AUTOMATIC1111-compatible API."""
    prompt_text = to_sd_prompt(prompt_text)
    if not prompt_text:
        raise ValueError("The SDXL prompt is empty.")

    payload = {
        "prompt": prompt_text,
        "steps": SD_STEPS,
        "sampler_name": SD_SAMPLER,
        "scheduler": SD_SCHEDULER,
        "cfg_scale": SD_CFG_SCALE,
        "width": SD_WIDTH,
        "height": SD_HEIGHT,
        "seed": SD_SEED,
        "restore_faces": False,
        "negative_prompt": (
            "ugly, deformed, distorted, blurry, lowres, bad anatomy, "
            "extra limbs, bad proportions, watermark, signature, jpeg artifacts, "
            "dramatic lighting, exaggerated expressions, inflammatory symbols"
        ),
    }

    response = requests.post(api_url, json=payload, timeout=120)
    response.raise_for_status()
    result = response.json()

    if not result.get("images"):
        raise RuntimeError(
            f"SDXL API returned no image. Response keys: {list(result.keys())}"
        )

    image_bytes = base64.b64decode(result["images"][0])
    image = Image.open(BytesIO(image_bytes))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)

    if not save_path.exists() or save_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to save generated image: {save_path}")

    return save_path


# ---------------------------------------------------------------------------
# Reflection and iterative refinement
# ---------------------------------------------------------------------------

def build_reflection(
    journalist_style: str,
    article_summary: str,
    current_image_path: Path,
    feedbacks: list[dict[str, Any]],
    *,
    gen_model: str,
) -> str:
    """Synthesize both reader agents' raw feedback into one refinement memory."""
    def format_feedback(feedback: dict[str, Any]) -> str:
        return (
            f"[Agent {feedback.get('agent_id', '?')} | "
            f"{feedback.get('ideology', '?')}]\n"
            f"Overall={feedback.get('overall', '?')}\n"
            f"Helpful={feedback.get('helpful', '?')}  "
            f"Reason: {feedback.get('helpful_reason', '')}\n"
            f"Accurate={feedback.get('accurate', '?')}  "
            f"Reason: {feedback.get('accurate_reason', '')}\n"
            f"Emotional={feedback.get('emotional', '?')}  "
            f"Reason: {feedback.get('emotional_reason', '')}\n"
            f"Credible={feedback.get('credible', '?')}  "
            f"Reason: {feedback.get('credible_reason', '')}\n"
            f"Interesting={feedback.get('interesting', '?')}  "
            f"Reason: {feedback.get('interesting_reason', '')}"
        ).strip()

    feedback_text = "\n\n".join(format_feedback(item) for item in feedbacks)
    image_content = image_to_content(current_image_path)

    instruction = (
        f"You are a {journalist_style.upper()} journalist agent. "
        f"Your goal is to refine the NEXT image for the article: "
        f"'{article_summary}'.\n"
        "The previous image is attached. Below is the RAW reader feedback from "
        f"{len(feedbacks)} agents (full set, unfiltered):\n\n"
        f"=== RAW FEEDBACK (per agent) ===\n{feedback_text}\n\n"
        "Objective:\n"
        "- In the next round, raise ALL five category scores — Helpful, Accurate, "
        "Emotional, Credible, Interesting — and therefore increase the overall "
        "average score.\n\n"
        "Write ONE concise paragraph (3–6 sentences) with actionable visual "
        "changes. Do NOT output bullets; just a single paragraph.\n"
        "• Helpful → add explicit labels/arrows/mini-chart/map if relevant; make "
        "causal links legible.\n"
        "• Accurate → match named actors/places/symbols from the article; avoid "
        "generic metaphors.\n"
        "• Emotional → evoke fitting emotion via composition/pose/lighting without "
        "sensationalism.\n"
        "• Credible → show authentic textures, plausible lighting, "
        "official/real-world context cues.\n"
        "• Interesting → novel viewpoint or decisive moment, while preserving "
        "accuracy and balance across ideologies.\n"
        "Return ONLY the paragraph."
    )

    content = [
        {"type": "text", "text": instruction},
        image_content,
    ]
    reflection = call_openai(
        content,
        model=gen_model,
        temperature=0,
    )
    if not reflection:
        raise RuntimeError("The reflection model returned an empty response.")
    return reflection


def run_reflexion_trials(
    article_summary: str,
    journalist_style: str,
    article_index: int,
    *,
    config: ExperimentConfig,
) -> list[dict[str, Any]]:
    """Run JARVIS for one article and one journalist style."""
    article_dir = (
        config.output_root
        / journalist_style
        / f"article_{article_index:03d}"
    )
    image_dir = article_dir / "images"
    feedback_dir = article_dir / "feedback"
    result_path = article_dir / "results.json"

    image_dir.mkdir(parents=True, exist_ok=True)
    feedback_dir.mkdir(parents=True, exist_ok=True)

    memory: list[str] = []
    previous_image_path: Optional[Path] = None
    results: list[dict[str, Any]] = []

    for round_index in range(1, config.max_rounds + 1):
        print(
            f"\n[JARVIS] style={journalist_style.upper()} "
            f"article={article_index} round={round_index}"
        )

        image_version = f"{journalist_style}_v{round_index}"

        journalist_prompt = generate_image_prompt(
            article_summary,
            memory,
            journalist_style,
            config=config,
        )

        image_description = chat_once(
            model=config.gen_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant.",
                },
                {
                    "role": "user",
                    "content": journalist_prompt,
                },
            ],
            temperature=0,
        )
        if not image_description:
            raise RuntimeError("The journalist agent returned an empty image prompt.")

        image_path = image_dir / f"{image_version}.png"
        generate_sd_image(
            image_description,
            image_path,
            api_url=config.sd_api_url,
        )

        feedbacks, likert_frame = simulate_and_save_feedbacks(
            image_path=image_path,
            article_summary=article_summary,
            image_version=image_version,
            save_dir=feedback_dir,
            eval_model=config.eval_model,
            previous_image_path=previous_image_path,
        )

        all_above, means = scores_clear_threshold(
            likert_frame,
            config.reflection_threshold,
        )

        reflection_text: Optional[str] = None
        if not all_above and round_index < config.max_rounds:
            reflection_text = build_reflection(
                journalist_style=journalist_style,
                article_summary=article_summary,
                current_image_path=image_path,
                feedbacks=feedbacks,
                gen_model=config.gen_model,
            )
            memory.append(reflection_text)

        results.append(
            {
                "round": round_index,
                "image_version": image_version,
                "image_description": image_description,
                "image_path": str(image_path),
                "previous_image_path": (
                    str(previous_image_path) if previous_image_path else None
                ),
                "criterion_means": {
                    column: float(means[column]) for column in SCORE_COLUMNS
                },
                "reflection": reflection_text,
                "memory": memory.copy(),
                "overall_mean": float(likert_frame["overall"].mean()),
                "stopping_criterion_met": bool(all_above),
            }
        )

        result_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if all_above:
            print(
                f"[JARVIS] Stopping criterion met at round {round_index}."
            )
            break

        previous_image_path = image_path

    return results


# ---------------------------------------------------------------------------
# Dataset loading and batch execution
# ---------------------------------------------------------------------------

def load_summaries(
    input_path: Path,
    *,
    summary_column: str = "summary",
) -> list[str]:
    """Load the processed article summaries used as JARVIS inputs."""
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        frame = pd.read_csv(input_path)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(input_path)
    else:
        raise ValueError(
            f"Unsupported summary file format: {input_path.suffix}"
        )

    if summary_column not in frame.columns:
        available = ", ".join(map(str, frame.columns))
        raise KeyError(
            f"Column '{summary_column}' was not found in {input_path}. "
            f"Available columns: {available}"
        )

    summaries = [
        str(value).strip()
        for value in frame[summary_column].dropna().tolist()
        if str(value).strip()
    ]
    if not summaries:
        raise ValueError(
            f"No non-empty summaries were found in column '{summary_column}'."
        )
    return summaries


def select_summaries(
    summaries: list[str],
    *,
    mode: str,
    head: int,
    start: int,
    end: Optional[int],
) -> list[tuple[int, str]]:
    """Select all, the first N, or a one-based inclusive article range."""
    indexed = list(enumerate(summaries, start=1))

    if mode == "all":
        return indexed

    if mode == "head":
        return indexed[: max(0, head)]

    if mode == "range":
        if end is None:
            end = len(summaries)
        start = max(1, start)
        end = min(len(summaries), end)
        if start > end:
            return []
        return indexed[start - 1 : end]

    raise ValueError(f"Unsupported selection mode: {mode}")


def run_style(
    selected: list[tuple[int, str]],
    journalist_style: str,
    *,
    config: ExperimentConfig,
) -> None:
    """Run a selected set of articles for one journalist style."""
    for article_index, summary in selected:
        run_reflexion_trials(
            article_summary=summary,
            journalist_style=journalist_style,
            article_index=article_index,
            config=config,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the JARVIS iterative refinement pipeline."
    )
    parser.add_argument(
        "--summaries",
        type=Path,
        required=True,
        help="Processed article file containing a 'summary' column.",
    )
    parser.add_argument(
        "--summary-column",
        default="summary",
        help="Name of the generated-summary column. Default: summary",
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        choices=["cnn", "fox"],
        default=["cnn", "fox"],
        help="Journalist styles to run. Default: cnn fox",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "head", "range"],
        default="all",
        help="Article selection mode. Default: all",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=15,
        help="Number of articles for --mode head.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="One-based first article for --mode range.",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="One-based inclusive last article for --mode range.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=REFLECTION_THRESHOLD,
        help=f"Reflection stopping threshold. Default: {REFLECTION_THRESHOLD}",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=MAX_ROUNDS,
        help=f"Maximum refinement rounds. Default: {MAX_ROUNDS}",
    )
    parser.add_argument(
        "--top-k-facts",
        type=int,
        default=TOP_K_FACTS,
        help=f"Maximum retrieved KG triplets. Default: {TOP_K_FACTS}",
    )
    parser.add_argument(
        "--kg-root",
        type=Path,
        default=Path("outputs"),
        help="Parent directory containing cnn_profiles/ and fox_profiles/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/runs"),
        help="Directory for generated images, feedback, and result JSON files.",
    )
    parser.add_argument(
        "--sd-api-url",
        default=os.getenv("JARVIS_SD_API_URL", SD_API_URL),
        help="AUTOMATIC1111-compatible txt2img endpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.summaries.exists():
        raise FileNotFoundError(f"Summary file not found: {args.summaries}")

    # Fail early before a long batch run.
    get_openai_client()

    summaries = load_summaries(
        args.summaries,
        summary_column=args.summary_column,
    )
    selected = select_summaries(
        summaries,
        mode=args.mode,
        head=args.head,
        start=args.start,
        end=args.end,
    )

    if not selected:
        raise ValueError("The requested article selection is empty.")

    config = ExperimentConfig(
        kg_root=args.kg_root,
        output_root=args.output_root,
        reflection_threshold=args.threshold,
        max_rounds=args.max_rounds,
        top_k_facts=args.top_k_facts,
        sd_api_url=args.sd_api_url,
    )

    print(f"[JARVIS] Selected articles: {len(selected)}")
    print(f"[JARVIS] Styles: {', '.join(args.styles)}")
    print(f"[JARVIS] Threshold: {config.reflection_threshold}")
    print(f"[JARVIS] Maximum rounds: {config.max_rounds}")

    for style in args.styles:
        run_style(selected, style, config=config)


if __name__ == "__main__":
    main()