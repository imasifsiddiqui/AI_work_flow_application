"""
Multi-stage AI workflow for the AI Study Pack Generator.
Uses the Groq Python SDK and a sequential context-passing pipeline.
"""

import io
import json
import os
import re
import time


MAX_RETRIES = 3


def extract_uploaded_text(uploaded_file):
    """Extract text from TXT, Markdown, CSV, or PDF Streamlit uploads."""
    if uploaded_file is None:
        return ""

    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    raw = uploaded_file.getvalue()

    if suffix in {".txt", ".md", ".csv"}:
        return raw.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if not text.strip():
                raise ValueError(
                    "No selectable text was found in the PDF. "
                    "It may be scanned; use OCR before uploading."
                )
            return text
        except ImportError as exc:
            raise RuntimeError("PDF support is missing. Install pypdf.") from exc

    raise ValueError("Unsupported file type. Use TXT, MD, CSV, or PDF.")


def _parse_json_response(text):
    """Parse a JSON object, including responses wrapped in code fences."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The AI did not return a valid JSON object.")
        data = json.loads(cleaned[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the AI.")
    return data


def _chat_completion(client, model, system_prompt, user_prompt, json_mode=False):
    """Call Groq with bounded retries for transient API failures."""
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.35,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise ValueError("The model returned an empty response.")
            return content.strip()

        except Exception as exc:
            last_error = exc
            status_code = getattr(exc, "status_code", None)

            # Invalid credentials, requests, or model names are not transient.
            if status_code in (400, 401, 403, 404, 422):
                break

            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 * (2 ** attempt))

    raise RuntimeError(
        f"Groq request failed: {last_error}. "
        "Check the API key, model name, account limits, and network."
    )


def _json_stage(client, model, system_prompt, user_prompt, required_fields, stage):
    raw = _chat_completion(
        client, model, system_prompt, user_prompt, json_mode=True
    )
    data = _parse_json_response(raw)
    missing = [field for field in required_fields if field not in data]
    if missing:
        raise ValueError(
            f"{stage} returned incomplete data. Missing: {', '.join(missing)}"
        )
    return data


def planning_agent(client, model, context):
    """Stage 1: analyze learner input and create a learning plan."""
    system = (
        "You are an expert learning-design planner. Personalize the plan "
        "to the learner and return valid JSON only."
    )
    prompt = f"""
Learner context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Create a personalized study plan. Prioritize supplied source material when
available. Adapt vocabulary, examples and depth to the learner.

Return JSON with:
{{
  "topic": "topic title",
  "learner_profile": "short description of learner needs",
  "learning_objectives": ["objective"],
  "topic_outline": ["section"],
  "prerequisite_knowledge": ["prerequisite"],
  "recommended_study_sequence": ["step"],
  "personalization_strategy": "how the plan is personalized",
  "coverage_checklist": ["concept that must be covered"]
}}
Create 4-8 learning objectives and a clear topic outline.
"""
    return _json_stage(
        client, model, system, prompt,
        ["topic", "learning_objectives", "topic_outline",
         "recommended_study_sequence", "coverage_checklist"],
        "Planning Agent",
    )


def content_generation_agent(client, model, context, plan):
    """Stage 2: produce notes, definitions, flashcards and memory tips."""
    system = (
        "You are an expert tutor. Create clear, accurate educational content "
        "at the requested level. Return valid JSON only."
    )
    prompt = f"""
Learner context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Approved learning plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Generate instructional material aligned to every major topic-outline item.
Use supplied notes as the primary source when present. Do not invent citations.

Return JSON with:
{{
  "overview": "study overview",
  "study_notes": [
    {{"heading": "section title", "content": "explanation in Markdown"}}
  ],
  "key_terms": [
    {{"term": "term", "definition": "definition"}}
  ],
  "flashcards": [
    {{"question": "question", "answer": "answer"}}
  ],
  "memory_tips": ["revision tip"]
}}
Create at least 8 key terms and 10 useful flashcards.
"""
    data = _json_stage(
        client, model, system, prompt,
        ["overview", "study_notes", "key_terms", "flashcards"],
        "Content Generation Agent",
    )
    if not data["study_notes"] or not data["flashcards"]:
        raise ValueError("Content Generation Agent returned empty notes or flashcards.")
    return data


def assessment_agent(client, model, context, plan, content):
    """Stage 3: generate quiz and short-answer questions."""
    system = (
        "You are an assessment designer. Write unambiguous questions aligned "
        "with the supplied objectives and content. Return valid JSON only."
    )
    prompt = f"""
Learner context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Learning plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Study content:
{json.dumps(content, ensure_ascii=False, indent=2)}

Create a fair assessment based on the study content. Each MCQ must have
exactly four options and one best answer.

Return JSON with:
{{
  "quiz": [
    {{
      "question": "question",
      "options": {{"A": "option", "B": "option", "C": "option", "D": "option"}},
      "correct_answer": "A",
      "explanation": "explanation",
      "objective": "objective tested"
    }}
  ],
  "short_answer_questions": [
    {{"question": "question", "expected_answer_points": ["point"]}}
  ],
  "objective_coverage": [
    {{"objective": "objective", "assessment_evidence": "evidence"}}
  ]
}}
Create 10 MCQs and 3 short-answer questions.
"""
    data = _json_stage(
        client, model, system, prompt,
        ["quiz", "short_answer_questions", "objective_coverage"],
        "Assessment Agent",
    )
    if not data["quiz"]:
        raise ValueError("Assessment Agent returned no multiple-choice questions.")

    for index, question in enumerate(data["quiz"], start=1):
        required = ["question", "options", "correct_answer", "explanation"]
        if not all(key in question for key in required):
            raise ValueError(f"Quiz question {index} is missing required fields.")
        options = question["options"]
        if not isinstance(options, dict) or not all(
            key in options for key in ["A", "B", "C", "D"]
        ):
            raise ValueError(f"Quiz question {index} must have options A, B, C and D.")
        if question["correct_answer"] not in ["A", "B", "C", "D"]:
            raise ValueError(f"Quiz question {index} has an invalid answer key.")

    return data


def review_agent(client, model, context, plan, content, assessment):
    """Stage 4: check coverage, clarity, consistency and answer keys."""
    system = (
        "You are a rigorous educational quality reviewer. Identify real, "
        "actionable issues. Return valid JSON only."
    )
    prompt = f"""
Review the study pack using the learner context:
{json.dumps(context, ensure_ascii=False, indent=2)}

PLAN:
{json.dumps(plan, ensure_ascii=False, indent=2)}

CONTENT:
{json.dumps(content, ensure_ascii=False, indent=2)}

ASSESSMENT:
{json.dumps(assessment, ensure_ascii=False, indent=2)}

Check objective coverage, factual consistency, answer keys, ambiguous or
duplicated questions, missing definitions, clarity and learner-level fit.

Return JSON:
{{
  "overall_status": "pass or revise",
  "quality_score": 0,
  "strengths": ["strength"],
  "issues": [
    {{"severity": "high/medium/low", "location": "section", "issue": "problem"}}
  ],
  "required_changes": ["specific correction"],
  "coverage_gaps": ["gap"],
  "review_summary": "short review"
}}
Use a score from 0 to 100. Recommend revise if material errors or gaps exist.
"""
    data = _json_stage(
        client, model, system, prompt,
        ["overall_status", "quality_score", "issues",
         "required_changes", "review_summary"],
        "Review Agent",
    )
    try:
        data["quality_score"] = max(0, min(100, int(data["quality_score"])))
    except (TypeError, ValueError):
        data["quality_score"] = 0
    return data


def refinement_agent(client, model, context, plan, content, assessment, review):
    """Stage 5: apply review feedback and create the final Markdown pack."""
    system = (
        "You are a senior educational editor. Produce a polished learner-facing "
        "study pack in Markdown. Correct reviewer findings and preserve accuracy."
    )
    prompt = f"""
Learner context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Learning plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Draft content:
{json.dumps(content, ensure_ascii=False, indent=2)}

Draft assessment:
{json.dumps(assessment, ensure_ascii=False, indent=2)}

Independent review:
{json.dumps(review, ensure_ascii=False, indent=2)}

Apply the reviewer's required changes. Create the final study pack in Markdown:
1. Title and personalized study guidance
2. Study overview
3. Learning objectives
4. Organized study notes
5. Key terms and definitions
6. At least 10 flashcards in Q/A format
7. Multiple-choice quiz with four options each
8. Answer key and explanations
9. Short-answer practice and expected answer points
10. Suggested revision schedule and next steps

Do not include internal agent commentary or invented citations.
"""
    final_pack = _chat_completion(
        client, model, system, prompt, json_mode=False
    )
    if len(final_pack.strip()) < 300:
        raise ValueError("Refinement Agent returned an unexpectedly short study pack.")
    return final_pack


def run_study_workflow(client, model, learner_context, progress_callback=None):
    """
    Execute the five stages sequentially.
    Each stage receives learner context and prior-stage outputs.
    """
    shared_context = {
        "learner": learner_context,
        "workflow_version": "1.0",
        "stage_outputs": {},
    }

    def progress(label, stage):
        if progress_callback:
            progress_callback(label, stage, 5)

    try:
        progress("Planning Agent: creating the learning plan", 1)
        plan = planning_agent(client, model, shared_context)
        shared_context["stage_outputs"]["planning"] = plan

        progress("Content Generation Agent: creating learning materials", 2)
        content = content_generation_agent(
            client, model, shared_context, plan
        )
        shared_context["stage_outputs"]["content"] = content

        progress("Assessment Agent: creating practice questions", 3)
        assessment = assessment_agent(
            client, model, shared_context, plan, content
        )
        shared_context["stage_outputs"]["assessment"] = assessment

        progress("Review Agent: checking quality and alignment", 4)
        review = review_agent(
            client, model, shared_context, plan, content, assessment
        )
        shared_context["stage_outputs"]["review"] = review

        progress("Refinement Agent: producing the final study pack", 5)
        final_pack = refinement_agent(
            client, model, shared_context, plan, content, assessment, review
        )
        shared_context["stage_outputs"]["final_pack"] = final_pack

        progress("Workflow completed", 5)
        return {
            "plan": plan,
            "content": content,
            "assessment": assessment,
            "review": review,
            "final_pack": final_pack,
            "context": shared_context,
        }

    except Exception as exc:
        raise RuntimeError(
            f"Workflow stopped safely: {exc}. "
            "No incomplete result was marked as a completed study pack."
        ) from exc
