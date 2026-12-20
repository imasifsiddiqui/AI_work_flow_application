"""
AI Study Pack Generator — Streamlit application
Main entry point: streamlit run app.py

Configure GROQ_API_KEY in Streamlit secrets or as an environment variable.
"""

import os

import streamlit as st
from groq import Groq

from workflow import run_study_workflow, extract_uploaded_text


st.set_page_config(
    page_title="AI Study Pack Generator",
    page_icon="📚",
    layout="wide",
)

APP_TITLE = "AI Study Pack Generator"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_configured_api_key():
    """Read the key from environment or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


st.title("📚 AI Study Pack Generator")
st.caption(
    "A personalized five-stage AI workflow powered by Groq: "
    "plan → generate → assess → review → refine."
)

with st.sidebar:
    st.header("⚙️ AI settings")
    api_key = st.text_input(
        "Groq API key",
        value=get_configured_api_key(),
        type="password",
        help="You can also store GROQ_API_KEY in Streamlit Cloud → App settings → Secrets.",
    )
    model = st.text_input("Groq model", value=DEFAULT_MODEL)
    st.markdown(
        "[Get a Groq API key](https://console.groq.com/keys)"
    )
    st.divider()

    academic_level = st.selectbox(
        "Academic level",
        ["High school", "Undergraduate", "Postgraduate", "Professional"],
        index=1,
    )
    learning_style = st.selectbox(
        "Preferred learning style",
        [
            "Balanced",
            "Simple explanations",
            "Examples and applications",
            "Exam preparation",
            "Conceptual / in-depth",
        ],
    )
    study_time = st.selectbox(
        "Available study time",
        ["30 minutes", "1 hour", "2 hours", "Half a day", "Self-paced"],
        index=2,
    )
    depth = st.select_slider(
        "Content depth",
        options=["Concise", "Detailed", "In-depth"],
        value="Detailed",
    )

with st.form("study_pack_form"):
    st.subheader("Tell us what you want to learn")
    topic = st.text_input(
        "Topic or course",
        placeholder="Example: Human Anatomy",
    )
    goals = st.text_area(
        "Learning goals (optional)",
        placeholder="Example: Understand the cardiovascular system and prepare for an exam.",
        height=85,
    )
    pasted_notes = st.text_area(
        "Paste your class notes (optional)",
        placeholder="Paste notes, lecture text, or important material here...",
        height=170,
    )
    uploaded_file = st.file_uploader(
        "Upload study material (optional)",
        type=["txt", "md", "csv", "pdf"],
    )
    submitted = st.form_submit_button(
        "🚀 Generate my study pack",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not api_key.strip():
        st.error("Please provide your Groq API key in the sidebar.")
    elif not model.strip():
        st.error("Please enter a Groq model name.")
    elif not topic.strip() and not pasted_notes.strip() and uploaded_file is None:
        st.error("Enter a topic, paste notes, or upload a study document.")
    else:
        try:
            file_text = extract_uploaded_text(uploaded_file)
            source_material = "\n\n".join(
                text.strip()
                for text in [pasted_notes, file_text]
                if text and text.strip()
            )

            learner_context = {
                "topic": topic.strip(),
                "learning_goals": goals.strip(),
                "academic_level": academic_level,
                "learning_style": learning_style,
                "available_study_time": study_time,
                "content_depth": depth,
                "source_material": source_material[:45000],
            }

            groq_client = Groq(api_key=api_key.strip())
            progress_bar = st.progress(0, text="Preparing the AI workflow...")
            status_box = st.empty()

            def update_progress(stage_name, stage_number, total_stages):
                progress_bar.progress(
                    stage_number / total_stages,
                    text=f"Stage {stage_number}/{total_stages}: {stage_name}",
                )
                status_box.info(stage_name)

            with st.spinner("Your AI study team is working..."):
                result = run_study_workflow(
                    client=groq_client,
                    model=model.strip(),
                    learner_context=learner_context,
                    progress_callback=update_progress,
                )

            st.session_state["study_pack_result"] = result
            st.session_state["study_pack_topic"] = topic.strip() or "Study Pack"
            progress_bar.progress(1.0, text="All five stages completed.")
            status_box.success("Your study pack has been generated and reviewed.")

        except Exception as exc:
            st.error(f"Study pack generation failed: {exc}")
            st.info(
                "Check your Groq API key, model availability, account limits, "
                "uploaded file, and internet connection. Then try again."
            )

result = st.session_state.get("study_pack_result")

if result:
    st.divider()
    st.header("🎓 Your personalized study pack")

    tab_pack, tab_review, tab_plan, tab_agents = st.tabs(
        ["Final study pack", "Quality review", "Learning plan", "Agent outputs"]
    )

    with tab_pack:
        st.markdown(result["final_pack"])
        st.download_button(
            "⬇️ Download study pack (.md)",
            data=result["final_pack"],
            file_name="personalized_ai_study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with tab_review:
        review = result["review"]
        score = review.get("quality_score", "N/A")
        st.metric("AI review score", score)
        st.write("**Review status:**", review.get("overall_status", "Not specified"))
        st.write(review.get("review_summary", ""))

        st.subheader("Strengths")
        strengths = review.get("strengths", [])
        if strengths:
            for item in strengths:
                st.write(f"- {item}")
        else:
            st.write("No strengths were listed.")

        st.subheader("Issues found")
        issues = review.get("issues", [])
        if issues:
            for issue in issues:
                st.write(
                    f"- **{issue.get('severity', 'Unspecified')} — "
                    f"{issue.get('location', 'General')}:** "
                    f"{issue.get('issue', '')}"
                )
        else:
            st.success("No specific issues were reported.")

        st.subheader("Requested refinements")
        for item in review.get("required_changes", []):
            st.write(f"- {item}")

    with tab_plan:
        plan = result["plan"]
        st.subheader(plan.get("topic", "Learning plan"))
        st.write("**Personalization strategy**")
        st.write(plan.get("personalization_strategy", ""))

        st.write("**Learning objectives**")
        for item in plan.get("learning_objectives", []):
            st.write(f"- {item}")

        st.write("**Recommended study sequence**")
        for index, item in enumerate(plan.get("recommended_study_sequence", []), 1):
            st.write(f"{index}. {item}")

        st.write("**Topic outline**")
        for item in plan.get("topic_outline", []):
            st.write(f"- {item}")

    with tab_agents:
        st.write(
            "Each stage receives the learner profile and the validated outputs "
            "from the stages before it."
        )
        for label, key in [
            ("Planning Agent", "plan"),
            ("Content Generation Agent", "content"),
            ("Assessment Agent", "assessment"),
            ("Review Agent", "review"),
        ]:
            with st.expander(label):
                st.json(result[key])

st.divider()
st.caption(
    "AI-generated learning material may contain errors. Verify important facts "
    "against your course materials and instructor guidance."
)
