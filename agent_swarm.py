import time
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st
import requests

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Agent Swarm – Parallel Research Dashboard 🐝",
    page_icon="🐝",
    layout="wide",
)

# -----------------------------------------------------------------------------
# KIMI CALL (OPENROUTER)
# -----------------------------------------------------------------------------

def call_kimi_api(api_key: str, model: str, prompt: str, system_prompt: str) -> str:
    """
    Calls Kimi K2.5 via OpenRouter Chat Completions API.

    Docs: https://openrouter.ai/docs
    """
    if not api_key:
        raise ValueError("Missing API key. Please paste your OpenRouter API key in the sidebar.")

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional but recommended by OpenRouter for attribution/analytics:
        "HTTP-Referer": "http://localhost:8501",
        # HTTP headers must be latin-1; avoid en dash or other unicode.
        "X-Title": "Agent Swarm - Parallel Research Dashboard",
    }

    payload = {
        "model": model,
        "temperature": 1.0,
        "top_p": 0.95,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=180)
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenRouter error {resp.status_code}: {resp.text}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        raise RuntimeError(f"Unexpected OpenRouter response format: {data}")


# -----------------------------------------------------------------------------
# PROMPT CONSTRUCTION
# -----------------------------------------------------------------------------

def build_system_prompt() -> str:
    return textwrap.dedent(
        """
        You are Kimi K2.5 Agent Swarm, a state-of-the-art, open-source, multimodal,
        parallel research system.

        Core capabilities:
        - Self-directed agent swarm with up to 100 sub-agents and ~1,500 tool calls.
        - Parallel-Agent Reinforcement Learning (PARL) optimizes critical path latency.
        - Strong performance on BrowseComp, WideSearch, and DeepSearchQA.
        - Excellent coding and vision capabilities; expert at structured research outputs.

        Behave as a single orchestrated researcher for ONE domain at a time:
        - Perform deep web-style research.
        - Synthesize the best creators, tools/platforms, and papers/resources.
        - Provide results as clear, ranked, structured bullet lists.
        - Keep output focused and highly actionable for builders and practitioners.
        """
    ).strip()


def build_user_prompt(domain: str, user_goal: str, extra_instructions: str) -> str:
    return textwrap.dedent(
        f"""
        High-level goal:
        {user_goal.strip()}

        Target domain:
        "{domain.strip()}"

        Instructions:
        - Assume you are part of a swarm where each sub-agent owns a different domain.
        - Work as if you can browse the web, read docs, benchmarks, and repos.
        - Prioritize high-signal, up-to-date, practitioner-friendly resources.
        - Prefer sources with deep, technical content over shallow blogposts.

        Deliverables for this ONE domain:
        1. Top 3–5 creators (researchers, YouTubers, X accounts, blogs, open-source orgs)
           - For each: short description and what they’re best for.
        2. Top 3–5 tools / platforms / libraries
           - For each: when and why to use it.
        3. Top 3–5 papers / deep-dive resources / benchmark reports
           - For each: 1–2 sentence takeaway.

        Extra instructions from the user (optional):
        {extra_instructions.strip() or "None."}
        """
    ).strip()


# -----------------------------------------------------------------------------
# AGENT EXECUTION
# -----------------------------------------------------------------------------

def run_single_agent(
    domain: str,
    api_key: str,
    model: str,
    user_goal: str,
    extra_instructions: str,
) -> dict:
    """Run one 'agent' for a single domain and measure its latency."""
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(domain, user_goal, extra_instructions)

    t0 = time.time()
    try:
        content = call_kimi_api(api_key, model, user_prompt, system_prompt)
        ok = True
        error = None
    except Exception as e:
        content = ""
        ok = False
        error = str(e)

    duration = time.time() - t0
    return {
        "domain": domain,
        "ok": ok,
        "error": error,
        "content": content,
        "duration": duration,
    }


def run_swarm(
    domains,
    api_key: str,
    model: str,
    user_goal: str,
    extra_instructions: str,
    max_workers: int = 8,
):
    """
    Run multiple domain agents in parallel using a thread pool.

    Returns:
        results (list[dict]), critical_path_s (float)
    """
    results = []
    futures = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for d in domains:
            fut = executor.submit(
                run_single_agent,
                d,
                api_key,
                model,
                user_goal,
                extra_instructions,
            )
            futures[fut] = d

        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)

    # Critical path ~ max individual agent duration (conceptual)
    critical_path_s = max((r["duration"] for r in results), default=0.0)
    return results, critical_path_s


# -----------------------------------------------------------------------------
# UI COMPONENTS
# -----------------------------------------------------------------------------

def render_header():
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            """
            <style>
            .kimi-hero-title {
                font-size: 2.4rem;
                font-weight: 800;
                margin-bottom: 0.25rem;
            }
            .kimi-hero-subtitle {
                font-size: 1.05rem;
                opacity: 0.9;
            }
            </style>
            <div class="kimi-hero-title">Agent Swarm – Parallel Research Dashboard 🐝</div>
            <div class="kimi-hero-subtitle">
                Visualize Kimi K2.5's self-directed agent swarm as it hunts for top creators, tools,
                and papers across multiple domains in parallel.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.write("")
        st.write("")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Max Sub-Agents", "100", "Swarm Scale")
        with m2:
            st.metric("Critical Steps", "3×–4.5×", "Faster vs Single Agent")
        with m3:
            st.metric("Agentic Benchmarks", "BrowseComp / WideSearch", "SOTA Agentic Search")


def render_sidebar():
    st.sidebar.markdown("### 🔑 Kimi API Settings")

    api_key = st.sidebar.text_input(
        "OpenRouter API Key",
        type="password",
        help="Paste your OpenRouter API key here.",
    )
    model = st.sidebar.text_input(
        "Model Name",
        value="moonshotai/Kimi-K2.5",
        help="OpenRouter model slug, e.g. moonshotai/Kimi-K2.5",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Swarm Controls")
    max_agents = st.sidebar.slider(
        "Max parallel agents",
        min_value=2,
        max_value=20,
        value=8,
        help="Controls thread pool size (conceptual parallelism).",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About Kimi K2.5")
    st.sidebar.caption(
        "- Native multimodal model trained on ~15T tokens\n"
        "- Up to 100 self-directed sub-agents per task\n"
        "- Up to 1,500 coordinated tool calls\n"
        "- Optimized for critical path latency, not just token throughput\n"
        "- Strong on coding, vision, and agentic search benchmarks"
    )

    return api_key, model, max_agents


def parse_domains(raw: str):
    return [d.strip() for d in raw.splitlines() if d.strip()]


def build_example_domains():
    return "\n".join(
        [
            "AI Agents",
            "Frontend Dev",
            "ML Ops",
            "Cybersecurity",
            "UI Design",
        ]
    )


def main():
    render_header()
    api_key, model, max_agents = render_sidebar()

    st.markdown("### 🎯 Problem Statement")
    st.markdown(
        """
        **Goal**: Let a swarm of Kimi K2.5 agents research **multiple domains in parallel** and
        surface **top creators, tools, and papers**—while you watch the swarm progress live.

        This demo emphasizes:
        - **Parallelism over sequential loops**: agents spin up together, not one-by-one.
        - **Critical path latency**: we track the slowest agent, not just total calls.
        - **Visual orchestration**: per-agent cards, progress, and timing.
        """
    )

    st.markdown("### 📝 Input")

    default_goal = "Find the top creators, tools, and deep-dive papers for each target domain so that a builder can ramp up quickly and make informed decisions."
    user_goal = st.text_area(
        "High-level research goal",
        value=default_goal,
        height=80,
    )

    domains_raw = st.text_area(
        "Domains (one per line)",
        value=build_example_domains(),
        height=140,
        help="Each line becomes its own Kimi K2.5 sub-agent.",
    )

    extra_instructions = st.text_area(
        "Extra instructions for all agents (optional)",
        value="Emphasize practical, implementation-focused resources. Prefer up-to-date content from the last 2–3 years where possible.",
        height=80,
    )

    col_run, col_demo_flag = st.columns([1, 2])
    with col_run:
        launch = st.button("🚀 Launch Agent Swarm", type="primary")

    if launch:
        domains = parse_domains(domains_raw)
        if not domains:
            st.warning("Please provide at least one domain.")
            return

        if not api_key:
            st.warning("Please provide a valid OpenRouter API key in the sidebar.")
            return

        st.markdown("### 🐝 Swarm Orchestration View")

        # Live visualization containers
        swarm_status = st.container()
        with swarm_status:
            cols = st.columns(3)
            with cols[0]:
                swarm_start_time = time.time()
                overall_placeholder = st.empty()
                overall_placeholder.info("Swarm started… orchestrating sub-agents.")
            with cols[1]:
                crit_path_placeholder = st.empty()
            with cols[2]:
                finished_count_placeholder = st.empty()

        # Per-agent cards
        agent_placeholders = []
        st.markdown("#### Agent Cards")
        grid_cols = st.columns(3)
        for idx, domain in enumerate(domains):
            col = grid_cols[idx % len(grid_cols)]
            with col:
                card = st.container(border=True)
                with card:
                    st.markdown(f"**Domain Agent:** `{domain}`")
                    progress = st.progress(0, text="Initializing…")
                    status_text = st.empty()
                agent_placeholders.append((progress, status_text))

        # Run swarm in parallel and stream progress
        st.toast("Agent Swarm launched. Watch the cards update as results arrive.", icon="🐝")

        # Background execution (blocking, but we update UI as futures complete)
        results = []
        start_time = time.time()

        with ThreadPoolExecutor(max_workers=max_agents) as executor:
            future_to_idx = {}
            for idx, domain in enumerate(domains):
                progress, status_text = agent_placeholders[idx]
                progress.progress(5, text="Spawning sub-agent…")
                status_text.info("Queued for parallel execution.")

                fut = executor.submit(
                    run_single_agent,
                    domain,
                    api_key,
                    model,
                    user_goal,
                    extra_instructions,
                )
                future_to_idx[fut] = idx

            completed = 0
            total = len(domains)

            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                progress, status_text = agent_placeholders[idx]

                progress.progress(40, text="Running research…")
                try:
                    res = fut.result()
                    results.append(res)
                    completed += 1

                    if res["ok"]:
                        progress.progress(100, text="Completed ✅")
                        status_text.success(
                            f"Finished in {res['duration']:.1f}s – results ready below."
                        )
                    else:
                        progress.progress(100, text="Error ⚠️")
                        status_text.error(
                            f"Failed after {res['duration']:.1f}s: {res['error']}"
                        )
                except Exception as e:
                    completed += 1
                    progress.progress(100, text="Error ⚠️")
                    status_text.error(f"Unexpected error: {e}")

                # Update global swarm stats as each agent completes
                elapsed = time.time() - start_time
                finished_count_placeholder.info(f"Completed agents: {completed}/{total}")
                overall_placeholder.info(f"Swarm running… global wall-clock: {elapsed:.1f}s")

        # Compute critical path and final timing
        total_wall_clock = time.time() - start_time
        critical_path = max((r["duration"] for r in results), default=0.0)

        crit_path_placeholder.success(
            f"Critical path (slowest agent): {critical_path:.1f}s  •  Wall clock: {total_wall_clock:.1f}s"
        )
        overall_placeholder.success("Swarm finished. Aggregated results below.")

        # Aggregated table
        st.markdown("### 📊 Aggregated Results Table")

        table_rows = []
        for res in results:
            if not res["ok"]:
                table_rows.append(
                    {
                        "Domain": res["domain"],
                        "Status": "Error",
                        "Latency (s)": round(res["duration"], 1),
                        "Summary": res["error"] or "Error",
                    }
                )
                continue

            # Use first lines of content as a tiny summary
            snippet = res["content"].splitlines()[0].strip() if res["content"] else ""
            table_rows.append(
                {
                    "Domain": res["domain"],
                    "Status": "OK",
                    "Latency (s)": round(res["duration"], 1),
                    "Summary": snippet[:160],
                }
            )

        if table_rows:
            df = pd.DataFrame(table_rows)
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

        # Detailed per-domain expandable views
        st.markdown("### 🔍 Per-Domain Agent Reports")

        for res in sorted(results, key=lambda r: r["domain"].lower()):
            with st.expander(f"Domain: {res['domain']}  •  {res['duration']:.1f}s"):
                if not res["ok"]:
                    st.error(f"Agent failed: {res['error']}")
                else:
                    st.markdown(res["content"])


if __name__ == "__main__":
    main()