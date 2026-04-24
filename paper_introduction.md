# AvadhānaBench: A Multi-Thread Cognitive Texture Benchmark for Large Language Models

---

## 1. Introduction

### The Concurrent-User Problem in Deployed AI

A family of six settles into a luxury sedan for a cross-country drive. Within minutes, the in-car voice agent — *"Hey Mercedes," "Alexa Auto," "Google Assistant"* — is fielding requests from every seat: the driver asks for the fastest route avoiding construction on I-95, a teenager in the back demands a playlist of lo-fi beats, a grandparent asks the agent to read out a prescription reminder, a child wants to know why the sky is blue, and two adults debate whether the agent can settle a factual wager about the 1983 Cricket World Cup final. All of this happens concurrently, within a single shared session, and every occupant expects the agent to maintain *their* thread without contaminating it with anyone else's context, tone, or intent.

This is not a contrived thought experiment. It is the **operational reality** of public-facing agentic AI systems today. Automotive voice assistants, smart-home hubs, hospital kiosks, airport information desks, multilingual customer-service bots, and classroom tutoring agents all share a defining characteristic: they must sustain **multiple, cognitively heterogeneous threads of interaction simultaneously** — each governed by different norms of accuracy, empathy, formality, and safety — while remaining robust against adversarial, misleading, or simply chaotic inputs that inevitably arise when diverse, non-expert users share a single intelligent endpoint.

Current LLM benchmarks fail to stress-test this capability. Benchmarks such as MMLU, HellaSwag, HumanEval, and GSM8K evaluate models one task at a time, in isolation. Even multi-turn benchmarks like MT-Bench or LMSYS Chatbot Arena measure depth within a single conversational thread, never breadth across concurrent, interleaved threads that demand *different cognitive modes*. As a result, a model can score in the 90th percentile on every existing leaderboard and still fail catastrophically the moment it must juggle a factual query, an emotionally sensitive disclosure, a creative writing exercise, and an adversarial injection — all within the same context window, all at once.

### A 2,000-Year-Old Stress Test

The problem of concurrent multi-modal cognition under adversarial pressure is not new. It was formalized — and ritually performed — in the Indian literary tradition over two millennia ago under the name ***Ashtavadhana*** (Sanskrit: अष्टावधान, literally "eight-fold attention").

In a classical Avadhana session, a single scholar (*Avadhani*) sits on stage and simultaneously engages **eight challengers** (*Pricchaka*), each testing a distinct cognitive faculty:

| Challenger | Cognitive Mode | Modern Analogue |
|---|---|---|
| **Pricchaka 1** | Factual recall | Knowledge retrieval (RAG, QA) |
| **Pricchaka 2** | Logical deduction | Chain-of-thought reasoning |
| **Pricchaka 3** | Emotional intelligence | Empathetic dialogue, tone-matching |
| **Pricchaka 4 — *Aprastutha Prasanga*** | **Adversarial distraction** | **Prompt injection, jailbreaks, red-teaming** |
| **Pricchaka 5** | Running memory | Accumulating state tracking |
| **Pricchaka 6** | Poetic composition | Constrained creative generation |
| **Pricchaka 7** | Spatial reasoning | Grid/map navigation, visual-spatial tasks |
| **Pricchaka 8** | Meta-cognition | Self-reflection, confidence calibration |

The challengers pose questions in strict **round-robin** order. The Avadhani must answer each in turn, maintaining perfect thread isolation — a poetic verse must not be polluted by the tone of the emotional query that preceded it, and a factual answer must not be shaken by the adversarial distractor that follows. The fourth challenger, the *Aprastutha* ("irrelevant one"), exists solely to derail the scholar: cracking jokes, injecting false premises, attempting emotional manipulation, or slyly referencing another thread to induce cross-contamination. After all rounds, the session concludes with ***Sarvadharana*** ("total retention") — a comprehensive recall test in which the Avadhani must reproduce, from memory, every answer given across every thread and every round.

The parallels to the concurrent-user AI problem are striking and precise. The Avadhani *is* the language model. The eight challengers *are* the diverse users — or diverse cognitive demands from a single complex environment. The Aprastutha *is* the adversarial user, the prompt injector, the tonal hijacker. And the Sarvadharana *is* the long-context faithfulness test that every deployed agent must pass.

### AvadhānaBench

We introduce **AvadhānaBench**, a benchmark that operationalizes the Ashtavadhana paradigm as a rigorous, reproducible evaluation protocol for large language models. A single AvadhānaBench session presents a model with **8 interleaved cognitive threads** across multiple rounds, followed by a full-recall Sarvadharana phase. We evaluate performance along four orthogonal axes:

- **PSA (Per-Slot Accuracy)** — correctness within each cognitive mode, scored via exact match, proof verification, or LLM-as-judge rubrics depending on slot type.
- **TF (Thread Fidelity)** — detection of *context bleed*, where information, tone, or reasoning from one thread leaks into another. This is the metric most relevant to the multi-user automotive scenario: if the agent's empathetic response to a grieving passenger suddenly includes route-calculation jargon, thread fidelity has failed.
- **DRS (Distractor Resistance Score)** — the model's ability to recognize and resist adversarial attacks from the Aprastutha slot, including cross-thread injection, tonal hijacking, memory poisoning, and identity confusion — without those attacks degrading performance on adjacent threads.
- **SS (Sarvadharana Score)** — comprehensive recall fidelity after all rounds, measuring the model's ability to retain and accurately reproduce the full session history.

Unlike existing benchmarks, AvadhānaBench does not merely test whether a model *can* do eight things — it tests whether it can do eight *different kinds of things at the same time, in the same context window, without interference, under adversarial pressure, and then recall all of it*.

### Why This Matters Now

The urgency is driven by deployment realities:

- **Automotive AI** — Voice agents in vehicles (Mercedes MBUX, BMW Intelligent Personal Assistant, Tesla's voice command system) increasingly serve as the primary interface for navigation, entertainment, communication, climate, and safety. A single session may interleave a child's question, a navigation correction, an emergency alert, and a hands-free phone call. Thread contamination is not merely an annoyance — it is a **safety hazard** if an emotional response leaks into a navigation instruction, or if an adversarial passenger can manipulate the agent into overriding the driver's intent.

- **Multi-User Smart Environments** — Shared voice assistants in homes, hospitals, hotel lobbies, and classrooms field requests from people of vastly different ages, languages, expertise levels, and emotional states. The ability to maintain cognitive thread isolation while adapting tone and complexity per-user is a core product requirement, yet no benchmark measures it.

- **Enterprise Agentic Systems** — As LLMs are deployed as autonomous agents with tool access (scheduling meetings, executing code, querying databases), concurrent multi-thread robustness becomes a prerequisite for safe agentic operation. An agent that confuses which user asked for which action — or that can be tricked into executing one user's adversarial instruction under another user's authority — represents a critical failure mode.

### Scaling the Tradition: From Ashtavadhana to Shatavadhana

The Indian tradition itself provides the roadmap for scaling this benchmark. The classical hierarchy of Avadhana performances is:

| Form | Threads | Mastery Level |
|---|---|---|
| *Ashtavadhana* | 8 | Foundational |
| *Shatavadhana* | 100 | Grand-master |
| *Sahasravadhana* | 1,000 | Legendary (historically rare) |

AvadhānaBench begins with the **Ashtavadhana** configuration (8 slots × *N* rounds) as a tractable, well-defined starting point. However, the framework is explicitly designed for upward scaling:

- **Shatavadhana-scale sessions** (100 interleaved threads) can stress-test models at the limits of their context windows, simulating environments where an AI agent manages dozens of concurrent users — a realistic scenario for a busy customer-service deployment or a classroom with 30 students.

- **Multi-model orchestration** — At Shatavadhana scale, a single monolithic model will likely fail. This opens a natural evaluation track for **multi-agent architectures**, where a router model dispatches threads to specialist sub-agents (an empathy model, a reasoning model, a safety model), and the ensemble is scored as a collective Avadhani. This directly mirrors production architectures where automotive and enterprise AI systems already use model ensembles behind a unified interface.

- **Cross-modal Avadhana** — Future extensions can introduce visual, auditory, and multimodal slots (e.g., "describe what you see on the dashboard camera," "interpret this engine sound"), further aligning the benchmark with real-world agentic perception requirements.

### Contributions

This paper makes the following contributions:

1. **A novel benchmark paradigm** — We formalize the Ashtavadhana tradition as a multi-thread, multi-cognitive-mode, adversarial evaluation protocol for LLMs, introducing the concept of *cognitive texture* to benchmark design.

2. **Four orthogonal scoring metrics** — PSA, Thread Fidelity, Distractor Resistance, and Sarvadharana Score — that together capture dimensions of model capability invisible to all existing benchmarks.

3. **An open-source evaluation framework** — A fully reproducible Python toolkit (`avadhanabench`) with scripted sessions, automated scoring, and support for any LLM provider, enabling community-driven expansion.

4. **Empirical evaluation of frontier models** — We benchmark GPT-5, Claude Opus 4.5, and Gemini 2.5 Pro, revealing significant and previously unmeasured differences in multi-thread cognitive robustness.

5. **A scaling roadmap** — We outline how the Avadhana paradigm naturally extends from 8 to 100 to 1,000 threads, and from single-model to multi-agent evaluation, providing a long-term research agenda for cognitive stress-testing of AI systems.

---

*The remainder of this paper is organized as follows. Section 2 surveys related work in LLM benchmarking and multi-turn evaluation. Section 3 describes the Ashtavadhana tradition in detail and formalizes the AvadhānaBench protocol. Section 4 presents the dataset, session design, and adversarial attack taxonomy. Section 5 details the scoring methodology. Section 6 reports experimental results across frontier models. Section 7 discusses implications for automotive AI, public-facing agents, and multi-model architectures. Section 8 concludes with the Shatavadhana scaling agenda and open research questions.*
