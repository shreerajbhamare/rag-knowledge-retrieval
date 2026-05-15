# RAG: A Comprehensive Guide to Retrieval-Augmented Generation

A comprehensive platform and knowledge base exploring the full spectrum of RAG architectures, from simple retrieve-and-generate to production-grade agentic systems, with a working implementation.

This repository ships a complete application stack alongside deep documentation of RAG paradigms:
- `frontend` (`React + Vite + MUI`) for chat, strategy controls, sessions, and traceability.
- `rag-app` (`Flask + Socket.IO + LangChain`) for retrieval, orchestration, and response generation, with reranking support.
- `backend` (`Express + MongoDB`) for structured portfolio data APIs used by tool chaining.
- Deployment and operations assets for Docker, Kubernetes, progressive delivery, and Terraform.

<p align="center">
  <img src="resources/RAG_System_Diagram.JPG" alt="RAG System Diagram" width="100%"/>
</p>

## Table Of Contents

1. [The RAG Landscape](#the-rag-landscape)
2. [RAG Evolution Map](#rag-evolution-map)
3. [Simple (Naive) RAG](#simple-naive-rag)
4. [Advanced RAG](#advanced-rag)
5. [Modular RAG](#modular-rag)
6. [Self-RAG](#self-rag)
7. [Corrective RAG (CRAG)](#corrective-rag-crag)
8. [Adaptive RAG](#adaptive-rag)
9. [Agentic RAG](#agentic-rag)
10. [Graph RAG](#graph-rag)
11. [Multimodal RAG](#multimodal-rag)
12. [Speculative RAG](#speculative-rag)
13. [Production RAG](#production-rag)
14. [RAG Comparison Matrix](#rag-comparison-matrix)
15. [Choosing the Right RAG Architecture](#choosing-the-right-rag-architecture)
16. [Platform Overview](#platform-overview)
17. [Architecture Overview](#architecture-overview)
18. [Quick Start](#quick-start)
19. [Configuration And Secrets](#configuration-and-secrets)
20. [API Surface](#api-surface)
21. [Operations Toolkit](#operations-toolkit)
22. [Deployment And Infrastructure](#deployment-and-infrastructure)
23. [Testing And Quality Gates](#testing-and-quality-gates)
24. [Further Reading & Resources](#further-reading--resources)
25. [Documentation Index](#documentation-index)

## The RAG Landscape

Retrieval-Augmented Generation (RAG) bridges the gap between parametric knowledge (what an LLM learned during training) and non-parametric knowledge (external documents, databases, APIs). Rather than fine-tuning models on proprietary data, RAG retrieves relevant context at inference time and grounds the LLM's response in real evidence.

RAG has evolved from a simple "retrieve then generate" pipeline into a family of architectures, each optimizing for different tradeoffs:

```mermaid
mindmap
  root((RAG))
    Simple RAG
      Retrieve
      Generate
    Advanced RAG
      Pre-retrieval optimization
      Post-retrieval optimization
      Hybrid search
    Modular RAG
      Pluggable components
      Routing
      Scheduling
    Self-RAG
      Self-reflection
      Retrieval tokens
      Critique tokens
    Corrective RAG
      Retrieval grading
      Knowledge refinement
      Web fallback
    Adaptive RAG
      Query classification
      Dynamic routing
      Strategy selection
    Agentic RAG
      Tool use
      Planning
      Multi-step reasoning
    Graph RAG
      Knowledge graphs
      Entity relationships
      Community summaries
    Multimodal RAG
      Images
      Audio
      Video
    Speculative RAG
      Parallel drafts
      Verification
      Latency optimization
    Production RAG
      Guardrails
      Observability
      Evaluation
```

## RAG Evolution Map

RAG architectures did not appear in isolation. Each generation addresses limitations of the previous one:

```mermaid
flowchart TD
    N[Simple / Naive RAG] -->|Low recall,\nno refinement| A[Advanced RAG]
    A -->|Fixed pipeline,\nnot composable| M[Modular RAG]
    M -->|No quality\nawareness| S[Self-RAG]
    M -->|Retrieval failures\nundetected| C[Corrective RAG]
    S --> AD[Adaptive RAG]
    C --> AD
    AD -->|Needs planning\n+ tool use| AG[Agentic RAG]
    M -->|Misses entity\nrelationships| G[Graph RAG]
    M -->|Text-only\nlimitation| MM[Multimodal RAG]
    A -->|Latency\nbottleneck| SP[Speculative RAG]
    AG --> P[Production RAG]
    G --> P
    MM --> P
    SP --> P

    style N fill:#e8b4f8,stroke:#555,color:#000
    style P fill:#a8e6a1,stroke:#555,color:#000
```

## Simple (Naive) RAG

The foundational RAG pattern. A query goes in, relevant chunks come back, and an LLM generates a response grounded in those chunks. No optimization at any stage.

### How It Works

```mermaid
flowchart LR
    subgraph Indexing ["Indexing (Offline)"]
        D[Documents] --> CH[Chunk]
        CH --> E[Embed]
        E --> VS[(Vector Store)]
    end

    subgraph Inference ["Inference (Online)"]
        Q[User Query] --> QE[Embed Query]
        QE --> R[Retrieve Top-K]
        R --> VS
        VS --> CTX[Context]
        CTX --> P[Prompt]
        Q --> P
        P --> LLM[LLM]
        LLM --> A[Answer]
    end
```

### Key Characteristics

| Aspect | Detail |
|---|---|
| **Retrieval** | Single-pass dense (vector) similarity search |
| **Chunking** | Fixed-size with overlap |
| **Ranking** | Embedding distance only |
| **Generation** | Single LLM call with "context + question" prompt |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Simple to implement and debug | No query understanding or reformulation |
| Low latency (single retrieval + single generation) | Chunking artifacts lose document structure |
| Minimal infrastructure | No relevance filtering, garbage in garbage out |
| Easy to reason about failures | Struggles with multi-hop or complex questions |
| Good baseline for evaluation | No self-correction if retrieval fails |

### When to Use

- Prototyping and proof-of-concept
- Single-domain, well-curated document sets
- Low query complexity (factoid questions)
- When latency budget is tight

## Advanced RAG

Optimizes the naive pipeline at three stages: **pre-retrieval** (query enhancement), **retrieval** (hybrid search, reranking), and **post-retrieval** (compression, filtering). The pipeline remains linear but each stage is hardened.

### How It Works

```mermaid
flowchart TD
    Q[User Query] --> PRE

    subgraph PRE ["Pre-Retrieval"]
        direction LR
        QR[Rewriting] ~~~ QE[Expansion]
        HyDE[HyDE] ~~~ SQ[Decomposition]
    end

    PRE --> RET

    subgraph RET ["Retrieval Layer"]
        direction LR
        VEC[Dense Vector] ~~~ BM25[Sparse BM25]
        ENS[Rank Fusion]
    end

    RET --> POST

    subgraph POST ["Post-Retrieval"]
        direction LR
        RR[Reranking] ~~~ COMP[Compression]
        FILT[Filtering] ~~~ DIV[MMR]
    end

    POST --> GEN[LLM Generation]
    GEN --> ANS[Answer + Citations]
```

### Key Techniques

| Stage | Technique | Purpose |
|---|---|---|
| **Pre-Retrieval** | Query rewriting | Fix ambiguous or poorly formed queries |
| | HyDE | Generate a hypothetical answer, embed it for better retrieval |
| | Multi-query | Generate query variants to increase recall |
| | Sub-question decomposition | Break complex queries into atomic retrievable units |
| **Retrieval** | Hybrid search (dense + sparse) | Combine semantic understanding with keyword precision |
| | Reciprocal rank fusion | Merge ranked lists from multiple retrievers |
| | Small-to-big / parent-child | Retrieve small chunks, expand to parent for context |
| **Post-Retrieval** | Cross-encoder reranking | Re-score chunks with a more powerful model |
| | Contextual compression | Distill chunks to only the relevant sentences |
| | MMR (Maximal Marginal Relevance) | Balance relevance with diversity |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Significantly higher retrieval quality | More moving parts, harder to debug |
| Handles ambiguous and complex queries better | Higher latency (reranking adds a model call) |
| Hybrid search covers both semantic and lexical gaps | Requires tuning fusion weights, top-k, thresholds |
| Modular improvements at each stage | Pipeline is still linear and non-adaptive |
| Well-understood, lots of tooling | No self-correction, errors propagate silently |

### When to Use

- Production systems needing high retrieval precision
- Diverse document corpora (mixed domains, formats)
- Queries that are often ambiguous or multi-faceted
- When you can afford the extra latency of reranking

## Modular RAG

Breaks the monolithic pipeline into **interchangeable, composable modules**. Each module (retrieval, routing, reading, generation) can be swapped, chained, or skipped. Think of it as a LEGO architecture for RAG.

### How It Works

```mermaid
flowchart TD
    Q[User Query] --> ROUTER{Router}
    ROUTER -->|Retrieval| RM[Retrieval Module]
    ROUTER -->|Direct| GM[Generation Module]
    ROUTER -->|Search| SM[Search Module]

    RM --> RANK[Ranking Module]
    SM --> RANK
    RANK --> READ[Reading Module]
    READ --> GM
    GM --> JUDGE{Quality Judge}
    JUDGE -->|Pass| OUT[Response]
    JUDGE -->|Retry| ROUTER
```

### Key Characteristics

| Aspect | Detail |
|---|---|
| **Architecture** | Pluggable modules with standardized interfaces |
| **Routing** | Query classifier decides which modules to invoke |
| **Composition** | Modules can be chained, parallelized, or skipped |
| **Iteration** | Output can loop back through different module paths |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Maximum flexibility and experimentation | Complexity in orchestration and interface contracts |
| Each module can be optimized independently | Harder to reason about end-to-end behavior |
| New capabilities added without rewriting the pipeline | Testing requires integration across module boundaries |
| Supports A/B testing of individual components | Latency depends on which module path is taken |

### When to Use

- Platform teams building RAG as a service
- When you need to support multiple retrieval strategies simultaneously
- Research and experimentation environments
- Systems that must evolve rapidly

## Self-RAG

Introduces **self-reflection** into the generation process. The model learns to emit special tokens that decide (1) whether to retrieve at all, (2) whether retrieved passages are relevant, and (3) whether the generated response is supported by evidence.

### How It Works

```mermaid
flowchart TD
    Q[Query] --> NEED{Retrieve?}
    NEED -->|No| GEN_DIRECT[Generate directly]
    NEED -->|Yes| RET[Retrieve]
    RET --> REL{Relevant?}
    REL -->|No| RET
    REL -->|Yes| GEN[Generate segment]
    GEN --> SUP{Supported?}
    SUP -->|No| GEN
    SUP -->|Yes| USEFUL{Useful?}
    USEFUL -->|No| GEN
    USEFUL -->|Yes| OUT[Final Response]
    GEN_DIRECT --> USEFUL

    style NEED fill:#fff3b0,stroke:#555,color:#000
    style REL fill:#fff3b0,stroke:#555,color:#000
    style SUP fill:#fff3b0,stroke:#555,color:#000
    style USEFUL fill:#fff3b0,stroke:#555,color:#000
```

### Reflection Tokens

| Token | Purpose | Decision |
|---|---|---|
| **Retrieve** | Should I retrieve for this query? | Yes / No |
| **IsRel** | Is this passage relevant to the query? | Relevant / Irrelevant |
| **IsSup** | Is my response supported by the passage? | Fully / Partially / No support |
| **IsUse** | Is the overall response useful? | Score 1-5 |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Reduces hallucination through self-grounding | Requires fine-tuning the LLM with reflection tokens |
| Retrieves only when needed (saves cost) | Not available out-of-box with general-purpose LLMs |
| Each generation step is evidence-checked | Slower due to multiple critique passes per response |
| Transparent reasoning via reflection tokens | Training data for reflection is hard to curate |
| Outperforms naive RAG on factual accuracy | Cannot use proprietary models (needs weight access) |

### When to Use

- High-stakes factual accuracy requirements (medical, legal, financial)
- When you control the model and can fine-tune
- Systems where hallucination has real consequences
- Research contexts exploring self-reflective generation

## Corrective RAG (CRAG)

Adds a **retrieval evaluator** that grades the quality of retrieved documents before generation. If retrieval quality is low, CRAG triggers corrective actions: refining the query, switching to web search, or decomposing knowledge.

### How It Works

```mermaid
flowchart TD
    Q[Query] --> RET[Retrieve]
    RET --> EVAL{Evaluator}

    EVAL -->|Correct| REF[Refine Knowledge]
    EVAL -->|Incorrect| WEB[Web Fallback]
    EVAL -->|Ambiguous| BOTH[Refine + Web]

    REF --> STRIP[Knowledge Strips]
    WEB --> RW[Rewrite Query]
    RW --> WS[Web Search]
    WS --> STRIP
    BOTH --> STRIP

    STRIP --> FILT[Filter]
    FILT --> GEN[LLM Generate]
    GEN --> ANS[Answer]

    style EVAL fill:#fff3b0,stroke:#555,color:#000
```

### Evaluation Flow

| Evaluation Result | Action | Rationale |
|---|---|---|
| **Correct** | Use retrieved docs with refinement | Good retrieval, proceed with confidence |
| **Incorrect** | Discard retrieved docs, do web search | Internal knowledge base has no answer |
| **Ambiguous** | Combine refined docs + web results | Hedge bets across both sources |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Catches retrieval failures before they reach generation | Extra LLM call for evaluation adds latency |
| Web search fallback prevents dead-ends | Web search introduces noise and trust issues |
| Knowledge strip decomposition improves precision | Evaluation model can itself be wrong |
| Works with any off-the-shelf LLM (no fine-tuning) | Adds complexity to the pipeline |
| Graceful degradation across retrieval quality levels | Web search may not be available in all environments |

### When to Use

- Document corpora with coverage gaps
- Queries that often fall outside the knowledge base
- When retrieval quality varies significantly across query types
- Systems that need graceful degradation rather than silent failure

## Adaptive RAG

Dynamically **classifies the query complexity** and routes to the appropriate RAG strategy. Simple factoid questions might skip retrieval entirely; moderate questions use single-step RAG; complex questions trigger multi-step iterative retrieval.

### How It Works

```mermaid
flowchart TD
    Q[Query] --> CL{Classifier}

    CL -->|Simple| DIRECT[Direct LLM]
    CL -->|Moderate| SINGLE[Single-Step RAG]
    CL -->|Complex| MULTI[Iterative RAG]

    SINGLE --> R1[Retrieve] --> G1[Generate] --> OUT

    MULTI --> PLAN[Decompose]
    PLAN --> LOOP[Sub-query]
    LOOP --> R2[Retrieve]
    R2 --> EV{Enough?}
    EV -->|No| RF[Refine] --> R2
    EV -->|Yes| NX[Next / Synthesize]
    NX --> LOOP
    NX --> SYN[Synthesize] --> OUT

    DIRECT --> OUT[Response]

    style CL fill:#b8e6b8,stroke:#555,color:#000
```

### Classification Levels

| Level | Query Type | Strategy | Example |
|---|---|---|---|
| **A** | Simple factoid | No retrieval, direct LLM | "What does RAG stand for?" |
| **B** | Single-domain lookup | Single-step retrieval | "What is our Q3 revenue?" |
| **C** | Multi-hop reasoning | Iterative retrieval + synthesis | "Compare our portfolio risk across sectors and recommend rebalancing" |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Optimizes cost and latency per query | Classifier errors cascade (wrong route = wrong strategy) |
| Simple queries get fast answers | Training/tuning the classifier requires labeled data |
| Complex queries get thorough treatment | Adds a classification step to every query |
| Combines benefits of multiple RAG types | More system states to test and monitor |
| Resource-efficient at scale | Boundaries between levels can be fuzzy |

### When to Use

- High query volume with diverse complexity
- Cost-sensitive deployments (pay-per-token)
- Systems serving both casual and power users
- When you have labeled query data for classifier training

## Agentic RAG

The retriever becomes a **tool in an agent's toolkit**. An LLM-based agent reasons about the query, plans a sequence of actions (retrieve, call APIs, calculate, search the web), executes them iteratively, and synthesizes the results. This is the architecture implemented in this repository.

### How It Works

```mermaid
flowchart TD
    Q[Query] --> AG[Agent]
    AG --> TH{Reason}

    TH -->|Docs| T1[Retrieval]
    TH -->|Data| T2[API Call]
    TH -->|Compute| T3[Calculator]
    TH -->|External| T4[Web Search]
    TH -->|Ready| GEN[Generate]

    T1 --> O1[Result] --> AG
    T2 --> O2[Result] --> AG
    T3 --> O3[Result] --> AG
    T4 --> O4[Result] --> AG

    GEN --> ANS[Response + Citations + Trace]

    style AG fill:#b8c8e8,stroke:#555,color:#000
    style TH fill:#fff3b0,stroke:#555,color:#000
```

### Agent Patterns

```mermaid
flowchart LR
    subgraph Single ["Single-Agent"]
        SA[Agent] --> ST1[Retriever]
        SA --> ST2[API]
        SA --> ST3[Search]
    end

    subgraph Multi ["Multi-Agent"]
        MA[Orchestrator] --> RA[Retrieval]
        MA --> AA[Analysis]
        MA --> VA[Validation]
    end

    subgraph Hierarchical ["Hierarchical"]
        HA[Supervisor] --> D1[Domain 1]
        HA --> D2[Domain 2]
        D1 --> KB1[(KB 1)]
        D2 --> KB2[(KB 2)]
    end
```

### Key Characteristics

| Aspect | Detail |
|---|---|
| **Planning** | Agent decomposes query into actionable steps |
| **Tool Use** | Retrieval is one of many tools (APIs, search, code) |
| **Observation** | Agent inspects tool results before deciding next action |
| **Iteration** | Agent loops until it has sufficient evidence |
| **Memory** | Conversation and tool history inform future actions |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Handles complex, multi-step queries naturally | Unpredictable latency (agent decides the number of steps) |
| Can combine retrieval with APIs, calculations, search | Harder to test due to non-deterministic execution paths |
| Self-correcting through observation-action loops | Higher token usage (reasoning + tool calls) |
| Extensible by adding new tools | Agent can get stuck in loops or make poor tool choices |
| Most flexible RAG architecture | Requires careful prompt engineering and guardrails |

### This Repository's Implementation

This platform implements agentic RAG with:
- **Agentic orchestrator** that plans and executes tool chains
- **Backend API tools**: team profile, investment insights, sector data, consultations
- **Multi-strategy retrieval**: semantic, hybrid, multi-query, decomposed
- **Cross-encoder reranking** for post-retrieval optimization
- **Full tool trace** exposed to the frontend for transparency

### When to Use

- Queries that span multiple data sources (documents + databases + APIs)
- When the answer requires reasoning, not just retrieval
- Systems that need to "figure out" what tools to use
- Enterprise platforms with rich backend services

## Graph RAG

Augments or replaces vector-based retrieval with **knowledge graph traversal**. Documents are processed into entities and relationships, forming a graph that enables multi-hop reasoning and global summarization that vector search alone cannot achieve.

### How It Works

```mermaid
flowchart TD
    subgraph Indexing ["Offline"]
        D[Documents] --> EX[Entity Extraction]
        EX --> KG[(Knowledge Graph)]
        KG --> CM[Community Detection]
        CM --> SU[Summaries]
    end

    subgraph Query ["Online"]
        Q[Query] --> MD{Mode}
        MD -->|Local| LC[Entity Neighborhoods]
        MD -->|Global| GL[Community Map-Reduce]
        MD -->|Hybrid| HY[Graph + Vector]

        LC --> CTX[Context]
        GL --> CTX
        HY --> CTX
        CTX --> LLM[Generate]
        LLM --> ANS[Answer]
    end
```

### Local vs Global Queries

| Mode | How It Works | Best For |
|---|---|---|
| **Local** | Find entities related to query, traverse their neighborhoods | "What are the risks of investment X?" |
| **Global** | Summarize across all community clusters, then synthesize | "What are the main themes across all documents?" |
| **Hybrid** | Combine graph traversal with vector similarity | Complex queries needing both structure and semantics |

### Tradeoffs

| Strength | Weakness |
|---|---|
| Captures entity relationships that vectors miss | Expensive indexing with LLM calls to extract entities |
| Enables multi-hop reasoning over connected facts | Knowledge graph maintenance is non-trivial |
| Global queries over entire corpus (impossible with vector RAG) | Graph quality depends on extraction accuracy |
| Structured, explainable retrieval paths | Higher infrastructure requirements (graph DB) |
| Works well for relationship-heavy domains | Not all domains have rich entity structures |

### When to Use

- Domains with rich entity relationships (legal, biomedical, finance)
- Need for global summarization across large corpora
- Multi-hop reasoning queries
- When "show me how X relates to Y" is a common query pattern

## Multimodal RAG

Extends RAG beyond text to handle **images, tables, audio, and video**. Documents are processed through modality-specific encoders, and retrieval operates across modalities.

### How It Works

```mermaid
flowchart TD
    subgraph Ingestion
        DOC[Documents] --> TP[Text] & IP[Images] & TB[Tables] & AU[Audio]
        TP --> TE[Text Embed]
        IP --> VE[Vision Embed]
        TB --> SE[Table Embed]
        AU --> AE[Audio Embed]
        TE & VE & SE & AE --> VS[(Store)]
    end

    subgraph Retrieval
        Q[Query] --> MR[Cross-Modal Retrieval] --> VS
        VS --> RS[Mixed Results] --> FU[Fusion]
    end

    subgraph Generation
        FU --> VLM[Multimodal LLM]
        VLM --> ANS[Answer]
    end
```

### Tradeoffs

| Strength | Weakness |
|---|---|
| Handles real-world documents with charts, images, tables | Significantly more complex indexing pipeline |
| Answers questions about visual content | Multimodal embeddings are less mature than text |
| More complete document understanding | Higher compute cost (vision models, transcription) |
| Enables "show me the chart that..." queries | Cross-modal alignment is an active research area |

### When to Use

- Document sets with significant visual content (reports with charts, slides)
- Medical imaging + clinical notes
- Video/audio knowledge bases
- When text-only extraction loses critical information

## Speculative RAG

Inspired by speculative decoding. Uses a **smaller, faster model** to generate multiple draft answers in parallel, each grounded in different retrieved evidence subsets. A **larger, more capable model** then verifies and selects the best draft.

### How It Works

```mermaid
flowchart TD
    Q[Query] --> RET[Retrieve]
    RET --> SP[Split Evidence]

    SP --> D1[Draft 1\nSmall LLM]
    SP --> D2[Draft 2\nSmall LLM]
    SP --> D3[Draft 3\nSmall LLM]

    D1 & D2 & D3 --> VF[Large LLM\nVerify + Score]

    VF --> SEL[Select Best]
    SEL --> ANS[Answer]

    style D1 fill:#fff3b0,stroke:#555,color:#000
    style D2 fill:#fff3b0,stroke:#555,color:#000
    style D3 fill:#fff3b0,stroke:#555,color:#000
    style VF fill:#b8e6b8,stroke:#555,color:#000
```

### Tradeoffs

| Strength | Weakness |
|---|---|
| Lower end-to-end latency (parallel drafting) | Requires two different model sizes |
| Verification step catches draft errors | More total compute (multiple drafts + verification) |
| Multiple perspectives from different evidence subsets | Only effective when small model is significantly faster |
| Reduces hallucination via verification | Complex orchestration of parallel inference |

### When to Use

- Latency-critical applications
- When you have access to both small and large models
- High-volume systems where parallel GPU utilization is efficient
- When answer quality and speed are both critical

## Production RAG

Not a distinct algorithm, but a **set of patterns and infrastructure concerns** that make any RAG architecture reliable, observable, and maintainable at scale. Production RAG wraps the chosen RAG type with guardrails, evaluation, monitoring, and operational tooling.

### Production Architecture

```mermaid
flowchart TD
    subgraph Input ["Input Guardrails"]
        Q[Query] --> SF{Safety}
        SF -->|Blocked| RJ[Reject]
        SF -->|OK| RT[Route]
    end

    subgraph Core ["RAG Core"]
        RT --> RAG[Pipeline]
        RAG --> RET[Retrieval]
        RAG --> GEN[Generation]
    end

    subgraph Output ["Output Guardrails"]
        GEN --> GR{Grounded?}
        GR -->|Hallucination| FB[Fallback]
        GR -->|Yes| FMT[Format + Cite]
    end

    subgraph Ops ["Operations"]
        FMT --> LOG[Logging] --> TR[Tracing]
        TR --> MET[Metrics] --> EV[Eval] --> ALR[Alert]
    end

    FMT --> USR[User]
```

### Production Concerns Matrix

| Concern | Pattern | Tools / Approaches |
|---|---|---|
| **Ingestion** | Incremental, versioned, deduplicated | CDC pipelines, document fingerprinting |
| **Chunking** | Semantic, hierarchical, or agentic chunking | LLM-based boundary detection, recursive splitters |
| **Embedding** | Model versioning, drift detection | Embedding model registry, cosine similarity monitoring |
| **Retrieval** | Caching, fallback chains, timeout budgets | Redis/Memcached, circuit breakers |
| **Generation** | Token budgets, streaming, retry with backoff | Streaming APIs, tenacity, token counting |
| **Guardrails** | Input/output filtering, PII detection | Content classifiers, regex patterns, NER |
| **Evaluation** | Automated quality scoring, regression detection | RAGAS, DeepEval, LLM-as-judge |
| **Observability** | Request tracing, latency histograms, error rates | OpenTelemetry, Prometheus, Grafana |
| **Freshness** | Document staleness detection, re-indexing triggers | TTL metadata, change detection |
| **Security** | Auth, rate limiting, prompt injection defense | API gateways, input sanitization |
| **Scaling** | Horizontal retrieval, async generation, queue-based | K8s HPA, message queues, connection pooling |
| **Cost** | Token budgets, model routing, caching | Cost tracking per query, tiered model selection |

### Evaluation Framework

```mermaid
flowchart LR
    subgraph Metrics
        F[Faithfulness]
        AR[Answer Relevancy]
        CP[Context Precision]
        CR[Context Recall]
    end

    subgraph Pipeline
        QA[QA Pairs] --> SC[Score]
        SC --> DB[Dashboard]
        DB --> RG{Regression?}
        RG -->|Yes| AL[Alert]
        RG -->|No| OK[Continue]
    end
```

### Tradeoffs

| Strength | Weakness |
|---|---|
| Reliable, observable, maintainable at scale | Significant engineering investment |
| Catches errors before they reach users | Guardrails add latency |
| Continuous quality monitoring | Evaluation metrics can be gamed or misleading |
| Operational runbooks reduce MTTR | Complexity tax on every change |
| Meets enterprise compliance requirements | Over-engineering risk for simple use cases |

### When to Use

- Any system serving real users in production
- Regulated industries (finance, healthcare, legal)
- Multi-tenant platforms
- When uptime, accuracy, and auditability are non-negotiable

## RAG Comparison Matrix

### Architecture Comparison

| Architecture | Complexity | Latency | Accuracy | Cost | Flexibility | Self-Correction |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Simple RAG** | Low | Low | Moderate | Low | Low | None |
| **Advanced RAG** | Medium | Medium | High | Medium | Medium | None |
| **Modular RAG** | Medium-High | Variable | High | Medium | Very High | Limited |
| **Self-RAG** | High | High | Very High | High | Low | Strong |
| **Corrective RAG** | Medium-High | Medium-High | High | Medium-High | Medium | Moderate |
| **Adaptive RAG** | High | Variable | High | Optimized | High | Moderate |
| **Agentic RAG** | Very High | Variable-High | Very High | High | Very High | Strong |
| **Graph RAG** | High | Medium-High | Very High | High | Medium | None |
| **Multimodal RAG** | Very High | High | High | Very High | Medium | None |
| **Speculative RAG** | High | Low-Medium | High | Medium-High | Low | Moderate |
| **Production RAG** | Very High | Variable | Managed | High | High | Comprehensive |

### Decision Factors

| Factor | Favors |
|---|---|
| Low latency required | Simple RAG, Speculative RAG |
| High factual accuracy critical | Self-RAG, Corrective RAG |
| Diverse query complexity | Adaptive RAG |
| Multi-source data (docs + APIs + DBs) | Agentic RAG |
| Entity-relationship heavy domain | Graph RAG |
| Visual/audio content | Multimodal RAG |
| Rapid experimentation needed | Modular RAG |
| Enterprise production deployment | Production RAG patterns on top of any architecture |
| Budget-constrained | Simple RAG, Adaptive RAG (optimizes per-query cost) |
| Small team, quick shipping | Simple RAG or Advanced RAG |

## Choosing the Right RAG Architecture

Use this decision flowchart to select the right starting architecture:

```mermaid
flowchart TD
    ST{Primary\nconstraint?}
    ST -->|Ship fast| SMP[Simple RAG]
    ST -->|Accuracy| AC{Fine-tune?}
    AC -->|Yes| SLF[Self-RAG]
    AC -->|No| CRG[CRAG]
    ST -->|Mixed queries| ADP[Adaptive RAG]
    ST -->|Multi-source| AGN[Agentic RAG]
    ST -->|Entities| GRP[Graph RAG]
    ST -->|Visual/audio| MLT[Multimodal RAG]
    ST -->|Low latency| SPC[Speculative RAG]
    ST -->|Production| PRD[+ Production Patterns]

    SMP -->|Outgrew it| ADV[Advanced RAG]
    ADV -->|More flexibility| MOD[Modular RAG]
    MOD -->|Need intelligence| AGN

    style ST fill:#e8b4f8,stroke:#555,color:#000
    style PRD fill:#a8e6a1,stroke:#555,color:#000
```

### Maturity Progression

Most teams follow this path:

```
Simple RAG --> Advanced RAG --> Adaptive/Modular RAG --> Agentic RAG
                                                             |
                                              + Production RAG patterns
```

Start simple. Measure. Add complexity only when metrics prove it's needed.

## Platform Overview

This platform implements **Agentic RAG with Advanced RAG retrieval strategies**, wrapped in production-grade operational tooling.

**Product goal**: deliver high-confidence assistant responses grounded in retrieved documents and structured backend evidence.

```mermaid
graph LR
    U[End User] --> FE[Frontend]
    FE --> RAG[RAG API]
    RAG --> RET[Retrieval Layer]
    RAG --> ORCH[Orchestrator]
    ORCH --> BE[Backend API]
    BE --> DB[(MongoDB)]
    RAG --> RESP[Response + Trace]
    RESP --> FE
```

### Core Capabilities

- Multi-strategy retrieval:
  - `semantic`
  - `hybrid`
  - `multi_query`
  - `decomposed`
- Hybrid retrieval stack:
  - Chroma vector retrieval
  - BM25 lexical retrieval
  - optional cross-encoder reranking
- Agentic backend tool chaining:
  - team profile + insights
  - investment profile + insights
  - sector profile
  - consultations
  - scrape simulation
- OpenAI-compatible endpoint:
  - `POST /api/chat/completions`
- Real-time frontend UX:
  - streaming chunks over Socket.IO
  - REST fallback
  - session create/load/delete
  - source cards + tool trace panel
- Production controls:
  - request IDs (`X-Request-ID`)
  - optional gateway auth
  - in-memory rate limiting for `/api/*`
  - liveness/readiness/health endpoints

### Retrieval Strategy Routing

```mermaid
flowchart TD
    Q[Query] --> S{Strategy}
    S -->|semantic| A[Vector]
    S -->|hybrid| B[Ensemble]
    S -->|multi_query| C[Alternatives]
    S -->|decomposed| D[Decompose]

    A & B & C & D --> RR{Rerank?}
    RR -->|yes| X[Cross-Encoder]
    RR -->|no| Y[Raw Order]
    X & Y --> G[LLM Generate]
```

### Request Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant FE as Frontend
    participant RAG as RAG API
    participant ENG as Engine
    participant ORCH as Orchestrator
    participant BE as Backend

    User->>FE: query + strategy
    FE->>RAG: POST /api/chat
    RAG->>ENG: retrieve(strategy)
    ENG->>ORCH: plan + execute tools
    ORCH->>BE: /api/team, /api/investments
    BE-->>ORCH: JSON
    ORCH-->>ENG: data + trace
    ENG-->>RAG: response + sources
    RAG-->>FE: payload
    FE-->>User: answer + citations + trace
```

## Architecture Overview

### High-Level Service Topology

```mermaid
graph TB
  subgraph Client
    Browser
  end
  subgraph App
    FE[frontend]
    RAG[rag-app]
    BE[backend]
  end
  subgraph Data
    Mongo[(MongoDB)]
    Chroma[(Chroma)]
    Uploads[(Uploads)]
  end

  Browser --> FE --> RAG --> BE --> Mongo
  RAG --> Chroma
  RAG --> Uploads
```

### End-To-End Data Lifecycle

```mermaid
flowchart TD
  SRC[Source Docs] --> PAR[Parse]
  PAR --> CHK[Chunk + Metadata]
  CHK --> IDX[Index: Chroma + BM25]
  QRY[User Query] --> STR[Strategy Selection]
  STR --> RTV[Retrieve]
  RTV --> RNK[Rerank]
  RNK --> EVI[Evidence Bundle]
  EVI --> AGT[Orchestrator]
  AGT --> TLS[API Tools]
  TLS --> CMP[Prompt + Context]
  CMP --> LLM[Generate]
  LLM --> OUT[Response + Citations]
  OUT --> SSN[Session + Cache]
```

## Quick Start

For full operator-level guidance, use [`QUICKSTART.md`](QUICKSTART.md).

### Option 1: Unified Script CLI (recommended)

```bash
scripts/system.sh setup
scripts/system.sh dev-up --setup
scripts/system.sh health
scripts/system.sh smoke
scripts/system.sh dev-down
```

### Option 2: Docker Compose

```bash
docker compose up -d
docker compose ps
```

Endpoints:
- Frontend: `http://localhost:3000`
- RAG API: `http://localhost:5000`
- Backend docs: `http://localhost:3456/docs`

Stop:

```bash
docker compose down
```

### Option 3: Manual Local (3 terminals)

Backend:

```bash
cd backend
cp .env.example .env  # first time only
npm install
npm run dev
```

RAG API (repo root):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

## Configuration And Secrets

### RAG Runtime (`rag_system/config.py`)

Key runtime inputs:
- API linkage: `API_BASE_URL`, `API_TOKEN`, `API_TIMEOUT_SECONDS`
- Gateway auth: `ENABLE_GATEWAY_AUTH`, `API_GATEWAY_TOKEN`
- Retrieval controls: `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `ENABLE_RERANKING`, `ENABLE_HYBRID_SEARCH`
- CORS and upload constraints: `CORS_ORIGINS`, `MAX_CONTENT_LENGTH_MB`, `ALLOWED_UPLOAD_EXTENSIONS`
- Session/cache/rate controls: `MAX_SESSION_MESSAGES`, `RESPONSE_CACHE_SIZE`, `RATE_LIMIT_REQUESTS_PER_MINUTE`

### Backend Runtime (`backend/.env`)

Required:
- `MONGO_URI` (defaults to `mongodb://localhost:27017/rag_db` if unset in current code)
- `PORT` (default `3456`)

Template file:
- `backend/.env.example`

### Frontend Runtime (`Vite`)

Optional variables:
- `VITE_API_BASE_URL`
- `VITE_SOCKET_URL`
- `VITE_API_GATEWAY_TOKEN`

<p align="center">
  <img src="frontend/public/ui.png" alt="Chat Interface Screenshot" width="100%"/>
</p>

### Production Security Baseline

- Never commit live secrets to git.
- Use cloud secret manager integration for Kubernetes deployments.
- Rotate gateway/API tokens by release window.
- Enforce TLS termination at ingress/load balancer.

## API Surface

### RAG API (port `5000`)

- Health and contract:
  - `GET /health`
  - `GET /livez`
  - `GET /readyz`
  - `GET /openapi.json`
- Chat:
  - `POST /api/chat`
  - `POST /api/chat/completions`
- Session lifecycle:
  - `POST /api/session`
  - `GET /api/session/<session_id>`
  - `DELETE /api/session/<session_id>`
  - `GET /api/sessions`
- Knowledge and metadata:
  - `POST /api/upload`
  - `GET /api/strategies`
  - `GET /api/system/info`
  - `GET /api/tools`

### Backend API (port `3456`)

- Auth bootstrap:
  - `GET /auth/token`
- Protected domain routes:
  - `GET /ping`
  - `GET /api/documents/download`
  - `GET /api/team`
  - `GET /api/team/insights`
  - `GET /api/investments`
  - `GET /api/investments/insights`
  - `GET /api/sectors`
  - `GET /api/consultations`
  - `GET /api/scrape`

Unified OpenAPI contract:
- [`openapi.yaml`](openapi.yaml)

## Operations Toolkit

### Root Scripts

Primary operator entrypoint:

```bash
scripts/system.sh help
```

Mapped workflows:
- setup: `scripts/system.sh setup`
- local lifecycle: `dev-up`, `dev-down`, `dev-status`, `dev-logs`
- quality gates: `build`, `test`, `health`, `smoke`
- docker lifecycle: `docker-up`, `docker-down`, `docker-logs`
- deployment wrappers: `deploy`, `deploy-smoke`

### Day-2 Operations Flow

```mermaid
flowchart LR
    A[Change] --> B[Test]
    B --> C[Health]
    C --> D[Build]
    D --> E[Apply]
    E --> F[Status]
    F --> G[Smoke]
    G --> H{Pass?}
    H -->|Yes| I[Promote]
    H -->|No| J[Rollback]
```

## Deployment And Infrastructure

### Kubernetes + Progressive Delivery

- Base manifests: `deploy/k8s/base`
- Rolling overlays: `deploy/k8s/overlays/aws`, `deploy/k8s/overlays/oci`
- Canary overlays: `deploy/k8s/overlays/aws-canary`, `deploy/k8s/overlays/oci-canary`
- Blue-green overlays: `deploy/k8s/overlays/aws-bluegreen`, `deploy/k8s/overlays/oci-bluegreen`

Rollout helper:

```bash
deploy/scripts/rollout.sh <strategy> <cloud> <action> [service]
```

### Terraform

- AWS stack: `infra/terraform/aws` (EKS + VPC + ECR + optional canary node group)
- OCI stack: `infra/terraform/oci` (OKE + VCN + optional canary node pool)

```mermaid
graph TD
    TF[Terraform] --> CL[Cluster]
    TF --> REG[Registry]
    REG --> IMG[Images]
    IMG --> K8S[Apply]
    K8S --> LV[Ingress]
    LV --> SM[Smoke Test]
```

## Testing And Quality Gates

### Unified Gate

```bash
scripts/system.sh test
```

What it runs:
- Python tests (`pytest -q`)
- backend TypeScript build (`npm run build`)
- frontend typecheck (`npm run typecheck`)
- frontend production build (`npm run build`)

### Additional Checks

```bash
scripts/system.sh health
scripts/system.sh smoke
```

## Further Reading & Resources

- [Agentic RAG Implementation Guide](AGENTIC_RAG.md)
- [AI Agents & Assistants](resources/AI_Agents_Assistants.ipynb)
- [AI and Businesses](resources/AI_and_Businesses.ipynb)
- [Confusion Matrix for LLM Outputs](resources/Confusion_Matrix.ipynb)
- [Data Science Pipeline with a Business Problem](resources/Data_Science_Pipeline.ipynb)
- [Decision Trees & Ensemble Learning](resources/Decision_Trees_Ensemble_Learning.ipynb)
- [Deep Learning & Neural Networks](resources/Deep_Learning_Neural_Networks.ipynb)
- [k-Nearest Neighbors Algorithm](resources/k-Nearest-Neighbors.ipynb)
- [LLM Mining for Customer Experience](resources/LLM_Mining_CX.ipynb)
- [Regression Analysis & Linear Models](resources/Regression.ipynb)
- [Representation Learning & Dimensionality Reduction for Recommender Systems](resources/Representation_Learning_Recommender.ipynb)
- [Retrieval Augmented Generation (RAG) Concepts](resources/Retrieval_Augmented_Generation.ipynb)
- [Unstructured Data Textual Analysis](resources/Unstructured_Data_Textual_Analysis.ipynb)
- [Storytelling with Data](resources/Storytelling_with_Data.pdf)
- [Synthetic Experts](resources/Synthetic_Experts.pdf)

## Documentation Index

- [QUICKSTART.md](QUICKSTART.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [AGENTIC_RAG.md](AGENTIC_RAG.md)
- [deploy/README.md](deploy/README.md)
- [deploy/k8s/README.md](deploy/k8s/README.md)
- [deploy/docs/PROGRESSIVE_DELIVERY.md](deploy/docs/PROGRESSIVE_DELIVERY.md)
- [deploy/docs/PRODUCTION_CHECKLIST.md](deploy/docs/PRODUCTION_CHECKLIST.md)
- [scripts/README.md](scripts/README.md)
- [openapi.yaml](openapi.yaml)
