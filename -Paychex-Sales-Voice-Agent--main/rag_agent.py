"""
Paychex RAG Sales Recommendation Agent
========================================
Charter Goal 3a: Build a retrieval-augmented agent that recommends products
and answers product-specific questions from text transcripts.

Pipeline (Staged Decision Process):
    Input (company size, industry, customer query)
    → Step 1: Analyze customer (extract ALL pain points, complexity signals)
    → Step 2: Infer business complexity (rule-based, deterministic)
    → Step 3: Multi-query retrieval (one query per pain point, deduplicated)
    → Step 4: Generate solution package (platform reasoning → pain-point-prioritized services)
    → Output: Structured sales recommendation (NOT a product list)

Usage:
    export OPENAI_API_KEY="your-key-here"
    python rag_agent.py

Prerequisites:
    - ChromaDB already built (run vectorize_products.py first)
    - Optional: run add_products_to_chroma.py to add CSV products
"""

import csv
import json
import time
from datetime import datetime

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI


# ============================================================
# Configuration
# ============================================================

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "paychex_products"
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
TOP_K = 3                   # Per-query retrieval count (multiple queries will be run)
PRODUCT_CATALOG_CSV = "Paychex_Products_With_Links.csv"

LOG_FILE = "agent_log.json"

SUPPORTED_INDUSTRIES = [
    "Restaurants & Hospitality",
    "Professional Services",
    "Retail",
    "Skilled Trades",
    "Senior Living",
    "Healthcare",
    "Manufacturing",
    "Nonprofits",
    "Other",
]


# ============================================================
# Industry-Service Mapping
# ============================================================
# This tells the LLM which services are typically essential for each industry.
# All product names match exactly with the official product catalog (CSV).

INDUSTRY_SERVICE_MAP = """
INDUSTRY-SPECIFIC SERVICE RECOMMENDATIONS:
(All product names below match the OFFICIAL PRODUCT CATALOG exactly.)

Restaurants & Hospitality:
  - Why: High turnover, tipped employees, shift-based scheduling, food safety compliance, seasonal staffing
  - Must-have services:
    * Tip Disbursement — pays out charge tips daily to tipped employees
    * Paychex Flex Time — automates shift scheduling and time tracking for hourly workers
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — covers workplace injury liability
    * Paycheck Preview and Approval (Paycheck Pre-check) — lets employees review pay before payday to catch errors
  - Common add-ons:
    * 7Shifts Integration for Paychex Flex® — restaurant-specific scheduling and labor cost tracking
    * Paychex Learning Essentials and Enhanced — food safety and compliance training (e.g. ServSafe)
    * 401(k) Pooled Employer Plan (PEP) — affordable retirement option for small restaurants
    * Pay on Demand (powered by Payactiv®) — lets hourly workers access earned wages early
  - POS integrations: Clover, Talech, Union POS, DinerDaddy, RPOWER, LINGA rOS® Integration for Paychex Flex®, SpotOn Teamwork, Delaget Integration for Paychex Flex®

Professional Services:
  - Why: Knowledge workers, salaried employees, talent competition, professional development, expense tracking
  - Must-have services:
    * Paychex Flex Hiring — applicant tracking and recruiting for competitive hiring
    * Paychex Flex Human Resources — centralized HR management for professional teams
    * Employee Screening & Background Checks — verifies credentials and professional licenses
  - Common add-ons:
    * Paychex Learning Essentials and Enhanced — continuing education and leadership training
    * Expense Management (ExpenseWire) — tracks and automates employee expense reimbursements
    * 401(k) Traditional — competitive retirement benefits to attract talent
    * Health/Dental/Vision/Life/Disability — comprehensive benefits package
  - Tools: General Ledger Service, HR Analytics Premium and Premium Plus, Paychex Flex Accountant HQ

Retail:
  - Why: Seasonal hiring, part-time workforce, shift scheduling, high turnover, POS needs, inventory management
  - Must-have services:
    * Paychex Flex Time — manages shift schedules and tracks hours for part-time and seasonal workers
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — covers workplace injury for floor staff
    * Paychex Flex Hiring — streamlines seasonal and high-volume hiring
  - Common add-ons:
    * Paychex Learning Essentials and Enhanced — product knowledge and customer service training
    * Employee Screening & Background Checks — pre-hire screening for retail positions
    * Paycheck Preview and Approval (Paycheck Pre-check) — reduces payroll disputes
    * When I Work Integration for Paychex Flex® — simplified employee scheduling
    * Pay on Demand (powered by Payactiv®) — financial flexibility for hourly workers
  - POS integrations: Clover, Talech, Payment Processing Services (Merchant Services/Credit Card Processing Services)

Skilled Trades:
  - Why: Field workers, job-based billing, safety compliance, workers' comp risk, project-based labor costs
  - Must-have services:
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — critical for high-risk field work
    * Job Costing — tracks labor costs per project or job site
    * Paychex Flex Time — tracks hours across multiple job sites
  - Common add-ons:
    * Workplace Safety & OSHA Compliance — safety training and OSHA reporting
    * Labor Distribution — allocates wages across departments and projects
    * Paychex Funding Solutions — turns unpaid invoices into working capital
    * Business Loans (Biz2Credit) — financing for equipment and growth
  - Field service tools: FieldPulse (scheduling, invoicing, CRM for field teams), Jobber (quoting, scheduling, invoicing for service pros)

Senior Living:
  - Why: 24/7 staffing, healthcare compliance, caregiver retention, shift management, benefits for care workers
  - Must-have services:
    * Paychex Flex Time — manages round-the-clock shift scheduling for care staff
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — covers caregiver injury liability
    * COBRA Administration (Consolidated Omnibus Budget Reconciliation Act) — manages benefits continuation for departing staff
    * Health/Dental/Vision/Life/Disability — essential benefits to retain care workers
  - Common add-ons:
    * Paychex Learning Essentials and Enhanced — caregiver training and compliance courses
    * Affordable Care Act (ACA) – Paychex Employee Shared Responsibility (ESR) — ACA compliance for large care facilities
    * Workplace Safety & OSHA Compliance — resident and worker safety programs
    * ShiftCare — real-time shift-to-payroll syncing for care teams
    * SwyftOps — home care operations management platform
  - Benefits: 401(k) Pooled Employer Plan (PEP), Financial Wellness (powered by FinFit®)

Healthcare:
  - Why: Regulatory compliance (HIPAA, ACA, COBRA), 24/7 staffing, credentialing, high benefits expectations
  - Must-have services:
    * COBRA Administration (Consolidated Omnibus Budget Reconciliation Act) — manages health benefits continuation as required by law
    * Affordable Care Act (ACA) – Paychex Employee Shared Responsibility (ESR) — ACA compliance and reporting for large employers
    * Health/Dental/Vision/Life/Disability — comprehensive benefits expected by healthcare professionals
    * Paychex Flex Time — manages complex shift schedules for clinical staff
  - Common add-ons:
    * Paychex Learning Essentials and Enhanced — compliance training (HIPAA, safety protocols, continuing education)
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — covers occupational hazards in clinical settings
    * Workplace Safety & OSHA Compliance — healthcare workplace safety programs
    * Practice Management Bridge — secure payment platform designed for healthcare providers
  - Compliance tools: Benefits Administration (Benetrac), Flexible Spending Account, Health Savings Account (HSA), Health Reimbursement Account (HRA)

Manufacturing:
  - Why: Safety-critical environment, shift workers, labor cost tracking, union-related needs, OSHA compliance
  - Must-have services:
    * Paychex Flex Time — tracks shifts and overtime for factory workers
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — essential for high-risk manufacturing environments
    * Workplace Safety & OSHA Compliance — OSHA reporting and safety training
  - Common add-ons:
    * Job Costing — tracks labor costs per production line or project
    * Labor Distribution — allocates wages across departments and cost centers
    * Paychex Learning Essentials and Enhanced — safety training, equipment operation, quality control
    * COBRA Administration (Consolidated Omnibus Budget Reconciliation Act) — benefits management for large workforce
  - Benefits: Health/Dental/Vision/Life/Disability, 401(k) Traditional, Affordable Care Act (ACA) – Paychex Employee Shared Responsibility (ESR)

Nonprofits:
  - Why: Budget constraints, grant compliance, donor management, volunteer coordination, tax-exempt payroll
  - Must-have services:
    * Paychex Flex Payroll — reliable payroll processing with nonprofit-friendly pricing
    * Benefits Administration (Benetrac) — manages employee benefits on a tight budget
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — covers staff and volunteer liability
  - Common add-ons:
    * Financial Wellness (powered by FinFit®) — free financial wellness program for employees
    * 401(k) Pooled Employer Plan (PEP) — affordable retirement plan for small nonprofits
    * Paychex Flex Human Resources — centralized HR for compliance and employee management
    * Auxilia Donor Platform — donor management, fundraising tools, and coaching for nonprofits
  - Tools: General Ledger Service (grant tracking and fund accounting), New Hire Reporting

Other / General:
  - Core services for any business:
    * Paychex Flex Payroll — online payroll processing
    * Direct Deposit — electronic pay delivery
    * Taxpay — automated tax filing and deposits
  - Common add-ons:
    * Paychex Flex Time — time and attendance tracking
    * Workers' Compensation Insurance (WCEL/AUTO/UMB) — workplace injury coverage
    * Health/Dental/Vision/Life/Disability — employee benefits
    * 401(k) Traditional — retirement savings plan
    * Paychex Learning Essentials and Enhanced — employee training and development
"""


# ============================================================
# Platform Selection Guide
# ============================================================

PLATFORM_GUIDE = """
PLATFORM SELECTION GUIDE (based on company size AND complexity):

1-9 employees (Micro business):
   Low complexity → Paychex Flex Express or SurePayroll (self-serve, basic payroll)
   Medium complexity → Paychex Flex Essentials (self-serve with onboarding tools)
   High complexity → Paychex Flex Select (adds LMS and HR tools)

10-49 employees (Small business):
   Low complexity → Paychex Flex Select (payroll + LMS + basic HR)
   Medium complexity → Paychex Flex Pro (adds screening, handbook builder, compliance)
   High complexity → Paychex Flex Pro + Paychex HR Partner Plus (dedicated HR guidance)

50-199 employees (Mid-size business):
   Low complexity → Paychex Flex Enterprise (full payroll + HR + talent management)
   Medium complexity → Paychex Flex Enterprise Plus (unlimited payroll + full talent suite)
   High complexity → Paychex HR Pro (ASO bundle) or Professional Employer Organization (PEO)

200+ employees (Large business):
   Low/Medium complexity → Paychex Flex Enterprise Plus
   High complexity → Professional Employer Organization (PEO)

HR outsourcing options (any size):
   - Paychex HR Essentials: basic email/phone HR support
   - Paychex HR Partner Plus: dedicated HR professional for guidance
   - Paychex HR Pro (ASO): full HR bundle without co-employment
   - Professional Employer Organization (PEO): co-employment model, comprehensive HR/benefits/compliance (min 5 employees)
"""


# ============================================================
# Prompts
# ============================================================

# Step 1: Analyze customer input — extract ALL pain points as separate items
ANALYSIS_PROMPT = """You are a Paychex sales analyst. Your job is to deeply understand the customer's situation from their own words.

CUSTOMER CONTEXT:
- Company Size: {company_size} employees
- Industry: {industry}

CUSTOMER'S WORDS:
"{input_text}"

Analyze this carefully. The customer may speak casually. They may describe symptoms, not solutions.
You must identify EVERY distinct problem the customer mentioned — do not merge separate issues into one.

Respond in EXACTLY this format (do not skip any field):

PAIN_POINT_1: <the most important problem the customer described, in one sentence>
PAIN_POINT_2: <the second problem or need, if any. Write "none" if only one problem>
PAIN_POINT_3: <the third problem or need, if any. Write "none" if fewer than three>
SEARCH_QUERIES: <write 2-3 short product-focused search phrases to find relevant Paychex services for these pain points. Do NOT include company size or industry here — focus only on the functional need. Example: "401k retirement plan administration", "centralized HR management across departments", "benefits enrollment automation">
COMPLEXITY_SIGNALS: <list any signals of operational complexity: multi-location, cross-department issues, compliance burden, integration needs, system-wide problems, benefits complexity, high turnover, rapid growth, etc. Write "none" if simple>
PROBLEM_SCOPE: <ISOLATED or SYSTEM-WIDE>"""


# Step 4: Generate the final solution recommendation
RECOMMENDATION_PROMPT = """You are a real-time AI assistant supporting a Paychex sales representative during a live customer conversation.
Your job is to recommend ONE COHERENT solution package — not a list of loosely related products.
Every piece of the recommendation must work together as a unified solution.

=== CUSTOMER PROFILE ===
Company Size: {company_size} employees
Industry: {industry}
Business Complexity: {complexity}

Customer's Pain Points:
- Pain Point 1 (primary): {pain_point_1}
- Pain Point 2: {pain_point_2}
- Pain Point 3: {pain_point_3}

=== YOUR DECISION PROCESS ===

STEP 1 — Platform Selection:
Use the guide below. You MUST show your full reasoning chain:
  a) What size bracket does {company_size} employees fall in?
  b) What is the complexity level, and what factors drive it?
  c) Based on (a) + (b), which platform is the best fit?
  d) Name the closest alternative platform and explain in one sentence why you chose this one instead.

{platform_guide}

STEP 2 — Service Selection:

CRITICAL RULES for service selection:
- The recommended platform is the FOUNDATION. Services must COMPLEMENT the platform, not overlap or conflict with it.
- If the platform already includes certain capabilities (e.g., Paychex HR Pro already bundles Flex Enterprise HCM, retirement services, FSA/HSA, etc.), do NOT list those bundled features as separate services.
- Every service you list must solve a STATED pain point. Do not add generic industry services just to fill the list.
- Select between 1 and 5 services. Prefer a tight, relevant package over a broad, weak list.
- Rank services by how directly they solve the customer's stated problems.

Use this industry reference ONLY if a service is directly relevant to a stated pain point:
{industry_service_map}

STEP 3 — Coherence Check (do this internally before writing output):
Ask yourself:
- Does every service make sense WITH the chosen platform?
- Does every service solve something the customer actually said?
- Am I recommending any service whose function is already covered by the platform? If yes, remove it.
- Would a sales rep look at this package and see ONE logical solution, or a random list? It must be ONE solution.

STEP 4 — Verify names:
Every product name and link MUST come from this catalog exactly:
{product_catalog}

STEP 5 — Use retrieved product knowledge to enrich reasoning:
{context}

=== HARD RULES ===
1. ONLY use product names and links from the OFFICIAL PRODUCT CATALOG. Never invent.
2. 1-5 services. No filler. No product dumps. A tight 2-service package is better than a loose 5-service list.
3. Every service must directly solve a STATED pain point or be essential to complete the platform solution.
4. Do NOT recommend a service if its function is already included in the platform bundle.
5. Every service needs a one-sentence reason tied to THIS customer's specific situation.
6. Do NOT include internal metadata (latency, urgency scores, complexity labels, SYSTEM-WIDE, etc.).
7. The output must read like ONE unified sales recommendation, not a product catalog.

=== OUTPUT FORMAT (follow exactly) ===

=== SOLUTION PACKAGE ===

Recommended Platform:
[Platform Name]
With {company_size} employees in {industry}, this company falls in the [size bracket] range. Given [specific complexity factors from this customer's situation], [platform name] is the strongest fit because [reason tied to their pain points]. An alternative would be [alternative platform], but [one sentence why the chosen platform is better for this case].
Link: [URL]

Why This Fits:
[2-3 sentences that explicitly explain how this platform + services package solves BOTH/ALL of the customer's stated problems. Reference what the customer actually said. Do not be generic — be specific to their 401k issues, their cross-department problems, etc.]

Priority Services:
1. [Service Name] — [How this directly solves the customer's most important stated problem]
   Link: [URL]
2. [Service Name] — [How this directly solves the customer's second stated problem]
   Link: [URL]
[Only add more services if they directly address a remaining stated need. Stop if all pain points are covered.]

Sales Talking Point:
[One natural sentence a sales rep can say to this specific customer. Reference their specific problem. Example: "Since your 401(k) calculation errors are coming from disconnected benefits workflows, this package centralizes everything so your HR team manages benefits and retirement from one system."]"""


# ============================================================
# Agent Components
# ============================================================

def load_product_catalog(filepath: str) -> str:
    """Load official product catalog from CSV and format as text for the prompt"""
    products = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["Name"].strip()
            link = row["Relevant Link"].strip()
            cat = row["Category"].strip()
            if name and link:
                products.append(f"- {name} | Category: {cat} | Link: {link}")
    catalog_text = "\n".join(products)
    print(f"Loaded {len(products)} products from official catalog")
    return catalog_text


def load_vectorstore():
    """Load existing ChromaDB vector store"""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    count = vectorstore._collection.count()
    print(f"Loaded ChromaDB with {count} chunks")
    return vectorstore


def analyze_customer(llm, input_text: str, company_size: str, industry: str) -> dict:
    """Step 1: Parse customer input and extract ALL pain points as separate items,
    plus generate product-focused search queries for retrieval."""
    prompt = ANALYSIS_PROMPT.format(
        input_text=input_text,
        company_size=company_size,
        industry=industry,
    )
    response = llm.invoke(prompt)
    content = response.content

    result = {
        "pain_point_1": "",
        "pain_point_2": "none",
        "pain_point_3": "none",
        "search_queries": "",
        "complexity_signals": "",
        "problem_scope": "",
        "raw_response": content,
    }

    for line in content.split("\n"):
        line = line.strip()
        if line.startswith("PAIN_POINT_1:"):
            result["pain_point_1"] = line.split(":", 1)[1].strip()
        elif line.startswith("PAIN_POINT_2:"):
            result["pain_point_2"] = line.split(":", 1)[1].strip()
        elif line.startswith("PAIN_POINT_3:"):
            result["pain_point_3"] = line.split(":", 1)[1].strip()
        elif line.startswith("SEARCH_QUERIES:"):
            result["search_queries"] = line.split(":", 1)[1].strip()
        elif line.startswith("COMPLEXITY_SIGNALS:"):
            result["complexity_signals"] = line.split(":", 1)[1].strip()
        elif line.startswith("PROBLEM_SCOPE:"):
            result["problem_scope"] = line.split(":", 1)[1].strip()

    return result


def infer_complexity(company_size: str, industry: str, analysis: dict) -> str:
    """Step 2: Infer business complexity as LOW / MEDIUM / HIGH.
    Rule-based and deterministic — no LLM call needed."""

    score = 0

    # Factor 1: Company size
    try:
        size = int(company_size)
    except ValueError:
        size = 50
    if size <= 9:
        score += 0
    elif size <= 49:
        score += 1
    elif size <= 199:
        score += 2
    else:
        score += 3

    # Factor 2: Industry compliance burden
    high_compliance = ["Healthcare", "Senior Living", "Manufacturing"]
    medium_compliance = ["Restaurants & Hospitality", "Skilled Trades", "Nonprofits"]
    if industry in high_compliance:
        score += 2
    elif industry in medium_compliance:
        score += 1

    # Factor 3: Problem scope
    scope = analysis.get("problem_scope", "").upper()
    if "SYSTEM" in scope:
        score += 2

    # Factor 4: Complexity signals from analysis
    signals = analysis.get("complexity_signals", "").lower()
    complexity_keywords = [
        "multi-location", "multiple locations", "compliance", "integration",
        "benefits complexity", "high turnover", "rapid growth", "multi-state",
        "union", "regulatory", "audit", "system-wide", "migration",
        "cross-department", "multiple departments", "disconnected",
    ]
    signal_count = sum(1 for kw in complexity_keywords if kw in signals)
    score += min(signal_count, 3)

    # Factor 5: Multiple pain points = higher complexity
    if analysis.get("pain_point_2", "none").lower() != "none":
        score += 1
    if analysis.get("pain_point_3", "none").lower() != "none":
        score += 1

    # Classify
    if score <= 2:
        return "LOW"
    elif score <= 5:
        return "MEDIUM"
    else:
        return "HIGH"


def retrieve_products(vectorstore, analysis: dict, top_k_per_query: int = TOP_K) -> list:
    """Step 3: Multi-query retrieval — one query per pain point.
    This ensures every pain point gets relevant product knowledge, not just the primary one.
    Results are deduplicated by page_content to avoid redundancy.

    IMPORTANT: Queries are product-focused (e.g. '401k retirement plan administration'),
    NOT size-focused (e.g. 'solutions for 50-199 employees'). Platform selection is handled
    by the prompt's PLATFORM_GUIDE, not by retrieval."""

    # Use the LLM-generated search queries (product-focused, no size/industry noise)
    search_queries_raw = analysis.get("search_queries", "")
    queries = [q.strip().strip('"').strip("'") for q in search_queries_raw.split(",") if q.strip()]

    # Fallback: if no search queries were generated, use pain points directly
    if not queries:
        queries = []
        for key in ["pain_point_1", "pain_point_2", "pain_point_3"]:
            pp = analysis.get(key, "none")
            if pp.lower() != "none" and pp:
                queries.append(pp)

    all_docs = []
    seen_content = set()

    for query in queries:
        results = vectorstore.similarity_search(query, k=top_k_per_query)
        for doc in results:
            # Deduplicate by content hash
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                all_docs.append(doc)

    return all_docs


def generate_recommendation(llm, analysis: dict, complexity: str, retrieved_docs: list,
                            product_catalog: str, company_size: str, industry: str) -> str:
    """Step 4: Generate a structured, reasoned solution package."""
    # Build context from retrieved docs
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        source = doc.metadata.get("source_url", "Unknown")
        title = doc.metadata.get("title", "Unknown")
        context_parts.append(
            f"[Source {i+1}] Product: {title}\n"
            f"Source: {source}\n"
            f"Content: {doc.page_content[:500]}\n"
        )
    context = "\n---\n".join(context_parts) if context_parts else "No additional product context retrieved."

    prompt = RECOMMENDATION_PROMPT.format(
        pain_point_1=analysis["pain_point_1"],
        pain_point_2=analysis.get("pain_point_2", "none"),
        pain_point_3=analysis.get("pain_point_3", "none"),
        context=context,
        product_catalog=product_catalog,
        company_size=company_size,
        industry=industry,
        complexity=complexity,
        platform_guide=PLATFORM_GUIDE,
        industry_service_map=INDUSTRY_SERVICE_MAP,
    )

    response = llm.invoke(prompt)
    return response.content


# ============================================================
# Main Agent Pipeline
# ============================================================

def run_agent(input_text: str, company_size: str, industry: str,
              vectorstore, llm, product_catalog: str, verbose: bool = True) -> dict:
    """
    Full RAG pipeline (Staged Decision Process):
    Step 1: Analyze → Step 2: Infer complexity → Step 3: Multi-query retrieve → Step 4: Recommend
    """
    result = {
        "input": input_text,
        "company_size": company_size,
        "industry": industry,
        "timestamp": datetime.now().isoformat(),
    }

    # Step 1: Analyze customer input
    if verbose:
        print("\n[Step 1] Analyzing customer input...")
    t0 = time.time()
    analysis = analyze_customer(llm, input_text, company_size, industry)
    t1 = time.time()
    result["analysis"] = analysis
    result["analysis_latency"] = round(t1 - t0, 3)

    if verbose:
        print(f"   Pain Point 1: {analysis['pain_point_1']}")
        print(f"   Pain Point 2: {analysis['pain_point_2']}")
        print(f"   Pain Point 3: {analysis['pain_point_3']}")
        print(f"   Search Queries: {analysis['search_queries']}")
        print(f"   Complexity Signals: {analysis['complexity_signals']}")
        print(f"   Problem Scope: {analysis['problem_scope']}")

    # Step 2: Infer business complexity (rule-based)
    if verbose:
        print("\n[Step 2] Inferring business complexity...")
    complexity = infer_complexity(company_size, industry, analysis)
    result["complexity"] = complexity

    if verbose:
        print(f"   Complexity Level: {complexity}")

    # Step 3: Multi-query retrieval (one query per pain point)
    if verbose:
        print("\n[Step 3] Retrieving relevant products (multi-query)...")
    t2 = time.time()
    retrieved_docs = retrieve_products(vectorstore, analysis)
    t3 = time.time()
    result["retrieval_latency"] = round(t3 - t2, 3)
    result["retrieved_sources"] = [
        {
            "title": d.metadata.get("title", ""),
            "category": d.metadata.get("category", ""),
            "source": d.metadata.get("source_url", ""),
        }
        for d in retrieved_docs
    ]

    if verbose:
        print(f"   Retrieved {len(retrieved_docs)} unique chunks:")
        for d in retrieved_docs:
            print(f"     - {d.metadata.get('title', '?')} ({d.metadata.get('category', '?')})")

    # Step 4: Generate solution package
    if verbose:
        print("\n[Step 4] Generating solution package...")
    t4 = time.time()
    recommendation = generate_recommendation(
        llm, analysis, complexity, retrieved_docs, product_catalog, company_size, industry
    )
    t5 = time.time()
    result["recommendation"] = recommendation
    result["generation_latency"] = round(t5 - t4, 3)
    result["total_latency"] = round(t5 - t0, 3)

    # Final output: only show the solution package (no internal metadata)
    if verbose:
        print(f"\n{'=' * 60}")
        print(recommendation)
        print(f"{'=' * 60}")

    return result


# ============================================================
# Voice-Driven Prompts
# ============================================================

VOICE_ANALYSIS_PROMPT = """You are a Paychex sales analyst. You are processing LIVE voice conversation signals detected during a sales call.

CUSTOMER PROFILE:
- Company Size: {company_size} employees
- Industry: {industry}
- Current Provider: {current_provider}
- Paychex Status: {paychex_status}

DETECTED PAIN SIGNALS (from voice pipeline):
{pain_signals_text}

EVIDENCE FROM CONVERSATION:
{evidence_text}

TRANSCRIPT WINDOW:
"{transcript_window}"

Your task: Synthesize the detected signals and transcript into a structured analysis.
Identify the customer's REAL needs — they may describe symptoms, not solutions.
Consider their current provider ({current_provider}) when identifying switching motivations.

Respond in EXACTLY this format:

PAIN_POINT_1: <the most important problem or need, in one sentence>
PAIN_POINT_2: <the second problem or need, if any. Write "none" if only one>
PAIN_POINT_3: <the third problem or need, if any. Write "none" if fewer than three>
SEARCH_QUERIES: <2-3 short product-focused search phrases to find relevant Paychex services. Focus on functional needs only.>
COMPLEXITY_SIGNALS: <list complexity signals: multi-location, compliance burden, integration needs, high turnover, rapid growth, acquisition plans, etc. Write "none" if simple>
PROBLEM_SCOPE: <ISOLATED or SYSTEM-WIDE>
SWITCHING_MOTIVATION: <why they might switch from {current_provider}, based on evidence. Write "none" if unclear>"""


VOICE_RECOMMENDATION_PROMPT = """You are a real-time AI assistant supporting a Paychex sales representative during a LIVE customer call.
The conversation is happening RIGHT NOW. Your recommendation must be actionable immediately.

=== CUSTOMER PROFILE ===
Company Name: {company_name}
Company Size: {company_size} employees
Industry: {industry}
State: {state}
Current Provider: {current_provider}
Paychex Status: {paychex_status}
Business Complexity: {complexity}

=== DETECTED PAIN SIGNALS ===
{pain_signals_formatted}

=== CUSTOMER'S ANALYZED NEEDS ===
- Pain Point 1 (primary): {pain_point_1}
- Pain Point 2: {pain_point_2}
- Pain Point 3: {pain_point_3}
- Switching Motivation: {switching_motivation}

=== YOUR DECISION PROCESS ===

STEP 1 — Platform Selection:
Use the guide below. Show your reasoning:
  a) Size bracket for {company_size} employees?
  b) Complexity level and driving factors?
  c) Best-fit platform based on (a) + (b)?
  d) Closest alternative and why you chose this one instead?

{platform_guide}

STEP 2 — Service Selection:

CRITICAL RULES:
- Platform is the FOUNDATION. Services must COMPLEMENT it, not overlap.
- Every service must solve a STATED pain point or detected signal.
- Reference the customer's ACTUAL WORDS from the evidence when explaining why a service fits.
- 1-5 services. Tight and relevant, not broad.
- Consider what the customer is currently missing from {current_provider}.

Use this industry reference ONLY if directly relevant:
{industry_service_map}

STEP 3 — Coherence Check (internal):
- Does every service make sense WITH the chosen platform?
- Does every service solve something from the detected signals or transcript?
- Am I recommending anything already covered by the platform bundle? If yes, remove it.

STEP 4 — Verify names:
Every product name and link MUST come from this catalog exactly:
{product_catalog}

STEP 5 — Use retrieved product knowledge:
{context}

=== HARD RULES ===
1. ONLY use product names and links from the OFFICIAL PRODUCT CATALOG.
2. 1-5 services. A tight 2-service package beats a loose 5-service list.
3. Every service needs a reason tied to THIS customer's detected signals or words.
4. Do NOT recommend services already bundled in the platform.
5. Do NOT include internal metadata (latency, scores, etc.).
6. Output must read like ONE unified sales recommendation.

=== OUTPUT FORMAT ===

RECOMMENDED_PLATFORM: [Platform Name]
PLATFORM_REASONING: [2-3 sentences: size bracket, complexity factors, why this platform over alternatives]
PLATFORM_LINK: [URL]

WHY_THIS_FITS: [2-3 sentences referencing the customer's actual words/signals explaining how this package solves their problems]

SERVICE_1_NAME: [Service Name]
SERVICE_1_REASON: [How this directly solves a stated need — reference customer's words]
SERVICE_1_LINK: [URL]

SERVICE_2_NAME: [Service Name or "none"]
SERVICE_2_REASON: [Reason or "none"]
SERVICE_2_LINK: [URL or "none"]

SERVICE_3_NAME: [Service Name or "none"]
SERVICE_3_REASON: [Reason or "none"]
SERVICE_3_LINK: [URL or "none"]

SERVICE_4_NAME: [Service Name or "none"]
SERVICE_4_REASON: [Reason or "none"]
SERVICE_4_LINK: [URL or "none"]

SERVICE_5_NAME: [Service Name or "none"]
SERVICE_5_REASON: [Reason or "none"]
SERVICE_5_LINK: [URL or "none"]

TALKING_POINT: [One natural sentence a sales rep can say to this customer RIGHT NOW, referencing their specific situation]

OBJECTION_RESPONSE: [One sentence to handle the most likely objection from this customer, given their current provider is {current_provider}]

FOLLOW_UP_QUESTIONS: [2-3 questions the rep should ask next to deepen the conversation]

NEXT_STEPS: [1-2 concrete next actions for the rep]"""


# ============================================================
# Voice-Driven Pipeline Functions
# ============================================================

def _format_pain_signals_for_prompt(voice_payload: dict) -> str:
    """Format detected_signals from voice_payload into readable text for the LLM prompt."""
    signals = voice_payload.get("detected_signals", [])
    if not signals:
        return "No strong pain signals detected yet."

    lines = []
    for sig in signals:
        sig_type = sig.get("type", "unknown")
        conf = sig.get("confidence", 0.0)
        priority = sig.get("priority", "medium")
        evidence = sig.get("evidence", [])
        evidence_str = "; ".join(evidence[:3]) if evidence else "no direct quotes"
        lines.append(f"- {sig_type} (confidence: {conf:.2f}, priority: {priority}): \"{evidence_str}\"")
    return "\n".join(lines)


def _format_evidence_for_prompt(voice_payload: dict) -> str:
    """Collect all evidence quotes from voice_payload."""
    all_evidence = []
    for sig in voice_payload.get("detected_signals", []):
        all_evidence.extend(sig.get("evidence", []))
    # Also check pain_summary if present
    pain_summary = voice_payload.get("pain_summary", {})
    # Deduplicate
    seen = set()
    unique = []
    for e in all_evidence:
        if e not in seen:
            seen.add(e)
            unique.append(e)
    if not unique:
        return "No direct evidence quotes captured."
    return "\n".join(f'- "{e}"' for e in unique[:6])


def analyze_customer_voice(llm, voice_payload: dict, company_metadata: dict) -> dict:
    """Step 1 (voice version): Analyze customer from voice pipeline signals + transcript."""
    pain_signals_text = _format_pain_signals_for_prompt(voice_payload)
    evidence_text = _format_evidence_for_prompt(voice_payload)
    transcript_window = voice_payload.get("transcript_window", "")

    prompt = VOICE_ANALYSIS_PROMPT.format(
        company_size=company_metadata.get("employee_count", "unknown"),
        industry=company_metadata.get("industry", "unknown"),
        current_provider=company_metadata.get("current_provider", "unknown"),
        paychex_status=company_metadata.get("paychex_status", "unknown"),
        pain_signals_text=pain_signals_text,
        evidence_text=evidence_text,
        transcript_window=transcript_window[:2000],  # truncate for token budget
    )

    response = llm.invoke(prompt)
    content = response.content

    result = {
        "pain_point_1": "",
        "pain_point_2": "none",
        "pain_point_3": "none",
        "search_queries": "",
        "complexity_signals": "",
        "problem_scope": "",
        "switching_motivation": "none",
        "raw_response": content,
    }

    for line in content.split("\n"):
        line = line.strip()
        for key, field in [
            ("PAIN_POINT_1:", "pain_point_1"),
            ("PAIN_POINT_2:", "pain_point_2"),
            ("PAIN_POINT_3:", "pain_point_3"),
            ("SEARCH_QUERIES:", "search_queries"),
            ("COMPLEXITY_SIGNALS:", "complexity_signals"),
            ("PROBLEM_SCOPE:", "problem_scope"),
            ("SWITCHING_MOTIVATION:", "switching_motivation"),
        ]:
            if line.startswith(key):
                result[field] = line.split(":", 1)[1].strip()
                break

    return result


def generate_recommendation_voice(llm, analysis: dict, complexity: str, retrieved_docs: list,
                                   product_catalog: str, company_metadata: dict,
                                   voice_payload: dict) -> dict:
    """Step 4 (voice version): Generate structured recommendation with backward-compat text."""
    # Build context from retrieved docs
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        source = doc.metadata.get("source_url", "Unknown")
        title = doc.metadata.get("title", "Unknown")
        context_parts.append(
            f"[Source {i+1}] Product: {title}\n"
            f"Source: {source}\n"
            f"Content: {doc.page_content[:500]}\n"
        )
    context = "\n---\n".join(context_parts) if context_parts else "No additional product context retrieved."

    pain_signals_formatted = _format_pain_signals_for_prompt(voice_payload)

    prompt = VOICE_RECOMMENDATION_PROMPT.format(
        company_name=company_metadata.get("company_name", "Unknown"),
        company_size=company_metadata.get("employee_count", "unknown"),
        industry=company_metadata.get("industry", "unknown"),
        state=company_metadata.get("state", "unknown"),
        current_provider=company_metadata.get("current_provider", "unknown"),
        paychex_status=company_metadata.get("paychex_status", "unknown"),
        complexity=complexity,
        pain_signals_formatted=pain_signals_formatted,
        pain_point_1=analysis["pain_point_1"],
        pain_point_2=analysis.get("pain_point_2", "none"),
        pain_point_3=analysis.get("pain_point_3", "none"),
        switching_motivation=analysis.get("switching_motivation", "none"),
        context=context,
        product_catalog=product_catalog,
        platform_guide=PLATFORM_GUIDE,
        industry_service_map=INDUSTRY_SERVICE_MAP,
    )

    response = llm.invoke(prompt)
    raw_text = response.content

    # Parse structured fields from the response
    structured = _parse_voice_recommendation(raw_text)
    structured["raw_recommendation"] = raw_text

    # Build backward-compatible "recommendation" text (for teammate's result["recommendation"])
    structured["recommendation"] = _build_compat_text(structured)

    return structured


def _parse_voice_recommendation(text: str) -> dict:
    """Parse the structured recommendation output into a dict."""
    result = {
        "platform": {"name": "", "reasoning": "", "link": ""},
        "why_this_fits": "",
        "services": [],
        "talking_point": "",
        "objection_response": "",
        "follow_up_questions": "",
        "next_steps": "",
    }

    lines = text.split("\n")
    for line in lines:
        line_stripped = line.strip()

        if line_stripped.startswith("RECOMMENDED_PLATFORM:"):
            result["platform"]["name"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("PLATFORM_REASONING:"):
            result["platform"]["reasoning"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("PLATFORM_LINK:"):
            result["platform"]["link"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("WHY_THIS_FITS:"):
            result["why_this_fits"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("TALKING_POINT:"):
            result["talking_point"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("OBJECTION_RESPONSE:"):
            result["objection_response"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("FOLLOW_UP_QUESTIONS:"):
            result["follow_up_questions"] = line_stripped.split(":", 1)[1].strip()
        elif line_stripped.startswith("NEXT_STEPS:"):
            result["next_steps"] = line_stripped.split(":", 1)[1].strip()

    # Parse services (up to 5)
    for i in range(1, 6):
        name_key = f"SERVICE_{i}_NAME:"
        reason_key = f"SERVICE_{i}_REASON:"
        link_key = f"SERVICE_{i}_LINK:"
        svc = {"name": "", "reason": "", "link": ""}
        for line in lines:
            ls = line.strip()
            if ls.startswith(name_key):
                svc["name"] = ls.split(":", 1)[1].strip()
            elif ls.startswith(reason_key):
                svc["reason"] = ls.split(":", 1)[1].strip()
            elif ls.startswith(link_key):
                svc["link"] = ls.split(":", 1)[1].strip()
        if svc["name"] and svc["name"].lower() != "none":
            result["services"].append(svc)

    return result


def _build_compat_text(structured: dict) -> str:
    """Build backward-compatible text recommendation from structured output."""
    parts = []
    parts.append("=== SOLUTION PACKAGE ===\n")

    p = structured["platform"]
    parts.append(f"Recommended Platform:\n{p['name']}")
    if p["reasoning"]:
        parts.append(p["reasoning"])
    if p["link"]:
        parts.append(f"Link: {p['link']}")

    if structured["why_this_fits"]:
        parts.append(f"\nWhy This Fits:\n{structured['why_this_fits']}")

    if structured["services"]:
        parts.append("\nPriority Services:")
        for i, svc in enumerate(structured["services"], 1):
            parts.append(f"{i}. {svc['name']} — {svc['reason']}")
            if svc["link"]:
                parts.append(f"   Link: {svc['link']}")

    if structured["talking_point"]:
        parts.append(f"\nSales Talking Point:\n{structured['talking_point']}")

    return "\n".join(parts)


# ============================================================
# Fast Real-Time Recommendation (minimal latency)
# ============================================================

REALTIME_QUICK_PROMPT = """You are a real-time Paychex sales assistant. Be CONCISE.

Customer: {company_name} | {company_size} employees | {industry} | Currently on: {current_provider}
Pain signals: {pain_signals}
Evidence: {evidence}
Transcript snippet: "{transcript_snippet}"

Retrieved product info:
{context}

{platform_guide_short}

Respond in EXACTLY this format (keep each line SHORT — 1 sentence max):

PLATFORM: [name]
WHY: [1 sentence why this platform fits]
SERVICE_1: [name] — [1 sentence reason]
SERVICE_2: [name or "none"] — [reason or "none"]
SERVICE_3: [name or "none"] — [reason or "none"]
TALKING_POINT: [1 sentence the rep can say right now]
ASK_NEXT: [1 follow-up question]"""

PLATFORM_GUIDE_SHORT = """Platform guide (size → platform):
1-9 low→Express/SurePayroll, med→Essentials, high→Select
10-49 low→Select, med→Pro, high→Pro+HR Partner
50-199 low→Enterprise, med→Enterprise Plus, high→HR Pro/PEO
200+ low/med→Enterprise Plus, high→PEO"""


def run_agent_from_voice_fast(voice_payload: dict, company_metadata: dict,
                               vectorstore, llm, product_catalog: str) -> dict:
    """
    Fast real-time recommendation — single LLM call, concise output.
    Skips the separate analysis step (voice pipeline already did it).
    Target: <3 seconds total.
    """
    t0 = time.time()

    # Extract info directly from voice_payload (no extra LLM call)
    signals = voice_payload.get("detected_signals", [])
    pain_signals = ", ".join(s.get("type", "unknown") for s in signals) or "general inquiry"
    evidence_list = []
    for s in signals:
        evidence_list.extend(s.get("evidence", []))
    evidence = "; ".join(evidence_list[:3]) or "none"
    transcript = voice_payload.get("transcript_window", "")[:800]

    # Build quick search queries from pain types
    search_queries = [s.get("type", "").replace("Pain", " ").replace("manual", "manual process").strip() for s in signals[:3]]
    if not search_queries:
        search_queries = ["payroll services"]

    # Quick retrieval (fewer results, faster)
    all_docs = []
    seen = set()
    for q in search_queries:
        results = vectorstore.similarity_search(q, k=2)
        for doc in results:
            h = hash(doc.page_content[:100])
            if h not in seen:
                seen.add(h)
                all_docs.append(doc)

    context_parts = []
    for i, doc in enumerate(all_docs[:4]):
        title = doc.metadata.get("title", "Unknown")
        context_parts.append(f"[{i+1}] {title}: {doc.page_content[:200]}")
    context = "\n".join(context_parts) or "No product context."

    prompt = REALTIME_QUICK_PROMPT.format(
        company_name=company_metadata.get("company_name", "Unknown"),
        company_size=company_metadata.get("employee_count", "unknown"),
        industry=company_metadata.get("industry", "unknown"),
        current_provider=company_metadata.get("current_provider", "unknown"),
        pain_signals=pain_signals,
        evidence=evidence,
        transcript_snippet=transcript[:500],
        context=context,
        platform_guide_short=PLATFORM_GUIDE_SHORT,
    )

    response = llm.invoke(prompt)
    raw = response.content
    t1 = time.time()

    # Parse concise output
    result = {
        "platform": {"name": "", "reasoning": ""},
        "services": [],
        "talking_point": "",
        "ask_next": "",
        "recommendation": "",  # backward compat
        "total_latency": round(t1 - t0, 3),
    }

    for line in raw.split("\n"):
        ls = line.strip()
        if ls.startswith("PLATFORM:"):
            result["platform"]["name"] = ls.split(":", 1)[1].strip()
        elif ls.startswith("WHY:"):
            result["platform"]["reasoning"] = ls.split(":", 1)[1].strip()
        elif ls.startswith("SERVICE_") and ":" in ls:
            parts = ls.split(":", 1)[1].strip()
            if parts.lower() != "none" and " — " in parts:
                name, reason = parts.split(" — ", 1)
                if name.strip().lower() != "none":
                    result["services"].append({"name": name.strip(), "reason": reason.strip()})
            elif parts.lower() != "none" and parts.strip():
                result["services"].append({"name": parts.strip(), "reason": ""})
        elif ls.startswith("TALKING_POINT:"):
            result["talking_point"] = ls.split(":", 1)[1].strip()
        elif ls.startswith("ASK_NEXT:"):
            result["ask_next"] = ls.split(":", 1)[1].strip()

    # Build concise backward-compat text
    lines = []
    lines.append(f"Platform: {result['platform']['name']}")
    if result["platform"]["reasoning"]:
        lines.append(f"  {result['platform']['reasoning']}")
    for svc in result["services"]:
        lines.append(f"+ {svc['name']} — {svc['reason']}")
    if result["talking_point"]:
        lines.append(f"Say: \"{result['talking_point']}\"")
    if result["ask_next"]:
        lines.append(f"Ask: {result['ask_next']}")
    result["recommendation"] = "\n".join(lines)

    return result


def run_agent_from_voice(voice_payload: dict, company_metadata: dict,
                          vectorstore, llm, product_catalog: str,
                          verbose: bool = True) -> dict:
    """
    Voice-driven RAG pipeline entry point.

    Args:
        voice_payload: dict from voice pipeline's _build_voice_payload(), containing:
            - detected_signals: list of {type, confidence, evidence, priority}
            - pain_summary: {top_pains, overall_pain_confidence}
            - transcript_window: recent transcript text
            - mapped_categories, missing_info, next_best_question, etc.
        company_metadata: dict with:
            - company_name, employee_count, industry, state,
              paychex_status, current_provider
        vectorstore: ChromaDB vectorstore
        llm: ChatOpenAI instance
        product_catalog: product catalog text
        verbose: print progress

    Returns:
        dict with structured JSON fields AND backward-compat "recommendation" text field
    """
    company_size = str(company_metadata.get("employee_count", "50"))
    industry = company_metadata.get("industry", "Other")

    result = {
        "input_type": "voice",
        "company_metadata": company_metadata,
        "voice_payload_summary": {
            "segment_id": voice_payload.get("segment_id", ""),
            "trigger_reason": voice_payload.get("trigger_reason", ""),
            "pain_count": len(voice_payload.get("detected_signals", [])),
        },
        "timestamp": datetime.now().isoformat(),
    }

    # Step 1: Analyze from voice signals
    if verbose:
        print("\n[Step 1] Analyzing voice signals...")
    t0 = time.time()
    analysis = analyze_customer_voice(llm, voice_payload, company_metadata)
    t1 = time.time()
    result["analysis"] = analysis
    result["analysis_latency"] = round(t1 - t0, 3)

    if verbose:
        print(f"   Pain Point 1: {analysis['pain_point_1']}")
        print(f"   Pain Point 2: {analysis['pain_point_2']}")
        print(f"   Pain Point 3: {analysis['pain_point_3']}")
        print(f"   Switching Motivation: {analysis.get('switching_motivation', 'none')}")

    # Step 2: Infer complexity (reuse existing rule-based logic)
    if verbose:
        print("\n[Step 2] Inferring business complexity...")
    complexity = infer_complexity(company_size, industry, analysis)
    result["complexity"] = complexity
    if verbose:
        print(f"   Complexity Level: {complexity}")

    # Step 3: Multi-query retrieval
    if verbose:
        print("\n[Step 3] Retrieving relevant products...")
    t2 = time.time()
    retrieved_docs = retrieve_products(vectorstore, analysis)
    t3 = time.time()
    result["retrieval_latency"] = round(t3 - t2, 3)
    result["retrieved_sources"] = [
        {
            "title": d.metadata.get("title", ""),
            "category": d.metadata.get("category", ""),
            "source": d.metadata.get("source_url", ""),
        }
        for d in retrieved_docs
    ]
    if verbose:
        print(f"   Retrieved {len(retrieved_docs)} unique chunks")

    # Step 4: Generate structured recommendation
    if verbose:
        print("\n[Step 4] Generating solution package...")
    t4 = time.time()
    reco = generate_recommendation_voice(
        llm, analysis, complexity, retrieved_docs,
        product_catalog, company_metadata, voice_payload,
    )
    t5 = time.time()

    # Merge recommendation fields into result
    result["platform"] = reco["platform"]
    result["why_this_fits"] = reco["why_this_fits"]
    result["services"] = reco["services"]
    result["talking_point"] = reco["talking_point"]
    result["objection_response"] = reco["objection_response"]
    result["follow_up_questions"] = reco["follow_up_questions"]
    result["next_steps"] = reco["next_steps"]
    result["recommendation"] = reco["recommendation"]  # backward compat
    result["raw_recommendation"] = reco["raw_recommendation"]
    result["generation_latency"] = round(t5 - t4, 3)
    result["total_latency"] = round(t5 - t0, 3)

    if verbose:
        print(f"\n{'=' * 60}")
        print(result["recommendation"])
        print(f"{'=' * 60}")
        print(f"\nTotal latency: {result['total_latency']}s")

    return result


# ============================================================
# Interactive Mode
# ============================================================

def interactive_mode():
    """Run the agent in interactive mode with structured input"""
    print("=" * 60)
    print("  Paychex AI Sales Recommendation Agent")
    print("=" * 60)
    print()

    # Load components
    vectorstore = load_vectorstore()
    product_catalog = load_product_catalog(PRODUCT_CATALOG_CSV)
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    print(f"LLM: {LLM_MODEL}\n")

    log = []

    print("Type 'quit' to exit, 'log' to save conversation history.\n")

    while True:
        print("-" * 60)

        # Collect structured input
        print("\nSupported industries:")
        for i, ind in enumerate(SUPPORTED_INDUSTRIES, 1):
            print(f"  {i}. {ind}")

        print()
        company_size = input("Company size (number of employees): ").strip()
        if company_size.lower() == "quit":
            break

        industry_input = input("Industry (number or name): ").strip()
        if industry_input.lower() == "quit":
            break

        # Parse industry selection
        if industry_input.isdigit():
            idx = int(industry_input) - 1
            if 0 <= idx < len(SUPPORTED_INDUSTRIES):
                industry = SUPPORTED_INDUSTRIES[idx]
            else:
                industry = "Other"
        else:
            industry = industry_input

        print(f"\nCompany: {company_size} employees | Industry: {industry}")
        print("Enter the customer's words:")
        user_input = input("> ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "log":
            with open(LOG_FILE, "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)
            print(f"Log saved to {LOG_FILE}")
            continue

        result = run_agent(user_input, company_size, industry, vectorstore, llm, product_catalog)
        log.append(result)

    # Auto-save log on exit
    if log:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        print(f"\nLog saved to {LOG_FILE}")

    print("Bye!")


if __name__ == "__main__":
    interactive_mode()
