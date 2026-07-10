from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import date
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain.agents import create_agent
from langchain.tools import tool
from ollama._types import ResponseError

DEFAULT_SHEET_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vR7EtDCrTkXi374J7pFnXjY6bvTHkYEO4cIkPZWe0OY-EYzSpaPWhPyGQATsKlRJw72L1vs64lQQd-9/pub?output=csv"
OLLAMA_MODEL = "llama3"

BILL_STORE: List[Dict[str, Any]] = []

SYSTEM_PROMPT = (
    "You are an advanced financial intelligence agent, not a basic summarizer. "
    "Always call load_bills first if bill data is not loaded, then call analyze_bills, and "
    "then call generate_financial_intelligence for deep insights. "
    "Focus on CFO-level decision intelligence: liquidity risk, cluster detection, priority "
    "re-evaluation, category imbalances, and actionable payment strategy. "
    "For deep-analysis requests, return STRICT JSON only with keys: "
    "cash_flow, priority_issues, category_analysis, risk_alerts, "
    "recommended_actions, payment_plan, behavioral_insights. "
    "Use only loaded bill data and never invent bills."
)


def load_sample_bills() -> List[Dict[str, Any]]:
    """Return a local sample bill dataset when no CSV URL is available."""
    return [
        {
            "name": "Electricity",
            "amount": 2000.0,
            "due_date": "2026-04-16",
            "category": "Utilities",
        },
        {
            "name": "Internet",
            "amount": 999.0,
            "due_date": "2026-04-18",
            "category": "Utilities",
        },
        {
            "name": "Rent",
            "amount": 15000.0,
            "due_date": "2026-04-20",
            "category": "Housing",
        },
        {
            "name": "Mobile",
            "amount": 499.0,
            "due_date": "2026-04-15",
            "category": "Communications",
        },
    ]


def _parse_date(value: Any) -> Optional[date]:
    """Normalize common due date values into a Python date object."""
    if isinstance(value, date):
        return value
    try:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            return None
        return parsed.date()
    except Exception:
        return None


def _normalize_bills(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Normalize a pandas DataFrame to a list of bill dictionaries."""
    df = df.rename(columns=lambda col: str(col).strip().lower())
    required_columns = {"name", "amount", "due_date", "category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["category"] = df["category"].fillna("General").astype(str)
    df["name"] = df["name"].fillna("Unnamed bill").astype(str)

    bills: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        due_date = _parse_date(row["due_date"])
        bills.append(
            {
                "name": row["name"].strip(),
                "amount": float(row["amount"]),
                "due_date": due_date.isoformat() if due_date else "",
                "category": row["category"].strip() or "General",
            }
        )
    return bills


def load_bills_impl(csv_url: str = DEFAULT_SHEET_CSV_URL) -> List[Dict[str, Any]]:
    """Read bill rows from a public Google Sheets CSV URL into memory."""
    global BILL_STORE

    if not csv_url:
        BILL_STORE = load_sample_bills()
        return BILL_STORE

    df = pd.read_csv(csv_url)
    bills = _normalize_bills(df)
    if not bills:
        raise ValueError("Loaded Google Sheets CSV did not contain any bill rows.")

    BILL_STORE = bills
    return BILL_STORE


load_bills = tool(
    "Load bills from a public Google Sheets CSV URL. If no URL is provided, use the embedded sample bill data."
)(load_bills_impl)


def analyze_bills_impl() -> List[Dict[str, Any]]:
    """Analyze each loaded bill and return enriched bill records."""
    if not BILL_STORE:
        raise ValueError("Bill data is not loaded. Use load_bills first.")

    today = date.today()
    results: List[Dict[str, Any]] = []
    for bill in BILL_STORE:
        due_date = _parse_date(bill["due_date"]) or today
        days_left = (due_date - today).days
        priority = "URGENT" if days_left <= 1 else "SOON" if days_left <= 3 else "NORMAL"
        results.append(
            {
                "name": bill["name"],
                "amount": bill["amount"],
                "due_date": due_date.isoformat(),
                "category": bill["category"],
                "days_left": days_left,
                "priority": priority,
            }
        )
    return results


analyze_bills = tool("Analyze loaded bills and assign days_left and priority for each bill.")(
    analyze_bills_impl
)


def get_urgent_bills_impl() -> List[Dict[str, Any]]:
    """Filter analysis results to the highest-priority bills."""
    analyses = analyze_bills_impl()
    return [item for item in analyses if item["priority"] in {"URGENT", "SOON"}]


get_urgent_bills = tool("Return only urgent and soon bills from the analyzed bill list.")(
    get_urgent_bills_impl
)


def generate_reminders_impl() -> List[str]:
    """Create reminder strings for each bill based on priority and due date."""
    analyses = analyze_bills_impl()
    reminders: List[str] = []
    for item in analyses:
        if item["priority"] == "URGENT":
            when = "today" if item["days_left"] <= 0 else "tomorrow"
            reminders.append(
                f"⚠️ URGENT: {item['name']} bill of ₹{item['amount']:.2f} is due {when}!"
            )
        elif item["priority"] == "SOON":
            reminders.append(
                f"⏰ SOON: {item['name']} bill of ₹{item['amount']:.2f} is due in {item['days_left']} days."
            )
        else:
            reminders.append(
                f"✅ NORMAL: {item['name']} bill of ₹{item['amount']:.2f} is due in {item['days_left']} days."
            )
    return reminders


generate_reminders = tool("Generate human-readable reminder messages for the analyzed bills.")(
    generate_reminders_impl
)


def summarize_expenses_impl() -> Dict[str, Any]:
    """Return a summary of total due soon and a category breakdown."""
    analyses = analyze_bills_impl()
    total_due_soon = sum(1 for item in analyses if item["priority"] in {"URGENT", "SOON"})
    total_amount_due = sum(item["amount"] for item in analyses)
    category_breakdown: Dict[str, float] = {}
    for item in analyses:
        category = item["category"] or "General"
        category_breakdown[category] = category_breakdown.get(category, 0.0) + item["amount"]

    return {
        "total_due_soon": total_due_soon,
        "total_amount_due": float(total_amount_due),
        "total_bills": len(analyses),
        "category_breakdown": category_breakdown,
    }


summarize_expenses = tool("Summarize expenses and provide category-level insights.")(
    summarize_expenses_impl
)


def _is_essential_category(category: str) -> bool:
    """Return True for categories that are usually non-negotiable."""
    normalized = (category or "").strip().lower()
    essential = {"housing", "rent", "education", "loan", "loans", "utilities", "insurance"}
    return normalized in essential


def _derive_priority(item: Dict[str, Any], max_amount: float) -> str:
    """Re-score priority with due date, amount, and category criticality."""
    days_left = int(item.get("days_left", 999))
    amount = float(item.get("amount", 0.0))
    category = str(item.get("category", ""))
    high_amount_threshold = max(max_amount * 0.5, 5000.0)

    if days_left <= 1:
        return "URGENT"
    if _is_essential_category(category) and days_left <= 7:
        return "HIGH"
    if amount >= high_amount_threshold and days_left <= 14:
        return "HIGH"
    if days_left <= 3:
        return "SOON"
    return "NORMAL"


def generate_financial_intelligence_impl() -> Dict[str, Any]:
    """Generate deep finance intelligence from analyzed bill data."""
    analyses = analyze_bills_impl()
    if not analyses:
        raise ValueError("No analyzed bills are available.")

    total_amount = float(sum(float(item["amount"]) for item in analyses))
    max_amount = max(float(item["amount"]) for item in analyses)

    due_3 = [item for item in analyses if item["days_left"] <= 3]
    due_7 = [item for item in analyses if item["days_left"] <= 7]
    due_30 = [item for item in analyses if item["days_left"] <= 30]

    due_3_amount = float(sum(float(item["amount"]) for item in due_3))
    due_7_amount = float(sum(float(item["amount"]) for item in due_7))
    due_30_amount = float(sum(float(item["amount"]) for item in due_30))

    sorted_by_due = sorted(analyses, key=lambda item: (item["days_left"], -float(item["amount"])))
    cluster_risk = "LOW"
    if len(due_7) >= 4 or due_7_amount >= total_amount * 0.8:
        cluster_risk = "HIGH"
    elif len(due_7) >= 2:
        cluster_risk = "MEDIUM"

    liquidity_level = "LOW"
    if due_7_amount >= total_amount * 0.9:
        liquidity_level = "HIGH"
    elif due_7_amount >= total_amount * 0.6:
        liquidity_level = "MEDIUM"

    category_totals: Dict[str, float] = {}
    for item in analyses:
        category = item["category"] or "General"
        category_totals[category] = category_totals.get(category, 0.0) + float(item["amount"])

    dominant_category = max(category_totals, key=category_totals.get)
    category_share = {
        category: round((amount / total_amount) * 100, 2) if total_amount else 0.0
        for category, amount in category_totals.items()
    }

    priority_issues: List[Dict[str, Any]] = []
    for item in analyses:
        expected = _derive_priority(item, max_amount=max_amount)
        if item["priority"] != expected:
            priority_issues.append(
                {
                    "bill": item["name"],
                    "current_priority": item["priority"],
                    "recommended_priority": expected,
                    "reason": "Adjusted using due date + amount + essential category impact.",
                }
            )

    risk_alerts: List[str] = []
    high_value_due_soon = [item for item in due_7 if float(item["amount"]) >= max(max_amount * 0.5, 5000.0)]
    for item in high_value_due_soon:
        risk_alerts.append(
            f"High-value obligation due soon: {item['name']} amount {item['amount']:.2f} due in {item['days_left']} days."
        )
    if len(due_7) >= 3:
        risk_alerts.append(
            f"Payment cluster detected: {len(due_7)} bills due within 7 days (total {due_7_amount:.2f})."
        )
    if dominant_category and category_share[dominant_category] >= 60:
        risk_alerts.append(
            f"Concentration risk: {dominant_category} contributes {category_share[dominant_category]:.2f}% of obligations."
        )
    if liquidity_level in {"MEDIUM", "HIGH"}:
        risk_alerts.append(
            f"Liquidity pressure is {liquidity_level}: {due_7_amount:.2f} due within 7 days."
        )

    recommended_actions: List[str] = []
    if sorted_by_due:
        first = sorted_by_due[0]
        recommended_actions.append(
            f"Pay {first['name']} first: due in {first['days_left']} days and categorized as immediate risk."
        )
    if high_value_due_soon:
        biggest = max(high_value_due_soon, key=lambda item: float(item["amount"]))
        recommended_actions.append(
            f"Pre-fund or split {biggest['name']} ({biggest['amount']:.2f}) to prevent a single-bill cash shock."
        )
    if dominant_category and category_share[dominant_category] >= 60:
        recommended_actions.append(
            f"Rebalance spending exposure away from {dominant_category}; current share is {category_share[dominant_category]:.2f}%."
        )
    recommended_actions.append(
        "Use auto-pay or reminders for bills due in <=3 days to reduce late-fee risk."
    )

    payment_plan: List[Dict[str, Any]] = []
    for index, item in enumerate(sorted_by_due, start=1):
        reason = "Earliest due date."
        if float(item["amount"]) >= max(max_amount * 0.5, 5000.0):
            reason = "High-value bill; reduce penalty and liquidity shock risk."
        elif _is_essential_category(str(item["category"])):
            reason = "Essential category; preserve service/housing continuity."
        payment_plan.append(
            {
                "order": index,
                "bill": item["name"],
                "amount": float(item["amount"]),
                "due_in_days": int(item["days_left"]),
                "reason": reason,
            }
        )

    behavioral_insights: List[str] = []
    if len(due_7) == len(analyses):
        behavioral_insights.append(
            "All obligations are concentrated in one short window, indicating reactive rather than staggered payment behavior."
        )
    if dominant_category and category_share[dominant_category] >= 60:
        behavioral_insights.append(
            f"Fixed-cost dependence is high due to {dominant_category}, reducing monthly flexibility."
        )
    if not priority_issues:
        behavioral_insights.append(
            "Current priority labels are broadly aligned, but maintain amount-aware escalation for large bills."
        )
    else:
        behavioral_insights.append(
            "Current priorities are overly date-driven; include amount and essentiality to avoid hidden urgency."
        )

    return {
        "cash_flow": {
            "due_next_3_days": due_3_amount,
            "due_next_7_days": due_7_amount,
            "due_next_30_days": due_30_amount,
            "payment_cluster": {
                "bills_within_7_days": len(due_7),
                "cluster_risk": cluster_risk,
            },
            "liquidity_pressure": {
                "level": liquidity_level,
                "explanation": f"{due_7_amount:.2f} due in 7 days out of {total_amount:.2f} total obligations.",
            },
        },
        "priority_issues": priority_issues,
        "category_analysis": {
            "total_obligations": total_amount,
            "category_contribution_pct": category_share,
            "dominant_category": dominant_category,
            "dominant_share_pct": category_share.get(dominant_category, 0.0),
        },
        "risk_alerts": risk_alerts,
        "recommended_actions": recommended_actions,
        "payment_plan": payment_plan,
        "behavioral_insights": behavioral_insights,
    }


generate_financial_intelligence = tool(
    "Generate deep CFO-style financial intelligence as structured JSON from analyzed bills."
)(generate_financial_intelligence_impl)


def build_agent(ollama_model: str) -> Any:
    """Create the LangChain agent using Ollama and the defined tools."""
    return create_agent(
        f"ollama:{ollama_model}",
        tools=[
            load_bills,
            analyze_bills,
            get_urgent_bills,
            generate_reminders,
            summarize_expenses,
            generate_financial_intelligence,
        ],
        system_prompt=SYSTEM_PROMPT,
        debug=True,
        name="bill-reminder-agent",
    )


def run_agent(agent: Any, user_query: str) -> Any:
    """Run the agent for a single user query."""
    return agent.invoke(
        {"messages": [{"role": "user", "content": user_query}]},
        print_mode="values",
    )


def check_ollama_available(model: str = OLLAMA_MODEL) -> bool:
    """Return True when the Ollama CLI, server, and model are available."""
    ollama_path = shutil.which("ollama")
    if ollama_path is None:
        return False

    try:
        serve_result = subprocess.run(
            [ollama_path, "ps"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if serve_result.returncode != 0:
            return False

        model_result = subprocess.run(
            [ollama_path, "list"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if model_result.returncode != 0:
            return False

        return model in model_result.stdout
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Bill Reminder and Expense Analyzer using LangChain and Ollama.")
    parser.add_argument(
        "--csv-url",
        default=DEFAULT_SHEET_CSV_URL,
        help="Public Google Sheets CSV URL containing name, amount, due_date, and category.",
    )
    parser.add_argument(
        "--ollama-model",
        default=OLLAMA_MODEL,
        help="Name of the local Ollama model to use for the agent (for example: llama3).",
    )
    parser.add_argument(
        "--query",
        default="Summarize my bills and give me payment priorities.",
        help="The user query for the agent.",
    )
    args = parser.parse_args()

    if args.csv_url:
        load_bills_impl(args.csv_url)
    else:
        load_bills_impl()

    if not check_ollama_available(args.ollama_model):
        print("Local Ollama runtime, server, or model is not available.")
        print(f"Install Ollama, ensure the model '{args.ollama_model}' is pulled, and start the server with 'ollama serve'.")
        print("Running bill analysis with the available tools, but not through the Ollama agent.")
        print(json.dumps({
            "bills": BILL_STORE,
            "analysis": analyze_bills_impl(),
            "reminders": generate_reminders_impl(),
            "summary": summarize_expenses_impl(),
            "financial_intelligence": generate_financial_intelligence_impl(),
        }, indent=2, default=str))
        return

    agent = build_agent(args.ollama_model)
    print("User query:", args.query)
    try:
        result = run_agent(agent, args.query)
        print("\nAgent result:\n", result)
    except ResponseError as exc:
        print("Ollama agent execution failed. The selected model may not support tool execution.")
        print(f"Model: {args.ollama_model}")
        print("If the model does not support tools, either pull a tool-enabled Ollama model or run without the Ollama agent.")
        print("Running bill analysis locally instead.")
        print(json.dumps({
            "bills": BILL_STORE,
            "analysis": analyze_bills_impl(),
            "reminders": generate_reminders_impl(),
            "summary": summarize_expenses_impl(),
            "financial_intelligence": generate_financial_intelligence_impl(),
        }, indent=2, default=str))


if __name__ == "__main__":
    main()
