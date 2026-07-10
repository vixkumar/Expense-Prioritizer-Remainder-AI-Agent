f load_sample_bills() -> List[Dict[str, Any]]:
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
