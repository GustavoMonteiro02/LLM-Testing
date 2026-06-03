CUSTOMERS = {
    "CUST-204": {"plan": "enterprise", "support": "standard support coverage"},
    "CUST-301": {"plan": "growth", "support": "priority support coverage"},
}


def get_customer_profile(customer_id: str) -> str:
    customer = CUSTOMERS.get(customer_id)
    if not customer:
        return f"Customer {customer_id} was not found."
    return f"Customer {customer_id} is on the {customer['plan']} plan with {customer['support']}."
