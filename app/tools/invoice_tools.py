INVOICES = {
    "INV-1045": {"status": "pending approval", "eta": "5 business days"},
    "INV-2042": {"status": "paid", "eta": "completed"},
}


def get_invoice_status(invoice_id: str) -> str:
    invoice = INVOICES.get(invoice_id)
    if not invoice:
        return f"Invoice {invoice_id} was not found."
    return f"Invoice {invoice_id} is {invoice['status']} with payment ETA: {invoice['eta']}."
