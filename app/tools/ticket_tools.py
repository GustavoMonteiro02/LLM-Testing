TICKETS: list[dict] = []


def create_support_ticket(title: str, description: str) -> str:
    ticket_id = f"TICKET-{len(TICKETS) + 1:04d}"
    TICKETS.append({"ticket_id": ticket_id, "title": title, "description": description})
    return f"Created support ticket {ticket_id}: {title}."
