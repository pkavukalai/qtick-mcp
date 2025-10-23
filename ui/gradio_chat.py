import os
import requests
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

AGENT_API_URL = os.getenv("AGENT_API_URL", "http://127.0.0.1:8000/agent/run")
BASE_API = os.getenv("BASE_API", "http://127.0.0.1:8000")

def call_agent(prompt):
    try:
        print(f"Calling agent with prompt: {prompt}")
        r = requests.post(AGENT_API_URL, json={"prompt": prompt}, timeout=100)
        r.raise_for_status()
        data = r.json()
        return data.get("output") if isinstance(data, dict) else str(data)
    except Exception as e:
        print(f"Error contacting agent: {e}")
        return f"Error contacting agent: {e}"


def call_api(path, payload):
    url = BASE_API.rstrip("/") + path
    try:
        r = requests.post(url, json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def format_message(role, content):
    return {"role": role, "content": content}


def submit(prompt, chat_history):
    if not prompt:
        return chat_history, ""
    chat_history = chat_history or []
    chat_history.append(format_message("user", prompt))
    print(f"Agent Prompt: {prompt}")
    response = call_agent(prompt)
    print(f"Agent response: {response}")
    chat_history.append(format_message("assistant", response))
    return chat_history, ""


def clear_history():
    return [], ""


def book_appointment(business_id, customer_name, service_id, datetime_str, chat_history, push_to_chat=True):
    payload = {
        "business_id": business_id,
        "customer_name": customer_name,
        "service_id": service_id,
        "datetime": datetime_str,
    }
    res = call_api("/tools/appointment/book", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"Book appointment: {customer_name}, {service_id} at {datetime_str}"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def list_appointments(business_id, date_from, date_to, status, page, page_size, chat_history, push_to_chat=True):
    payload = {
        "business_id": business_id,
        "date_from": date_from or None,
        "date_to": date_to or None,
        "status": status or None,
        "page": int(page) if page else 1,
        "page_size": int(page_size) if page_size else 20,
    }
    res = call_api("/tools/appointment/list", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"List appointments: {business_id} {date_from}->{date_to}"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def create_invoice(business_id, customer_name, items_text, currency, appointment_id, notes, chat_history, push_to_chat=True):
    # items_text expected: one item per line in format: description,quantity,unit_price,tax_rate
    items = []
    for ln in (items_text or "").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            items.append({
                "description": parts[0],
                "quantity": int(parts[1]),
                "unit_price": float(parts[2]),
                "tax_rate": float(parts[3]) if len(parts) > 3 else 0.0,
            })
    payload = {
        "business_id": business_id,
        "customer_name": customer_name,
        "items": items,
        "currency": currency or "SGD",
        "appointment_id": appointment_id or None,
        "notes": notes or None,
    }
    res = call_api("/tools/invoice/create", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"Create invoice for {customer_name}: {items_text}"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def create_lead(business_id, name, phone, email, source, notes, chat_history, push_to_chat=True):
    payload = {
        "business_id": business_id,
        "name": name,
        "phone": phone or None,
        "email": email or None,
        "source": source or "manual",
        "notes": notes or None,
    }
    res = call_api("/tools/leads/create", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"Create lead: {name} ({phone})"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def send_campaign(customer_name, phone_number, message_template, offer_code, expiry, chat_history, push_to_chat=True):
    payload = {
        "customer_name": customer_name,
        "phone_number": phone_number,
        "message_template": message_template,
        "offer_code": offer_code,
        "expiry": expiry,
    }
    res = call_api("/tools/campaign/sendWhatsApp", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"Send campaign to {customer_name}: {message_template}"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def get_analytics(business_id, metrics_text, period, chat_history, push_to_chat=True):
    metrics = [m.strip() for m in (metrics_text or "").split(",") if m.strip()]
    payload = {"business_id": business_id, "metrics": metrics, "period": period}
    res = call_api("/tools/analytics/report", payload)
    text = str(res)
    if push_to_chat:
        chat_history = chat_history or []
        chat_history.append(format_message("user", f"Analytics: {metrics} for {period}"))
        chat_history.append(format_message("assistant", text))
        return chat_history, res
    return chat_history, res


def build_ui():
    with gr.Blocks(title="QTick Chat UI") as demo:
        gr.Markdown("# QTick Chat UI\nTalk to the QTick agent or use the specific tool forms below.")
        with gr.Column():
            chat = gr.Chatbot(label="Conversation", elem_id="chat", type='messages')
            with gr.Row():
                txt = gr.Textbox(placeholder="Type your message here...", show_label=False)
                submit_btn = gr.Button("Send")
                clear_btn = gr.Button("Clear")
            submit_btn.click(submit, inputs=[txt, chat], outputs=[chat, txt])
            txt.submit(submit, inputs=[txt, chat], outputs=[chat, txt])
            clear_btn.click(clear_history, inputs=None, outputs=[chat, txt])

        with gr.Accordion("Tool forms (appointments, invoices, leads, campaigns, analytics)", open=False):
            with gr.Column():
                gr.Markdown("### Appointments")
                b_id = gr.Textbox(label="Business ID", value="biz-123")
                cust = gr.Textbox(label="Customer name")
                svc = gr.Textbox(label="Service ID", value="haircut")
                dt = gr.Textbox(label="Datetime (ISO)")
                appt_btn = gr.Button("Book Appointment")
                appt_out = gr.JSON()
                appt_btn.click(book_appointment, inputs=[b_id, cust, svc, dt, chat, gr.Checkbox(value=True)], outputs=[chat, appt_out])

                gr.Markdown("### Appointment list")
                date_from = gr.Textbox(label="Date from (ISO)")
                date_to = gr.Textbox(label="Date to (ISO)")
                status = gr.Textbox(label="Status filter")
                page = gr.Number(label="Page", value=1)
                page_size = gr.Number(label="Page size", value=20)
                list_btn = gr.Button("List Appointments")
                list_out = gr.JSON()
                list_btn.click(list_appointments, inputs=[b_id, date_from, date_to, status, page, page_size, chat, gr.Checkbox(value=True)], outputs=[chat, list_out])

                gr.Markdown("### Create Invoice")
                inv_customer = gr.Textbox(label="Customer name")
                inv_items = gr.Textbox(label="Items (one per line: description,quantity,unit_price,tax_rate)")
                inv_currency = gr.Textbox(label="Currency", value="SGD")
                inv_appt = gr.Textbox(label="Appointment ID (optional)")
                inv_notes = gr.Textbox(label="Notes")
                inv_btn = gr.Button("Create Invoice")
                inv_out = gr.JSON()
                inv_btn.click(create_invoice, inputs=[b_id, inv_customer, inv_items, inv_currency, inv_appt, inv_notes, chat, gr.Checkbox(value=True)], outputs=[chat, inv_out])

                gr.Markdown("### Create Lead")
                lead_name = gr.Textbox(label="Name")
                lead_phone = gr.Textbox(label="Phone")
                lead_email = gr.Textbox(label="Email")
                lead_source = gr.Textbox(label="Source", value="manual")
                lead_notes = gr.Textbox(label="Notes")
                lead_btn = gr.Button("Create Lead")
                lead_out = gr.JSON()
                lead_btn.click(create_lead, inputs=[b_id, lead_name, lead_phone, lead_email, lead_source, lead_notes, chat, gr.Checkbox(value=True)], outputs=[chat, lead_out])

                gr.Markdown("### Send Campaign (WhatsApp)")
                camp_name = gr.Textbox(label="Customer name")
                camp_phone = gr.Textbox(label="Phone number")
                camp_msg = gr.Textbox(label="Message template")
                camp_code = gr.Textbox(label="Offer code")
                camp_expiry = gr.Textbox(label="Expiry (ISO)")
                camp_btn = gr.Button("Send Campaign")
                camp_out = gr.JSON()
                camp_btn.click(send_campaign, inputs=[camp_name, camp_phone, camp_msg, camp_code, camp_expiry, chat, gr.Checkbox(value=True)], outputs=[chat, camp_out])

                gr.Markdown("### Analytics")
                metrics = gr.Textbox(label="Metrics (comma-separated)", value="footfall,revenue")
                period = gr.Textbox(label="Period", value="2025-Q3")
                analytics_btn = gr.Button("Get Analytics")
                analytics_out = gr.JSON()
                analytics_btn.click(get_analytics, inputs=[b_id, metrics, period, chat, gr.Checkbox(value=True)], outputs=[chat, analytics_out])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=8443, show_error=True)
