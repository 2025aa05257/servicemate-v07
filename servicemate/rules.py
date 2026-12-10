"""Business rules for the appliance repair desk. Enforced in code (tools.py),
never left to the LLM. The same text is exposed to customers by get_policy.
"""
from __future__ import annotations

from datetime import date, timedelta

SUPPORTED_TYPES = ["ac", "refrigerator", "washing_machine", "microwave", "water_purifier"]
TYPE_SYNONYMS = {
    "ac": "ac", "a.c": "ac", "air conditioner": "ac", "aircon": "ac",
    "fridge": "refrigerator", "refrigerator": "refrigerator", "freezer": "refrigerator",
    "washing machine": "washing_machine", "washer": "washing_machine", "washing_machine": "washing_machine",
    "kapde dhone wali machine": "washing_machine",
    "microwave": "microwave", "oven": "microwave",
    "water purifier": "water_purifier", "ro": "water_purifier", "purifier": "water_purifier",
    "water_purifier": "water_purifier",
}
WINDOWS = {"morning": "09:00-12:00", "afternoon": "12:00-16:00", "evening": "16:00-20:00"}

OUT_OF_WARRANTY_FEE = 499      # INR inspection fee, parts extra
MIN_LEAD_DAYS = 1              # earliest booking = tomorrow
MAX_LEAD_DAYS = 30             # cannot book more than 30 days ahead

POLICIES = {
    "fees": f"Visits for appliances in warranty are free. Out-of-warranty visits have a "
            f"Rs {OUT_OF_WARRANTY_FEE} inspection fee; parts are charged separately.",
    "cancellation": "Visits can be cancelled or rescheduled free of charge up to the day before the "
                    "visit. Same-day changes must be made by calling the service centre.",
    "booking": f"Visits can be booked from tomorrow up to {MAX_LEAD_DAYS} days ahead, Monday to "
               f"Saturday, in morning (9-12), afternoon (12-4) or evening (4-8) windows. One open "
               f"visit per appliance at a time.",
    "warranty": "Standard warranty is counted from the purchase date; extended warranty, if bought, "
                "is shown separately. Physical damage is not covered.",
    "appliances": "We repair ACs, refrigerators, washing machines, microwaves and water purifiers.",
}

POLICIES_HI = {
    "fees": f"Warranty wale appliances ka visit free hai. Warranty ke bahar Rs {OUT_OF_WARRANTY_FEE} inspection fee "
            f"lagti hai; parts ka charge alag hai.",
    "cancellation": "Visit ko ek din pehle tak free mein cancel ya reschedule kar sakte hain. Usi din change "
                    "ke liye service centre ko call karna hoga.",
    "booking": f"Visit kal se lekar {MAX_LEAD_DAYS} din aage tak, Monday se Saturday, subah (9-12), dopahar "
               f"(12-4) ya shaam (4-8) mein book ho sakta hai. Ek appliance ka ek hi open visit ho sakta hai.",
    "warranty": "Warranty purchase date se count hoti hai; extended warranty alag dikhayi jaati hai. Physical "
                "damage cover nahi hota.",
    "appliances": "Hum AC, fridge, washing machine, microwave aur water purifier repair karte hain.",
}


def warranty_status(appl: dict, on: date) -> dict:
    p = date.fromisoformat(appl["purchase_date"])
    m = appl["warranty_months"]
    y, mo = divmod(p.month - 1 + m, 12)
    std_end = date(p.year + y, mo + 1, min(p.day, 28))
    ext = date.fromisoformat(appl["extended_until"]) if appl.get("extended_until") else None
    end = max(std_end, ext) if ext else std_end
    return {"in_warranty": on <= end, "warranty_until": end.isoformat(),
            "type": "extended" if ext and ext > std_end else "standard"}


def check_booking_date(d: date, session: date) -> str | None:
    if d < session + timedelta(days=MIN_LEAD_DAYS):
        return "DATE_TOO_EARLY: visits can only be booked from tomorrow onwards"
    if d > session + timedelta(days=MAX_LEAD_DAYS):
        return f"DATE_TOO_FAR: visits can only be booked up to {MAX_LEAD_DAYS} days ahead"
    if d.weekday() == 6:
        return "SUNDAY: no visits on Sundays"
    return None


def check_change_allowed(visit: dict, session: date) -> str | None:
    if visit["status"] != "booked":
        return f"NOT_CHANGEABLE: visit is {visit['status']}"
    if date.fromisoformat(visit["date"]) <= session:
        return "SAME_DAY_CHANGE: same-day or past visits must be changed by calling the service centre"
    return None
