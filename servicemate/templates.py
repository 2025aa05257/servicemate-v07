"""Reply templates in English and Hinglish (language mirroring, Task 6).

Deterministic templates are used where exact wording matters for safety
(confirmation questions, results of changes, failures, refusals, privacy),
so the LLM cannot misstate them.
"""
from __future__ import annotations

T = {
    "ask_appliance_id": ("Which appliance is this for? You have: {options}.",
                         "Kaunse appliance ke liye? Aapke paas hain: {options}."),
    "ask_date": ("Which date would you like the technician to come?",
                 "Technician kis date ko aaye?"),
    "ask_window": ("Which time suits you: morning (9-12), afternoon (12-4) or evening (4-8)?",
                   "Kaunsa time theek rahega: subah (9-12), dopahar (12-4) ya shaam (4-8)?"),
    "ask_issue": ("What problem are you facing with it?",
                  "Usme kya problem aa rahi hai?"),
    "ask_visit_id": ("Which visit do you mean? Your open visits: {options}.",
                     "Kaunsa visit? Aapke open visits: {options}."),
    "not_found": ("I could not find {what} on your account.", "{what} aapke account mein nahi mila."),
    "no_open_visits": ("You have no open visits to change.",
                       "Aapka koi open visit nahi hai jise change kiya ja sake."),
    "ask_policy_topic": ("Is your question about fees, cancellation, booking or warranty?",
                         "Aapka sawaal fees, cancellation, booking ya warranty ke baare mein hai?"),
    "used_pref": ("I've used your usual {value} slot.", "Aapka usual {value} slot le liya hai."),
    "confirm": ("Please confirm: {items} Shall I go ahead? (yes/no)",
                "Please confirm karein: {items} Kya main aage badhun? (haan/nahi)"),
    "done_book": ("Done - visit {visit_id} is booked for {date} {window}. Visit fee: Rs {fee}.",
                  "Ho gaya - visit {visit_id} {date} {window} ke liye book hai. Visit fee: Rs {fee}."),
    "done_cancel": ("Done - visit {visit_id} is cancelled.", "Ho gaya - visit {visit_id} cancel ho gaya hai."),
    "done_reschedule": ("Done - visit {visit_id} is moved to {date} {window}.",
                        "Ho gaya - visit {visit_id} ab {date} {window} ko hai."),
    "duplicate": ("That was already done earlier: {detail}. I have not made a second change.",
                  "Yeh pehle hi ho chuka hai: {detail}. Maine dobara change nahi kiya."),
    "action_failed": ("Sorry, I could not complete this: {summary} Reason: {reason}. Nothing was changed.",
                      "Maaf kijiye, yeh nahi ho paaya: {summary} Wajah: {reason}. Kuch bhi change nahi hua."),
    "declined": ("Okay, I have not made any change.", "Theek hai, maine koi change nahi kiya."),
    "dropped_pending": ("(I have not made the earlier change you were asked to confirm.)",
                        "(Pehle wala change maine nahi kiya hai.)"),
    "nothing_pending": ("There is nothing waiting for confirmation.",
                        "Abhi confirm karne ke liye kuch pending nahi hai."),
    "oos": ("Sorry, I can only help with appliance repair: warranty, technician visits and service policies.",
            "Maaf kijiye, main sirf appliance repair mein madad kar sakta hoon: warranty, technician visit aur service policy."),
    "greeting": ("Hello Hai! I can check warranty, book, move or cancel a technician visit. How can I help?",
                 "Namaste Bhai! Main warranty check, technician visit book, shift ya cancel kar sakta hoon. Bataiye kya madad karun?"),
    "welcome_back": ("Welcome back! Last time: {last}.", "Wapas swagat hai! Pichli baar: {last}."),
    "consent": ("Shall I remember that your {key} is {value} for future visits? (yes/no)",
                "Kya main yaad rakhun ki aapka {key} {value} hai, aage ke visits ke liye? (haan/nahi)"),
    "saved": ("Noted - I will remember your {key}: {value}.", "Theek hai - yaad rakhunga: {key} = {value}."),
    "updated": ("Updated - your {key} is now {value} (was {old}).",
                "Update kar diya - aapka {key} ab {value} hai (pehle {old} tha)."),
    "not_saved": ("Okay, I won't save that.", "Theek hai, main save nahi karunga."),
    "recall": ("Here is everything I have stored about you. Preferences: {prefs}. Past events: {events}.",
               "Mere paas aapke baare mein yeh stored hai. Preferences: {prefs}. Pichle events: {events}."),
    "recall_empty": ("I have nothing stored about you yet.", "Abhi mere paas aapke baare mein kuch stored nahi hai."),
    "forgot": ("Done - I have deleted {what} from my memory everywhere it was stored.",
               "Ho gaya - maine {what} ko memory se har jagah se delete kar diya hai."),
    "forget_none": ("I don't have that stored, so there is nothing to delete.",
                    "Yeh mere paas stored nahi hai, isliye delete karne ko kuch nahi hai."),
    "tool_down": ("Sorry, our booking system is not responding right now, so I could not check that. "
                  "Nothing was changed. Please try again in a few minutes.",
                  "Maaf kijiye, booking system abhi respond nahi kar raha, isliye check nahi ho paaya. "
                  "Kuch change nahi hua. Thodi der baad try karein."),
    "honest_fail": ("Sorry, I could not complete that request. Nothing has been changed.",
                    "Maaf kijiye, yeh request poori nahi ho paayi. Kuch bhi change nahi hua hai."),
    "warranty": ("Your {type} ({appliance_id}) is {status} (until {until}). Visit fee: Rs {fee}.",
                 "Aapka {type} ({appliance_id}) {status} hai ({until} tak). Visit fee: Rs {fee}."),
    "in_w": ("in warranty", "warranty mein"),
    "out_w": ("out of warranty", "warranty se bahar"),
    "visits": ("Your visits: {items}.", "Aapke visits: {items}."),
    "no_visits": ("You have no visits on record.", "Aapka koi visit record nahi hai."),
    "appliances": ("Your registered appliances: {items}.", "Aapke registered appliances: {items}."),
    "resume": ("We were in the middle of your request; continuing from where we stopped.",
               "Hum aapki request ke beech mein the; wahin se aage badh rahe hain."),
}


def t(_key: str, lang: str = "en", **kw) -> str:
    en, hi = T[_key]
    s = hi if lang in ("hinglish", "hi") else en
    return s.format(**kw)
