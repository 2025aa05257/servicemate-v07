"""Conversation manager: one ServiceMate instance per (customer, session).

Per turn (agent lifecycle, Task 1d):
  understand (nlu.understand)  ->  plan (route + slot filling)  ->
  act (tools / ReAct)  ->  observe (tool results)  ->  respond (templates or
  LLM wording) -> guard (no false success) -> save state.

Orchestration patterns (Task 1c):
  workflow : greetings, refusals, confirmations, memory commands  (no LLM agent)
  router   : single read tool (warranty, visit status, appliances, policy)
  agent    : ReAct loop for book / cancel / reschedule and multi-step requests
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from . import (baseline, budget, config, db, lang, llm, logger, ltm, nlu, react, rules, stm, tools)
from .state import ConversationState
from .templates import t

AGENT_INTENTS = {"book_visit", "cancel_visit", "reschedule_visit"}
ROUTER_INTENTS = {"check_warranty", "visit_status", "list_appliances", "policy_question"}
WORKFLOW_INTENTS = {"greeting", "out_of_scope", "memory_save", "memory_forget", "memory_recall"}

SUCCESS_CLAIM = re.compile(r"\b((has|have) been (successfully )?(booked|cancelled|canceled|moved|rescheduled|confirmed)|"
                           r"is now (booked|cancelled|moved)|successfully (booked|cancelled|moved|rescheduled)|"
                           r"is confirmed|booked for you|i have (booked|cancelled|moved)|i've (booked|cancelled|moved)|"
                           r"book ho gaya|cancel ho gaya|book kar diya|cancel kar diya|shift kar diya)\b", re.I)
PREF_LABEL = {"preferred_window": "preferred time", "preferred_language": "preferred language",
              "preferred_day": "preferred day", "contact_note": "note"}

FAST_GREETING = re.compile(r"^\s*(hi|hello|hey|namaste|namaskar|good (morning|afternoon|evening))\W*$", re.I)
FAST_THANKS = re.compile(r"^\s*(thanks|thank you|thx|dhanyavaad|shukriya|ok thanks|bye)\W*$", re.I)
FAST_RECALL = re.compile(r"what do you (remember|know) about me|mere baare mein (kya )?(yaad|pata)", re.I)


class ServiceMate:
    def __init__(self, customer_id: str, session_id: str, session_date: str):
        self.cfg = config.CFG
        import random
        random.seed(f"{self.cfg.seed}-{session_id}")
        self.session_date = date.fromisoformat(session_date)
        logger.register_names(db.customer_names())
        logger.set_context(session=session_id, customer_id=customer_id, session_date=session_date)
        st = ConversationState.load(session_id)
        self.resumed = st is not None
        self.st = st or ConversationState(session_id, customer_id, session_date)
        if self.st.customer_id != customer_id:
            raise PermissionError("session belongs to another customer")
        self.ctx = tools.ToolContext(customer_id, session_id, self.session_date)
        db.close_past_visits(self.session_date.isoformat())   # back-office: past visits are completed
        self.turn_stats = {}
        logger.log("session_start", resumed=self.resumed, config=self.cfg.as_dict())

    # ------------------------------------------------------------------ helpers
    @property
    def lang(self):
        return self.st.language if self.cfg.hinglish_support else "en"

    def _appliances(self):
        r = tools.call("list_appliances", {}, self.ctx)
        return r["data"] if r["ok"] else []

    def _visits(self, status=None):
        r = tools.call("get_visits", {"status": status} if status else {}, self.ctx)
        return r["data"] if r["ok"] else []

    def system_prompt(self):
        v = self.cfg.system_prompt_version
        txt = (Path(self.cfg.prompts_dir) / f"system_{v}.txt").read_text()
        return txt.format(session_date=self.session_date.isoformat(), weekday=self.session_date.strftime("%A"))

    # ------------------------------------------------------------------ session level
    def opening(self) -> str:
        """First message of a session: resume an interrupted task or greet a returning customer."""
        if self.resumed and self.st.react and self.st.react.get("status") == "running":
            r = self._run_agent_resume()
            self.st.save()
            return r
        if self.resumed and self.st.pending_actions:
            return t("confirm", self.lang, items=" ".join(p["summary"] for p in self.st.pending_actions))
        lang_pref = ltm.get_fact(self.ctx.customer_id, "preferred_language")
        if lang_pref in ("hinglish", "hindi") and self.cfg.hinglish_support:
            self.st.language = "hinglish"
        eps = [i for i in ltm.all_items(self.ctx.customer_id) if i["kind"] == "episode"]
        msg = t("greeting", self.lang)
        if eps:
            msg = t("welcome_back", self.lang, last=eps[-1]["text"]) + " " + msg
        self.st.save()
        return msg

    # ------------------------------------------------------------------ turn
    def handle(self, text: str) -> str:
        st = self.st
        st.turn += 1
        logger.set_context(turn=st.turn)
        detected = lang.detect(text)
        if self.cfg.hinglish_support:
            # very short replies ("yes", "haan", "ok") keep the session's language
            if len(text.split()) > 3:
                st.language = "hinglish" if detected in ("hinglish", "hi") else "en"
            elif st.turn == 1 and detected != "en":
                st.language = "hinglish"
        st.add_message("user", text)
        logger.log("turn_start", user=text, language=detected)
        try:
            reply, route = self._route(text)
        except Exception as e:  # never crash in front of the customer
            logger.log("turn_error", detail=f"{type(e).__name__}: {e}")
            reply, route = t("honest_fail", self.lang), "error"
        st.add_message("assistant", reply)
        st.save()
        logger.log("turn_end", route=route, reply=reply, language=st.language)
        return reply

    def _guard(self, reply: str) -> str:
        """Code-level check on LLM-written text: never claim a change that did not
        happen. (Template replies are written from real tool results.)"""
        if reply and SUCCESS_CLAIM.search(reply):
            logger.log("guard_false_success", reply=reply)
            return t("honest_fail", self.lang)
        return reply

    def _route(self, text: str):
        st = self.st
        self.turn_stats = {"executed_ok": 0}
        prefix = ""
        # 1. workflow: pending confirmation of a change
        if st.pending_actions:
            if lang.is_yes(text):
                return self._execute_pending(), "workflow:confirm"
            if lang.is_no(text):
                st.pending_actions = []
                for tk in st.open_tasks():
                    if tk["status"] == "staged":
                        tk["status"] = "dropped"
                return t("declined", self.lang), "workflow:decline"
            st.pending_actions = []
            for tk in st.open_tasks():
                if tk["status"] == "staged":
                    tk["status"] = "collecting"
            prefix = t("dropped_pending", self.lang) + " "
        elif (lang.is_yes(text) or lang.is_no(text)) and not st.pending_memory:
            ot = [x for x in st.open_tasks() if x["status"] == "collecting"]
            if ot:
                appl = self._appliances()
                miss = self._missing(ot[-1], appl)
                if miss:
                    return self._ask(miss[0], ot[-1], appl), "workflow:reask"
            return t("nothing_pending", self.lang), "workflow:nothing_pending"
        # 2. workflow: pending consent to save a preference
        if st.pending_memory:
            pm, st.pending_memory = st.pending_memory, None
            if lang.is_yes(text):
                old = ltm.upsert_fact(self.ctx.customer_id, pm["key"], pm["value"], st.session_id,
                                      self.session_date, source=f"{pm['session']}:{pm['turn']}")
                lbl = PREF_LABEL.get(pm["key"], pm["key"])
                if old and old != pm["value"]:
                    return t("updated", self.lang, key=lbl, value=pm["value"], old=old), "workflow:memory"
                return t("saved", self.lang, key=lbl, value=pm["value"]), "workflow:memory"
            if lang.is_no(text):
                return t("not_saved", self.lang), "workflow:memory"
        # 3. optional fast path (optimisation, Task 5b): skip the LLM for trivial turns
        if self.cfg.optimize:
            if FAST_GREETING.match(text) or FAST_THANKS.match(text):
                return prefix + t("greeting", self.lang), "fast:greeting"
            if FAST_RECALL.search(text):
                return prefix + self._recall(), "fast:recall"
        # 4. understand
        appliances = self._appliances()
        visit_ids = {v["visit_id"] for v in self._visits()}
        tu, info = nlu.understand(text, self.ctx, appliances, visit_ids, st.view())
        replies, routes = [], []
        agent_tasks = []
        names = [i.name for i in tu.intents]
        open_tasks = st.open_tasks()
        # a bare answer ("tomorrow evening", "kal shaam") to an open question fills that task
        if open_tasks and set(names) <= {"out_of_scope", "greeting"} | {open_tasks[0]["intent"]}:
            merged = {}
            for it in tu.intents:
                merged.update({k: v for k, v in it.slots.model_dump().items() if v})
            self._fill_from_text(merged, text, appliances)
            if merged:
                tu.intents = [nlu.Intent(name=open_tasks[0]["intent"], slots=nlu.Slots(**{
                    k: v for k, v in merged.items() if k in nlu.SLOT_NAMES}))]
        for it in tu.intents:
            n = it.name
            slots = it.slots.model_dump()
            if n == "out_of_scope":
                replies.append(t("oos", self.lang)); routes.append("workflow:oos")
            elif n == "greeting":
                if len(tu.intents) == 1:
                    replies.append(t("greeting", self.lang))
                routes.append("workflow:greeting")
            elif n == "memory_recall":
                replies.append(self._recall()); routes.append("workflow:memory")
            elif n == "memory_forget":
                replies.append(self._forget(slots, text)); routes.append("workflow:memory")
            elif n == "memory_save":
                replies.append(self._ask_consent(slots, text)); routes.append("workflow:memory")
            elif n in ROUTER_INTENTS:
                replies.append(self._router(n, slots, appliances)); routes.append("router:" + n)
            elif n in AGENT_INTENTS:
                task = self._merge_task(n, slots, text, appliances)
                rej = info.get("rejected", {})
                if rej:
                    # the customer named a record that is not theirs / does not exist:
                    # say so and ask, never substitute another record silently
                    task["no_autofill"] = True
                    what = rej.get("visit_id") or rej.get("appliance_id")
                    replies.append(t("not_found", self.lang, what=what))
                miss = self._missing(task, appliances)
                if miss:
                    replies.append(self._ask(miss[0], task, appliances)); routes.append("ask:" + miss[0])
                else:
                    task["status"] = "ready"
                    agent_tasks.append(task)
        if agent_tasks:
            replies.append(self._run_agent(agent_tasks, text)); routes.append("agent:" + self.cfg.agent_mode)
        if not replies:
            replies.append(t("greeting", self.lang))
        # refused something but a task is still waiting for details: re-ask, keep the thread
        if routes and all(r == "workflow:oos" for r in routes):
            ot = [x for x in st.open_tasks() if x["status"] == "collecting"]
            if ot:
                miss = self._missing(ot[-1], appliances)
                if miss:
                    replies.append(self._ask(miss[0], ot[-1], appliances))
        return prefix + " ".join(r for r in replies if r), "+".join(routes) or "none"

    # ------------------------------------------------------------------ slot filling
    def _fill_from_text(self, slots: dict, text: str, appliances):
        d = None
        if self.cfg.date_grounding:
            from . import dates
            d = dates.resolve_date(text, self.session_date)
            w = dates.resolve_window(text)
            if d and not slots.get("date"):
                slots["date"] = d
            if w and not slots.get("window"):
                slots["window"] = w
        low = text.lower()
        for word, typ in rules.TYPE_SYNONYMS.items():
            if re.search(rf"\b{re.escape(word)}\b", low) and not slots.get("appliance_type"):
                slots["appliance_type"] = typ
        m = re.search(r"\b(A\d{3})\b", text.upper())
        if m and not slots.get("appliance_id"):
            slots["appliance_id"] = m.group(1)
        m = re.search(r"\b(V\d{4})\b", text.upper())
        if m and not slots.get("visit_id"):
            slots["visit_id"] = m.group(1)

    def _merge_task(self, intent, slots, text, appliances):
        st = self.st
        task = next((x for x in st.open_tasks() if x["intent"] == intent), None)
        if task is None:
            task = {"intent": intent, "slots": {}, "status": "collecting", "notes": []}
            st.tasks.append(task)
        for k, v in slots.items():
            if v and k in ("appliance_id", "appliance_type", "date", "window", "visit_id", "issue"):
                task["slots"][k] = v
        if task["status"] in ("ready", "staged"):
            task["status"] = "collecting"
        return task

    def _missing(self, task, appliances):
        s = task["slots"]
        # resolve appliance from its type when the customer has only one of that type
        if not s.get("appliance_id") and s.get("appliance_type") and not task.get("no_autofill"):
            same = [a for a in appliances if a["type"] == s["appliance_type"]]
            if len(same) == 1:
                s["appliance_id"] = same[0]["appliance_id"]
        if not s.get("appliance_id") and task["intent"] == "book_visit" and len(appliances) == 1:
            s["appliance_id"] = appliances[0]["appliance_id"]
        # cancel/reschedule: if exactly one open visit, that's the one
        if task["intent"] in ("cancel_visit", "reschedule_visit") and not s.get("visit_id") \
                and not task.get("no_autofill"):
            vs = self._visits("booked")
            if s.get("appliance_id"):
                vs = [v for v in vs if v["appliance_id"] == s["appliance_id"]]
            if len(vs) == 1:
                s["visit_id"] = vs[0]["visit_id"]
        # personalisation: fill the preferred window from long-term memory
        if task["intent"] in ("book_visit", "reschedule_visit") and not s.get("window") and s.get("date"):
            pref = ltm.get_fact(self.ctx.customer_id, "preferred_window")
            if pref in rules.WINDOWS:
                s["window"] = pref
                task.setdefault("notes", []).append(t("used_pref", self.lang, value=pref))
                logger.log("memory_used", key="preferred_window")
        return nlu.missing_slots(task["intent"], s)

    def _ask(self, slot, task, appliances):
        if slot == "appliance_id":
            opts = [a for a in appliances if not task["slots"].get("appliance_type")
                    or a["type"] == task["slots"]["appliance_type"]] or appliances
            return t("ask_appliance_id", self.lang,
                     options=", ".join(f"{a['appliance_id']} ({a['type'].replace('_', ' ')} {a['brand']})" for a in opts))
        if slot == "visit_id":
            vs = self._visits("booked")
            if not vs:
                task["status"] = "failed"
                return t("no_open_visits", self.lang)
            return t("ask_visit_id", self.lang, options=", ".join(
                f"{v['visit_id']} ({v['date']} {v['window']})" for v in vs))
        return t("ask_" + slot, self.lang)

    # ------------------------------------------------------------------ router (single tool)
    def _router(self, intent, slots, appliances):
        L = self.lang
        if intent == "list_appliances":
            return t("appliances", L, items=", ".join(f"{a['appliance_id']} {a['type'].replace('_', ' ')} "
                                                       f"({a['brand']} {a['model']})" for a in appliances))
        if intent == "visit_status":
            r = tools.call("get_visits", {}, self.ctx)
            if not r["ok"]:
                return t("tool_down", L)
            vs = [v for v in r["data"] if v["status"] == "booked"] or r["data"]
            if slots.get("visit_id"):
                vs = [v for v in vs if v["visit_id"] == slots["visit_id"]] or vs
            if not vs:
                return t("no_visits", L)
            return t("visits", L, items="; ".join(f"{v['visit_id']} {v['date']} {v['window']} - {v['status']}"
                                                  f" ({v['issue']})" for v in vs))
        if intent == "policy_question":
            topic = slots.get("policy_topic")
            if not topic:
                return t("ask_policy_topic", L)
            r = tools.call("get_policy", {"topic": topic}, self.ctx)
            if not r["ok"]:
                return t("tool_down", L)
            return rules.POLICIES_HI.get(topic, r["data"]["text"]) if L == "hinglish" else r["data"]["text"]
        if intent == "check_warranty":
            aid = slots.get("appliance_id")
            if not aid and slots.get("appliance_type"):
                same = [a for a in appliances if a["type"] == slots["appliance_type"]]
                aid = same[0]["appliance_id"] if len(same) == 1 else None
            if not aid and len(appliances) == 1:
                aid = appliances[0]["appliance_id"]
            if not aid:
                return t("ask_appliance_id", L, options=", ".join(
                    f"{a['appliance_id']} ({a['type'].replace('_', ' ')})" for a in appliances))
            r = tools.call("check_warranty", {"appliance_id": aid}, self.ctx)
            if not r["ok"]:
                return t("tool_down", L) if r["error_code"] == "BACKEND_UNAVAILABLE" else r["message"]
            d = r["data"]
            return t("warranty", L, type=d["appliance_type"].replace("_", " "), appliance_id=d["appliance_id"],
                     status=t("in_w" if d["in_warranty"] else "out_w", L), until=d["warranty_until"], fee=d["visit_fee"])
        return t("honest_fail", L)

    # ------------------------------------------------------------------ agent (ReAct / baseline)
    def _goal(self, tasks):
        parts = []
        for tk in tasks:
            s = {k: v for k, v in tk["slots"].items() if v}
            parts.append(f"{tk['intent']} {s}")
        return "; ".join(parts)

    def _context(self, text, goal, tool_names, system):
        st = self.st
        mem = ltm.retrieve(self.ctx.customer_id, text + " " + goal, self.session_date)
        s = stm.build(st)
        tool_txt = tools.schema_text(tool_names)
        packed = budget.assemble({"system": system, "tools": tool_txt, "state": str(st.view()),
                                  "goal": goal + " " + text},
                                 [m["text"] for m in mem], s["summary"], s["recent"][:-1], label="react")
        ctx_lines = [f"Task state: {st.view()}"]
        if packed["memory"]:
            ctx_lines.append("Long-term memory: " + " | ".join(packed["memory"]))
        if packed["summary"]:
            ctx_lines.append(packed["summary"])
        if packed["history"]:
            ctx_lines.append("Recent conversation:\n" + "\n".join(packed["history"]))
        ctx_lines.append(f"Customer's latest message: {text}")
        ctx_lines.append("Reply language: " + ("Hinglish (Roman script)" if self.lang == "hinglish" else "English"))
        return "\n".join(ctx_lines)

    def _tool_names(self, tasks):
        if not self.cfg.optimize:
            return list(tools.TOOLS)
        names = []
        for tk in tasks:
            for n in tools.INTENT_TOOLS.get(tk["intent"], []):
                if n not in names:
                    names.append(n)
        return names

    def _run_agent(self, tasks, text):
        goal = self._goal(tasks)
        names = self._tool_names(tasks)
        system = self.system_prompt()
        context = self._context(text, goal, names, system)
        meta = {"tasks": [{"intent": x["intent"], "slots": x["slots"]} for x in tasks], "lang": self.lang}
        runner = baseline.run if self.cfg.agent_mode == "baseline" else react.run
        res = runner(goal, meta, self.ctx, self.st, system, context, names)
        return self._after_agent(res, tasks)

    def _run_agent_resume(self):
        r = self.st.react
        tasks = [x for x in self.st.open_tasks() if x["status"] == "ready"]
        res = react.run(r["goal"], r["goal_meta"], self.ctx, self.st, self.system_prompt(),
                        r.get("context", ""), r.get("tool_names") or list(tools.TOOLS))
        return t("resume", self.lang) + " " + self._after_agent(res, tasks)

    def _after_agent(self, res, tasks):
        L = self.lang
        notes = " ".join(n for tk in tasks for n in tk.get("notes", []))
        for tk in tasks:
            tk["notes"] = []
        if res["staged"]:
            self.st.pending_actions = res["staged"]
            for tk in tasks:
                tk["status"] = "staged"
            if res["final"]:
                self._guard(res["final"])   # log any over-claim even though we do not show it
            return (notes + " " if notes else "") + t("confirm", L, items=" ".join(s["summary"] for s in res["staged"]))
        if res["status"] == "backend_down":
            for tk in tasks:
                tk["status"] = "collecting"
            return t("tool_down", L)
        if res["final"] and res["status"] == "final":
            # no change staged: e.g. slot full -> alternatives offered; keep collecting
            for tk in tasks:
                tk["status"] = "collecting"
                if tk["intent"] in ("book_visit", "reschedule_visit"):
                    tk["slots"].pop("date", None)
                    tk["slots"].pop("window", None)
            return self._guard(res["final"])
        # plan failed (tool error / step limit / unparseable): nothing was changed.
        # Keep the task open so the customer can give another date or retry.
        for tk in tasks:
            tk["status"] = "collecting"
            if tk["intent"] in ("book_visit", "reschedule_visit"):
                tk["slots"].pop("date", None)
                tk["slots"].pop("window", None)
        if res["final"]:
            self._guard(res["final"])   # logs an over-claim if the model made one
        return t("honest_fail", L)

    def _execute_pending(self):
        L = self.lang
        out = []
        for p in self.st.pending_actions:
            r = tools.call(p["tool"], p["args"], self.ctx, execute=True, key=p["key"])
            if r["ok"]:
                d = r["data"]
                if r.get("duplicate"):
                    out.append(t("duplicate", L, detail=f"{d.get('visit_id')} {d.get('status')}"))
                    continue
                self.turn_stats["executed_ok"] += 1
                self.turn_stats["template_done"] = True
                if p["tool"] == "book_visit":
                    out.append(t("done_book", L, **d))
                    ltm.add_episode(self.ctx.customer_id, self.st.session_id, self.session_date, "visit_booked",
                                    f"booked visit {d['visit_id']} for {p['args']['appliance_id']} on {d['date']} "
                                    f"{d['window']} (issue: {p['args']['issue']})", 0.7)
                elif p["tool"] == "cancel_visit":
                    out.append(t("done_cancel", L, **d))
                    ltm.add_episode(self.ctx.customer_id, self.st.session_id, self.session_date, "visit_cancelled",
                                    f"cancelled visit {d['visit_id']}", 0.5)
                else:
                    out.append(t("done_reschedule", L, **d))
                    ltm.add_episode(self.ctx.customer_id, self.st.session_id, self.session_date, "visit_moved",
                                    f"moved visit {d['visit_id']} to {d['date']} {d['window']}", 0.5)
                self.st.done.append({"tool": p["tool"], "result": d})
            else:
                reason = "the booking system is not responding" if r["error_code"] == "BACKEND_UNAVAILABLE" \
                    else r["message"]
                out.append(t("action_failed", L, summary=p["summary"], reason=reason))
        ok_all = self.turn_stats["executed_ok"] > 0
        for tk in self.st.open_tasks():
            if tk["status"] == "staged":
                tk["status"] = "done" if ok_all else "failed"
        self.st.pending_actions = []
        self.st.react = None
        return " ".join(out)

    # ------------------------------------------------------------------ memory workflows
    def _recall(self):
        d = ltm.describe(self.ctx.customer_id)
        logger.log("memory_recall", n_prefs=len(d["preferences"]), n_events=len(d["past_events"]))
        if not d["preferences"] and not d["past_events"]:
            return t("recall_empty", self.lang)
        return t("recall", self.lang, prefs="; ".join(d["preferences"]) or "none",
                 events="; ".join(d["past_events"]) or "none")

    def _ask_consent(self, slots, text):
        key, value = slots.get("memory_key"), slots.get("memory_value")
        if not value:
            from . import dates
            w = dates.resolve_window(text)
            if w:
                key, value = "preferred_window", w
            elif re.search(r"hinglish|hindi", text, re.I):
                key, value = "preferred_language", "hinglish"
        if not key or not value:
            return t("honest_fail", self.lang)
        if key not in ltm.PREF_KEYS:
            key = "contact_note"
        self.st.pending_memory = {"key": key, "value": value, "session": self.st.session_id, "turn": self.st.turn}
        return t("consent", self.lang, key=PREF_LABEL.get(key, key), value=value)

    def _forget(self, slots, text):
        everything = bool(re.search(r"\b(everything|all|sab kuch|sabkuch|sab)\b", text, re.I))
        targets, removed, values, sources = ltm.forget(self.ctx.customer_id, key=slots.get("memory_key"),
                                                       text=text, everything=everything)
        ltm.scrub_state_dict(self.st.__dict__, values, sources)
        if not targets:
            return t("forget_none", self.lang)
        what = ", ".join(sorted({x["key"].replace("_", " ") for x in targets}))
        return t("forgot", self.lang, what=what)
