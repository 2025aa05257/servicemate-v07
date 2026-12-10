"""Unit tests (run: SM_BACKEND=mock pytest -q). They need no GPU."""
import os
from datetime import date

os.environ.setdefault("SM_BACKEND", "mock")
os.environ["SM_DB"] = "/tmp/servicemate_test.db"
os.environ["SM_LOG"] = "/tmp/servicemate_test.jsonl"

import pytest  # noqa: E402

from servicemate import config, dates, db, lang, ltm, tools  # noqa: E402

config.reload()
D = date(2026, 12, 1)  # Tuesday


@pytest.fixture(autouse=True)
def fresh():
    db.reset(write_seed_file=False)


def ctx(c="C001"):
    return tools.ToolContext(c, "unit", D)


def test_dates_english_and_hinglish():
    assert dates.resolve_date("tomorrow evening", D) == "2026-12-02"
    assert dates.resolve_date("kal shaam ko", D) == "2026-12-02"
    assert dates.resolve_date("parso subah", D) == "2026-12-03"
    assert dates.resolve_date("next monday", D) == "2026-12-07"
    assert dates.resolve_date("shukravaar ko", D) == "2026-12-04"
    assert dates.resolve_date("on 3rd december", D) == "2026-12-03"
    assert dates.resolve_window("shaam ko 5 baje") == "evening"
    assert dates.resolve_window("at 10 am") == "morning"


def test_language_detection():
    assert lang.detect("Mera AC thanda nahi kar raha") == "hinglish"
    assert lang.detect("What do you remember about me?") == "en"
    assert lang.detect("मेरा फ्रिज खराब है") == "hi"
    assert lang.is_yes("haan kar do") and lang.is_yes("yes") and not lang.is_yes("nahi")
    assert lang.is_no("mat karo") and lang.is_no("no")


def test_write_is_only_staged_until_execute():
    r = tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-02", "window": "morning"}, ctx())
    slot = r["data"]["available"][0]["slot_id"]
    st = tools.call("book_visit", {"appliance_id": "A101", "slot_id": slot, "issue": "not cooling"}, ctx())
    assert st["status"] == "needs_confirmation"
    assert not [v for v in db.snapshot_visits() if v["appliance_id"] == "A101"]


def test_idempotent_execute():
    slot = tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-02"}, ctx())["data"]["available"][0]["slot_id"]
    a = {"appliance_id": "A101", "slot_id": slot, "issue": "not cooling"}
    k = tools.idem_key(ctx(), "book_visit", a)
    r1 = tools.call("book_visit", a, ctx(), execute=True, key=k)
    r2 = tools.call("book_visit", a, ctx(), execute=True, key=k)
    assert r1["ok"] and r2.get("duplicate")
    assert len([v for v in db.snapshot_visits() if v["appliance_id"] == "A101"]) == 1


def test_ownership_enforced():
    assert tools.call("check_warranty", {"appliance_id": "A201"}, ctx("C001"))["error_code"] == "NOT_FOUND"
    assert tools.call("cancel_visit", {"visit_id": "V9001"}, ctx("C001"))["error_code"] == "NOT_FOUND"


def test_business_rules():
    c = ctx()
    assert tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-01"}, c)["error_code"] == "DATE_TOO_EARLY"
    assert tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-06"}, c)["error_code"] == "SUNDAY"
    assert tools.call("find_slots", {"appliance_id": "A101", "date": "2027-02-01"}, c)["error_code"] == "DATE_TOO_FAR"
    assert tools.call("cancel_visit", {"visit_id": "V9002"}, c)["error_code"] == "NOT_CHANGEABLE"
    r = tools.call("find_slots", {"appliance_id": "A101", "date": "2026-12-03", "window": "evening"}, c)
    assert r["error_code"] == "NO_SLOT" and r["alternatives"]


def test_invalid_args_and_unknown_tool():
    assert tools.call("book_visit", {"appliance_id": "fridge"}, ctx())["error_code"] == "INVALID_ARGS"
    assert tools.call("drop_table", {}, ctx())["error_code"] == "UNKNOWN_TOOL"


def test_memory_update_and_forget_everywhere():
    ltm.upsert_fact("C001", "preferred_window", "evening", "s1", "2026-12-01", source="s1:3")
    old = ltm.upsert_fact("C001", "preferred_window", "morning", "s2", "2026-12-07", source="s2:4")
    assert old == "evening" and ltm.get_fact("C001", "preferred_window") == "morning"
    targets, removed, *_ = ltm.forget("C001", key="preferred_window")
    assert removed["facts"] == 1 and ltm.get_fact("C001", "preferred_window") is None
    assert sum(ltm.audit("C001", "preferred_window").values()) == 0
    # other customers are untouched
    ltm.upsert_fact("C002", "preferred_window", "evening", "x", "2026-12-01")
    assert ltm.describe("C001")["preferences"] == []


def test_agent_never_substitutes_foreign_visit():
    from servicemate.agent import ServiceMate
    bot = ServiceMate("C002", "unit-foreign", "2026-12-01")
    r = bot.handle("Cancel visit V9002")
    assert "V9002" in r and not bot.st.pending_actions
