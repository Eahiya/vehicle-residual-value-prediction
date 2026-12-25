"""Run every Streamlit page headlessly and check it renders without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

from vrv import config as C

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained")
PAGES = ["value_my_car", "check_listing", "compare_cars", "batch_valuation", "value_by_age",
         "market_explorer", "model_performance", "method_and_limits", "budget_finder",
         "shortlist", "ownership_cost", "upgrade_planner", "guess_the_price"]


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(C.ROOT / "app" / "pages" / f"{page}.py"), default_timeout=60)
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run(page)
    assert not at.exception, at.exception
    assert at.title


def test_value_my_car_changes_with_model():
    at = run("value_my_car")
    before = [m.value for m in at.markdown if "vr-price" in m.value]
    at.selectbox[0].set_value("Audi Q7").run()
    after = [m.value for m in at.markdown if "vr-price" in m.value]
    assert not at.exception
    assert before and after and before != after


def test_value_over_time_actual_listings_toggle():
    at = run("value_by_age")
    at.toggle(key="vot_actual").set_value(True).run()
    assert not at.exception


def test_deal_finder_all_listings():
    at = run("market_explorer")
    at.selectbox(key="df_flag").set_value("All listings").run()
    assert not at.exception
    assert at.dataframe


def test_check_listing_verdict_changes():
    at = run("check_listing")
    at.number_input(key="chk_price").set_value(200.0).run()
    assert not at.exception
    assert any("Asks more" in m.value for m in at.markdown)


def test_compare_three_cars():
    at = run("compare_cars")
    at.radio(key="cmp_n").set_value(3).run()
    assert not at.exception
    assert at.dataframe


def test_batch_sample_values_rows():
    at = run("batch_valuation")
    assert not at.exception
    assert any("12 of 12 rows valued" in m.value for m in at.markdown)


def test_full_app_navigation_runs():
    """Home is the default page; its page links only resolve inside the full app's navigation."""
    at = AppTest.from_file(str(C.ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("luxury" in t.value.lower() for t in at.title)


def test_shortlist_add_from_value_my_car_then_view():
    at = run("value_my_car")
    at.button(key="vmc_add").click().run()
    assert not at.exception
    saved = at.session_state["shortlist"]
    assert len(saved) == 1 and saved[0]["low"] <= saved[0]["estimate"] <= saved[0]["high"]
    assert at.button(key="vmc_add").disabled  # same car cannot be added twice
    sl = AppTest.from_file(str(C.ROOT / "app" / "pages" / "shortlist.py"), default_timeout=60)
    sl.session_state["shortlist"] = saved
    sl.run()
    assert not sl.exception and sl.dataframe
    sl.button(key="sl_clear").click().run()
    assert sl.session_state["shortlist"] == []


def test_shortlist_empty_state():
    at = run("shortlist")
    assert not at.exception
    assert any("empty" in i.value for i in at.info)


def test_budget_finder_low_budget_warns_and_sort_works():
    at = run("budget_finder")
    at.radio(key="bf_sort").set_value("Least value lost per year").run()
    assert not at.exception and at.dataframe
    at.number_input(key="bf_budget").set_value(3.0).run()
    assert not at.exception and at.warning


def test_price_map_without_mark():
    at = run("value_by_age")
    at.toggle(key="pm_mark").set_value(False).run()
    assert not at.exception


def test_ownership_cost_no_loan_and_underwater():
    at = run("ownership_cost")
    at.slider(key="oc_down").set_value(100).run()
    assert not at.exception and any("No loan" in i.value for i in at.info)
    at.slider(key="oc_down").set_value(0).run()
    at.select_slider(key="oc_months").set_value(84).run()
    assert not at.exception and at.warning  # zero down, long loan: owed exceeds value early on


def test_upgrade_planner_same_car_stops():
    at = run("upgrade_planner")
    assert not at.exception and at.metric is not None
    at.selectbox(key="up_target").set_value("Mercedes-Benz C-Class").run()
    at.slider(key="up_tage_Mercedes-Benz C-Class").set_value(8).run()
    assert not at.exception and any("nothing to upgrade" in i.value for i in at.info)


def test_guess_the_price_round_and_next():
    at = run("guess_the_price")
    at.number_input(key="gp_input").set_value(25.0)
    at.button[0].click().run()
    assert not at.exception
    h = at.session_state["gp_history"]
    assert len(h) == 1 and h[0]["you"] == 25e5 and h[0]["actual"] > 0
    at.button(key="gp_next").click().run()
    assert not at.exception and at.session_state["gp_pos"] == 1 and at.session_state["gp_guess"] is None


def test_shareable_link_round_trip():
    at = AppTest.from_file(str(C.ROOT / "app" / "pages" / "value_my_car.py"), default_timeout=60)
    at.query_params.update({"model": "Audi Q7", "age": "7", "km": "88000", "fuel": "Diesel", "seller": "Individual"})
    at.run()
    assert not at.exception
    assert at.selectbox(key="vmc_model").value == "Audi Q7"
    assert at.slider(key="vmc_age").value == 7
    assert at.number_input(key="vmc_km_Audi Q7").value == 88000
    assert at.radio(key="vmc_seller").value == "Individual"
    # the page writes the current details back into the address
    at.slider(key="vmc_age").set_value(9).run()
    assert at.query_params["age"] == ["9"] or at.query_params["age"] == "9"


def test_bad_link_values_fall_back_safely():
    at = AppTest.from_file(str(C.ROOT / "app" / "pages" / "check_listing.py"), default_timeout=60)
    at.query_params.update({"model": "Not A Car", "age": "999", "km": "lots", "fuel": "Steam", "price": "-4"})
    at.run()
    assert not at.exception
    assert at.selectbox(key="chk_model").value == "BMW 5 Series"
    assert at.number_input(key="chk_price").value == 25.0
