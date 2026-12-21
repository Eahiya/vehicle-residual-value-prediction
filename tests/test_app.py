"""Run every Streamlit page headlessly and check it renders without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

from vrv import config as C

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained")
PAGES = ["value_my_car", "check_listing", "compare_cars", "batch_valuation", "value_over_time",
         "deal_finder", "market_explorer", "model_performance", "method_and_limits"]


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
    at = run("value_over_time")
    at.toggle[0].set_value(True).run()
    assert not at.exception


def test_deal_finder_all_listings():
    at = run("deal_finder")
    at.selectbox[0].set_value("All listings").run()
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
