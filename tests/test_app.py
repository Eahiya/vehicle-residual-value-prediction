"""Run every Streamlit page headlessly and check it renders without exceptions."""
import pytest
from streamlit.testing.v1 import AppTest

from vrv import config as C

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained")
PAGES = ["value_my_car", "value_over_time", "deal_finder", "method_and_limits"]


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
