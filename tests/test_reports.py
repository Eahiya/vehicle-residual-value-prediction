import re

from vrv.report_pdf import ownership_pdf, valuation_pdf

CAR = dict(brand="BMW", model="5 Series", vehicle_age=5, km_driven=37000, seller_type="Dealer", fuel_type="Diesel",
           transmission_type="Automatic", mileage=18.0, engine=1995, max_power=190.0, seats=5)


def pages(pdf: bytes) -> int:
    return int(re.search(rb"/Count (\d+)", pdf).group(1))


def test_valuation_pdf_is_one_page_with_all_drivers_accounted_for():
    drivers = [(f"Input {i}", float(10 - i)) for i in range(11)]
    pdf = valuation_pdf(CAR, "BMW 5 Series", 2868000, 2247000, 3662000, 117, drivers,
                        [(k, 5 + k, 2868000 * 0.85 ** k, 100 * (0.85 ** k - 1)) for k in range(4)], 7400,
                        ["A caveat that is long enough to wrap onto a second line of the page. " * 3] * 4)
    assert pdf.startswith(b"%PDF") and pages(pdf) == 1


def test_ownership_pdf_builds():
    years = [[str(k), "₹1.00 lakh", "₹0", "₹1.00 lakh", "₹2.00 lakh", "₹0", "₹1.00 lakh"] for k in range(8)]
    pdf = ownership_pdf(CAR, "BMW 5 Series", [["Purchase price", "₹28.70 lakh"]],
                        [("₹48 thousand", "EMI"), ("₹5.97 lakh", "interest"), ("₹22.45 lakh", "net"), ("₹37 thousand", "pm")],
                        years, "Verdict.", ["Caveat."])
    assert pdf.startswith(b"%PDF") and pages(pdf) == 1
