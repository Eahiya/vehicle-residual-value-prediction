"""One-page-ish PDF reports for a valuation and an ownership-cost plan (fpdf2, bundled fonts)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from fpdf import FPDF

from vrv.formatting import inr

FONTS = Path(__file__).resolve().parents[1] / "app" / "assets" / "fonts"
TEXT, MUTED, ACCENT, FILL, LINE = (26, 29, 33), (91, 99, 112), (143, 106, 30), (237, 228, 210), (217, 221, 227)


class Report(FPDF):
    def __init__(self, title: str, subtitle: str):
        super().__init__(format="A4")
        self.title_text, self.subtitle = title, subtitle
        self.add_font("Barlow", "", FONTS / "Barlow-Regular.ttf")
        self.add_font("Barlow", "B", FONTS / "Barlow-SemiBold.ttf")
        self.add_font("Head", "B", FONTS / "BarlowSemiCondensed-Bold.ttf")
        self.add_font("Rupee", "", FONTS / "Rupee-Medium.ttf")
        self.add_font("Rupee", "B", FONTS / "Rupee-Bold.ttf")
        self.set_fallback_fonts(["Rupee"])
        self.set_margins(18, 16, 18)
        self.set_auto_page_break(True, 18)
        self.add_page()
        self.set_title(title)
        self.set_creator("Luxury car values")

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Barlow", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, self.title_text, new_x="LMARGIN", new_y="NEXT")

    def footer(self):
        self.set_y(-13)
        self.set_font("Barlow", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"Luxury car values  ·  generated {dt.date.today().isoformat()}  ·  page {self.page_no()}",
                  align="C")

    # ---- building blocks
    def heading(self):
        self.set_font("Head", "B", 22)
        self.set_text_color(*TEXT)
        self.multi_cell(0, 9, self.title_text, new_x="LMARGIN", new_y="NEXT")
        self.set_font("Barlow", "", 10.5)
        self.set_text_color(*MUTED)
        self.multi_cell(0, 5.5, self.subtitle, new_x="LMARGIN", new_y="NEXT", align="L")
        self.ln(3)

    def section(self, text: str):
        self.ln(3)
        self.set_font("Head", "B", 13)
        self.set_text_color(*TEXT)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")

    def stats(self, items: list[tuple[str, str]], weights: list[float] | None = None):
        total = self.w - self.l_margin - self.r_margin
        weights = weights or [1] * len(items)
        widths = [total * w / sum(weights) for w in weights]
        y = self.get_y()
        x = self.l_margin
        for (value, label), w in zip(items, widths, strict=False):
            self.set_xy(x, y)
            self.set_font("Head", "B", 15)
            self.set_text_color(*TEXT)
            self.cell(w - 3, 7, value)
            self.set_xy(x, y + 7.5)
            self.set_font("Barlow", "", 8.5)
            self.set_text_color(*MUTED)
            self.multi_cell(w - 4, 4, label, align="L")
            x += w
        self.set_xy(self.l_margin, y + 18)

    def range_bar(self, low: float, mid: float, high: float, asking: float | None = None):
        """The same picture as the app: shaded 80% range, short gold estimate tick, tall dark asking tick."""
        lo_all = min(low, asking or low) * 0.9
        hi_all = max(high, asking or high) * 1.06
        x0, width = self.l_margin, self.w - self.l_margin - self.r_margin
        y = self.get_y() + 6

        def pos(v):
            return x0 + (v - lo_all) / (hi_all - lo_all) * width

        self.set_draw_color(*LINE)
        self.set_line_width(0.4)
        self.line(x0, y + 2, x0 + width, y + 2)
        self.set_fill_color(*FILL)
        self.rect(pos(low), y, pos(high) - pos(low), 4, style="F", round_corners=True, corner_radius=1.5)
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.9)
        self.line(pos(mid), y - 0.5, pos(mid), y + 4.5)
        if asking is not None:
            self.set_draw_color(*TEXT)
            self.line(pos(asking), y - 2.5, pos(asking), y + 6.5)
        self.set_font("Barlow", "", 8.5)
        self.set_text_color(*MUTED)
        for v in (low, high):
            self.set_xy(pos(v) - 15, y + 5.5)
            self.cell(30, 4, inr(v), align="C")
        self.set_xy(self.l_margin, y + 11)

    def table(self, header: list[str], rows: list[list[str]], widths: list[float] | None = None,
              align: str | None = None):
        width = self.w - self.l_margin - self.r_margin
        widths = widths or [width / len(header)] * len(header)
        widths = [w * width / sum(widths) for w in widths]
        align = align or "L" + "R" * (len(header) - 1)
        self.set_font("Barlow", "B", 8.5)
        self.set_text_color(*MUTED)
        self.set_draw_color(*LINE)
        self.set_line_width(0.2)
        for h, w, a in zip(header, widths, align, strict=False):
            self.cell(w, 6, h, border="B", align=a)
        self.ln()
        self.set_font("Barlow", "", 9)
        self.set_text_color(*TEXT)
        for row in rows:
            for v, w, a in zip(row, widths, align, strict=False):
                self.cell(w, 5.4, str(v), border="B", align=a)
            self.ln()

    def notes(self, items: list[str]):
        self.set_font("Barlow", "", 8.5)
        self.set_text_color(*MUTED)
        for t in items:
            self.multi_cell(0, 4.3, f"•  {t}", new_x="LMARGIN", new_y="NEXT", align="L")
            self.ln(0.8)

    def bytes(self) -> bytes:
        return bytes(self.output())


def _car_rows(car: dict) -> list[list[str]]:
    return [["Age", f"{car['vehicle_age']} years"], ["Kilometres", f"{car['km_driven']:,}"],
            ["Fuel / gearbox", f"{car['fuel_type']} / {car['transmission_type']}"], ["Seller", car["seller_type"]],
            ["Engine / power", f"{car['engine']} cc / {car['max_power']:.0f} bhp"],
            ["Fuel efficiency / seats", f"{car['mileage']:.1f} km/l / {car['seats']}"]]


def valuation_pdf(car: dict, label: str, estimate: float, low: float, high: float, listings: int,
                  drivers: list[tuple[str, float]], projection: list[tuple[int, int, float, float]],
                  km_per_year: int, caveats: list[str]) -> bytes:
    """`drivers`: (input name, % effect vs average) sorted by size. `projection`: (years ahead, age, price, % change)."""
    pdf = Report(f"Valuation: {car['vehicle_age']}-year-old {label}",
                 "Estimated asking price with an 80% range, from a model trained on historical CarDekho listings.")
    pdf.heading()
    pdf.stats([(inr(estimate), "estimated asking price"), (f"{inr(low)} to {inr(high)}", "80% range"),
               (f"{listings}", "listings of this model in the data")], weights=[1, 1.6, 1])
    pdf.range_bar(low, estimate, high)
    pdf.section("The car")
    pdf.table(["Detail", "Value"], _car_rows(car), widths=[1, 2], align="LL")
    pdf.section("What moved the estimate")
    top = drivers[:6]
    pdf.table(["Input", "Effect vs average luxury listing"], [[n, f"{v:+.1f}%"] for n, v in top], widths=[2, 1])
    if len(drivers) > len(top):
        pdf.notes([f"{len(drivers) - len(top)} smaller effects not shown ("
                   f"{', '.join(n for n, _ in drivers[len(top):])}). Effects are SHAP values on the log price."])
    pdf.section(f"If you keep it ({km_per_year:,} km a year)")
    pdf.table(["Years from now", "Age", "Estimated asking price", "Change"],
              [[str(k), str(a), inr(p), f"{c:+.0f}%"] for k, a, p, c in projection])
    pdf.section("Read this before relying on it")
    pdf.notes(caveats)
    return pdf.bytes()


def ownership_pdf(car: dict, label: str, inputs: list[tuple[str, str]], headline: list[tuple[str, str]],
                  years: list[list[str]], verdict: str, caveats: list[str]) -> bytes:
    pdf = Report(f"Ownership cost: {car['vehicle_age']}-year-old {label}",
                 "Loan, interest and your running costs against the car's estimated value, year by year.")
    pdf.heading()
    pdf.stats(headline)
    pdf.section("Your inputs")
    pdf.table(["Input", "Value"], inputs, widths=[1, 1.4], align="LL")
    pdf.section("Year by year")
    pdf.table(["Year", "Est. value", "Loan owed", "Equity", "Cash paid", "Interest", "Net cost if sold"], years,
              widths=[0.6, 1, 1, 1, 1, 1, 1.2])
    pdf.ln(2)
    pdf.set_font("Barlow", "B", 9.5)
    pdf.set_text_color(*TEXT)
    pdf.multi_cell(0, 5, verdict, new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.section("Read this before relying on it")
    pdf.notes(caveats)
    return pdf.bytes()
