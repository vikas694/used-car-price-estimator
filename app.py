"""Render the used-car estimator and handle form submissions."""
import argparse
import csv
import io
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, urlencode, urlsplit

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("brand", "fuel", "transmission", "owner")
FIELDS = ("brand", "year", "km_driven", "fuel", "transmission", "owner")
SAMPLES = {
    "city": ("Maruti", "2018", "50000", "Petrol", "Manual", "First Owner"),
    "commuter": ("Hyundai", "2015", "78000", "Diesel", "Manual", "Second Owner"),
    "automatic": ("Honda", "2019", "35000", "Petrol", "Automatic", "First Owner"),
}


def indian_number(number):
    digits = str(round(abs(number)))
    if len(digits) <= 3:
        return digits
    groups = [digits[-3:]]
    prefix = digits[:-3]
    while prefix:
        groups.append(prefix[-2:])
        prefix = prefix[:-2]
    return ",".join(reversed(groups))


def rupees(value):
    return "₹" + indian_number(value)


def bounded_integer(values, key, label, bounds):
    raw = values.get(key, "").strip()
    if len(raw) > 10 or not raw.isascii() or not raw.isdecimal():
        raise ValueError(f"Enter a whole number for {label}.")
    number = int(raw)
    lower, upper = bounds
    if not lower <= number <= upper:
        minimum = str(lower) if key == "year" else indian_number(lower)
        maximum = str(upper) if key == "year" else indian_number(upper)
        raise ValueError(f"Enter {label} between {minimum} and {maximum}.")
    return number


def validate_car(values, metrics):
    car = {
        "year": bounded_integer(values, "year", "model year", metrics["bounds"]["year"]),
        "km_driven": bounded_integer(values, "km_driven", "distance driven", metrics["bounds"]["km_driven"]),
    }
    for field in CATEGORIES:
        value = values.get(field, "")
        if value not in metrics["choices"][field]:
            raise ValueError(f"Choose a listed option for {field}.")
        car[field] = value
    return car


def form_fields(values, metrics, prefix=""):
    def select(field, title):
        choices = "".join(
            f'<option value="{escape(value)}"{" selected" if value == values.get(field) else ""}>'
            f'{escape(value)}</option>' for value in metrics["choices"][field]
        )
        return f'<label>{title}<select name="{prefix}{field}" required>{choices}</select></label>'

    def number(field, title):
        low, high = metrics["bounds"][field]
        value = escape(str(values.get(field, "")))
        return (
            f'<label>{title}<input name="{prefix}{field}" type="number" inputmode="numeric" '
            f'min="{low}" max="{high}" step="1" value="{value}" required></label>'
        )

    return "".join([
        select("brand", "Brand"), number("year", "Model year"),
        number("km_driven", "Distance driven (km)"), select("fuel", "Fuel"),
        select("transmission", "Transmission"), select("owner", "Ownership history"),
    ])


def read_inputs(values, metrics):
    first = {field: values.get(field, "") for field in FIELDS}
    second = {field: values.get(f"b_{field}", "") for field in FIELDS}
    compare = values.get("action") == "compare"
    try:
        cars = [validate_car(first, metrics)]
    except ValueError as error:
        raise ValueError(f"Car A · {error}") from None
    if compare:
        try:
            cars.append(validate_car(second, metrics))
        except ValueError as error:
            raise ValueError(f"Car B · {error}") from None
    asking = values.get("asking", "").strip()
    asking_price = bounded_integer(values, "asking", "asking price", (1, 100_000_000)) if asking else None
    return cars, asking_price


def describe(car):
    return f'{car["year"]} {escape(car["brand"])}'


def render_result(cars, prices, asking_price, values):
    query = escape(urlencode({key: values[key] for key in (*FIELDS, *(f"b_{f}" for f in FIELDS), "asking", "action") if key in values}))
    rows = "".join(
        f'<div class="quote"><div><span>CAR {"AB"[index]}</span><h3>{describe(car)}</h3>'
        f'<p>{indian_number(car["km_driven"])} km · {escape(car["fuel"])} · '
        f'{escape(car["transmission"])} · {escape(car["owner"])}</p></div>'
        f'<strong>{rupees(prices[index])}</strong></div>'
        for index, car in enumerate(cars)
    )
    notes = []
    if len(prices) == 2:
        gap = prices[1] - prices[0]
        notes.append(
            f'Car {"B" if gap > 0 else "A"} is estimated at <strong>{rupees(abs(gap))} more</strong>.'
            if gap else "Both cars have the same rounded estimate."
        )
    if asking_price is not None:
        gap = asking_price - prices[0]
        notes.append(
            f'The asking price of {rupees(asking_price)} is <strong>{rupees(abs(gap))} '
            f'{"above" if gap > 0 else "below"}</strong> the estimate for Car A.'
            if gap else f'The asking price of {rupees(asking_price)} matches the estimate for Car A.'
        )
    context = "".join(f'<p class="insight">{note}</p>' for note in notes)
    return f'{rows}{context}<a class="download" href="/download?{query}">Download estimates (CSV) ↓</a>'


def make_handler(model, metrics, template):
    default_a = dict(zip(FIELDS, SAMPLES["city"]))
    default_b = dict(zip(FIELDS, SAMPLES["automatic"]))

    def estimate(cars):
        return [round(max(0, float(price))) for price in model.predict(pd.DataFrame(cars))]

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type="text/html; charset=utf-8", download=False):
            payload = body.encode("utf-8-sig" if download else "utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="car-estimates.csv"')
            self.end_headers()
            self.wfile.write(payload)

        def page(self, values, status=200, message="", result=""):
            first = {field: values.get(field, default_a[field]) for field in FIELDS}
            second = {field: values.get(f"b_{field}", default_b[field]) for field in FIELDS}
            self.respond(status, template.substitute(
                car_a=form_fields(first, metrics),
                car_b=form_fields(second, metrics, "b_"),
                asking=escape(values.get("asking", "")),
                compare_open="open" if values.get("action") == "compare" else "",
                message=f'<p class="message" role="alert">{escape(message)}</p>' if message else "",
                result=result or '<div class="empty"><strong>Ready when you are.</strong>'
                    '<p>Enter your car details or load a sample above, then select Estimate price.</p></div>',
            ))

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                values = {key: items[0] for key, items in parse_qs(url.query, max_num_fields=16).items()}
            except ValueError:
                self.respond(400, "Invalid request.", "text/plain; charset=utf-8")
                return
            if url.path == "/":
                sample = SAMPLES.get(values.get("sample"))
                self.page(dict(zip(FIELDS, sample)) if sample else {})
            elif url.path == "/download":
                try:
                    cars, asking = read_inputs(values, metrics)
                except ValueError as error:
                    self.page(values, 400, str(error))
                    return
                buffer = io.StringIO()
                writer = csv.writer(buffer)
                writer.writerow(["car", *FIELDS, "estimated_price_inr", "asking_price_inr"])
                for index, (car, price) in enumerate(zip(cars, estimate(cars))):
                    writer.writerow(["AB"[index], *(car[field] for field in FIELDS), price,
                                     asking if index == 0 and asking is not None else ""])
                self.respond(200, buffer.getvalue(), "text/csv; charset=utf-8", download=True)
            else:
                self.respond(404, "Page not found.", "text/plain; charset=utf-8")

        def do_POST(self):
            if self.path != "/estimate":
                self.respond(404, "Page not found.", "text/plain; charset=utf-8")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096 or self.headers.get_content_type() != "application/x-www-form-urlencoded":
                    raise ValueError
                form = parse_qs(self.rfile.read(size).decode("utf-8"), keep_blank_values=True, max_num_fields=16)
            except (ValueError, UnicodeError):
                self.page({}, 400, "Please submit the vehicle details using the form.")
                return
            values = {key: items[0] for key, items in form.items()}
            try:
                cars, asking = read_inputs(values, metrics)
            except ValueError as error:
                self.page(values, 400, str(error))
                return
            self.page(values, result=render_result(cars, estimate(cars), asking, values))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    model_path = ROOT / "outputs" / "model.joblib"
    metrics_path = ROOT / "outputs" / "metrics.json"
    if not model_path.is_file() or not metrics_path.is_file():
        raise SystemExit("The app files are incomplete. Extract the full ZIP into one folder.")
    model = joblib.load(model_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    template = Template((ROOT / "index.html").read_text(encoding="utf-8"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model, metrics, template)) as server:
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
