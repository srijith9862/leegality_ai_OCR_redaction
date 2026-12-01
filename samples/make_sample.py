"""Create the made-up sample invoice, which is safe to share."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROWS = [
    ("Office chairs", "2", "8,400.00"),
    ("Desk lamp", "1", "1,250.50"),
    ("Delivery", "1", "350.00"),
]


def main() -> None:
    page = Image.new("RGB", (1000, 900), "white")
    draw = ImageDraw.Draw(page)

    def write(x: int, y: int, text: str, size: int = 30) -> None:
        draw.text((x, y), text, fill="black", font=ImageFont.load_default(size=size))

    write(70, 60, "Sample Invoice", 54)
    write(70, 160, "Invoice: INV-2026-0042")
    write(70, 210, "Date: 01/12/2026")
    draw.rectangle((70, 290, 930, 610), outline="black", width=2)
    for y in (350, 440, 525):
        draw.line((70, y, 930, y), fill="black", width=2)
    for x, heading in ((90, "Item"), (560, "Qty"), (710, "Amount")):
        write(x, 302, heading)
    for y, row in zip((375, 463, 548), ROWS, strict=True):
        for x, value in zip((90, 560, 710), row, strict=True):
            write(x, y, value)
    write(560, 660, "Total:", 40)
    write(710, 660, "10,000.50", 40)
    write(70, 800, "Thank you for your order!")
    page.save(Path(__file__).with_name("invoice.png"))


if __name__ == "__main__":
    main()
