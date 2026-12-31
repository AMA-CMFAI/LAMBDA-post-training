"""Count rendered report figures using the DSArena subplot convention."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw
import pymupdf


PROMPT = (
    "Count the visible data visualizations on this single PDF page using DSArena's rules. "
    "First group every scatterplot matrix or pairplot as ONE visualization. A triangular "
    "three-variable pairplot containing three scatter panels and three diagonal histograms "
    "counts as ONE, including its diagonal plots. Only count panels individually outside "
    "those matrices. A 2×2 dashboard with four distinct diagnostic charts counts as FOUR, "
    "even if it has a single caption. "
    "Skip tables, text references to figures, page decorations, logos, colorbars, and "
    "legends. Count a heatmap and its colorbar as one. Count only data actually shown. "
    "Return a single JSON object with an integer figures field, including zero if none."
)
MATRIX_LABEL = re.compile(r"\b(?:scatter(?:[ -]?plot)?\s+matrix|pair[ -]?plot|splom)\b", re.IGNORECASE)


def report_images(pdf):
    seen = set()
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        for page in document:
            embedded = page.get_image_info(hashes=True)
            if not embedded and not page.get_drawings():
                continue
            scale = min(2, 1400 / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            draw = ImageDraw.Draw(image)
            for entry in embedded:
                digest = entry["digest"]
                if digest in seen:
                    rect = pymupdf.Rect(entry["bbox"]) * page.rotation_matrix
                    draw.rectangle([round(x * scale) for x in rect], fill="white")
                else:
                    seen.add(digest)
            out = BytesIO()
            image.save(out, format="JPEG", quality=88)
            has_matrix_label = bool(MATRIX_LABEL.search(page.get_text()))
            yield base64.b64encode(out.getvalue()).decode("ascii"), has_matrix_label


def count_page(endpoint, key, page):
    page_image, has_matrix_label = page
    prompt = PROMPT
    if has_matrix_label:
        prompt += (
            " A text label on this page refers to a matrix or pairplot. If the only "
            "visual is the scatterplot matrix, the correct result is exactly {\"figures\":1}. "
            "Count any other chart only if it is outside the matrix."
        )
    payload = {
        "model": "Qwen/Qwen3.5-9B",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{page_image}"}},
            {"type": "text", "text": prompt},
        ]}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "max_tokens": 100,
    }
    request = Request(
        endpoint, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=45) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    count = json.loads(content)["figures"]
    if type(count) is not int or not 0 <= count <= 100:
        raise ValueError("Invalid subplot count")
    return count


def count_reports(pdfs, endpoint):
    key = Path("run/actor.key").read_text().strip()

    def count(image):
        return count_page(endpoint, key, image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = []
        for pdf in pdfs:
            if pdf is None:
                results.append(None)
                continue
            try:
                pages = list(report_images(pdf))
                results.append(sum(pool.map(count, pages)))
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                print(f"Subplot counting was unavailable for a report ({type(error).__name__})", flush=True)
                results.append(None)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("pdf", type=Path, nargs="+")
    args = parser.parse_args()
    for path, count in zip(args.pdf, count_reports([p.read_bytes() for p in args.pdf], args.endpoint)):
        print(path.name, count)
