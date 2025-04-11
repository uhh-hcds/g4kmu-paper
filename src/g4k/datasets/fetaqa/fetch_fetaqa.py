"""Script fetches the HTML content from FeTaQA."""

import json
from dataclasses import dataclass
from typing import List, Optional

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3 import Retry
from waybackpy import WaybackMachineCDXServerAPI
from waybackpy.exceptions import WaybackError

# Path to the JSONL file
JSONL_FILE_PATH = "/ltstorage/home/strich/genial4kmu/data/fetaqa/fetaQA-v1_dev.jsonl"


def load_jsonl(file_path: str) -> List[dict]:
    """Loads a JSONL file and returns a list of dictionaries."""
    data = []
    with open(file_path, "r") as file:
        for line in file:
            data.append(json.loads(line.strip()))
    return data


def check_url_availability(url: str) -> dict:
    """Checks the availability of a URL in the Wayback Machine."""
    api_url = f"http://web.archive.org/wayback/available?url={url}"
    response = requests.get(api_url)
    return response.json() if response.status_code == 200 else {}


@dataclass
class FetaQA:
    """Data class for FetaQA entries."""

    feta_id: int
    table_source_json: str
    page_wikipedia_url: str
    table_page_title: str
    table_section_title: str
    table_array: List[List[str]]
    highlighted_cell_ids: List[List[int]]
    question: str
    answer: str


def fetch_html(url: str) -> Optional[BeautifulSoup]:
    """Fetches the latest archived HTML content of a webpage from the Wayback Machine."""
    try:
        cdx_api = WaybackMachineCDXServerAPI(url, max_tries=10)

        # Get the latest snapshot where the site exists by iterating over the generator
        latest_snapshot = None
        for snapshot in cdx_api.snapshots():
            if snapshot.statuscode != "404":
                latest_snapshot = (
                    snapshot  # The last item in the generator with status code 200 is the latest
                )

        if not latest_snapshot:
            print(f"No archived versions found for {url} with status code 200")
            return None

        archived_url = f"https://web.archive.org/web/{latest_snapshot.timestamp}/{url}"
        print(f"Fetching archived page: {archived_url}")

        session = requests.Session()
        retry = Retry(connect=10, backoff_factor=0.5)
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        response = session.get(url)
        if response.status_code == 200:
            return BeautifulSoup(response.text, "html.parser")

        print(f"Warning: Failed to retrieve page {url}, status code: {response.status_code}")
    except WaybackError as e:
        print(f"Error accessing Wayback Machine: {e}")

    return None


def find_element_with_header(soup: BeautifulSoup, header_name: str) -> Optional[Tag]:
    """Finds the first element containing a specific header text."""
    try:
        headers = soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
        for header in headers:
            if isinstance(header, Tag):
                header_text = header.get_text(strip=True).replace("[edit]", "")
                if header_text == header_name:
                    parent = header.parent
                    if isinstance(parent, Tag):
                        return parent
    except AttributeError:
        print("Warning: The soup object is empty or invalid.")
    return None


def find_next_table_with_header(soup: Optional[BeautifulSoup], header_name: str) -> Optional[Tag]:
    """Finds the next table following."""
    if soup is None:
        return None

    element = find_element_with_header(soup, header_name)
    table = element.find_next("table") if element else None

    if table and isinstance(table, Tag):
        # Remove all attributes from table and its children
        for tag in table.find_all(True):
            if isinstance(tag, Tag):
                tag.attrs = {}

        # Remove unwanted elements
        for tag in table(["style", "script", "meta", "link"]):
            if isinstance(tag, Tag):
                tag.decompose()

    return table if isinstance(table, Tag) else None


def main() -> None:
    """Main function to load data and process each entry."""
    data = load_jsonl(JSONL_FILE_PATH)
    list_of_fetaqas = [FetaQA(**item) for item in data]
    output_file_path = "/ltstorage/home/strich/genial4kmu/data/fetaqa/processed_fetaQA-v1_dev.jsonl"

    count = 0
    with open(output_file_path, "w") as outfile:
        for fetaqa in tqdm(list_of_fetaqas[:10]):
            table_html = find_next_table_with_header(
                fetch_html(fetaqa.page_wikipedia_url), fetaqa.table_section_title
            )
            if not table_html:
                count += 1
            fetaqa_dict = {
                "feta_id": fetaqa.feta_id,
                "table_source_json": fetaqa.table_source_json,
                "page_wikipedia_url": fetaqa.page_wikipedia_url,
                "table_page_title": fetaqa.table_page_title,
                "table_section_title": fetaqa.table_section_title,
                "table_html": str(table_html),
            }
            outfile.write(json.dumps(fetaqa_dict) + "\n")
        print(f"Number of missing: {count}")


if __name__ == "__main__":
    main()
