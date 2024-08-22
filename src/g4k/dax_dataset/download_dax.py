"""A script for downloading DAX dataset."""

import argparse
import concurrent.futures
import os
import random
import re
import time
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag

from g4k.shared.file_manager import FileManager
from g4k.shared.logger import Logger


def get_links(url: str) -> pd.DataFrame:
    """Fetches a table of data from the specified URL and extracts links."""
    response = requests.get(url)
    soup = BeautifulSoup(response.content, "html.parser")
    table = soup.find(class_="ath_table")
    list_table = table_data_text(table)
    df = pd.DataFrame(list_table[1:], columns=list_table[0])

    df["links"] = [
        a.get("href") for a in table.find_all("a", href=re.compile("^https?://www.boe"))
    ]
    return df


def table_data_text(table: Tag) -> list[list[str]]:
    """Parses an HTML table segment and extracts data from it.

    The function processes a <table> HTML element, extracting text from <tr> (table rows)
    and <td> (table data) tags. It returns a list of rows, where each row is a list of
    column values. The function can handle a single <th> (table header) in the first row.
    """

    def row_get_data_text(
        tr: Tag, col_tag: str = "td"
    ) -> list[str]:  # td (data) or th (header)
        return [td.get_text(strip=True) for td in tr.find_all(col_tag)]

    rows = []
    trs = table.find_all("tr")

    # Check for header row
    if trs and (header_row := row_get_data_text(trs[0], "th")):
        rows.append(header_row)
        trs = trs[1:]

    # Process data rows
    rows.extend(row_get_data_text(tr, "td") for tr in trs)

    return rows


def fetch_page_content(link: str) -> Any:
    """Fetches the content of the page for a given link."""
    try:
        page = requests.get(link)
        page.raise_for_status()  # Raise an exception if the request was not successful
        return page.content
    except requests.exceptions.RequestException as e:
        logger.error("Error fetching page content for link: %s", link)
        logger.error(str(e))
        return None


def process_page_content(content: str) -> Any:
    """Processes the HTML content to extract company data."""
    soup = BeautifulSoup(content, "html.parser")
    tables = soup.find_all("table")

    if len(tables) > 10:
        list_table = table_data_text(tables[10])
        indexes = [
            re.sub(r"[0-9]", "", x.replace(",", ""))
            for x in [sublist[0] for sublist in list_table[2:]]
        ]
        data = list(list_table[2:])
        return data, indexes, list_table[1]

    return [], []


def extract_company_data(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts detailed company data from the links provided in the DataFrame."""
    all_data = []
    all_indices = []
    all_columns = None

    # # Parallelize web requests
    # with concurrent.futures.ThreadPoolExecutor() as executor:
    #     contents = list(executor.map(fetch_page_content, df["links"]))
    links = df["links"]
    contents = []
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_link = {}
        for link in links:
            future = executor.submit(fetch_page_content, link)
            future_to_link[future] = link
            time.sleep(random.uniform(0.5, 2.0))

        for future in concurrent.futures.as_completed(future_to_link):
            link = future_to_link[future]
            try:
                content = future.result()
                if content:
                    contents.append(content)
            except Exception as e:
                logger.error(f"Error processing link {link}: {e}")

    # Process pages and gather data
    for content, company_name in zip(contents, df["Unternehmen"]):
        data, indexes, columns = process_page_content(content)
        if data:
            if all_columns is None:
                all_columns = columns + ["Unternehmen"]
            all_data.extend([row_data + [company_name] for row_data in data])
            all_indices.extend(indexes)

    return pd.DataFrame(all_data, columns=all_columns, index=all_indices)


def format_df(df: pd.DataFrame) -> pd.DataFrame:
    """Formats the DataFrame to have the correct data types and column names."""
    df.columns.values[0] = "Kennzahlen"
    df["Kennzahlen"] = df["Kennzahlen"].replace("[0-9,]", "", regex=True)
    df["Kennzahlen"] = df["Kennzahlen"].replace("ö", "oe", regex=True)
    df["Kennzahlen"] = df["Kennzahlen"].replace("ü", "ue", regex=True)
    df["Kennzahlen"] = df["Kennzahlen"].replace("ä", "ae")
    for col in df.columns[1 : (len(df.columns) - 1)]:
        df[col] = df[col].str.replace(".", "")
        df[col] = df[col].str.replace(",", ".")
        df[col] = df[col].astype(float)
    return df


def save_df(
    df: pd.DataFrame,
    folder_name: str = "/media/NAS/projects/g4k/datasets/DAX_tables",
    file_name: str = "dax_raw.csv",
) -> None:
    """Saves data frames to CSV files in the specified folder."""
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    df.to_csv(os.path.join(folder_name, file_name), index=False)


def save_json_lines(df: pd.DataFrame, file_name: str) -> None:
    """Saves a DataFrame to a JSON Lines file."""
    reformatted_json = df.to_dict(orient="records")
    file_manager = FileManager(file_name)
    file_manager.dump_jsonlines(reformatted_json)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--links_url",
        type=str,
        default="https://www.boersengefluester.de/wirtschaftspruefer-boersengelistete-unternehmen/",
    )
    argparser.add_argument("--output_folder", type=str, default="data")
    argparser.add_argument(
        "--log_level",
        type=int,
        default=20,
        help="Log levels: 10=DEBUG, 20=INFO, 30=WARNING, 40=ERROR, 50=CRITICAL",
    )
    argparser.add_argument(
        "--file_name", type=str, default="dax_raw", help="Name of the output file"
    )
    args = argparser.parse_args()

    logger = Logger("dax_dataset.log", level=args.log_level)

    logger.info("Fetching links from %s", args.links_url)
    df_links = get_links(args.links_url)
    logger.info("Extracting company data from links")
    company_data = extract_company_data(df_links)
    logger.info("Formatting data")
    company_data = format_df(company_data)
    logger.info("Saving data to CSV and JSON Lines files")
    save_df(company_data, args.output_folder, args.file_name + ".csv")
    save_json_lines(
        company_data, os.path.join(args.output_folder, args.file_name + ".jsonl")
    )
