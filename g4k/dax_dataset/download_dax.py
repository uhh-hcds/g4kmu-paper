"""A script for downloading DAX dataset."""

import os
import re
from typing import Dict, List

import pandas as pd
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag


def table_data_text(table: Tag) -> List[List[str]]:
    """Parses an HTML table segment and extracts data from it.

    The function processes a <table> HTML element, extracting text from <tr> (table rows)
    and <td> (table data) tags. It returns a list of rows, where each row is a list of
    column values. The function can handle a single <th> (table header) in the first row.
    """

    def row_get_data_text(
        tr: Tag, coltag: str = "td"
    ) -> List[str]:  # td (data) or th (header)
        return [td.get_text(strip=True) for td in tr.find_all(coltag)]

    rows = []
    trs = table.find_all("tr")
    headerow = row_get_data_text(trs[0], "th")
    if headerow:  # if there is a header row include first
        rows.append(headerow)
        trs = trs[1:]
    for tr in trs:  # for every table row
        rows.append(row_get_data_text(tr, "td"))  # data row
    return rows


def get_links(url: str) -> pd.DataFrame:
    """Fetches a table of data from the specified URL and extracts links."""
    response = requests.get(url)
    soup = BeautifulSoup(response.content, "html.parser")
    table = soup.find(class_="ath_table")
    list_table = table_data_text(table)
    df = pd.DataFrame(list_table[1:], columns=list_table[0])

    links = [
        a.get("href") for a in table.find_all("a", href=re.compile("^https?://www.boe"))
    ]
    df["Profil"] = links
    return df


def extract_company_data(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Extracts detailed company data from the links provided in the DataFrame."""
    company_data = {}
    for _index, row in df.iterrows():
        page = requests.get(row["Profil"])
        soup = BeautifulSoup(page.content, "html.parser")
        tables = soup.find_all("table")
        if len(tables) > 10:
            list_table = table_data_text(tables[10])
            indexs = [sublist[0] for sublist in list_table[2:]]
            indexs = [re.sub(r"[0-9]", "", x) for x in indexs]
            indexs = [x.replace(",", "") for x in indexs]
            data = [sublist[1:] for sublist in list_table[2:]]
            company_df = pd.DataFrame(data, index=indexs, columns=list_table[1][1:])
            company_data[row["Unternehmen"]] = company_df
    return company_data


def save_data(
    df: pd.DataFrame,
    company_data: Dict[str, pd.DataFrame],
    folder_name: str = "/media/NAS/projects/g4k/datasets/DAX_tables",
) -> None:
    """Saves dataframes to CSV files in the specified folder."""
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    for company, data in company_data.items():
        data.to_csv(os.path.join(folder_name, f"{company}.csv"), index=True)


if __name__ == "__main__":
    links_url = "https://www.boersengefluester.de/wirtschaftspruefer-boersengelistete-unternehmen/"
    df_links = get_links(links_url)
    company_data = extract_company_data(df_links)
    save_data(df_links, company_data)
