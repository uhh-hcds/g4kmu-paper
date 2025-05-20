# DAX Dataset Downloader Script

## Overview

This script downloads and processes financial data from a website, specifically focusing on DAX companies. It performs the following tasks:

1. Fetches links to company pages from a given URL.
2. Extracts detailed company data from these pages.
3. Formats and cleans the data.
4. Saves the data to both CSV and JSON Lines formats.

## Execution

To run the script, use the command line and specify the desired arguments. Here's the basic command:

```bash
python -m g4k.dax_dataset.download_dax --links_url "URL" --output_folder "FOLDER_PATH" --file_name "FILENAME" --log_level LEVEL
```

## Arguments

- --links_url (default: <https://www.boersengefluester.de/wirtschaftspruefer-boersengelistete-unternehmen/>): URL to fetch the list of company links.
- --output_folder (default: data): Directory to save the output files.
- --file_name (default: dax_raw): Base name for the output CSV and JSON Lines files.
- --log_level (default: 20): Logging level. Use the following values:
- 10 = DEBUG
- 20 = INFO
- 30 = WARNING
- 40 = ERROR
- 50 = CRITICAL

## Example

```bash
python -m g4k.dax_dataset.download_dax --log_level 10   
```
