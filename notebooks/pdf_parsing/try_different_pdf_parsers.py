# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Intro
#
# This notebooks compares pdfminer and unstructured.io on two examples: the business
# reports of Adidas and Siemens Energy.

# %%
from pathlib import Path

# %%
from IPython.display import HTML
from pdf2image import convert_from_path

# %%
from pdfminer.high_level import extract_text
from unstructured.partition.auto import partition

# %%
PROJECT_BASE = Path("/home/maximilian/Projects/g4k/")

# %%
path1 = PROJECT_BASE / "datasets/business-reports/ENER6Y.pdf"
path1_single_page = PROJECT_BASE / "datasets/business-reports/ENER6Y-page2.pdf"
path2 = PROJECT_BASE / "datasets/business-reports/A1EWWW.pdf"
path2_single_page = PROJECT_BASE / "datasets/business-reports/A1EWWW-page5.pdf"

# %% [markdown]
# # First Example, Siemens Energy

# %%
# %%time
images = convert_from_path(path1)

# %% [markdown]
# ## PDFminer

# %%
# %%time
text = extract_text(path1)

# %%
images[1]

# %%
# manually select the relevant part for the secons page:

# %%
print(text[100:800].strip())

# %% [markdown]
# ## Unstructured.io - default mode

# %%
elements1 = partition(path1)

# %%
print("\n".join(map(str, elements1[4:29])))

# %% [markdown]
# -> in default mode this is just the same (or worse) than pdfminer, try high-res mode
# with layout and table detection

# %%
elements_tables = partition(
    path1_single_page, strategy="hi_res", pdf_infer_table_structure=True
)

# %%
len(elements_tables)

# %%
print("\n".join(map(str, elements_tables)))

# %% [markdown]
# ## Conclusion first example
#
# in this fancy case the simple pdfminer text extraction works for best, but this is
# probably just lucky, as it doesn't work for everything.
#
# As this is no real table, the table detection doesn't help either.

# %% [markdown]
#
# # Second example: Adidas

# %%
# %%time
text2 = extract_text(path2)

# %%
# %%time
images2 = convert_from_path(path2)

# %%
images2[4]

# %% [markdown]
# ## compare pdfminer textextraction with  unstructured.io tables

# %%
# find the correct range for page 5 in the extracted text
text2.find("IFRS"), text2.find("Veränderung")

# %%
print(text2[1790:4300].strip())

# %%
# %%time
elements2 = partition(
    path2_single_page, strategy="hi_res", pdf_infer_table_structure=True
)

# %%
tables = list(filter(lambda e: e.category == "Table", elements2))

# %%
HTML(tables[0].metadata.text_as_html)

# %% [markdown]
# $\rightarrow$ this looks mostly correct, but it misses the most important part:
# the column headers

# %% [markdown]
# # Try GMFT
#
# see https://github.com/conjuncts/gmft/tree/main, based on microsoft model
# Microsoft's Table Transformer (TATR), which is trained on a diverse
# dataset PubTables-1M.

# %%
from gmft import CroppedTable, TableDetector
from gmft.pdf_bindings import PyPDFium2Document

detector = TableDetector()

from gmft import AutoFormatConfig, AutoTableFormatter

config = AutoFormatConfig()
config.semantic_spanning_cells = True  # [Experimental] better spanning cells
config.enable_multi_header = True  # multi-indices
formatter = AutoTableFormatter(config)


def ingest_pdf(pdf_path) -> list[CroppedTable]:
    doc = PyPDFium2Document(pdf_path)

    tables = []
    for page in doc:
        tables += detector.extract(page)
    return tables, doc


# %%
import time

_total_detect_time = 0
_total_detect_num = 0
_total_format_time = 0
_total_format_num = 0

results = []
images = []
dfs = []

start = time.time()
tables, doc = ingest_pdf(path2_single_page)
num_pages = len(doc)
end_detect = time.time()
formatted_tables = []
for table in tables:
    ft = formatter.extract(table)
    try:
        dfs.append(ft.df())
    except Exception as e:
        print(e)
        dfs.append(None)
    formatted_tables.append(ft)
    # cache images, because closing document will prevent image access
    images.append(ft.image())
end_format = time.time()

# %%
formatted_tables[0].visualize()

# %%
formatted_tables[0].df()

# %% [markdown]
# -> This looks good as it also recognized the intermediate header rows, but it again
# misses the actual captions of the columns, so it misses the most important information

# %% [markdown]
# # ChatGPT findings

# %% [markdown]
# asking chatgpt to extract the table of the Adidas example as json worked fine when we
# only passed a single page to the gpt4-o model.
#
# When passing the full report and asking for the table on page 261, it hallucinated a
# table that seemed reasonable, but was not actually part of the document.
#
# -> so for single pages this might work, but it's pretty slow (and probably expensive?)
