# Session: Data Ingestion
- **Tool / Model:** Google Antigravity 
- **Date:** 2026-12-03

---

## Prompt 1: Data ingestion with citation for 25 files
```text
Phase 1(Envirnoment setup) is compelted. 

now, first check the 25 files inside corpus and see how their headings, versions (like v2 vs v3), and tables are structured. 

the data contains pdf, .md and docx files. 

then write src/ingest.py using pdfplumber and python-docx to extract the text and keep all tables in clean markdown (`| col | col |`) without duplicating the text. 

make sure the every chunk saves the citation details like doc_id, title, section, page number, version and date. 

and print a quick test so we know the tables and versions parsed properly.

