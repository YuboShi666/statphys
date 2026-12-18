"""Search the local methods catalog or rebuild its GitHub pages. Standard library only."""
import argparse
import csv
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "methods"


def read_catalog():
    with (DOCS / "catalog.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def url(doi):
    return "https://doi.org/" + quote(doi, safe="/:;._-")


def pages(rows):
    sections = {}
    for r in rows:
        sections.setdefault(r["section"], []).append(r)
    for section, items in sections.items():
        lines = [f'# {items[0]["topic"]}', '',
                 '[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)', '',
                 'The last column names a public API, a worked example or a literature entry. '
                 'Follow the author and year for a representative source.', '',
                 '| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |',
                 '|---|---|---|---|---|---|']
        for r in items:
            link = f'[{r["author"]} {r["year"]}]({url(r["doi"])})'
            status = r['status']
            if status == 'API':
                status = ' '.join(f'`{api}`' for api in r['entry'].split())
            elif status == 'Example':
                status = f'[Example](../../{r["entry"]})'
            lines.append(f'| **{r["method"]}** | {r["application"]} | {r["check"]} | {link} | {r["strategy"]} | {status} |')
        yield DOCS / (section + '.md'), '\n'.join(lines) + '\n'

    refs = {r['doi']: r for r in rows}
    lines = ['# Representative sources', '', '[Back to the atlas](README.md)', '',
             'Each entry shows the first author, the publication year in the indexed record and the title. '
             'Dates can reflect online publication. Each DOI appears once.', '']
    for r in sorted(refs.values(), key=lambda r: (r['author'].casefold(), r['year'], r['source'])):
        title = r['source'].replace('[', r'\[').replace(']', r'\]')
        lines.append(f'- {r["author"]} ({r["year"]}). [{title}]({url(r["doi"])}).')
    yield DOCS / 'sources.md', '\n'.join(lines) + '\n'


def main():
    rows = read_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('terms', nargs='*', help='match all substrings, ignoring case')
    parser.add_argument('--section', choices=sorted({r["section"] for r in rows}))
    parser.add_argument('--strategy', choices=['Core', 'External', 'Theory'])
    parser.add_argument('--status', choices=['API', 'Example', 'Literature'])
    parser.add_argument('--build', action='store_true', help='regenerate topic and source pages')
    args = parser.parse_args()
    if args.build:
        for path, text in pages(rows):
            path.write_text(text, encoding='utf-8')
        return
    found = 0
    for r in rows:
        if args.section and r['section'] != args.section:
            continue
        if args.strategy and r['strategy'] != args.strategy:
            continue
        if args.status and r['status'] != args.status:
            continue
        if all(t.casefold() in ' '.join(r.values()).casefold() for t in args.terms):
            found += 1
            print(f'{r["method"]} [{r["section"]}, {r["strategy"]}, {r["entry"] or r["status"]}]')
            print(f'  {r["application"]}. {r["check"]}')
            print(f'  {r["source"]}  {url(r["doi"])}\n')
    print(f'{found} matching entries')


if __name__ == "__main__":
    main()
