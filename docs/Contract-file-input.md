# Reading contracts from PDF and Word files (#53)

Until now the pipeline read contracts from CUAD's JSON, or from a plain `.txt`
file. Reviewers have contracts as PDFs and Word documents, so
[`src/ingest/documents.py`](../src/ingest/documents.py) reads those too.

```bash
python -m src.pipeline run --file contracts/supply_agreement.pdf --report
python -m src.pipeline run --file contracts/msa.docx
```

## The one design constraint

Everything downstream of the chunker addresses text by character offset: a chunk
is `[start_char, end_char)`, a clause's evidence is a slice of its chunk, and the
light cleaner is deliberately length preserving so those offsets survive
cleaning. Page numbers therefore cannot be written into the text. Inserting
`[page 3]`, or deleting a running header, moves every offset after it and every
clause location silently becomes wrong.

So extraction returns two things:

| | |
|---|---|
| `document.text` | the contract as one string, which the chunker and model read |
| `document.pages` | one `PageSpan(page_number, start_char, end_char)` per page |

`locate(document, offset)` turns any offset back into `(page, line)`. The line is
counted within its page, because that is how a reviewer reads a printed
contract. The page map is written to the `contract_page` table at ingest, so #54
can print page and line beside each flagged clause without re-reading the file.

## What each format can actually tell us

| Format | Text | Pages |
|---|---|---|
| `.pdf` | `pypdf`, per page | **Real.** Taken from the PDF's own page objects |
| `.docx` | standard library (`zipfile` + `xml.etree`; a .docx is a zip of XML) | **Approximate.** Word has no stored pagination; only explicit page breaks and `lastRenderedPageBreak` are available |
| `.txt` | read directly | only if the file uses form feeds (`\f`), as some exports do |

Two honest limitations, both surfaced as warnings on the extracted document and
logged during ingest:

1. **Word files do not know where their pages break.** Pagination is computed by
   Word at render time from fonts, margins and the printer driver. A `.docx` with
   no page breaks yields clause locations with a line number and no page number.
   Export to PDF when page numbers matter.
2. **There is no OCR.** A scanned PDF holds images, not text. Rather than
   returning an empty contract and a clean bill of health, extraction raises
   `DocumentError` saying the file looks like a scan.

## The old `.doc` format is out of scope

`.docx` is a zip of XML that the standard library opens. The pre-2007 binary
`.doc` is a different, undocumented format with no dependency-free reader: the
options are an abandoned package or a LibreOffice install on every machine that
runs the pipeline. Neither is worth carrying for a format that one "Save As"
converts.

So `.doc` is not supported, and it gets its own error message rather than the
generic one, because `.doc` and `.docx` look almost identical in a file list:

    old.doc is in the old binary Word format (.doc), which is not supported.
    Open it in Word, choose 'Save As', and save it as .docx or PDF, then pass
    that file instead

If the sponsor sends `.doc` files often enough for that to chafe, revisit it —
converting them in bulk with LibreOffice is a few lines, just not in this issue.

## Typographic punctuation is normalised

A contract PDF writes `Seller’s` with a curly apostrophe; CUAD's training text
uses a straight one. Left alone, the same clause tokenises differently depending
on which file format it arrived in — exactly what this issue is meant to prevent.
`normalise_punctuation` maps curly quotes, en/em dashes and fixed-width spaces to
their ASCII equivalents. Every substitution is **one character for one
character**, so no offset moves, and the function raises if a future entry
violates that.

Ligatures (`ﬁ`, `ﬂ`) are the exception: expanding `ﬁ` to `fi` would add a
character and shift every offset after it, so they are left in place and reported
as a warning instead.

## Verified against a real contract

`tests/test_documents.py` lays a real CUAD contract out as pages, writes it as
PDF, Word and text, reads all three back, and requires that each returns the same
sequence of words as the original and that all three agree on the page and line
of a clause. That is the strongest version of the issue's "the same contract
gives the same result whether uploaded as PDF, DOC, or DOCX" that extraction can
guarantee: the formats lay text out differently, so they cannot match byte for
byte, but the words the model reads do match.

The PDF and Word fixtures are built at run time from PDF syntax and Word XML, so
no binary files are committed.

## Note for #55

[#55](https://github.com/Break-Through-Tech/Accenture-1Q-contract-review-challenge/issues/55)
proposes changing the cleaner to record page numbers before removing them. For
contracts read as PDF that is no longer needed: page boundaries come from the
PDF's own structure, which is more reliable than parsing "Page 4 of 37" out of
the text. The cleaner also never deleted those strings — it blanks them with an
equal number of spaces ([`src/clean/light.py`](../src/clean/light.py)), precisely
to keep offsets intact. #55 is still worth doing for `.txt` contracts whose only
page evidence is printed page numbers.
