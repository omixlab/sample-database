# Makefile for sAMPle Manuscript and Documentation PDFs
#
# Usage:
#   make          - Rebuilds both the NAR LaTeX PDF and Markdown PDF
#   make pdf      - Rebuilds the Markdown manuscript PDFs via build_pdf.py
#   make nar      - Rebuilds the NAR LaTeX template PDF (manuscript_nar.pdf)
#   make clean    - Removes intermediate TeX and build artifacts

SHELL := /bin/bash
SAMPLE_ENV := /home/lab-bioinfo-pc-08/miniconda3/envs/sample
export PATH := $(SAMPLE_ENV)/bin:$(PATH)

PYTHON := $(SAMPLE_ENV)/bin/python
TECTONIC := $(SAMPLE_ENV)/bin/tectonic

.PHONY: all pdf nar clean help

all: pdf nar

pdf:
	@echo "==> Rebuilding sAMPle manuscript PDFs via build_pdf.py..."
	$(PYTHON) build_pdf.py

nar:
	@echo "==> Rebuilding NAR LaTeX template PDF via tectonic..."
	$(TECTONIC) manuscript_nar.tex

clean:
	@echo "==> Cleaning intermediate TeX files..."
	rm -f *.aux *.log *.out *.bbl *.blg *.fls *.fdb_latexmk *.toc *.synctex.gz

help:
	@echo "Available targets:"
	@echo "  make (or make all) : Rebuild both Markdown and NAR LaTeX PDFs"
	@echo "  make pdf           : Rebuild Markdown manuscript (sAMPle.pdf & supplement)"
	@echo "  make nar           : Rebuild NAR LaTeX manuscript (manuscript_nar.pdf)"
	@echo "  make clean         : Remove intermediate compilation files"
