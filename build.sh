#!/bin/sh
# Wrap src/page.html into a standalone index.html (host it on any https address).
cd "$(dirname "$0")"
{ printf '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="theme-color" content="#0f9d8a"><style>:root{color-scheme:light}body{margin:0}[hidden]{display:none!important}</style></head><body>\n'; cat src/page.html; printf '\n</body></html>\n'; } > index.html
