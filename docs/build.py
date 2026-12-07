#!/usr/bin/env python3
"""Build the paper page from content.md and template.html; no dependencies."""
from html import escape
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
source = (ROOT / 'content.md').read_text(encoding='utf-8')
sections = re.split(r'^## ([a-z][a-z0-9_]*)\s*$', source, flags=re.M)
content = dict(zip(sections[1::2], sections[2::2]))
template = (ROOT / 'template.html').read_text(encoding='utf-8')
keys = set(re.findall(r'\{\{([a-z][a-z0-9_]*)\}\}', template))
missing = keys - content.keys()
extra = content.keys() - keys
if missing or extra:
    raise SystemExit(f'Content headings do not match template. Missing: {sorted(missing)}; unused: {sorted(extra)}')

def inline(value):
    value = re.sub(r'<!--.*?-->', '', value, flags=re.S)
    value = escape(' '.join(value.strip().splitlines()), quote=True)
    value = value.replace('&lt;br&gt;', '<br>')
    value = re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+)\)', r'<a href="\2">\1</a>', value)
    value = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', value)
    value = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', value)
    return value

output = re.sub(r'\{\{([a-z][a-z0-9_]*)\}\}', lambda m: inline(content[m.group(1)]), template)
(ROOT / 'index.html').write_text(output, encoding='utf-8')
print('Built docs/index.html from docs/content.md')
