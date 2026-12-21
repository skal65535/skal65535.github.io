"""Run from the repository root with python3 tools/check_site.py."""
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

errors = []


def check(source, ref):
    url = urlsplit(ref)
    if url.scheme or url.netloc or not url.path:
        return
    path = unquote(url.path)
    target = Path(path[1:]) if path.startswith('/') else source.parent / path
    candidates = [target]
    if target.is_dir():
        candidates = [target / 'index.html', target / 'README.md']
    elif target.suffix == '.html':
        candidates.append(target.with_suffix('.md'))
    if not any(p.is_file() for p in candidates):
        errors.append(f'{source}: missing {ref}')


def imports(source, code):
    for ref in re.findall(r"""(?:\bfrom\s+|\bimport\s*\(?\s*)['"](\.{1,2}/[^'"]+)['"]""", code):
        check(source, ref)


class Page(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('href', 'src') and value:
                check(self.source, value)

    def handle_data(self, data):
        if self.lasttag == 'script':
            imports(self.source, data)
            for ref in re.findall(r'''['"](\./[\w.-]+\.bin)['"]''', data):
                check(self.source, ref)


files = subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0')
for name in filter(None, files):
    path = Path(name)
    if path.parts[0] in ('gallery', 'gaussopt'):
        continue
    if not path.exists():
        errors.append(f'{path}: missing file or broken symlink')
    elif path.suffix == '.html':
        page = Page()
        page.source = path
        page.feed(path.read_text())
        page.close()
    elif path.suffix == '.js':
        imports(path, path.read_text())

if errors:
    raise SystemExit('\n'.join(errors))
print('Local site references passed')
