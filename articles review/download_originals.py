#!/usr/bin/env python3
"""Download only manifest-cleared original PDFs, preserving their bytes.

The default manifest is manifest.json beside this script. Its papers array
contains id, directory, copy_allowed, pdf_url and optional alternative_pdf_urls.
Paths are relative to the manifest directory. Existing files are validated and
hashed again. No request or PDF-file read is made for uncleared entries.

Uses inherited proxy settings and standard TLS verification. --list prints a
plan without network requests or filesystem changes. PDF validation checks the
header and terminal EOF signature; it is not a complete PDF parser.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

MAX_BYTES = 32 * 1024 * 1024
CHUNK_BYTES = 64 * 1024
PDF_HEADER = re.compile(rb'^%PDF-(?:1\.[0-7]|2\.0)(?:[\r\n \t])')
PDF_WHITESPACE = b'\x00\t\n\x0c\r '


class PDFValidationError(ValueError):
    pass


def validate_https_url(url):
    if not isinstance(url, str) or not url:
        raise ValueError('Missing HTTPS URL')
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != 'https' or not parsed.hostname:
        raise ValueError('Only absolute HTTPS URLs are allowed')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('URLs containing user credentials are not allowed')
    return url


class HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def make_opener():
    # build_opener retains the default ProxyHandler and HTTPSHandler. They
    # honour the environment's proxies and CA configuration. Never disable TLS
    # verification or install a direct/no-proxy fallback.
    return urllib.request.build_opener(HTTPSOnlyRedirectHandler())


def validate_pdf(path):
    """Return actual byte count and SHA256 after strict signature checks."""
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise PDFValidationError('PDF exceeds the 32 MiB limit')
    if size < 16:
        raise PDFValidationError('File is too short for a PDF')
    with path.open('rb') as stream:
        head = stream.read(32)
        if not PDF_HEADER.match(head):
            raise PDFValidationError('Missing or invalid PDF version header')
        stream.seek(max(0, size - 2048))
        tail = stream.read()
        if not tail.rstrip(PDF_WHITESPACE).endswith(b'%%EOF'):
            raise PDFValidationError('Missing terminal PDF EOF marker')
        stream.seek(0)
        digest = hashlib.sha256()
        count = 0
        while True:
            chunk = stream.read(CHUNK_BYTES)
            if not chunk:
                break
            count += len(chunk)
            if count > MAX_BYTES:
                raise PDFValidationError('PDF grew beyond the 32 MiB limit')
            digest.update(chunk)
    if count != size:
        raise PDFValidationError('File changed during validation')
    return count, digest.hexdigest()


def target_for(root, directory):
    if not isinstance(directory, str) or not directory:
        raise ValueError('Each cleared paper needs a nonempty directory')
    directory_path = Path(directory)
    if directory_path.is_absolute():
        raise ValueError('Paper directory must be relative to the manifest')
    target = root / directory_path / 'original.pdf'
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Paper target escapes the manifest directory')
    return target


def fetch_pdf(url, target, timeout, opener):
    """Stream to a temporary file and atomically replace only after checks."""
    validate_https_url(url)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={'User-Agent': 'CT-article-originals/1.0 (Python urllib)',
                      'Accept': 'application/pdf, application/octet-stream;q=0.8'})
    temporary = None
    final_url = None
    started = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as response:
            final_url = validate_https_url(response.geturl())
            status = getattr(response, 'status', 200)
            if status != 200:
                raise urllib.error.HTTPError(final_url, status, 'Expected HTTP 200',
                                             response.headers, None)
            declared = response.headers.get('Content-Length')
            if declared is not None:
                try:
                    declared_size = int(declared)
                except (TypeError, ValueError):
                    declared_size = None
                if declared_size is not None and declared_size > MAX_BYTES:
                    raise PDFValidationError('Declared download exceeds 32 MiB')
            count = 0
            with tempfile.NamedTemporaryFile(mode='wb', prefix='.original.',
                                             suffix='.part', dir=target.parent,
                                             delete=False) as stream:
                temporary = Path(stream.name)
                while True:
                    if time.monotonic() - started > timeout:
                        raise TimeoutError('Per-URL download deadline exceeded')
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > MAX_BYTES:
                        raise PDFValidationError('Download exceeds the 32 MiB limit')
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        verified_count, sha256 = validate_pdf(temporary)
        if verified_count != count:
            raise PDFValidationError('Temporary file byte count does not match download')
        os.replace(temporary, target)
        temporary = None
        return {'url': url, 'final_url': final_url, 'bytes': verified_count,
                'sha256': sha256}
    except Exception as exc:
        # Preserve a redirect's provenance even when PDF validation fails.
        setattr(exc, 'pdf_final_url', final_url)
        raise
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def base_record(paper, status):
    return {'id': paper['id'], 'status': status, 'url': paper.get('pdf_url'),
            'final_url': None, 'bytes': None, 'sha256': None, 'error': None}


def download_one(paper, root, timeout, opener_factory=make_opener):
    if paper.get('copy_allowed') is not True:
        return base_record(paper, 'license_not_cleared')
    record = base_record(paper, 'failed')
    try:
        target = target_for(root, paper.get('directory'))
    except (ValueError, OSError) as exc:
        record['error'] = str(exc)
        return record
    existing_error = None
    if target.exists():
        try:
            count, sha256 = validate_pdf(target)
            record.update(status='existing_valid', bytes=count, sha256=sha256)
            return record
        except (ValueError, OSError) as exc:
            existing_error = 'Existing file failed validation: ' + str(exc)
    alternatives = paper.get('alternative_pdf_urls') or []
    if not isinstance(alternatives, list):
        record['error'] = 'alternative_pdf_urls must be an array'
        return record
    urls = []
    for url in [paper.get('pdf_url'), *alternatives]:
        if url and url not in urls:
            urls.append(url)
    attempts = []
    opener = opener_factory()
    for url in urls:
        try:
            result = fetch_pdf(url, target, timeout, opener)
            attempts.append({'url': url, 'final_url': result['final_url'], 'error': None})
            record.update(result, status='downloaded', error=None, attempts=attempts)
            return record
        except Exception as exc:
            message = type(exc).__name__ + ': ' + str(exc)
            attempts.append({'url': url, 'final_url': getattr(exc, 'pdf_final_url', None),
                             'error': message})
    record['attempts'] = attempts
    if attempts:
        record['url'] = attempts[-1]['url']
        record['final_url'] = attempts[-1]['final_url']
    errors = [a['error'] for a in attempts]
    if existing_error:
        errors.insert(0, existing_error)
    record['error'] = ' | '.join(errors) if errors else 'No usable PDF URL in manifest'
    return record


def write_log(path, records):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                         prefix='.download_log.', suffix='.part',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(records, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or not isinstance(manifest.get('papers'), list):
        raise ValueError('Manifest must be an object containing a papers array')
    papers = manifest['papers']
    seen_ids = set()
    seen_targets = set()
    for paper in papers:
        if not isinstance(paper, dict) or not isinstance(paper.get('id'), str) or not paper['id']:
            raise ValueError('Every paper needs a nonempty string id')
        if paper['id'] in seen_ids:
            raise ValueError('Duplicate paper id: ' + paper['id'])
        seen_ids.add(paper['id'])
        # Uncleared papers are not inspected for paths, URLs or existing PDFs.
        if paper.get('copy_allowed') is True:
            target = target_for(path.parent, paper.get('directory')).resolve()
            if target in seen_targets:
                raise ValueError('Multiple cleared papers share one output path')
            seen_targets.add(target)
    return papers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=Path(__file__).resolve().with_name('manifest.json'))
    parser.add_argument('--only', nargs='+', metavar='ID',
                        help='Selected paper IDs, separated by spaces or commas')
    parser.add_argument('--timeout', type=float, default=25,
                        help='Connection/read timeout and checked per-URL deadline in seconds (default: 25)')
    parser.add_argument('--list', '--dry-list', dest='list_only', action='store_true',
                        help='Print the plan; do not read PDFs, download or write logs')
    args = parser.parse_args(argv)
    if not 0 < args.timeout < float('inf'):
        parser.error('--timeout must be a positive finite number')
    manifest_path = args.manifest.resolve()
    try:
        papers = read_manifest(manifest_path)
        selected = ({part for item in args.only for part in item.split(',') if part}
                    if args.only is not None else None)
        unknown = selected - {p['id'] for p in papers} if selected is not None else set()
        if unknown:
            raise ValueError('Unknown IDs: ' + ', '.join(sorted(unknown)))
    except (ValueError, OSError) as exc:
        print('Manifest error: ' + str(exc), file=sys.stderr)
        return 1
    records = [None] * len(papers)
    work = []
    for index, paper in enumerate(papers):
        if paper.get('copy_allowed') is not True:
            records[index] = base_record(paper, 'license_not_cleared')
        elif selected is not None and paper['id'] not in selected:
            records[index] = base_record(paper, 'not_selected')
        elif args.list_only:
            records[index] = base_record(paper, 'eligible')
        else:
            work.append((index, paper))
    if args.list_only:
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(download_one, paper, manifest_path.parent, args.timeout): (index, paper)
                   for index, paper in work}
        for future in as_completed(pending):
            index, paper = pending[future]
            try:
                record = future.result()
            except Exception as exc:
                record = base_record(paper, 'failed')
                record['error'] = type(exc).__name__ + ': ' + str(exc)
            records[index] = record
            print(paper['id'] + ': ' + record['status'], flush=True)
    try:
        write_log(manifest_path.with_name('download_log.json'), records)
    except OSError as exc:
        print('Log write error: ' + str(exc), file=sys.stderr)
        return 1
    return 1 if any(r['status'] == 'failed' for r in records) else 0


if __name__ == '__main__':
    raise SystemExit(main())
