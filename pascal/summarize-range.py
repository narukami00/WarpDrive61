"""Read raw benchmark logs and check that both engines saw the same prompt size."""
from pathlib import Path
import argparse
import csv
import re


def read(path):
    data = path.read_bytes()
    encoding = 'utf-16' if data.startswith(b'\xff\xfe') else 'utf-8-sig'
    return data.decode(encoding, errors='replace').replace('\r', '')


def keyword(log):
    return bool(re.search(r'(?im)^\s*[*# ]*marigold[*. ]*\s*$', log))


def parse_engine(log):
    rows = []
    for m in re.finditer(
        r'checkpoint (\d+): prefill ([\d.]+) s \(([\d.]+) tok/s\), '
        r'(\d+) greedy steps ([\d.]+) s \(([\d.]+) tok/s\)', log
    ):
        rows.append(('pascal-probe', *m.groups()))
    end = re.search(
        r'prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\) \| '
        r'decode (\d+) in ([\d.]+)s \(([\d.]+) tok/s\)', log
    )
    if not end:
        raise SystemExit('Missing final Pascal timing. Check the log for an incomplete run.')
    rows.append(('pascal', *end.groups()))
    return rows


def parse_reference(log):
    def phase(label):
        m = re.search(
            r'common_perf_print:\s+' + label +
            r' eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)\s*'
            r'\([^()]*?,\s*([\d.]+) tokens per second\)', log
        )
        if not m:
            raise SystemExit('Missing llama.cpp timings. Check the reference log.')
        return m[2], f'{float(m[1])/1000:.3f}', m[3]
    return ('llama.cpp', *phase('prompt'), *phase(''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pascal', type=Path)
    parser.add_argument('reference', type=Path, nargs='?')
    args = parser.parse_args()
    engine = read(args.pascal)
    rows = parse_engine(engine)
    print(f'Pascal keyword found on its own line: {keyword(engine)}')
    if args.reference:
        log = read(args.reference)
        print(f'llama.cpp keyword found on its own line: {keyword(log)}')
        ref = parse_reference(log)
        last = rows[-1]
        if ref[1] != last[1] or int(last[4]) != int(ref[4]) + 1:
            raise SystemExit('Prompt lengths or response lengths differ. See raw logs.')
        rows.append(ref)
        for label, index in [('Prompt', 3), ('Decode', 6)]:
            print(f'{label} throughput relative to llama.cpp '
                  f'{float(last[index])/float(ref[index])-1:+.2%}')
        saved = float(ref[2]) - float(last[2])
        label = 'saved' if saved >= 0 else 'added'
        print(f'Prompt time {label} {abs(saved):.3f} seconds')
    target = args.pascal.with_suffix('.csv')
    with target.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['engine', 'input_tokens', 'prefill_seconds', 'prefill_tokens_per_sec',
                         'decode_steps', 'decode_seconds', 'decode_tokens_per_sec'])
        writer.writerows(rows)
    print(f'Wrote {target}')


if __name__ == '__main__':
    main()

