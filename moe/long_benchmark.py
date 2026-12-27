"""Time one continuous inventory prompt and fixed-length greedy branches."""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / 'target'


def summarize(log):
    prefills = {}
    for pos, seconds in re.findall(r'prefill (\d+)/\d+ ([\d.]+)s', log):
        prefills[int(pos)] = float(seconds)
    probes = re.findall(r'probe at (\d+): (\d+) steps in ([\d.]+)s', log)
    final = re.search(r'prompt (\d+) in .*?decode (\d+) in ([\d.]+)s', log)
    if not final:
        raise ValueError('No final timing record')
    last, elapsed = 0, 0.0
    for pos, steps, seconds in [*probes, final.groups()]:
        pos = int(pos)
        total = prefills[pos]
        yield [pos, total, round(pos / total, 2), round((pos-last)/(total-elapsed), 2),
               int(steps), float(seconds), round(int(steps)/max(float(seconds), .001), 2)]
        last, elapsed = pos, total


def pipeline_chunks(log):
    """One pair is printed only after all state comparisons succeed."""
    offset = 0
    serial = overlap = 0.0
    for pos, count, a, b in re.findall(r'^pipeline (\d+) (\d+) ([\d.]+) ([\d.]+)$', log, re.M):
        pos, count = int(pos), int(count)
        if pos != offset + count or count <= 0 or min(float(a), float(b)) <= 0:
            raise ValueError(f'Invalid prompt comparison at {pos}')
        serial += float(a)
        overlap += float(b)
        offset = pos
        yield [pos, count, a, b, round(pos / serial, 2), round(pos / overlap, 2)]


def paired_trials(log, positions, pipeline):
    records = re.findall(r'paired (\d+) (previous|l1|current) (\d+) steps ([\d.]+)s CPU ([\d.]+)s', log)
    kinds = ['previous', 'l1', 'current'] if pipeline else ['previous', 'current']
    order = kinds + kinds[::-1]
    if [(int(r[0]), r[1]) for r in records] != [(p, k) for p in positions for k in order]:
        raise ValueError('Incomplete or out-of-order decode comparison')
    for pos in positions:
        group = [r for r in records if int(r[0]) == pos]
        if len({r[2] for r in group}) != 1 or any(int(r[2]) <= 0 or float(r[3]) <= 0 for r in group):
            raise ValueError(f'Invalid trial length at {pos}')
    return records


def weight_passes(log, chunks):
    """Bytes in expert matrices times passes. These are not DRAM counters."""
    weights = {}
    for pos, name, size in re.findall(r'^cpu_weights (\d+) (original|optimized) (\d+)$', log, re.M):
        key = (int(pos), name)
        if key in weights:
            raise ValueError('Duplicate CPU traffic entry')
        weights[key] = int(size)
    for pos, count, *_ in chunks:
        if 4 <= count < 192:
            old = weights.pop((pos, 'original'), None)
            new = weights.pop((pos, 'optimized'), None)
            if not old or not new or new > old:
                raise ValueError(f'Invalid CPU traffic at {pos}')
            yield [pos, count, old, new, round(100 * (1 - new / old), 2)]
    if weights:
        raise ValueError('Unexpected CPU traffic entry')


def summarize_cache(log):
    """Attach a fill report only to the timed cached trial immediately after it."""
    pattern = (r'expert cache (\d+) slots, ([\d.]+)s fill, (\d+) of (\d+) hits, '
               r'([\d.]+) to ([\d.]+) MiB CPU weights/token, ready after (\d+) steps\s+'
               r'paired (\d+) current (\d+) steps')
    for slots, fill, hits, total, before, after, ready, pos, steps in re.findall(pattern, log):
        # Q4_K has 144 bytes per 256 weights. Cache both 2048x512 projections.
        upload = int(slots) * 2 * 2048 * 512 * 144 / 256 / 2**20
        yield [pos, steps, slots, fill, ready, hits, total, before, after, upload,
               round(float(after) + upload / int(steps), 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ctx', type=int, default=102400)
    parser.add_argument('--batch', type=int, default=5120)
    parser.add_argument('--records', type=int, default=3702)
    parser.add_argument('--probe', default='30000,50000,75000', help='comma-separated positions or none')
    parser.add_argument('--tokens', type=int, default=96)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--profile', action='store_true')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare-pipeline', action='store_true',
                            help='compare serial and overlapped prefill, then three CPU cache hints')
    comparison.add_argument('--compare-experts', action='store_true',
                            help='compare uncached and cached CPU expert decode at each checkpoint')
    comparison.add_argument('--compare-decode', action='store_true',
                            help='compare both attention implementations at each checkpoint')
    parser.add_argument('--summarize', action='store_true', help='read existing target/our-long files')
    args = parser.parse_args()
    logfile = TARGET / 'our-long.log'
    output = TARGET / 'our-long.txt'
    if not args.summarize:
        subprocess.run([sys.executable, 'inventory.py', str(args.records)], cwd=ROOT, check=True)
        cmd = [str(TARGET / 'release/warp-moe.exe'), '--ctx', str(args.ctx),
               '--batch', str(args.batch), '-n', str(args.tokens),
               '--file', str(TARGET / f'ledger-{args.records}.txt')]
        if args.probe != 'none':
            cmd.extend(['--probe', args.probe])
        if args.profile:
            cmd.append('--profile')
        if args.compare_pipeline:
            cmd.append('--compare-pipeline')
        if args.compare_decode:
            cmd.append('--compare-decode')
        if args.compare_experts:
            cmd.append('--compare-experts')
        if args.model:
            cmd.extend(['--model', str(args.model)])
        with output.open('wb') as out, logfile.open('wb') as err:
            with subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE) as proc:
                for line in proc.stderr:
                    err.write(line)
                    err.flush()
                    print(line.decode(errors='replace').rstrip(), flush=True)
                if proc.wait():
                    raise SystemExit(proc.returncode)
    log = logfile.read_text(encoding='utf8')
    rows = list(summarize(log))
    positions = [r[0] for r in rows]
    chunks = list(pipeline_chunks(log))
    if chunks or args.compare_pipeline:
        points = {r[0]: r for r in chunks}
        if not chunks or chunks[-1][0] != positions[-1] or not set(positions) <= points.keys():
            raise ValueError('Incomplete prompt comparison')
        with (TARGET / 'our-long-pipeline.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['position', 'tokens', 'serial_s', 'overlap_s',
                             'serial_cumulative_tok_s', 'overlap_cumulative_tok_s'])
            writer.writerows(chunks)
        traffic = list(weight_passes(log, chunks))
        if traffic:
            with (TARGET / 'our-long-weights.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['position', 'tokens', 'original_bytes', 'optimized_bytes', 'saved_percent'])
                writer.writerows(traffic)
        for pos in positions:
            print(f'{pos} prefill serial {points[pos][-2]}, overlapped {points[pos][-1]} tok/s')
    if chunks or 'paired ' in log or args.compare_decode or args.compare_experts:
        pairs = paired_trials(log, positions, bool(chunks))
        with (TARGET / 'our-long-paired.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['position', 'implementation', 'steps', 'seconds', 'cpu_experts_s'])
            writer.writerows(pairs)
        for pos, *_ in rows:
            samples = [p for p in pairs if int(p[0]) == pos]
            for impl in dict.fromkeys(p[1] for p in samples):
                subset = [p for p in samples if p[1] == impl]
                elapsed = sum(float(p[3]) for p in subset)
                cpu = sum(float(p[4]) for p in subset)
                steps = sum(int(p[2]) for p in subset)
                print(f'{pos} {impl} {steps/elapsed:.2f} tok/s, CPU experts {1000*cpu/steps:.2f} ms/token')
    cache = list(summarize_cache(log))
    if cache or args.compare_experts:
        if [r[0] for r in cache] != [p[0] for p in pairs if p[1] == 'current'] or not cache:
            raise ValueError('Missing expert cache trials')
        with (TARGET / 'our-long-cache.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['position', 'steps', 'slots', 'fill_s', 'ready_step', 'hits',
                             'routes', 'baseline_mib_per_token', 'cpu_mib_per_token',
                             'upload_mib', 'cpu_plus_upload_mib_per_token'])
            writer.writerows(cache)
    samples = re.findall(r'^seconds .*?\] \[([\d., ]+)\]\s+prefill (\d+)/', log, re.M)
    if samples:
        with (TARGET / 'our-long-stages.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['position', 'dense_recurrent_s', 'attention_s', 'transfer_s',
                             'gpu_experts_s', 'cpu_experts_s'])
            for fields, pos in samples:
                writer.writerow([int(pos), *(float(v) for v in fields.split(','))])
    with logfile.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['position', 'prompt_s', 'prompt_tok_s', 'interval_tok_s',
                         'decode_tokens', 'decode_s', 'decode_tok_s'])
        writer.writerows(rows)
    answer = output.read_text(encoding='utf8').strip()
    print(answer)
    first = next((s.strip() for s in answer.splitlines()
                  if s.strip() and not s.strip().startswith('```')), '')
    if first.lower() != 'marigold':
        raise SystemExit('First-line recall failed. See target/our-long.txt')
    print('PASS first-line keyword recall')


if __name__ == '__main__':
    main()
