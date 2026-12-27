"""Reproduce a sustained coding workload and verify chat memory without executing output."""
from pathlib import Path
import argparse
import subprocess
import sys
import re
import csv

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--layers', type=int, default=10)
parser.add_argument('--threads', type=int, default=8)
parser.add_argument('--ctx', type=int, default=8192)
parser.add_argument('--model', type=Path)
parser.add_argument('--expert-cache', action='store_true', help='test cached chat with a large context')
parser.add_argument('--batch-sweep', action='store_true', help='compare serial and batched prefill in one process')
args = parser.parse_args()
cli = [str(ROOT/'target/release/warp-moe.exe'), '--ctx', str(args.ctx),
       '--threads', str(args.threads), '--gpu-layers', str(args.layers), '-n', '128']
if args.model:
    cli.extend(['--model', str(args.model)])
task = ('Write a self-contained Python function that merges overlapping intervals, '
        'then add five unit tests. Explain time complexity. Use Markdown code blocks.')
messages = [task, '/reset', task, '/reset',
            'The project codename is Juniper. Reply only OK.',
            'What is the project codename? Give only the name.',
            '/context', '/quit']
root = ROOT / 'target' / f'chat-{args.layers}-{args.threads}'
if args.expert_cache:
    if args.batch_sweep or args.ctx <= 8192 or args.threads != 8:
        parser.error('--expert-cache requires chat, --ctx above 8192 and eight threads')
    cli.extend(['--expert-cache', '--profile'])
    root = ROOT / 'target' / f'chat-cache-{args.ctx}-{args.layers}'
if args.batch_sweep:
    root = ROOT / 'target' / 'sweep'
    cli.extend(['--batch', '1,128,128,1', '-p', task])
with root.with_suffix('.txt').open('wb') as out, root.with_suffix('.log').open('wb') as err:
    subprocess.run(cli, input=None if args.batch_sweep else ('\n'.join(messages)+'\n').encode(), stdout=out,
                   stderr=err, check=True)
text = root.with_suffix('.txt').read_text(encoding='utf8')
log = root.with_suffix('.log').read_text(encoding='utf8')
print(log)
turns = [item.split('You>')[0].strip() for item in text.split('Coder> ')[1:]]
rows = re.findall(r'prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\) \| decode (\d+) '
                  r'in ([\d.]+)s \(([\d.]+) tok/s\) \| position (\d+)', log)
if args.batch_sweep:
    limits = re.findall(r'Prefill batch sweep: (\d+)', log)
    if limits != ['1', '128', '128', '1'] or len(rows) != 4:
        sys.exit('Incomplete batch sweep')
    with root.with_suffix('.csv').open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['max_batch', 'prompt_tokens', 'prompt_s', 'prompt_rate',
                         'generated', 'decode_s', 'decode_rate', 'position'])
        for limit, row in zip(limits, rows):
            writer.writerow([limit, *row])
    for limit in ('1', '128'):
        matches = [row for cap, row in zip(limits, rows) if cap == limit]
        pre = sum(int(r[0]) for r in matches) / sum(float(r[1]) for r in matches)
        dec = sum(int(r[3]) for r in matches) / sum(float(r[4]) for r in matches)
        print(f'Batch {limit} averaged {pre:.2f} prompt and {dec:.2f} generation tokens/s')
    sys.exit(0)
if len(turns) != 4 or len(rows) != 4:
    sys.exit('Incomplete chat transcript')
if turns[0] != turns[1] or not turns[0]:
    sys.exit('Repeated greedy response differed after reset')
if args.expert_cache and len(re.findall(r'expert cache [1-9]\d* slots, .*? [1-9]\d* of \d+ hits', log)) < 2:
    sys.exit('Expected cache hits on both coding turns')
if 'juniper' not in turns[-1].lower():
    sys.exit('Recall failed')
if int(rows[2][-1]) + int(rows[3][0]) + int(rows[3][3]) != int(rows[3][-1]):
    sys.exit('Conversation position mismatch')
with root.with_suffix('.csv').open('w', newline='') as fp:
    writer = csv.writer(fp)
    writer.writerow(['turn', 'prompt_tokens','prompt_s','prompt_rate','generated','decode_s',
                     'decode_rate','position'])
    for i, row in enumerate(rows, 1):
        writer.writerow([i, *row])
print('PASS reset, repeatability, position and recall')
print(f'Transcript and timing files under {root}')
