"""Exercise one persistent chat, writing a transcript and per-turn timings."""
import argparse
import csv
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--baseline', action='store_true')
parser.add_argument('--large', action='store_true', help='continue to roughly 50K')
args = parser.parse_args()
build = 'baseline-v3' if args.baseline else 'target/release'
folder = root / 'results/round4'
folder.mkdir(parents=True, exist_ok=True)
tag = ('before' if args.baseline else 'after') + ('-large' if args.large else '')
base = folder / ('chat-' + tag)
messages = [
    'Our project is called Willow and its owner is Mina. Remember those facts. Answer only OK.',
    'Give a numbered list of steps for a thorough inventory audit with explanations.',
]
# Each group is a new turn. Never resend earlier messages or generated tokens.
start = 0
for stop in ([283, 563, 1138, 1745] if args.large else [283, 563, 1138]):
    report = ['Here are more inventory records.']
    for j in range(start, stop):
        report.append(f'Record {j:05d}: the sample has {(17*j+61)%997:03d} units of copper and '
                      f'{(481*j+59)%991:03d} units of zinc.')
    report.append('Summarize the records and give detailed estimates of plausible errors.')
    messages.append(' '.join(report))
    messages.append('Give the project name and owner from my first message. Just the two names.')
    start = stop
messages += ['Suggest detailed ways to reconcile this inventory with a second ledger.',
             'Who owns the project? Answer with one name.', '/context', '/quit']
proc = subprocess.run([str(root / build / 'pascal.exe'), '--ctx', '102400', '-n', '96'],
                      input=('\n'.join(messages)+'\n').encode(), cwd=root, check=True,
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
base.with_suffix('.txt').write_bytes(proc.stdout)
base.with_suffix('.log').write_bytes(proc.stderr)
turns = proc.stdout.decode('utf-8').split('Gemma> ')[1:]
stats = re.findall(r'prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\) \| decode (\d+) '
                   r'in ([\d.]+)s \(([\d.]+) tok/s\) \| position (\d+)', proc.stderr.decode())
assert len(turns) == len(stats) == len(messages)-2
previous = 0
with base.with_suffix('.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['turn', 'prompt_tokens', 'prefill_s', 'prefill_rate', 'steps',
                     'decode_s', 'decode_rate', 'position', 'recall'])
    for i, (turn, stat) in enumerate(zip(turns, stats), start=1):
        reply = turn.split('You>')[0].strip().lower()
        assert previous + int(stat[0]) + int(stat[3]) == int(stat[-1])
        previous = int(stat[-1])
        recall = ''
        if 'two names' in messages[i-1]:
            recall = 'willow' in reply and 'mina' in reply
        if 'one name' in messages[i-1]:
            recall = 'mina' in reply
        writer.writerow([i, *stat, recall])
        print(i, *stat, recall)
print(base)
if not args.baseline:
    previous = folder / ('chat-before' + ('-large' if args.large else '') + '.txt')
    if previous.is_file():
        if previous.read_bytes() != proc.stdout:
            raise SystemExit('Transcript differs from baseline. Inspect both files before comparing rates.')
        print('Transcript matched byte for byte.')
with base.with_suffix('.csv').open(newline='') as stream:
    probes = [row['recall'] for row in csv.DictReader(stream) if row['recall']]
if not probes or any(probe != 'True' for probe in probes):
    raise SystemExit('Recall check failed. Inspect the transcript.')
print(f'{len(probes)} recall checks passed.')

