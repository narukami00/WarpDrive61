"""Generate matching prompts with distinct numbered inventory records."""
import sys
from pathlib import Path

count = int(sys.argv[1]) if len(sys.argv) > 1 else 3702
doc = ['Inventory audit. The original audit keyword is marigold.\n']
for i in range(count):
    doc.append(f'Entry {i:05d}: {i*17%983:03d} copper, {i*683%997:03d} zinc, lot {i*773%991:03d}.\n')
doc.append('Give the original audit keyword from the first line on a line of its own. '
           'Then write a detailed Python program to validate this inventory.')
prompt = ''.join(doc)
folder = Path(__file__).parent / 'target'
folder.mkdir(exist_ok=True)
(folder / f'ledger-{count}.txt').write_bytes(prompt.encode())
# llama-completion removes the final newline when it reads a prompt file.
text = '<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
(folder / f'framed-{count}.txt').write_bytes((text + '\n').encode())
