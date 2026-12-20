"""Write a reproducible inventory prompt and its llama-completion equivalent."""
from pathlib import Path
import sys


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3569
    if not 1 <= count <= 3569:
        raise SystemExit('Choose 1 to 3569 ledger records.')
    folder = Path('target')
    folder.mkdir(exist_ok=True)
    report = ['Inventory ledger. The audit keyword is marigold.\n']
    for j in range(count):
        copper = (17*j + 61) % 997
        zinc = (481*j + 59) % 991
        report.append(f'Record {j:05d}: the sample has {copper:03d} units of copper '
                      f'and {zinc:03d} units of zinc.\n')
    report.append('Write the audit keyword from the beginning of the ledger on the first line. '
                  'Then describe in detail how to validate these records in a spreadsheet, '
                  'including several examples.')
    prompt = ''.join(report)
    (folder / 'ledger.txt').write_bytes(prompt.encode('utf-8'))
    # The local llama-completion removes one newline at EOF.
    framed = '<|turn>user\n' + prompt + '<turn|>\n<|turn>model\n\n'
    (folder / 'framed.txt').write_bytes(framed.encode('utf-8'))


if __name__ == '__main__':
    main()

