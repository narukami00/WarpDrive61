# Pi field trials

Run these from the `moe` directory in PowerShell with the [local server](../SERVER.md) ready. The [measurements](../results/pi-field-trials.csv) used Cyber-Tiel on a Quadro P4000, a 32,768-token worker, greedy decoding, Pi 1.8.0 and a 512-token reasoning cap per request except for the guided repair. Each row is one observation. Elapsed time includes CLI startup and excludes model loading and grading. The token counts sum worker requests, so repeated context appears more than once. Thinking is included in generated tokens.

## What happened

- **Ion Drift** exhausted the first 6,144-token allowance. After increasing the allowance to 8,192 and preserving Pi's structured output, the second attempt passed 20 of 24 checks. The game ran to a perfect 180 points under a controlled clock. Yet the road and ship were outside the frame, obstacles stayed at fixed depth and the mobile canvas overflowed. Treat this as a failed playable game. The requested 4,800-token target was also missed. A separate manual repair is excluded from the score.
- **Tidal Signal** passed 14 of 15 structural and render checks. The poster included the six layers and clipped scenery. Pi repeated shapes instead of using local `use` elements and overshot the requested length.
- **Reservation ledger** initially printed malformed tool markup and made no changes. After a tool prompt fix, Pi passed all 16 directed checks and 105 of 120 seeded sequences. Two additional probes confirmed that an explicit null quantity shipped the whole hold and a rejected operation failed to consume its ID. Pi also wrote and erased an extra `_t.py` instead of finishing its review. I interrupted the run at 650.87 seconds. Only completed worker calls count toward the token totals. The new file allowlist and blank-overwrite guard were added after this trial. To enforce the two-file scope, append `--allow-edit ledger.py --allow-edit report.py` to the coding command.
- **Guided repair** used the two failure descriptions, a 128-token reasoning cap, six allowed calls and a one-file write list. Pi touched only `ledger.py` and fixed explicit null quantities. The saved code passed 136/136 original checks but only one of the two extra probes. The invalid-operation duplicate ID case still failed. The server rejected a malformed tool call and the CLI exited with an error at 79.08 seconds. The syntax feedback hook was added after this run.
- **Kestrel** matched the approved revisions among 740 rows, cited all six winning row IDs and changed its decision when usable capacity fell from 179 to 158. The two attempts both scored 9/9 then 7/7. On the warm follow-up, exact prefix reuse cut prefill from 46.65 to 1.19 seconds and end-to-end time from 57.05 to 9.79 seconds. The harness retained the preceding reasoning turn and reused 20,049 of 20,124 tokens. The first request still took about 81 seconds. This measures session recall below the automatic compaction threshold. A fresh process, different prefix or intervening request can require a full prefill.

An undelivered file or unchanged stub receives zero credit. The retries used the same task text after harness changes. These are development trials, not a head-to-head model ranking. The visual checks use color and geometry heuristics specific to this brief. Always inspect screenshots as well.

## Reproduce

Use fresh output folders and a fresh session name for each trial. The fixture contains intentional stubs. Keep the checks outside Pi's working directories.

```powershell
New-Item -ItemType Directory target/trial/game,target/trial/svg,target/trial/long,target/trial/follow
Copy-Item pilot/fixture target/trial/code -Recurse
python pilot/ledger_data.py target/trial/long/records.txt
python coding.py target/trial/game --html --keep-draft --reasoning-budget 512 --prompt (Get-Content pilot/game.txt -Raw).Trim()
python coding.py target/trial/svg --svg --keep-draft --reasoning-budget 512 --prompt (Get-Content pilot/svg.txt -Raw).Trim()
python coding.py target/trial/code --session stock --reasoning-budget 512 --prompt (Get-Content pilot/code.txt -Raw).Trim()
python coding.py target/trial/long --plan --brief records.txt --session trial --reasoning-budget 512 --prompt (Get-Content pilot/long.txt -Raw).Trim()
python coding.py target/trial/long --plan --session trial --reasoning-budget 512 --prompt (Get-Content pilot/follow.txt -Raw).Trim()
```

Save just the two JSON answers in the indicated files. Review generated files before grading. The Python checker imports and runs the submission. Isolated mode prevents common import mistakes but does not sandbox code. The two visual checks require Python Playwright and installed Chrome. They run offline, save screenshots and write `checks.json` beside each submission.

```powershell
python pilot/game_check.py target/trial/game/index.html
python pilot/svg_check.py target/trial/svg/art.svg
python -I -B pilot/code_check.py target/trial/code
python pilot/context_check.py target/trial/long/answer.json
python pilot/context_check.py target/trial/follow/answer.json --follow
```

For the separate guided follow-up, copy the reviewed two Python files and the spec into a clean directory. The original benchmark score stays unchanged. Run the same tests after reviewing the diff.

```powershell
New-Item -ItemType Directory target/trial/repair
Copy-Item target/trial/code/ledger.py,target/trial/code/report.py,target/trial/code/SPEC.md target/trial/repair
python coding.py target/trial/repair --allow-edit ledger.py --max-steps 6 --reasoning-budget 128 --prompt (Get-Content pilot/repair.txt -Raw).Trim()
python -I -B pilot/code_check.py target/trial/repair
```

The ledger grader compares the full state, rejection order, report and input preservation against an independent implementation for 16 hand-written cases and 120 sequences of 40 events each (seed 419). Kestrel checks keys, values and JSON types exactly. The game checker advances animation frames deterministically and tests both endings, controls, pause, restart and mobile layout. It cannot certify playability or artistic quality.
