# Afterglow coding comparison

The same Cyber-Tiel GGUF ran sequentially on a warm Quadro P4000 with a 32,768-token context, seven resident GPU expert layers and greedy decoding. Each launcher had a fresh folder, a 384-token reasoning cap per model request and a 4,096-token output limit per request. The [original brief](brief.txt) is identical for all four first attempts. Wall time includes CLI startup, inference, local tool execution and the final answer. There was no manual code repair.

Compare the [recorded measurements](../results/afterglow.csv). The first input includes the task. Uncached input sums the work paid across all requests. Generated tokens include thinking. A malformed tool call prevented a final generation count for OMP's first attempt. The starting input and thinking count were observed live. A blank score means no file was delivered. Each configuration had one run, so treat the results as an example, not an average or a general harness ranking.

## First attempts

| Client | Time | Checks | What happened |
|---|---:|---:|---|
| Codex CLI | 8m 41s | 26/26 | Best complete game. Clear status, responsive keys and working level transitions. Extra shell checks violated the one-write brief. A Bash heredoc failed in PowerShell, then the agent rewrote the file successfully. |
| OpenCode | 3m 16s | 25/26 | Strong glow and focus styling, full playthrough and replay. Arrow focus failed from a lit tile because the handler required an exact class name. |
| Pi | 2m 42s | 19/26 | Quickest file and attractive two-tone keys. It left pointer events disabled after a reset or level change, blocking later checks. |
| Oh My Pi | 2m 56s | — | A malformed tool call was rejected. |

Pi paid 21 new input tokens on its second request and OpenCode paid 22. Codex reprocessed 43,079 input tokens across five calls. These times precede the fixes for split Responses items and the PowerShell instructions. The Codex runner now gives explicit Windows guidance. Replaying on the current branch can produce different outputs. In a separate short PowerShell file-write test after the fix, the Codex follow-up reused 4,031 of 4,085 tokens and processed the remaining 54 in 0.90 seconds. That check did not repeat the full game.

## Single-file experiments

The shorter `--html` profile disables tool calls, requests a complete document on stdout and saves only a new index.html. The rules and design request stay the same. The delivery instructions differ. These experiments are separate from the first-attempt ranking.

Pi used 404 input tokens and finished in 2m 57s. All 26 checks passed. Its violet console with numbered amber lights is my choice for a one-file prototype. This saved prompt tokens and improved correctness in this sample, though the longer generated file cost an extra 15 seconds.

OMP started with 696 input tokens and hit the 4,096-token output limit after 198.34 seconds. A separate direct continuation from the saved partial answer added 478 generated tokens in 32.61 seconds. The combined 230.95 seconds exclude the time spent developing the continuation feature. The recovered game passed 11/26 checks. The orange glow looks good but taps repaint only the selected cell. The internal neighbors change while their lights and accessibility states remain stale. Several checks expose this same rendering defect.

## Reproduce

Start the server, wait for Ready and leave it idle. Run from the repository root. Use a disposable project location and review the launcher permissions first. The clients can change local files. The runner never opens the generated HTML. Inspect it before testing.

```powershell
python moe/afterglow/run.py moe/target/round1
python moe/afterglow/run.py moe/target/round2 --html
```

Add `--client pi`, `--client omp`, `--client opencode` or `--client codex` to select a profile. Server console records give per-request token counts. The runner saves timings and client logs in the output folder. The browser checker needs Chrome and Python Playwright. It creates screenshots and tests.json beside each game. Use a separate folder for each.

```powershell
python moe/afterglow/check.py moe/target/round1/pi/index.html moe/target/round1/opencode/index.html
```

The offline browser checks the initial patterns, board updates at corners and center, undo, reset, keyboard controls, recovery from loss, level progression, frozen boards, replay, mobile sizing and a click at 390 pixels. A blocked step also loses points for dependent checks. The score measures browser behavior. Design, adherence to the brief and resource use are judged separately.
