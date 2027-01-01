# Work project prefetch on the P4000

Selecting a saved Work thread predicts its next prefix. The UI waits 120 ms, then asks the idle worker to restore the exact saved checkpoint while you read or type. No additional model runs. The prediction cannot supply prompt content. The foreground request still reconstructs its own history and must match the restored bytes.

## Measurements

[16 returns to two existing Pi Build sessions](samples/large/prefetch.json), with an 8 GiB SSD cap. The sessions use [synthetic route registries](LARGE_PROJECTS.md) and real Qwen4, Pi, file edits and tool responses. The projects grew to about 54K and 104K tokens. Pi renamed the function and preserved the original tuple on **16/16** turns. On the first request of every turn, exactly **103** input tokens were new. All 12 predicted restores finished with the same token counts used by the requests. The four controls restored on demand.

| Delay between hint and Pi launch | Trials per depth | 50K first edit | 100K first edit | 50K full turn | 100K full turn |
|---|---:|---:|---:|---:|---:|
| No hint | 2 | 5.197 s | 7.160 s | 8.613 s | 10.364 s |
| Immediately | 2 | 3.522 s | 6.018 s | 6.499 s | 9.313 s |
| 3 s | 1 | 2.670 s | 3.174 s | 6.494 s | 6.329 s |
| 7 s | 3 | 1.705 s | 1.655 s | 4.795 s | 5.024 s |

Medians. First edit measures from entry to the first server Worker.run until emission of the tool call. Full turn includes launching Pi, executing the edit and receiving the closing reply. Both exclude the deliberate delay. The benchmark issues the Work control hint directly (median 2.08 ms), so even the immediate case overlaps restore with Pi startup. The production UI adds a debounce and HTTP round trip. Time from selection includes those costs and the time spent typing. Waiting deliberately can increase total elapsed time.

The first worker loaded in 46.93 s and the second in 16.40 s, excluded above. The second process successfully reloaded the encrypted session links. The two schedules alternate 50K and 100K within each round. They use growing session histories, short edits, full CPU warmup and uncontrolled Windows page cache residency. These are small descriptive samples. A predicted 100K restore still took 5.22–5.63 s. The improvement comes from overlap. SSD bytes per project and peak decode speed are separate concerns.

A separate Chrome smoke test used the actual Work UI with temporary project shells pointing to the same Pi sessions. Switching from 100K to 50K interrupted the first load and restored 54,057 tokens. A different foreground question interrupted another 100K load, reused zero tokens and returned the expected answer.

## Replicate

Continue from the [large project procedure](LARGE_PROJECTS.md) using the same private store and project root. The archived run followed the deferred restart. Use a build with prefetch support as `$new`, PowerShell 7 and an idle GPU. The first control pair populates the two session hints. Run each phase once per seeded dataset.

```powershell
$env:WARP_Q4_CACHE_MIB = '8192'
$env:WARP_Q4_PREFETCH = '1'
python -B -u research/qwen4/pi_depth.py @opts --exe $new --multi predict *> "$root/predict.log"
if ($LASTEXITCODE) { throw 'Prediction run failed' }
python -B -u research/qwen4/pi_depth.py @opts --exe $new --multi reopen *> "$root/reopen.log"
if ($LASTEXITCODE) { throw 'Restart run failed' }
python -B warpbench61/pi_report.py $root --prefetch
python -B warpbench61/prefetch_ui.py --root $root
```

The UI check expects 50K and 100K, Chrome and Python Playwright. Keep private session data, cache files and logs out of version control. Only the aggregate fields exported by the report belong in the samples directory.
