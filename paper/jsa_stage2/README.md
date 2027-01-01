# WarpDrive61 Stage 2 source freeze

Use tag `v1.1-jsa` for the implementation used in the JSA submission. This tag records the experiment, without implying acceptance. [Stage 1](https://doi.org/10.5281/zenodo.25839284) remains at `v1.0-paper`.

The [Stage 2 Zenodo deposit](https://doi.org/10.5281/zenodo.25868539) contains the sanitized observations and a standalone copy of the software. Download the deposit ZIP and verify its SHA-256 before extracting it into a separate empty directory.

    1750a9d418f35bcce7c7c299d514c3280bc0abc4eaf277ac9f46cf6d0ac0ec2e  warpdrive61_jsa_stage2_option_c_deposit.zip

Run the following from the **extracted deposit root**, as described in [DEPOSIT.md](DEPOSIT.md).

    python -B paper/jsa_stage2/verify_deposit.py --figures

[SOURCE.sha256](SOURCE.sha256) lists the 65 shared engine, build, prompt, protocol, analysis and verifier files in repository-relative order. Check these against a fresh checkout of the tag, not a later development branch. The raw private logs, submission files and correspondence are excluded. Use the archive for numeric replication. Do not mix invalid B launches into the primary campaign. The failed composite-state digest diagnostic is preserved.

See [amendments](AMENDMENTS.md) and [upstream dependencies](UPSTREAM_ACQUISITION.md). The study adapter is opt-in via WARP_STUDY_PLAN. Use a normal environment without that variable for interactive sessions.
