# Independent TabSyn verification prompt

Review the requested TS task against its acceptance criteria. Start with the actual training checkout, uncommitted changes, configuration and archived run artifacts. Identify the revision and assumptions before reading earlier conclusions. Use [the verification policy](AGENT.md).

1. Trace a supplied split from training and validation data through preprocessing, VAE selection, diffusion, reload and sampling. Check membership, public vocabulary, training-only numerical fitting, column order and inverse transformations.
2. Compare both stopping paths. Inspect the selected epoch, checkpoint filename and sample hashes. Distinguish the best diffusion training loss from the VAE validation criterion. Check that the full run kept both checkpoints.
3. Reconcile report IDs, β, split, selected epoch, row counts and the seven finite metrics. Review category replacements. Independently compare means and sample deviations across the ten splits per setting.
4. Report each claim with supporting files, commands and limits. Distinguish scientific uncertainty, missing evidence and code defects. Explain what would expose an incorrect implementation.
5. For a review-only request leave code, data, results and task files unchanged. Present findings in severity order with a concrete next check. Keep quality, utility and membership inference claims separate.
