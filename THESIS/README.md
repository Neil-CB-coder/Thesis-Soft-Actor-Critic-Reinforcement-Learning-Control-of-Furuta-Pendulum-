# THESIS folder guide

- `FurutaSimulation/`: code, firmware, models and working results. Start with `FurutaSimulation/README.md` for the organized layout, launcher commands and path-handling changes.
- `Documents/Proposal/`: signed proposal and acceptance documents.
- `Documents/Signatures/`: signature images.
- `References/Background Reading/`: formerly `Sources/Sources for Thesis`.
- `References/Literature Review/`: formerly `Sources/Sources for Thesis (Actual)`; original section groupings preserved.
- `Experiment Archive/Alpha Damping Results/`: original Test1, Test2 and Test3 snapshots. Test2 includes code and model assets; keep the complete bundle together.
- `Experiment Archive/Theta Damping Results/`: original Test1, Test2 and Test3 snapshots.

## Results and preservation

Working results can be overwritten by subsequent experiments. Preserve dated snapshots in `Experiment Archive` with the script/model version, settings, firmware and original data filenames. Alpha Test3 and Theta Test3 matched their corresponding working results during the initial organization review; the later simulation cleanup changes only the working theta candidate XML mesh path, not its fitted parameters or CSV data.

Historical theta candidate XML files in `Experiment Archive` still reference absent local mesh directories. They were not changed by the simulation cleanup. Restore the matching assets or explicitly adapt references before loading those archived models. Do not merge mesh folders based on filenames: root simulation arm/pendulum meshes differ from validation versions.

`FurutaSimulation/Final Files/` is user-managed and was left exactly unchanged. See the simulation README for explicit model selection in the general validator; no model was silently selected from that folder.

Backups and before/after manifests from these organization tasks are stored with the Codex task outputs. No hardware experiments were run during organization. Full simulation validation requires the project's installed runtime dependencies.
