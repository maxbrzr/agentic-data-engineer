# Skill-based prompts

The agent gets one shared skeleton (`system.md`) and loads the matching skills
itself: OpenCode through its native `skill` tool, Pi by `read`ing them from the
skill list appended to its system prompt.

```text
prompts/skill-based/
|-- system.md                         # system prompt: role, workflow, targets, split, processor.py, report
|-- augmentation.md                   # inserted at {{DATA_AUGMENTATION}} with --augment
|-- output-format/
|   |-- csv.md                        # inserted at {{OUTPUT_FORMAT_RULES}} depending on --output-format
|   `-- parquet.md
`-- skills/
    |-- tabular/SKILL.md              # tables, time-series alignment, preprocessing, validate_tabular
    |-- tabular-augmentation/SKILL.md
    |-- image/SKILL.md                # images/masks/annotations, annotation schemas, validate_image
    |-- image-augmentation/SKILL.md
    |-- audio/SKILL.md                # waveform vs. Mel, speaker splits, validate_audio
    |-- audio-augmentation/SKILL.md
    |-- document/SKILL.md             # PDF/text, one row per document, minimal manifests (no augmentation)
    `-- multimodal/SKILL.md           # several modalities per observation (no augmentation)
```

## Flow

1. The host builds the system prompt from `system.md` (once per run):
   - `{{DATA_AUGMENTATION}}`: "disabled" without the flag, the content of
     `augmentation.md` with `--augment`.
   - `{{OUTPUT_FORMAT}}` and `{{OUTPUT_FORMAT_RULES}}`: `csv` or `parquet` and
     the rules from `output-format/<format>.md`.
2. Skill registration:
   - OpenCode: the image copies `skills/` to `/etc/opencode/skills`;
     `docker/opencode/opencode.json` registers the folder via `skills.paths`
     and allows the `skill` tool. The skill list is part of the `skill` tool's
     description.
   - Pi: the image copies `skills/` to `/etc/pi/skills`; `docker/pi/runner.py`
     passes `--no-skills --skill /etc/pi/skills` (no automatic discovery, only
     this folder). Pi appends the list as `<available_skills>` to the system
     prompt.
3. The agent inspects the data, chooses the modality and loads the modality
   skill (documented in `report.md`, section `Modality and skill`).
4. Only with augmentation enabled does it also load `<modality>-augmentation`,
   after the split is frozen.

## Run

```bash
uv run ade bearing --provider kit --model kit.deepseek-v4-flash
```

`system.md` is the default prompt; `--prompt` is not needed. Skill changes reach
the container on the next start, because `scripts/opencode start` rebuilds the
image with `--build`. To check locally which skills OpenCode finds:

```bash
opencode debug skill
```

(with an `opencode.json` whose `skills.paths` points at this `skills/` folder).

## Adding a skill

Create `skills/<name>/SKILL.md` with frontmatter `name` (= folder name,
kebab-case) and `description` (what + when). For a new modality, also add it to
"Decide the primary modality" in `system.md`.

## Notes

- The data validators live in the MCP server (`mcp_server/`). The tabular,
  image, audio and multimodal skills use `validate_tabular`, `validate_image`,
  `validate_audio` and `validate_series`; the MCP server must be running
  (`./scripts/mcp start`). OpenCode calls them as `ade-tools_<tool>`, Pi
  through its built-in MCP support (`docker/pi/mcp.json`) as
  `mcp__ade_tools__<tool>`. After the run the host replays the agent's last
  call of each validator (read from the session) and hands failures back to
  the agent session.
- Augmentation is code: the agent writes `augment.py` (`augment(split_dir)`)
  using only the `ade_augment` library (`src/ade_augment/`). The host checks it
  statically, packages `augment.py` and a copy of the library into `package/`, and
  re-runs `process()` + `augment()` in isolation (byte-identical).
  `validate_augmentation` (MCP) compares `train` with `train_augmented` and
  checks originals, audit, lineage, targets and, for images, pixels.
- There is no augmentation skill for documents and multimodal data.
  `--augment` makes such a run fail (the host requires `augment.py`); the agent
  is told not to invent augmentation.
- With Pi, the model has to read `SKILL.md` itself. `system.md` requires this
  explicitly, but it is not guaranteed.
