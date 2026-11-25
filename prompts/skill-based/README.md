# Skill-based prompts (Experiment)

Statt eines monolithischen Prompts pro Modalität bekommt der Agent ein gemeinsames
Überskelett (`system.md`) und lädt die passenden Skills selbst — bei OpenCode über
das native `skill`-Tool, bei Pi per `read` aus der automatisch angehängten
Skill-Liste.

```text
prompts/skill-based/
|-- system.md                         # Systemprompt: Rolle, Workflow, Targets, Split, parser.py, Report
|-- augmentation/system.md            # wird bei --data-augmentation in {{DATA_AUGMENTATION}} eingesetzt
`-- skills/
    |-- tabular/SKILL.md              # Tabellen, Zeitreihen-Alignment, Preprocessing, test_tabular_splits
    |-- tabular-augmentation/SKILL.md
    |-- image/SKILL.md                # images/masks/annotations, Annotationsschemata, test_image_validation
    |-- image-augmentation/SKILL.md
    |-- audio/SKILL.md                # Waveform vs. Mel, Speaker-Splits, test_audio_validation
    |-- audio-augmentation/SKILL.md
    `-- document/SKILL.md             # PDF/Text, eine Zeile pro Dokument, minimale Manifeste (keine Augmentierung)
```

## Ablauf

1. OpenCode: Das Image kopiert `skills/` nach `/etc/opencode/skills`;
   `docker/opencode/opencode.json` registriert den Ordner über `skills.paths`
   und erlaubt das `skill`-Tool.
   Pi: Das Image kopiert `skills/` nach `/etc/pi/skills`; `docker/pi/runner.py`
   übergibt `--skill /etc/pi/skills` (lädt trotz `--no-skills`, sonst keine
   Discovery). Pi hängt die Liste auch an einen eigenen `--system-prompt` an.
   In beiden Fällen sieht das Modell automatisch Name und `description` jedes Skills.
2. Der Agent inspiziert die Daten, wählt die Modalität und lädt den
   Modalitäts-Skill (Dokumentation in `report.md`, Abschnitt `Modality and skill`).
3. Augmentierung: `{{DATA_AUGMENTATION}}` in `system.md` wird wie bei den alten
   Prompts vom Host ersetzt — ohne Flag durch „disabled“, mit
   `--data-augmentation` durch `augmentation/system.md`. Nur dann lädt der Agent
   zusätzlich `<modalität>-augmentation`.

## Ausführen

```bash
uv run --extra opencode agentic-data-engineer --example bearing --harness opencode --provider opencode --model deepseek-v4-flash-free --prompt prompts/skill-based/system.md
```

Skill-Änderungen landen beim nächsten Start im Container, weil `scripts/opencode
start` das Image mit `--build` neu baut. Lokal prüfen, welche Skills OpenCode findet:

```bash
opencode debug skill
```

(mit einer `opencode.json`, deren `skills.paths` auf diesen `skills/`-Ordner zeigt).

## Neuen Skill hinzufügen

Ordner `skills/<name>/SKILL.md` mit Frontmatter `name` (= Ordnername, kebab-case)
und `description` (was + wann). Neue Modalitäten zusätzlich in `system.md` unter
„Decide the primary modality“ ergänzen.

## Hinweise

- Für Dokumente gibt es noch keinen Augmentierungs-Skill. `--data-augmentation` bei
  Dokument-Datensätzen führt deshalb zu einem abgelehnten Lauf (Host verlangt
  `augmentation.csv`); der Agent ist angewiesen, keine Augmentierung zu erfinden.
- Pi hat kein `skill`-Tool; das Modell muss die `SKILL.md` selbst lesen. `system.md`
  verlangt das ausdrücklich, garantiert ist es aber nicht.
- Die Skills sind im Image immer registriert, also auch bei Läufen mit den alten
  monolithischen Prompts sichtbar.
- `skills/*-augmentation/SKILL.md` sind aus `legacy/prompts/augmentation/*.md`
  entstanden (mit Frontmatter und angepasstem Wortlaut) und sind jetzt die
  maßgebliche Fassung; die Legacy-Dateien werden nicht mehr weitergepflegt.
