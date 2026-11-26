# Skill-based prompts

Der Agent bekommt ein gemeinsames Überskelett (`system.md`) und lädt die
passenden Skills selbst — bei OpenCode über das native `skill`-Tool, bei Pi per
`read` aus der automatisch angehängten Skill-Liste.

```text
prompts/skill-based/
|-- system.md                         # Systemprompt: Rolle, Workflow, Targets, Split, processor.py, Report
|-- augmentation.md                   # wird bei --augment in {{DATA_AUGMENTATION}} eingesetzt
|-- output-format/
|   |-- csv.md                        # wird je nach --output-format in {{OUTPUT_FORMAT_RULES}} eingesetzt
|   `-- parquet.md
`-- skills/
    |-- tabular/SKILL.md              # Tabellen, Zeitreihen-Alignment, Preprocessing, validate_tabular
    |-- tabular-augmentation/SKILL.md
    |-- image/SKILL.md                # images/masks/annotations, Annotationsschemata, validate_image
    |-- image-augmentation/SKILL.md
    |-- audio/SKILL.md                # Waveform vs. Mel, Speaker-Splits, validate_audio
    |-- audio-augmentation/SKILL.md
    |-- document/SKILL.md             # PDF/Text, eine Zeile pro Dokument, minimale Manifeste (keine Augmentierung)
    `-- multimodal/SKILL.md           # mehrere Modalitäten pro Beobachtung (keine Augmentierung)
```

## Ablauf

1. Der Host baut den Systemprompt aus `system.md` (einmal pro Lauf):
   - `{{DATA_AUGMENTATION}}`: ohne Flag „disabled“, mit `--augment`
     der Inhalt von `augmentation.md`.
   - `{{OUTPUT_FORMAT}}` und `{{OUTPUT_FORMAT_RULES}}`: `csv` bzw. `parquet` und
     die Regeln aus `output-format/<format>.md`.
2. Skills registrieren:
   - OpenCode: Das Image kopiert `skills/` nach `/etc/opencode/skills`;
     `docker/opencode/opencode.json` registriert den Ordner über `skills.paths`
     und erlaubt das `skill`-Tool. Die Skill-Liste steht in der Beschreibung des
     `skill`-Tools.
   - Pi: Das Image kopiert `skills/` nach `/etc/pi/skills`; `docker/pi/runner.py`
     übergibt `--no-skills --skill /etc/pi/skills` (keine automatische Suche,
     nur dieser Ordner). Pi hängt die Liste als `<available_skills>` an den
     Systemprompt an.
3. Der Agent inspiziert die Daten, wählt die Modalität und lädt den
   Modalitäts-Skill (Dokumentation in `report.md`, Abschnitt `Modality and skill`).
4. Nur bei aktivierter Augmentierung lädt er nach dem Einfrieren des Splits
   zusätzlich `<modalität>-augmentation`.

## Ausführen

```bash
uv run agentic-data-engineer --example bearing --provider kit --model kit.deepseek-v4-flash
```

`system.md` ist der Standard-Prompt; `--prompt` ist nicht nötig. Skill-Änderungen
landen beim nächsten Start im Container, weil `scripts/opencode start` das Image
mit `--build` neu baut. Lokal prüfen, welche Skills OpenCode findet:

```bash
opencode debug skill
```

(mit einer `opencode.json`, deren `skills.paths` auf diesen `skills/`-Ordner zeigt).

## Neuen Skill hinzufügen

Ordner `skills/<name>/SKILL.md` mit Frontmatter `name` (= Ordnername, kebab-case)
und `description` (was + wann). Neue Modalitäten zusätzlich in `system.md` unter
„Decide the primary modality“ ergänzen.

## Hinweise

- Die Datenvalidatoren liegen im MCP-Server (`mcp_server/`). Tabellen-, Bild- und
  Audio-Skills verwenden `validate_tabular`, `validate_image` und
  `validate_audio`; dafür muss der MCP-Server laufen (`./scripts/mcp start`).
  OpenCode ruft sie nativ auf, Pi über die Extension `docker/pi/extensions/ade-tools.ts`.
  Der Agent listet seine Aufrufe in `validation.json`; der Host führt sie nach
  dem Lauf erneut aus und gibt Fehler an die Agent-Session zurück.
- Augmentierung ist Code: Der Agent schreibt `augment.py` (`augment(split_dir)`)
  ausschließlich mit der Bibliothek `ade_augment` (`src/ade_augment/`). Der Host
  prüft das statisch, packt `augment.py` und eine Kopie der Bibliothek in `data/`
  und lässt `process()` + `augment()` isoliert neu laufen (byte-identisch).
  `validate_augmentation` (MCP) vergleicht `train` mit `train_augmented` und
  prüft Originale, Audit, Herkunft, Targets und bei Bildern Pixel.
- Für Dokumente und multimodale Daten gibt es keinen Augmentierungs-Skill.
  `--augment` führt dort zu einem abgelehnten Lauf (Host verlangt
  `augment.py`); der Agent ist angewiesen, keine Augmentierung zu erfinden.
- Bei Pi muss das Modell die `SKILL.md` selbst lesen. `system.md` verlangt das
  ausdrücklich, garantiert ist es aber nicht.
