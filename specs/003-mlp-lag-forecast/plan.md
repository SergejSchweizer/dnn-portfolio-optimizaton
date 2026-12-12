# Implementation Plan: MLP-Return-Prognosen mit Lag-Auswahl

**Branch**: `003-mlp-plan` | **Date**: 2026-12-10 | **Spec**: [spec.md](spec.md)

**Input**: `specs/003-mlp-lag-forecast/spec.md`

> **Historischer Planungsstand:** Dieser Plan beschreibt den ursprünglichen separaten MLP-Notebookpfad. Das finale Ergebnis wurde in `notebooks/etf_study.ipynb` integriert. Für aktuelle ausführbare Anweisungen siehe [quickstart.md](quickstart.md).

## Summary


Für jeden ETF ein eigenes MLP mit Lags 1–30 täglicher Log-Renditen und Ziel `ln(P[t+25]/P[t])` aufbauen. SFFS wählt Lags anhand dreier expandierender, bereinigter Zeitfenster vor 2018; nach bedingten Ausschlüssen wird vom tatsächlich erreichten Set weiter ausgewählt. Anschließend endgültige Modelle auf allen zulässigen Vor-2018-Beobachtungen trainieren und mit Nullrendite-Baseline für 2018–2022 auswerten. Ein gespeichertes Notebook mit Inhaltsverzeichnis und nummerierten Steps dokumentiert Ergebnisse und Grenzen.

## Technical Context

**Language/Version**: Bestehendes Python 3.14; separates `.venv-etf`, `.venv` und `.python-version` erhalten.

**Primary Dependencies**: Bestehende yfinance-, pandas-, exchange_calendars- und Notebook-Infrastruktur; scikit-learn für MLP, Skalierung und Metriken ergänzen und Versionen sperren.

**Storage**: Separater validierter Kurssnapshot für 2008–2022 und zugehörige Metadaten unter `data/mlp/`; bestehende `data/test/`-Dateien nicht verändern. Notebook und reproduzierbare Auswahl-/Modellergebnisse getrennt ablegen.

**Testing**: pytest mit kleinen deterministischen synthetischen Daten und konfigurierbarem kleinem Modell; Grenz-, Leakage-, Auswahl-, Fehler- und Notebook-Tests; separater vollständiger Rechenlauf.

**Target Platform**: Lokale Linux-Umgebung; Notebook interaktiv und headless ausführbar.

**Project Type**: Bestehendes Python-Paket, lokaler Forschungsworkflow und gespeichertes Notebook.

**Performance Goals**: Vollständige SFFS-Auswahl: mindestens 465 eindeutige Merkmalsmengen × 3 Folds × 5 ETFs = 6.975 Auswahl-Fits plus fünf finale Fits. Bedingte Ausschlüsse erhöhen die pfadabhängige Zahl; alle eindeutigen Kandidaten auswerten, Checkpoints schreiben, Laufzeit messen und dokumentieren.

**Constraints**: Kein Testzeitraum für Auswahl oder Training; keine stille Imputation; unveränderte Ziel- und Lag-Definition; Ergebnisberichte mit dokumentierten Fehlern und Testdaten-Exploration.

**Scale/Scope**: Fünf ETF-spezifische Modelle, 25 Kandidaten je Modell, 2008–2017 Entwicklung und 2018–2022 Test.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- Anforderungen: PASS — 25 Handelstage, zeitlich gereinigte Auswahl, fünf Modelle und berichtete Kennzahlen sind prüfbar definiert.
- Reproduzierbarkeit: PASS — Snapshot, Datum, Seeds, Software, Folds und Einstellungen werden aufgezeichnet; Testdaten bleiben aus dem Fit heraus.
- Verifikation: PASS — synthetische Grenz-, Leakage- und Regressionstests sowie unabhängige Prüfung und tatsächlicher Notebooklauf.
- Daten/Geheimnisse: PASS — öffentliche Kursdaten; keine Zugangsdaten in Artefakten; Quell- und Nutzungsbedingungen dokumentieren.
- Einfachheit: PASS — ein bestehendes Paket, ein Notebook und klar getrennte Daten; kein Dienst.
- Workflow: PASS für diese Planungsaktion auf eigenem Branch. Nach vollständiger Implementierung sind Review, Checks, Coverage und anschließend PR mit Auto-Complete gemäß Verfassung erforderlich; das Repository hat derzeit noch keinen Commit.

**Post-design gate**: PASS unter der Voraussetzung, dass der neue Datensnapshot vollständig validiert und seine Verfügbarkeit während der Implementierung bestätigt wird. Die bereits erfolgte Testdatenexploration begrenzt die Aussage eines vollständig blinden Tests.

## Project Structure

### Documentation (this feature)

```text
specs/003-mlp-lag-forecast/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── contracts/notebook.md
├── quickstart.md
└── tasks.md              # später durch $speckit-tasks
```

### Source Code (repository root)

```text
src/etf_prices/          # bestehender Abruf; separate parametrisierte Snapshot-Erweiterung
src/etf_prices/mlp/      # geplante Datensätze, Folds, Auswahl, Training, Berichte
notebooks/etf_study.ipynb  # geplantes gespeichertes Notebook
tests/                  # geplante gezielte Tests
data/mlp/               # lokale generierte Daten und Ergebnisse
pyproject.toml, uv.lock  # zusätzliche Abhängigkeit
```

**Structure Decision**: Bestehende Daten- und Notebook-Infrastruktur wiederverwenden, aber historischen Snapshot und MLP-Ergebnisse isolieren. Kein Webservice.

## Complexity Tracking

Keine Abweichung von der Verfassung. Die vollständige SFFS-Suche über 30 Lags ist durch die jüngste Nutzeranweisung festgelegt; die hohe Anzahl Fits wird nicht durch Testdatennutzung oder Auswahlverkürzung reduziert.
