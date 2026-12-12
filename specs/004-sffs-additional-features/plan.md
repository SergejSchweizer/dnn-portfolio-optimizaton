# Implementation Plan: Erweiterte ETF-Merkmale mit SFFS auswählen

**Branch**: `plan-sffs-additional-features` | **Date**: 2026-12-10 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/004-sffs-additional-features/spec.md`

## Summary

Pro ETF einen kausalen Merkmalskatalog aus adjustierten Kurs- und, wo vorhanden, konsistent adjustierten OHLC-Daten sowie bisherigen Lags erstellen. Die bestehende SFFS auf stabile allgemeine Merkmal-IDs erweitern und bis zur vollständigen Kandidatenmenge ausführen. Daneben die Lag-only-SFFS auf derselben gültigen Stichprobe und denselben Folds wiederholen; beide Ergebnisse, alte Referenz und Nullbaseline nachvollziehbar darstellen. Versionierte Snapshots, Cache-Fingerprints, CPU-parallele Ausführung und atomare Checkpoints erhalten Wiederholbarkeit und Wiederaufnahme.

## Technical Context

**Language/Version**: Python 3.14 (`pyproject.toml` >=3.14,<3.15).

**Primary Dependencies**: bestehende pandas, NumPy (transitiv), scikit-learn, yfinance, joblib, exchange_calendars und Notebook-Abhängigkeiten; keine zusätzliche Feature-Bibliothek nötig.

**Storage**: versionierte CSV-/JSON-Snapshots und Modellartefakte unter `data/mlp/`; altes Ergebnisformat lesbar halten, neue Checkpoints versionieren und validieren.

**Testing**: pytest; kleine deterministische synthetische Fixtures und gezielte Notebook-/Vertragstests vor einem kostspieligen Vollversuch.

**Target Platform**: bestehende lokale Linux-/Python-Umgebung; verfügbare CPU-Affinität und Ressourcenlimits beachten.

**Project Type**: wissenschaftliches Python-Paket mit Notebook-Runner.

**Performance Goals**: für unabhängige Kandidat/Fold-Fits möglichst alle zulässigen Kerne auslasten; kein erfundenes Laufzeitversprechen. Fortschritt, geschätzte Arbeit und Wiederaufnahme ausweisen.

**Constraints**: 25-Handelstage-Ziel; drei purged expanding folds 2015–2017, Entwicklung vor 2018, Test 2018–2022; vollständige SFFS, kein Zeit-/Kardinalitätsabbruch als vollständiger Erfolg; fit-lokale Skalierung; keine zukünftigen Beobachtungen. Yahoo-Daten ohne Zeitpunktnachweis explorativ zulassen; nicht nachweisbare historische Verfügbarkeit deutlich ausweisen.

**Scale/Scope**: fünf ETFs; bis zu 111 Kandidaten je ETF (30 Lags einschließlich `lag_1`–`lag_30`, zusätzlich ein 50-Sitzungs-Renditefenster, 48 universell, 9 EMA/MACD, 9 Momentum, 14 OHLC). Vollständiger Vorwärtspfad mindestens 6.216 verschiedene Teilmengen und 18.648 Fold-Fits je ETF, bei fünf ETFs mindestens 93.240 Fold-Fits plus Floating, Lag-only-Auswahl und finale Fits. Ohne OHLC 97 Kandidaten: mindestens 4.753 Teilmengen bzw. 14.259 Fold-Fits je ETF. Auswahlpfad kann diese Untergrenzen erheblich überschreiten.

## Constitution Check

**Vor Phase 0: bestanden.** Spec enthält Akzeptanzkriterien; zeitliche Isolation, Seeds und Datenherkunft sind vorgesehen. Tests decken Formel-, Leakage-, Wiederaufnahme-, Fehler- und Berichtsfälle ab. Keine Secrets oder zusätzliche Dienste vorgesehen. Generische Auswahl und neue Datenfelder sind notwendige Erweiterungen vorhandener Komponenten. CPU-Affinität, Ressourcenlimits und Vermeidung verschachtelter Threads sind verbindlich.

**Nach Nutzerentscheidung vom 2026-12-10:** Eine nachträglich abgerufene Yahoo-Momentaufnahme beweist historische Datenverfügbarkeit nicht; Nutzer erlaubt ihre explorative Nutzung mit deutlicher Kennzeichnung. Zeitlich kausale Berechnung und Trennung von Fit und Test bleiben verbindlich; Ergebnisse dürfen keine verifizierte Point-in-time-Verfügbarkeit behaupten.

## Project Structure

### Documentation (this feature)

```text
specs/004-sffs-additional-features/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/
    └── study.md
```

### Source Code (repository root)

```text
src/etf_prices/
├── study.py                 # Orchestrierung, Berichte, Cache-Validierung
├── notebook_runner.py       # transaktionale Notebook-Ausführung
└── mlp/
    ├── snapshot.py          # Datenvertrag / OHLC-Snapshot erweitern
    ├── dataset.py           # gemeinsame Beobachtungen und Ziel
    ├── features.py          # neue kausale Merkmalsberechnung
    ├── folds.py             # bestehende zeitliche Folds
    ├── selection.py         # generische Feature-IDs, SFFS und Checkpoints
    ├── model.py             # bestehende fold-lokale Skalierung und MLP
    └── pipeline.py          # Auswahlläufe und Ergebnisversionierung
notebooks/etf_study.ipynb    # Kandidaten, Vergleich und Grenzen
/tests/                      # gezielte Feature-, Auswahl-, Snapshot- und Studientests
```

**Structure Decision**: Bestehendes Paket und Notebook erweitern; Formeln in einem fokussierten Modul bündeln. `features.py` ist ein geplanter neuer Pfad. Bestehende Projektkonfiguration und fremde Änderungen bleiben erhalten.

## Complexity Tracking

Keine Verfassungsverletzung; Versionierung und Checkpoint-Fingerprints sind für sichere Wiederaufnahme und Rückwärtskompatibilität erforderlich.
