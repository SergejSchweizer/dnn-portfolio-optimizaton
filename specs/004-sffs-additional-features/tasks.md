---
description: "Ausführbare Aufgaben für erweiterte ETF-Merkmale und SFFS"
---

# Tasks: Erweiterte ETF-Merkmale mit SFFS auswählen

**Input**: `specs/004-sffs-additional-features/`
**Prerequisites**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/study.md](contracts/study.md), [quickstart.md](quickstart.md)

**Tests**: Die Spezifikation verlangt unabhängige Akzeptanztests, kausale Kontrollfälle und nachvollziehbare Ergebnisse; die Verfassung verlangt geeignete Regressionstests. Die folgenden gezielten Tests sind deshalb Teil der Umsetzung.

**Format**: `- [ ] Tnnn [P?] [USn?] Beschreibung mit Pfad`; [P] gilt nur für Aufgaben ohne gegenseitige Abhängigkeit und ohne überlappende Schreibdateien. Aufgaben einer Datei nacheinander bearbeiten.

## Phase 1: Setup

**Ziel**: Bestehende Umgebung und Schnittstellen vor Änderungen sichern.

- [X] T001 Vorhandene Änderungen und aktuelle Lag-only-Schnittstellen in `src/etf_prices/mlp/selection.py`, `src/etf_prices/study.py` und `notebooks/etf_study.ipynb` erfassen; bestehende Nutzerdaten und Konfiguration bei allen Folgeaufgaben erhalten.
- [X] T002 Python-3.14-Testumgebung gemäß `specs/004-sffs-additional-features/quickstart.md` prüfen und gezielte vorhandene Tests als Ausgangsbasis dokumentieren; keine neue Laufzeitabhängigkeit ohne begründete Notwendigkeit hinzufügen.

## Phase 2: Grundlagen (blockieren alle User Stories)

**Ziel**: Versionierte und validierte Daten- und Definitionsverträge bereitstellen.

- [X] T003 [P] Regressionstests für fehlende OHLC-Felder, inkonsistente Adjustierung, ungültige High/Low-Werte, doppelte Sitzungen, Provenienz und alte Snapshots in `tests/test_mlp_snapshot.py` ergänzen.
- [X] T004 [P] Registry- und Wertevertrag einschließlich eindeutiger IDs, aller Familien/Parameter und dokumentierter Ausschlüsse in `tests/test_mlp_feature_registry.py` testen.
- [X] T005 Versionierten Abruf konsistent adjustierter ETF-OHLC-Daten und Validierung in `src/etf_prices/mlp/snapshot.py` implementieren; dazu `data-model.md` **Adjustierter ETF-Snapshot.Identität**, **Adjustierter ETF-Snapshot.Felder** und **Adjustierter ETF-Snapshot.Regeln** erfüllen, Provenienz/Hashes dokumentieren; Yahoo-Daten ohne historischen Verfügbarkeitsnachweis als explorativ kennzeichnen und alte Close-Snapshots lesbar halten.
- [X] T006 Stabile Merkmals-Registry und Datenstrukturen in `src/etf_prices/mlp/features.py` anlegen; `data-model.md` **Merkmalsdefinition und -wert.Identität**, **Merkmalsdefinition und -wert.Definition**, **Merkmalsdefinition und -wert.Wert** sowie **Merkmalsdefinition und -wert.Regeln** umsetzen; alte numerische Lag-Ordnung und angeforderte Duplikate bewahren.
- [ ] T007 Gemeinsamen Daten-, Katalog- und Ausschlussvertrag für die Studienorchestrierung in `src/etf_prices/study.py` anbinden; `data-model.md` **Beobachtung, Folds und Ausschlüsse.Ausschluss** sowie **Beziehungen und Kompatibilität** erfüllen und OHLC-Ausfälle je betroffenem Merkmal begründet behandeln.

**Checkpoint**: Snapshot und Katalog sind validierbar; keine User Story benötigt eine eigene konkurrierende Datenbasis.

## Phase 3: User Story 1 – Erweiterte Merkmale je ETF vergleichen (Priorität P1) 🎯 MVP

**Ziel**: Alle anwendbaren Merkmale je ETF neben den bisherigen Lags mit vollständiger SFFS untersuchen und auswählbare Teilmengen liefern.

**Unabhängiger Test**: Für einen synthetischen ETF alle Familien registrieren, eine kleine vollständige SFFS einschließlich Floating durchführen und anhand des Pfads eine beste Teilmenge mit mehreren Merkmalen, deterministische Gleichstände und begründete OHLC-Auslassung nachweisen.

### Tests für User Story 1

- [X] T008 [P] [US1] Referenztests in `tests/test_mlp_features.py` für alle universellen Fenster, Dezimalrenditen, RSI-/EMA-/MACD-Initialisierung, Autokorrelationen, OHLC-Formeln, kausales Warm-up, Duplikate, Nullnenner und konstante Reihen erstellen; Sollwerte gemäß `spec.md` FR-003–FR-008 und `research.md` R3 ableiten.
- [X] T009 [P] [US1] Generische SFFS-Tests in `tests/test_mlp_selection_features.py` für Feature-IDs, Mehrfachauswahl, Floating, vollständigen Pfad, 1e-12-Gleichstände, Lag-Adapter und Fehler bei ungültigen IDs ergänzen.
- [X] T010 [P] [US1] Unterbrechung, atomare Checkpoints, Fingerprint-Mismatch, deterministische parallele Wiederaufnahme und Ressourcenlimits in `tests/test_mlp_selection_resume.py` mit kleinen Fixtures prüfen.

### Implementierung für User Story 1

- [X] T011 [US1] Universelle Rendite-, Trend-, Risiko-, RSI- und Z-Score-Merkmale gemäß `specs/004-sffs-additional-features/spec.md` FR-003/FR-004 und `research.md` R3 in `src/etf_prices/mlp/features.py` implementieren; undefinierte Werte und Warm-up nach `data-model.md` **Merkmalsdefinition und -wert.Wert** behandeln.
- [X] T012 [US1] EMA-/MACD-, Momentum-, Auto-Korrelations- und OHLC-Merkmale gemäß `specs/004-sffs-additional-features/spec.md` FR-005–FR-007 und `research.md` R3 in `src/etf_prices/mlp/features.py` implementieren; vollständigen Katalog einschließlich rechnerischer Duplikate beibehalten.
- [X] T013 [US1] Generische SFFS über eindeutige Feature-IDs in `src/etf_prices/mlp/selection.py` implementieren; Vorwärtsschritte, bedingte Ausschlüsse, gepoolten MSE, deterministische Gleichstände und Ende erst bei voller Kandidatenmenge gemäß `data-model.md` **SFFS-Lauf, Bewertung und Checkpoint.Teilmenge** und **SFFS-Lauf, Bewertung und Checkpoint.Auswahlpfad** bereitstellen; alten Lag-only-Adapter bewahren.
- [X] T014 [US1] Prozessparallele Kandidat/Fold-Ausführung in `src/etf_prices/mlp/selection.py` an verfügbare CPU-Affinität, CPU-Quoten und Speicher anpassen, innere numerische Threads begrenzen und stabile Ergebnisaggregation sicherstellen; gegebenenfalls geringere Auslastung dokumentieren.
- [X] T015 [US1] Versionierte atomare Checkpoints, Statusübergänge und Wiederaufnahme mit vollständigem Daten-, Katalog-, Fold-, Konfigurations-, Code- und Abhängigkeits-Fingerprint in `src/etf_prices/mlp/selection.py` und `src/etf_prices/mlp/pipeline.py` gemäß `data-model.md` **SFFS-Lauf, Bewertung und Checkpoint.Laufidentität** und **SFFS-Lauf, Bewertung und Checkpoint.Zustände** umsetzen; alte Checkpoints ablehnen.
- [ ] T016 [US1] Pro ETF erweiterte Auswahl mit dokumentiertem Katalog, Pfad, Fortschritt, Auswahl und Fehlern in `src/etf_prices/mlp/pipeline.py` ausführen; `data-model.md` **SFFS-Lauf, Bewertung und Checkpoint.Bewertung** sowie `contracts/study.md` beachten.

**Checkpoint**: US1 ist mit kleinem synthetischem Lauf eigenständig prüfbar; dies ersetzt nicht den späteren vollständigen Forschungslauf.

## Phase 4: User Story 3 – Zeitlich korrekte und wiederholbare Bewertung (Priorität P1)

**Ziel**: Kausale Merkmale, einheitliche Stichprobe, purged Folds und von Testdaten unabhängige Auswahl sicherstellen.

**Unabhängiger Test**: Zwei synthetische Datensätze mit gleichem Verlauf bis t und veränderten späteren Werten vergleichen; Merkmale bis t bleiben identisch, und Änderungen an Testzielen verändern Auswahl und Training nicht. Fold- und Grenzfälle explizit prüfen.

### Tests für User Story 3

- [X] T017 [P] [US3] Kausalitäts- und Leakage-Tests in `tests/test_mlp_feature_causality.py` für künftige Preise, Testziele, Trainingsskalierung und warm-up-vor-Fold erstellen; fehlenden oder ungültigen Nachweis zeitpunktbezogener Verfügbarkeit als explorative Einschränkung ausweisen und keine Verifikation behaupten.
- [X] T018 [P] [US3] Tests in `tests/test_mlp_common_sample.py` für identische Ursprungszeilen/Folds beider Ansätze, Ausschlussgründe, ausreichende Stichprobe und tatsächliche 25-Sitzungen-Purge-Grenzen erstellen.

### Implementierung für User Story 3

- [X] T019 [US3] Gemeinsame gültige ETF-Stichprobe vor Kandidatenbewertung in `src/etf_prices/mlp/dataset.py` erstellen, Warm-up/Ausschlüsse je Split erfassen und ausschließlich bis Ursprung verfügbare Informationen verwenden; `data-model.md` **Beobachtung, Folds und Ausschlüsse.Beobachtung**, **Beobachtung, Folds und Ausschlüsse.Stichprobe** und **Beobachtung, Folds und Ausschlüsse.Ausschluss** erfüllen.
- [X] T020 [US3] Zeitliche Folds und Überprüfung tatsächlicher Zieltermine in `src/etf_prices/mlp/folds.py` und `src/etf_prices/mlp/model.py` für allgemeine Merkmale bewahren; `data-model.md` **Beobachtung, Folds und Ausschlüsse.Fold** erfüllen und Skalierung ausschließlich auf Fold-Training fitten.
- [ ] T021 [US3] Erweiterten und Lag-only-Lauf in `src/etf_prices/mlp/pipeline.py` auf identischen Zeilen/Folds und mit identischen Einstellungen ausführen; Testziele bei Auswahl ausschließen und bei zu kleinen Stichproben kontrolliert abbrechen.

**Checkpoint**: Kausalitäts-, Fold- und Vergleichstests bestehen; zusätzliche Werte der Zukunft und Testziele beeinflussen keine Auswahlentscheidung.

## Phase 5: User Story 2 – Ergebnisse und Grenzen nachvollziehen (Priorität P2)

**Ziel**: Beide neuen Modellläufe, historischen Vergleich, Nullbaseline und vollständige Provenienz darstellen.

**Unabhängiger Test**: Mit gespeicherten synthetischen vollständigen Berichten alle Ausgaben prüfen; unvollständige oder inkompatible Berichte dürfen nicht als fertiges Ergebnis erscheinen.

### Tests für User Story 2

- [ ] T022 [P] [US2] Vertragstests in `tests/test_mlp_feature_report.py` für beide Ansätze, gleiche Stichproben, Pfade, Metriken, Provenienz, Ausschlüsse und alte Berichtsformate ergänzen.
- [ ] T023 [P] [US2] Notebook-/Runner-Tests in `tests/test_mlp_feature_notebook.py` für Tabellen, dokumentierte Einschränkungen, Cache-Validierung und keine Veröffentlichung unvollständiger Läufe ergänzen.

### Implementierung für User Story 2

- [ ] T024 [US2] Versionierte Ergebnisse und Vergleichstabellen in `src/etf_prices/study.py` erstellen: Katalog, Ausschlüsse, Scores, Fold-/Testmetriken, Nullbaseline, historischen Lauf und abweichende Bedingungen; `data-model.md` **SFFS-Lauf, Bewertung und Checkpoint.Bewertung** und **Beziehungen und Kompatibilität** erfüllen.
- [ ] T025 [US2] Gespeicherte vollständige Ergebnisse, Auswahlschritte und Vergleich im `notebooks/etf_study.ipynb` anzeigen; explorierten Testzeitraum, überlappende Horizonte und Grenzen rückwirkend adjustierter Daten nennen.
- [ ] T026 [US2] Cache- und Veröffentlichungsschutz in `src/etf_prices/notebook_runner.py` und `src/etf_prices/study.py` für neue Formatversionen, Fingerprints und Laufstatus ergänzen; bestehende verifizierte historische Ergebnisse lesbar lassen und angefangene Läufe nicht veröffentlichen.

**Checkpoint**: Benutzer können Ergebnisse und Einschränkungen aus einem vollständigen synthetischen Bericht nachvollziehen.

## Phase 6: Abschluss und übergreifende Prüfung

- [X] T027 [P] `README.md` und `specs/004-sffs-additional-features/quickstart.md` um tatsächliche Start-/Wiederaufnahmeparameter, OHLC-Herkunft, Testbefehle, CPU-Regeln und die Laufzeituntergrenze ergänzen; keine nicht gemessene Laufzeit behaupten.
- [X] T028 Gezielte Tests aus `tests/test_mlp_features.py`, `tests/test_mlp_selection_features.py`, `tests/test_mlp_selection_resume.py`, `tests/test_mlp_feature_causality.py`, `tests/test_mlp_common_sample.py`, `tests/test_mlp_feature_report.py`, `tests/test_mlp_feature_notebook.py` und vorhandene relevante Regressionstests gemäß `specs/004-sffs-additional-features/quickstart.md` ausführen und Ergebnisse dokumentieren.
- [ ] T029 Nach bestandenen Tests den vollständigen erweiterten und Lag-only-SFFS-Lauf für SPY, TLT, GLD, DBO und SHY gemäß `specs/004-sffs-additional-features/quickstart.md` ausführen beziehungsweise kompatibel fortsetzen; validierte vollständige Artefakte unter `data/mlp/` erzeugen und ausdrücklich belegte Datenfehler pro ETF berichten.
- [ ] T030 Den vollständigen Studienbericht und `notebooks/etf_study.ipynb` anhand `specs/004-sffs-additional-features/contracts/study.md` verifizieren; Akzeptanzkriterien SC-001–SC-005 und Unterschiede der historischen Stichprobe prüfen, ohne unvollständige Läufe als erfolgreich darzustellen.
- [ ] T031 Tatsächlichen Diff und Test-/Laufevidenz durch unabhängigen Reviewer nach den geltenden Entwicklungsanweisungen prüfen lassen, validierte Befunde beheben und in `specs/004-sffs-additional-features/tasks.md` nur nach erfolgreicher Prüfung abhaken.

## Dependencies & Execution Order

- Phase 1 → Phase 2 → US1 (Phase 3). US1 bildet den Kandidaten- und SFFS-Kern.
- US3 (Phase 4) integriert den Kern von US1 mit gemeinsamer Stichprobe und zeitlicher Prüfung; ihre Tests und das Design können früher vorbereitet werden, Implementierungsintegration folgt US1.
- US2 (Phase 5) integriert vollständige Ergebnisse aus US1 und US3; Berichtstests können mit synthetischen Fixtures separat vorbereitet werden.
- Abschluss folgt US1, US3 und US2. Der echte Vollversuch T029 folgt erfolgreichen kleinen Tests; T030 und T031 benötigen dessen tatsächlichen Status und Evidenz. Datenfehler sind gemäß Spec auszuweisen.
- Innerhalb jeder Phase erst Tests entwerfen, danach Implementierung; Aufgaben mit identischen Dateien sequenziell ausführen. [P] signalisiert unabhängige, konfliktfreie Schreibbereiche, nicht einen Zwang zur parallelen Delegation.

## Parallel Examples

### User Story 1

T008 (`tests/test_mlp_features.py`), T009 (`tests/test_mlp_selection_features.py`) und T010 (`tests/test_mlp_selection_resume.py`) können gleichzeitig vorbereitet werden. T011 und T012 ändern dieselbe Datei und laufen sequenziell; T013–T015 sind wegen derselben Auswahl- und Checkpoint-Schnittstellen ebenfalls zu koordinieren.

### User Story 3

T017 (`tests/test_mlp_feature_causality.py`) und T018 (`tests/test_mlp_common_sample.py`) können parallel entstehen; T019–T021 folgen ihren jeweiligen Daten- und Schnittstellenabhängigkeiten.

### User Story 2

T022 (`tests/test_mlp_feature_report.py`) und T023 (`tests/test_mlp_feature_notebook.py`) können mit unabhängigen Fixtures parallel entstehen. T024–T026 nacheinander integrieren, da sie gemeinsame Berichts- und Cacheverträge betreffen.

## Implementation Strategy

**MVP**: Phase 1 und 2 sowie US1 ergeben eine einzeln prüfbare generische Merkmalsauswahl für einen synthetischen ETF. Für den verlangten belastbaren Produktumfang sind US3, US2 und der dokumentierte vollständige Fünf-ETF-Lauf ebenfalls erforderlich.

**Inkrementell**: Erst Formeln/SFFS im kleinen Rahmen prüfen, anschließend zeitliche Isolation und identische Vergleichsdaten sichern, danach Bericht/Notebook integrieren und zuletzt den ressourcenintensiven Lauf ausführen. Die Umsetzung nicht mit einem synthetischen Lauf als vollständiges Experiment ausgeben.
