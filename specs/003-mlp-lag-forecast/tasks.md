---
description: "Aufgaben für ETF-MLPs mit rückwärtsgerichteter Lag-Auswahl"
---
# Tasks: MLP-Return-Prognosen mit Lag-Auswahl

> **Historischer Aufgabenstand:** Abgeschlossene Notebook-Aufgaben unten dokumentieren den ursprünglichen geteilten Implementierungspfad. Das einzige aktuelle Notebook ist `notebooks/etf_study.ipynb`; ausführbare Anweisungen stehen in [quickstart.md](quickstart.md).

**Input**: `specs/003-mlp-lag-forecast/`  
**Prerequisites**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [data-model.md](data-model.md), [Notebook-Vertrag](contracts/notebook.md), [quickstart.md](quickstart.md)

**Tests**: Die Spezifikation fordert unabhängig prüfbare Szenarien; die Projektverfassung verlangt angemessene Regressionstests. `[P]` kennzeichnet unabhängige Aufgaben ohne konkurrierende Dateischreibzugriffe. Pfade sind relativ zum Repository.

## Phase 1: Setup

- [X] T001 Ergänze scikit-learn in `pyproject.toml` und `uv.lock`; verwende Python 3.14 mit `UV_PROJECT_ENVIRONMENT=.venv-etf` und erhalte `.venv` sowie `.python-version`.
- [X] T002 Erstelle das Paket `src/etf_prices/mlp/__init__.py` und überprüfe in `.gitignore` die Isolation generierter Daten und Modelle unter `data/mlp/`, ohne fremde Ignore-Regeln zu entfernen.

## Phase 2: Foundational

- [X] T003 Definiere reproduzierbare Symbole, Datumsgrenzen, Seed und Modell-/Validierungseinstellungen in `src/etf_prices/mlp/config.py` gemäß `specs/003-mlp-lag-forecast/research.md` und [data-model.md](data-model.md) `Fold.Validierungsfenster`, `Modell und Prognose.Seed` und `Kurssnapshot.Start- und Enddatum`.

## Phase 3: User Story 1 – Prognosedaten und Lags (P1)

**Ziel**: Einen gesonderten gültigen Kurssnapshot und zeitlich korrekte Prognosebeobachtungen erzeugen.

**Unabhängiger Test**: Synthetische Kurse mit bekannten Handelstagen verwenden und Snapshotqualität, 30 Lags, Zukunftsziel, ausgeschlossene Zeilen und getrennte Zeitbereiche nachrechnen.

- [X] T004 [P] [US1] Erstelle `tests/test_mlp_snapshot.py` mit Fällen für fehlende, doppelte, ungültige und unvollständige Historie sowie dem unveränderten bestehenden Testsnapshot.
- [X] T005 [P] [US1] Erstelle `tests/test_mlp_data.py` mit handberechneten Lag- und Zielwerten, Handelskalendergrenzen, fehlenden Tagen und zulässiger Vorhistorie für Test-Lags.
- [X] T006 [US1] Implementiere separaten Abruf, Qualitätsprüfung, Herkunft und Vergleich zum bisherigen Testbestand in `src/etf_prices/mlp/snapshot.py`; erfülle [data-model.md](data-model.md) `Kurssnapshot.Snapshot-ID`, `Kurssnapshot.Abrufzeitpunkt UTC`, `Kurssnapshot.Quelle und Bibliotheksversion`, `Kurssnapshot.Preiskonvention`, `Kurssnapshot.Start- und Enddatum`, `Kurssnapshot.Symbole`, `Kurssnapshot.Qualitätsstatus`, `Kurssnapshot.Abweichungsvergleich` und die eindeutigen `(symbol, date)`-Kursregeln.
- [X] T007 [US1] Implementiere ausschließlich auf einem validierten Snapshot Lag-/Zielerzeugung und Ausschlussgründe in `src/etf_prices/mlp/dataset.py` entsprechend [data-model.md](data-model.md) `Prognosebeobachtung.origin_date`, `Prognosebeobachtung.target_date`, `Prognosebeobachtung.target` und `Prognosebeobachtung.lag_k` sowie der Eindeutigkeit von `(symbol, origin_date)`.
- [X] T008 [US1] Implementiere Test-/Entwicklungstrennung und drei expandierende, nach tatsächlichen Zieldaten bereinigte Folds in `src/etf_prices/mlp/folds.py` gemäß [data-model.md](data-model.md) `Fold.Validierungsfenster`, `Fold.Trainingsdaten`, `Fold.Fold-Grenzen`, `Fold.ausgefilterte Ursprünge` und `Fold.Beobachtungszahlen`; leere Folds ablehnen.
- [X] T009 [US1] Ergänze in `notebooks/etf_study.ipynb` ein verlinktes Inhaltsverzeichnis und nummerierte Steps für Datenherkunft, Snapshotprüfung, Lag-/Zielerzeugung und Foldgrenzen gemäß `specs/003-mlp-lag-forecast/contracts/notebook.md`.

**Checkpoint**: Datenaufbereitung und Foldgrenzen sind mit synthetischen Beispielen unabhängig prüfbar.

## Phase 4: User Story 2 – SFFS-Auswahl und Training (P1)

**Ziel**: Für jeden ETF vollständige SFFS-Auswahl und ein reproduzierbares MLP mit In-Sample-Metriken erzeugen.

**Unabhängiger Test**: Auf synthetischen Daten mit kleinem konfigurierbarem Modell jede Entfernung, das Purging, Fold-lokale Skalierung, Gleichstände und das finale Lag-Set prüfen; der produktive Lauf verwendet alle 30 Lags und alle drei Folds.

- [X] T010 [P] [US2] Erstelle `tests/test_mlp_folds.py` für expandierende Fenster, striktes `target_date < validation_origin`, das Purging an Jahresgrenzen und die Ablehnung zu kleiner Folds.
- [X] T011 [P] [US2] Erstelle `tests/test_mlp_selection.py` für vollständige Kandidatensuche, gepoolten Validierungs-MSE, deterministische Gleichstände, Fold-lokale Skalierung und sichtbare Fehler/Konvergenzwarnungen.
- [X] T012 [US2] Implementiere frische deterministische Scaler-/MLP-Pipelines und Fold-Auswertung in `src/etf_prices/mlp/model.py` gemäß [data-model.md](data-model.md) `Modell und Prognose.Konfiguration`, `Modell und Prognose.Seed`, `Fold.Trainingsdaten` und `Fold.Validierungsfenster`; die Parameter und Konvergenzwarnungen aus `specs/003-mlp-lag-forecast/research.md` dokumentieren.
- [X] T013 [US2] Implementiere vollständige Sequential Forward Floating Selection (SFFS) und Protokollierung in `src/etf_prices/mlp/selection.py` gemäß [data-model.md](data-model.md) mit Vorwärtsschritten, bedingten Ausschlüssen, Fold-MSE, gepooltem MSE und vollständigem Pfad; SFFS-Gleichstands- und Terminierungsregeln aus `specs/003-mlp-lag-forecast/research.md` anwenden.
- [X] T014 [US2] Implementiere finale Vor-2018-Modellanpassung, In-Sample-Prognosen und reproduzierbare Modellartefakte in `src/etf_prices/mlp/training.py` nach [data-model.md](data-model.md) `Modell und Prognose.ausgewählte Lags`, `Modell und Prognose.split`, `Modell und Prognose.origin_date`, `Modell und Prognose.target_date`, `Modell und Prognose.tatsächliches Ziel` und `Modell und Prognose.prognostiziertes Ziel`.
- [X] T015 [US2] Ergänze Auswahlhistorie, finale Lags, Konvergenzwarnungen und Trainingsergebnisse im entsprechenden Step von `notebooks/etf_study.ipynb`, gemäß `specs/003-mlp-lag-forecast/contracts/notebook.md`.

**Checkpoint**: Auswahl und Training sind ohne Testdatennutzung reproduzierbar prüfbar.

## Phase 5: User Story 3 – Out-of-Sample-Vergleich (P1)

**Ziel**: Fünf Modelle und Nullrendite-Baselines auf identischen, korrekt abgegrenzten Testzeilen auswerten.

**Unabhängiger Test**: Gespeicherte Testprognosen und Kennzahlen für bekannte künstliche Werte nachrechnen; kein Testwert darf ein Modell oder eine Auswahl beeinflussen.

- [X] T016 [P] [US3] Erstelle `tests/test_mlp_evaluation.py` für MAE, RMSE, R², nicht definierte R²-Werte, Null-Baseline, Testgrenzen und unveränderte Modellauswahl bei geänderten Testzielen.
- [X] T017 [US3] Implementiere Testprognosen und Baseline-/Modellmetriken auf identischen Zeilen in `src/etf_prices/mlp/evaluation.py`, gemäß [data-model.md](data-model.md) `Modell und Prognose.split`, `Modell und Prognose.origin_date`, `Modell und Prognose.target_date`, `Metriken und Notebook.MAE`, `Metriken und Notebook.RMSE`, `Metriken und Notebook.R²` sowie `Metriken und Notebook.Anzahl und Grenzen`.
- [X] T018 [US3] Ergänze Testprognosen, Null-Baseline, fünf-ETF-Vergleich und kurze Grenzen zu überlappenden Zielen und zuvor explorierten Testdaten in `notebooks/etf_study.ipynb`, entsprechend [data-model.md](data-model.md) `Metriken und Notebook.Baseline` und `Metriken und Notebook.überlappende Ziele`.

**Checkpoint**: Alle fünf ETFs und die Referenz sind für den Testzeitraum vergleichbar ausgewertet.

## Phase 6: Abschluss und Integration

- [X] T019 Ergänze `tests/test_mlp_notebook.py` für gespeichertes TOC, nummerierte Steps, Provenienz und sichere Veröffentlichung nur bei erfolgreicher Ausführung sowie synthetischen End-to-End-Lauf.
- [X] T020 Dokumentiere Datenabruf, erwarteten Rechenaufwand, sichere Ausführung, Modellartefakte und Daten-/Testgrenzen in `README.md` und `specs/003-mlp-lag-forecast/quickstart.md`.
- [X] T021 Führe für das integrierte `notebooks/etf_study.ipynb` den vollständigen SFFS-Lauf mit gültiger Historie und mindestens 6.975 Auswahl-Fits plus finalen Fits aus; speichere Resultate und Notebook nur nach Erfolg und dokumentiere Datenverfügbarkeit, Laufzeit und Konvergenzwarnungen.
- [X] T022 Führe zielgerichtete und bestehende Tests sowie anwendbare Coverage-Prüfungen gemäß `specs/003-mlp-lag-forecast/quickstart.md` aus; protokolliere tatsächliche Ergebnisse und nicht erfüllte Prüfungen.
- [ ] T023 Prüfe nach erfolgreicher Implementierung, unabhängiger Review und bestandenen Prüfungen den tatsächlichen Diff und erstelle für die Änderungen einen Pull Request mit aktiviertem Auto-Complete, sofern Repository und Hosting dies unterstützen; dokumentiere andernfalls das konkrete Hindernis in `specs/003-mlp-lag-forecast/quickstart.md`.

## Abhängigkeiten und Reihenfolge

- T001–T003 vor allen Stories. US1 liefert den Snapshot, Beobachtungen und Folds für US2 und US3.
- US2 benötigt T007–T008; T010 und T011 können parallel nach der Foundation entstehen. T012 vor T013; T013 vor T014–T015.
- US3 kann mit synthetischen Prognosen unabhängig getestet werden; die endgültige Integration T017–T018 benötigt trainierte US2-Modelle. Notebook-Änderungen T009, T015 und T018 sequenziell ausführen.
- T019–T022 folgen der Integration; T021 benötigt verfügbare vollständige Daten und kann erheblich Zeit beanspruchen. T023 folgt erfolgreicher Implementierung, unabhängiger Review und bestandenen Prüfungen.

## Parallelbeispiele

- US1: `tests/test_mlp_snapshot.py` (T004) und `tests/test_mlp_data.py` (T005) unabhängig erstellen.
- US2: `tests/test_mlp_folds.py` (T010) und `tests/test_mlp_selection.py` (T011) unabhängig erstellen.
- US3: `tests/test_mlp_evaluation.py` (T016) kann mit synthetischen Ergebnissen unabhängig von der finalen Modellausführung vorbereitet werden.

## Implementierungsstrategie

US1 als ersten überprüfbaren Daten-Inkrement erstellen, danach US2 und US3 integrieren. Das Gesamtziel ist erst nach vollständiger Fünf-ETF-Auswahl, In-/Out-of-Sample-Vergleich, gespeichertem Notebook, Tests und Review erfüllt. Ein reduzierter Testlauf ersetzt keine vollständige Ausführung. Das Repository hat noch keinen Commit; Branch-/PR-Möglichkeiten bei T023 prüfen und Grenzen ehrlich berichten.
