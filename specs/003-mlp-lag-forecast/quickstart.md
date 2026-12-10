# Quickstart: MLP-Return-Prognosen

Python 3.14 und uv verwenden; `.venv` und `.python-version` bleiben erhalten. Alle Daten und Modelle dieser Aufgabe sind getrennt unter `data/mlp/` abgelegt.

1. Abhängigkeiten installieren: `UV_PROJECT_ENVIRONMENT=.venv-etf uv sync --python 3.14 --extra test --extra notebook`.
2. Separaten Snapshot abrufen und vollständig validieren: `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -c "from etf_prices.mlp.snapshot import fetch_snapshot; fetch_snapshot()"`. Der Abruf benötigt Netzwerkzugang. Er speichert eine unveränderliche, gehashte Version für 2008–2022 unter `data/mlp/snapshots/<snapshot-id>/` sowie einen Vergleich zum vorhandenen Test-Snapshot, ohne `data/test/` zu verändern. Unvollständige Historie stoppt den Lauf.
3. Zielgerichtete und bestehende Tests ausführen: `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest -q`.
4. Vollständiges Notebook sicher ausführen: `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 python -m etf_prices.notebook_runner --notebook notebooks/etf_mlp.ipynb --timeout 7200`. Die Ausführung umfasst alle 325 Merkmalsmengen je ETF, drei Validierungs-Folds und fünf finale Fits: 4.875 Auswahl-Fits plus fünf Endmodelle. Finale Lagwahl erfolgt ausschließlich unter Vollmenge und den 24 tatsächlich gewählten Folgemengen; branch candidates dienen nur zur schrittweisen Entscheidung. Es gibt keine reduzierte Kandidatensuche. Fortschritt wird je 25 Kandidaten gemeldet.
5. Das ausgeführte Notebook sowie `data/mlp/experiment_report.json`, das versionierte Ergebnisverzeichnis, die Snapshot-Kopie samt SHA-256, Vorhersagen, Auswahlverläufe und Joblib-Modelle prüfen. Erwartet werden fünf vollständige Auswahlhistorien, jeweils 325 Mengen, exakt 4.875 Auswahl-Fits, fünf finale Fits, In-Sample-Prognosen und Test-/Nullbaseline-Metriken. Fold-Zielgrenzen müssen vor der Testperiode liegen.

Der Notebook-Runner führt in einem frischen Kernel in eine temporäre Notebook-Datei aus, entfernt temporäre Dateien und ersetzt die gespeicherte Notebook-Datei erst bei erfolgreicher vollständiger Ausführung. Fehlgeschlagene Läufe lassen alte Notebook-Ausgaben unberührt; diese sind kein Ergebnis des fehlgeschlagenen Laufs. Ergebnisberichte kennzeichnen unvollständige Fits, Kennzahlen und Konvergenzwarnungen.

Verifizierter Produktivlauf am 10.12.2026: Der Yahoo-Finance-Snapshot enthielt 18.885 positive Kurse für 3.777 XNYS-Sitzungen und fünf ETFs; Qualitätsfehler: 0. Der vollständige Notebooklauf benötigte 1.396 Sekunden (23 min 16 s), führte genau 4.875 Auswahl-Fits und fünf finale Fits aus und hatte 0 Konvergenzwarnungen. Gewählte Lags: SPY `[7]`, TLT `[11]`, SHY `[25]`, GLD `[8]`, DBO `[11]`. Test-MAE war nur bei SPY niedriger als die Nullbaseline; Test-RMSE war bei keinem ETF niedriger. Die vollständigen Metriken und die 120 tatsächlich gewählten Eliminationsschritte sind im gespeicherten Notebook aufgeführt. Der Ergebniseintrag hält die SHA-256-geprüfte Snapshotkopie bereit.

Verifikation: `UV_PROJECT_ENVIRONMENT=.venv-etf uv run --python 3.14 pytest -q` — 49 Tests bestanden. Im Projekt ist keine Coverage-Konfiguration oder Coverage-Abhängigkeit eingerichtet.

Die Testperiode wurde zuvor exploriert und ist daher nicht vollständig blind. 25-Sitzungs-Ziele überlappen und ihre Fehler sind zeitlich abhängig. Diese Modelle sind Forschungsprognosen, keine Garantie künftiger Ergebnisse. Ein Pull Request wird in dieser Implementierungsaufgabe nicht erstellt; die Integration erfolgt durch den aufrufenden Orchestrator.

## Abschlussprüfung und Pull Request

Der vollständige Lauf wurde erfolgreich mit 4.875 Auswahl-Fits und fünf finalen Fits ausgeführt. Die unabhängige Prüfung bestätigte Fold-Grenzen, Auswahlpfade, Baseline-Kennzahlen und Snapshot-Hash. Die Testsuite bestand mit 49 Tests; die gemessene Statement-Coverage für `etf_prices.mlp` beträgt 85 % (520 Statements, 80 nicht abgedeckt).

T023 bleibt offen: Das lokale Repository enthält keinen Commit und `git ls-remote --heads origin` lieferte keinen Remote-Branch. Es existiert somit kein verfügbarer Basis-Branch für einen Pull Request; Auto-Complete konnte nicht eingerichtet werden. Die vorhandenen unversionierten Projektdateien wurden nicht eigenmächtig als initialer Basis-Commit festgelegt.
