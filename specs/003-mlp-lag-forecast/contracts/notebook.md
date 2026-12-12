# Notebook-Vertrag

> **Historischer Notebook-Vertrag:** Dieser Vertrag beschreibt die ursprüngliche separate MLP-Notebookdatei. Das finale Notebook ist `notebooks/etf_study.ipynb`; aktuelle Ausführungsanweisungen stehen in [quickstart.md](../quickstart.md).

`notebooks/etf_study.ipynb` ist das ausgeführte, gespeicherte Ergebnis. Ein verlinktes TOC verweist auf nummerierte Steps: Daten/Provenienz; Lag- und Zielerzeugung; zeitliche Folds; SFFS-Auswahl; Training/In-Sample; Test/Baseline/Vergleich; Grenzen und Reproduzierbarkeit.

Eingabe: ein explizit validierter, konsistenter Snapshot der fünf ETFs über 2008–2022, separat vom bestehenden Testsnapshot. Training/Validierung vor 2018, Testursprung und -ziel 2018–2022. Keine Testdaten beeinflussen Skalierung, Auswahl oder Fit.

Ausgabe: für alle ETFs gespeicherte Auswahlhistorien, finale Lag-Sets, Modell- und Datenkonfiguration, Vorhersagen und reale Werte mit Ursprungs- und Zieldaten, In-/Out-of-Sample-MAE/RMSE/R², Nullrendite-Testbaseline, Laufzeiten und Konvergenzwarnungen. Unvollständige Läufe, nicht definierte Kennzahlen und Fehler deutlich kennzeichnen. Ergebnisse und Datenherkunft zusätzlich maschinenlesbar speichern; Herkunfts-ID im Notebook angeben.

Notebook mit frischem Kernel und separater temporärer Ausgabedatei ausführen und nur bei erfolgreichem vollständigem Lauf veröffentlichen. Fehlende Historie, ungültige Daten oder fehlgeschlagene Fits müssen den Lauf fehlschlagen lassen; alte gespeicherte Ausgaben dürfen nicht als neues erfolgreiches Ergebnis erscheinen. Eine protokollierte Konvergenzwarnung allein wird nicht verschwiegen und führt zu einem Hinweis auf mögliche Unzuverlässigkeit.
