# Research: MLP und SFFS-Lag-Auswahl

## Daten und konsistente Preise

**Entscheidung**: Einen gesonderten yfinance-Snapshot für 2008-01-01 bis 2022-12-30 inklusive für alle fünf ETFs abrufen, mit expliziter Adjustierung und XNYS-Sitzungen validieren. Die bestehenden Testdateien nicht überschreiben. Gleiche Quelle, Abrufdatum, Version, Einstellungen, Intervall und Qualitätsstatus speichern. Verfügbarkeit der vollständigen gemeinsamen Historie bei Ausführung prüfen; unvollständige Historie ist ein expliziter Fehler, keine stille Verkürzung.

**Begründung**: Der vorhandene Datenpfad ist fest auf 2018–2022 ausgelegt. Ein gemeinsamer Abruf verhindert, dass nachträglich revidierte Adjustierungen zweier Abrufe am Übergang eine künstliche Rendite erzeugen. Den neuen Testbereich mit dem vorhandenen Snapshot vergleichen und Abweichungen sowie Ursache/Ungewissheit dokumentieren; den neuen konsistenten Snapshot für beide Teile verwenden, ohne den alten Testbestand zu ändern.

**Alternativen**: Ungeprüftes Aneinanderhängen unabhängiger Snapshots kann Dividendenanpassungen vermischen. Die tatsächliche 2008er Verfügbarkeit ist noch nicht live bestätigt und muss bei der Implementierung überprüft werden.

## Zeitliche Validierung und Purging

**Entscheidung**: Drei expandierende Validierungsfenster mit Ursprungstagen in 2015, 2016 und 2017, deren Ziele vollständig vor 2018 enden. Für jedes Fenster sind nur Trainingsursprünge zulässig, deren `target_date` strikt vor dem ersten Validierungsursprung liegt. In jedem Fenster getrennte Preprocessing- und Modellanpassung. Für die endgültige Anpassung nur Ziele bis 2017-12-31 verwenden; Testursprung und -ziel müssen zwischen 2018-01-01 und 2022-12-30 liegen.

**Begründung**: Die Vorwärtsziele überlappen über 25 Handelstage; eine zufällige Aufteilung oder lediglich chronologische Ursprünge lassen Zielinformationen über Grenzen laufen. [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) unterstützt expandierende Folds und Abstand, aber tatsächliche Zieldaten sind die maßgebliche Prüfung. Die letzten 25 Sitzungen vor jeder Validierungsgrenze werden bei vollständigem Kalender effektiv ausgespart; fehlende Sitzungen dürfen nicht überbrückt werden.

**Alternativen**: Ein einzelnes Validierungsfenster wurde zugunsten der vom Nutzer gewählten expandierenden Fenster verworfen. Testdaten zur Auswahl zu verwenden verletzt die Spezifikation.

## MLP und Auswahl

**Entscheidung**: `sklearn.neural_network.MLPRegressor`, feste explizite Hyperparameter (eine verborgene Schicht mit 32 Neuronen, ReLU, Adam, `max_iter=500`, `early_stopping=False`, `random_state=42`), frische Pipeline mit `StandardScaler` pro Kandidat und Fold. Auf Warnungen prüfen und sie je Fit protokollieren; fehlgeschlagene Fits machen den Lauf unvollständig. Eine Konvergenzwarnung ist sichtbar zu melden, nicht als Ausnahme zu verschweigen. Den MSE auf der ursprünglichen Log-Rendite-Skala explizit berechnen.

**Begründung**: [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html) unterstützt feste Initialisierung und warnungsbasierte Konvergenzdiagnose. Kein zufälliges internes Validierungssplit verwenden; Skalierung ausschließlich im Fold fitten. Diese Konfiguration ist ein vorab festgelegter Ausgangspunkt, kein per Testdaten optimiertes Modell.

**Alternativen**: Pro Kandidat Testmetriken zur Wahl heranziehen oder Skalierung vor der Aufteilung fitten erzeugt Leakage. Eine umfassende Hyperparametersuche ist nicht angefordert.

## Sequential Forward Floating Selection und Kosten

**Entscheidung**: Je ETF die 30 Kandidaten-Lags 1–30 mit Sequential Forward Floating Selection (SFFS) durchsuchen. Aus der aktuell erreichten Menge jeweils die Hinzufügung mit dem niedrigsten über Validierungsbeobachtungen gepoolten MSE übernehmen. Danach mögliche bedingte Einzelfeature-Ausschlüsse prüfen und einen Ausschluss nur annehmen, wenn die resultierende Menge das bisherige beste Ergebnis ihrer Kardinalität um mehr als `1e-12` verbessert. Nach angenommenen Ausschlüssen wird der nächste Vorwärtsschritt von der tatsächlich erreichten Menge fortgesetzt. Jede eindeutige Teilmenge höchstens einmal evaluieren; Kandidaten, Fold-Metriken und vollständigen Pfad sichern. Bei Gleichständen innerhalb der Toleranz die lexikografisch kleinste sortierte Lag-Liste wählen. Finale Wahl unter den besten besuchten Mengen jeder Kardinalität: niedrigster gepoolter MSE, innerhalb der Toleranz weniger Lags und danach lexikografisch kleinste Liste.

**Begründung**: Gepoolter MSE gewichtet jede Validierungsbeobachtung gleich; explizite Schwellen und Tie-Breaker ermöglichen Wiederholung. Bei 30 Merkmalen benötigt die reine Vorwärtskette mindestens `30×31/2 = 465` eindeutige Mengen je ETF und drei Fold-Fits pro Menge (mindestens 6.975 Auswahl-Fits über fünf ETFs); bedingte Ausschlüsse erhöhen die pfadabhängige Zahl. Checkpoints nach jeweils 25 neuen Teilmengen sowie nach ETF-Fertigstellung erlauben überprüfbare Wiederaufnahme.

**Alternativen**: Eine reine Vorwärtsauswahl übersieht mögliche rückwirkende Bereinigungen ausgewählter Mengen; Rückwärtselimination startet nicht beim nun festgelegten Kandidatenumfang und Auswahlverfahren.

## Ergebnissicherung

**Entscheidung**: Ein ausgeführtes Notebook mit verlinktem Inhaltsverzeichnis, nummerierten Steps und gespeicherten Tabellen/Grafiken; Auswahlhistorie, Provenienz und Vorhersagen strukturiert getrennt sichern. Modelle nur lokal als vertrauenswürdige Artefakte laden; Dateiformat und Abhängigkeitsversionen dokumentieren. Veröffentlichung des Notebooks nach erfolgreichem Lauf sicher vornehmen.

**Alternativen**: Nur Metrik-Screenshots verhindern Wiederholung und Überprüfung; das Notebook allein als undurchsichtiger Rechenzustand reicht nicht.
