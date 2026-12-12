# Research: Erweiterte ETF-Merkmale und SFFS

## R1: Merkmalsträger und Zeitpunkt

**Entscheidung**: Pro ETF eigene Merkmale auf Basis adjustierter Kurse berechnen; OHLC zusätzlich beschaffen. Beobachtungszeitpunkt ist nach Börsenschluss am Ursprungstag t; neue Kurs-/OHLC-Merkmale dürfen t verwenden. Die Feature-IDs `lag_1` bis `lag_30` bezeichnen rollierende, kompoundierte einfache Renditen aus 1 bis 30 aufeinanderfolgenden Tagesrenditen in Prozent, jeweils bis einschließlich Ursprungstag t: `prod(1 + R[t−j]/100) − 1` für j=0,…,n−1. `Ret_10` und `Ret_50` sind zusätzliche n-Tage-Kompoundierungen nach derselben rückwärts gerichteten Formel; `lag_25` beschreibt die 25 Sitzungen bis einschließlich t. Das Ziel ist die zukünftige 25-Tage-kompoundierte einfache Rendite in Dezimalform: `prod(1 + R[t+j]/100) − 1` für j=1,…,25; entsprechend `Ret25 = Ret_25.shift(-25)`.

**Begründung**: Der Nutzer hat ETF-eigene Merkmale und optionale OHLC-Daten festgelegt. `mlp/dataset.py` implementiert diese rollierenden Lags und das um 25 Handelssitzungen vorwärts verschobene Ziel; die Berechnungen dürfen keine Kurslücken überbrücken. Vor Börsenschluss wären t-Schlusskurse nicht verfügbar.

**Alternativen**: Alle neuen Merkmale um einen Tag verschieben würde die gewünschte Tages-Information unnötig ändern; Makrozeitreihen sind ausdrücklich außerhalb des Umfangs.

## R2: OHLC, Herkunft und Revisionen

**Entscheidung**: Bestehende yfinance-Datenquelle mit täglichen, für alle vier Felder konsistent adjustierten OHLC-Werten nutzen; neuen versionierten Snapshot und Provenienz einschließlich Abrufzeit, Quellversion, Adjustierungsregel und SHA-256 erstellen. Positive, endliche Werte, eindeutige Sitzungen und High/Low-Konsistenz prüfen; Close gegen den zugehörigen im selben Abruf erzeugten adjustierten Schlusskurs abgleichen. Eine im Vergleich zur bisherigen Momentaufnahme andere Revision muss erkennbar sein; Ziel und Merkmale stammen aus derselben konsistenten Momentaufnahme. Fehlende/inkonsistente OHLC nur für betroffene Kandidaten ausschließen und begründen. Gemeinsame Schlusskursdaten bleiben unabhängig nutzbar.

**Begründung**: Die bestehende Datenschnittstelle speichert nur adjusted_close. Roh-OHLC mit adjustiertem Close gemischt verzerrt Spannen und Overnight-Gaps. Nachträglich adjustierte Daten können frühere Level rückwirkend ändern; ein aktueller Snapshot belegt keine historische Point-in-time-Verfügbarkeit. Nutzer erlaubt Yahoo-Daten ohne zeitpunktbezogenen Verfügbarkeitsnachweis ausdrücklich für explorative Läufe. Fehlenden Nachweis und mögliche rückwirkende Anpassungen deutlich in allen Ergebnissen ausweisen; keine verifizierte Point-in-time-Verfügbarkeit behaupten.

**Alternativen**: Rohdaten ungeprüft mischen ist fachlich falsch; bisherige rein auf Close beruhende Snapshots allein enthalten keine OHLC-Daten.

## R3: Merkmalsdefinition und fehlende Werte

**Entscheidung**: Vollständigen, im Spec festgelegten Kandidatenkatalog mit stabilen Namen erstellen; Definitionen und Fenster in einer maschinenlesbaren Registry führen. Der Nutzeranhang ist maßgebend. Für dort nicht eindeutig spezifizierte Details als Referenz den geprüften Stand `e636c01ea43944064d70cfb2c6b2d3ea7210d83d` des [macro-loader](https://github.com/SergejSchweizer/macro-loader/tree/e636c01ea43944064d70cfb2c6b2d3ea7210d83d) heranziehen; Tests für eigene Implementierung aus Definitionen ableiten, keinen ungeprüft lizenzierten Quellcode kopieren. Über nachfolgende Regeln und ggf. katalogspezifische Definitionen werden Abweichungen ausdrücklich versioniert.

- RSI: Wilder, Initialisierung nach n gültigen Kursänderungen durch arithmetischen Mittelwert, dann `(n−1)*alt/n + neu/n`; nur Gewinne → 100, nur Verluste → 0, flache Serie undefiniert. Ungültiges Kurspaar setzt die Folge zurück.
- EMA: SMA-Start nach n gültigen Werten, rekursiv α=2/(n+1), nach fehlenden/ungültigen Eingaben erneut initialisieren; die MACD-Signalreihe darf negative und Nullwerte enthalten. EMA-Kreuzung: aktuell fast>slow und zuvor fast≤slow → +1; aktuell fast<slow und zuvor fast≥slow → −1; sonst 0; ohne Vorwerte fehlend.
- `macd_hist_relative` H=(EMA12−EMA26−EMA9(MACD))/x; `macd_hist_delta_3`=H[t]−H[t−3], ohne Division durch 3. Referenzen: [EMA-Tests](https://github.com/SergejSchweizer/macro-loader/blob/e636c01ea43944064d70cfb2c6b2d3ea7210d83d/tests/unit/test_ema_feature_reference.py), [MACD-Tests](https://github.com/SergejSchweizer/macro-loader/blob/e636c01ea43944064d70cfb2c6b2d3ea7210d83d/tests/unit/test_macd_feature_reference.py).
- Drawdown: aktueller Wert geteilt durch höchstes Level der letzten n Werte einschließlich t minus 1. Volatilität: Stichprobenstandardabweichung über n Log-Renditen; dafür n+1 gültige Kurswerte. Z-Scores: jeweils 96 gültige Werte, Stichprobenstandardabweichung; Varianz null → fehlend. Siehe [Fenster-/RSI-Tests](https://github.com/SergejSchweizer/macro-loader/blob/e636c01ea43944064d70cfb2c6b2d3ea7210d83d/tests/unit/test_xetra_extended_windows_qa.py) und [statistische Tests](https://github.com/SergejSchweizer/macro-loader/blob/e636c01ea43944064d70cfb2c6b2d3ea7210d83d/tests/unit/test_pr171_level_statistical_qa.py).
- Return-Autokorrelation: Pearson über 96/192 gültige Paare mit angegebenem Lag, einschließlich negativer Ergebnisse; fehlend bei konstanter Reihe. Level-Differenzen-Autokorrelation: Pearson-Korrelation zwischen Level-Differenzen und ihrer um den angegebenen Lag verzögerten Reihe über genau das angegebene Fenster gültiger Paare; negative Ergebnisse auf null begrenzen, konstante Reihen undefiniert. Der Referenzalgorithmus filtert fehlende Level vor der Differenzbildung ([SQL-Erzeugung](https://github.com/SergejSchweizer/macro-loader/blob/e636c01ea43944064d70cfb2c6b2d3ea7210d83d/ingestion/postgres_gold_repository.py#L835-L885)); dieses Projekt lehnt bei Kurslücken die betroffene Eingabe ab, statt eine Lücke still zu überbrücken.
- Division durch null, nichtpositive Log-Eingaben, unzureichende Historie und ungültige Daten ergeben fehlende Werte, keine Füllung mit zukünftigen Werten. Rolling-Berechnungen bleiben kausal; historische Werte vor einem Fold dürfen für dessen Warm-up verwendet werden, solange sie zum Ursprung t bekannt sind.
- Geometrische Rendite und ROC gleichen Fensters sind bei positiven lückenlosen Kursen identisch. Beide bleiben als verlangte Kandidaten im Katalog und Pfad; keine unbegründete Vorfilterung oder stillschweigende Zusammenlegung. Umgang mit exakten Gleichständen erfolgt deterministisch.

**Alternativen**: Externe Indikator-Bibliotheken können Initialisierung und NaN-Regeln ändern; künftige Werte zur Auffüllung führen zu Leakage.

## R4: Vergleichbare Stichproben und Leakage

**Entscheidung**: Pro ETF Kandidatenkatalog und Ausschlussregeln vor Modellbewertung festlegen; gemeinsame gültige Ursprungsdaten über alle anwendbaren Kandidaten bilden und Gründe/Zahlen pro Split ausweisen. Ausschlussregeln dürfen keine Testziele oder Testgüte ansehen. Erweiterte und Lag-only-SFFS erhalten dieselben Ursprungsdaten und Fold-Grenzen, Modellkonfiguration, Seed und Gewichtung. Der historische Lag-Lauf ist zusätzlich mit seinen gegebenenfalls anderen Bedingungen darzustellen. Fold-Training nur mit Zieltermin vor erstem Validierungsursprung; Testziele dürfen nie in Entwicklung ragen. `StandardScaler` pro Fit ausschließlich auf Trainingsdaten anpassen.

**Begründung**: Ein wechselnder Zeilenbestand pro Teilmenge verfälscht die MSE-Vergleiche. Längere Fenster reduzieren die verfügbare Historie; auf gemeinsamer Stichprobe wird der Lag-Vergleich interpretierbarer, ohne Kausalität oder statistische Signifikanz zu behaupten.

**Alternativen**: Je Kandidat abweichende Zeilen oder Auswahl anhand von Testergebnissen wären nicht vergleichbar bzw. erzeugten Leakage.

## R5: Auswahl, Kosten und Parallelisierung

**Entscheidung**: `select_lags` zu einer generischen SFFS über eindeutige, stabile Feature-IDs erweitern; einen abwärtskompatiblen Lag-Adapter und Berichtsfelder für frühere Aufrufer erhalten. Kandidaten in kanonischer Registry-Reihenfolge bewerten; Gleichstände innerhalb 1e-12 zuerst minimale Kardinalität, danach lexikografisch sortierte Feature-ID-Liste; Lag-only-Adapter bewahrt die bestehende numerische Lag-Ordnung. Forward/bedingte Ausschlüsse und finale Wahl nach dem besten besuchten Ergebnis je Kardinalität fortführen, bis die volle Menge erreicht ist. Keine angenommene globale Optimalität.

Parallele unabhängige Kandidat/Fold-Fits per Prozesspool auf maximal praktikabler verfügbarer CPU-Anzahl unter Beachtung von Affinität, CPU-Quoten und Speicherlimits; innere BLAS-/OpenMP-Threads auf eins setzen und deterministische Ergebnisaggregation. Als unvollständig markierte Zwischenstände und atomare Checkpoints mit jeder bewerteten Teilmenge in begrenzten Abständen; Wiederaufnahme nur bei passendem Fingerprint über Inputs, Merkmalsdefinitionen, IDs, Split/Folds, Modell-/Seed-/SFFS-Konfiguration, Code-/Formatversion und Abhängigkeiten. Alte Lag-Checkpoints nie als neue Feature-Läufe interpretieren; validierte alte Berichte bleiben lesbar.

**Begründung**: Bisherige Auswahl und `study.py` erwarten Lag-Integer; generische IDs sind zwingend. Für 111 Kandidaten fallen mindestens 6.216 Teilmengen × drei Fold-Fits pro ETF an; Ausschlüsse und Wiederbesuche erhöhen den Aufwand. Keine verbindliche Laufzeit ohne Messung.

**Alternativen**: Nur ein Vorwärtslauf oder vorzeitiges Stoppen verstößt gegen die Festlegung; Parallelität auf mehreren verschachtelten Ebenen führt zu Überbelegung. Subset-Sampling wäre eine andere Suche.

## R6: Bewertung und Veröffentlichung

**Entscheidung**: Notebook und strukturierte Ergebnisse zeigen je ETF beide neuen vollständigen Auswahlläufe, Katalog/ausgeschlossene Kandidaten, Auswahlpfade, Folds, Scores, Testmetriken, Nullbaseline, historischen Lauf und Provenienz. Unvollständige Läufe nicht als fertige Ergebnisse oder gespeichertes Notebook veröffentlichen. Der existierende Notebook-Runner behält seinen transaktionalen Veröffentlichungsmechanismus.

**Begründung**: Forschungsergebnisse müssen nachvollziehbar sein; der Testzeitraum wurde bereits exploriert und ist nicht vollständig blind. Überlappende 25-Tage-Ziele implizieren abhängige Fehler.

**Alternativen**: Nur ausgewählte Namen oder MSE zeigen verdeckt Ausschlüsse, Vergleichsbedingungen und Limitationen.
