# Feature Specification: MLP-Return-Prognosen mit SFFS-Lag-Auswahl

**Feature Branch**: `003-mlp-lag-forecast`  
**Created**: 2026-12-10  
**Status**: Draft  
**Input**: Für jeden der fünf ETFs ein MLP zur Prognose der Rendite über 25 Handelstage erstellen, Lags 1–30 mittels Sequential Forward Floating Selection (SFFS) evaluieren und In-Sample- sowie Out-of-Sample-Ergebnisse vergleichen.

**Ausgabeformat**: Ein Notebook mit Inhaltsverzeichnis (TOC) und klar nummerierten „Steps“ für Datenaufbereitung, Merkmalsauswahl, Modelltraining und Auswertung.

## Clarifications

### Session 2026-12-10

- Q: Wie soll die SFFS-Auswahl der Lags zeitlich validiert werden? → A: Mehrere zeitlich geordnete Validierungsfenster mit wachsendem Trainingszeitraum.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Prognosedaten und Lags erstellen (Priority: P1)

Als Forschende möchte ich je ETF eine zeitlich korrekte Prognoseaufgabe mit 30 eigenen Rendite-Lags aufbauen, damit die Modelle nur zum Prognosezeitpunkt bekannte Informationen verwenden.

**Why this priority**: Korrekte Zielwerte und zeitliche Trennung sind Voraussetzung für belastbare Ergebnisse.

**Independent Test**: Für bekannte Kursfolgen Zielrenditen, Lag-Daten und Zeitgrenzen von Hand überprüfen.

1. **Given** gültige tägliche adjustierte Schlusskurse, **When** die Merkmale und Ziele erzeugt werden, **Then** enthält jede verwendbare Zeile eigene tägliche Log-Renditen mit Lags 1 bis 30 und als Ziel die kumulierte Log-Rendite über die folgenden 25 Handelstage.
2. **Given** die Grenze zwischen Trainings-/Validierungsdaten und Testzeitraum, **When** Daten aufgeteilt werden, **Then** gelangen keine Zielwerte oder angepassten Transformationen aus dem Testzeitraum in Training oder Merkmalsauswahl.

### User Story 2 - Fünf MLPs mit SFFS trainieren (Priority: P1)

Als Forschende möchte ich für jeden ETF geeignete Lags durch SFFS bestimmen und ein eigenes MLP trainieren, um die Prognosequalität innerhalb des Trainingszeitraums zu beurteilen.

**Why this priority**: Die ETF-spezifische Modellerstellung und Merkmalsauswahl sind der Kern der Aufgabe.

**Independent Test**: Für jeden ETF die Auswahlhistorie, ausgewählten Lags, zeitliche Validierung und In-Sample-Metriken überprüfen.

1. **Given** 30 Kandidaten-Lags eines ETFs, **When** SFFS ausgeführt wird, **Then** werden alle Vorwärts-Erweiterungen und angenommenen bedingten Ausschlüsse mit zeitlich geordneter Validierung protokolliert und die finale Lag-Menge anhand des vorab festgelegten Kriteriums gewählt.
2. **Given** eine ausgewählte Lag-Menge, **When** das endgültige MLP trainiert wird, **Then** werden Trainingszeitraum, Modellkonfiguration, Zufallszustand und In-Sample-Kennzahlen festgehalten.

### User Story 3 - Out-of-Sample-Leistung vergleichen (Priority: P1)

Als Forschende möchte ich die fünf festgelegten Modelle auf dem Testzeitraum vergleichen und ihre Ergebnisse einordnen.

**Why this priority**: Erst der zeitlich getrennte Test ermöglicht einen Vergleich der Prognosequalität außerhalb der Anpassungsdaten.

**Independent Test**: Vorhersagen und Kennzahlen je ETF auf dem Testzeitraum nachrechnen und den Vergleich einschließlich Referenzprognose prüfen.

1. **Given** abgeschlossene Modellauswahl und trainierte Modelle, **When** der Testzeitraum ausgewertet wird, **Then** werden für jeden ETF Vorhersagen, tatsächliche Zielrenditen, Metriken und eine identisch ausgewertete Referenzprognose berichtet.
2. **Given** Testresultate aller ETFs, **When** der Vergleich erstellt wird, **Then** enthält er eine kurze Interpretation und Einschränkungen einschließlich überlappender 25-Tage-Ziele und bereits durchgeführter Testdaten-Exploration.

### Edge Cases

- Fehlende, doppelte, ungültige oder nichtpositive Preise dürfen weder stillschweigend aufgefüllt noch zur Berechnung von Lags oder Zielen über Datenlücken hinweg verwendet werden.
- Für die ersten 30 Lags und die letzten 25 Handelstage ohne verfügbares Zukunftsziel entfallen nicht vollständig beobachtbare Zeilen; ausgeschlossene Zeilen werden gezählt.
- Ist vor 2018 nicht genügend valide Historie für Training, zeitliche Validierung und 25-Tage-Ziele vorhanden, muss die Verarbeitung mit einer verständlichen Fehlermeldung stoppen.
- Fehlgeschlagene oder nicht konvergierte Trainingsläufe müssen sichtbar dokumentiert werden; fehlende Metriken dürfen nicht als erfolgreiche Ergebnisse erscheinen.
- Gleichstände der Auswahl und nicht definierbare Kennzahlen werden nach einer dokumentierten, deterministischen Regel beziehungsweise als nicht verfügbar behandelt.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Für SPY, TLT, SHY, GLD und DBO MUST jeweils ein separates MLP ausschließlich mit vergangenen Informationen der eigenen ETF-Zeitreihe trainiert werden.
- **FR-002**: Die Kandidatenmerkmale MUST die täglichen Log-Renditen mit Lags 1 bis 30 Handelstage relativ zum Prognoseursprung umfassen; die Lag-Konvention MUST nachvollziehbar dokumentiert sein.
- **FR-003**: Das Ziel am Ursprung t MUST die kumulierte 25-Handelstage-Log-Rendite `ln(P[t+25]/P[t])` auf Basis adjustierter Schlusskurse sein. Eingaben und Ziele MUST zeitlich eindeutig zugeordnet sein.
- **FR-004**: Historische Daten vor 2018 MUST für Training und zeitliche Validierung verfügbar gemacht und auf Vollständigkeit sowie Herkunft geprüft werden; der Zeitraum 2018-01-01 bis 2022-12-30 bleibt der Testzeitraum.
- **FR-005**: SFFS MUST für jeden ETF Lags 1 bis 30 durchsuchen: aus der aktuell erreichten Menge vorwärts ein Merkmal ergänzen und danach bedingte Einzelfeature-Ausschlüsse prüfen. Ein Ausschluss darf nur angenommen werden, wenn er das bisher beste Ergebnis seiner Kardinalität um mehr als die dokumentierte Toleranz verbessert. Nach einem Ausschluss muss der nächste Vorwärtsschritt von der tatsächlich erreichten Menge fortsetzen. Alle eindeutigen Kandidaten, Schritte, Metriken und die finale Lag-Menge MUST protokolliert werden. Die Auswahl MUST anhand des mittleren quadratischen Fehlers über mehrere zeitlich aufeinanderfolgende Validierungsfenster mit wachsendem Trainingszeitraum erfolgen; jedes Trainingsfenster MUST vor seinem Validierungsfenster liegen. Eine dokumentierte deterministische Gleichstandsregel MUST verwendet werden.
- **FR-006**: Skalierung, Modellauswahl und alle weiteren angepassten Verarbeitungsschritte MUST ausschließlich auf den jeweiligen Trainingsanteilen erfolgen. Zeitliche Validierungsgrenzen MUST Zielüberlappung verhindern; der Testzeitraum MUST weder zur Merkmals- noch zur Hyperparameterauswahl dienen.
- **FR-007**: Ein Trainings- oder Validierungsziel MUST vor Beginn des Testzeitraums vollständig beobachtbar sein; Testprognosen MUST einen Ursprung und ein Ziel innerhalb des Testzeitraums haben. Vor 2018 liegende bekannte Historie darf als Eingabe für Test-Lags verwendet werden.
- **FR-008**: Für jedes endgültige Modell MUST der Bericht ausgewählte Lags, Auswahlverlauf, Konfiguration, Zufallszustand, Datenzeiträume und In-Sample-Prognosen sowie MAE, RMSE und R² enthalten; nicht definierbare Werte MUST erklärt werden.
- **FR-009**: Für jeden ETF MUST der Bericht Out-of-Sample-Prognosen, tatsächliche Werte und MAE, RMSE und R² sowie dieselben Testmetriken für eine Nullrendite-Referenz enthalten; Prognosedatum, Zieldatum und Beobachtungszahl MUST nachvollziehbar sein.
- **FR-010**: Die Ergebnisse MUST zwischen ETFs und gegenüber der Referenz knapp verglichen und interpretiert werden, einschließlich möglicher Abhängigkeit durch überlappende Ziele und des Umstands, dass der Testzeitraum bereits explorativ betrachtet wurde.
- **FR-011**: Wiederholte Läufe MUST Eingabedaten-Herkunft, Versionen, Zufallszustände, Daten- und Auswahlregeln sowie Modell- und Berichtsergebnisse so dokumentieren, dass die Analyse reproduzierbar ist; Fehler und unvollständige Läufe MUST erkennbar sein.

- **FR-012**: Die Analyse und Ergebnisse MUST in einem gespeicherten Notebook mit Inhaltsverzeichnis und klar nummerierten „Steps“ für Datenaufbereitung, Lag-Erzeugung, Merkmalsauswahl, Modelltraining sowie In-Sample- und Out-of-Sample-Auswertung präsentiert werden. Das Inhaltsverzeichnis MUST auf die entsprechenden Abschnitte verweisen.

### Key Entities

- **ETF-Zeitreihe**: Adjustierte Schlusskurse und tägliche Log-Renditen eines der fünf ETFs mit Datenherkunft.
- **Prognosebeobachtung**: Prognoseursprung, 25 ETF-eigene Kandidaten-Lags, Zieldatum und kumulierte 25-Tage-Log-Rendite.
- **Auswahllauf**: ETF-spezifischer SFFS-Verlauf, Validierungsregeln, Metriken und ausgewählte Lags.
- **Modellergebnis**: Trainiertes ETF-spezifisches MLP, Prognosen, Vergleichsreferenz und dokumentierte In-/Out-of-Sample-Kennzahlen.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Für alle fünf ETFs liegen ein trainiertes Modell und eine nachvollziehbare Auswahlhistorie vor, die jeweils alle 30 Kandidatenlags und den vollständigen SFFS-Pfad dokumentiert.
- **SC-002**: Für 100 % der verwendeten Prognosebeobachtungen liegen alle verwendeten Eingaben vor dem Prognoseursprung und das Ziel endet 25 Handelstage danach.
- **SC-003**: Kein Trainings- oder Validierungsziel endet im Testzeitraum; alle Testprognosen und ihre Ziele liegen innerhalb des Testzeitraums.
- **SC-004**: Für alle fünf ETFs sind In-Sample- und Out-of-Sample-MAE, RMSE und R² oder eine Begründung für nicht definierbare Werte sowie Testmetriken der Nullrendite-Referenz dokumentiert.
- **SC-005**: Ein reproduzierbarer Ergebnisbericht stellt ausgewählte Lags, Auswertungszeiträume, Beobachtungszahlen und Vergleich der fünf ETFs dar und kennzeichnet Testdaten-Exploration und Überlappungsrisiken.

- **SC-006**: Das gespeicherte Notebook enthält ein Inhaltsverzeichnis mit Verweisen auf alle nummerierten Steps und zeigt die zugehörigen Ergebnisse in den jeweiligen Abschnitten.

## Assumptions

- Ein Handelstag ist ein beobachteter Börsenhandelstag; Lag 1 ist die tägliche Log-Rendite am unmittelbar vor t liegenden Handelstag, Lag 25 die 25 Tage vor t liegende tägliche Log-Rendite.
- Vor 2018 wird genügend Historie derselben Datenquelle benötigt; der genaue Trainingsbeginn sowie Anzahl und Grenzen der Validierungsfenster werden in der Planung festgelegt. Die bestehende Datensammlung allein deckt diese Historie nicht ab.
- Kumulierte Log-Renditen sind die vorläufige Zielrepräsentation, konsistent mit der bisherigen Analyse; für Portfolioaggregation sind gegebenenfalls einfache Renditen gesondert herzuleiten.
- SFFS ergänzt jeweils die beste Lag-Erweiterung und akzeptiert bedingte Einzelfeature-Ausschlüsse nur bei einer Verbesserung gegenüber dem besten Ergebnis derselben Kardinalität; die endgültige Lag-Menge wird unter allen evaluierten Schritten einschließlich der vollen Menge anhand desselben Kriteriums gewählt.
- Der Testzeitraum wurde bereits exploriert und ist daher nicht mehr vollständig blind; seine Verwendung zur Auswahl oder nachträglichen Abstimmung würde die unabhängige Bewertung weiter beeinträchtigen.
