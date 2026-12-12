# Feature Specification: Erweiterte ETF-Merkmale mit SFFS auswählen

**Feature Branch**: `004-sffs-additional-features`

**Created**: 2026-12-10

**Status**: Draft

**Input**: Für jedes Instrument zusätzlich die im Anhang beschriebenen Merkmale mit SFFS testen; die Merkmale werden aus der eigenen ETF-Zeitreihe abgeleitet, OHLC-Merkmale nur bei passenden OHLC-Daten.

## Clarifications

### Session 2026-12-10

- Q: Soll die SFFS-Auswahl trotz des deutlich größeren Merkmalsraums bis zur vollständigen Kandidatenmenge laufen? → A: Ja, vollständig bis zur Menge aller verfügbaren Merkmale, maximal parallel auf allen verfügbaren CPUs; Wiederaufnahme bei Unterbrechung.
- Q: Wie sind Yahoo-Daten ohne Nachweis historischer Verfügbarkeit zu behandeln? → A: Explorativ zulassen und die fehlende Nachweisbarkeit in den Ergebnissen deutlich kennzeichnen; die zuvor gewählte strenge Sperre ist aufgehoben.
- Q: Sollen fehlende OHLC-Kursdaten für die fünf ETFs zusätzlich beschafft werden? → A: Ja, passende adjustierte OHLC-Daten zusätzlich beschaffen; nicht verfügbare Merkmale mit Grund auslassen.
- Q: Soll für den Vergleich mit dem bisherigen Modell eine neue Auswahl nur mit Rendite-Lags auf derselben Stichprobe wie das erweiterte Modell durchgeführt werden? → A: Ja, eine erneute Lag-only-Auswahl auf derselben Stichprobe durchführen und den vorhandenen Lauf ergänzend zeigen.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Erweiterte Merkmale je ETF vergleichen (Priority: P1)

Als analysierende Person möchte ich für jeden ETF die bisherigen Rendite-Lags und zusätzliche Kursmerkmale gemeinsam mit SFFS untersuchen, um eine datenbasierte Merkmalsmenge für die Renditeprognose zu erhalten.

**Why this priority**: Dies ist der Kern der angeforderten Erweiterung und ermöglicht den Vergleich unterschiedlicher Merkmalsfamilien.

**Independent Test**: Für einen ETF mit ausreichender Kurshistorie eine Auswahl durchführen und anhand der Kandidatenliste und Auswahlhistorie prüfen, dass sämtliche anwendbaren Merkmale neben den bisherigen Lags berücksichtigt und bewertete Teilmengen dokumentiert wurden.

**Acceptance Scenarios**:

1. **Given** gültige Kurshistorien der fünf bisherigen ETFs, **When** die Merkmalsauswahl durchgeführt wird, **Then** erhält jeder ETF eine eigene SFFS-Auswahl aus seinen anwendbaren zusätzlichen Merkmalen und den bisherigen Lags 1–30.
2. **Given** eine bewertete Teilmenge mit mehreren Merkmalen erzielt den besten Validierungsfehler gemäß Auswahlregel, **When** die finale Auswahl erfolgt, **Then** wird diese Teilmenge gewählt; die Auswahl ist nicht auf ein Merkmal begrenzt.
3. **Given** für einen ETF keine vollständigen OHLC-Daten vorliegen, **When** Kandidaten erzeugt werden, **Then** werden OHLC-Merkmale für diesen ETF mit dokumentiertem Grund ausgelassen und die übrigen anwendbaren Merkmale weiter untersucht.

### User Story 2 - Ergebnisse und Grenzen nachvollziehen (Priority: P2)

Als analysierende Person möchte ich Auswahlergebnisse, Datenverfügbarkeit und Prognosegüte je ETF nachvollziehen, um den Nutzen der erweiterten Merkmale sachgerecht beurteilen zu können.

**Why this priority**: Ohne nachvollziehbare Ergebnisse ist ein Vergleich der Modelle und ihrer Grenzen nicht belastbar.

**Independent Test**: Einen abgeschlossenen Auswertungsbericht prüfen und für jeden ETF Kandidaten, ausgewählte Merkmale, Validierungsbewertung, Prognosegüte und ausgeschlossene Merkmale mit Gründen finden.

**Acceptance Scenarios**:

1. **Given** eine abgeschlossene Auswahl, **When** Ergebnisse angezeigt werden, **Then** sind pro ETF gewählte Merkmale, ihre Definitionen, der Auswahlpfad sowie Validierungs- und Testgüte erkennbar.
2. **Given** ein bestehender Lauf nur mit Rendite-Lags ist verfügbar, **When** Ergebnisse gegenübergestellt werden, **Then** werden die Ergebnisse des erweiterten Ansatzes und eines erneut auf derselben Stichprobe ausgewählten Lag-only-Modells sowie ergänzend der vorhandene Lauf mit den jeweiligen Daten- und Auswertungsbedingungen und der Nullrendite-Baseline ausgewiesen.

### User Story 3 - Zeitlich korrekte und wiederholbare Bewertung (Priority: P1)

Als analysierende Person möchte ich, dass ausschließlich zum Prognosezeitpunkt verfügbare Informationen zur Auswahl und Prognose verwendet werden, damit die gemessene Güte nicht durch zukünftige Daten verfälscht wird.

**Why this priority**: Datenleckage würde die Aussagekraft aller Ergebnisse gefährden.

**Independent Test**: Zeitlich geordnete Beispieldaten mit markierten zukünftigen Werten verwenden und prüfen, dass Merkmalswerte, Auswahl und Modellanpassung von diesen Werten unabhängig sind.

**Acceptance Scenarios**:

1. **Given** zwei Datensätze, die bis zum Prognosezeitpunkt identisch sind und sich danach unterscheiden, **When** die zu diesem Zeitpunkt verfügbaren Merkmale berechnet werden, **Then** stimmen diese überein.
2. **Given** die bestehende Trennung zwischen Entwicklung bis 2017 und Test 2018–2022, **When** Merkmale ausgewählt und Modelle angepasst werden, **Then** beeinflusst der Testzeitraum weder Auswahl noch Anpassung.

### Edge Cases

- Unzureichende Historie für lange Fenster oder Initialisierungen: Betroffene Werte sind fehlend; es wird keine Zukunftsinformation verwendet und die verbleibende Stichprobe wird ausgewiesen.
- Null oder negative Kurse, fehlende Beobachtungen, ungültige OHLC-Werte, Nullnenner und konstante Reihen: Nicht definierte Werte werden nicht als gültige Zahlen ausgegeben; Ausschlüsse und deren Gründe werden ausgewiesen.
- Fehlgeschlagene Beschaffung, fehlende, inkonsistent adjustierte oder teilweise OHLC-Daten: Betroffene OHLC-Kandidaten werden mit Grund ausgelassen; alle übrigen Kandidaten bleiben nutzbar.
- Keine ausreichenden gültigen Beobachtungen für eine faire Auswahl: Der betroffene ETF erhält eine explizite Fehlermeldung statt eines scheinbar vollständigen Ergebnisses.
- Gleichstände, identische Merkmale und numerisch ähnliche Scores: Es gelten dokumentierte deterministische Auswahl- und Gleichstandsregeln; auch größere Teilmengen bleiben zulässig.
- Unterbrochene oder ressourcenintensive Auswahl: Der Stand und unvollständige Ergebnisse sind klar erkennbar; eine Wiederaufnahme darf keine unvollständige Auswahl als abgeschlossen ausgeben.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Das System MUST die fünf bestehenden ETFs SPY, TLT, GLD, DBO und SHY getrennt untersuchen und für jeden ETF eine eigene Auswahl erstellen.
- **FR-002**: Das System MUST die bisherigen täglichen logarithmischen Rendite-Lags 1–30 und alle für den ETF anwendbaren zusätzlichen Merkmale gemeinsam als SFFS-Kandidaten bereitstellen. Die Auswahl MUST Mengen mit einer oder mehreren Eingaben zulassen.
- **FR-003**: Das System MUST aus positiven Kurswerten folgende universelle Merkmale erzeugen: logarithmischer Level; Log-Renditen für 1, 2, 3, 4, 5, 8, 10 und 20 Beobachtungen; geometrische Renditen für 4, 5, 8, 10, 16 und 20; mittlere Log-Rendite für 5, 10 und 20; Stichprobenstandardabweichung der Log-Renditen für 5, 8, 10, 20, 32, 40 und 96; Verhältnisse gleitender Mittel für 5/15, 5/20, 10/20 und 10/40; Wilder-RSI für 3, 5, 7 und 14; ROC für 1, 2, 3, 4, 5, 8, 10 und 20; Drawdown für 20, 32, 60 und 96; Level-Z-Score über 96 mit Stichprobenstandardabweichung; Z-Score der 8-Beobachtungs-Volatilität über 96; und ROC-Beschleunigung ROC₄ − ROC₈.
- **FR-004**: Geometrische Renditen MUST als Dezimalwerte ausgegeben werden, auch wenn ihre Bezeichnung `_pct` enthält; 0,05 entspricht 5 %.
- **FR-005**: Das System MUST zusätzlich EMA-Distanzen für 5, 9 und 21, den relativen EMA-5/21-Abstand, die relative EMA-9-Steigung über 3 Beobachtungen, das EMA-5/9-Kreuzungssignal (+1 aufwärts, −1 abwärts, sonst 0), relative MACD-Linie, relatives MACD-Histogramm und dessen Änderung über 3 Beobachtungen erzeugen. EMAs MUST mit einem einfachen gleitenden Mittel initialisiert werden; danach gilt α = 2/(n+1).
- **FR-006**: Das System MUST das Verhältnis RSI₅/RSI₁₅, die RSI₅-Steigung über 3 Beobachtungen, die RSI₅-Änderung über 1 Beobachtung sowie Autokorrelationen der Level-Differenzen mit Lag/Fenster 1/60, 5/60 und 20/120 erzeugen; negative Level-Differenzen-Autokorrelationen MUST auf null gesetzt werden. Pearson-Autokorrelationen der Log-Renditen für Lag/Fenster 1/96, 4/96 und 8/192 MUST negative Werte behalten.
- **FR-007**: Das System MUST für jeden ETF geeignete, zur bestehenden Adjustierung der Schlusskurse konsistente OHLC-Daten zusätzlich beschaffen und ihre Herkunft und Adjustierung dokumentieren. Bei passenden OHLC-Daten MUST das System pro ETF folgende Merkmale erzeugen: gleitende Mittel über 1 und 5 Beobachtungen von (High − Low)/Close, (Close − Open)/Open und Openₜ/Closeₜ₋₁ − 1; Stochastic %K für 5 und 14 und zugehöriges %D als 3er-Mittel; %K₅ − %D₅; %K₅-Steigung über 3 Beobachtungen; und Donchian-Ausbruchssignale für High über beziehungsweise Low unter dem jeweils vorherigen 20-Beobachtungs-Extrem.
- **FR-008**: Das System MUST die Definitionen, Fenster, Initialisierung und Einheiten der Merkmale nachvollziehbar dokumentieren. Unvollständig definierte Formeln, insbesondere die relative Histogrammänderung, MUST vor Implementierung anhand der im Anhang genannten Referenzdefinitionen festgelegt und dokumentiert werden.
- **FR-009**: Für jedes ETF MUST SFFS geeignete Kandidaten schrittweise hinzufügen und bedingte Ausschlüsse prüfen; die finale Auswahl MUST auf dem niedrigsten über zeitlich geordnete Validierungsbeobachtungen gepoolten MSE beruhen. Gleichstände MUST deterministisch gemäß bestehender Auswahlregel aufgelöst werden. Der Lauf MUST bis zur vollständigen Menge aller verfügbaren Kandidaten fortgesetzt werden; vorzeitige Ergebnisse MUST als unvollständig gekennzeichnet sein.
- **FR-010**: Kandidaten MUST auf vergleichbaren Beobachtungen und identischen zeitlichen Folds bewertet werden. Es MUST offengelegt werden, wie Fensteranlauf und fehlende Werte die gemeinsame Stichprobe verändern; unzureichende Daten MUST explizit gemeldet werden.
- **FR-011**: Merkmalsberechnungen MUST ausschließlich Beobachtungen bis zum jeweiligen Prognosezeitpunkt verwenden; bei retrospektiv adjustierten Yahoo-Daten ohne historischen Verfügbarkeitsnachweis MUST der Lauf als explorativ gekennzeichnet und diese Einschränkung im Ergebnis deutlich ausgewiesen werden; transformations- oder modellbezogene Anpassungen MUST innerhalb der jeweiligen Trainingsdaten erfolgen. Die bestehende Purge-Regel für den 25-Handelstage-Prognosehorizont und die Trennung von Entwicklung und Test MUST erhalten bleiben.
- **FR-012**: Das System MUST je ETF Kandidaten mit Definitionen, etwaige Ausschlüsse und Gründe, ausgewählte Merkmale, bewertete Teilmengen und Auswahlpfad, Fold- und Gesamt-Validierungsfehler, Testmetriken, Nullrendite-Baseline und Datenprovenienz ausweisen. Für jeden erfolgreich ausgewerteten ETF MUST eine neue Lag-only-SFFS-Auswahl auf derselben Stichprobe, denselben zeitlichen Folds und mit denselben Modell- und Bewertungsbedingungen durchgeführt und verglichen werden. Ein vorhandener Lag-only-Lauf MUST ergänzend mit Angabe abweichender Stichproben und Einstellungen dargestellt werden; Unterschiede dürfen nicht als reine Featurewirkung ausgegeben werden, wenn die Bedingungen abweichen.
- **FR-013**: Die Auswertung MUST reproduzierbare Einstellungen und Zufallszustände dokumentieren, alle verfügbaren CPU-Kerne maximal praktikabel gemäß Projektverfassung parallel nutzen und nach Unterbrechungen eine nachvollziehbare Wiederaufnahme ermöglichen. CPU-Affinität und Ressourcenlimits MUST eingehalten und Überbelegung durch verschachtelte Parallelität MUST vermieden werden.
- **FR-014**: Nicht verfügbare oder mathematisch undefinierte Merkmale MUST mit Gründen gekennzeichnet und dürfen nicht stillschweigend durch Zukunftswerte ersetzt werden.

### Key Entities *(include if feature involves data)*

- **ETF-Zeitreihe**: Instrument, Beobachtungszeitpunkte, Kurswerte und gegebenenfalls Open/High/Low/Close sowie Datenherkunft.
- **Merkmalskandidat**: ETF, Name, Familie, Parameter, Definition, Verfügbarkeit und gegebenenfalls Ausschlussgrund.
- **Auswahllauf**: ETF, gemeinsame Stichprobe, zeitliche Folds, Einstellungen, Kandidaten, bewertete Mengen, Auswahlpfad, Fortschritt und gewählte Merkmale.
- **Bewertung**: Validierungs- und Testmetriken, Baseline, Vergleichsbedingungen und Modellprovenienz.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Für alle fünf ETFs liegt entweder ein abgeschlossener Auswahllauf mit gewählter Merkmalsmenge oder ein ausdrücklich begründeter Datenfehler vor; kein ETF wird stillschweigend ausgelassen.
- **SC-002**: Für jeden erfolgreich ausgewerteten ETF sind 100 % der gemäß Datenverfügbarkeit anwendbaren Merkmalsfamilien und Fenster in der Kandidatenliste aufgeführt; jedes ausgelassene Merkmal hat einen Grund.
- **SC-003**: Bei einem kontrollierten Fall mit besserer mehrgliedriger Teilmenge kann das Ergebnis mehr als ein Merkmal enthalten; alle ausgewiesenen Entscheidungen sind anhand des Auswahlpfads nachvollziehbar.
- **SC-004**: Für 100 % der abgeschlossenen ETF-Auswertungen sind Validierungs- und Testgüte, Nullrendite-Baseline, Stichprobengrößen und Datenherkunft dokumentiert.
- **SC-005**: In zeitlichen Kontrollfällen ändern spätere Beobachtungen keine bereits verfügbaren Merkmalswerte; Testdaten beeinflussen keine Auswahlentscheidung.

## Assumptions

- Die zusätzlichen Merkmale werden aus der eigenen Kursreihe jedes ETF gebildet; die 25 Makrozeitreihen und deren im Anhang genannte Gesamtzahlen sind nicht Gegenstand dieser Erweiterung.
- Die Einschränkung des Anhangs auf sechs bestimmte Volatilitätsindizes wird entsprechend der Nutzerentscheidung durch die Verfügbarkeit passender OHLC-Daten des jeweiligen ETF ersetzt. €STR ist nicht Teil des ETF-Universums.
- Der bestehende Prognosehorizont, das Modell, die zeitlichen Entwicklungs- und Testzeiträume sowie die bestehende Gleichstandsregel bleiben unverändert, soweit die gemeinsame Merkmalsstichprobe dies zulässt.
- Eine gemeinsame gültige Stichprobe je ETF sorgt für vergleichbare Kandidatenbewertungen. Passende adjustierte OHLC-Daten werden zusätzlich beschafft; OHLC-Merkmale werden bei fehlender Eignung oder Verfügbarkeit der benötigten Daten transparent ausgelassen.
- SFFS ist eine heuristische Suche und garantiert nicht das globale Optimum über alle möglichen Teilmengen. Der umfangreichere Kandidatenraum kann erhebliche Laufzeit verursachen.
- Die im Anhang genannten Referenzdefinitionen sind: `https://github.com/SergejSchweizer/macro-loader/blob/main/application/momentum_features.py`, `https://github.com/SergejSchweizer/macro-loader/blob/main/application/return_features.py` und `https://github.com/SergejSchweizer/macro-loader/blob/main/application/trend_features.py`.
