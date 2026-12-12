# Vertrag: Erweiterte ETF-Studie

## Eingaben und Voraussetzungen

- Fünf ETFs SPY, TLT, GLD, DBO, SHY; tägliche adjustierte Schlusskurse mit validiertem Kalender und vollständig dokumentierter Quelle.
- Zusätzlich angeforderte, zur Schlusskursbasis passende adjustierte OHLC-Daten; Verfügbarkeit und Ausschlussgründe je Merkmal/ETF ausweisen. Ein fehlgeschlagener OHLC-Abruf führt nicht zu erfundenen Daten.
- Existierende Studienkonfiguration: 25 Sitzungen Prognosehorizont, Entwicklung vor 2018, drei Folds 2015–2017, Test 2018–2022, feste Modellparameter und Seed.
- Yahoo-Daten ohne historischen Point-in-time-Nachweis sind für explorative Läufe zulässig; Berichte und Notebook müssen den fehlenden Nachweis sowie mögliche rückwirkende Anpassungen deutlich ausweisen. Nur tatsächlich geprüfte Nachweise dürfen als verifiziert dargestellt werden.
- Neue und bestehende Snapshots und Checkpoints werden anhand von Schema, Provenienz und vollständigem Fingerprint validiert; kein stilles Überschreiben des historischen Laufs.

## Ablauf und Abschluss

1. Snapshot validieren und Katalog mit Definitionen, Verfügbarkeit und Ausschlüssen erstellen.
2. Gemeinsame gültige Stichprobe je ETF einmal bestimmen, zeitliche Folds und Grenzen dokumentieren.
3. Erweiterte SFFS und Lag-only-SFFS mit identischen Zeilen und Folds, gleichem Modell und Seed durchführen. Vollständigkeit verlangt je Lauf das Erreichen der Menge aller verfügbaren Kandidaten. Auswahl aus dem besten erreichten Ergebnis je Kardinalität nach gepooltem MSE; bei Toleranzgleichstand weniger Merkmale, dann kanonische Reihenfolge.
4. Checkpoints atomar sichern; nur fingerprint-kompatible Daten fortsetzen. Fortschritt und Fehler ausweisen. Abbruch ergibt keinen vollständigen Bericht.
5. Finale Modelle auf Entwicklung trainieren und ausschließlich abschließend auf dem Testzeitraum bewerten. Gleiche Stichproben, Nullbaseline und ältere Laufbedingungen offenlegen.

## Ausgaben

- Versionierter strukturierter Laufbericht mit Symbol, Datenprovenienz/-revision, Kandidatenkatalog und Definitionen, ausgeschlossenen Kandidaten und Zeilen samt Gründen, gemeinsamen Stichprobengrößen, Fold-Metadaten, SFFS-Pfaden und geprüften Mengen, ausgewählten IDs, vollständigem Status, Seed und Modellkonfiguration, Validierungs- und Testmetriken, Nullbaseline und Vorhersagen.
- Notebook zeigt die Ergebnisse für beide Ansätze sowie den historischen Vergleich mit abweichenden Bedingungen; Einschränkungen durch bereits explorierten Testzeitraum, überlappende Ziele und retrospektive Adjustierungen werden benannt.
- Bestehende gecachte Lag-Ergebnisse bleiben lesbar, erhalten aber eine eindeutige alte Schema-Kennzeichnung. Neue Läufe/Checkpoints dürfen nicht mit ihnen verwechselt werden.

## Fehlerfälle

- Ungültige Schlusskurse, zu wenige gültige Zeilen/Folds, unzulässige IDs oder inkompatibler Checkpoint: ausdrücklicher Fehler; keine Veröffentlichung als vollständiger Lauf.
- OHLC nicht verfügbar oder ungültig: betroffene Merkmale mit konkretem Grund auslassen, restliche Berechnung sofern ausreichend möglich fortsetzen.
- Unterbrechung: letzter atomarer kompatibler Stand wiederaufnehmbar; alle nicht abgeschlossenen Ergebnisse klar markieren; bisheriges veröffentlichtes Notebook nicht ersetzen.
