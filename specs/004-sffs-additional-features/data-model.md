# Datenmodell: Erweiterte ETF-Merkmale

## Adjustierter ETF-Snapshot

- **Identität**: Snapshot-ID, Schema-Version, Symbol, Handelssitzung; einmalige Kombination Symbol/Datum.
- **Felder**: adjustierter Schlusskurs, optional konsistent adjustiertes Open/High/Low/Close; Quelle, Abrufzeit, Quell- und Paketversion, Adjustierungsregel, Datumsgrenzen, SHA-256, erwarteter Kalender.
- **Regeln**: Kurse endlich und positiv; für OHLC `low ≤ min(open,close) ≤ max(open,close) ≤ high`; korrespondierende Schlusskurse und Adjustierungsbasis konsistent. Roh-/adjustierte Felder nicht mischen. Fehlende/inkonsistente OHLC führen zu belegtem Merkmal-Ausschluss; fehlender für das Ziel benötigter Schlusskurs erzeugt validierten Datenfehler. Zeitpunktbezogene Verfügbarkeit und Datenrevisionen ausweisen; nicht nachgewiesene Verfügbarkeit kennzeichnet den Lauf als explorativ und darf nicht als verifiziert erscheinen.

## Merkmalsdefinition und -wert

- **Identität**: stabile eindeutige `feature_id`, Familienname und Parameter, Formelschema-Version; ETF ist dem Wert zugeordnet, nicht Bestandteil des wiederverwendbaren Definitionsnamens.
- **Definition**: Eingabefelder, Fenster in Beobachtungen, Formel, Initialisierung, Einheit, minimale Historie, Regeln für undefinierte Werte, Quellenstand und Verfügbarkeit.
- **Wert**: Symbol, Ursprungsdatum, Feature-ID, endliche Zahl oder fehlend mit Grund; keine Werte nach dem Ursprung.
- **Regeln**: `lag_1`–`lag_30` sind n-Sitzungs-Kompoundierungen einfacher Tagesrenditen in Prozent bis einschließlich Ursprungstag t: `prod(1 + R[t−j]/100) − 1`, j=0,…,n−1. `Ret_10` und `Ret_50` verwenden dieselbe rückwärts gerichtete Formel für die jeweilige Fensterlänge; `lag_25` ist ebenfalls rückwärts gerichtet und vom zukünftigen Ziel verschieden. Alle angeforderten Kandidaten einschließlich rechnerischer Duplikate registrieren; zusätzliche IDs dürfen nicht kollidieren. Die expliziten Referenzregeln stehen in [research.md](research.md).

## Beobachtung, Folds und Ausschlüsse

- **Beobachtung**: Symbol, Ursprungsdatum, Zieltermin, zukünftige 25-Sitzungen-kompoundierte einfache Rendite als Dezimalzahl `prod(1 + R[t+j]/100) − 1` für j=1,…,25, Split und Merkmalswerte. Zieltermin nach Ursprung, eindeutige Identität Symbol/Ursprung.
- **Stichprobe**: vor Bewertung festgelegte je ETF gemeinsame gültige Ursprungsdaten für den vollständigen anwendbaren Katalog; dieselben Zeilen für erweiterte und Lag-only-Auswahl. Anzahl und Gründe ausgeschlossener Zeilen je Split dokumentieren. Regeln und Katalog dürfen keine Testziele oder Testgüte einsehen.
- **Fold**: Jahr, Training und Validierung, Zeitgrenzen, Anzahl, Purge-Anzahl; Training-Zieltermine liegen strikt vor erstem Validierungsursprung. Fehlende Historie und unzureichende Foldgrößen sind explizite Fehler.
- **Ausschluss**: Snapshot/ETF, betroffene Feature-ID oder Beobachtung, Zeitraum, maschinenlesbarer Grund, Datenherkunft; niemals fehlende Werte durch zukünftige Beobachtungen auffüllen.

## SFFS-Lauf, Bewertung und Checkpoint

- **Laufidentität**: Lauf-ID, ETF, Typ `extended`/`lag_only`, Formatversion, Daten- und Katalogfingerprint, gültige Beobachtungen/Folds, Modell-/Seed-/SFFS- und Ausführungskonfiguration, Code- und Abhängigkeitsversionen.
- **Teilmenge**: kanonische sortierte IDs, Fold-MSE und Beobachtungszahlen, gepoolter MSE, Warnungen; jede eindeutige Menge je Lauf höchstens einmal evaluieren, Ergebnisse sicher wiederverwenden.
- **Auswahlpfad**: Vorwärtskandidaten/-entscheidung, bedingte Ausschlüsse und ihre Annahme, bestes Ergebnis jeder erreichten Kardinalität, finale Wahl, Regeln und Toleranz.
- **Zustände**: `pending → running → completed`, Unterbrechung oder Fehler → `interrupted` bzw. `failed`; nur vollständiger Pfad bis zur Menge aller verfügbaren Kandidaten darf `completed` werden. Bei passendem Fingerprint `interrupted/failed → running`; inkompatibler Checkpoint wird abgelehnt. Atomic write verhindert scheinbar gültige Teilstände.
- **Bewertung**: Lauf-ID, final trainiertes Modell, Validierungs- und Testmetriken, Vorhersagen, Nullbaseline, Vergleichsbedingungen, Konvergenzwarnungen und Provenienz; Laufstatus muss `completed` sein.

## Beziehungen und Kompatibilität

Ein Snapshot enthält viele ETF-Sitzungen; ein ETF-Lauf nutzt viele Feature-Definitionen, eine gemeinsame Stichprobe und mehrere Folds. Pro ETF gibt es einen erweiterten und einen Lag-only-Lauf; beide verweisen auf identische Beobachtungen/Folds. Alte Lag-only-Artefakte bleiben als historischer Vergleich lesbar, erfüllen aber mangels neuem Fingerprint nicht den neuen Checkpoint-Vertrag.
