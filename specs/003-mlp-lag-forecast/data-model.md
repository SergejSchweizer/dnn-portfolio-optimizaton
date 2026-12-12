# Datenmodell: MLP-Return-Prognosen

## Kurssnapshot

Felder: eindeutige Snapshot-ID, Abrufzeitpunkt UTC, Quelle und Bibliotheksversion, Preiskonvention, Start- und Enddatum, fünf Symbole, Qualitätsstatus und Abweichungsvergleich zum bisherigen Testsnapshot. Je `(symbol, date)` genau ein endlicher positiver adjustierter Schlusskurs für jede erwartete Handelssitzung. Unvollständige, ungültige oder duplizierte Daten verhindern einen erfolgreichen Lauf; Snapshots und bestehende Testdateien nicht vermischen oder überschreiben.

## Prognosebeobachtung

Für Handelssitzung t: `origin_date=t`, `target_date=t+25 Sitzungen`, `target=ln(P[t+25]/P[t])`, `lag_k=ln(P[t-k]/P[t-k-1])` für k=1..30. Alle Preise müssen aus unmittelbar benachbarten erwarteten Sitzungen und demselben Snapshot stammen. Je `(symbol, origin_date)` höchstens eine Beobachtung; nicht vollständig beobachtbare Zeilen mit Grund zählen.

## Fold

Drei Validierungsfenster für 2015, 2016 und 2017, nach Ursprungsdatum; Validierungsziele müssen vor 2018 enden. Trainingsdaten expandieren und besitzen ausschließlich `target_date < min(validation.origin_date)`. Fold-Grenzen, ausgefilterte Ursprünge und Beobachtungszahlen speichern. Jedes Fold skaliert und trainiert ausschließlich auf seinem Trainingsanteil. Leere/zu kleine Folds sind ein Fehler.

## Auswahllauf

Pro ETF SFFS über Lags 1..30. Für jeden Forward-Schritt Kandidaten, ausgewählte Hinzufügung, Fold-MSE und gepoolten MSE speichern. Nach jeder Hinzufügung mögliche bedingte Einzelfeature-Ausschlüsse, Akzeptanzregel, tatsächlich erreichte Menge und Tie-Breaker vollständig sichern. Jede eindeutige Teilmenge höchstens einmal evaluieren; mindestens 465 Teilmengen je ETF ergeben sich aus der Forward-Kette, Ausschlüsse erhöhen die pfadabhängige Zahl. Die finale Auswahl erfolgt unter den besten besuchten Mengen jeder Kardinalität anhand des gepoolten MSE, mit dokumentierter Toleranz und deterministischer Tie-Regel. Seed und alle Parameter festhalten; nicht erfolgreiche Fits dürfen nicht als vollständiger Auswahlverlauf erscheinen. Checkpoints enthalten Input-IDs/Hashes, Fold-Grenzen, Konfiguration und bereits abgeschlossene Kandidatenmetriken.

## Modell und Prognose

Je ETF endgültig auf allen zulässigen Vor-2018-Zielen angepasstes Modell, ausgewählte Lags, Konfiguration und Seed. Prognosen tragen `symbol`, `split` (train/test), `origin_date`, `target_date`, tatsächliches Ziel und prognostiziertes Ziel. Für Test gilt Ursprung und Ziel innerhalb des Testzeitraums; keine Ziel- oder Validierungsinformation des Tests gelangt in den Fit. Test-Baseline ist für alle Zeilen Null.

## Metriken und Notebook

MAE, RMSE und R² in Log-Rendite-Einheiten für Training und Test je ETF, Baseline auf denselben Testzeilen, Anzahl und Grenzen. R² bei zu wenigen oder konstanten Zielen als nicht verfügbar begründen; Konvergenzwarnungen und Datenprobleme berichten. Notebook enthält verlinktes Inhaltsverzeichnis, nummerierte Steps, gespeicherte Ergebnisse, Datenherkunft, Metrikvergleich und Hinweis auf überlappende Ziele und bereits explorierten Testzeitraum.
