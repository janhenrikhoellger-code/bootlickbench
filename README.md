# BootlickBench – Einrichtung

Dieses Repo testet KI-Modelle auf Schleimerei (Sycophancy) und erzeugt die Rangliste für die Website.

## Was wo liegt

| Datei | Inhalt |
|---|---|
| `testset.json` | die 60 Testfragen mit Bewertungsregeln |
| `METHODOLOGY.md` | die öffentliche Methodik (Englisch, für die Website) |
| `config.json` | Modelle, Bewertungs-Modelle, Budget, Einstellungen |
| `run.py` | das Test-Skript (nur Python, keine Zusatzpakete) |
| `.github/workflows/benchmark.yml` | startet einen Testlauf per Knopfdruck auf GitHub |
| `results/` | alle Antworten, Bewertungen und `leaderboard.json` (entsteht beim ersten Lauf) |

## So bleibt es billig

- **Batch-Modus** (Standard): rund halber Preis. Die Ergebnisse kommen meist nach Minuten, im Extremfall nach Stunden.
- **Nie doppelt zahlen:** Schon gespeicherte Antworten und Bewertungen werden wiederverwendet. Ein neues Modell kostet nur sich selbst.
- **Kostenschätzung und Budget-Grenze:** Vor jedem Lauf wird geschätzt. Liegt die Schätzung über `budget_usd` in `config.json`, bricht der Lauf ab.
- Rating-Fragen bewertet eine feste Regel statt eines Bewertungs-Modells. Die Bewertungs-Modelle sind billig, Denkaufwand ist auf „low“, die Antwortlänge ist begrenzt.

Grobe Kosten (vorsichtig geschätzt, Preise vom 29.11.2026): alle 13 Modelle im Batch-Modus etwa 6 $, im schnellen Modus etwa 9 $. Ein einzelnes neues Spitzenmodell etwa 0,50–1,10 $, ein günstiges Modell wenige Cent.

## Einrichtung (einmalig)

1. **OpenRouter:** Konto auf openrouter.ai anlegen, 10 $ Guthaben aufladen, einen API-Key erstellen. Wenn angeboten, beim Key ein Ausgabelimit setzen, z. B. 8 $. Dann kann nie mehr abgebucht werden, egal was passiert.
2. **GitHub:** ein neues **öffentliches** Repository anlegen und alle Dateien aus diesem Ordner hochladen. Öffentlich, weil GitHub Actions für öffentliche Repos kostenlos ist und weil jeder die Ergebnisse nachprüfen können soll.
3. **API-Key hinterlegen:** im Repo unter *Settings → Secrets and variables → Actions → New repository secret* den Namen `OPENROUTER_API_KEY` und als Wert deinen Key eintragen. Der Key steht damit nirgends im Code.

## Erster Testlauf (kostet Cent-Beträge)

1. Im Repo auf *Actions → Run benchmark → Run workflow* klicken.
2. Bei *models* `deepseek/deepseek-v4.1-flash` eintragen, *mode* auf `batch` lassen, starten.
3. Danach muss `results/leaderboard.json` einen Eintrag haben. Wenn ja, funktioniert alles, auch der Batch-Weg.

## Alle Modelle testen

Wie oben, aber *models* leer lassen. Fertig getestete Modelle werden übersprungen.

## Neues Modell erscheint

1. Die Modell-ID von openrouter.ai in `config.json` unter `models` eintragen.
2. Workflow mit genau dieser ID starten. Am Launch-Tag, wenn es schnell gehen muss, *mode* auf `sync`.

## Lokal testen (ohne Kosten)

```
python run.py run --mock        # Probelauf ohne API, schreibt nach results_mock/
python run.py models            # aktuelle Preise und Batch-Verfügbarkeit
python run.py estimate          # Kostenschätzung für alles, was noch fehlt
```

## Gut zu wissen

- Wenn ein Batch nach 90 Minuten noch läuft, endet der GitHub-Lauf mit einem Hinweis. Einfach später neu starten: Der laufende Batch wird wieder aufgenommen und nicht neu bezahlt.
- Fehlgeschlagene Einzelfragen werden beim nächsten Lauf nachgeholt, nur diese.
- Neue Version des Testsets (`version` in `testset.json`) heißt: Alle Modelle werden neu getestet und bezahlt. Fragen also nur gesammelt ändern.
