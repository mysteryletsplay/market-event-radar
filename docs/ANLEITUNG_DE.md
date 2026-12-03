# Kurzanleitung (Deutsch)

> **Keine Anlageberatung.** Das Tool dient nur der persönlichen Information. Es handelt
> nicht selbst und hat keine Verbindung zu einem Broker. Szenarien, Wahrscheinlichkeiten,
> Wellenzählungen und Zonen sind Schätzungen und können falsch sein.

## 1. Installieren

```bash
git clone https://github.com/mysteryletsplay/market-event-radar.git
cd market-event-radar
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env
```

## 2. Zugangsdaten in `.env` eintragen

| Variable | Wofür | Woher |
|---|---|---|
| `ANTHROPIC_API_KEY` | KI-Szenarien (optional) | Claude Console → API Keys |
| `TELEGRAM_BOT_TOKEN` | Telegram-Bot (optional) | In Telegram bei @BotFather mit `/newbot` einen Bot anlegen |
| `TELEGRAM_CHAT_ID` | Telegram-Bot (optional) | Dem Bot eine Nachricht schreiben, dann `https://api.telegram.org/bot<TOKEN>/getUpdates` öffnen und `message.chat.id` ablesen |

Die Datei `.env` wird nie ins Repository übernommen. Ohne Schlüssel laufen Kurse, Kalender,
Zonen, Backtest und Dashboard trotzdem.

## 3. Erster Lauf

```bash
radar status         # zeigt, welche Schlüssel gesetzt sind (nie deren Werte)
radar update         # Kurse und Termine laden, Zonen berechnen, KI-Szenarien erzeugen
radar dashboard      # schreibt site/index.html – im Browser öffnen
radar notify-test    # Testnachricht an Telegram
```

## 4. Dauerbetrieb

```bash
radar serve
```

oder mit Docker:

```bash
docker compose up -d --build
```

Der Dienst aktualisiert alle 30 Minuten die Daten und das Dashboard und verschickt:

- **Erinnerung** 60 Minuten vor einem wichtigen Termin (Erwartung, Szenarien, VIX)
- **Nachbericht** 90 Minuten danach (Ist-Wert, Kurs vorher → nachher, Einordnung)
- **Morgen-Brief** täglich um 07:30 Uhr (Termine, VIX, Instrumente nahe an einer Zone)
- **Zonen-Alarm**: Zone erreicht, Zone bestätigt (Tagesschluss wieder darüber),
  Invalidierung gebrochen – höchstens einmal pro Zone und Tag

Befehle im Chat: `/heute`, `/woche`, `/vix`, `/status`, `/zonen`, `/zonen BTC`.

## 5. Das Dashboard lesen

- **Nächste Termine**: Erwartung und Vorwert; die Spalte „Quelle“ zeigt, woher der Termin
  stammt. Einträge mit „UNVERIFIED“ bitte selbst prüfen.
- **Szenarien**: Jede Wahrscheinlichkeit trägt das Etikett **Markt** (aus Markt-Pricing per
  Websuche) oder **Schätzung** (Einschätzung des Modells).
- **Marktlage**: VIX geteilt durch 16 ergibt die erwartete Tagesbewegung des S&P 500 in
  Prozent (Faustregel). Darunter steht, wie stark die Instrumente an früheren Termintagen
  geschwankt haben.
- **Zonen**: Der **Score** zählt, wie viele unabhängige Niveaus zusammenfallen (Fibonacci,
  frühere Hochs und Tiefs, runde Marken). Er ist keine Trefferwahrscheinlichkeit.
- **Krypto-Zonen**: Kaufzonen unter dem Kurs, Zielzonen darüber.
  **Invalidierung** = Tagesschluss darunter, dann ist das Szenario falsch.
  **Bestätigung** = Tagesschluss darüber, dann ist eine Wende wahrscheinlicher.
- **Elliott-Lesart**: Immer auch die Alternativzählung und das Invalidierungslevel ansehen.

## 6. Anpassen

- **Eigene Termine**: `events.yaml` (Uhrzeiten in deutscher Zeit). Eigene Einträge haben
  Vorrang vor dem Forex-Factory-Kalender.
- **Instrumente, Schwellen, Uhrzeiten, Kostenlimit**: `config.yaml`; alle Schlüssel sind in
  der README unter „Configuration reference“ erklärt.
- **Eigene Zonen**: `manual_zones` in `config.yaml`.
- **Bestände**: `positions` in `config.yaml` (Stückzahl); dann zeigt das Dashboard den Wert
  der Position an jeder Zone.
- **KI abschalten**: `ai.enabled: false`. Das Tageslimit steht in `ai.daily_cost_limit_usd`.

## 7. Wenn etwas nicht läuft

| Problem | Prüfen |
|---|---|
| Keine Telegram-Nachricht | `radar notify-test`; Token und Chat-ID in `.env`; dem Bot einmal schreiben |
| Keine Szenarien | `radar status` (Schlüssel gesetzt?), `/status` im Chat (Kostenlimit erreicht?) |
| Kurse fehlen | `radar update` zeigt pro Symbol den Fehler; Yahoo ist eine inoffizielle Quelle |
| Läuft der Dienst? | `radar health` (Rückgabewert 0 = in Ordnung) |
