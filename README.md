# Football Predictor (phone-friendly web app)

Python version of the Excel workbook: 38 leagues in 27 countries, recency-weighted team strengths,
Poisson score grid with Dixon-Coles adjustment, head-to-head, optional bookmaker odds, over / between / under
markets, and a backtest to check whether a change really improves accuracy.

## Files
- `app.py`        the web app (what you open on your phone)
- `model.py`      the prediction model (no web code, easy to reuse)
- `data.py`       downloads results from football-data.co.uk
- `storage.py`    saves and loads your tickets in a Google Sheet
- `secrets.toml.example`  what to paste into Streamlit's Secrets box (fill in your own values)
- `insights.py`   fixtures scan with trust ratings, team form, league table
- `analyst.py`    the AI analyst (Claude uses this app's model as tools, plus web search for team news)
- `tracker.py`    paper-bet tracker maths (logging, settling, profit, luck-vs-skill check)
- `requirements.txt`  packages the app needs
- `tests/`        checks that the numbers match the Excel workbook (`python -m pytest tests`)
- `extra_results.csv` (optional) results the site has not added yet: columns `date,league,home,away,hg,ag`

## Option A: free hosting, open it from your phone (recommended)
1. Create a free GitHub account and a new repository (public or private).
2. Upload these files to it: `app.py`, `model.py`, `data.py`, `requirements.txt` (the `tests` folder is optional).
3. Go to https://share.streamlit.io, sign in with GitHub, choose **New app**, pick your repository,
   set the main file to `app.py`, and click **Deploy**. The first build takes a few minutes.
4. Open the app's web address on your phone. Add it to your home screen so it opens like an app:
   iPhone (Safari): Share > Add to Home Screen. Android (Chrome): menu > Add to Home screen.

Notes: free apps may go to sleep when unused and wake up when you open them. By default anyone with the link can
open the app, so do not put passwords or API keys in the code. Odds you type in are not saved.

## Option B: run it on your computer
    pip install -r requirements.txt
    streamlit run app.py
Then, with your phone on the same Wi-Fi, open `http://YOUR-COMPUTER-IP:8501` in the phone browser.

## Using it
Choose the league, then the home and away teams and the date. Open **Goals & odds** to type your bookmaker's decimal
odds (both over and under for each line, and home/draw/away), which are blended with the model using the weights in
**Model settings**. Use **Backtest** to test a league before trusting it. Results are cached for 6 hours.

## Paper tickets
In the **Prediction** tab, open *Add a selection from this match to your slip*. In the **Tickets** tab:
1. **Slip**: the pool of selections you like. Build tickets from it with different rules (safest legs, biggest model-vs-market gap,
   highest odds, random control, singles), or save the slip as one ticket of your own.
2. **My tickets**: set each selection's Result (or settle automatically). A ticket wins only if every selection wins.
3. **Compare rules**: profit, hit rate and expected wins for each rule. 'Random (control)' tells you whether a rule beats chance.
4. **Patterns**: hit rate and return by number of selections, ticket odds, market type, league and selection odds.
Without storage, free hosting forgets everything when the app restarts: download the CSV after each visit. With Google Sheets storage (below), tickets save automatically.
Use pretend money only. Aim for 30+ tickets per rule before trusting any difference.

## Keep your tickets between visits (Google Sheets storage)
One-time setup, about 15 minutes. Menu names on Google's site may differ slightly from these.
1. Go to https://console.cloud.google.com and create a project (any name).
2. In **APIs & Services > Library**, search for **Google Sheets API** and click **Enable**.
3. In **IAM & Admin > Service Accounts**, click **Create service account** (any name, no roles needed).
4. Open that service account, go to **Keys > Add key > Create new key > JSON**. A key file downloads.
   Treat it like a password. Never upload it to GitHub.
5. Create a new blank Google Sheet. Click **Share**, add the service account's email (the `client_email` in the key file) as **Editor**.
6. Copy the sheet's ID: the long text in its web address between `/d/` and `/edit`.
7. In Streamlit Cloud, open your app > **Settings > Secrets** and paste the contents of `secrets.toml.example`,
   filled in with your own `sheet_id`, a password of your choice, and the values from the key file. Save.
8. Use **Manage app > Reboot app**. (The app remembers a failed start until it is rebooted.) In the **Tickets** tab you should see "Connected to Google Sheets". Tickets then save automatically
   (tabs named `tickets` and `slip`, plus a `_backup` copy of the previous version) and load when you open the app.

If the Tickets tab still says storage is not set up, it now lists the Secrets names it found and what is missing. The most common mistake is
writing `sheet_id` below the `[gcp_service_account]` line.

Set a password (`app_password`): your app's web address is public, and with storage connected a stranger could otherwise
change your tickets. If something is wrong (sheet not shared, wrong ID) the app shows the error and falls back to CSV downloads.

## More tabs
- **Fixtures scan**: models the upcoming matches (main European leagues, next few days) and ranks them by a trust rating
  (High, Medium, Low) with reasons: how clear the favourite is, how much recent data there is, and whether the model agrees with
  the market. You can add the picks to your slip. Fixture odds in football-data.co.uk are the market average or Bet365, not Betway,
  and are added on Friday and Tuesday afternoons, so edit them to Betway's before building tickets.
- **Form & table**: each team's last five results, home or away record, and the league table (current season, deductions not applied).
- **Backtest > Compare two sets of settings**: runs your settings (A) against a preset or custom set (B) on the same matches and says
  whether any difference is bigger than chance.
- **Analyst**: ask about a match or the day's fixtures. It calls the app's model for numbers and searches the web for injuries,
  lineups, transfers and manager news, names its sources and gives a trust rating. It is off until you add an API key (below).

## Switch on the AI analyst
1. Create an account at https://platform.claude.com (separate from a claude.ai subscription), add a small amount of credit, set a
   monthly spend limit, and create an API key.
2. In Streamlit Cloud: your app > Settings > Secrets, add `anthropic_api_key = "..."` (see `secrets.toml.example`).
   Optional: `analyst_question_limit = 15` (questions per session) and
   `anthropic_model = "claude-sonnet-5-6"`.
3. Set `app_password` too, so strangers cannot use your credit.
Costs: you pay for tokens, and web searches cost extra (the docs said $10 per 1,000 searches at the time of writing). The
analyst has a per-question search limit and a per-session question limit. Never paste the key into the code or GitHub.

## Good to know
- Estimates, not certainties. Injuries, suspensions and rest days are not included. Not betting advice.
- The Backtest checks the model only (not the odds blend). Past Betway odds are not available to it.
- Data comes from football-data.co.uk. Check the site's terms before any commercial use.
