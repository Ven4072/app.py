# Football Predictor (phone-friendly web app)

Python version of the Excel workbook: 38 leagues in 27 countries, recency-weighted team strengths,
Poisson score grid with Dixon-Coles adjustment, head-to-head, optional bookmaker odds, over / between / under
markets, and a backtest to check whether a change really improves accuracy.

## Files
- `app.py`        the web app (what you open on your phone)
- `model.py`      the prediction model (no web code, easy to reuse)
- `data.py`       downloads results from football-data.co.uk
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

## Paper bets
In the **Prediction** tab, open *Log a PAPER bet*, choose a market, type the odds and a pretend stake. In the **Paper bets** tab
you can edit results, settle finished matches automatically, and see profit, return on stakes and whether the model
beats the bookmaker. Free hosting forgets everything when the app restarts, so download the CSV after each visit and
upload it next time. After about 100 settled bets you can start to tell skill from luck. Use pretend money only.

## Good to know
- Estimates, not certainties. Injuries, suspensions and rest days are not included. Not betting advice.
- The Backtest checks the model only (not the odds blend). Past Betway odds are not available to it.
- Data comes from football-data.co.uk. Check the site's terms before any commercial use.
