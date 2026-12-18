import pandas as pd
import pipeline, data_loader, predict, odds, os

WATCH = ['Man City', 'Chelsea', 'Aston Villa', 'Arsenal', 'Hull']

def watch(df, label):
    d = df[df['season'] == df['season'].max()] if 'season' in df.columns else df
    counts = d[d['team'].isin(WATCH)].groupby('team')['name'].nunique().to_dict()
    print(f"[{label}] {counts}")

# Stage A: scraped data
full_df, team_df, _ = pipeline.build_training_data()
watch(full_df, "A: full_df (scraped)")

# Stage B: compare scrape against the official player list
bootstrap = data_loader.fetch_fpl_bootstrap()
cur = data_loader.get_current_player_teams(bootstrap)
scraped = set(full_df.loc[full_df['season'] == pipeline.CURRENT_SEASON, 'name'])
missing = cur[~cur['name'].isin(scraped)]
print("\nPlayers in bootstrap with NO scraped rows, by team:")
print(missing['team'].value_counts().head(25).to_dict())

# Stage C: fixtures merge
fixtures_raw = data_loader.fetch_fpl_fixtures()
fx, next_gw = predict.build_next_gw_fixtures(bootstrap, fixtures_raw)
print("\nNext GW:", next_gw, "| teams with a fixture:", sorted(fx['team'].unique()))
players = predict.build_next_week_players(full_df, team_df, fx, cur)
watch(players, "C: after fixtures merge")

# Stage D: odds
live = odds.get_live_team_odds(os.environ.get("ODDS_API_KEY"))
print("Teams in odds feed:", sorted(live['team'].unique()))
players = predict.attach_live_odds(players, live)
watch(players, "D: after odds")

# Stage E: final predictions
preds = predict.predict_next_gameweek(players)
watch(preds, "E: final predictions")