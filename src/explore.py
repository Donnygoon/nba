import pandas as pd
import matplotlib.pyplot as plt

# Free NBA boxscore data set available https://www.kaggle.com/datasets/szymonjwiak/nba-traditional
TRADITIONAL_DATA = '/Users/don/code/kaggle/nba/archive/traditional.csv'

if __name__ == "__main__":
    # Simple boxscore analysis: exploring the relationship between assisting and scoring

    # Load player traditional stats data
    groupby_cols = ['playerid', 'team', 'player', 'season']
    player_data = pd.read_csv(TRADITIONAL_DATA)

    # Identify players who average at least 5 assists per game
    assist_givers = player_data.groupby(groupby_cols)['AST'].mean()
    high_assists = assist_givers[assist_givers >= 5]

    # Identify players who average at least 10 points per game
    point_scorers = player_data.groupby(groupby_cols)['PTS'].mean()
    high_points_scorers = point_scorers[point_scorers >= 10]

    # Filtering to higher and assist and scoring players as a way to remove some noise.

    # For high-assist players, rank each game's assist performance into deciles (0-9)
    # This tells us whether a game was a low, medium, or high assist performance for that player
    assister_games = player_data.set_index(groupby_cols).loc[high_assists.index].reset_index()
    assister_games['assisting_decile_rank'] = assister_games.groupby(groupby_cols)['AST'].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates='drop'))

    # For high-scoring players, rank each game's scoring performance into deciles (0-9)
    # This tells us whether a game was a low, medium, or high scoring performance for that player
    scorer_games = player_data.set_index(groupby_cols).loc[high_points_scorers.index].reset_index()
    scorer_games['scoring_decile_rank'] = scorer_games.groupby(groupby_cols)['PTS'].transform(
        lambda x: pd.qcut(x, 10, labels=False, duplicates='drop'))

    # Define columns to keep from each dataset
    assist_cols = ['playerid', 'team', 'player', 'season','gameid', 'assisting_decile_rank']
    pts_cols = ['playerid', 'team', 'player', 'season', 'gameid', 'scoring_decile_rank']

    # Merge to pair assisters with scorers in the same game/team
    # Filter out self-pairs (exclude cases where the assister and scorer are the same player)
    merge_assisters_scorers = scorer_games[pts_cols].merge(
        assister_games[assist_cols],
        on=['gameid','team'],
        how='inner',
        suffixes=('_scorer', '_assister')
    ).query('playerid_assister != playerid_scorer')

    # Calculate causation relationships:
    # 1. When a player has a high-assist game, how do their teammates' scoring ranks change?
    assist_causation = merge_assisters_scorers.groupby('assisting_decile_rank')['scoring_decile_rank'].mean()
    # 2. When a player has a high-scoring game, how do their teammates' assist ranks change?
    scorer_causation = merge_assisters_scorers.groupby('scoring_decile_rank')['assisting_decile_rank'].mean()

    # Create visualization to display both causation relationships
    plt.figure(figsize=(10, 6))
    plt.plot(assist_causation.index, assist_causation.values, marker='o', label='Assist Decile → Avg Scoring Decile')
    plt.plot(scorer_causation.index, scorer_causation.values, marker='s', label='Scoring Decile → Avg Assist Decile')
    plt.xlabel('Decile Rank')
    plt.ylabel('Average Decile Rank')
    plt.title('Relationship Between Assisting and Scoring Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(high_points_scorers)