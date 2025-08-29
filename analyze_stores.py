import pandas as pd
import numpy as np

# Charger les données
df = pd.read_csv('Walmart_Store_sales.csv')

print('=== ANALYSE DES VENTES PAR MAGASIN ===')
print(f'\nNombre total de lignes: {len(df)}')
print(f'Lignes avec ventes valides: {df["Weekly_Sales"].notna().sum()}')

# Analyser les magasins
stores = sorted(df['Store'].dropna().unique())
print(f'\nMagasins uniques ({len(stores)}): {stores}')

# Statistiques par magasin
print('\n=== VENTES MOYENNES PAR MAGASIN ===')
store_stats = df.groupby('Store')['Weekly_Sales'].agg([
    'count', 'mean', 'median', 'std', 'min', 'max'
]).round(2)

# Calculer le coefficient de variation
store_stats['cv'] = (store_stats['std'] / store_stats['mean'] * 100).round(2)

# Trier par ventes moyennes décroissantes
store_stats_sorted = store_stats.sort_values('mean', ascending=False)
print(store_stats_sorted)

print('\n=== TOP 5 MAGASINS PAR VENTES MOYENNES ===')
top_stores = store_stats_sorted.head(5)
for store in top_stores.index:
    mean_sales = top_stores.loc[store, 'mean']
    count = top_stores.loc[store, 'count']
    print(f'Magasin {int(store)}: {mean_sales:,.2f} (sur {int(count)} observations)')

print('\n=== BOTTOM 5 MAGASINS PAR VENTES MOYENNES ===')
bottom_stores = store_stats_sorted.tail(5)
for store in bottom_stores.index:
    mean_sales = bottom_stores.loc[store, 'mean']
    count = bottom_stores.loc[store, 'count']
    print(f'Magasin {int(store)}: {mean_sales:,.2f} (sur {int(count)} observations)')

# Analyser la variance entre magasins
print('\n=== ANALYSE DE LA VARIANCE ===')
overall_mean = df['Weekly_Sales'].mean()
store_means = df.groupby('Store')['Weekly_Sales'].mean()
variance_between_stores = store_means.var()
print(f'Moyenne générale des ventes: {overall_mean:,.2f}')
print(f'Variance entre les moyennes des magasins: {variance_between_stores:,.2f}')
print(f'Écart-type entre les moyennes des magasins: {np.sqrt(variance_between_stores):,.2f}')

# Ratio max/min
max_store_mean = store_means.max()
min_store_mean = store_means.min()
ratio = max_store_mean / min_store_mean
print(f'\nRatio ventes max/min entre magasins: {ratio:.2f}x')
print(f'Magasin avec ventes max: {store_means.idxmax()} ({max_store_mean:,.2f})')
print(f'Magasin avec ventes min: {store_means.idxmin()} ({min_store_mean:,.2f})')

print('\n=== CORRÉLATION STORE vs WEEKLY_SALES ===')
corr = df[['Store', 'Weekly_Sales']].corr().iloc[0,1]
print(f'Corrélation Store-Weekly_Sales: {corr:.4f}')

# Analyser si le modèle actuel capture cette différence
print('\n=== IMPACT POTENTIEL DU NUMÉRO DE MAGASIN ===')
print('Si le modèle ne différencie pas les magasins, il perd une information cruciale.')
print('Le coefficient du magasin devrait être le plus important pour capturer ces différences.')