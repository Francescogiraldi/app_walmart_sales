import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Configuration pour les graphiques
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_analyze_data():
    """Charge et analyse en profondeur les données Walmart"""
    
    print("=" * 60)
    print("ANALYSE APPROFONDIE DES DONNÉES WALMART")
    print("=" * 60)
    
    # Chargement des données
    df = pd.read_csv('Walmart_Store_sales.csv')
    print(f"\n📊 INFORMATIONS GÉNÉRALES:")
    print(f"Nombre total de lignes: {len(df)}")
    print(f"Nombre de colonnes: {len(df.columns)}")
    print(f"Colonnes: {list(df.columns)}")
    
    # Analyse des valeurs manquantes
    print(f"\n🔍 ANALYSE DES VALEURS MANQUANTES:")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    missing_df = pd.DataFrame({
        'Colonnes': missing_data.index,
        'Valeurs_manquantes': missing_data.values,
        'Pourcentage': missing_percent.values
    })
    print(missing_df)
    
    # Nettoyage des données
    print(f"\n🧹 NETTOYAGE DES DONNÉES:")
    df_clean = df.copy()
    
    # Conversion de la date
    df_clean['Date'] = pd.to_datetime(df_clean['Date'], format='%d-%m-%Y', errors='coerce')
    
    # Suppression des lignes avec Weekly_Sales manquant (variable cible)
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['Weekly_Sales'])
    print(f"Lignes supprimées (Weekly_Sales manquant): {initial_rows - len(df_clean)}")
    
    # Suppression des lignes avec Store manquant
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['Store'])
    print(f"Lignes supprimées (Store manquant): {initial_rows - len(df_clean)}")
    
    # Remplissage des valeurs manquantes pour les autres colonnes
    for col in ['Temperature', 'Fuel_Price', 'CPI', 'Unemployment']:
        if col in df_clean.columns:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"Valeurs manquantes remplies pour {col} avec la médiane: {median_val:.2f}")
    
    # Remplissage Holiday_Flag
    df_clean['Holiday_Flag'].fillna(0.0, inplace=True)
    
    print(f"\nDonnées nettoyées: {len(df_clean)} lignes restantes")
    
    # Analyse statistique descriptive
    print(f"\n📈 STATISTIQUES DESCRIPTIVES:")
    print(df_clean.describe())
    
    # Analyse des ventes par magasin
    print(f"\n🏪 ANALYSE PAR MAGASIN:")
    store_stats = df_clean.groupby('Store')['Weekly_Sales'].agg([
        'count', 'mean', 'median', 'std', 'min', 'max'
    ]).round(2)
    store_stats.columns = ['Nb_semaines', 'Ventes_moyennes', 'Ventes_médianes', 'Écart_type', 'Min', 'Max']
    print(store_stats)
    
    # Analyse temporelle
    print(f"\n📅 ANALYSE TEMPORELLE:")
    df_clean['Year'] = df_clean['Date'].dt.year
    df_clean['Month'] = df_clean['Date'].dt.month
    df_clean['Quarter'] = df_clean['Date'].dt.quarter
    
    # Ventes par année
    yearly_sales = df_clean.groupby('Year')['Weekly_Sales'].agg(['count', 'mean', 'sum']).round(2)
    print("\nVentes par année:")
    print(yearly_sales)
    
    # Ventes par mois
    monthly_sales = df_clean.groupby('Month')['Weekly_Sales'].mean().round(2)
    print("\nVentes moyennes par mois:")
    print(monthly_sales)
    
    # Analyse des corrélations
    print(f"\n🔗 ANALYSE DES CORRÉLATIONS:")
    numeric_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 'Holiday_Flag']
    correlation_matrix = df_clean[numeric_cols].corr()
    print("\nMatrice de corrélation avec Weekly_Sales:")
    correlations_with_sales = correlation_matrix['Weekly_Sales'].sort_values(key=abs, ascending=False)
    print(correlations_with_sales)
    
    # Analyse des outliers
    print(f"\n🎯 ANALYSE DES OUTLIERS (Weekly_Sales):")
    Q1 = df_clean['Weekly_Sales'].quantile(0.25)
    Q3 = df_clean['Weekly_Sales'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df_clean[(df_clean['Weekly_Sales'] < lower_bound) | (df_clean['Weekly_Sales'] > upper_bound)]
    print(f"Nombre d'outliers détectés: {len(outliers)}")
    print(f"Pourcentage d'outliers: {len(outliers)/len(df_clean)*100:.2f}%")
    print(f"Seuil inférieur: {lower_bound:.2f}")
    print(f"Seuil supérieur: {upper_bound:.2f}")
    
    # Analyse de l'effet des vacances
    print(f"\n🎉 ANALYSE DE L'EFFET DES VACANCES:")
    holiday_effect = df_clean.groupby('Holiday_Flag')['Weekly_Sales'].agg(['count', 'mean', 'std']).round(2)
    holiday_effect.index = ['Semaines normales', 'Semaines de vacances']
    print(holiday_effect)
    
    # Test statistique pour l'effet des vacances
    normal_weeks = df_clean[df_clean['Holiday_Flag'] == 0]['Weekly_Sales']
    holiday_weeks = df_clean[df_clean['Holiday_Flag'] == 1]['Weekly_Sales']
    
    if len(holiday_weeks) > 0:
        t_stat, p_value = stats.ttest_ind(holiday_weeks, normal_weeks)
        print(f"\nTest t pour l'effet des vacances:")
        print(f"Statistique t: {t_stat:.4f}")
        print(f"P-value: {p_value:.4f}")
        print(f"Différence significative: {'Oui' if p_value < 0.05 else 'Non'}")
    
    # Analyse des patterns saisonniers
    print(f"\n🌟 ANALYSE SAISONNIÈRE:")
    seasonal_stats = df_clean.groupby('Quarter')['Weekly_Sales'].agg(['count', 'mean', 'std']).round(2)
    seasonal_stats.index = ['Q1 (Jan-Mar)', 'Q2 (Apr-Jun)', 'Q3 (Jul-Sep)', 'Q4 (Oct-Dec)']
    print(seasonal_stats)
    
    # Analyse de la distribution des ventes
    print(f"\n📊 ANALYSE DE LA DISTRIBUTION:")
    print(f"Asymétrie (skewness): {df_clean['Weekly_Sales'].skew():.4f}")
    print(f"Aplatissement (kurtosis): {df_clean['Weekly_Sales'].kurtosis():.4f}")
    
    # Test de normalité
    shapiro_stat, shapiro_p = stats.shapiro(df_clean['Weekly_Sales'].sample(min(5000, len(df_clean))))
    print(f"Test de Shapiro-Wilk pour la normalité:")
    print(f"Statistique: {shapiro_stat:.4f}")
    print(f"P-value: {shapiro_p:.4f}")
    print(f"Distribution normale: {'Oui' if shapiro_p > 0.05 else 'Non'}")
    
    # Recommandations pour le modèle
    print(f"\n💡 RECOMMANDATIONS POUR LE MODÈLE:")
    print("1. Variables les plus corrélées avec les ventes:")
    top_correlations = correlations_with_sales.abs().sort_values(ascending=False)[1:4]
    for var, corr in top_correlations.items():
        print(f"   - {var}: {corr:.4f}")
    
    print("\n2. Considérations importantes:")
    if len(outliers) / len(df_clean) > 0.05:
        print("   - Traitement des outliers recommandé (>5% des données)")
    
    if df_clean['Weekly_Sales'].skew() > 1:
        print("   - Transformation log recommandée (distribution asymétrique)")
    
    if len(holiday_weeks) > 0 and p_value < 0.05:
        print("   - Inclure Holiday_Flag comme feature importante")
    
    print("   - Créer des features temporelles (mois, trimestre, année)")
    print("   - Considérer des features de lag et moyennes mobiles")
    print("   - Normalisation/standardisation des features numériques")
    
    return df_clean, store_stats, correlation_matrix

def create_visualizations(df_clean, store_stats, correlation_matrix):
    """Crée des visualisations pour mieux comprendre les données"""
    
    print(f"\n📈 CRÉATION DES VISUALISATIONS...")
    
    # Configuration des graphiques
    plt.figure(figsize=(20, 15))
    
    # 1. Distribution des ventes
    plt.subplot(3, 4, 1)
    plt.hist(df_clean['Weekly_Sales'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Distribution des Ventes Hebdomadaires')
    plt.xlabel('Ventes Hebdomadaires')
    plt.ylabel('Fréquence')
    
    # 2. Boxplot des ventes par magasin
    plt.subplot(3, 4, 2)
    df_clean.boxplot(column='Weekly_Sales', by='Store', ax=plt.gca())
    plt.title('Ventes par Magasin')
    plt.suptitle('')
    
    # 3. Ventes moyennes par magasin
    plt.subplot(3, 4, 3)
    store_means = df_clean.groupby('Store')['Weekly_Sales'].mean().sort_values()
    store_means.plot(kind='bar', color='lightcoral')
    plt.title('Ventes Moyennes par Magasin')
    plt.xlabel('Magasin')
    plt.ylabel('Ventes Moyennes')
    plt.xticks(rotation=45)
    
    # 4. Évolution temporelle
    plt.subplot(3, 4, 4)
    monthly_sales = df_clean.groupby('Month')['Weekly_Sales'].mean()
    monthly_sales.plot(kind='line', marker='o', color='green')
    plt.title('Ventes Moyennes par Mois')
    plt.xlabel('Mois')
    plt.ylabel('Ventes Moyennes')
    
    # 5. Effet des vacances
    plt.subplot(3, 4, 5)
    holiday_effect = df_clean.groupby('Holiday_Flag')['Weekly_Sales'].mean()
    holiday_effect.plot(kind='bar', color=['lightblue', 'orange'])
    plt.title('Effet des Vacances sur les Ventes')
    plt.xlabel('Holiday Flag (0=Normal, 1=Vacances)')
    plt.ylabel('Ventes Moyennes')
    plt.xticks(rotation=0)
    
    # 6. Corrélation avec la température
    plt.subplot(3, 4, 6)
    plt.scatter(df_clean['Temperature'], df_clean['Weekly_Sales'], alpha=0.5, color='red')
    plt.title('Ventes vs Température')
    plt.xlabel('Température')
    plt.ylabel('Ventes Hebdomadaires')
    
    # 7. Corrélation avec le prix du carburant
    plt.subplot(3, 4, 7)
    plt.scatter(df_clean['Fuel_Price'], df_clean['Weekly_Sales'], alpha=0.5, color='purple')
    plt.title('Ventes vs Prix du Carburant')
    plt.xlabel('Prix du Carburant')
    plt.ylabel('Ventes Hebdomadaires')
    
    # 8. Corrélation avec le CPI
    plt.subplot(3, 4, 8)
    plt.scatter(df_clean['CPI'], df_clean['Weekly_Sales'], alpha=0.5, color='brown')
    plt.title('Ventes vs CPI')
    plt.xlabel('CPI')
    plt.ylabel('Ventes Hebdomadaires')
    
    # 9. Corrélation avec le chômage
    plt.subplot(3, 4, 9)
    plt.scatter(df_clean['Unemployment'], df_clean['Weekly_Sales'], alpha=0.5, color='pink')
    plt.title('Ventes vs Taux de Chômage')
    plt.xlabel('Taux de Chômage')
    plt.ylabel('Ventes Hebdomadaires')
    
    # 10. Heatmap des corrélations
    plt.subplot(3, 4, 10)
    numeric_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 'Holiday_Flag']
    sns.heatmap(correlation_matrix[numeric_cols].loc[numeric_cols], 
                annot=True, cmap='coolwarm', center=0, square=True)
    plt.title('Matrice de Corrélation')
    
    # 11. Ventes par trimestre
    plt.subplot(3, 4, 11)
    quarterly_sales = df_clean.groupby('Quarter')['Weekly_Sales'].mean()
    quarterly_sales.plot(kind='bar', color='gold')
    plt.title('Ventes Moyennes par Trimestre')
    plt.xlabel('Trimestre')
    plt.ylabel('Ventes Moyennes')
    plt.xticks(rotation=0)
    
    # 12. Distribution log des ventes
    plt.subplot(3, 4, 12)
    log_sales = np.log1p(df_clean['Weekly_Sales'])
    plt.hist(log_sales, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.title('Distribution Log des Ventes')
    plt.xlabel('Log(Ventes + 1)')
    plt.ylabel('Fréquence')
    
    plt.tight_layout()
    plt.savefig('walmart_data_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualisations sauvegardées dans 'walmart_data_analysis.png'")

if __name__ == "__main__":
    # Exécution de l'analyse
    df_clean, store_stats, correlation_matrix = load_and_analyze_data()
    create_visualizations(df_clean, store_stats, correlation_matrix)
    
    # Sauvegarde des données nettoyées
    df_clean.to_csv('walmart_data_cleaned.csv', index=False)
    print(f"\n💾 Données nettoyées sauvegardées dans 'walmart_data_cleaned.csv'")
    print(f"Nombre final de lignes: {len(df_clean)}")
    
    print("\n" + "="*60)
    print("ANALYSE TERMINÉE - PRÊT POUR LA MODÉLISATION")
    print("="*60)