# Structuration complete d'une note ESG : Phoenix Autocall sur indice climat

Projet personnel de structuration de A a Z d'un produit structure ESG fictif, du pricing Monte Carlo jusqu'a la term sheet professionnelle, tel qu'il serait realise sur un desk de structuration.

**Document pedagogique : l'emetteur est fictif, aucun titre n'est offert, aucune donnee de marche n'est utilisee. Tous les parametres de marche sont des hypotheses explicites.**

## Le produit

Phoenix Autocallable 5 ans en EUR sur l'indice MSCI Europe Climate Paris Aligned (benchmark PAB au sens du reglement europeen : reduction de 50% de l'intensite carbone et trajectoire de decarbonation de 7% par an).

| Caracteristique | Valeur |
|---|---|
| Maturite | 5 ans, 20 observations trimestrielles |
| Autocall | 100% du niveau initial, a partir de l'observation 4 (1 an de non-call) |
| Coupon conditionnel | 1,55% par trimestre (6,20% p.a.), barriere 70%, effet memoire |
| Protection du capital | Barriere europeenne a 60% observee a maturite uniquement |
| Dimension ESG | Green Funding Note : produit net alloue a un portefeuille de prets verts (framework aligne ICMA GBP), sous-jacent PAB coherent avec la jambe de financement |

## Ce que contient le projet

- `pricer.py` : moteur Monte Carlo Black-Scholes (800 000 trajectoires antithetiques, echantillonnage exact aux dates de constatation). Decomposition du prix en jambe capital K et annuite de coupon A, ce qui rend la resolution du coupon fair lineaire : PV(c) = K + c x A. Grecques par bump-and-revalue avec common random numbers.
- `backtest.py` : backtest de la structure sur un historique synthetique a changement de regime (calme / crise, innovations Student-t), emission glissante mensuelle sur 30 ans. Generation des graphiques.
- `term_sheet.py` : generation de la term sheet PDF de 2 pages (ReportLab), au format desk : termes indicatifs, mecanisme, section ESG, frais, scenarios chiffres, analytics, facteurs de risque.
- `simulator.html` : simulateur interactif autonome (un seul fichier, aucune dependance). Monte Carlo dans le navigateur, parametres modifiables, echelle de constatations trimestrielles visualisant coupon / memoire / autocall.

## Resultats cles (hypotheses : r = 2,30%, q = 3,20%, vol = 19%, spread de funding = 90 bps)

| Metrique | Valeur |
|---|---|
| Coupon fair (frais de 1,6% inclus) | 1,536% par trimestre, commercialise a 1,55% |
| Valeur modele au coupon commercialise | 98,50% (marge totale 1,50%) |
| Probabilite d'autocall | 72% (dont 44% des l'observation 4) |
| Duree de vie esperee | 2,4 ans |
| Probabilite risque-neutre de perte en capital | 13,2%, perte moyenne de 53% dans ce cas |
| Grecques (pour 100 de nominal) | delta +0,29, vega -0,76 par point de vol, rho -0,09 par 10 bps |

Le produit est structurellement vendeur de volatilite (put down-and-in vendu par l'investisseur) et vendeur de credit emetteur : la sensibilite au spread de funding (-0,21 par 10 bps) est superieure au rho.

**Validation croisee** : le moteur JavaScript du simulateur, implemente independamment, reproduit les resultats Python a la precision Monte Carlo pres (98,51% vs 98,50%, P(autocall) 72,4% vs 72,1%).

## Backtest (historique synthetique, demonstration de methodologie)

Sur 300 cohortes d'emission mensuelles glissantes : 55% d'autocall anticipe, duree de vie mediane 1,75 an, rendement annualise median +6,1%, mais 24% de cohortes en perte de capital avec un pire cas a -31% annualise. Les cohortes se recouvrent : les pertes se concentrent sur les episodes de crise, ce qui illustre la limite classique des backtests de produits autocallables (les resultats des cohortes ne sont pas independants).

Pour brancher un historique reel, remplacer `synthetic_history()` par une serie mensuelle de prix (meme interface).

## Limites assumees et extensions possibles

- Black-Scholes a volatilite constante : un Phoenix est sensible au skew (la PDI vit dans les strikes bas). Extension naturelle : volatilite locale (Dupire) ou Heston.
- Spread de funding traite en decote d'actualisation uniforme, sans modele de defaut.
- Backtest sur donnees synthetiques, a remplacer par l'historique Bloomberg du sous-jacent.
- Dividendes en rendement continu, pas de dividendes discrets.

## Lancer le projet

```bash
pip install numpy matplotlib reportlab
python backtest.py     # backtest + graphiques dans charts/
python pricer.py       # pricing, coupon fair, grecques
python term_sheet.py   # genere term_sheet_phoenix_climate.pdf
```

Le simulateur s'ouvre directement dans un navigateur, sans serveur.
