# Pierre-Feuille-Ciseaux (Webcam & AI)

Un jeu interactif de Pierre-Feuille-Ciseaux utilisant la webcam et l'intelligence artificielle (MediaPipe) pour détecter les gestes de la main en temps réel.

## Fonctionnalités

- Détection des gestes par webcam (Pierre, Feuille, Ciseaux)
- Détection robuste du pouce (main gauche et droite)
- Mode **Premier à 3 victoires** avec écran de victoire/défaite
- Compte à rebours animé avec pulsation et barre de progression
- Historique des 5 dernières manches
- Interface avec score central, cadres colorés et labels
- Fond dégradé de secours si les images ne sont pas disponibles
- Réinitialisation du jeu à tout moment

## Prérequis

- Python 3.7+
- Une webcam fonctionnelle

## Installation

1. Clonez ce dépôt ou téléchargez les fichiers.
2. Installez les dépendances nécessaires :

```bash
pip install -r requirements.txt
```

## Lancement

```bash
python jeu_final.py
```

## Contrôles

| Touche | Action |
|--------|--------|
| **S** | Lancer une manche |
| **R** | Réinitialiser le jeu |
| **Q** | Quitter |

## Comment Jouer

1. Le jeu se lance et affiche le retour de votre webcam sur la droite.
2. Appuyez sur **S** pour lancer une manche.
3. Un compte à rebours de 3 secondes démarre (vert → jaune → rouge).
4. À la fin du décompte, votre geste est capturé automatiquement.
5. L'ordinateur choisit aléatoirement et le résultat s'affiche au centre.
6. Le premier à **3 victoires** remporte la partie.
7. Appuyez sur **R** pour rejouer ou **Q** pour quitter.

## Structure du Projet

- `jeu_final.py` : Le code source principal du jeu.
- `img/` : Dossier contenant les assets graphiques (fond, icônes).
- `requirements.txt` : Liste des dépendances Python.
