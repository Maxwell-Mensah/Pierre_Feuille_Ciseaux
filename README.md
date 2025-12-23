# Pierre-Feuille-Ciseaux (Webcam & AI)

Un jeu interactif de Pierre-Feuille-Ciseaux utilisant la webcam et l'intelligence artificielle pour détecter les gestes de la main.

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

Exécutez le script principal :

```bash
python jeu_final.py
```

## Comment Jouer

1. Le jeu se lance et affiche le retour de votre webcam sur la droite.
2. Appuyez sur la touche **'S'** pour lancer une manche.
3. Un compte à rebours de 3 secondes démarre.
4. À la fin du décompte, faites votre geste (Pierre, Feuille ou Ciseaux) devant la caméra.
5. L'ordinateur choisit aléatoirement son coup et le vainqueur est affiché au centre.
6. Le score est mis à jour en haut de l'écran.
7. Appuyez sur **'Q'** pour quitter le jeu.

## Structure du Projet

- `jeu_final.py` : Le code source principal du jeu.
- `img/` : Dossier contenant les assets graphiques (fond, icônes).
- `requirements.txt` : Liste des dépendances Python.
