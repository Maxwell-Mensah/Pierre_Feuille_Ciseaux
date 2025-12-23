import cv2
import mediapipe as mp
import numpy as np
import time
import random
import math
import os
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_draw

# --- CONFIGURATION & CONSTANTES ---
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
IMG_DIR = 'img'
BACKGROUND_IMG = os.path.join(IMG_DIR, 'background.png')
IMAGES_PATHS = {
    "PIERRE": os.path.join(IMG_DIR, 'pierre.png'),
    "FEUILLE": os.path.join(IMG_DIR, 'feuille.png'),
    "CISEAUX": os.path.join(IMG_DIR, 'ciseaux.png')
}

# Positions et Dimensions
FRAME_SIZE = (250, 350)
CAM_ZONE_AREA = (930, 130) # Top-Left corner (x, y) for camera
ORDI_ZONE_AREA = (110, 130) # Top-Left corner (x, y) for AI image

class HandDetector:
    """Classe pour gérer la détection des mains avec MediaPipe."""
    def __init__(self, detection_confidence=0.8):
        self.hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=detection_confidence)
        self.results = None

    def find_hands(self, frame, draw=True):
        """Détecte la main et retourne l'image annotée."""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        if self.results.multi_hand_landmarks and draw:
            for hand_lms in self.results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
        return frame

    def get_gesture(self):
        """Analyse les landmarks pour déterminer le geste."""
        if not self.results or not self.results.multi_hand_landmarks:
            return "Inconnu"

        hand_lms = self.results.multi_hand_landmarks[0]
        
        def calcul_distance(p1, p2):
            return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

        # Logique de détection (basée sur la géométrie de la main)
        # Point 0: Poignet, Point 9: Base du majeur
        taille_main = calcul_distance(hand_lms.landmark[0], hand_lms.landmark[9])
        
        # Point 4: Bout du pouce, Point 5: Base de l'index
        dist_pouce = calcul_distance(hand_lms.landmark[4], hand_lms.landmark[5])
        
        # Le pouce est "levé" (ou ouvert) si sa distance au point 5 est grande
        doigts = [1 if dist_pouce > taille_main * 0.6 else 0]
        
        # Pour les 4 autres doigts, on compare la hauteur (y) du bout (tip) et de l'articulation (pip)
        # Attention: en coordonnées image, y augmente vers le bas, donc tip.y < pip.y veut dire doigt levé
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            doigts.append(1 if hand_lms.landmark[tip].y < hand_lms.landmark[pip].y else 0)

        total_doigts = sum(doigts)

        if total_doigts == 0: 
            return "PIERRE"
        elif total_doigts == 2 and doigts[1] and doigts[2]: # Index et Majeur levés
            return "CISEAUX"
        elif total_doigts >= 4: # Au moins 4 doigts levés (souvent 5)
            # Petite tolérance si le pouce n'est pas bien détecté
            return "FEUILLE"
        
        return "Inconnu"


class PCRGame:
    """Classe principale du jeu Pierre-Feuille-Ciseaux."""
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.detector = HandDetector()
        
        # Chargement des assets
        self.img_bg = self.load_image(BACKGROUND_IMG, (WINDOW_WIDTH, WINDOW_HEIGHT))
        self.assets = {}
        for key, path in IMAGES_PATHS.items():
            self.assets[key] = self.load_image(path, FRAME_SIZE)

        # État du jeu
        self.score_joueur = 0
        self.score_ordi = 0
        self.timer = 0
        self.state_running = False 
        self.choix_ordi = None
        self.resultat_texte = "'S' pour jouer"
        self.geste_actuel = "Inconnu"

    def load_image(self, path, size):
        """Charge une image et la redimensionne. Retourne un fond noir si échoué."""
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                return cv2.resize(img, size)
        print(f"[Attention] Impossible de charger {path}")
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    def draw_overlay(self, img_final, frame):
        """Dessine l'interface utilisateur."""
        
        # 1. Incrustation Caméra (Joueur) - Droite
        img_cam_zone = cv2.resize(frame, FRAME_SIZE)
        y1, y2 = CAM_ZONE_AREA[1], CAM_ZONE_AREA[1] + FRAME_SIZE[1]
        x1, x2 = CAM_ZONE_AREA[0], CAM_ZONE_AREA[0] + FRAME_SIZE[0]
        img_final[y1:y2, x1:x2] = img_cam_zone

        # 2. Affichage Choix Ordi - Gauche
        if self.choix_ordi and self.choix_ordi in self.assets:
             y1, y2 = ORDI_ZONE_AREA[1], ORDI_ZONE_AREA[1] + FRAME_SIZE[1]
             x1, x2 = ORDI_ZONE_AREA[0], ORDI_ZONE_AREA[0] + FRAME_SIZE[0]
             img_final[y1:y2, x1:x2] = self.assets[self.choix_ordi]

        # 3. Textes
        # Score
        cv2.putText(img_final, f"{self.score_ordi} - {self.score_joueur}", (590, 200), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (40, 50, 50), 2)
        
        # Résultat
        cv2.putText(img_final, self.resultat_texte, (550, 470), 
                    cv2.FONT_HERSHEY_TRIPLEX, 1.2, (80, 50, 20), 2)

        # Geste détecté (Debug ou Info Joueur)
        cv2.putText(img_final, f"Geste: {self.geste_actuel}", (930, 500), 
                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 0), 2)

        # Timer
        if self.state_running:
            temps_ecoule = time.time() - self.timer
            if temps_ecoule < 3:
                decompte = str(3 - int(temps_ecoule))
                cv2.putText(img_final, decompte, (610, 330), cv2.FONT_HERSHEY_DUPLEX, 3, (50, 50, 50), 5)

    def run_game_logic(self):
        """Logique temporelle du jeu."""
        if self.state_running:
            temps_ecoule = time.time() - self.timer
            if temps_ecoule >= 3:
                # Le temps est écoulé, on fige le choix
                self.choix_ordi = random.choice(["PIERRE", "FEUILLE", "CISEAUX"])
                self.resolve_round()
                self.state_running = False

    def resolve_round(self):
        """Détermine le gagnant."""
        if self.geste_actuel == "Inconnu":
            self.resultat_texte = "Geste non reconnu !"
            return

        game_rules = {
            "PIERRE": "CISEAUX",
            "FEUILLE": "PIERRE",
            "CISEAUX": "FEUILLE"
        }

        if self.geste_actuel == self.choix_ordi:
            self.resultat_texte = "EGALITE"
        elif game_rules[self.geste_actuel] == self.choix_ordi:
            self.resultat_texte = "GAGNE !"
            self.score_joueur += 1
        else:
            self.resultat_texte = "PERDU !"
            self.score_ordi += 1

    def run(self):
        print("--- JEU PIERRE FEUILLE CISEAUX ---")
        print("Appuyez sur 's' pour démarrer une manche")
        print("Appuyez sur 'q' pour quitter")
        
        while True:
            success, frame = self.cap.read()
            if not success:
                print("Erreur: Impossible de lire la caméra.")
                break

            # Miroir
            frame = cv2.flip(frame, 1)

            # Détection
            frame = self.detector.find_hands(frame)
            self.geste_actuel = self.detector.get_gesture()

            # Fond
            # Si l'image de fond n'a pas été chargée (noire), on met un fond gris
            if np.mean(self.img_bg) == 0:
                 img_final = np.full((WINDOW_HEIGHT, WINDOW_WIDTH, 3), 200, dtype=np.uint8)
            else:
                 img_final = self.img_bg.copy()

            # Logique
            self.run_game_logic()
            
            # Affichage
            self.draw_overlay(img_final, frame)

            cv2.imshow("Pierre Feuille Ciseaux - Master", img_final)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') and not self.state_running:
                self.state_running = True
                self.timer = time.time()
                self.choix_ordi = None
                self.resultat_texte = "Prêt ?"
            elif key == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    game = PCRGame()
    game.run()