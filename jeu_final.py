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

# --- ZONES DU BACKGROUND (mappées sur les cadres dorés) ---
# Cadre gauche (Ordinateur) : intérieur du cadre doré
ORDI_ZONE = {"x": 120, "y": 148, "w": 230, "h": 314}
# Cadre droit (Joueur/Caméra) : intérieur du cadre doré
CAM_ZONE = {"x": 937, "y": 148, "w": 230, "h": 314}
# Petit carré score haut (score ordi)
SCORE_ORDI_ZONE = {"x": 594, "y": 148, "w": 94, "h": 72}
# Petit carré score bas (score joueur)
SCORE_JOUEUR_ZONE = {"x": 594, "y": 260, "w": 94, "h": 76}
# Grand rectangle central (résultat / timer)
RESULT_ZONE = {"x": 445, "y": 393, "w": 400, "h": 124}
# Petit rectangle en bas (instructions)
BOTTOM_ZONE = {"x": 528, "y": 548, "w": 168, "h": 42}
# Zone titre (haut centre, entre les deux petits carrés)
TITLE_ZONE = {"x": 420, "y": 40, "w": 350, "h": 100}

# Mode de jeu
ROUNDS_TO_WIN = 3

# Couleurs (BGR) - palette fantasy/forêt
COLOR_GOLD = (30, 180, 210)
COLOR_DARK_GOLD = (15, 120, 160)
COLOR_BROWN = (40, 70, 100)
COLOR_DARK_BROWN = (20, 40, 60)
COLOR_CREAM = (210, 225, 240)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_GREEN = (80, 190, 60)
COLOR_DARK_GREEN = (50, 120, 30)
COLOR_RED = (60, 60, 200)
COLOR_SOFT_RED = (100, 100, 220)
COLOR_YELLOW = (50, 210, 240)
COLOR_BLUE_MAGIC = (180, 140, 60)
COLOR_SHADOW = (30, 30, 30)


class HandDetector:
    """Classe pour gérer la détection des mains avec MediaPipe."""
    def __init__(self, detection_confidence=0.8):
        self.hands = mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=0.5
        )
        self.results = None
        self.handedness = None

    def find_hands(self, frame, draw=True):
        """Détecte la main et retourne l'image annotée."""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        if self.results.multi_hand_landmarks:
            if self.results.multi_handedness:
                self.handedness = self.results.multi_handedness[0].classification[0].label
            if draw:
                for hand_lms in self.results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                                           mp_draw.DrawingSpec(color=(80, 220, 180), thickness=2, circle_radius=2),
                                           mp_draw.DrawingSpec(color=(60, 180, 255), thickness=2))
        else:
            self.handedness = None
        return frame

    def get_gesture(self):
        """Analyse les landmarks pour déterminer le geste."""
        if not self.results or not self.results.multi_hand_landmarks:
            return "Inconnu"

        hand_lms = self.results.multi_hand_landmarks[0]

        def calcul_distance(p1, p2):
            return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

        # Point 0: Poignet, Point 9: Base du majeur
        taille_main = calcul_distance(hand_lms.landmark[0], hand_lms.landmark[9])
        if taille_main == 0:
            return "Inconnu"

        # Détection du pouce en tenant compte de la main (gauche/droite)
        # Après flip miroir, MediaPipe inverse : "Left" = main droite réelle
        thumb_tip = hand_lms.landmark[4]
        thumb_ip = hand_lms.landmark[3]
        if self.handedness == "Left":
            pouce_leve = thumb_tip.x > thumb_ip.x
        else:
            pouce_leve = thumb_tip.x < thumb_ip.x

        doigts = [1 if pouce_leve else 0]

        # Pour les 4 autres doigts : tip.y < pip.y = doigt levé
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            doigts.append(1 if hand_lms.landmark[tip].y < hand_lms.landmark[pip].y else 0)

        total_doigts = sum(doigts)

        if total_doigts == 0:
            return "PIERRE"
        elif total_doigts == 2 and doigts[1] and doigts[2]:
            return "CISEAUX"
        elif total_doigts >= 4:
            return "FEUILLE"

        return "Inconnu"

    def close(self):
        """Libère les ressources MediaPipe."""
        self.hands.close()


def put_text_centered(img, text, center_x, center_y, font, scale, color, thickness):
    """Affiche du texte centré horizontalement ET verticalement."""
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    x = center_x - text_size[0] // 2
    y = center_y + text_size[1] // 2
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def put_text_shadow(img, text, center_x, center_y, font, scale, color, thickness, shadow_offset=2):
    """Affiche du texte centré avec une ombre portée."""
    put_text_centered(img, text, center_x + shadow_offset, center_y + shadow_offset,
                      font, scale, COLOR_SHADOW, thickness)
    put_text_centered(img, text, center_x, center_y, font, scale, color, thickness)


def zone_center(zone):
    """Retourne le centre (cx, cy) d'une zone."""
    return zone["x"] + zone["w"] // 2, zone["y"] + zone["h"] // 2


class PCRGame:
    """Classe principale du jeu Pierre-Feuille-Ciseaux."""
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Impossible d'ouvrir la caméra.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.detector = HandDetector()

        # Chargement des assets
        self.img_bg = self.load_image(BACKGROUND_IMG, (WINDOW_WIDTH, WINDOW_HEIGHT))
        self.has_bg = np.mean(self.img_bg) > 0

        # Charger les assets aux dimensions des cadres dorés
        card_size = (ORDI_ZONE["w"], ORDI_ZONE["h"])
        self.assets = {}
        for key, path in IMAGES_PATHS.items():
            self.assets[key] = self.load_image(path, card_size)

        # État du jeu
        self.score_joueur = 0
        self.score_ordi = 0
        self.timer = 0
        self.state_running = False
        self.choix_ordi = None
        self.resultat_texte = ""
        self.geste_actuel = "Inconnu"
        self.geste_fige = None
        self.result_color = COLOR_CREAM
        self.game_over = False
        self.winner = None
        self.round_number = 0
        self.historique = []

    def load_image(self, path, size):
        """Charge une image et la redimensionne. Retourne un fond noir si échoué."""
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                return cv2.resize(img, size)
        print(f"[Attention] Impossible de charger {path}")
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    def generate_fallback_bg(self):
        """Génère un fond dégradé élégant si aucune image de fond n'est disponible."""
        bg = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        for y in range(WINDOW_HEIGHT):
            ratio = y / WINDOW_HEIGHT
            b = int(60 + 40 * ratio)
            g = int(80 + 50 * ratio)
            r = int(40 + 30 * ratio)
            bg[y, :] = (b, g, r)
        return bg

    def place_in_zone(self, img_final, content, zone):
        """Place une image redimensionnée dans une zone du background."""
        resized = cv2.resize(content, (zone["w"], zone["h"]))
        y1, y2 = zone["y"], zone["y"] + zone["h"]
        x1, x2 = zone["x"], zone["x"] + zone["w"]
        if y2 <= img_final.shape[0] and x2 <= img_final.shape[1]:
            img_final[y1:y2, x1:x2] = resized

    def draw_overlay(self, img_final, frame):
        """Dessine l'interface utilisateur intégrée au background."""

        # === TITRE dans la zone haute centrale ===
        tcx, tcy = zone_center(TITLE_ZONE)
        put_text_shadow(img_final, "PIERRE FEUILLE CISEAUX", tcx, tcy - 15,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_GOLD, 2)
        put_text_centered(img_final, f"Premier a {ROUNDS_TO_WIN} - Manche {self.round_number}",
                          tcx, tcy + 18,
                          cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_BROWN, 1)

        # === INCRUSTATION CAMERA (Joueur) dans le cadre droit ===
        self.place_in_zone(img_final, frame, CAM_ZONE)

        # === CHOIX ORDI dans le cadre gauche ===
        if self.choix_ordi and self.choix_ordi in self.assets:
            self.place_in_zone(img_final, self.assets[self.choix_ordi], ORDI_ZONE)
        elif self.state_running:
            # Animation d'attente pendant le compte à rebours
            ocx, ocy = zone_center(ORDI_ZONE)
            t = time.time()
            choices = ["PIERRE", "FEUILLE", "CISEAUX"]
            idx = int(t * 6) % 3
            self.place_in_zone(img_final, self.assets[choices[idx]], ORDI_ZONE)
            # Léger assombrissement pour montrer que c'est en cours
            y1, y2 = ORDI_ZONE["y"], ORDI_ZONE["y"] + ORDI_ZONE["h"]
            x1, x2 = ORDI_ZONE["x"], ORDI_ZONE["x"] + ORDI_ZONE["w"]
            overlay = img_final[y1:y2, x1:x2].copy()
            dark = np.full_like(overlay, 40)
            cv2.addWeighted(dark, 0.3, overlay, 0.7, 0, img_final[y1:y2, x1:x2])
        else:
            # Zone d'attente : "?" élégant
            ocx, ocy = zone_center(ORDI_ZONE)
            put_text_shadow(img_final, "?", ocx, ocy,
                            cv2.FONT_HERSHEY_SIMPLEX, 3, COLOR_DARK_GOLD, 4, shadow_offset=3)

        # === LABELS sous les cadres ===
        ordi_label_cx = ORDI_ZONE["x"] + ORDI_ZONE["w"] // 2
        cam_label_cx = CAM_ZONE["x"] + CAM_ZONE["w"] // 2
        label_y = ORDI_ZONE["y"] + ORDI_ZONE["h"] + 22

        put_text_shadow(img_final, "ORDINATEUR", ordi_label_cx, label_y,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GOLD, 2, shadow_offset=1)
        put_text_shadow(img_final, "JOUEUR", cam_label_cx, label_y,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GREEN, 2, shadow_offset=1)

        # === Geste détecté sous le label joueur ===
        geste_display = self.geste_fige if self.geste_fige else self.geste_actuel
        geste_color = COLOR_GREEN if geste_display != "Inconnu" else COLOR_SOFT_RED
        put_text_centered(img_final, geste_display, cam_label_cx, label_y + 22,
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, geste_color, 1)

        # === SCORE ORDI (petit carré haut) ===
        scx_o, scy_o = zone_center(SCORE_ORDI_ZONE)
        put_text_shadow(img_final, str(self.score_ordi), scx_o, scy_o,
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, COLOR_GOLD, 3, shadow_offset=2)

        # === SCORE JOUEUR (petit carré bas) ===
        scx_j, scy_j = zone_center(SCORE_JOUEUR_ZONE)
        put_text_shadow(img_final, str(self.score_joueur), scx_j, scy_j,
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, COLOR_GREEN, 3, shadow_offset=2)

        # === "VS" entre les deux scores ===
        vs_y = (SCORE_ORDI_ZONE["y"] + SCORE_ORDI_ZONE["h"] + SCORE_JOUEUR_ZONE["y"]) // 2
        vs_x = SCORE_ORDI_ZONE["x"] + SCORE_ORDI_ZONE["w"] // 2
        put_text_shadow(img_final, "VS", vs_x, vs_y,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CREAM, 1, shadow_offset=1)

        # === ZONE RÉSULTAT / TIMER (grand rectangle central) ===
        rcx, rcy = zone_center(RESULT_ZONE)

        if self.state_running:
            temps_ecoule = time.time() - self.timer
            if temps_ecoule < 3:
                decompte = 3 - int(temps_ecoule)
                frac = temps_ecoule - int(temps_ecoule)

                # Couleur du timer : vert -> jaune -> rouge
                if decompte >= 3:
                    timer_color = COLOR_GREEN
                elif decompte == 2:
                    timer_color = COLOR_YELLOW
                else:
                    timer_color = COLOR_RED

                # Pulsation
                scale = 2.2 + 0.4 * math.sin(frac * math.pi)
                put_text_shadow(img_final, str(decompte), rcx, rcy - 15,
                                cv2.FONT_HERSHEY_SIMPLEX, scale, timer_color, 4, shadow_offset=3)

                # Barre de progression dans la zone résultat
                bar_margin = 30
                bar_x1 = RESULT_ZONE["x"] + bar_margin
                bar_x2 = RESULT_ZONE["x"] + RESULT_ZONE["w"] - bar_margin
                bar_y = rcy + 35
                bar_h = 8
                progress = temps_ecoule / 3.0
                bar_w = bar_x2 - bar_x1

                # Fond de la barre
                cv2.rectangle(img_final, (bar_x1, bar_y), (bar_x2, bar_y + bar_h),
                              COLOR_DARK_BROWN, -1)
                # Progression
                cv2.rectangle(img_final, (bar_x1, bar_y),
                              (bar_x1 + int(bar_w * progress), bar_y + bar_h),
                              timer_color, -1)
                # Bordure
                cv2.rectangle(img_final, (bar_x1, bar_y), (bar_x2, bar_y + bar_h),
                              COLOR_GOLD, 1)

                # Texte "Montrez votre geste !"
                put_text_centered(img_final, "Montrez votre geste !", rcx, rcy + 55,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_BROWN, 1)
        else:
            # Affichage du résultat
            if self.resultat_texte:
                put_text_shadow(img_final, self.resultat_texte, rcx, rcy - 5,
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, self.result_color, 2, shadow_offset=2)

                # Détail du dernier round
                if self.historique:
                    last_j, last_o, _ = self.historique[-1]
                    detail = f"{last_j} vs {last_o}"
                    put_text_centered(img_final, detail, rcx, rcy + 35,
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BROWN, 1)

        # === INSTRUCTIONS (petit rectangle bas) ===
        bcx, bcy = zone_center(BOTTOM_ZONE)
        if self.game_over:
            put_text_centered(img_final, "[R] Rejouer | [Q] Quitter", bcx, bcy,
                              cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_BROWN, 1)
        elif not self.state_running:
            put_text_centered(img_final, "[S] Jouer | [R] Reset | [Q] Quitter", bcx, bcy,
                              cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_BROWN, 1)

        # === HISTORIQUE (affiché à gauche du rectangle résultat, sur le décor) ===
        if self.historique and not self.state_running:
            hist_x = RESULT_ZONE["x"] - 10
            hist_y_start = RESULT_ZONE["y"] + 15
            for i, (joueur, ordi, resultat) in enumerate(self.historique[-3:]):
                y_pos = hist_y_start + i * 20
                if resultat == "GAGNE":
                    dot_color = COLOR_GREEN
                elif resultat == "PERDU":
                    dot_color = COLOR_RED
                else:
                    dot_color = COLOR_YELLOW
                # Petit indicateur rond
                cv2.circle(img_final, (hist_x - 15, y_pos - 3), 4, dot_color, -1)
                cv2.circle(img_final, (hist_x - 15, y_pos - 3), 4, COLOR_DARK_BROWN, 1)

        # === INDICATEURS DE MANCHE (ronds sous les scores) ===
        indicator_y = SCORE_JOUEUR_ZONE["y"] + SCORE_JOUEUR_ZONE["h"] + 20
        indicator_cx = SCORE_JOUEUR_ZONE["x"] + SCORE_JOUEUR_ZONE["w"] // 2
        total_w = (ROUNDS_TO_WIN * 2 - 1) * 12
        start_x = indicator_cx - total_w // 2

        for i in range(ROUNDS_TO_WIN):
            x = start_x + i * 24
            if i < self.score_joueur:
                cv2.circle(img_final, (x, indicator_y), 6, COLOR_GREEN, -1)
                cv2.circle(img_final, (x, indicator_y), 6, COLOR_DARK_GREEN, 1)
            else:
                cv2.circle(img_final, (x, indicator_y), 6, COLOR_DARK_BROWN, 1)

        # Même chose pour l'ordi au-dessus du score ordi
        indicator_y_o = SCORE_ORDI_ZONE["y"] - 15
        for i in range(ROUNDS_TO_WIN):
            x = start_x + i * 24
            if i < self.score_ordi:
                cv2.circle(img_final, (x, indicator_y_o), 6, COLOR_GOLD, -1)
                cv2.circle(img_final, (x, indicator_y_o), 6, COLOR_DARK_GOLD, 1)
            else:
                cv2.circle(img_final, (x, indicator_y_o), 6, COLOR_DARK_BROWN, 1)

        # === ÉCRAN DE VICTOIRE ===
        if self.game_over:
            overlay = img_final.copy()
            cv2.rectangle(overlay, (0, 0), (WINDOW_WIDTH, WINDOW_HEIGHT), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, img_final, 0.45, 0, img_final)

            vcx = WINDOW_WIDTH // 2
            if self.winner == "joueur":
                msg = "VICTOIRE !"
                color = COLOR_GREEN
            else:
                msg = "DEFAITE..."
                color = COLOR_RED

            # Titre victoire avec grande ombre
            put_text_shadow(img_final, msg, vcx, 280,
                            cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 5, shadow_offset=4)

            # Score final
            score_text = f"{self.score_joueur}  -  {self.score_ordi}"
            put_text_shadow(img_final, score_text, vcx, 360,
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_GOLD, 3, shadow_offset=2)

            # Historique complet
            for i, (joueur, ordi, resultat) in enumerate(self.historique):
                y_pos = 410 + i * 28
                if resultat == "GAGNE":
                    c = COLOR_GREEN
                elif resultat == "PERDU":
                    c = COLOR_RED
                else:
                    c = COLOR_YELLOW
                texte = f"Manche {i+1}: {joueur} vs {ordi} - {resultat}"
                put_text_centered(img_final, texte, vcx, y_pos,
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

            # Instructions
            put_text_centered(img_final, "[R] Rejouer  |  [Q] Quitter", vcx, 580,
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CREAM, 2)

    def run_game_logic(self):
        """Logique temporelle du jeu."""
        if self.state_running:
            temps_ecoule = time.time() - self.timer
            if temps_ecoule >= 3:
                # Le temps est écoulé, on fige le geste et le choix ordi
                self.geste_fige = self.geste_actuel
                self.choix_ordi = random.choice(["PIERRE", "FEUILLE", "CISEAUX"])
                self.resolve_round()
                self.state_running = False

    def resolve_round(self):
        """Détermine le gagnant."""
        geste = self.geste_fige if self.geste_fige else self.geste_actuel

        if geste == "Inconnu":
            self.resultat_texte = "Geste non reconnu !"
            self.result_color = COLOR_YELLOW
            return

        self.round_number += 1

        game_rules = {
            "PIERRE": "CISEAUX",
            "FEUILLE": "PIERRE",
            "CISEAUX": "FEUILLE"
        }

        if geste == self.choix_ordi:
            self.resultat_texte = "EGALITE"
            self.result_color = COLOR_YELLOW
            resultat = "EGALITE"
        elif game_rules[geste] == self.choix_ordi:
            self.resultat_texte = "GAGNE !"
            self.result_color = COLOR_GREEN
            self.score_joueur += 1
            resultat = "GAGNE"
        else:
            self.resultat_texte = "PERDU !"
            self.result_color = COLOR_RED
            self.score_ordi += 1
            resultat = "PERDU"

        self.historique.append((geste, self.choix_ordi, resultat))

        # Vérification victoire finale
        if self.score_joueur >= ROUNDS_TO_WIN:
            self.game_over = True
            self.winner = "joueur"
        elif self.score_ordi >= ROUNDS_TO_WIN:
            self.game_over = True
            self.winner = "ordi"

    def reset_game(self):
        """Réinitialise le jeu."""
        self.score_joueur = 0
        self.score_ordi = 0
        self.timer = 0
        self.state_running = False
        self.choix_ordi = None
        self.resultat_texte = ""
        self.geste_actuel = "Inconnu"
        self.geste_fige = None
        self.result_color = COLOR_CREAM
        self.game_over = False
        self.winner = None
        self.round_number = 0
        self.historique = []

    def run(self):
        print("--- JEU PIERRE FEUILLE CISEAUX ---")
        print("Appuyez sur 's' pour démarrer une manche")
        print("Appuyez sur 'r' pour réinitialiser")
        print("Appuyez sur 'q' pour quitter")

        # Préparer le fond de secours une seule fois
        if not self.has_bg:
            self.fallback_bg = self.generate_fallback_bg()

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
            if self.has_bg:
                img_final = self.img_bg.copy()
            else:
                img_final = self.fallback_bg.copy()

            # Logique
            self.run_game_logic()

            # Affichage
            self.draw_overlay(img_final, frame)

            cv2.imshow("Pierre Feuille Ciseaux", img_final)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s') and not self.state_running and not self.game_over:
                self.state_running = True
                self.timer = time.time()
                self.choix_ordi = None
                self.geste_fige = None
                self.resultat_texte = ""
                self.result_color = COLOR_CREAM
            elif key == ord('r'):
                self.reset_game()
            elif key == ord('q'):
                break

        self.cap.release()
        self.detector.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    game = PCRGame()
    game.run()