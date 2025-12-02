import numpy as np
import matplotlib.pyplot as plt

# 0 = mur, 1 = chemin, 2 = sortie, 3 = départ, 4 = récompense
maze = np.array([
    [3, 1, 0, 0, 0, 1, 1, 4, 1, 1],
    [1, 1, 1, 0, 1, 1, 0, 0, 4, 1],
    [0, 0, 1, 0, 1, 0, 0, 1, 1, 1],
    [1, 4, 1, 1, 1, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 4, 0, 0, 1],
    [1, 1, 1, 0, 1, 1, 1, 0, 1, 1],
    [0, 0, 1, 0, 0, 0, 1, 0, 1, 0],
    [1, 1, 1, 1, 4, 1, 1, 1, 1, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    [1, 1, 1, 0, 1, 1, 0, 0, 1, 2],
])

def show_maze(maze):
    """
    Affiche le labyrinthe avec matplotlib:
    - murs en noir
    - chemin en blanc
    - départ en vert
    - sortie en rouge
    - récompenses en jaune
    """
    h, w = maze.shape
    img = np.zeros((h, w, 3), dtype=float)

    for i in range(h):
        for j in range(w):
            cell = maze[i, j]
            if cell == 0:      # mur
                img[i, j] = [0, 0, 0]       # noir
            elif cell == 1:    # chemin
                img[i, j] = [1, 1, 1]       # blanc
            elif cell == 2:    # sortie
                img[i, j] = [1, 0, 0]       # rouge
            elif cell == 3:    # départ
                img[i, j] = [0, 1, 0]       # vert
            elif cell == 4:    # récompense intermédiaire
                img[i, j] = [1, 1, 0]       # jaune

    plt.figure(figsize=(5, 5))
    plt.imshow(img, interpolation="nearest")
    plt.xticks([]); plt.yticks([])
    plt.title("Labyrinthe (vert = départ, rouge = sortie, jaune = récompense)")
    plt.show()

if __name__ == "__main__":
    show_maze(maze)
