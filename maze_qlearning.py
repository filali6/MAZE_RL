import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# -----------------------
# 1. Définition du labyrinthe
# -----------------------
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

n_rows, n_cols = maze.shape
start_pos = tuple(np.argwhere(maze == 3)[0])
goal_pos = tuple(np.argwhere(maze == 2)[0])

print(f" Départ : {start_pos}")
print(f" Sortie : {goal_pos}")

actions = [0, 1, 2, 3]  # haut, bas, gauche, droite
n_actions = len(actions)

def is_valid(pos):
    i, j = pos
    if i < 0 or i >= n_rows or j < 0 or j >= n_cols:
        return False
    if maze[i, j] == 0:
        return False
    return True

def state_to_index(state):
    i, j = state
    return i * n_cols + j

def step(state, action, collected_bonuses):
    i, j = state
    
    if action == 0:
        next_state = (i - 1, j)
    elif action == 1:
        next_state = (i + 1, j)
    elif action == 2:
        next_state = (i, j - 1)
    else:
        next_state = (i, j + 1)
    
    if not is_valid(next_state):
        next_state = state
    
    cell = maze[next_state]
    
    if next_state == goal_pos:
        reward = 100.0
        done = True
    elif cell == 4 and next_state not in collected_bonuses:
        reward = 5.0
        collected_bonuses.add(next_state)
        done = False
    else:
        reward = -1.0
        done = False
    
    return next_state, reward, done, collected_bonuses

# -----------------------
# 2. Paramètres Q-learning
# -----------------------
n_states = n_rows * n_cols
Q = np.zeros((n_states, n_actions))

alpha = 0.3
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

n_episodes = 2000
max_steps = 200

rewards_per_episode = []
success_count = 0

# -----------------------
# 3. Fonction pour obtenir le meilleur chemin
# -----------------------
def get_greedy_path():
    state = start_pos
    path = [state]
    visited = set()
    collected_bonuses = set()
    
    for _ in range(200):
        if state == goal_pos:
            break
        s_idx = state_to_index(state)
        action = np.argmax(Q[s_idx, :])
        next_state, _, _, collected_bonuses = step(state, action, collected_bonuses)
        
        if next_state == state or next_state in visited:
            break
        
        state = next_state
        path.append(state)
        visited.add(state)
    
    return path

# -----------------------
# 4. ENTRAÎNEMENT
# -----------------------
EPISODES_TO_SHOW = [1, 10, 50, 100, 200, 500, 1000, 1500, 2000]
recorded_paths = {}

print("\n Début de l'entraînement...\n")

for episode in range(1, n_episodes + 1):
    state = start_pos
    total_reward = 0.0
    path = [state]
    collected_bonuses = set()
    
    for step_count in range(max_steps):
        s_idx = state_to_index(state)
        
        if random.random() < epsilon:
            action = random.choice(actions)
        else:
            action = np.argmax(Q[s_idx, :])
        
        next_state, reward, done, collected_bonuses = step(state, action, collected_bonuses)
        ns_idx = state_to_index(next_state)
        
        best_next = np.argmax(Q[ns_idx, :])
        td_target = reward + gamma * Q[ns_idx, best_next]
        td_error = td_target - Q[s_idx, action]
        Q[s_idx, action] += alpha * td_error
        
        state = next_state
        path.append(state)
        total_reward += reward
        
        if done:
            success_count += 1
            break
    
    rewards_per_episode.append(total_reward)
    
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
    
    if episode in EPISODES_TO_SHOW:
        recorded_paths[episode] = path.copy()
        reached = " SORTIE" if path[-1] == goal_pos else " Perdu"
        print(f"Épisode {episode:4d} | Récompense: {total_reward:7.1f} | {reached}")

print(f"\n Entraînement terminé !")
print(f" Succès : {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)")

# -----------------------
# 5. CRÉATION DU GIF - VERSION SIMPLE ET CLAIRE
# -----------------------
print("\n Création du GIF...\n")

fig, ax = plt.subplots(figsize=(10, 10))

def animate(frame):
    ax.clear()
    
    episodes_list = sorted(recorded_paths.keys())
    episode_idx = frame // 25
    
    if episode_idx >= len(episodes_list):
        episode_idx = len(episodes_list) - 1
    
    episode_num = episodes_list[episode_idx]
    path = recorded_paths[episode_num]
    
    # DESSINER LE LABYRINTHE - SIMPLE
    for i in range(n_rows):
        for j in range(n_cols):
            cell = maze[i, j]
            
            if cell == 0:  # Mur
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='black'))
            elif cell == 3:  # Départ
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='lightgreen'))
                ax.text(j, i, 'DÉPART', ha='center', va='center', fontsize=8, fontweight='bold')
            elif cell == 2:  # Sortie
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='red'))
                ax.text(j, i, 'SORTIE', ha='center', va='center', fontsize=8, fontweight='bold', color='white')
            elif cell == 4:  # Bonus
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='yellow'))
            else:  # Chemin
                ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='white', edgecolor='gray', linewidth=0.5))
    
    # TRACER LE CHEMIN - LIGNE ROUGE ÉPAISSE
    if len(path) > 1:
        rows = [p[0] for p in path]
        cols = [p[1] for p in path]
        ax.plot(cols, rows, color='red', linewidth=5, alpha=0.7, zorder=10)
    
    # AGENT - GROS POINT BLEU
    current_pos = path[-1]
    ax.scatter(current_pos[1], current_pos[0], c='blue', s=500, zorder=20, edgecolors='white', linewidth=3)
    
    # CONFIGURATION
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    
    # TITRE CLAIR
    status = " A ATTEINT LA SORTIE !" if current_pos == goal_pos else " N'a pas atteint la sortie"
    reward = rewards_per_episode[episode_num - 1]
    ax.set_title(f"ÉPISODE {episode_num} | {len(path)} pas | {status}\nRécompense: {reward:.1f}", 
                 fontsize=16, fontweight='bold', pad=20)

total_frames = len(EPISODES_TO_SHOW) * 25
anim = FuncAnimation(fig, animate, frames=total_frames, interval=100, repeat=True)

writer = PillowWriter(fps=10)
anim.save("qlearning_training.gif", writer=writer)
print(" GIF créé : qlearning_training.gif\n")

plt.close()

# -----------------------
# 6. GRAPHIQUE DES RÉCOMPENSES
# -----------------------
plt.figure(figsize=(12, 6))
plt.plot(rewards_per_episode, alpha=0.4, linewidth=0.5, color='blue')

window = 50
if len(rewards_per_episode) >= window:
    moving_avg = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')
    plt.plot(range(window-1, len(rewards_per_episode)), moving_avg, 'r-', linewidth=3, label='Moyenne (50 épisodes)')

plt.xlabel("Épisode", fontsize=14)
plt.ylabel("Récompense totale", fontsize=14)
plt.title("ÉVOLUTION DE L'APPRENTISSAGE", fontsize=16, fontweight='bold')
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig("courbe_apprentissage.png", dpi=150, bbox_inches='tight')
print(" Graphique sauvegardé : courbe_apprentissage.png")
plt.show()

# -----------------------
# 7. MEILLEUR CHEMIN FINAL
# -----------------------
best_path = get_greedy_path()

fig, ax = plt.subplots(figsize=(10, 10))

# Dessiner le labyrinthe
for i in range(n_rows):
    for j in range(n_cols):
        cell = maze[i, j]
        
        if cell == 0:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='black'))
        elif cell == 3:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='lightgreen'))
            ax.text(j, i, 'DÉPART', ha='center', va='center', fontsize=10, fontweight='bold')
        elif cell == 2:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='red'))
            ax.text(j, i, 'SORTIE', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        elif cell == 4:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='yellow'))
        else:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, color='white', edgecolor='gray', linewidth=0.5))

# Tracer le meilleur chemin
if len(best_path) > 1:
    rows = [p[0] for p in best_path]
    cols = [p[1] for p in best_path]
    ax.plot(cols, rows, color='red', linewidth=5, alpha=0.7, marker='o', markersize=10, zorder=10)

# Agent
current_pos = best_path[-1]
ax.scatter(current_pos[1], current_pos[0], c='blue', s=500, zorder=20, edgecolors='white', linewidth=3)

ax.set_xlim(-0.5, n_cols - 0.5)
ax.set_ylim(n_rows - 0.5, -0.5)
ax.set_aspect('equal')
ax.set_xticks([])
ax.set_yticks([])

if best_path[-1] == goal_pos:
    ax.set_title(f" CHEMIN OPTIMAL TROUVÉ !\n{len(best_path)} pas pour atteindre la sortie", 
                 fontsize=16, fontweight='bold', color='green', pad=20)
else:
    ax.set_title(f"CHEMIN NON OPTIMAL\nAgent bloqué à {best_path[-1]}", 
                 fontsize=16, fontweight='bold', color='orange', pad=20)

plt.savefig("meilleur_chemin.png", dpi=150, bbox_inches='tight')
print(" Graphique sauvegardé : meilleur_chemin.png")
plt.show()

print("\n" + "="*50)
print(" TERMINÉ !")
print("="*50)
 
print("="*50)

if best_path[-1] == goal_pos:
    print(f" SUCCÈS ! Chemin optimal : {len(best_path)} pas")
else:
    print(" L'agent n'a pas trouvé la sortie.")
    print(" Conseil : Relancez le code 1-2 fois")

print("="*50)