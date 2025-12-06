import numpy as np
import matplotlib.pyplot as plt


# ===== MAZE =====
# 0 = path, 1 = wall
maze = np.array([
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 1, 0],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    [1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 1, 1, 0],
    [1, 1, 1, 0, 0, 0, 0, 0, 1, 0]
])
# 0 = path, 1 = wall

start = (0, 0)
goal = (9, 9)
# Agent start from (0,0) and goal at (9,9)

actions = ['U', 'D', 'L', 'R']
# UP, DOWN, LEFT, RIGHT

gamma = 0.9
# gamma for how much the agent think for the reward in future

# ===function===

def next_state(state, action):
    r, c = state
    # bedain koordinat row & column
    if action == 'U': r -= 1
    if action == 'D': r += 1
    if action == 'L': c -= 1
    if action == 'R': c += 1

    # Exit maze = invalid
    if r < 0 or r >= maze.shape[0] or c < 0 or c >= maze.shape[1]:
        return state

    # touch wall = invalid
    if maze[r][c] == 1:
        return state
    return (r, c)

def reward(state):
    return 10 if state == goal else -1

# ===policy iteration===

states = [(r, c) for r in range(maze.shape[0]) for c in range(maze.shape[1]) if maze[r][c] == 0]
policy = {s: np.random.choice(actions) for s in states}
value = {s: 0 for s in states}


stable = False
while not stable:

    # ===policy evaluation===

    for _ in range(50):  # iterate to convergence
        for s in states:
            v = reward(s) + gamma * value[next_state(s, policy[s])]
            value[s] = v

    # ===policy improvement===

    stable = True
    for s in states:
        old_action = policy[s]

        best_action = None
        best_value = -1e9

        for a in actions:
            ns = next_state(s, a)
            v = reward(s) + gamma * value[ns]
            if v > best_value:
                best_value = v
                best_action = a

        policy[s] = best_action

        if old_action != best_action:
            stable = False


# ===simulate agent===

state = start
path = [state]

for _ in range(50):
    if state == goal:
        break
    action = policy[state]
    state = next_state(state, action)
    path.append(state)

# ===output===

print("Path taken by the agent:")
print(path)

print("\nFinal Policy:")
for r in range(maze.shape[0]):
    row = []
    for c in range(maze.shape[1]):
        if maze[r][c] == 1:
            row.append("#")  #wall
        else:
            row.append(policy[(r, c)])
    print(row)



# ===================
# ===visualization111===
# ===================

fig, ax = plt.subplots(figsize=(5,5))

# Display maze (0 = white, 1 = black)
ax.imshow(maze, cmap='gray_r')

# Policy arrows
for (r, c), a in policy.items():
    if (r, c) == goal:
        continue

    dr, dc = 0, 0
    if a == 'U': dr = -0.3
    if a == 'D': dr =  0.3
    if a == 'L': dc = -0.3
    if a == 'R': dc =  0.3

    ax.arrow(c, r, dc, dr,
             head_width=0.2, head_length=0.2,
             fc='blue', ec='blue')

# path agent (red line)
path_y = [p[0] for p in path]
path_x = [p[1] for p in path]

ax.plot(path_x, path_y, color='red', linewidth=2, label='Agent Path')

# start + goal
ax.text(start[1], start[0], "S", color="green", fontsize=14, ha='center', va='center')
ax.text(goal[1], goal[0], "G", color="brown", fontsize=14, ha='center', va='center')

ax.set_title("SOLVED")
ax.set_xticks([])
ax.set_yticks([])
plt.show()