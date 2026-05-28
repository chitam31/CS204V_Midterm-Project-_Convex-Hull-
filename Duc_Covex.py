# DUC:
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

def merge(left, right, snapshots, depth):
    i = left.index(max(left, key=lambda p: p[0]))
    j = right.index(min(right, key=lambda p: p[0]))

    # upper tangent
    done = False
    while not done:
        done = True
        while cross(right[j], left[i], left[(i+1)%len(left)]) > 0:
            i = (i+1) % len(left)
        while cross(left[i], right[j], right[(j-1)%len(right)]) < 0:
            j = (j-1) % len(right)
            done = False
    upper_i, upper_j = i, j

    # lower tangent
    i = left.index(max(left, key=lambda p: p[0]))
    j = right.index(min(right, key=lambda p: p[0]))
    done = False
    while not done:
        done = True
        while cross(left[i], right[j], right[(j+1)%len(right)]) > 0:
            j = (j+1) % len(right)
        while cross(right[j], left[i], left[(i-1)%len(left)]) < 0:
            i = (i-1) % len(left)
            done = False
    lower_i, lower_j = i, j

    # merge hull
    hull = []
    k = upper_i
    hull.append(left[k])
    while k != lower_i:
        k = (k+1) % len(left)
        hull.append(left[k])
    k = lower_j
    hull.append(right[k])
    while k != upper_j:
        k = (k+1) % len(right)
        hull.append(right[k])

    # Lưu snapshot merge
    snapshots.append({
        "points": left + right,
        "hull": hull,
        "left": left,
        "right": right,
        "upper": (left[upper_i], right[upper_j]),
        "lower": (left[lower_i], right[lower_j]),
        "depth": depth,
        "phase": "merge"
    })

    return hull

def divide_and_conquer(points, snapshots, depth=0):
    points = sorted(set(points))
    n = len(points)
    if n <= 3:
        snapshots.append({
            "points": points,
            "hull": points,
            "left": [],
            "right": [],
            "upper": None,
            "lower": None,
            "depth": depth,
            "phase": "base"
        })
        return points
    mid = n // 2
    left = divide_and_conquer(points[:mid], snapshots, depth+1)
    right = divide_and_conquer(points[mid:], snapshots, depth+1)
    return merge(left, right, snapshots, depth)

# --- Test ---
import random
# Generate 100 random points
random.seed(42)  # For reproducibility
points = [(random.uniform(0, 5), random.uniform(0, 5)) for _ in range(1000)]
snapshots = []
hull = divide_and_conquer(points, snapshots)

# # --- Animation ---
# fig, ax = plt.subplots(figsize=(6,6))
# ax.set_aspect("equal", adjustable="box")

# def update(frame):
#     ax.clear()
#     snap = snapshots[frame]
#     pts = snap["points"]
#     artists = []
#     artists.append(ax.scatter(*zip(*points), c="lightgray"))  # toàn bộ input nhạt
#     artists.append(ax.scatter(*zip(*pts), c="blue"))          # điểm đang xét

#     # vẽ hull cục bộ
#     if snap["hull"]:
#         hx, hy = zip(*snap["hull"] + [snap["hull"][0]])
#         lines = ax.plot(hx, hy, 'r-', linewidth=2)
#         artists.extend(lines)

#     # vẽ hull con trái/phải khi merge
#     if snap["phase"] == "merge":
#         if snap["left"]:
#             lx, ly = zip(*snap["left"] + [snap["left"][0]])
#             lines = ax.plot(lx, ly, 'b--')
#             artists.extend(lines)
#         if snap["right"]:
#             rx, ry = zip(*snap["right"] + [snap["right"][0]])
#             lines = ax.plot(rx, ry, 'g--')
#             artists.extend(lines)
#         if snap["upper"]:
#             up = snap["upper"]
#             lines = ax.plot([up[0][0], up[1][0]], [up[0][1], up[1][1]], 'k--')
#             artists.extend(lines)
#         if snap["lower"]:
#             low = snap["lower"]
#             lines = ax.plot([low[0][0], low[1][0]], [low[0][1], low[1][1]], 'k--')
#             artists.extend(lines)

#     ax.set_title(f"Depth {snap['depth']} | Phase: {snap['phase']}")
#     return artists

# ani = animation.FuncAnimation(fig, update, frames=len(snapshots), interval=1500, repeat=False)

# Vẽ bằng matplotlib
x, y = zip(*points)
plt.scatter(x, y, color="blue", label="Points")

# Hull đóng chu trình (nối điểm đầu cuối)
hx, hy = zip(*hull + [hull[0]])
plt.plot(hx, hy, color="red", linewidth=2, label="Convex Hull (Divide & Conquer)")

plt.legend()
plt.title("Convex Hull bằng Chia để trị")
plt.gca().set_aspect("equal", adjustable="box")

plt.show()