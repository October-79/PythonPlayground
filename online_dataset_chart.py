import urllib.request
import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

print(f"Fetching dataset from:\n  {URL}\n")
with urllib.request.urlopen(URL) as response:
    raw = response.read().decode("utf-8")

data = np.genfromtxt(io.StringIO(raw), delimiter=",", dtype=None, names=True, encoding="utf-8")

# Separate rows by species
species_names = np.unique(data["species"])
colors = ["#e74c3c", "#2ecc71", "#3498db"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Iris Dataset — Sepal & Petal Dimensions by Species", fontsize=14, fontweight="bold")

# --- Scatter: sepal length vs sepal width ---
ax1 = axes[0]
for sp, color in zip(species_names, colors):
    mask = data["species"] == sp
    ax1.scatter(
        data["sepal_length"][mask],
        data["sepal_width"][mask],
        label=sp,
        color=color,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.4,
        s=60,
    )
ax1.set_xlabel("Sepal Length (cm)")
ax1.set_ylabel("Sepal Width (cm)")
ax1.set_title("Sepal Dimensions")
ax1.legend(title="Species")
ax1.grid(True, linestyle="--", alpha=0.4)

# --- Bar: mean petal length per species ---
ax2 = axes[1]
means = [np.mean(data["petal_length"][data["species"] == sp]) for sp in species_names]
stds  = [np.std( data["petal_length"][data["species"] == sp]) for sp in species_names]

bars = ax2.bar(species_names, means, color=colors, alpha=0.85, edgecolor="white", width=0.5)
ax2.errorbar(species_names, means, yerr=stds, fmt="none", color="black", capsize=5, linewidth=1.5)
ax2.set_xlabel("Species")
ax2.set_ylabel("Mean Petal Length (cm)")
ax2.set_title("Mean Petal Length ± Std Dev")
ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

for bar, mean in zip(bars, means):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        mean + 0.05,
        f"{mean:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

plt.tight_layout()
plt.savefig("iris_chart.png", dpi=150, bbox_inches="tight")
print("Chart saved to iris_chart.png")
plt.show()
