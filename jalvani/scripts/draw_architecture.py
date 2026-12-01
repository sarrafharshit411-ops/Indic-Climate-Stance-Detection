from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
fig, ax=plt.subplots(figsize=(10,7))
ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
ax.text(.5,.96,"GWSD AI · inference architecture",ha="center",fontsize=19,weight="bold")
def node(x,y,label):
    ax.text(x,y,label,ha="center",va="center",fontsize=10,bbox=dict(boxstyle="round,pad=.65",fc="#e2f1e9",ec="#386452"))
def edge(x,y,a,b):
    ax.annotate("",xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle="->",color="#386452"))
node(.5,.84,"Text or Id,text CSV · validate input and preserve IDs")
edge(.49,.80,.26,.72);edge(.51,.80,.74,.72)
node(.25,.66,"Research runtime · detect language by script")
node(.75,.66,"Portable service · shared multilingual model")
edge(.25,.62,.25,.54);edge(.75,.62,.75,.54)
node(.25,.48,"Checkpoint tokenizers · encoder classification heads")
node(.75,.48,"Word TF-IDF · linear SVM decision scores")
edge(.25,.44,.25,.36);edge(.75,.44,.75,.36)
node(.25,.30,"Combine class probabilities with language weights\nand validation-selected class adjustments")
node(.75,.30,"Select predicted class")
edge(.25,.25,.48,.17);edge(.75,.25,.52,.17)
node(.5,.12,"Map output labels · return prediction, API response or validated CSV")
fig.savefig(root/"docs/model_architecture.png",dpi=180,bbox_inches="tight")

