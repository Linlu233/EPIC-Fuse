# EPIC-Fuse

## Introduction

Predicting a missing link in an attributed graph depends on how the two endpoints relate. In a citation graph, for example, two papers may cover similar topics, share references, or show both patterns. A node embedding captures information about each paper individually. The challenge is to determine how its attributes and neighborhood support a link to a particular other paper.

EPIC-Fuse models these relationships directly. It represents each candidate edge with nine tokens. Four preserve the attribute and structural representations of the two endpoints. The other five summarize how the endpoints relate within each view, how the views agree, and what their neighborhoods reveal about the pair. Gated mixing and self-attention combine this evidence into an interaction score. The model then learns how much weight to give that score when combining it with the base prediction for each edge.

Across six attributed graphs, EPIC-Fuse achieved the highest mean AUC and AP on every dataset in a comparison with 12 baselines over ten random seeds. Its macro averages reached 95.90% AUC and 96.28% AP, exceeding ASLAM, the strongest baseline by macro average, by 0.47 and 0.57 percentage points, respectively. This lead held across citation, collaboration, product co-purchase, and social networks.

## Model Architecture

![EPIC-Fuse Framework](./model_architecture.png)

## Citation

If you find this project useful in your research, please cite our paper:

```bibtex
@misc{epic_fuse_2026,
  title={EPIC-Fuse: Edge-Centric Pair Interaction and Controlled Fusion for Symmetry-Aware Attribute–Structure Link Prediction},
  author={Xinyu Lu, Wei Yu, Guangquan Xu, Lei Wang, Jinyao Zhang, Chaoyang Pan, Yaqi Gao, Yuhan Zhao},
  year={2026},
  note={Manuscript under review}
}
