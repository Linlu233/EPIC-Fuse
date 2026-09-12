# Dataset redistribution checklist

Before making the repository public, verify the current terms for every dataset in `datasets/`:

- NF-BoT-IoT: inspect the included academic-use/commercial restriction note.
- PubMed, Amazon Photo, Coauthor CS, and Twitch: retain upstream attribution and redistribution terms.
- DBLP and CoRA: `dataset_manifest.json` marks local provenance as `unverified`; do not describe these copies as verified standard benchmarks without checking their source.
- Twitch: the local provenance status is `partial` and includes user-node data; follow the SNAP/MUSAE terms.

Record the verified source URL, license, version, and SHA256 in `datasets/dataset_manifest.json` before release.
