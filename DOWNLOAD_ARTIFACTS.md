# Large artifact index

The local workspace contains large checkpoints and rebuildable subgraph caches that are not copied into the GitHub package. Publish only artifacts whose redistribution rights are confirmed, using GitHub Releases, Zenodo, Hugging Face, or approved object storage.

For each published artifact, add:

```text
relative path | download URL | bytes | SHA256 | license/permission
```

The generated `release_manifest.json` records the packaged files. Recompute SHA256 after any external upload and keep the URL stable for the paper's artifact link.
